"""Configuration composition must preserve the accepted scientific settings."""
from copy import deepcopy
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

import astrolabe.protein_beam as beam
from branching_test_support import native_branch_config, native_control_assets


@pytest.mark.parametrize('fail_ready', [False, True])
def test_native_control_starts_only_after_priming_and_readiness(
        native_control_assets, tmp_path, monkeypatch, fail_ready):
    from test_protein_beam_dispatch import _fake_pool
    cfg = native_branch_config()
    output = tmp_path / 'beam'
    calls, order, submissions = [], [], []
    base_pool = _fake_pool(output, calls, submissions=submissions)

    class Pool(base_pool):
        def submit(self, worker, task=None):
            if worker is beam._worker_ready:
                order.append('prime')
            else:
                assert 'ready' in order, 'Scientific submission crossed the readiness barrier'
                order.append('native')
            return super().submit(worker, task)

    monkeypatch.setattr(beam, 'ProcessPoolExecutor', Pool)

    def wait_ready():
        assert order == ['prime'] * 3
        assert submissions == [(beam._worker_ready, None)] * 3
        assert not calls and not (output / 'af3_calls.json').exists()
        assert not (output / 'candidates').exists()
        if fail_ready:
            raise TimeoutError('injected readiness failure')
        order.append('ready')

    def run():
        return beam.run_beam(cfg, output, 'unused', workers=3, in_flight=3,
                             before_root=wait_ready, on_abort=lambda: order.append('abort'))

    if fail_ready:
        with pytest.raises(TimeoutError, match='injected readiness failure'):
            run()
        assert order == ['prime'] * 3 + ['abort']
        assert not calls and not (output / 'af3_calls.json').exists()
        assert not (output / 'candidates').exists()
    else:
        state = run()
        assert state['status'] == 'complete' and state['budget_complete']
        assert len(calls) == len(set(calls)) == 7 and calls[0] == 0
        assert order[:5] == ['prime'] * 3 + ['ready', 'native']
        assert order.count('prime') == 3 and 'abort' not in order
        # The mock intentionally leaves noop futures unresolved. Native work
        # must not consume them as observations or wait for their completion.
        assert submissions[3][0] is beam.worker_task and submissions[3][1]['id'] == 0


def test_worker_claims_the_coordinator_ledger_after_output_relocation(tmp_path):
    from astrolabe.protein_beam_budget import reserve_calls, claim_call
    cfg = native_branch_config()
    cfg.out_dir = str(tmp_path/'run')
    cfg.protein_beam.af3_call_budget = {
        "ledger": str(tmp_path / "run/af3_calls.json"), "scope": "fixture",
        "max_total": 1, "max_per_case": 1,
    }
    task = dict(kind='evaluate', id=0, seed=cfg.seed)
    admitted, refused = reserve_calls(cfg.protein_beam.af3_call_budget, [task])
    assert not refused and len(admitted) == 1
    worker = beam.load_worker_config(OmegaConf.to_yaml(cfg, resolve=False))
    worker.out_dir = str(tmp_path/'run/workers/worker1')
    claim_call(worker.protein_beam.af3_call_budget, admitted[0])
    import json
    ledger = json.loads((tmp_path/'run/af3_calls.json').read_text())
    assert ledger['entries'][admitted[0]['af3_call_token']]['status'] == 'issued'
    assert not (tmp_path/'run/workers/worker1/af3_calls.json').exists()


def test_owner_clears_only_the_full_task_client_socket(tmp_path):
    from astrolabe.evaluators.af3_service import load_service_config, load_runner
    path = tmp_path/'case.yaml'
    path.write_text('''defaults: [binder_interface_beam, _self_]
evaluator:
  alphafold3:
    service_socket: /tmp/client-owner.sock
''')
    assert beam.load_config(path).evaluator.alphafold3.service_socket == '/tmp/client-owner.sock'
    assert load_service_config(path).service_socket is None
    raw = tmp_path/'raw.yaml'
    raw.write_text('service_socket: /tmp/client-owner.sock\n')
    legacy = load_service_config(raw)
    assert legacy.service_socket == '/tmp/client-owner.sock'
    with pytest.raises(ValueError, match='Owner config'):
        load_runner(legacy)


def test_socket_cli_override_and_missing_owner_fail_before_compute(monkeypatch, tmp_path):
    cfg = native_branch_config()
    monkeypatch.setattr(beam, 'load_config', lambda path: deepcopy(cfg))
    def run(*args, **kwargs):
        assert args[2] == '/tmp/explicit-owner.sock'
        return dict(status='complete', records=[], budget_complete=True, wall_s=0.)
    monkeypatch.setattr(beam, 'run_beam', run)
    argv = ['protein_beam', '--config', 'unused.yaml', '--out', str(tmp_path)]
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit) as exc:
        beam.main()
    assert exc.value.code == 2
    monkeypatch.setattr(sys, 'argv', argv + ['--service-socket', '/tmp/explicit-owner.sock'])
    assert beam.main() == 0
