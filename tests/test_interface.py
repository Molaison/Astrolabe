"""CPU checks for data-only interface inputs and pinned native root calibration."""
import copy
import json
from pathlib import Path

import pytest
from branching_test_support import native_control_assets

from astrolabe.interface import _prepare, run_interface
from astrolabe.protein_beam import load_config
from astrolabe.protein_beam_geometry import pose_geometry
from test_interface_budget import write_interface_inputs

@pytest.fixture
def inputs(tmp_path):
    return write_interface_inputs(tmp_path / "inputs")


def test_prepare_resume_rejects_modified_artifact_without_compute(tmp_path, monkeypatch, inputs):
    import astrolabe.protein_beam as beam
    monkeypatch.setattr(beam, 'run_beam', lambda *a, **k: pytest.fail('Must not launch inference'))
    kwargs = dict(input_path=inputs/'complex_0.pdb', target_homology=inputs/'target.json', output_root=tmp_path/'out', prepare_only=True)
    assert run_interface(**kwargs) == 0
    assert run_interface(**kwargs, resume=True) == 0
    with pytest.raises(FileExistsError): run_interface(**kwargs)
    manifest = tmp_path/'out/interface_plan.json'
    original_plan = manifest.read_text()
    changed_plan = json.loads(original_plan)
    changed_plan['implementation']['interface.py'] = 'later-source'
    manifest.write_text(json.dumps(changed_plan))
    with pytest.raises(ValueError, match='implementation.*changed'):
        run_interface(**kwargs, resume=True)
    manifest.write_text(original_plan)
    cfg = tmp_path/'out/prepared/complex_0/config.yaml'
    cfg.write_text(cfg.read_text() + '\n# altered\n')
    with pytest.raises(ValueError, match='changed or missing'): run_interface(**kwargs, resume=True)


def test_batch_invalid_input_fails_before_creating_output(tmp_path, inputs):
    data = tmp_path/'mixed'; data.mkdir()
    (data/'valid.pdb').write_bytes((inputs/'complex_0.pdb').read_bytes())
    (data/'bad.pdb').write_text('END\n')
    with pytest.raises(ValueError):
        run_interface(input_path=data, target_homology=inputs/'target.json', output_root=tmp_path/'out', prepare_only=True)
    assert not (tmp_path/'out').exists()


def test_ambiguous_target_and_duplicate_case_ids_fail_early(tmp_path, inputs):
    v=json.loads((inputs/'target.json').read_text())
    v['sequences'].append(copy.deepcopy(v['sequences'][0])); v['sequences'][-1]['protein']['id']='Z'
    homology=tmp_path/'homology.json'; homology.write_text(json.dumps(v))
    with pytest.raises(ValueError,match='ambiguous'):
        _prepare(inputs/'complex_0.pdb',homology,tmp_path/'out',None,None)
    assert len(_prepare(inputs/'complex_0.pdb',str(homology)+':B',tmp_path/'out',None,None)[0]['cases'])==1
    data=tmp_path/'dupes'; data.mkdir()
    for extension in ('pdb','cif'): (data/f'case.{extension}').write_text('')
    with pytest.raises(ValueError,match='colliding'):
        _prepare(data,inputs/'target.json',tmp_path/'out',None,None)


@pytest.mark.usefixtures("native_control_assets")
def test_completed_root_resume_verifies_context_without_replay(tmp_path, monkeypatch, inputs):
    from concurrent.futures import Future
    import shutil

    import astrolabe.protein_beam as beam
    from astrolabe.protein_beam_budget import claim_call
    from astrolabe.protein_beam_contract import native_artifact_manifest
    from astrolabe.protein_beam_root_parity import _atoms

    prepared = tmp_path / "prepared"
    run_interface(input_path=inputs / "complex_0.pdb", target_homology=inputs / "target.json",
                  output_root=prepared, prepare_only=True, budget=1)
    cfg = load_config(prepared / "prepared/complex_0/config.yaml")
    output = tmp_path / "beam"
    calls = []

    class Pool:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass

        def submit(self, function, task=None):
            future = Future()
            if task is None:
                assert function is beam._worker_ready
                future.set_result(None)
                return future
            assert task["kind"] == "evaluate"
            claim_call(cfg.protein_beam.af3_call_budget, task)
            calls.append(task["id"])

            worker = output / "workers/fixture"
            label = "step_000_AB"
            model = worker / "structures" / f"{label}_model.cif"
            model.parent.mkdir(parents=True)
            shutil.copyfile(cfg.case_input.structure, model)
            raw = worker / "raw_model_results/alphafold3" / label / f"{label}_confidences.json"
            raw.parent.mkdir(parents=True)
            residue_count = sum(atom[3] == "CA" for atom in _atoms(model))
            raw.write_text(json.dumps({"pae": [[0.0] * residue_count for _ in range(residue_count)]}))
            snapshot = output / "candidates/000000/scores.pkl"
            snapshot.parent.mkdir(parents=True)
            snapshot.write_bytes(b"synthetic snapshot")
            value = dict(
                task, status="done", snapshot=str(snapshot), structure_path=str(model),
                score=1.0, metrics={metric: 0.2 for metric in beam.METRICS},
                holes={"atom_count": 1, "mean": 0.2},
                geometry=pose_geometry(cfg.case_input.structure, model, model),
            )
            value["native_artifacts"] = native_artifact_manifest(value)
            (snapshot.parent / "result.json").write_text(json.dumps(value))
            future.set_result(value)
            return future

    monkeypatch.setattr(beam, "ProcessPoolExecutor", Pool)
    result = beam.run_beam(cfg, output, "unused", workers=2, in_flight=2)
    assert result["budget_complete"] and result["calibrated_gates"]
    assert beam.run_beam(cfg, output, "unused", workers=2, in_flight=2, resume=True)["status"] == "complete"
    assert calls == [0]
    saved = json.loads((output/'beam_state.json').read_text())
    record = saved['records'][0]
    for key in ('structure_path', 'snapshot'):
        path = Path(record[key])
        original_bytes = path.read_bytes()
        path.write_bytes(original_bytes + b'\ntampered\n')
        with pytest.raises(ValueError, match='content changed'):
            beam.run_beam(cfg, output, 'unused', workers=2, in_flight=2, resume=True)
        path.write_bytes(original_bytes)
    terminal = output/'candidates/000000/result.json'
    terminal_bytes = terminal.read_bytes()
    terminal.unlink()
    with pytest.raises(FileNotFoundError, match='terminal result is missing'):
        beam.run_beam(cfg, output, 'unused', workers=2, in_flight=2, resume=True)
    terminal.write_bytes(terminal_bytes)
    assert calls == [0]
    for filename in ('final_beam.json','scores.csv','pareto_archive.json'):
        (output/filename).unlink()
    beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    assert all((output/f).exists() for f in ('final_beam.json','scores.csv','pareto_archive.json'))
    checkpoint=output/'beam_state.json'; saved=json.loads(checkpoint.read_text())
    broken=copy.deepcopy(saved); broken['records']=[]
    checkpoint.write_text(json.dumps(broken))
    with pytest.raises(ValueError,match='exactly one'):beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    checkpoint.write_text(json.dumps(saved))
    terminal=output/'candidates/000000/result.json'; original=terminal.read_text()
    changed=json.loads(original); changed['seed']+=1; terminal.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='dispatched seed'):beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    terminal.write_text(original)
    changed=json.loads(original); del changed['metrics']; terminal.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='required fields'):beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    terminal.write_text(original)
    calibration=output/'root_calibration.json'; frozen=calibration.read_text(); calibration.unlink()
    missing=copy.deepcopy(saved); missing.pop('calibrated_gates'); checkpoint.write_text(json.dumps(missing))
    with pytest.raises(ValueError,match='missing'):beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    assert not calibration.exists()
    calibration.write_text(frozen); checkpoint.write_text(json.dumps(saved))
    broken=copy.deepcopy(saved); broken['beam'][0]['snapshot']='corrupted-beam-copy'
    checkpoint.write_text(json.dumps(broken))
    repaired=beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    assert repaired['beam'][0]['snapshot']==repaired['records'][0]['snapshot']
    checkpoint.write_text(json.dumps(saved))
    broken=copy.deepcopy(saved); broken['status']='interrupted'
    parent=copy.deepcopy(broken['records'][0]); parent['snapshot']='wrong-snapshot'
    broken['generation_work']={'parents':[parent],'tasks':[]}
    checkpoint.write_text(json.dumps(broken))
    with pytest.raises(ValueError,match='generation parent'):beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    checkpoint.write_text(json.dumps(saved))
    # Recover the CPU selection transition after root calibration was interrupted.
    recovering=copy.deepcopy(saved); recovering.update(status='interrupted',beam=[])
    checkpoint.write_text(json.dumps(recovering))
    recovered=beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    assert recovered['beam'] and recovered['beam'][0]['id']==0
    assert calls == [0]
    calibration=output/'root_calibration.json'; calibration.unlink()
    with pytest.raises(ValueError,match='missing'):
        beam.run_beam(cfg,output,'unused',workers=2,in_flight=2,resume=True)
    assert calls == [0]


def test_directory_partial_resume_does_not_replay_completed_case(tmp_path, monkeypatch, inputs, native_control_assets):
    import socket
    import tempfile
    import astrolabe.protein_beam as beam
    from astrolabe import protein_beam_recovery
    calls=[]; fail=[True]
    def fake(cfg, output, socket_path, **kwargs):
        output=Path(output); checkpoint=output/'beam_state.json'
        if checkpoint.exists():return json.loads(checkpoint.read_text())
        calls.append(cfg.task_name)
        if cfg.task_name.startswith('complex_1') and fail[0]:
            fail[0]=False
            raise RuntimeError('mock interruption before inference')
        output.mkdir(parents=True,exist_ok=True)
        value=dict(status='complete',records=[{'id':0}],budget_complete=False,stop_reason='no_feasible_parent')
        checkpoint.write_text(json.dumps(value))
        return value
    monkeypatch.setattr(beam,'run_beam',fake)
    monkeypatch.setattr(
        protein_beam_recovery,
        'validate_completed_beam',
        lambda cfg, output, state, **kwargs: state,
    )
    with tempfile.TemporaryDirectory(prefix='interface-sock-') as rpc:
        owner=socket.socket(socket.AF_UNIX)
        path=Path(rpc)/'owner.sock'; owner.bind(str(path))
        args=dict(input_path=inputs,target_homology=inputs/'target.json',output_root=tmp_path/'out',socket_path=str(path))
        try:
            with pytest.raises(RuntimeError,match='mock interruption'):run_interface(**args)
            assert calls==['complex_0_interface','complex_1_interface']
            assert run_interface(**args,resume=True)==0
            assert calls==['complex_0_interface','complex_1_interface','complex_1_interface','complex_2_interface']
        finally:owner.close()
    # Completed outputs require no running GPU service, but still verify plans.
    assert run_interface(**args,resume=True)==0
    assert len(calls)==4
    plan = tmp_path / 'out/interface_plan.json'
    before = plan.read_bytes()
    no_socket={key:value for key,value in args.items() if key!='socket_path'}
    from astrolabe.evaluators import af3_lifecycle
    monkeypatch.setattr(beam,'run_beam',lambda *a,**k:pytest.fail('Completed resume entered beam execution'))
    monkeypatch.setattr(af3_lifecycle,'recover_owned_services',
                        lambda *a,**k:pytest.fail('Completed resume inspected a service'))
    monkeypatch.setattr(af3_lifecycle,'OwnedAF3',
                        lambda *a,**k:pytest.fail('Completed resume created an AF3 owner'))
    assert run_interface(**no_socket,resume=True)==0
    assert plan.read_bytes() == before


def test_status_only_complete_output_cannot_bypass_completed_preflight(tmp_path, monkeypatch, inputs):
    from astrolabe.evaluators import af3_lifecycle
    import astrolabe.protein_beam as beam

    args = dict(
        input_path=inputs/'complex_0.pdb',
        target_homology=inputs/'target.json',
        output_root=tmp_path/'out',
        prepare_only=True,
    )
    assert run_interface(**args) == 0
    case = tmp_path/'out/cases/complex_0'
    case.mkdir(parents=True)
    (case/'beam_state.json').write_text(json.dumps({
        'status': 'complete',
        'records': [{'id': 0, 'status': 'done'}],
        'pending': [],
    }))
    monkeypatch.setattr(
        beam,
        'run_beam',
        lambda *args, **kwargs: pytest.fail('Forged complete output reached beam execution'),
    )
    monkeypatch.setattr(
        af3_lifecycle,
        'OwnedAF3',
        lambda *args, **kwargs: pytest.fail('Forged complete output created an AF3 owner'),
    )
    with pytest.raises(ValueError):
        run_interface(
            **{key: value for key, value in args.items() if key != 'prepare_only'},
            resume=True,
        )
