"""Real subprocess/RPC lifecycle with a CPU echo service, never model inference."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
from branching_test_support import native_control_assets
from omegaconf import open_dict

from astrolabe.evaluators import af3_lifecycle as lifecycle
from astrolabe.evaluators.inference_service import call
from astrolabe.protein_beam import load_config

TASK=Path(__file__).resolve().parents[1]/'config/interface.yaml'
FAKE='''
import os,sys
from astrolabe.evaluators.af3_lifecycle import guard_owner_parent
guard_owner_parent()
from astrolabe.evaluators.inference_service import serve,mark
mark('fake_model_load',cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
     jax=os.environ.get('JAX_PLATFORMS'),ld=os.environ.get('LD_LIBRARY_PATH'),
     torch='torch' in sys.modules,jax_imported='jax' in sys.modules)
serve(lambda payload:payload,sys.argv[1])
'''


@pytest.fixture
def config(native_control_assets):
    cfg=load_config(TASK)
    with open_dict(cfg):
        cfg.protein_beam.service.startup_timeout_s=10
        cfg.protein_beam.service.shutdown_timeout_s=2
        cfg.protein_beam.service.terminate_timeout_s=1
    return cfg


@pytest.fixture
def interface_inputs(tmp_path, native_control_assets):
    """Local structural inputs for lifecycle checks, never model inference."""
    from Bio.SeqUtils import seq3

    directory = tmp_path / 'inputs'
    directory.mkdir()
    binder, target = 'AAAACCCCGGGGTTTT', 'DEFGHIKLMNPQRSTVWY'
    lines = []
    serial = 0
    for chain, sequence, y in (('A', binder, 0.0), ('B', target, 4.0)):
        for residue, aa in enumerate(sequence, 1):
            for atom, offset, element in (
                ('N', 0.0, 'N'), ('CA', 1.2, 'C'),
                ('C', 2.4, 'C'), ('O', 3.0, 'O'),
            ):
                serial += 1
                lines.append(
                    f'ATOM  {serial:5d} {atom:^4s} {seq3(aa).upper():3s} {chain}'
                    f'{residue:4d}    {residue * 3.8 + offset:8.3f}{y:8.3f}'
                    f'{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}          {element:>2s}\n'
                )
        lines.append('TER\n')
    for name in ('D5056_D15', 'D6542_D32', 'D6998_D19'):
        (directory / f'{name}.pdb').write_text(''.join(lines) + 'END\n')
    (directory / 'gd-ctd_data.json').write_text(json.dumps({
        'name': 'lifecycle_fixture', 'modelSeeds': [17],
        'dialect': 'alphafold3', 'version': 1,
        'sequences': [{'protein': {
            'id': 'B', 'sequence': target,
            'unpairedMsa': f'>query\n{target}\n',
            'pairedMsa': '', 'templates': [],
        }}],
    }))
    return directory


@pytest.fixture
def fake_command(monkeypatch):
    monkeypatch.setattr(lifecycle,'_owner_command',lambda config,socket:[sys.executable,'-u','-c',FAKE,str(socket)])


def events(owner):
    return [json.loads(line) for line in owner.log_path.read_text().splitlines() if line.startswith('{')]


@pytest.fixture
def delayed_owner(config, tmp_path, monkeypatch):
    """A real CPU RPC service held before listener creation, not a timed mock."""
    gate = tmp_path / 'allow-listen'
    script = FAKE.replace('serve(lambda payload:payload,sys.argv[1])', '''
import time
from pathlib import Path
# Even a matching log record is insufficient before the listener exists.
mark('service_ready', socket=sys.argv[1])
mark('startup_waiting')
deadline = time.monotonic() + 30
while not Path(sys.argv[2]).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('test readiness gate was not released')
    time.sleep(.02)
serve(lambda payload:payload,sys.argv[1])
''')
    monkeypatch.delenv('ASTROLABE_RESOURCE_SOCKET', raising=False)
    monkeypatch.setattr(lifecycle, '_owner_command',
        lambda config, socket: [sys.executable, '-u', '-c', script, str(socket), str(gate)])
    with open_dict(config):
        config.protein_beam.service.concurrency_mode = 'resident'
    owner = lifecycle.OwnedAF3(config, tmp_path / 'owner', os.environ)
    yield owner, gate
    # Keep failed assertions from leaving the real subprocess behind.
    if owner.process is not None and not owner.stopped:
        owner.abort()


def _wait_for_startup_gate(owner):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        assert owner.process.poll() is None
        if any(event['event'] == 'startup_waiting' for event in events(owner)):
            return
        time.sleep(.02)
    pytest.fail('CPU service did not reach its readiness gate')


def _blocked_startup_worker(marker):
    Path(marker).touch()
    time.sleep(600)


@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt])
def test_abort_before_ready_reaps_real_owner_and_cpu_pool(delayed_owner, tmp_path, error_type):
    import multiprocessing as mp
    from astrolabe.protein_beam import controlled_pool
    owner, gate = delayed_owner
    marker = tmp_path / 'cpu-worker-started'
    with pytest.raises(error_type, match='abort during startup'):
        with owner.starting():
            _wait_for_startup_gate(owner)
            with controlled_pool(owner.abort, max_workers=1, mp_context=mp.get_context('spawn')) as pool:
                future = pool.submit(_blocked_startup_worker, str(marker))
                processes = list(pool._processes.values())
                deadline = time.monotonic() + 10
                while not marker.exists() and time.monotonic() < deadline:
                    assert not future.done()
                    time.sleep(.02)
                assert marker.exists() and owner.process.poll() is None
                raise error_type('abort during startup')
    assert not gate.exists() and not owner.ready
    assert owner.stopped and owner.process.poll() is not None
    assert all(not process.is_alive() for process in processes) and future.done()
    assert not owner.state['cleanup_errors'] and not owner.state['shutdown_acknowledged']
    assert owner.log.closed and owner.stderr.closed
    assert not Path(owner.socket_directory).exists()
    assert not any(event['event'] in {'request_received', 'shutdown_received'} for event in events(owner))
    # The nested pool and context both clean up; a further abort must be harmless.
    before = owner.state_path.read_bytes()
    owner.abort()
    assert owner.state_path.read_bytes() == before


def test_split_startup_timeout_includes_cpu_preparation_and_reaps(delayed_owner):
    owner, gate = delayed_owner
    with pytest.raises(TimeoutError, match='did not become ready'):
        with owner.starting():
            _wait_for_startup_gate(owner)
            # Model loading may have consumed the deadline while CPU work ran.
            # Expire it deterministically rather than relying on wall-clock speed.
            owner._startup_deadline = time.monotonic() - 1
            owner.wait_ready()
    assert not gate.exists() and owner.stopped
    assert owner.process.poll() is not None
    assert owner.state['status'] == 'startup_failed' and not owner.state['cleanup_errors']
    assert owner.log.closed and owner.stderr.closed
    assert not Path(owner.socket_directory).exists()


@pytest.mark.skipif(
    not Path('/alphafold3_venv/bin/python').is_file(),
    reason='licensed AF3 CPU image is not mounted',
)
def test_target_child_loads_nvrtc_and_runtime_compiled_cudnn_without_models():
    existing = os.pathsep.join((
        '/usr/local/nvidia/lib',
        '/usr/local/nvidia/lib64',
        '/.singularity.d/libs',
    ))
    runtime = lifecycle.af3_child_environment(
        '/alphafold3_venv/bin/python',
        {'LD_LIBRARY_PATH': existing},
    )
    assert runtime.environment['LD_LIBRARY_PATH'].startswith(existing + os.pathsep)
    assert any(path.endswith('/nvidia/cuda_nvrtc/lib') for path in runtime.library_directories)
    assert any(path.endswith('/nvidia/cudnn/lib') for path in runtime.library_directories)
    script = '''
import ctypes,json,sys
names=[
    "libnvrtc.so.12",
    "libnvrtc-builtins.so.12.6",
    "libcudnn.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
]
for name in names:
    ctypes.CDLL(name)
print(json.dumps({
    "loaded": names,
    "torch_imported": "torch" in sys.modules,
    "jax_imported": "jax" in sys.modules,
}))
'''
    completed = subprocess.run(
        [runtime.python_bin, '-I', '-B', '-c', script],
        env=runtime.environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result['loaded'] == [
        'libnvrtc.so.12',
        'libnvrtc-builtins.so.12.6',
        'libcudnn.so.9',
        'libcudnn_engines_runtime_compiled.so.9',
    ]
    assert result['torch_imported'] is False
    assert result['jax_imported'] is False


@pytest.mark.parametrize('script,message',[("raise SystemExit(7)",'exited during startup'),('import time;time.sleep(600)','did not become ready')])
@pytest.mark.parametrize('split', [False, True])
def test_startup_failure_retains_log_and_reaps_owned_process(config,tmp_path,monkeypatch,script,message,split):
    config.protein_beam.service.startup_timeout_s=.3
    monkeypatch.setattr(lifecycle,'_owner_command',lambda *args:[sys.executable,'-u','-c',script])
    owner=lifecycle.OwnedAF3(config,tmp_path,os.environ)
    with pytest.raises((RuntimeError,TimeoutError),match=message):
        if split:
            with owner.starting():
                owner.wait_ready()
                pytest.fail('Failed owner must not run the beam')
        else:
            with owner:pytest.fail('Failed owner must not run the beam')
    assert owner.process.poll() is not None
    state=json.loads(owner.state_path.read_text())
    assert state['status']=='startup_failed' and owner.log_path.exists()
    assert not Path(owner.socket_directory).exists()


def test_unresponsive_shutdown_is_bounded_and_fails_without_silent_success(config,tmp_path,monkeypatch):
    script=FAKE.replace("serve(lambda payload:payload,sys.argv[1])", """
import socket,time
sock=socket.socket(socket.AF_UNIX);sock.bind(sys.argv[1]);sock.listen();os.chmod(sys.argv[1],0o600)
mark('service_ready',socket=sys.argv[1]);time.sleep(600)
""")
    monkeypatch.setattr(lifecycle,'_owner_command',lambda config,socket:[sys.executable,'-u','-c',script,str(socket)])
    config.protein_beam.service.shutdown_timeout_s=.2
    owner=lifecycle.OwnedAF3(config,tmp_path,os.environ)
    with pytest.raises(RuntimeError,match='cleanup failed'):
        with owner:pass
    assert owner.process.poll() is not None
    assert json.loads(owner.state_path.read_text())['status']=='shutdown_failed'


def test_batch_auto_starts_one_model_and_completed_resume_starts_none(tmp_path,monkeypatch,fake_command,interface_inputs):
    from astrolabe.interface import run_interface
    import astrolabe.protein_beam as beam
    import astrolabe.protein_beam_recovery as recovery
    # This test stubs the scientific run/checkpoint, so stub its paired recovery
    # validation as well. Production integrity validation stays unchanged.
    recovered=[]
    def fake_validate(cfg,destination,state=None,**kwargs):
        assert state['status']=='complete' and state['records']==[{'id':0}]
        recovered.append(str(destination))
        return state
    monkeypatch.setattr(recovery,'validate_completed_beam',fake_validate)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-test-only')
    observed=[]
    def fake(cfg,destination,socket,**kwargs):
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
        checkpoint=Path(destination)/'beam_state.json'
        if checkpoint.exists():return json.loads(checkpoint.read_text())
        assert call(socket,{'type':'cpu_echo','case':cfg.task_name})['case']==cfg.task_name
        observed.append(socket)
        checkpoint.parent.mkdir(parents=True)
        value=dict(status='complete',records=[{'id':0}],budget_complete=False)
        checkpoint.write_text(json.dumps(value));return value
    monkeypatch.setattr(beam,'run_beam',fake)
    args=dict(input_path=interface_inputs,target_homology=interface_inputs/'gd-ctd_data.json',output_root=tmp_path/'batch')
    assert run_interface(**args)==0
    assert len(observed)==3 and len(set(observed))==1
    owners=list((tmp_path/'batch/services').glob('*/lifecycle.json'))
    assert len(owners)==1 and json.loads(owners[0].read_text())['status']=='drained'
    monkeypatch.setattr(lifecycle,'OwnedAF3',lambda *a:pytest.fail('Completed recovery must not load a model'))
    assert run_interface(**args,resume=True)==0
    assert len(observed)==3
    assert len(recovered)==3


def _stuck_worker():
    import time
    time.sleep(600)


def test_real_stuck_cpu_worker_is_reaped_on_error():
    import multiprocessing as mp
    import time
    from astrolabe.protein_beam import controlled_pool
    order=[];started=time.monotonic()
    with pytest.raises(RuntimeError,match='abort real pool'):
        with controlled_pool(lambda:order.append('owner_stopped'),max_workers=1,mp_context=mp.get_context('spawn')) as pool:
            future=pool.submit(_stuck_worker)
            time.sleep(.2)
            raise RuntimeError('abort real pool')
    assert order==['owner_stopped'] and time.monotonic()-started<15
    assert future.done()


def test_dead_owned_socket_recovery_preserves_original_record(tmp_path):
    import socket,tempfile
    directory=Path(tempfile.mkdtemp(prefix='astrolabe-af3-'))
    path=directory/'owner.sock';sock=socket.socket(socket.AF_UNIX);sock.bind(str(path));sock.close()
    session=tmp_path/'services/previous';session.mkdir(parents=True)
    state=dict(pid=os.getpid(),pid_start_ticks='different-old-process',boot_id=lifecycle._boot_id(),
               directory_inode=directory.stat().st_ino,socket_inode=path.stat().st_ino,
               pid_namespace=Path('/proc/self/ns/pid').stat().st_ino,uid=os.getuid(),socket=str(path),status='ready')
    record=session/'lifecycle.json';record.write_text(json.dumps(state));original=record.read_bytes()
    lifecycle.recover_owned_services(tmp_path)
    assert record.read_bytes()==original and not directory.exists()
    assert json.loads((session/'recovery.json').read_text())['predictions_replayed']==0
    assert os.getpid()==state['pid']  # PID reuse never authorizes killing the current process.


def test_killed_coordinator_owner_exits_and_stale_socket_is_recoverable(tmp_path):
    import subprocess,time
    output=tmp_path/'job';ready=tmp_path/'ready.json'
    script=f'''
import json,os,time,sys
from pathlib import Path
from astrolabe.protein_beam import load_config
from astrolabe.evaluators import af3_lifecycle as lifecycle
lifecycle._owner_command=lambda config,socket:[sys.executable,'-u','-c',{FAKE!r},str(socket)]
owner=lifecycle.OwnedAF3(load_config({str(TASK)!r}),{str(output)!r},os.environ)
with owner as socket:
 Path({str(ready)!r}).write_text(json.dumps(dict(pid=owner.process.pid,socket=socket)))
 time.sleep(600)
'''
    coordinator=subprocess.Popen([sys.executable,'-c',script])
    try:
        deadline=time.monotonic()+15
        while not ready.exists() and time.monotonic()<deadline:
            assert coordinator.poll() is None
            time.sleep(.05)
        assert ready.exists()
        owner=json.loads(ready.read_text());coordinator.kill();coordinator.wait(timeout=3)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            identity=lifecycle._process_identity(owner['pid'])
            if identity is None or identity['state']=='Z':break
            time.sleep(.05)
        else:pytest.fail('Owned model outlived the killed coordinator')
        lifecycle.recover_owned_services(output)
        assert not Path(owner['socket']).exists()
    finally:
        if coordinator.poll() is None:
            coordinator.kill();coordinator.wait()


def test_sigint_delivered_to_background_thread_is_deferred_through_reap(config,tmp_path,monkeypatch):
    import signal,threading,time
    script=FAKE.replace("serve(lambda payload:payload,sys.argv[1])", """
import socket,time
sock=socket.socket(socket.AF_UNIX);sock.bind(sys.argv[1]);sock.listen();os.chmod(sys.argv[1],0o600)
mark('service_ready',socket=sys.argv[1]);time.sleep(600)
""")
    monkeypatch.setattr(lifecycle,'_owner_command',lambda config,socket:[sys.executable,'-u','-c',script,str(socket)])
    config.protein_beam.service.shutdown_timeout_s=.2
    owner=lifecycle.OwnedAF3(config,tmp_path,os.environ)
    done=threading.Event();background=threading.Thread(target=done.wait);background.start()
    original=owner._force_reap
    def reap_with_signal():
        signal.pthread_kill(background.ident,signal.SIGINT)
        time.sleep(.05)  # Signal handler runs while the owner is still alive.
        original()
    monkeypatch.setattr(owner,'_force_reap',reap_with_signal)
    # This test requires an interrupting caller. Other application tests install
    # the CLI's graceful-stop handler, which has different deliberate semantics.
    previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            with owner:pass
        assert owner.process.poll() is not None
        assert json.loads(owner.state_path.read_text())['status']=='shutdown_failed'
        assert not owner.socket_path.exists()
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        done.set();background.join(timeout=2)
