from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle, threading, time
import pytest
from astrolabe.evaluators.af3_pool import DaemonPool, process_pool_handler
from astrolabe.evaluators.inference_service import call,serve


def _ready(*sockets):
    deadline = time.monotonic() + 3
    while not all(socket.exists() for socket in sockets) and time.monotonic() < deadline:
        time.sleep(.005)
    assert all(socket.exists() for socket in sockets)


def test_numeric_failure_retains_bundle_and_quarantines_without_replay(tmp_path):
    import numpy as np
    from astrolabe.evaluators.inference_service import json_call
    from astrolabe.evaluators.af3_buffers import BufferHandler, infer, prepare_namespace, cleanup_namespace

    socket = tmp_path / 'owner.sock'
    root = prepare_namespace(socket)
    seen = []
    def predict(request):
        seen.append(request)
        raise RuntimeError('simulated model failure')

    with ThreadPoolExecutor(1) as workers:
        owner = workers.submit(serve, BufferHandler(predict, root), socket, 1, transport='json')
        _ready(socket)
        try:
            for message in ('simulated model failure', 'quarantined'):
                with pytest.raises(RuntimeError, match=message):
                    infer(socket, {'model': 'alphafold3', 'rng_seed': 7},
                          {'features': {'x': np.arange(3)}})
            assert len(seen) == 1
            assert len(list(root.iterdir())) == 2
        finally:
            json_call(socket, {'type': 'shutdown'})
            owner.result(5)
            assert cleanup_namespace(socket) == str(root)
            # Test-only disposal, after all simulated work is confirmed ended.
            import shutil
            shutil.rmtree(root)


def test_json_ingress_rejects_bad_frames_without_stopping_owner(tmp_path, monkeypatch):
    import json
    from multiprocessing.connection import Client
    from types import SimpleNamespace
    from astrolabe.evaluators import inference_service as rpc

    def forbidden(*args, **kwargs):
        raise AssertionError('JSON ingress must not unpickle')

    monkeypatch.setattr(rpc, 'pickle', SimpleNamespace(loads=forbidden, dumps=forbidden))
    socket = tmp_path / 'owner.sock'
    seen = []

    def predict(request):
        seen.append(request)
        return {'accepted': request['model']}

    bad_frames = (
        pickle.dumps({'model': 'alphafold3'}, protocol=5),
        b'{"model":',
        b'[]',
        b'{"model":NaN}',
        b'[' * 1100 + b'0' + b']' * 1100,
        b'x' * (rpc._JSON_LIMIT + 1),
    )
    with ThreadPoolExecutor(1) as workers:
        owner = workers.submit(rpc.serve, predict, socket, 1, transport='json')
        _ready(socket)
        try:
            for frame in bad_frames:
                with Client(str(socket), family='AF_UNIX') as connection:
                    try:
                        connection.send_bytes(frame)
                    except BrokenPipeError:
                        assert len(frame) > rpc._JSON_LIMIT
                    else:
                        assert json.loads(connection.recv_bytes()) == {
                            'ok': False, 'error': 'Invalid inference control frame'}
                assert not seen and not owner.done()
            assert rpc.json_call(socket, {'model': 'alphafold3'}) == {'accepted': 'alphafold3'}
            assert len(seen) == 1
        finally:
            if not owner.done():
                rpc.json_call(socket, {'type': 'shutdown'})
            owner.result(5)


@pytest.mark.parametrize('mismatch', [False, True])
def test_opaque_child_failure_or_header_mismatch_quarantines_without_replay(tmp_path, mismatch):
    from astrolabe.evaluators.inference_service import _OPAQUE, _opaque_exchange

    child, broker = tmp_path / 'child.sock', tmp_path / 'broker.sock'
    seen = []

    def predict(request):
        seen.append(request)
        raise ValueError('child failed')

    pool = DaemonPool([child], on_event=lambda *args, **kwargs: None)
    with ThreadPoolExecutor(2) as workers:
        child_owner = workers.submit(serve, predict, child, 1)
        _ready(child)
        broker_owner = workers.submit(serve, pool, broker, 2)
        _ready(broker)
        try:
            request = {'model': 'alphafold3', 'identity': {'case': 2 if mismatch else 1}}
            frame = {_OPAQUE: 1, 'kind': 'predict', 'model': 'alphafold3',
                     'operation': None, 'identity': {'case': 1}, 'root_request_id': None,
                     'body': pickle.dumps(request, protocol=5)}
            with pytest.raises(RuntimeError, match='header/body mismatch' if mismatch else 'child failed'):
                _opaque_exchange(broker, frame)
            with pytest.raises(RuntimeError, match='quarantined'):
                call(broker, {'model': 'alphafold3', 'identity': {'case': 3}}, opaque=True)
            snapshot = call(broker, {'type': 'describe_snapshot'})
            assert snapshot['quarantined'] and snapshot['completed'] == [0]
            assert snapshot['failed'] == [1] and len(seen) == (0 if mismatch else 1)
        finally:
            call(broker, {'type': 'shutdown'})
            broker_owner.result(5)
            call(child, {'type': 'shutdown'})
            child_owner.result(5)

@pytest.mark.parametrize('startup_failure',[False,True])
def test_lazy_expansion_keeps_resident_owner_available_and_never_replays(monkeypatch,startup_failure):
    from astrolabe.runtime import evaluation
    monkeypatch.delenv('ASTROLABE_RESOURCE_SOCKET',raising=False)
    monkeypatch.setattr(evaluation.EvaluatorInferController,'start',lambda self:None)
    starting=threading.Event();release=threading.Event();seen=[];loads=[]
    def load(index):
        loads.append(index);starting.set()
        assert release.wait(5)
        if startup_failure:raise RuntimeError('startup failed')
        return dict(index=index,socket=str(Path('b').resolve()),pid=2)
    def invoke(backend,request):
        seen.append((Path(backend).name,request['seed']))
        return request['seed']
    pool=process_pool_handler(['a','deferred-b','deferred-c'],
        adaptive=dict(enabled=True,max_concurrency=3),owners=[{}, {}, {}],
        backend_loader=load,invoke=invoke,on_event=lambda *a,**kw:None)
    try:
        assert pool.describe_snapshot()['resident_owner_count']==1
        assert pool.predict({'seed':0})==0 and loads==[]
        pool.controller.limit=2
        with ThreadPoolExecutor(2) as threads:
            expanding=threads.submit(pool.predict,{'seed':1})
            try:
                assert starting.wait(3) and pool.controller.warming==1
                # Capacity2 is not reported as two loaded models during startup.
                assert pool.describe_snapshot()['resident_owner_count']==1
                assert threads.submit(pool.predict,{'seed':2}).result(3)==2
            finally:release.set()
            if startup_failure:
                with pytest.raises(RuntimeError,match='startup failed'):expanding.result(3)
                with pytest.raises(RuntimeError,match='quarantined'):pool.predict({'seed':3})
            else:
                assert expanding.result(3)==1
                assert pool.describe_snapshot()['resident_owner_count']==2
        assert loads==[1] and pool.controller.warming==0
        assert seen==[('a',0),('a',2)]+([] if startup_failure else [('b',1)])
    finally:release.set();pool.close()


def test_process_pool_waits_for_first_completion_and_never_replays_unknown_failure(monkeypatch):
    from astrolabe.runtime import evaluation
    monkeypatch.delenv('ASTROLABE_RESOURCE_SOCKET',raising=False)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    cls=evaluation.EvaluatorInferController;now=[0.0]
    monkeypatch.setattr(cls,'start',lambda self:None)
    monkeypatch.setattr(evaluation,'EvaluatorInferController',lambda settings,**kw:cls(settings,clock=lambda:now[0],**kw))
    entered=threading.Event();release=threading.Event();seen=[]
    def invoke(backend,request):
        seen.append(backend);entered.set();assert release.wait(5)
        raise EOFError('outcome unknown')
    handler=process_pool_handler(['a','b','c'],adaptive=dict(enabled=True,max_concurrency=3,
        memory_per_request_bytes=100,memory_reserve_bytes=10),invoke=invoke,on_event=lambda *a,**kw:None)
    try:
        with ThreadPoolExecutor(2) as workers:
            first=workers.submit(handler.predict,{'seed':7})
            assert entered.wait(3)
            second=workers.submit(handler.predict,{'seed':11})
            try:
                with handler.controller._cv:assert handler.controller._cv.wait_for(lambda:handler.controller.ready==1,timeout=3)
                now[0]=10
                handler.controller.observe([dict(index=0,uuid='GPU-pool-test',total_bytes=1000,
                    free_bytes=900,utilization=10,processes=[])],sampled_at=10)
                assert handler.controller.limit==1 and handler.controller.completed==0 and len(seen)==1
            finally:release.set()
            with pytest.raises(EOFError):first.result(3)
            with pytest.raises(RuntimeError,match='quarantined'):second.result(3)
        with pytest.raises(RuntimeError,match='quarantined'):handler.adaptive_control(enabled=False,reset=True)
        assert handler.pending==[0,0,0] and sum(handler.failed)==1 and len(seen)==1
    finally:release.set();handler.close()
