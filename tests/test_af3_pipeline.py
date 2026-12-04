"""Real adapter, fake device completion: test async ownership without importing AF3."""
from concurrent.futures import Future,ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
import sys,threading,time
import pytest
from astrolabe.inference_pipeline import Pending,PipelineExecutor,Stage
from astrolabe.evaluators.af3_pipeline import stage_factory
from astrolabe.evaluators.inference_service import call,serve_staged

def factory(monkeypatch,dispatch):
 name='astrolabe.evaluators.wrappers.alphafold3'
 monkeypatch.setitem(sys.modules,name,SimpleNamespace(service_model_settings=lambda c:{'fixed':True}))
 runner=SimpleNamespace(_model_config=SimpleNamespace(global_config=SimpleNamespace()),
   _device=SimpleNamespace(platform='gpu'),
   inference_stages=lambda key:[Stage('af3_model','gpu',lambda value:dispatch(value,key)),Stage('af3_materialize','cpu',lambda value:value+1)])
 return stage_factory(runner,object())
def request(value,key=1):return dict(model='alphafold3',settings={'fixed':True},cyclic_asym_ids=[],cyclic_relative_patches=[],features=value,rng_key=key,identity={'seed':key})
def test_rpc_validation_error_recovery_and_shutdown_waits_for_device(monkeypatch,tmp_path):
 completion=Future();dispatched=threading.Event();socket=tmp_path/'service.sock'
 def dispatch(value,key):dispatched.set();return Pending(value,completion)
 stages=factory(monkeypatch,dispatch)
 with ExitStack() as stack:
  pools={name:stack.enter_context(ThreadPoolExecutor(max_workers=n)) for name,n in [('cpu',2),('gpu',1),('io',2)]}
  callers=stack.enter_context(ThreadPoolExecutor(max_workers=3));pipeline=PipelineExecutor(pools,max_pending=2,on_event=None)
  owner=callers.submit(serve_staged,stages,socket,pipeline,max_pending=2)
  deadline=time.monotonic()+3
  while not socket.exists() and not owner.done() and time.monotonic()<deadline:time.sleep(.005)
  try:
   with pytest.raises(RuntimeError,match='settings'):call(socket,dict(request(2),settings={}))
   good=callers.submit(call,socket,request(5));assert dispatched.wait(3)
   shutdown=callers.submit(call,socket,{'type':'shutdown'})
   assert not shutdown.done() and not good.done()
  finally:completion.set_result(None)
  assert good.result(timeout=3)==6;assert shutdown.result(timeout=3) is None;owner.result(timeout=3)
  assert not socket.exists()


def test_disconnected_validation_client_does_not_stop_owner(tmp_path):
 import pickle
 from multiprocessing.connection import Client
 closed=threading.Event();checked=threading.Event();socket=tmp_path/'service.sock'
 def stages(payload):
  if payload.get('bad'):
   checked.set();assert closed.wait(3);raise ValueError('invalid request')
  return [Stage('result','cpu',lambda item:dict(item,value=7))]
 with ExitStack() as stack:
  pools={name:stack.enter_context(ThreadPoolExecutor(max_workers=1)) for name in ['cpu','io']}
  owner_pool=stack.enter_context(ThreadPoolExecutor(max_workers=1));pipeline=PipelineExecutor(pools,on_event=None)
  owner=owner_pool.submit(serve_staged,stages,socket,pipeline)
  deadline=time.monotonic()+3
  while not socket.exists() and not owner.done() and time.monotonic()<deadline:time.sleep(.005)
  connection=Client(str(socket),family='AF_UNIX');connection.send_bytes(pickle.dumps({'bad':True},protocol=5))
  assert checked.wait(3);connection.close();closed.set()
  try:assert call(socket,{})==7
  finally:assert call(socket,{'type':'shutdown'}) is None
  owner.result(timeout=3)


@pytest.fixture
def af3_broker(monkeypatch):
 """CPU admission double, including shared request-capacity lifetime."""
 from contextlib import contextmanager
 from astrolabe import model_execution
 class Broker:
  socket_path='/synthetic/af3-broker'
  def __init__(self):self.active=[];self.events=[]
  @contextmanager
  def lease(self,**fields):
   entry=SimpleNamespace(token=str(len(self.events)),**fields)
   self.active.append(entry);self.events.append(('enter',entry))
   try:yield entry
   finally:self.active.remove(entry);self.events.append(('exit',entry))
  def register_model(self,*args,**kwargs):pass
  @property
  def phase(self):return self.active[-1].phase
 broker=Broker()
 monkeypatch.setattr(model_execution,'_resource_client',lambda:broker)
 return broker


def synthetic_runner(broker, completion=None, *, fail=None):
 from astrolabe.evaluators.wrappers.alphafold3 import ModelRunner
 import numpy as np
 calls=[]
 class DeviceOnly:
  __module__='jax.synthetic_af3'
  shape=(2,)
  def __init__(self,value):self.value=value
  def __array__(self,dtype=None):
   assert broker.phase=='finalize','raw output was materialized before finalize'
   return np.asarray(self.value,dtype=dtype)
 class Runner(ModelRunner):
  def __init__(self):
   super().__init__(SimpleNamespace(global_config=SimpleNamespace()),
                    SimpleNamespace(platform='gpu',id=2),'unused')
   self.__dict__['model_params']={'__meta__':{'__identifier__':np.asarray([1],dtype=np.uint8)}}
   self.__dict__['_model']=object()
  def prepare_features(self,batch):
   assert broker.phase=='prepare';calls.append('features')
   if fail=='prepare':raise ValueError('prepare failed')
   return batch
  def upload_features(self,batch):
   assert broker.phase=='prepare';calls.append('upload');return batch
  def run_model(self,batch,key):
   assert broker.phase=='infer';calls.append(('model',tuple(key)))
   if fail=='infer':raise ValueError('infer failed')
   return {'raw':DeviceOnly(batch)}
  def materialize_result(self,raw):
   assert broker.phase=='finalize';calls.append('materialize')
   if fail=='finalize':raise ValueError('finalize failed')
   return {'coordinates':np.asarray(raw['raw'],dtype=np.float32),'__identifier__':b'native'}
  def extract_structures(self,batch,result,target_name):
   assert broker.phase=='finalize';calls.append(('extract',target_name))
   return [dict(sample=0,target=target_name),dict(sample=1,target=target_name)]
 return Runner(),calls


def patch_transfers(monkeypatch,broker,completion=None):
 from astrolabe.evaluators.wrappers import alphafold3 as wrapper
 import numpy as np
 def upload(value,device):
  assert broker.phase=='prepare'
  return value
 monkeypatch.setattr(wrapper.jax,'device_put',upload)
 def wait(value):
  if isinstance(value,dict) and 'raw' in value:
   assert broker.phase=='infer'
   if completion is not None:completion.result(timeout=5)
  else:assert broker.phase=='prepare'
  return value
 monkeypatch.setattr(wrapper.jax,'block_until_ready',wait)
 monkeypatch.setattr(wrapper.jax.random,'PRNGKey',lambda seed:np.asarray([0,seed],dtype=np.uint32))


@pytest.mark.parametrize('failure',['prepare','infer','finalize'])
def test_af3_stage_failure_does_not_leak_capacity(monkeypatch,af3_broker,failure):
 import numpy as np
 runner,calls=synthetic_runner(af3_broker,fail=failure)
 patch_transfers(monkeypatch,af3_broker)
 with pytest.raises(ValueError,match=failure+' failed'):
  runner.run_inference([1,2],np.asarray([0,7]))
 assert not af3_broker.active
 if failure!='finalize':assert 'materialize' not in calls


def test_facade_preserves_seed_and_sample_order_and_extracts_in_owner(monkeypatch):
 from contextlib import nullcontext
 from astrolabe.evaluators import alphafold3 as facade
 from astrolabe.utils import af3_compat
 calls=[]
 monkeypatch.setattr(af3_compat,'request_ccd',lambda _:object())
 monkeypatch.setattr(facade.featurisation,'featurise_input',lambda **kw:[{'seed':19},{'seed':7}])
 monkeypatch.setattr(facade,'allow_all_x_protein_chains_during_featurisation',lambda _:nullcontext())
 monkeypatch.setattr(facade.jax,'local_devices',lambda **kw:pytest.fail('coordinator initialized a device'))
 def infer(batch,seed,name):
  calls.append((batch['seed'],seed,name))
  return [f'{seed}-sample0',f'{seed}-sample1']
 runner=SimpleNamespace(run_inference_and_extract_for_seed=infer)
 fold=SimpleNamespace(rng_seeds=[19,7],user_ccd=None,name='ordered')
 result=facade.AlphaFold3Evaluator.predict_structure(fold,runner,None)
 assert calls==[(19,19,'ordered'),(7,7,'ordered')]
 assert [(r.seed,r.inference_results) for r in result]==[(19,['19-sample0','19-sample1']),(7,['7-sample0','7-sample1'])]


def test_native_infer_marker_survives_forwarded_transport_id(monkeypatch):
    from astrolabe.evaluators import af3_pipeline
    events = []
    monkeypatch.setattr(af3_pipeline, 'mark', lambda event, **fields: events.append((event, fields)))
    monkeypatch.setitem(sys.modules, 'astrolabe.evaluators.wrappers.alphafold3',
                        SimpleNamespace(service_model_settings=lambda _: {'fixed': True}))
    completion = Future()
    runner = SimpleNamespace(_device=SimpleNamespace(platform='gpu'),
        _model_config=SimpleNamespace(global_config=SimpleNamespace()),
        inference_stages=lambda key: [Stage('af3_model', 'gpu', lambda value: Pending(value, completion)),
                                     Stage('af3_materialize', 'cpu', lambda value: value + 1)])
    stages = af3_pipeline.evaluator_stages(runner, {})
    item = stages.prepare(dict(request(4, 7), request_id=19))
    pending = stages.execute(item)
    assert [event for event, _ in events] == ['gpu_start']
    completion.set_result(None)
    pending.completion()
    assert stages.finalize(pending.value) == 5
    assert [event for event, _ in events] == ['gpu_start', 'gpu_end']
    assert all(fields['stage'] == 'infer' and fields['request_id'] == 19 for _, fields in events)


@pytest.mark.parametrize('pipeline', [False, True])
def test_adaptive_service_with_broker_rejects_before_model_loading(monkeypatch, pipeline):
    from astrolabe.evaluators import af3_service, af3_lifecycle, runtime_stages

    monkeypatch.setenv('ASTROLABE_RESOURCE_SOCKET', '/unused/resource.sock')
    monkeypatch.setattr(af3_lifecycle, 'guard_owner_parent', lambda: None)
    monkeypatch.setattr(af3_service, 'load_service_config', lambda _: {
        '_service_adaptive': {'enabled': True, 'max_concurrency': 6}})
    monkeypatch.setattr(af3_service, 'load_runner',
                        lambda _: pytest.fail('Rejected service must not load its model'))
    monkeypatch.setattr(runtime_stages, 'DirectKernel',
                        lambda *a, **kw: pytest.fail('Rejected service must not construct a kernel'))
    with pytest.raises(RuntimeError, match='resource broker.*not qualified'):
        af3_service.main(['--socket', 'unused', '--config', 'unused'] +
                         (['--pipeline'] if pipeline else []))


def test_numeric_bundle_rejects_malformed_descriptor_and_symlink(tmp_path):
    import json
    import numpy as np
    from astrolabe.evaluators.numeric_buffers import read_bundle, write_bundle

    bundle = tmp_path / 'bundle'
    write_bundle(bundle, [np.arange(3, dtype='i4'), np.arange(2, dtype='i4')])
    manifest_path = bundle / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['value']['items'][1]['offset'] = 4
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_bundle(bundle)
    link = tmp_path / 'linked'
    link.symlink_to(bundle, target_is_directory=True)
    with pytest.raises(ValueError):
        read_bundle(link)
