from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import json
import math
import numpy as np
import pytest
from branching_test_support import native_control_assets
from astrolabe.protein_beam import METRICS, select_beam, load_config
from astrolabe.protein_beam_inputs import preserve_fixed_target_homology

pytestmark = pytest.mark.usefixtures("native_control_assets")


def candidate(i,seq,score):
    return dict(id=i,sequence=seq,score=score,status='done',metrics={m:0.2 for m in METRICS})


def completed_native(output,cfg,task):
    from astrolabe.protein_beam_budget import claim_call
    from astrolabe.protein_beam_contract import native_artifact_manifest

    if cfg.protein_beam.get('af3_call_budget') and task.get('af3_call_token'):
        claim_call(cfg.protein_beam.af3_call_budget, task)
    directory=Path(output)/'candidates'/f"{task['id']:06d}"
    directory.mkdir(parents=True,exist_ok=True)
    snapshot=directory/'scores.pkl'
    snapshot.write_bytes(f"scores-{task['id']}-{task.get('attempt',1)}".encode())
    structure=Path(output)/'workers'/f"fixture-{task['id']}"/'structures'/f"step_{task['id']:03d}_AB_model.cif"
    structure.parent.mkdir(parents=True,exist_ok=True)
    structure.write_text(f"data_fixture_{task['id']}_{task.get('attempt',1)}\n")
    value=dict(task,status='done',score=float(task['id']),
               metrics={m:0.2 for m in METRICS},holes={},geometry={},
               snapshot=str(snapshot),structure_path=str(structure))
    value['native_artifacts']=native_artifact_manifest(value)
    (directory/'result.json').write_text(json.dumps(value))
    return value


def test_invalid_or_incomplete_metrics_fail():
    c=candidate(0,'AA',1)
    c['metrics']['interface_holes']=math.nan
    with pytest.raises(ValueError): select_beam([c],1)
    del c['metrics']['interface_holes']
    with pytest.raises(KeyError): select_beam([c],1)


def test_budget_lineage_resume_and_contract_preservation(monkeypatch,tmp_path):
    # A coordinator can share its process with a component that imported Torch.
    # Completed recovery must accept the real captured CPU/CUDA-seed schema.
    pytest.importorskip("torch")
    from concurrent.futures import Future
    import astrolabe.protein_beam as beam
    cfg=load_config(str(Path(__file__).parent / 'data/protein_beam/02_fixture.yaml'))
    homology = tmp_path / "target.json"
    homology.write_text('{"sequences": []}')
    cfg.homologies = {"B": f"{homology}:B"}
    calls=[]
    def task(t):
        calls.append(t.copy())
        if t['kind']=='proposal':
            # Fixture stand-in to exercise coordinator identity, not a protein method.
            s=list(t['sequence']);s[t['id']%len(s)]='ACDEFGHIKLMNPQRSTVWY'[t['id']%20]
            return dict(t,sequence=''.join(s))
        return completed_native(tmp_path/'beam',cfg,t)
    class Pool:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def submit(self,func,t=None):
            if func is beam._worker_ready:
                f=Future();f.set_result(func());return f
            f=Future();f.set_result(task(t));return f
    monkeypatch.setattr(beam,'ProcessPoolExecutor',Pool)
    state=beam.run_beam(cfg,tmp_path/'beam','unused',workers=3,in_flight=3)
    assert state['budget_complete'] and len(state['records'])==7
    assert [r['id'] for r in state['records']]==list(range(7))
    assert all(r['parent_id']<r['id'] for r in state['records'][1:])
    assert len({r['sequence'] for r in state['records']})==7
    count=len(calls)
    assert beam.run_beam(cfg,tmp_path/'beam','unused',workers=3,in_flight=1,resume=True)['status']=='complete'
    assert len(calls)==count
    changed=deepcopy(cfg);changed.seed+=1
    with pytest.raises(ValueError,match='changed'): beam.run_beam(changed,tmp_path/'beam','unused',resume=True)
    homology.write_text('{"sequences": [], "changed": true}')
    with pytest.raises(ValueError, match="changed"):
        beam.run_beam(cfg, tmp_path / "beam", "unused", resume=True)
    assert len(calls) == count



@pytest.mark.parametrize("extra", [
    {"unexpected": 1},
    {"torch": [1, 2], "torch_seed": 7},
    {"torch": [1, 2], "torch_seed": 7, "cuda_seed": 7, "cuda": []},
    {"torch": [-1], "torch_seed": 7, "cuda_seed": 7},
    {"torch": [1], "torch_seed": "7", "cuda_seed": 7},
])
def test_completed_control_rng_rejects_foreign_or_incomplete_schema(extra):
    from astrolabe.model_execution import capture_random_state
    from astrolabe.protein_beam_recovery import _validate_control_rng
    rng = capture_random_state()
    base = {name: rng[name] for name in ("python", "numpy")}
    with pytest.raises(ValueError, match="RNG"):
        _validate_control_rng(dict(base, **extra))


def test_completed_control_rng_validation_preserves_live_state():
    from astrolabe.model_execution import capture_random_state
    from astrolabe.protein_beam_recovery import _validate_control_rng
    torch = pytest.importorskip("torch")
    initialized = torch.cuda.is_initialized()
    before = capture_random_state()
    _validate_control_rng(before)
    assert capture_random_state() == before
    assert torch.cuda.is_initialized() == initialized


def test_unknown_native_attempt_is_not_replayed_and_cost_is_retained(monkeypatch,tmp_path):
    from concurrent.futures import Future
    import json
    import astrolabe.protein_beam as beam
    from astrolabe.design.runtime import OutcomeUnknown
    from omegaconf import open_dict
    cfg=load_config(str(Path(__file__).parent / 'data/protein_beam/02_fixture.yaml'))
    cfg.protein_beam.max_evaluations=3
    output=tmp_path/'search';old_socket=tmp_path/'old-owner.sock';old_socket.write_text('live marker')
    with open_dict(cfg.protein_beam):
        cfg.protein_beam.af3_call_budget=dict(
            ledger=str(output/'af3_calls.json'),scope='fixture',max_total=3,max_per_case=3)
    attempts=[];fail=[True]
    def task(t):
        if t['kind']=='proposal':
            sequence=list(t['sequence']);sequence[t['id']]='ACDEFGHIKLMNPQRSTVWY'[t['id']]
            return dict(t,sequence=''.join(sequence))
        attempts.append(t['id'])
        if t['id']==2 and fail[0]:
            from astrolabe.protein_beam_budget import claim_call
            claim_call(cfg.protein_beam.af3_call_budget,t)
            fail[0]=False;raise RuntimeError('injected interruption')
        return completed_native(output,cfg,t)
    class Pool:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def submit(self,func,t=None):
            if func is beam._worker_ready:
                f=Future();f.set_result(func());return f
            f=Future()
            try:f.set_result(task(t))
            except Exception as e:f.set_exception(e)
            return f
    monkeypatch.setattr(beam,'ProcessPoolExecutor',Pool)
    with pytest.raises(RuntimeError,match='injected'):beam.run_beam(cfg,output,str(old_socket))
    with pytest.raises(RuntimeError,match='explicit'):beam.run_beam(cfg,output,'new-owner',resume=True)
    with pytest.raises(RuntimeError,match='still exists'):beam.run_beam(cfg,output,'new-owner',resume=True,retry_interrupted=True)
    old_socket.unlink()
    with pytest.raises(OutcomeUnknown,match='no verified terminal'):
        beam.run_beam(cfg,output,'new-owner',resume=True,retry_interrupted=True)
    assert attempts==[0,1,2]
    state=json.loads((output/'beam_state.json').read_text())
    assert state['records'][2]['status'] in {'pending','running'}
    assert not (output/'candidates/000002/result.json').exists()
    ledger=json.loads(Path(cfg.protein_beam.af3_call_budget.ledger).read_text())
    assert {entry['status'] for entry in ledger['entries'].values()}=={'issued'}
    assert {entry['candidate_id'] for entry in ledger['entries'].values()}=={0,1,2}


def test_unknown_attempt_ignores_retry_flag_without_owner_terminal(monkeypatch,tmp_path):
    from concurrent.futures import Future
    import json
    import astrolabe.protein_beam as beam
    from astrolabe.design.runtime import OutcomeUnknown
    from omegaconf import open_dict
    cfg=load_config(str(Path(__file__).parent / 'data/protein_beam/02_fixture.yaml'))
    cfg.protein_beam.max_evaluations=3
    output=tmp_path/'search';old=tmp_path/'owner1.sock';new=tmp_path/'owner2.sock'
    with open_dict(cfg.protein_beam):
        cfg.protein_beam.af3_call_budget=dict(
            ledger=str(output/'af3_calls.json'),scope='fixture',max_total=3,max_per_case=3)
    old.write_text('owner1');attempts=[];failures=[2]
    def task(t):
        if t['kind']=='proposal':
            sequence=list(t['sequence']);sequence[t['id']]='ACDEFGHIKLMNPQRSTVWY'[t['id']]
            return dict(t,sequence=''.join(sequence))
        attempts.append(t['id'])
        if t['id']==2 and failures[0]:
            from astrolabe.protein_beam_budget import claim_call
            claim_call(cfg.protein_beam.af3_call_budget,t)
            failures[0]-=1;raise RuntimeError('injected repeated interruption')
        return completed_native(output,cfg,t)
    class Pool:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def submit(self,func,t=None):
            if func is beam._worker_ready:
                f=Future();f.set_result(func());return f
            f=Future()
            try:f.set_result(task(t))
            except Exception as e:f.set_exception(e)
            return f
    monkeypatch.setattr(beam,'ProcessPoolExecutor',Pool)
    with pytest.raises(RuntimeError,match='interruption'):beam.run_beam(cfg,output,str(old))
    old.unlink();new.write_text('owner2')
    with pytest.raises(OutcomeUnknown,match='no verified terminal'):
        beam.run_beam(cfg,output,str(new),resume=True,retry_interrupted=True)
    state=json.loads((output/'beam_state.json').read_text())
    assert state['records'][2]['status'] in {'pending','running'}
    assert not (output/'candidates/000002/result.json').exists()
    with pytest.raises(OutcomeUnknown,match='no verified terminal'):
        beam.run_beam(cfg,output,'owner3',resume=True)
    with pytest.raises(OutcomeUnknown,match='no verified terminal'):
        beam.run_beam(cfg,output,'owner3',resume=True,retry_interrupted=True)
    assert attempts==[0,1,2]
    ledger=json.loads(Path(cfg.protein_beam.af3_call_budget.ledger).read_text())
    assert {entry['status'] for entry in ledger['entries'].values()}=={'issued'}
    assert {entry['candidate_id'] for entry in ledger['entries'].values()}=={0,1,2}


def test_fixed_target_retains_insertions_headers_gaps_and_templates(tmp_path):
    raw=dict(id='B',sequence='ACD',unpairedMsa='>query full header\nACD\n>hit species\nAqCD\n>gap\nA--\n',
             pairedMsa='>query\nACD\n',templates=[dict(mmcif='template bytes',queryIndices=[0,2],templateIndices=[4,8])])
    p=tmp_path/'input.json';p.write_text(json.dumps(dict(sequences=[dict(protein=raw)])))
    target=SimpleNamespace(sequence='ACD',length=3,mutable_mask=np.zeros(3,dtype=bool))
    cfg=SimpleNamespace(homologies={'B':str(p)+':B'})
    preserve_fixed_target_homology(cfg,target)
    assert target._homology['unpairedMsa']==raw['unpairedMsa']
    assert target._homology['pairedMsa']==raw['pairedMsa']
    assert target._homology['templates'][0].query_to_template_map=={0:4,2:8}
    assert target._homology_seq=='ACD'


def test_target_sequence_or_mutability_mismatch_fails(tmp_path):
    p=tmp_path/'input.json';p.write_text(json.dumps(dict(sequences=[dict(protein=dict(id='B',sequence='ACD'))])))
    cfg=SimpleNamespace(homologies={'B':str(p)+':B'})
    target=SimpleNamespace(sequence='AAA',length=3,mutable_mask=np.zeros(3,dtype=bool))
    with pytest.raises(ValueError,match='sequence differs'):preserve_fixed_target_homology(cfg,target)
    target.mutable_mask[0]=True
    with pytest.raises(ValueError,match='fully fixed'):preserve_fixed_target_homology(cfg,target)


def test_unmapped_target_ptms_cannot_be_silently_omitted():
    target=SimpleNamespace(sequence='ACD',length=3,mutable_mask=np.zeros(3,dtype=bool))
    cfg=SimpleNamespace(homologies={'B':dict(modifications=[dict(ptmType='SEP',ptmPosition=1)])})
    with pytest.raises(ValueError,match='PTMs'):preserve_fixed_target_homology(cfg,target)
