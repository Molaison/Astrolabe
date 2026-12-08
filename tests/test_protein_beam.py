from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import json
import math
import numpy as np
import pytest
from branching_test_support import native_control_assets
from astrolabe.design.beam.protein_beam import METRICS, select_beam, load_config
from astrolabe.design.beam.protein_beam_inputs import preserve_fixed_target_homology

pytestmark = pytest.mark.usefixtures("native_control_assets")


def candidate(i,seq,score):
    return dict(id=i,sequence=seq,score=score,status='done',metrics={m:0.2 for m in METRICS})


def completed_native(output,cfg,task):
    from astrolabe.design.beam.protein_beam_budget import claim_call
    from astrolabe.design.beam.protein_beam_contract import native_artifact_manifest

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
