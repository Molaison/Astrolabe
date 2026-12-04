"""Selected-backend contracts, without loading any scientific backend."""
import os
from pathlib import Path

import pytest

from astrolabe.backend_startup import validate_backend_settings


EVALUATORS = (
    'alphafold3 rf3 alphafold2 esmfold esmfold2 chai1 boltz opendde protenix '
    'rhofold dummy sequence rosetta_crystal drfold2 numonomer zfold rnabpflow'
).split()
MUTATORS = (
    'mcmc pore_blocker_mcmc ligandmpnn grouped_ligandmpnn ProteinMPNN '
    'MultistateProteinMPNN multistate_proteinmpnn FarApartTiedMultitargetLigandMPNN '
    'far_apart_tied_multitarget_ligandmpnn dynamicmpnn surfdesign surfpro '
    'carbondesign esmif esm2 esm3 motifbreaker dplm xmix nampnn'
).split()
INITIALIZERS = 'random dplm aa_set mask_mix all_a pssm x_mix structure rfd3'.split()


def check(family, kind, options, *, check_paths=False):
    return validate_backend_settings(family, kind, options, path=f'{family}.{kind}', check_paths=check_paths)


@pytest.mark.parametrize('kind,options,field', [
    ('drfold2', {'experiments': ['bad'], 'repo_path': '/r', 'weights_path': '/w'}, 'experiments'),
    ('drfold2', {'num_cycles': 9, 'repo_path': '/r', 'weights_path': '/w'}, 'num_cycles'),
    ('numonomer', {'ftype': 'xyz', 'repo_path': '/r', 'weights_path': '/w'}, 'ftype'),
    ('numonomer', {'seed': 2**32, 'repo_path': '/r', 'weights_path': '/w'}, 'seed'),
    ('zfold', {'window': 49, 'repo_path': '/r', 'weights_path': '/w'}, 'window'),
    ('zfold', {'stru_feat_type': 'none', 'repo_path': '/r', 'weights_path': '/w'}, 'stru_feat_type'),
    ('zfold', {'repo_path': '/r', 'weights_path': '/w'}, 'lm_weights_path'),
    ('rnabpflow', {'num_timesteps': 1, 'repo_path': '/r', 'weights_path': '/w'}, 'num_timesteps'),
    ('rnabpflow', {'samples_per_sequence': 0, 'repo_path': '/r', 'weights_path': '/w'}, 'samples_per_sequence'),
    ('rnabpflow', {'device': 'cuda', 'repo_path': '/r', 'weights_path': '/w'}, 'device'),
    ('drfold2', {'multichain_mode': 'experimental', 'repo_path': '/r', 'weights_path': '/w'}, 'multichain_mode'),
    ('rf3', {}, 'repo_path'),
    ('rhofold', {}, 'checkpoint'),
    ('esmfold2', {'execution_mode': 'other'}, 'execution_mode'),
    ('opendde', {'execution_mode': 'other'}, 'execution_mode'),
])
def test_evaluator_invalid_field(kind, options, field):
    assert any(f'.{field}:' in e for e in check('evaluator', kind, options))


@pytest.mark.parametrize('options,field', [
    ({'num_samples': 0}, 'num_samples'),
    ({'num_recycles': -1}, 'num_recycles'),
    ({'refstructure_workers': 'bad'}, 'refstructure_workers'),
    ({'msa_cache': 'no'}, 'msa_cache'),
    ({'buckets': [512, 256]}, 'buckets'),
    ({'flash_attention_implementation': 'bad'}, 'flash_attention_implementation'),
])
def test_af3_coordinator_settings_fail_before_setup(options, field):
    assert any('.' + field + ':' in error for error in check('evaluator', 'alphafold3', options))


def test_native_child_checkpoint_uses_execution_cwd_not_parent(tmp_path, monkeypatch):
    parent = tmp_path / 'parent'; parent.mkdir()
    child = tmp_path / 'child'; child.mkdir()
    monkeypatch.chdir(parent)
    cfg = {'checkpoint': 'weights.pt', 'execution_cwd': str(child)}
    (child / 'weights.pt').touch()
    assert check('evaluator', 'rhofold', cfg, check_paths=True) == []
    (child / 'weights.pt').unlink()
    (parent / 'weights.pt').touch()
    assert any('.checkpoint:' in error for error in check('evaluator', 'rhofold', cfg, check_paths=True))
    cfg['execution_mode'] = 'in_process'
    assert check('evaluator', 'rhofold', cfg, check_paths=True) == []



def test_native_asset_checks_use_effective_mode_and_default_child_directory(tmp_path, monkeypatch):
    from astrolabe.model_execution import execution_directory
    parent = tmp_path / 'parent'; parent.mkdir()
    child = tmp_path / 'child'; child.mkdir()
    monkeypatch.chdir(parent)
    (parent / 'only_parent.pt').touch()
    cfg = {'checkpoint': 'only_parent.pt', 'execution_mode': None, 'execution_cwd': str(child)}
    monkeypatch.setenv('ASTROLABE_MODEL_EXECUTION', 'in_process')
    assert check('evaluator', 'rhofold', cfg, check_paths=True) == []
    monkeypatch.setenv('ASTROLABE_MODEL_EXECUTION', 'daemon')
    cfg.pop('execution_cwd')
    errors = check('evaluator', 'rhofold', cfg, check_paths=True)
    assert any(str(Path(execution_directory()) / 'only_parent.pt') in error for error in errors)
