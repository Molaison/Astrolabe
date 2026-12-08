"""Selected-backend contracts, without loading any scientific backend."""
import os
from pathlib import Path

import pytest

from astrolabe.config.backend_startup import validate_backend_settings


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









def test_native_asset_checks_use_effective_mode_and_default_child_directory(tmp_path, monkeypatch):
    from astrolabe.runtime.model_execution import execution_directory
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
