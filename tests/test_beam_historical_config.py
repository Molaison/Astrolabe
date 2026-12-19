"""Compatibility at saved Beam config boundaries, never at live dispatch."""
import hashlib
import json

import pytest
from omegaconf import OmegaConf

from astrolabe.design import configured_refinement as cr
from astrolabe.design.refinement_finalization import _historical_search_settings
from astrolabe.design.repeats import RepeatRun
from astrolabe.design.types import key_for


def _pair(path):
    cfg = OmegaConf.create({"search": {
        "algorithm": "beam", "width": 2, "proposals_per_parent": 1,
        "max_evaluations": 16, "execution": {"mode": "isolated"},
    }})
    new = cr._canonical_config(cfg, RepeatRun(0, 1, 7, path), cr._search_settings(cfg))
    old = OmegaConf.create(OmegaConf.to_container(new))
    for key in cr.BEAM_OPTION_FIELDS:
        del old.search[key]
    OmegaConf.save(old, path / "config.yaml")
    return old, new


def test_default_beam_resume_preserves_original_identity(tmp_path):
    old, new = _pair(tmp_path)
    new.search.resume = True
    original = (tmp_path / "config.yaml").read_bytes()
    assert cr._validate_persisted_scientific_config(new) == cr._scientific_config_payload(old)
    assert (tmp_path / "config.yaml").read_bytes() == original
    assert new.search.selection_rule == "score"


@pytest.mark.parametrize("key,value", [
    ("selection_rule", "min_hamming_niching"), ("max_stagnant_generations", 3),
    ("width", 3), ("stagnation_ancestor_rescue", True),
])
def test_resume_still_rejects_changed_science(tmp_path, key, value):
    _, new = _pair(tmp_path)
    new.search[key] = value
    with pytest.raises(ValueError, match="Scientific configuration changed"):
        cr._validate_persisted_scientific_config(new)


def test_partial_options_are_not_the_old_format(tmp_path):
    old, new = _pair(tmp_path)
    old.search.selection_rule = "score"
    OmegaConf.save(old, tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="Scientific configuration changed"):
        cr._validate_persisted_scientific_config(new)


@pytest.mark.parametrize("owner", ["native_refinement", "archived_refinement"])
def test_finalize_only_retired_beam_owner(owner):
    cfg = OmegaConf.create({"search": {
        "algorithm": "branching", "owner": owner, "max_evaluations": 16,
        "execution": {"mode": "isolated"}, "proposal_cap": 7,
    }})
    original = OmegaConf.to_yaml(cfg)
    settings, routing = _historical_search_settings(cfg)
    assert settings.algorithm.value == "beam" and settings.proposal_cap == 7
    assert routing == {"algorithm": "branching", "owner": owner}
    assert OmegaConf.to_yaml(cfg) == original
    with pytest.raises(ValueError):
        cr._search_settings(cfg)
    cfg.search.owner = "unknown"
    with pytest.raises(ValueError, match="Unsupported historical"):
        _historical_search_settings(cfg)


def test_root_import_verifies_source_digest_before_default_alignment(tmp_path, monkeypatch):
    from astrolabe.design import refinement_worker
    from astrolabe.design.runtime import ContractConflict

    old, new = _pair(tmp_path)
    path = tmp_path / "worker" / "root" / "receipt.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{}")
    new.root_prediction_receipt = str(path)
    new.out_dir = str(tmp_path / "fresh")
    digest = hashlib.sha256((tmp_path / "config.yaml").read_bytes()).hexdigest()
    (tmp_path / "provenance.json").write_text(json.dumps({"config": {"sha256": digest}}))
    assets = cr._SelectedAssetManifest((), ())
    monkeypatch.setattr(cr, "_read_asset_manifest", lambda _: assets)
    receipt = {"scoring_identity": "wrong"}
    monkeypatch.setattr(refinement_worker, "read_root_prediction", lambda _: (receipt, None, b"{}"))

    def verify():
        cr._prepare_root_prediction_import(new, cr._search_settings(new), assets, None,
                                           frozen_plan=None, sample_plan=None)

    with pytest.raises(ContractConflict, match="not bound"):
        verify()
    receipt["scoring_identity"] = key_for((
        "astrolabe.configured-refinement.protocol/v3",
        key_for(("astrolabe.configured-refinement.scientific/v1", cr._scientific_config_payload(old))),
        cr._asset_manifest_identity(assets),
    )).digest
    # The old wire format now passes configuration comparison and reaches the
    # independent evaluator evidence check. Empty manifests must still fail.
    with pytest.raises(ContractConflict, match="assets cannot be content-verified"):
        verify()
    new.search.min_beam_hamming = 2
    with pytest.raises(ContractConflict, match="prediction/input configuration changed"):
        verify()
