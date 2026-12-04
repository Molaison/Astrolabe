from __future__ import annotations

import hashlib


from pathlib import Path

from types import SimpleNamespace

import pytest

from astrolabe.core.folding_input import Input, ProteinChain, Template

from astrolabe.pre_eval_hooks.af3_antibody_msa_cache import (
    apply_af3_antibody_msa_cache_hook,
)



ANTIBODY_SEQUENCE = "AAAAAA"

AB_TARGET_SEQUENCE = "M" * 129

AC_TARGET_SEQUENCE = "K" * 112

FRAMEWORK_MSA = f">query\n{ANTIBODY_SEQUENCE}\n>hit1\nAAAATA\n"

AB_TARGET_MSA = f">target\n{AB_TARGET_SEQUENCE}\n>target_hit\n{AB_TARGET_SEQUENCE}\n"

AC_TARGET_MSA = f">target\n{AC_TARGET_SEQUENCE}\n>target_hit\n{AC_TARGET_SEQUENCE}\n"

def _chain(
    chain_id: str,
    sequence: str,
    *,
    unpaired_msa: str = "",
    paired_msa: str = "",
    templates=None,
) -> ProteinChain:
    return ProteinChain(
        id=chain_id,
        sequence=sequence,
        ptms=[],
        unpaired_msa=unpaired_msa,
        paired_msa=paired_msa,
        templates=templates or [],
    )

def _input(name: str, chains: list[ProteinChain]) -> Input:
    return Input(name=name, chains=chains, rng_seeds=[0])

def _sha256_text(value: str | None) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()

def _target_b_templates():
    return [Template(mmcif="target_b", query_to_template_map={0: 0})]

def _target_c_templates():
    return [Template(mmcif="target_c", query_to_template_map={0: 0})]

def _semantic_protomers(
    *,
    antibody_sequence: str = ANTIBODY_SEQUENCE,
    b_sequence: str = AB_TARGET_SEQUENCE,
    c_sequence: str = AC_TARGET_SEQUENCE,
    b_msa: str = AB_TARGET_MSA,
    c_msa: str = AC_TARGET_MSA,
    b_templates=None,
    c_templates=None,
) -> dict[str, SimpleNamespace]:
    b_templates = _target_b_templates() if b_templates is None else b_templates
    c_templates = _target_c_templates() if c_templates is None else c_templates
    return {
        "A": SimpleNamespace(
            sequence=antibody_sequence,
            mutated_sequence=antibody_sequence,
            homology={},
        ),
        "B": SimpleNamespace(
            sequence=b_sequence,
            mutated_sequence=b_sequence,
            homology={"unpairedMsa": b_msa, "templates": b_templates},
        ),
        "C": SimpleNamespace(
            sequence=c_sequence,
            mutated_sequence=c_sequence,
            homology={"unpairedMsa": c_msa, "templates": c_templates},
        ),
    }

def _ab_ac_inputs():
    ab_target = _chain(
        "B",
        AB_TARGET_SEQUENCE,
        unpaired_msa=AB_TARGET_MSA,
        paired_msa="target-paired",
        templates=_target_b_templates(),
    )
    ac_target = _chain(
        "B",
        AC_TARGET_SEQUENCE,
        unpaired_msa=AC_TARGET_MSA,
        paired_msa="target-paired-c",
        templates=_target_c_templates(),
    )
    return {
        "AB": _input(
            "AB",
            [
                _chain(
                    "A",
                    ANTIBODY_SEQUENCE,
                    unpaired_msa=FRAMEWORK_MSA,
                    paired_msa="seed-paired",
                    templates=[
                        Template(mmcif="data_template", query_to_template_map={0: 10, 1: 11})
                    ],
                ),
                ab_target,
            ],
        ),
        "AC": _input("AC", [_chain("A", ANTIBODY_SEQUENCE), ac_target]),
    }, ab_target, ac_target

def _cfg(cache_dir: Path) -> dict:
    return {
        "enabled": True,
        "chain_ids": ["A"],
        "max_residue_differences": 4,
        "cache_dir": str(cache_dir),
    }


def test_ab_ac_inputs_share_chain_a_cache_and_keep_targets_by_object(tmp_path: Path):
    inputs, ab_target, ac_target = _ab_ac_inputs()

    updated, reports, _cache = apply_af3_antibody_msa_cache_hook(
        inputs,
        _cfg(tmp_path / "cache"),
        output_dir=tmp_path / "raw" / "alphafold3",
        semantic_protomers=_semantic_protomers(),
    )

    assert updated["AB"].chains[1].id == "B"
    assert updated["AC"].chains[1].id == "B"
    assert updated["AB"].chains[1].unpaired_msa == ab_target.unpaired_msa
    assert updated["AC"].chains[1].unpaired_msa == ac_target.unpaired_msa
    assert updated["AB"].chains[1].templates == ab_target.templates
    assert updated["AC"].chains[1].templates == ac_target.templates
    assert updated["AB"].chains[1].paired_msa == ""
    assert updated["AC"].chains[1].paired_msa == ""
    hit_chain = updated["AC"].chains[0]
    assert isinstance(hit_chain, ProteinChain)
    assert hit_chain.unpaired_msa == ">query\nAAAAAA\n>hit1\nAAAATA\n"
    assert hit_chain.paired_msa == ""
    assert hit_chain.templates
    assert reports["AB"][0]["action"] == "seed"
    assert reports["AC"][0]["action"] == "hit"
    assert reports["AC"][0]["distance"] == 0
    assert reports["AB"][-1]["semantic_state"] == "AB"
    assert reports["AB"][-1]["semantic_chain_ids"] == ["A", "B"]
    assert reports["AB"][-1]["physical_chain_ids"] == ["A", "B"]
    assert reports["AB"][-1]["physical_to_semantic_mapping"] == {"A": "A", "B": "B"}
    assert reports["AB"][-1]["target_physical_chain_id"] == "B"
    assert reports["AB"][-1]["target_length"] == 129
    assert reports["AB"][-1]["target_sequence_sha256"] == _sha256_text(AB_TARGET_SEQUENCE)
    assert reports["AC"][-1]["semantic_state"] == "AC"
    assert reports["AC"][-1]["semantic_chain_ids"] == ["A", "C"]
    assert reports["AC"][-1]["physical_chain_ids"] == ["A", "B"]
    assert reports["AC"][-1]["physical_to_semantic_mapping"] == {"A": "A", "B": "C"}
    assert reports["AC"][-1]["semantic_target_id"] == "C"
    assert reports["AC"][-1]["target_physical_chain_id"] == "B"
    assert reports["AC"][-1]["target_length"] == 112
    assert reports["AC"][-1]["target_sequence_sha256"] == _sha256_text(AC_TARGET_SEQUENCE)
    assert (
        reports["AB"][-1]["target_unpaired_msa_sha256"]
        != reports["AC"][-1]["target_unpaired_msa_sha256"]
    )

def test_af3_antibody_msa_cache_rejects_semantic_target_payload_swap(
    tmp_path: Path,
):
    inputs, _ab_target, _ac_target = _ab_ac_inputs()
    inputs["AC"] = _input(
        "AC",
        [
            inputs["AC"].chains[0],
            _chain(
                "B",
                AC_TARGET_SEQUENCE,
                unpaired_msa=AB_TARGET_MSA,
                templates=_target_b_templates(),
            ),
        ],
    )

    with pytest.raises(ValueError, match="semantic target C unpaired MSA SHA256 mismatch"):
        apply_af3_antibody_msa_cache_hook(
            inputs,
            _cfg(tmp_path / "cache"),
            output_dir=tmp_path / "raw" / "alphafold3",
            semantic_protomers=_semantic_protomers(),
        )
