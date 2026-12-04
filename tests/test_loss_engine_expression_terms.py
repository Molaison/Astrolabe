from __future__ import annotations

import pathlib

import pytest

from astrolabe.evaluators.utils import StandardScores
from astrolabe.decision_context import attach_reference_gate_details
from astrolabe.decision_maker import Decisions
from astrolabe.losses.base import LossEngine
from astrolabe.structure_start import ReferenceGateResult


def test_active_loss_terms_skip_inactive_setup_and_entrance_computation() -> None:
    from astrolabe.evaluators.sequence import SequenceEvaluator
    from astrolabe.losses.base import loss_registry

    @loss_registry.register(name="__policy_secondary__", optional_params=[])
    def secondary(eval_result):
        return {name: 0.25 for name in eval_result.names}

    @loss_registry.register(name="__policy_structure__", optional_params=[])
    def spatial(eval_result):
        raise AssertionError("inactive structure loss must not run")

    engine = LossEngine({
        "loss_terms": {
            "secondary": {"_type": "__policy_secondary__"},
            "spatial": {"_type": "__policy_structure__"},
            "unavailable": {"_type": "__not_installed__"},
        },
        "expression_terms": {"spatial_gate": "spatial > 0"},
    })
    engine.setup("-secondary", None, None, active_loss_terms=["secondary"])
    result = SequenceEvaluator().evaluate({"AA": object()})
    score, detail = engine.compute_loss(result, {})
    assert score == -0.25
    assert detail["secondary"] == 0.25
    assert "spatial" not in detail
    assert "unavailable" not in engine.loss_specs
    context = engine.score_context_for_expressions(result, ["secondary <= 0.25"])
    assert engine.eval_condition(context, "secondary <= 0.25") is True
    with pytest.raises(ValueError, match="omitted.*spatial"):
        engine.score_context_for_expressions(result, ["spatial_gate"])


@pytest.mark.parametrize("field", [
    "weighted_score_expression", "early_stopping", "acceptance_threshold",
    "acceptance_gate", "prefix_early_stopping",
])
def test_active_loss_terms_reject_omitted_nested_expression_dependencies(field) -> None:
    engine = LossEngine({"loss_terms": {}, "expression_terms": {
        "inner": "iptm", "outer": "inner + 1",
    }})
    setup = dict(weighted_score_expression="plddt", early_stopping=None,
                 acceptance_threshold=None, active_loss_terms=["plddt"])
    setup[field] = "outer > 0"
    with pytest.raises(ValueError, match="omitted.*iptm"):
        engine.setup(**setup)


def test_explicit_empty_active_losses_do_not_parse_future_loss_config() -> None:
    from astrolabe.evaluators.sequence import SequenceEvaluator

    engine = LossEngine({"loss_terms": {"future": {"_type": "__not_installed__"}}})
    engine.setup("0.0", None, None, active_loss_terms=[])
    score, detail = engine.compute_loss(SequenceEvaluator().evaluate({"A": object()}), {})
    assert score == 0.0
    assert "future" not in detail
    with pytest.raises((KeyError, ValueError)):
        engine.setup("0.0", None, None, active_loss_terms=None)


def test_compute_loss_does_not_evaluate_unused_expression_terms() -> None:
    engine = LossEngine(
        {
            "loss_terms": {},
            "expression_terms": {
                "globin_rog": "0.395 * (A_length ** 0.6) + 7.257",
                "shape_penalty": "globin_rog + binder_rog",
                "pair_min_iptm": "min(AB.iptm, AC.iptm)",
            },
        },
        validate_config=False,
    )
    engine.setup(
        weighted_score_expression="-shape_penalty",
        early_stopping=None,
        acceptance_threshold="binder_rog <= globin_rog + 3",
        validate_config=False,
    )
    engine._extract_scores_with_registry = lambda _eval_result: ({}, {"binder_rog": 8.0})  # type: ignore[method-assign]
    engine._default_expression_symbols = lambda: {"A_length": 100.0}  # type: ignore[method-assign]

    class _EvalResult:
        names = ["A"]
        complex_paths = {"A": pathlib.Path("pred.cif")}

    score, detail = engine.compute_loss(_EvalResult(), runtime_config=None)

    assert isinstance(score, float)
    assert "shape_penalty" in detail
    assert "globin_rog" in detail
    assert "pair_min_iptm" not in detail


def test_acceptance_gate_requires_terms_outside_weighted_score() -> None:
    engine = LossEngine({"loss_terms": {}}, validate_config=False)
    engine.setup(
        weighted_score_expression="iptm + plddt",
        early_stopping=None,
        acceptance_threshold=None,
        acceptance_gate="target_ligand_in_target_pocket >= 0.8",
        validate_config=False,
    )
    engine._extract_scores_with_registry = lambda _eval_result: (  # type: ignore[method-assign]
        {},
        {
            "iptm": 0.7,
            "plddt": 0.8,
            "target_ligand_in_target_pocket": 0.75,
        },
    )

    class _EvalResult:
        names = ["AB"]
        complex_paths = {"AB": pathlib.Path("pred.cif")}

    score, detail = engine.compute_loss(_EvalResult(), runtime_config=None)

    assert score == 1.5
    assert detail["target_ligand_in_target_pocket"] == 0.75
    assert engine.passes_acceptance_gate(detail) is False
    detail["target_ligand_in_target_pocket"] = 0.8
    assert engine.passes_acceptance_gate(detail) is True


def test_compute_loss_evaluates_loss_terms_referenced_inside_expression_terms() -> None:
    engine = LossEngine(
        {
            "loss_terms": {},
            "expression_terms": {
                "pair_min_iptm": "min(AB.iptm, AC.iptm)",
            },
        },
        validate_config=False,
    )
    engine.setup(
        weighted_score_expression="pair_min_iptm",
        early_stopping=None,
        acceptance_threshold=None,
        validate_config=False,
    )

    eval_result = StandardScores(
        names=["AB", "AC"],
        plddt={"AB": [0.8], "AC": [0.7]},
        iptm={"AB": [0.4], "AC": [0.6]},
        complex_paths={
            "AB": pathlib.Path("ab.cif"),
            "AC": pathlib.Path("ac.cif"),
        },
    )

    score, detail = engine.compute_loss(eval_result, runtime_config=None)

    assert score == 0.4
    assert detail["pair_min_iptm"] == 0.4
    assert detail["AB"]["iptm"] == 0.4
    assert detail["AC"]["iptm"] == 0.6


def test_reference_gate_context_preserves_oligo_attribute_access() -> None:
    engine = LossEngine(
        {
            "loss_terms": {},
            "expression_terms": {
                "pair_min_iptm": "min(AB.iptm, AC.iptm)",
                "min_reference_tmscore": "min(AB.reference_tmscore, AC.reference_tmscore)",
            },
        },
        validate_config=False,
    )
    engine.setup(
        weighted_score_expression="pair_min_iptm + min_reference_tmscore",
        early_stopping=None,
        acceptance_threshold=None,
        validate_config=False,
    )

    eval_result = StandardScores(
        names=["AB", "AC"],
        plddt={"AB": [0.8], "AC": [0.7]},
        iptm={"AB": [0.4], "AC": [0.6]},
        complex_paths={
            "AB": pathlib.Path("ab.cif"),
            "AC": pathlib.Path("ac.cif"),
        },
    )
    runtime_config = {
        "reference_gate_result": ReferenceGateResult(
            gate_active=True,
            score=0.88,
            threshold=0.85,
            passed=True,
            comparisons={},
            per_oligo_tmscore={"AB": 0.91, "AC": 0.88},
        )
    }

    score, detail = engine.compute_loss(eval_result, runtime_config=runtime_config)

    assert score == 1.28
    assert detail["pair_min_iptm"] == 0.4
    assert detail["min_reference_tmscore"] == 0.88
    assert detail["AB"]["iptm"] == 0.4
    assert detail["AB"]["reference_tmscore"] == 0.91
    assert detail["AC"]["iptm"] == 0.6
    assert detail["AC"]["reference_tmscore"] == 0.88


def test_reference_gate_details_preserve_early_stopping_dotted_oligos() -> None:
    engine = LossEngine(
        {
            "loss_terms": {},
            "expression_terms": {
                "pair_min_iptm": "min(AB.iptm, AC.iptm)",
                "min_reference_tmscore": "min(AB.reference_tmscore, AC.reference_tmscore)",
            },
        },
        validate_config=False,
    )
    engine.setup(
        weighted_score_expression="pair_min_iptm + min_reference_tmscore",
        early_stopping="pair_min_iptm >= 0.4 and min_reference_tmscore >= 0.85",
        acceptance_threshold=None,
        validate_config=False,
    )

    eval_result = StandardScores(
        names=["AB", "AC"],
        plddt={"AB": [0.8], "AC": [0.7]},
        iptm={"AB": [0.4], "AC": [0.6]},
        complex_paths={
            "AB": pathlib.Path("ab.cif"),
            "AC": pathlib.Path("ac.cif"),
        },
    )
    runtime_config = {
        "reference_gate_result": ReferenceGateResult(
            gate_active=True,
            score=0.88,
            threshold=0.85,
            passed=True,
            comparisons={},
            per_oligo_tmscore={"AB": 0.91, "AC": 0.88},
        )
    }

    _score, detail = engine.compute_loss(eval_result, runtime_config=runtime_config)
    merged = attach_reference_gate_details(detail, runtime_config)
    merged = Decisions._merge_default_score_details(eval_result, merged)

    assert engine.is_early_stopping(merged) is True
    assert merged["AB"].iptm == 0.4
    assert merged["AB"].reference_tmscore == 0.91


def test_reference_gate_details_override_stale_reference_scores() -> None:
    eval_result = StandardScores(
        names=["AB"],
        plddt={"AB": [0.8]},
        complex_paths={"AB": pathlib.Path("ab.cif")},
    )
    detail = {
        "reference_tmscore": 0.81,
        "reference_gate_passed": 1.0,
        "AB": {"reference_tmscore": 0.81},
    }
    runtime_config = {
        "reference_gate_result": ReferenceGateResult(
            gate_active=True,
            score=0.79,
            threshold=0.87,
            passed=False,
            comparisons={},
            per_oligo_tmscore={"AB": 0.79},
        )
    }

    merged = attach_reference_gate_details(detail, runtime_config)
    merged = Decisions._merge_default_score_details(eval_result, merged)

    assert merged["reference_tmscore"] == 0.79
    assert merged["reference_gate_passed"] == 0.0
    assert merged["reference_tmscore_threshold"] == 0.87
    assert merged["AB"]["reference_tmscore"] == 0.79
