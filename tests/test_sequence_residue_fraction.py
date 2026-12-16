from __future__ import annotations

from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from astrolabe.config.loss_metadata import loss_index
from astrolabe.config.startup_validation import StartupValidationError, validate_startup_config
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.losses.base import LossEngine, loss_registry, use_loss_runtime_context
from astrolabe.losses.sequence import (
    sequence_edge_region_identity,
    sequence_region_identity,
    sequence_residue_fraction,
)


def _protein_protomer(seq: str) -> SimpleNamespace:
    return SimpleNamespace(
        type=ProtomerTypes.PROTEIN,
        sequence=seq,
        mutated_sequence=seq,
        length=len(seq),
    )


def _runtime_state(protomers: dict[str, SimpleNamespace]) -> global_config.RuntimeState:
    state = global_config.RuntimeState()
    state.get_owner("design_state").protomers = protomers
    return state


def _scores(names: list[str]) -> Scores:
    return Scores(
        names=list(names),
        overall=OverallScores(),
        artifacts=ScoreArtifacts(),
    )


def test_sequence_residue_fraction_whole_protomer_backwards_compatibility():
    # 1-based: 1:A 2:C 3:W 4:D 5:F 6:G 7:W 8:K -> 3 matches for {W, F} out of 8.
    state = _runtime_state({"A": _protein_protomer("ACWDFGWK")})
    with use_loss_runtime_context(state):
        assert sequence_residue_fraction(_scores(["A"]), "A", "W,F") == pytest.approx(3 / 8)
        assert sequence_residue_fraction(
            _scores(["A"]), "A", "W,F", positions=None
        ) == pytest.approx(3 / 8)


def test_sequence_residue_fraction_positions_indices_ranges_and_dedup():
    # 1-based: 1:A 2:C 3:W 4:D 5:F 6:G 7:W 8:K
    state = _runtime_state({"A": _protein_protomer("ACWDFGWK")})
    with use_loss_runtime_context(state):
        # Selected positions {1:A, 3:W, 5:F, 6:G, 7:W} -> 3 matches out of 5.
        assert sequence_residue_fraction(
            _scores(["A"]), "A", "W,F", positions="1,3,5-7"
        ) == pytest.approx(3 / 5)
        # Overlapping indices and ranges deduplicate to {1:A, 2:C, 3:W} -> 1 match out of 3.
        assert sequence_residue_fraction(
            _scores(["A"]), "A", "W", positions="3,1-3,3"
        ) == pytest.approx(1 / 3)


def test_sequence_residue_fraction_multi_protomer_positions_aggregation():
    # A (len 6): 1:A 2:C 3:D 4:E 5:F 6:G -> at {1,2,5,6}: A,C,F,G -> 1 match for {A,W}
    # B (len 8): 1:W 2:W 3:D 4:E 5:A 6:A 7:K 8:K -> at {1,2,5,6}: W,W,A,A -> 4 matches for {A,W}
    state = _runtime_state(
        {
            "A": _protein_protomer("ACDEFG"),
            "B": _protein_protomer("WWDEAAKK"),
        }
    )
    with use_loss_runtime_context(state):
        assert sequence_residue_fraction(
            _scores(["AB"]), "A,B", "A,W", positions="1,2,5-6"
        ) == pytest.approx(5 / 8)
        # Out of range for shorter protomer A (len 6) even though valid for B (len 8).
        with pytest.raises(ValueError, match="outside protomer 'A'"):
            sequence_residue_fraction(_scores(["AB"]), "A,B", "A,W", positions="1,7")


@pytest.mark.parametrize(
    "bad_positions",
    [
        "",
        "   ",
        "0",
        "-1",
        "5-3",
        "1-",
        "abc",
        "1,9",
        "1-9",
        [1, 2],
    ],
)
def test_sequence_residue_fraction_rejects_malformed_or_out_of_range_positions(bad_positions):
    state = _runtime_state({"A": _protein_protomer("ACDEFGHK")})
    with use_loss_runtime_context(state), pytest.raises(ValueError):
        sequence_residue_fraction(_scores(["A"]), "A", "A", positions=bad_positions)


def test_sequence_residue_fraction_positions_registry_loss_engine_and_startup():
    assert loss_index()["sequence_residue_fraction"].required_params == (
        "included_protomers",
        "residues",
    )
    assert loss_index()["sequence_residue_fraction"].optional_params == ("positions",)
    assert tuple(loss_registry.get_metadata("sequence_residue_fraction").optional_params) == (
        "positions",
    )

    cfg = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "loss": {
                "loss_terms": {
                    "whole": {
                        "_type": "sequence_residue_fraction",
                        "included_protomers": "A",
                        "residues": "W,F",
                    },
                    "pocket": {
                        "_type": "sequence_residue_fraction",
                        "included_protomers": "A",
                        "residues": "W,F",
                        "positions": "1,3,5-7",
                    },
                }
            },
        }
    )
    validate_startup_config(cfg, check_dependencies=False)

    state = _runtime_state({"A": _protein_protomer("ACWDFGWK")})
    ctx = global_config.build_runtime_context(state)
    engine = LossEngine(OmegaConf.to_container(cfg.loss, resolve=True), runtime_context=ctx)
    engine.setup("whole + pocket", None, None)

    eval_result = _scores(["A"])
    weighted, env = engine.compute_loss(eval_result, runtime_config={})
    assert env["whole"] == pytest.approx(3 / 8)
    assert env["pocket"] == pytest.approx(3 / 5)
    assert weighted == pytest.approx(3 / 8 + 3 / 5)

    # Updating the working sequence at a non-selected position only changes `whole`.
    state.get_owner("design_state").protomers["A"].mutated_sequence = "ACWDFGWW"
    weighted_after, env_after = engine.compute_loss(eval_result, runtime_config={})
    assert env_after["whole"] == pytest.approx(4 / 8)
    assert env_after["pocket"] == pytest.approx(3 / 5)
    assert weighted_after == pytest.approx(4 / 8 + 3 / 5)

    # Reusing the same Scores object refreshes `pocket` when a residue inside `positions` mutates.
    state.get_owner("design_state").protomers["A"].mutated_sequence = "FCWDFGWW"
    weighted_inside, env_inside = engine.compute_loss(eval_result, runtime_config={})
    assert env_inside["whole"] == pytest.approx(5 / 8)
    assert env_inside["pocket"] == pytest.approx(4 / 5)
    assert weighted_inside == pytest.approx(5 / 8 + 4 / 5)


def test_huge_out_of_range_positions_fail_before_range_expansion():
    state = _runtime_state(
        {
            "A": _protein_protomer("ACWDFGWK"),
            "B": _protein_protomer("ACWDFGWK"),
        }
    )
    with use_loss_runtime_context(state):
        with pytest.raises(ValueError, match="outside protomer 'A'"):
            sequence_residue_fraction(_scores(["A"]), "A", "W,F", positions="1-1000000000")
        with pytest.raises(ValueError, match="outside protomer length 8"):
            sequence_region_identity(_scores(["AB"]), "A,B", positions="1-1000000000")
        with pytest.raises(ValueError, match="outside protomer length 8"):
            sequence_edge_region_identity(
                _scores(["AB"]),
                edges="A>B,B>A",
                m_positions="1-1000000000",
                n_positions="1-2",
            )


@pytest.mark.parametrize(
    "bad_positions",
    [
        3,
        "5-3",
        "",
        "1-999",
        "1-1000000000",
    ],
)
def test_startup_validation_rejects_invalid_sequence_residue_fraction_positions(bad_positions):
    cfg = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "seqs": {"A": "ACWDFGWK"},
            "loss": {
                "loss_terms": {
                    "pocket": {
                        "_type": "sequence_residue_fraction",
                        "included_protomers": "A",
                        "residues": "W,F",
                        "positions": bad_positions,
                    },
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="positions"):
        validate_startup_config(cfg, check_dependencies=False)


def test_startup_validation_checks_shortest_included_protomer_and_handles_unresolved():
    cfg_multi = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "seqs": {"A": "ACWDFGWK", "B": "ACDE"},
            "loss": {
                "loss_terms": {
                    "pocket": {
                        "_type": "sequence_residue_fraction",
                        "included_protomers": "A,B",
                        "residues": "W,F",
                        "positions": "1-6",
                    },
                }
            },
        }
    )
    with pytest.raises(StartupValidationError, match="outside protomer 'B'"):
        validate_startup_config(cfg_multi, check_dependencies=False)

    cfg_unresolved_positions = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "seqs": {"A": "ACWDFGWK"},
            "loss": {
                "loss_terms": {
                    "pocket": {
                        "_type": "sequence_residue_fraction",
                        "included_protomers": "A",
                        "residues": "W,F",
                        "positions": "${oc.env:ASTROLABE_TEST_UNSET_POSITIONS}",
                    },
                }
            },
        }
    )
    validate_startup_config(
        cfg_unresolved_positions, check_dependencies=False, resolve_environment=False
    )

    cfg_unresolved_seq = OmegaConf.create(
        {
            "enable_pyrosetta": False,
            "seqs": {"A": "${oc.env:ASTROLABE_TEST_UNSET_SEQ}"},
            "loss": {
                "loss_terms": {
                    "pocket": {
                        "_type": "sequence_residue_fraction",
                        "included_protomers": "A",
                        "residues": "W,F",
                        "positions": "1-5",
                    },
                }
            },
        }
    )
    validate_startup_config(
        cfg_unresolved_seq, check_dependencies=False, resolve_environment=False
    )
