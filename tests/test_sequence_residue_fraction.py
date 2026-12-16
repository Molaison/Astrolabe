from __future__ import annotations

from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from astrolabe.config.loss_metadata import loss_index
from astrolabe.config.startup_validation import validate_startup_config
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.losses.base import LossEngine, loss_registry, use_loss_runtime_context
from astrolabe.losses.sequence import sequence_residue_fraction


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
