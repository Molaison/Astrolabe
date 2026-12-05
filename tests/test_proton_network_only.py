"""Network-only contracts, using AST-extracted solvers and inert runners.

The reused solver vocabulary is deliberately a toy: its HIS token does not
represent native HIS-S. Native microstate restrictions are checked separately
on the adapter criteria, without loading a checkpoint or geometry backend.
"""

from __future__ import annotations

import pytest


def preference(i: int, j: int, *, aa_j: str = "LYS", quality: float = 1.0):
    return {
        "i": i,
        "j": j,
        "aa_i": "HIS",
        "aa_j": aa_j,
        "quality": quality,
    }








    # A proposal is not AF3 acceptance: the outer neutral-preference gate is separate.
















class _CloseableRunner:
    def __init__(self, config=None):
        self.config = config
        self.closed = False

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    ("current", "designed"),
    [
        pytest.param("AAAA", "HKRA", id="more-than-two-edits"),
        pytest.param("HKAA", "HKGA", id="edit-outside-matching-pair"),
        pytest.param("AAAA", "HRAA", id="wrong-cation-role"),
        pytest.param("AAAA", "HGAA", id="unrelated-aa-at-pair-endpoint"),
    ],
)
def test_output_guard_rejects_edits_outside_one_exact_geometry_pair(
    monkeypatch, current, designed
):
    from types import SimpleNamespace

    from astrolabe.core import global_config
    from astrolabe.mutators.proton_pottsmpnn import ProtonPottsMPNNMutator

    mutator = ProtonPottsMPNNMutator(
        sequence_model_runner=_CloseableRunner(), network_only=True
    )
    # Keep the ordinary budget permissive so the independent pair guard rejects.
    monkeypatch.setattr(mutator, "_mutation_budget", lambda: 8)
    tokens = {"A": "ALA", "H": "HIS-S", "K": "LYS", "R": "ARG", "G": "GLY"}
    features = {
        "binder_protomer": "P1", "binder_chain": "A",
        "binder_sequence": current, "fixed_positions": [],
        "criteria": {**mutator.criteria,
                     "network_pair_preferences": [preference(0, 1)]},
    }
    selected = {
        "canonical_sequence": designed,
        "extended_tokens": [tokens[aa] for aa in designed],
        "final_potts_energy": -1.0,
    }
    output = {("P1",): {"feature_dict": features, "selected": selected}}
    global_config.reset()
    global_config.init_const("protomers", {"P1": SimpleNamespace(name="P1")})
    try:
        with pytest.raises(ValueError, match="network_only.*supported.*pair"):
            mutator.prepare_mutation_output(
                output, global_config.protomers, evaluation_scores=None,
                runtime_config=None,
            )
        assert mutator.last_mutation_telemetry["oligos"] == {}
        assert selected["canonical_sequence"] == designed
    finally:
        global_config.reset()
