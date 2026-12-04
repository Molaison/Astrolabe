from __future__ import annotations

from types import SimpleNamespace

import pytest

from astrolabe.core import global_config
from astrolabe.mutators import proton_pottsmpnn as adapter


class _CloseableRunner:
    def __init__(self, config=None, *, name="runner"):
        self.config = config
        self.name = name
        self.closed = False

    def close(self):
        self.closed = True


def test_mutator_rejects_output_beyond_original_parent_budget(monkeypatch):
    mutator = adapter.ProtonPottsMPNNMutator(
        sequence_model_runner=_CloseableRunner(),
        criteria={
            "method": "greedy_energy_block",
            "infill_scope": "chain",
            "center_count": 0,
        },
        reference_sequence="AAAA",
        max_total_mutations=2,
    )
    features = {
        "binder_protomer": "P1",
        "binder_sequence": "AAAA",
        "fixed_positions": [],
        "criteria": {"forbidden_tokens": []},
    }
    output = {
        ("P1",): {
            "feature_dict": features,
            "selected": {
                "canonical_sequence": "CCCC",
                "extended_tokens": ["CYS", "CYS", "CYS", "CYS"],
                "final_potts_energy": -1.0,
            },
        }
    }
    global_config.reset()
    global_config.init_const("protomers", {"P1": SimpleNamespace(name="P1")})
    global_config.set_variable("mutation_num", 8)
    try:
        with pytest.raises(ValueError, match="original-parent mutation budget"):
            mutator.prepare_mutation_output(
                output,
                {"P1": SimpleNamespace(name="P1")},
                evaluation_scores=None,
                runtime_config=None,
            )
    finally:
        global_config.reset()
