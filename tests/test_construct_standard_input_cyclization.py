from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.utils.base import construct_standard_input


@dataclass
class _ProtomerStub:
    sequence: str
    mutated_sequence: str
    type: ProtomerTypes = ProtomerTypes.PROTEIN
    ptm_dict: dict[int, str] = field(default_factory=dict)
    homology: dict[str, object] = field(default_factory=dict)


def _init_test_state(*, cyclization: dict, protomers: dict[str, _ProtomerStub]) -> None:
    global_config.reset()
    global_config.init_const("protomers", protomers)
    global_config.init_const("cyclization", cyclization)


@pytest.mark.parametrize(
    "after_sequence,pending_sequence",
    [("GGGG", None), ("GG", None), ("GGGGGG", None), ("GGGG", "GGGG")],
)
def test_construct_standard_input_preserves_legacy_and_pending_sequences(
    after_sequence, pending_sequence, caplog,
):
    protomer = _ProtomerStub(sequence="ACDE", mutated_sequence=after_sequence)
    _init_test_state(cyclization=None, protomers={"A": protomer})
    if pending_sequence is not None:
        protomer.components = ["binder"]
        global_config.init_const(
            "segments", {"binder": SimpleNamespace(pending_sequence=pending_sequence)},
        )

    with caplog.at_level("DEBUG"):
        result = construct_standard_input(["A"], seed=73)["A"]

    assert [(chain.id, chain.sequence) for chain in result.chains] == [("A", after_sequence)]
    assert protomer.sequence == "ACDE"
    assert protomer.mutated_sequence == after_sequence
    assert result.rng_seeds == [73]
    reconstruction = len(after_sequence) != 4 or pending_sequence is not None
    assert ("whole-sequence reconstruction" in caplog.text) is reconstruction


@pytest.mark.parametrize("signal_mode", ["index_only", "both"])
def test_construct_standard_input_never_emits_relative_patches_for_cross_chain_bonds(
    signal_mode: str,
) -> None:
    _init_test_state(
        cyclization={
            "signal_mode": signal_mode,
            "bonds": [
                {
                    "a": {"proto": "A", "pos": 2, "atom": "CA"},
                    "b": {"proto": "B", "pos": 3, "atom": "CB"},
                    "order": "single",
                }
            ],
        },
        protomers={
            "A": _ProtomerStub(sequence="ACDE", mutated_sequence="ACDE"),
            "B": _ProtomerStub(sequence="FGHI", mutated_sequence="FGHI"),
        },
    )

    result = construct_standard_input(["AB"], seed=13)["AB"]

    assert result.cyclic_chain_ids is None
    assert result.cyclic_relative_patches is None
    if signal_mode == "both":
        assert result.bonded_atom_pairs == [(("A", 2, "CA"), ("B", 3, "CB"))]
    else:
        assert result.bonded_atom_pairs is None


@pytest.mark.parametrize("signal_mode", ["bond_only", "both"])
def test_construct_standard_input_requires_generic_order_when_bond_signals_enabled(
    signal_mode: str,
) -> None:
    _init_test_state(
        cyclization={
            "signal_mode": signal_mode,
            "bonds": [
                {
                    "a": {"proto": "A", "pos": 2, "atom": "CA"},
                    "b": {"proto": "A", "pos": 7, "atom": "CB"},
                }
            ],
        },
        protomers={"A": _ProtomerStub(sequence="ABCDEFGH", mutated_sequence="ABCDEFGH")},
    )

    with pytest.raises(ValueError, match="must define `order` explicitly"):
        construct_standard_input(["A"], seed=19)


def test_construct_standard_input_supports_anchor_offset_positions() -> None:
    _init_test_state(
        cyclization={
            "signal_mode": "both",
            "bonds": [
                {
                    "a": {"proto": "A", "pos": "nterm+4", "atom": "NZ"},
                    "b": {"proto": "A", "pos": "cterm-3", "atom": "CG"},
                    "order": "single",
                    "offset_window": 1,
                }
            ],
        },
        protomers={"A": _ProtomerStub(sequence="ABCDEFGHIJKL", mutated_sequence="ABCDEFGHIJKL")},
    )

    result = construct_standard_input(["A"], seed=23)["A"]

    assert result.bonded_atom_pairs == [(("A", 5, "NZ"), ("A", 9, "CG"))]
    assert result.cyclic_relative_patches is not None
    assert len(result.cyclic_relative_patches) == 1


def test_construct_standard_input_highfold_cycpoem_encoding_emits_full_matrix_patches() -> None:
    _init_test_state(
        cyclization={
            "signal_mode": "both",
            "encoding": {"mode": "highfold_cycpoem", "scope": "all_bonds"},
            "bonds": [
                {
                    "a": {"proto": "A", "pos": 2, "atom": "SG"},
                    "b": {"proto": "A", "pos": 7, "atom": "SG"},
                    "order": "single",
                },
                {
                    "a": {"proto": "A", "pos": 4, "atom": "SG"},
                    "b": {"proto": "A", "pos": 8, "atom": "SG"},
                    "order": "single",
                },
            ],
        },
        protomers={"A": _ProtomerStub(sequence="ABCDEFGH", mutated_sequence="ABCDEFGH")},
    )

    result = construct_standard_input(["A"], seed=29)["A"]

    assert result.bonded_atom_pairs == [
        (("A", 2, "SG"), ("A", 7, "SG")),
        (("A", 4, "SG"), ("A", 8, "SG")),
    ]
    assert result.cyclic_relative_patches is not None
    assert len(result.cyclic_relative_patches) == 1
    patch = result.cyclic_relative_patches[0]
    assert len(patch.offsets) == 64
    by_pair = {
        (entry.residue_i, entry.residue_j): entry.offset for entry in patch.offsets
    }
    assert by_pair[(1, 8)] == -1
    assert by_pair[(2, 7)] == -1
    assert by_pair[(7, 2)] == 1
