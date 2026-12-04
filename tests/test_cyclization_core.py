from __future__ import annotations

import pytest

from astrolabe.core.cyclization import (
    parse_cyclization,
    resolve_pos,
    resolve_cyclization_bond_specs,
)


def test_parse_cyclization_signal_mode_rejects_invalid_value() -> None:
    with pytest.raises(
        ValueError,
        match="Invalid cyclization.signal_mode='bad'",
    ):
        parse_cyclization({"head_to_tail": True, "signal_mode": "bad"})


def test_resolve_cyclization_bond_specs_requires_order_for_generic() -> None:
    spec = parse_cyclization(
        {
            "bonds": [
                {
                    "a": {"proto": "A", "pos": 2, "atom": "CA"},
                    "b": {"proto": "A", "pos": 7, "atom": "CB"},
                }
            ]
        }
    )
    assert spec is not None
    with pytest.raises(ValueError, match="must define `order` explicitly"):
        resolve_cyclization_bond_specs(
            spec,
            protomer_lengths={"A": 8},
            require_order_for_generic=True,
        )


@pytest.mark.parametrize(
    ("raw_pos", "length", "expected"),
    [
        ("nterm+4", 12, 5),
        ("NTERM+4", 12, 5),
        ("cterm-4", 12, 8),
        ("c_term-4", 12, 8),
        (" begin +2 ", 12, 3),
        ("last-3", 12, 9),
    ],
)
def test_resolve_pos_accepts_terminal_anchor_offsets(
    raw_pos: str,
    length: int,
    expected: int,
) -> None:
    assert resolve_pos(raw_pos, length=length) == expected
