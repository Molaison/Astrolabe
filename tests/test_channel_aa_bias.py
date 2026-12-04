from __future__ import annotations

import math

import pytest

from astrolabe.mutators.channel_bias import build_channel_aa_bias

def test_build_channel_aa_bias_uses_default_channel_profiles() -> None:
    payload = build_channel_aa_bias(
        pore_lining_residues=["A10", "A11"],
        extracellular_mouth_residues=["A12"],
    )

    assert payload["mode"] == "multiplicative"
    assert payload["bias_AA"] == ""
    assert payload["omit_AA_per_residue"] == {
        "A10": "ACGMPW",
        "A11": "ACGMPW",
        "A12": "ACGMPW",
    }

    pore_bias = payload["bias_AA_per_residue"]["A10"]
    mouth_bias = payload["bias_AA_per_residue"]["A12"]

    assert pore_bias["S"] == pytest.approx(math.exp(1.0 / 0.3))
    assert pore_bias["T"] == pytest.approx(math.exp(1.0 / 0.3))
    assert pore_bias["N"] == pytest.approx(math.exp(1.0 / 0.3))
    assert pore_bias["Q"] == pytest.approx(math.exp(1.0 / 0.3))
    assert pore_bias["Y"] == pytest.approx(math.exp(-0.6 / 0.3))
    assert pore_bias["V"] == pytest.approx(math.exp(-0.3 / 0.3))
    assert pore_bias["I"] == pytest.approx(math.exp(-0.3 / 0.3))
    assert pore_bias["L"] == pytest.approx(math.exp(-0.3 / 0.3))
    assert pore_bias["F"] == pytest.approx(math.exp(-0.3 / 0.3))
    assert pore_bias["K"] == pytest.approx(math.exp(-0.6 / 0.3))
    assert pore_bias["R"] == pytest.approx(math.exp(-0.6 / 0.3))
    assert pore_bias["H"] == pytest.approx(math.exp(-0.6 / 0.3))
    assert pore_bias["D"] == pytest.approx(math.exp(-0.6 / 0.3))
    assert pore_bias["E"] == pytest.approx(math.exp(-0.6 / 0.3))

    assert mouth_bias == pore_bias
