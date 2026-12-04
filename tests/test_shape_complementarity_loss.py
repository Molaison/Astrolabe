from __future__ import annotations

from types import SimpleNamespace

import pytest

from astrolabe.losses import interaction
from astrolabe.losses import shape_complementarity


@pytest.mark.parametrize("strict", [False, True])
def test_spatial_failure_preserves_native_failure_handling(monkeypatch, strict):
    pose = SimpleNamespace(total_residue=lambda: 10, num_chains=lambda: 2)
    monkeypatch.setattr(interaction, "_require_pyrosetta", lambda: None)
    monkeypatch.setattr(interaction, "_isolate_chains", lambda *_: pose)
    monkeypatch.setattr(interaction, "ShapeComplementarityFilter", lambda: SimpleNamespace(
        jump_id=lambda _: None, use_rosetta_radii=lambda _: None, report_sm=lambda _: -1.0))
    monkeypatch.setattr(shape_complementarity, "supports_spatial_sc", lambda _: True)

    def fail(_):
        raise RuntimeError("No molecular surface dots")

    monkeypatch.setattr(shape_complementarity, "spatial_shape_complementarity", fail)
    if strict:
        with pytest.raises(ValueError, match="Invalid shape complementarity"):
            interaction._compute_shape_complementarity_between_chains(pose, "A", "B", strict=True)
    else:
        assert interaction._compute_shape_complementarity_between_chains(pose, "A", "B") == -1.0
