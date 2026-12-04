from __future__ import annotations

import numpy as np
import pytest

from astrolabe.evaluators.utils import ComplexPoses
import astrolabe.selectors.interface as interface_module
from astrolabe.selectors.interface import InterfacePositionSelector


class _Residue:
    def __init__(
        self,
        atoms: dict[str, tuple[float, float, float]],
        *,
        protein: bool = True,
    ):
        self._atoms = {
            name: np.array(coord, dtype=float)
            for name, coord in atoms.items()
        }
        self._names = list(self._atoms)
        self._protein = protein

    def is_protein(self) -> bool:
        return self._protein

    def has(self, atom_name: str) -> bool:
        return atom_name in self._atoms

    def xyz(self, atom) -> np.ndarray:
        if isinstance(atom, str):
            return self._atoms[atom]
        return self._atoms[self._names[atom - 1]]

    def natoms(self) -> int:
        return len(self._names)

    def atom_name(self, index: int) -> str:
        return self._names[index - 1]


class _Pose:
    def __init__(self):
        self._chains = {1: (1, 3), 2: (4, 5)}
        self._residues = {
            1: _Residue({"CA": (0.0, 0.0, 0.0), "CB": (0.5, 0.0, 0.0)}),
            2: _Residue({"CA": (20.0, 0.0, 0.0), "CB": (9.0, 0.0, 0.0)}),
            3: _Residue({"CA": (50.0, 0.0, 0.0), "CB": (50.5, 0.0, 0.0)}),
            4: _Residue(
                {"CA": (5.0, 0.0, 0.0), "CB": (5.5, 0.0, 0.0), "H": (9.0, 0.0, 0.0)}
            ),
            5: _Residue(
                {"CA": (42.0, 0.0, 0.0), "CB": (42.5, 0.0, 0.0), "H": (50.5, 0.0, 0.0)}
            ),
        }

    def num_chains(self) -> int:
        return len(self._chains)

    def chain_begin(self, chain_index: int) -> int:
        return self._chains[chain_index][0]

    def chain_end(self, chain_index: int) -> int:
        return self._chains[chain_index][1]

    def residue(self, residue_index: int) -> _Residue:
        return self._residues[residue_index]

    def total_residue(self) -> int:
        return len(self._residues)


def _chain_name(chain_index: int, _) -> str:
    return {1: "A", 2: "B"}[chain_index]


def test_interface_selector_default_uses_heavy_atom_distances(monkeypatch) -> None:
    def fail_rosetta_selector(*_):
        pytest.fail("default mode should not call the PyRosetta interface selector")

    monkeypatch.setattr(interface_module, "get_chain_from_chain_id", _chain_name)
    monkeypatch.setattr(
        interface_module,
        "select_interface_residues",
        fail_rosetta_selector,
    )

    selector = InterfacePositionSelector(
        ComplexPoses({"AB": _Pose()}),
        interface_distance=4.0,
    )

    np.testing.assert_array_equal(selector.sites["A"], np.array([False, True, False]))
    np.testing.assert_array_equal(selector.sites["B"], np.array([True, False]))


def test_interface_selector_buried_sasa_mode_uses_delta_sasa_cutoff(monkeypatch) -> None:
    def fail_rosetta_selector(*_):
        pytest.fail("buried_sasa mode should not call the PyRosetta interface selector")

    calls = []

    def fake_pair_buried_sasa_values(cls, pose, chain_i_index, chain_j_index):
        calls.append((pose, chain_i_index, chain_j_index))
        return np.array([0.5, 2.0, 1.0]), np.array([1.1, 0.0])

    monkeypatch.setattr(interface_module, "get_chain_from_chain_id", _chain_name)
    monkeypatch.setattr(
        interface_module,
        "select_interface_residues",
        fail_rosetta_selector,
    )
    monkeypatch.setattr(
        InterfacePositionSelector,
        "_pair_buried_sasa_values",
        classmethod(fake_pair_buried_sasa_values),
    )
    pose = _Pose()

    selector = InterfacePositionSelector(
        ComplexPoses({"AB": pose}),
        mode="buried_sasa",
        buried_sasa_cutoff=1.0,
    )

    assert calls == [(pose, 1, 2)]
    np.testing.assert_array_equal(selector.sites["A"], np.array([False, True, False]))
    np.testing.assert_array_equal(selector.sites["B"], np.array([True, False]))


def test_interface_selector_sasa_mode_uses_relative_sasa_cutoff(monkeypatch) -> None:
    def fail_rosetta_selector(*_):
        pytest.fail("sasa mode should not call the PyRosetta interface selector")

    calls = []

    def fake_bound_and_unbound_sasa(pose, *, sidechain_only: bool):
        calls.append((pose, sidechain_only))
        return (
            np.array([0.10, 0.20, 0.30, 0.40, 0.50]),
            np.array([0.22, 0.25, 0.41, 0.46, 0.75]),
        )

    monkeypatch.setattr(interface_module, "get_chain_from_chain_id", _chain_name)
    monkeypatch.setattr(
        interface_module,
        "select_interface_residues",
        fail_rosetta_selector,
    )
    monkeypatch.setattr(
        InterfacePositionSelector,
        "_bound_and_unbound_residue_sasa",
        staticmethod(fake_bound_and_unbound_sasa),
    )

    pose = _Pose()
    selector = InterfacePositionSelector(
        ComplexPoses({"AB": pose}),
        mode="sasa",
        sasa_cutoff=0.1,
    )

    assert calls == [(pose, True)]
    np.testing.assert_array_equal(selector.sites["A"], np.array([True, False, True]))
    np.testing.assert_array_equal(selector.sites["B"], np.array([False, True]))


def test_interface_selector_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        InterfacePositionSelector(ComplexPoses({}), mode="cb")


def test_interface_selector_rejects_relative_sasa_cutoff_outside_fraction() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        InterfacePositionSelector(ComplexPoses({}), mode="sasa", sasa_cutoff=4.0)
