from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from astrolabe.core import nonstandard_residues


def test_build_nonstandard_aliases_rejects_long_alias(monkeypatch) -> None:
    monkeypatch.setattr(
        nonstandard_residues,
        "_build_alias_entry",
        lambda *, alias_name, alias_cfg: (
            {"ccd_id": "S5A", "kind": "ptm", "parent_aa": "S"},
            "data",
        ),
    )
    with pytest.raises(ValueError, match="too long"):
        nonstandard_residues.build_nonstandard_aliases_and_user_ccd(
            {"aliases": {"S5LONG": {"dummy": 1}}}
        )


def test_build_nonstandard_aliases_ptm_requires_backbone_atom_names() -> None:
    with pytest.raises(ValueError, match="backbone atom names"):
        nonstandard_residues.build_nonstandard_aliases_and_user_ccd(
            {
                "aliases": {
                    "s5": {
                        "ccd_id": "S5A",
                        "parent_aa": "S",
                        "source": {"format": "smiles", "value": "C=CC"},
                        "atom_names": ["CB", "CG", "CD"],
                    }
                }
            }
        )


def test_resolve_nonstandard_alias_rejects_invalid_parent_aa() -> None:
    alias_map = {"S5": {"ccd_id": "S5A", "parent_aa": "ZZ"}}
    with pytest.raises(ValueError, match="invalid parent_aa"):
        nonstandard_residues.resolve_nonstandard_alias("S5", alias_map=alias_map)


def test_resolve_nonstandard_alias_rejects_ligand_in_ptm_context() -> None:
    alias_map = {"QZ1": {"ccd_id": "QZ1", "kind": "ligand"}}
    with pytest.raises(ValueError, match="ligand-only"):
        nonstandard_residues.resolve_nonstandard_alias(
            "QZ1",
            alias_map=alias_map,
            require_ptm=True,
        )


def test_set_mmcif_atom_names_accepts_omegaconf_listconfig() -> None:
    block = {
        "_chem_comp_atom.atom_id": ["N", "CA", "C", "O"],
        "_chem_comp_bond.atom_id_1": ["N", "CA", "C"],
        "_chem_comp_bond.atom_id_2": ["CA", "C", "O"],
    }
    names = OmegaConf.create(["N", "CA", "C", "O1"])
    atom_names = nonstandard_residues._set_mmcif_atom_names("TPX", block, names)
    assert "O1" in atom_names
    assert block["_chem_comp_atom.atom_id"][-1] == "O1"
    assert block["_chem_comp_bond.atom_id_2"][-1] == "O1"


def test_build_nonstandard_aliases_from_smiles_emits_nonzero_ideal_coordinates() -> None:
    aliases, user_ccd = nonstandard_residues.build_nonstandard_aliases_and_user_ccd(
        {
            "aliases": {
                "s5": {
                    "ccd_id": "AS5",
                    "parent_aa": "A",
                    "source": {
                        "format": "smiles",
                        "value": "C=CCCC[C@](N)(C)C(=O)O",
                    },
                    "atom_names": [
                        "SC5",
                        "SC4",
                        "SC3",
                        "SC2",
                        "SC1",
                        "CA",
                        "N",
                        "CB",
                        "C",
                        "O",
                        "OXT",
                    ],
                }
            }
        }
    )
    assert aliases["S5"]["ccd_id"] == "AS5"
    assert user_ccd is not None

    _block_name, block = nonstandard_residues._parse_mmcif_block(user_ccd)
    xs = [float(v) for v in block["_chem_comp_atom.pdbx_model_Cartn_x_ideal"]]
    ys = [float(v) for v in block["_chem_comp_atom.pdbx_model_Cartn_y_ideal"]]
    zs = [float(v) for v in block["_chem_comp_atom.pdbx_model_Cartn_z_ideal"]]

    assert any(abs(v) > 1e-6 for v in xs + ys + zs)
