"""RF3 consumes custom ligand chemistry in a path component, not a CCD-code lookup."""
from __future__ import annotations

from math import isfinite
from pathlib import Path

import gemmi

from astrolabe.core.structure_chemistry import ccd_components


def _custom_ligand(fold):
    components = ccd_components(fold.user_ccd)
    if len(components) != 1 or len(fold.ligands) != 1:
        raise ValueError("RF3 USER_CCD requires one custom component and one ligand chain")
    ligand, = fold.ligands
    component, = components
    if tuple(ligand.ccd_ids or ()) != (component,) or ligand.smiles:
        raise ValueError(f"RF3 ligand {ligand.id} does not match USER_CCD {component}")
    atoms, _ = components[component]
    if any(element != "H" and leaving == "Y" for element, leaving in atoms.values()):
        raise ValueError("RF3 custom heavy-atom conformer cannot remove a heavy leaving group")
    return ligand.id, component, {name: element for name, (element, _) in atoms.items() if element != "H"}


def _check_atom_sites(block, chain, component, expected, *, ligand_only):
    sites = block.get_mmcif_category("_atom_site.")
    atoms = {}
    labels = set()
    for i, chain_id in enumerate(sites.get("label_asym_id", [])):
        residue = sites["label_comp_id"][i]
        position = sites["label_seq_id"][i]
        name = sites["label_atom_id"][i]
        labels.add(f"{chain_id}/{residue}/{position}/{name}")
        if chain_id != chain:
            if ligand_only:
                raise ValueError("RF3 custom conformer must contain only the selected ligand chain")
            continue
        if residue != component or position != "1":
            raise ValueError(f"Wrong RF3 ligand identity: expected {chain}/{component}/1")
        if name in atoms:
            raise ValueError(f"Duplicate RF3 ligand atom: {chain}/{component}/1/{name}")
        if any(not isfinite(float(sites["Cartn_" + axis][i])) for axis in "xyz"):
            raise ValueError(f"Nonfinite RF3 ligand coordinate: {chain}/{component}/1/{name}")
        atoms[name] = sites["type_symbol"][i].upper()
    # This adapter supports the supplied heavy-atom conformer, not an implicit
    # reconstruction of missing atoms or deletion of unspecified leaving groups.
    if atoms != expected:
        raise ValueError(f"RF3 {chain}/{component} coordinate atoms/elements do not match USER_CCD")
    return labels


def stage_custom_ligand(fold, fixed, bonds, directory, cache):
    chain, component, atoms = _custom_ligand(fold)
    protein_ids = {protein.id for protein in fold.protein_chains}
    if len(bonds) != 1 or not any(
        first.split("/")[0] in protein_ids and second.startswith(f"{chain}/{component}/1/")
        for first, second in (bonds[0], bonds[0][::-1])
    ):
        raise ValueError(f"RF3 USER_CCD covalent topology requires one protein–{chain}/{component} bond")
    cfg = fixed.get(chain) or {}
    if (cfg.get("source") != "override" or cfg.get("ccd_id") != component
            or cfg.get("output_resname", component) != component or not cfg.get("path")):
        raise ValueError(f"RF3 USER_CCD needs a matching fixed_ligands.{chain} mmCIF override for {component}")
    if getattr(fold, "replace_conformers", ()):
        raise ValueError("RF3 USER_CCD cannot replace the declared override with a different conformer")
    if fold.conditions:
        raise ValueError("Use evaluate_core to project RF3 conditions before input serialization")
    definition = gemmi.cif.read_string(fold.user_ccd).sole_block()
    if definition.get_mmcif_category("_chem_comp.").get("type") != ["NON-POLYMER"]:
        raise ValueError("RF3 USER_CCD supports non-polymer ligand definitions only")
    for category in ("_chem_comp_atom.", "_chem_comp_bond."):
        if set(definition.find_values(category + "comp_id")) != {component}:
            raise ValueError(f"RF3 USER_CCD {category} must refer only to {component}")
    if set(definition.find_values("_chem_comp_atom.charge")) != {"0"}:
        raise ValueError("RF3 custom heavy-atom conformer requires neutral atoms")
    source = gemmi.cif.read(str(Path(cfg["path"]).expanduser())).sole_block()
    # Match all supplied CCD categories, including bonds, aromatic/charge and
    # leaving-atom flags. Matching only _chem_comp.id admits different chemistry.
    for category in definition.get_mmcif_category_names():
        if definition.get_mmcif_category(category) != source.get_mmcif_category(category):
            raise ValueError(f"RF3 conformer {component} differs from USER_CCD in {category}")
    labels = _check_atom_sites(source, chain, component, atoms, ligand_only=True)
    for pair in bonds:
        for label in pair:
            cid, resname, _, atom = label.split("/")
            if cid == chain:
                if label not in labels:
                    raise ValueError(f"Missing RF3 ligand bond endpoint {label}")
            elif cid in {protein.id for protein in fold.protein_chains}:
                from alphafold3.constants.atom_types import RESIDUE_ATOMS

                if atom not in RESIDUE_ATOMS.get(resname, ()):
                    raise ValueError(f"Missing RF3 protein bond endpoint {label}")

    # Snapshot the authoritative definition with just the selected coordinates.
    # Both transports use this file; the daemon keys parsed components by content.
    definition.set_mmcif_category("_atom_site.", source.get_mmcif_category("_atom_site.", raw=True), raw=True)
    path = directory / "custom_ligand.cif"
    cache.stage_text(path, definition.as_string())
    return chain, {"path": str(path.resolve())}


def validate_custom_prediction(fold, path, bonds):
    chain, component, atoms = _custom_ligand(fold)
    block = gemmi.cif.read(str(path)).sole_block()
    labels = _check_atom_sites(block, chain, component, atoms, ligand_only=False)
    connections = block.get_mmcif_category("_struct_conn.")
    observed = set()
    for i, kind in enumerate(connections.get("conn_type_id", [])):
        if kind != "covale" or connections["pdbx_value_order"][i].lower() != "sing":
            continue
        observed.add(frozenset("/".join(connections[f"ptnr{partner}_label_{field}"][i]
                                        for field in ("asym_id", "comp_id", "seq_id", "atom_id"))
                               for partner in (1, 2)))
    for pair in bonds:
        if not set(pair) <= labels or frozenset(pair) not in observed:
            raise ValueError(f"Missing RF3 output covalent bond or endpoint: {pair}")
