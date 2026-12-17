"""Private RFD4 boundary. CPU preparation never constructs a Proteina model."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
import uuid
import sys

_AA3 = dict(zip("ACDEFGHIKLMNPQRSTVWY", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))
_AA1 = {value: key for key, value in _AA3.items()}
_SIDECHAINS = dict(zip(_AA3, (
    "CB", "CB SG", "CB CG OD1 OD2", "CB CG CD OE1 OE2", "CB CG CD1 CD2 CE1 CE2 CZ", "",
    "CB CG ND1 CD2 CE1 NE2", "CB CG1 CG2 CD1", "CB CG CD CE NZ", "CB CG CD1 CD2",
    "CB CG SD CE", "CB CG OD1 ND2", "CB CG CD", "CB CG CD OE1 NE2",
    "CB CG CD NE CZ NH1 NH2", "CB OG", "CB OG1 CG2", "CB CG1 CG2",
    "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", "CB CG CD1 CD2 CE1 CE2 CZ OH")))


def _compose(settings, *, inputs="<ANNOTATED_INPUT>", out_dir="<REQUEST_OUTPUT>", seed=0):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    from rfproteina.utils.env import load_dotenv
    load_dotenv()
    generation = settings["generation"]
    overrides = []
    if "recycle_strategy" in generation:
        overrides.append(f"recycle_strategy={generation['recycle_strategy']}")
    if generation.get("mode") == "inverse_folding":
        overrides.append("generation=inverse_folding")
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(settings["source_dir"]) / "configs")):
        cfg = compose(config_name="inference", overrides=overrides)
    with open_dict(cfg):
        cfg.inputs, cfg.out_dir, cfg.seed = inputs, out_dir, seed
        if isinstance(inputs, list):
            cfg.batch_size, cfg.num_replicates = len(inputs), 1
        cfg.hf_ckpt_path = settings["model_dir"]
        # Astrolabe owns evaluation. This call produces only a mutator proposal.
        cfg.metrics, cfg.metrics_tags = None, []
        if "precision" in generation:
            cfg.precision = generation["precision"]
        for key in ("nsteps", "partial_t_backbone", "partial_t_latent", "partial_trajectory_fraction_steps", "couple_partial_t"):
            if key in generation:
                cfg.generation.args[key] = generation[key]
    OmegaConf.resolve(cfg)
    latent_keys = (
        ("latent_sampling_mode", "sampling_mode", str),
        ("latent_sc_scale_noise", "sc_scale_noise", float),
        ("latent_tsr_k", "tsr_k", float),
        ("latent_tsr_sigma", "tsr_sigma", float),
    )
    if any(key in generation for key, _, _ in latent_keys):
        model_cfg = cfg.generation.get("model")
        local_latents = model_cfg.get("local_latents") if OmegaConf.is_dict(model_cfg) else None
        latent_params = local_latents.get("simulation_step_params") if OmegaConf.is_dict(local_latents) else None
        if not OmegaConf.is_dict(latent_params):
            raise ValueError("Proteina config is missing generation.model.local_latents.simulation_step_params")
        detached = OmegaConf.to_container(latent_params, resolve=True)
        for key, target, cast in latent_keys:
            if key in generation:
                if target not in detached:
                    raise ValueError(f"Proteina config is missing local_latents.simulation_step_params.{target}")
                detached[target] = cast(generation[key])
        with open_dict(local_latents):
            local_latents["simulation_step_params"] = OmegaConf.create(detached)
        resolved_sampling_mode = local_latents.simulation_step_params.get("sampling_mode")
        if ("latent_tsr_k" in generation or "latent_tsr_sigma" in generation) and resolved_sampling_mode != "vf_tsr":
            raise ValueError("Resolved Proteina config cannot apply latent TSR parameters outside vf_tsr sampling_mode")
        if "latent_sc_scale_noise" in generation and (
                not isinstance(resolved_sampling_mode, str) or resolved_sampling_mode not in {"vf_tsr", "sc"}):
            raise ValueError("Resolved Proteina config requires vf_tsr or sc sampling_mode for latent_sc_scale_noise")
    args = cfg.generation.args
    inverse = generation.get("mode") == "inverse_folding"
    if (bool(args.get("inverse_folding")) != inverse
            or (inverse and args.get("inverse_folding_method") != "resampled_forward_marginal")):
        raise ValueError("Resolved Proteina config does not implement the requested generation mode")
    bands = cfg.generation.n_recycle_schedule
    if bands is not None and sum(int(b[0]) for b in bands) != cfg.generation.args.nsteps:
        raise ValueError("Native recycle schedule does not cover the requested nsteps")
    return cfg


def _check_declared_stereo(block, ligand_codes, custom_block=None):
    """The native writer references CCD stereo by component ID. Reject overrides
    it cannot serialize rather than accepting a different ligand on readback.
    """
    from atomworks.io.utils.ccd import _get_ccd_block
    for category, keys in (("chem_comp_atom", ("atom_id",)),
                           ("chem_comp_bond", ("atom_id_1", "atom_id_2"))):
        authored = block.get(category)
        if authored is None or "pdbx_stereo_config" not in authored:
            continue
        for code in ligand_codes:
            def rows(table):
                columns = [table[k].as_array(str) for k in ("comp_id", *keys, "pdbx_stereo_config")]
                for component, *atoms, stereo in zip(*columns, strict=True):
                    if component == code and stereo not in {"", ".", "?"}:
                        yield tuple(sorted(atoms)), stereo
            declared = list(rows(authored))
            if declared:
                ccd = custom_block if custom_block is not None else _get_ccd_block(code)
                if ccd is None or category not in ccd:
                    raise ValueError(f"Cannot verify {code} CCD stereochemistry")
                reference = dict(rows(ccd[category]))
                if any(reference.get(atoms) != stereo for atoms, stereo in declared):
                    raise ValueError(f"Unsupported {code} CCD stereochemistry override")


def _ligand_seq_mask(arr, position, *, strict_covalent_cif=False):
    """Match non-polymer residue sequence ID, allowing label_seq_id '.'/'?' via auth_seq_id only on non-strict inputs."""
    import numpy as np
    target = str(position)
    mask = arr.label_seq_id == target
    if not strict_covalent_cif and "auth_seq_id" in arr.get_annotation_categories():
        mask = mask | (np.isin(arr.label_seq_id, [".", "?"]) & (arr.auth_seq_id == target))
    return mask


def _promote_covalent_any_bond(arr, links, link):
    """Promote only the verified explicit CYS:SG–ZBV:CAB covale edge from ANY to SINGLE when pdbx_value_order is '?'/'.'."""
    import numpy as np
    if links is None or arr.bonds is None or "pdbx_value_order" not in links:
        return
    orders = [str(v).lower() for v in links["pdbx_value_order"].as_array(str)]
    if len(orders) != 1 or orders[0] not in {"?", "."}:
        return
    sg_hits = np.flatnonzero((arr.label_asym_id == link.protein.chain)
                             & (arr.res_name == "CYS") & (arr.atom_name == link.protein.atom)
                             & (arr.label_seq_id == str(link.protein.position)))
    cab_hits = np.flatnonzero((arr.label_asym_id == link.ligand.chain)
                              & (arr.res_name == "ZBV") & (arr.atom_name == link.ligand.atom)
                              & _ligand_seq_mask(arr, link.ligand.position))
    if len(sg_hits) != 1 or len(cab_hits) != 1:
        return
    sg, cab = int(sg_hits[0]), int(cab_hits[0])
    neighbors, bond_orders = arr.bonds.get_bonds(sg)
    matched = bond_orders[neighbors == cab]
    if len(matched) == 1 and int(matched[0]) == 0:
        arr.bonds.add_bond(sg, cab, 1)


def _attach_template_bonds(arr, code, template):
    """Populate omitted intramolecular bonds for a custom CCD from its frozen USER_CCD template."""
    import numpy as np
    from biotite.structure import BondList
    if template.bonds is None:
        return
    selected = np.flatnonzero(arr.res_name == code)
    if len(selected) == 0:
        return
    selected_set = set(selected.tolist())
    if arr.bonds is not None:
        edges = arr.bonds.as_array()
        if any(int(a) in selected_set and int(b) in selected_set for a, b, _ in edges):
            raise ValueError(f"Unexpected pre-existing intramolecular bonds for {code} without chem_comp_bond")
    else:
        arr.bonds = BondList(len(arr))
    has_auth = "auth_seq_id" in arr.get_annotation_categories()
    by_residue = {}
    for index in selected:
        key = (str(arr.label_asym_id[index]), str(arr.label_seq_id[index]),
               str(arr.auth_seq_id[index]) if has_auth else str(arr.res_id[index]),
               str(arr.ins_code[index]))
        residue_map = by_residue.setdefault(key, {})
        name = str(arr.atom_name[index])
        if name in residue_map:
            raise ValueError(f"Duplicate ligand atom name {code}/{name}")
        residue_map[name] = int(index)
    template_edges = [(str(template.atom_name[a]), str(template.atom_name[b]), int(order))
                      for a, b, order in template.bonds.as_array()]
    for residue_map in by_residue.values():
        for first, second, order in template_edges:
            if first in residue_map and second in residue_map:
                arr.bonds.add_bond(residue_map[first], residue_map[second], order)


def _bound_zbv_template(custom_block, site_block, arr, link, *, strict_covalent_cif=False):
    """Return a per-file template. The free USER_CCD remains immutable."""
    import numpy as np
    from atomworks.io.utils.ccd import build_ccd_entries_from_cif_block
    declared_bonds = site_block.get("chem_comp_bond")
    has_declared_bonds = (declared_bonds is not None
                          and "ZBV" in declared_bonds["comp_id"].as_array(str))
    if not has_declared_bonds:
        if strict_covalent_cif:
            raise ValueError("Bound ZBV requires an explicit internal bond table")
        declared_atoms = site_block.get("chem_comp_atom")
        if declared_atoms is not None and "ZBV" in declared_atoms["comp_id"].as_array(str):
            raise ValueError("Bound ZBV declares chem_comp_atom without an explicit internal bond table")
    template = build_ccd_entries_from_cif_block(custom_block, on_mismatch="ignore")["ZBV"]
    cab, = np.flatnonzero(template.atom_name == link.ligand.atom)
    leaving, = np.flatnonzero(template.is_leaving_atom)
    neighbors, orders = template.bonds.get_bonds(int(leaving))
    if (str(template.element[leaving]) != "H" or list(neighbors) != [cab] or list(orders) != [1]
            or int(template.charge[cab]) != 0):
        raise ValueError("Covalent inverse folding requires neutral free CAB capped by one leaving H")
    # Bind the effective charge only to this observed product atom, not to
    # every occurrence of a CCD/atom name. A missing CIF value is not -1.
    site, = np.flatnonzero((arr.label_asym_id == link.ligand.chain)
                           & (arr.res_name == "ZBV") & (arr.atom_name == link.ligand.atom)
                           & _ligand_seq_mask(arr, link.ligand.position, strict_covalent_cif=strict_covalent_cif))
    if np.any((arr.res_name == "ZBV") & (arr.atom_name == template.atom_name[leaving])):
        raise ValueError("Covalently bonded ZBV still contains its free CCD leaving hydrogen")
    charge = site_block["atom_site"].get("pdbx_formal_charge")
    if charge is not None and charge.as_array(str)[site] == "-1":
        template.charge[cab] = -1
    return template, has_declared_bonds


def _raw_structure(path, *, ligand_codes=(), inverse=False, topology=None, strict_covalent_cif=False):
    import numpy as np
    from biotite.structure.io import pdb, pdbx
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    path = Path(path)
    custom_block = None
    if topology is not None:
        from io import StringIO
        if not inverse or path.suffix.lower() not in {".cif", ".mmcif"}:
            raise ValueError("Covalent inverse folding requires an explicit mmCIF")
        custom_block = pdbx.CIFFile.read(StringIO(topology.user_ccd)).block
        if custom_block["chem_comp"]["id"].as_item() != "ZBV" or set(ligand_codes) != {"ZBV"}:
            raise ValueError("Covalent ligand and USER_CCD must both identify ZBV")
    if path.suffix.lower() == ".pdb":
        file = pdb.PDBFile.read(path)
        if file.get_model_count() != 1:
            raise ValueError("Exactly one input structural model is required")
        arr = file.get_structure(model=1, altloc="all", extra_fields=["charge", "b_factor", "occupancy"], include_bonds=True)
    else:
        file = pdbx.CIFFile.read(path)
        if inverse:
            _check_declared_stereo(file.block, ligand_codes, custom_block)
            links = file.block.get("struct_conn")
            if topology is not None:
                topology.verify_conn(
                    {k: links[k].as_array(str) for k in links} if links is not None else {},
                    strict_covalent_cif=strict_covalent_cif,
                )
            elif links is not None and any(str(v).lower().startswith(("covale", "disulf", "modres"))
                                         for v in links["conn_type_id"].as_array(str)):
                raise ValueError("inverse_folding does not support declared covalent topology")
        if pdbx.get_model_count(file) != 1:
            raise ValueError("Exactly one structural model is required")
        fields = [name for name in ("auth_asym_id", "label_asym_id", "auth_seq_id", "label_seq_id",
                                    "auth_atom_id", "label_atom_id", "label_alt_id") if name in file.block["atom_site"]]
        arr = pdbx.get_structure(file, model=1, altloc="all", use_author_fields=True,
                                 extra_fields=fields + ["charge", "b_factor", "occupancy"], include_bonds=False)
    if len(arr) == 0 or not np.isfinite(arr.coord).all():
        raise ValueError("Structure must be nonempty with finite coordinates for every atom")
    if "label_alt_id" in arr.get_annotation_categories():
        if any(str(x) not in {"", ".", "?"} for x in arr.label_alt_id):
            raise ValueError("Alternate conformations require an explicit upstream choice")
    if "altloc_id" in arr.get_annotation_categories() and any(str(x).strip() not in {"", ".", "?"} for x in arr.altloc_id):
        raise ValueError("Alternate conformations require an explicit upstream choice")
    if path.suffix.lower() != ".pdb":
        arr = pdbx.get_structure(file, model=1, altloc="first", use_author_fields=True,
                                 extra_fields=fields + ["charge", "b_factor", "occupancy"], include_bonds=True)
    arr = as_atom_array_plus(arr)
    if topology is not None and not strict_covalent_cif:
        _promote_covalent_any_bond(arr, file.block.get("struct_conn"), topology)
    if ligand_codes:
        from atomworks.io.utils.ccd import (atom_array_from_ccd_code,
                                          build_ccd_entries_from_cif_block, get_chem_comp_type)
        entries = (build_ccd_entries_from_cif_block(file.block, on_mismatch="ignore")
                   if path.suffix.lower() != ".pdb" else {})
        if custom_block is not None:
            # RF3 typically writes the observed internal bonds but not chem_comp_atom;
            # AF3 omits both chem_comp_atom and chem_comp_bond, so fall back to the
            # frozen USER_CCD internal graph only on non-strict input CIFs when
            # chem_comp_bond is absent for ZBV.
            bound, has_declared_bonds = _bound_zbv_template(
                custom_block, file.block, arr, topology, strict_covalent_cif=strict_covalent_cif,
            )
            if "ZBV" in entries and _ligand_chemistry(entries["ZBV"]) != _ligand_chemistry(bound):
                raise ValueError("Structure and bound USER_CCD ligand chemistry disagree")
            if not has_declared_bonds:
                _attach_template_bonds(arr, "ZBV", bound)
            entries["ZBV"] = bound
        templates = {}
        for code in set(ligand_codes):
            template = entries.get(code)
            if template is None:
                template = atom_array_from_ccd_code(code)
            names = set(map(str, template.atom_name))
            # Do not relabel a polymer CCD (or a custom polymer backbone) as a ligand.
            kind = str(template.chem_comp_type[0]).upper()
            bundled_kind = get_chem_comp_type(code, atom_names=names).upper()
            if (kind != "NON-POLYMER" or bundled_kind != "NON-POLYMER"
                    or {"N", "CA", "C"} <= names or {"O3'", "P"} <= names):
                raise ValueError(f"Ligand CCD must be a non-polymer, not RNA/protein: {code}")
            templates[code] = template
            selected = np.flatnonzero(arr.res_name == code)
            by_name = {str(atom.atom_name): atom for atom in template}
            for index in selected:
                name = str(arr.atom_name[index])
                if name not in by_name:
                    raise ValueError(f"Ligand atom is not in retained CCD: {code}/{name}")
                atom = by_name[name]
                if str(arr.element[index]).upper() != str(atom.element).upper():
                    raise ValueError(f"Ligand element disagrees with retained CCD: {code}/{name}")
                # atom_site often omits formal charge; the authored CCD is authoritative then.
                explicit = path.suffix.lower() == ".pdb"
                if not explicit and "pdbx_formal_charge" in file.block["atom_site"]:
                    values = file.block["atom_site"]["pdbx_formal_charge"].as_array(str)
                    explicit = str(values[index]) not in {"", ".", "?"}
                if explicit and int(arr.charge[index]) != int(atom.charge):
                    raise ValueError(f"Ligand charge disagrees with retained CCD: {code}/{name} "
                                     f"has parent charge {int(arr.charge[index])}, CCD charge {int(atom.charge)}")
                arr.charge[index] = atom.charge
        arr._custom_ccd_registry = templates
        arr.set_annotation("chem_comp_type", np.array([
            (str(templates[str(name)].chem_comp_type[0]) if str(name) in templates
             else get_chem_comp_type(str(name))) for name in arr.res_name], dtype=str))
    return arr


def _ligand_chemistry(residue):
    """Atom-name keyed heavy chemistry, independent of atom order and rigid motion."""
    import numpy as np
    heavy = residue[~np.isin(residue.element, ["H", "D"])]
    atoms = sorted((str(atom.atom_name), str(atom.element).upper(), int(atom.charge))
                   for atom in heavy)
    bonds = []
    if heavy.bonds is not None:
        for a, b, order in heavy.bonds.as_array():
            if int(order) == 0:
                raise ValueError("Ligand bond order is unspecified; explicit CCD chemistry is required")
            first, second = sorted((str(heavy.atom_name[a]), str(heavy.atom_name[b])))
            bonds.append((first, second, int(order)))
    if not atoms or len({atom[0] for atom in atoms}) != len(atoms):
        raise ValueError("Ligand heavy atoms must be nonempty and uniquely named")
    if len(atoms) > 1 and not bonds:
        raise ValueError("Ligand intramolecular topology is missing")
    return {"heavy_atoms": [list(atom) for atom in atoms],
            "heavy_bonds": [list(bond) for bond in sorted(bonds)]}


def _inventory(arr, chain_specs=None, topology=None):
    """Validate canonical protein and explicitly declared ligand heavy chemistry."""
    import numpy as np
    import biotite.structure as struc
    residues = []
    seen = set()
    for start, stop in zip(struc.get_residue_starts(arr), struc.get_residue_starts(arr, add_exclusive_stop=True)[1:]):
        residue = arr[start:stop]
        name = str(residue.res_name[0])
        if len(set(residue.res_name)) != 1:
            raise ValueError(f"Noncanonical or mixed residue chemistry: {name}")
        key = (str(residue.chain_id[0]), int(residue.res_id[0]), str(residue.ins_code[0]))
        if key in seen:
            raise ValueError(f"Discontiguous or duplicate residue identity: {key}")
        seen.add(key)
        names = list(map(str, residue.atom_name))
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate atoms or alternate conformers: {key}")
        spec = chain_specs.get(key[0]) if chain_specs is not None else None
        if chain_specs is not None and spec is None:
            raise ValueError(f"Undeclared physical chain: {key[0]}")
        if spec is not None and spec.get("kind", "protein") == "ligand":
            if name != spec["sequence"]:
                raise ValueError(f"Ligand chain has mixed or changed CCD identity: {key[0]}/{name}")
            template = arr._custom_ccd_registry[name]
            if _ligand_chemistry(residue) != _ligand_chemistry(template):
                raise ValueError(f"Ligand heavy atoms, charges or topology disagree with retained CCD: {key}")
            residues.append((int(start), int(stop)))
            continue
        if name not in _AA1:
            raise ValueError(f"Noncanonical protein residue chemistry: {name}")
        if "label_seq_id" in arr.get_annotation_categories() and np.any(np.isin(residue.label_seq_id, [".", "?"])):
            raise ValueError(f"Polymer residue is missing explicit label_seq_id: {key}")
        heavy = residue[~np.isin(residue.element, ["H", "D"])]
        required = set(("N CA C O " + _SIDECHAINS[_AA1[name]]).split())
        actual = set(map(str, heavy.atom_name))
        if actual - {"OXT"} != required:
            raise ValueError(f"Incomplete/noncanonical heavy atoms at {key}: expected {sorted(required)}, got {sorted(actual)}")
        for atom in heavy:
            expected = "S" if atom.atom_name in {"SG", "SD"} else str(atom.atom_name)[0]
            if atom.element != expected:
                raise ValueError(f"Atom element disagrees with canonical chemistry at {key}/{atom.atom_name}")
        residues.append((int(start), int(stop)))
    chains = list(dict.fromkeys(map(str, arr.chain_id)))
    for chain in chains:
        blocks = [x for x in residues if str(arr.chain_id[x[0]]) == chain]
        if chain_specs is not None and chain_specs[chain].get("kind", "protein") == "ligand":
            if len(blocks) != 1:
                raise ValueError("A ligand chain must contain exactly one CCD residue")
            continue
        if any("OXT" in arr.atom_name[a:b] for a, b in blocks[:-1]):
            raise ValueError("OXT is supported only on a physical chain's last residue")
    observed_links = []
    if chain_specs is not None and arr.bonds is not None:
        for a, b, order in arr.bonds.as_array():
            first, second = str(arr.chain_id[a]), str(arr.chain_id[b])
            if first != second and any(chain_specs[c].get("kind", "protein") == "ligand"
                                       for c in (first, second)):
                observed_links.append(({(str(arr.chain_id[i]), int(arr.res_id[i]), str(arr.res_name[i]),
                                         str(arr.atom_name[i])) for i in (a, b)}, int(order)))
    if topology is None:
        if observed_links:
            raise ValueError("Covalent protein-ligand or inter-ligand bonds are unsupported")
    else:
        expected = {(r.chain, r.position, name, r.atom)
                    for r, name in ((topology.protein, "CYS"), (topology.ligand, "ZBV"))}
        if observed_links != [(expected, 1)]:
            raise ValueError(f"AtomArray lost or changed the explicit covalent link: {observed_links}")
    return residues


def _topology(request):
    from astrolabe.mutators.rfd4_types import CovalentLink
    return CovalentLink.from_record(request.get("topology"))


def _normalize(root, request):
    import numpy as np
    from atomworks.io.transforms.atom_array import add_id_and_entity_annotations, add_iid_annotations
    from atomworks.io.utils.annotator import ensure_annotations
    specs = {chain["chain"]: chain for chain in request["chains"]}
    ligand_codes = {chain["sequence"] for chain in request["chains"]
                    if chain.get("kind", "protein") == "ligand"}
    arr = _raw_structure(Path(root) / request["source_file"], ligand_codes=ligand_codes,
                         inverse=request.get("mode") == "inverse_folding", topology=_topology(request))
    original_author_chain = arr.chain_id.copy()
    if "label_asym_id" in arr.get_annotation_categories():
        arr.set_annotation("chain_id", arr.label_asym_id.copy())
    fields = set(arr.get_annotation_categories())
    expected = {chain["chain"] for chain in request["chains"]}
    # A label chain is the physical chain. Author names are accepted only as an unambiguous alias.
    physical = arr.label_asym_id if "label_asym_id" in fields else arr.chain_id
    physical_ids = list(dict.fromkeys(map(str, physical)))
    author_ids = list(dict.fromkeys(map(str, original_author_chain)))
    excluded = set(request.get("excluded_chains", ()))
    source_ids = expected | excluded
    if expected & excluded:
        raise ValueError("RFD4 cropped and retained chain sets overlap")
    if source_ids == set(physical_ids):
        requested = np.array(physical, dtype=str)
    elif source_ids == set(author_ids) and len(author_ids) == len(physical_ids):
        requested = np.array(original_author_chain, dtype=str)
    else:
        raise ValueError(f"Requested physical chains do not bijectively cover input chains: {expected}")
    # The alias must be bijective per atom, not merely equal in number of unique IDs.
    if any(len(set(requested[physical == label])) != 1 for label in physical_ids):
        raise ValueError("Author chain names do not bijectively identify physical chains")
    if excluded:
        keep = np.isin(requested, list(expected))
        if arr.bonds is not None:
            edges = arr.bonds.as_array()
            if np.any(keep[edges[:, 0]] != keep[edges[:, 1]]):
                raise ValueError("RFD4 chain exclusion would sever a chemical bond")
        registry = getattr(arr, "_custom_ccd_registry", {})
        arr = arr[keep]
        arr._custom_ccd_registry = registry
        requested, physical = requested[keep], physical[keep]
        original_author_chain = original_author_chain[keep]
    arr.set_annotation("chain_id", requested.copy())
    blocks = _inventory(arr, specs, _topology(request))
    chain_index = {chain["chain"]: i for i, chain in enumerate(request["chains"])}
    normalized = {chain: (chr(65 + i) if i < 26 else f"X{i+1}") for chain, i in chain_index.items()}
    positions = {chain: 0 for chain in expected}
    sequence = {chain: [] for chain in expected}
    mapping = []
    residue_ids = np.empty(len(arr), dtype=int)
    labels = np.empty(len(arr), dtype=object)
    native_chains = np.empty(len(arr), dtype=object)
    for start, stop in blocks:
        chain = str(requested[start])
        ligand = specs[chain].get("kind", "protein") == "ligand"
        positions[chain] += 1
        ordinal = positions[chain]
        if not np.all(requested[start:stop] == chain):
            raise ValueError("One parsed residue spans multiple physical chain labels")
        label = str(physical[start])
        auth_residue = str(arr.auth_seq_id[start]) if "auth_seq_id" in fields else str(arr.res_id[start])
        label_residue = str(arr.label_seq_id[start]) if "label_seq_id" in fields else None
        mapping.append({"chain": chain, "position": ordinal, "native_chain": normalized[chain],
                        "native_residue": ordinal, "author_chain": str(original_author_chain[start]),
                        "author_residue": auth_residue, "insertion_code": str(arr.ins_code[start]),
                        "label_chain": label, "label_residue": label_residue,
                        "residue_name": str(arr.res_name[start]),
                        "atoms": [{"name": str(arr.atom_name[j]), "element": str(arr.element[j]),
                                   "charge": int(arr.charge[j]) if "charge" in fields else None,
                                   "source_coordinates_angstrom": arr.coord[j].astype(float).tolist(),
                                   "native_present": bool(ligand or arr.atom_name[j] != "OXT"),
                                   "omission_reason": "native_RFD4_does_not_represent_terminal_OXT" if not ligand and arr.atom_name[j] == "OXT" else None,
                                   "author_atom": str(arr.auth_atom_id[j]) if "auth_atom_id" in fields else str(arr.atom_name[j]),
                                   "label_atom": str(arr.label_atom_id[j]) if "label_atom_id" in fields else str(arr.atom_name[j])}
                                  for j in range(start, stop)]})
        if ligand:
            mapping[-1].update(kind="ligand", ccd=str(arr.res_name[start]),
                               retained_chemistry=_ligand_chemistry(arr[start:stop]))
        residue_ids[start:stop] = ordinal
        labels[start:stop] = chain
        native_chains[start:stop] = normalized[chain]
        sequence[chain].append(str(arr.res_name[start]) if ligand else _AA1[str(arr.res_name[start])])
    for chain in request["chains"]:
        if "".join(sequence[chain["chain"]]) != chain["sequence"]:
            raise ValueError(f"Input sequence/length mismatch for physical chain {chain['chain']}")
    # Raw readers do not deserialize any inherited model conditions.
    for name in list(arr.get_annotation_categories()):
        if name.startswith(("C_", "condition_", "mask_")) or name in {
                "chain_iid", "molecule_iid", "pn_unit_iid", "chain_entity", "molecule_entity", "pn_unit_entity",
                "label_asym_id", "auth_asym_id", "label_seq_id", "auth_seq_id", "auth_atom_id", "label_atom_id"}:
            arr.del_annotation(name)
    arr.set_annotation("chain_id", np.array(native_chains, dtype=str))
    arr.set_annotation("res_id", residue_ids)
    arr.set_annotation("ins_code", np.full(len(arr), "", dtype=str))
    arr.set_annotation("physical_chain", np.array(labels, dtype=str))
    arr.set_annotation("transformation_id", np.full(len(arr), "1", dtype=str))
    omitted = {(entry["chain"], entry["position"], atom["name"])
               for entry in mapping for atom in entry["atoms"] if not atom["native_present"]}
    if omitted and request.get("mode") == "inverse_folding" and request["plan"].get("fixed_backbone") is None:
        raise ValueError("inverse_folding cannot preserve projected terminal OXT coordinates")
    for condition in request["plan"]["hbonds"]:
        atom = condition["atom"]
        if (atom["chain"], atom["position"], atom["atom"]) in omitted:
            raise ValueError(f"C_HB cannot condition an omitted terminal OXT atom: {atom}")
    omit_mask = np.array([(str(chain), int(position), str(name)) in omitted
                          for chain, position, name in zip(arr.physical_chain, arr.res_id, arr.atom_name)])
    arr = arr[~omit_mask]
    # Chain classification and serialization must use this input's CCD context.
    from atomworks.io.utils.ccd import custom_ccd_residues
    with custom_ccd_residues(arr._custom_ccd_registry):
        ensure_annotations(arr, "is_polymer")
    arr = add_id_and_entity_annotations(arr)
    arr = add_iid_annotations(arr)
    return arr, mapping


def _projection(mapping, native_atom_count):
    omitted = []
    for entry in mapping:
        for atom in entry["atoms"]:
            if not atom["native_present"]:
                omitted.append({
                    "atom_ref": {"chain": entry["chain"], "position": entry["position"], "atom": atom["name"]},
                    "source_coordinates_angstrom": atom["source_coordinates_angstrom"],
                    "author_chain": entry["author_chain"], "author_residue": entry["author_residue"],
                    "insertion_code": entry["insertion_code"], "author_atom": atom["author_atom"],
                    "label_chain": entry["label_chain"], "label_residue": entry["label_residue"],
                    "label_atom": atom["label_atom"], "reason": atom["omission_reason"],
                })
    return {"policy": "omit_only_validated_physical_chain_terminal_OXT",
            "source_atom_count": sum(len(entry["atoms"]) for entry in mapping),
            "native_input_atom_count": native_atom_count, "omitted_atoms": omitted}


def _mobile_ligand_atoms(request):
    return {(a["chain"], a["position"], a["atom"]) for a in request["plan"].get("movable_ligand_atoms", ())}


def _masks(arr, request, *, physical_chains=None):
    """Atom masks in normalized coordinates; do not fix released side chains."""
    import numpy as np
    plan = request["plan"]
    inverse = request.get("mode") == "inverse_folding"
    sequence_sites = plan.get("sequence_release")
    if sequence_sites is None:
        sequence_sites = plan["released"]
    released = {(x["chain"], x["position"]) for x in sequence_sites}
    fixed = {(x["chain"], x["position"]) for x in plan["fixed_coordinates"]}
    ligands = {(chain["chain"], 1) for chain in request["chains"]
               if chain.get("kind", "protein") == "ligand"}
    chains = arr.physical_chain if physical_chains is None else physical_chains
    sites = list(zip(map(str, chains), map(int, arr.res_id)))
    if released & ligands:
        raise ValueError("Ligand residues must never be released")
    if plan.get("fixed_backbone") is not None:
        bb = {(x["chain"], x["position"]) for x in plan["fixed_backbone"]}
        sc = {(x["chain"], x["position"]) for x in plan["fixed_sidechain"]}
        bb_atoms = np.isin(arr.atom_name, ["N", "CA", "C", "O"])
        fixed_mask = np.where(bb_atoms, [s in bb for s in sites], [s in sc for s in sites])
        fixed_mask &= ~np.isin(arr.element, ["H", "D"])
        release_mask = np.array([s in released for s in sites])
        if np.any(fixed_mask & ~bb_atoms & release_mask):
            raise ValueError("Released sequence conflicts with a fixed sidechain atom")
        mobile = _mobile_ligand_atoms(request)
        ligand_keys = {(*s, str(name)) for s, name in zip(sites, arr.atom_name) if s in ligands}
        if mobile - ligand_keys:
            raise ValueError(f"Movable ligand atoms absent from Proteina input: {sorted(mobile - ligand_keys)}")
        fixed_ligand = [s in ligands and (*s, str(name)) not in mobile for s, name in zip(sites, arr.atom_name)]
        return sites, release_mask, fixed_mask | np.asarray(fixed_ligand)
    if inverse:
        if plan["released"] or not released or fixed != set(sites) or not released <= fixed:
            raise ValueError("Invalid inverse_folding coordinate or sequence mask")
    elif plan.get("sequence_release") is not None:
        raise ValueError("Independent sequence_release requires inverse_folding")
    release_mask = np.array([site in released for site in sites])
    ligand_mask = np.array([site in ligands for site in sites])
    fixed_mask = np.array([site in fixed for site in sites]) & ~np.isin(arr.element, ["H", "D"])
    if inverse:
        fixed_mask &= np.isin(arr.atom_name, ["N", "CA", "C", "O"])
    return sites, release_mask, fixed_mask | ligand_mask


def _apply_named_conditions(arr, sites, rules):
    import numpy as np
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ, CONDITIONS
    from atomworks.io.utils.standard_annotations.base import Level
    from rfproteina.conditions import C_CRDGRP, C_IDXGRP, C_INTCRD, SequenceProbability
    from rfproteina.inference_utils.condition_spec import _apply_condition_value, resolve_standard_annotation

    by_site, by_atom = {}, {}
    for i, (site, atom) in enumerate(zip(sites, arr.atom_name)):
        by_site.setdefault(site, []).append(i)
        by_atom[(*site, str(atom))] = i
    for rule in rules:
        cls = resolve_standard_annotation(rule["name"])
        if cls in (C_CRD, C_SEQ, C_IDX, C_CRDGRP, C_IDXGRP, C_INTCRD) or cls not in tuple(CONDITIONS) or cls.n_body != 1:
            raise ValueError(f"{rule['name']} is not a scalar design condition for fixed-length mutation")
        if cls.level == Level.RESIDUE and rule["atoms"]:
            raise ValueError(f"{rule['name']} requires whole residues")
        if issubclass(cls, SequenceProbability):
            value = rule["value"]
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError(f"{rule['name']} probability must be between 0 and 1")
        try:
            indices = {i for r in rule["residues"] for i in by_site[r["chain"], r["position"]]}
            for a in rule["atoms"]:
                indices.add(by_atom[a["chain"], a["position"], a["atom"]])
        except KeyError as exc:
            raise ValueError(f"{rule['name']} target absent from native input: {exc}") from exc
        if indices:
            _apply_condition_value(cls, arr, np.asarray(sorted(indices)), rule["value"])


def _condition(arr, request):
    import numpy as np
    from atomworks.ml.conditions import C_SEQ, C_CRD, C_IDX, CONDITIONS
    from rfproteina.conditions import C_HB, HBondEnum, SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN
    for condition in CONDITIONS:
        for name in (condition.full_name, *condition.aliases):
            if name in arr.get_annotation_categories():
                arr.del_annotation(name)
    sites, release_mask, fixed_mask = _masks(arr, request)
    C_SEQ.set_annotation_from_ground_truth(arr, ~release_mask)
    C_CRD.set_annotation_from_ground_truth(arr, fixed_mask)
    C_IDX.set_annotation(arr, np.ones(len(arr), dtype=bool))
    if request["plan"].get("conformer_ccd") is not None:
        from astrolabe.mutators.wrappers.rfd4_ligand_worker import condition_on_ccd
        condition_on_ccd(arr, sites, _mobile_ligand_atoms(request), request["plan"]["conformer_ccd"])
    hbond = C_HB.default_annotation(arr)
    seen = set()
    for condition in request["plan"]["hbonds"]:
        atom = condition["atom"]
        key = (atom["chain"], atom["position"], atom["atom"])
        if key in seen:
            raise ValueError(f"Duplicate C_HB atom condition: {key}")
        seen.add(key)
        selected = np.array([site == key[:2] for site in sites]) & (arr.atom_name == key[2])
        if selected.sum() != 1 or not fixed_mask[selected].all():
            raise ValueError(f"C_HB atom is missing or not a stable heavy atom: {key}")
        hbond[selected] = HBondEnum[condition["role"]].value
    if seen:
        C_HB.set_annotation(arr, hbond)
    rules = request["plan"].get("conditions", ())
    if rules:
        _apply_named_conditions(arr, sites, rules)
    # Unspecified channels retain the native probability mass. Only the banned
    # identities receive zero; no uniform prior is imposed on allowed tokens.
    for aa in request["plan"]["excluded_amino_acids"]:
        condition = SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN[_AA3[aa]]
        values = condition.annotation(arr, default="generate").copy()
        prohibited = release_mask & (arr.res_name != "CYS") if aa == "C" else release_mask
        if np.any(np.isfinite(values[prohibited]) & (values[prohibited] != 0)):
            raise ValueError(f"Explicit sequence probability conflicts with exclude_AA for {aa}")
        values[prohibited] = 0
        condition.set_annotation(arr, values)
    return arr


def _annotated(path):
    from atomworks.io.config import ParseConfig
    from atomworks.io.parser import parse
    config = ParseConfig(model=1, build_assembly=None, add_missing_atoms=False,
                         remove_ccds=(), remove_waters=False, fix_ligands_at_symmetry_centers=False,
                         fix_arginines=False, long_bond_policy="keep", struct_conn_distance_policy="keep",
                         hydrogen_policy="keep", load_standard_annotations=True,
                         return_atom_array_plus=True, add_bond_types_from_struct_conn=("covale", "disulf"))
    return parse(path, config=config)["asym_unit"][0]


def _check_annotations(expected, actual):
    import numpy as np
    from atomworks.ml.conditions import CONDITIONS
    if len(actual) != len(expected):
        raise ValueError("Annotated input round-trip changed atom inventory")
    for field in ("atom_name", "element", "res_name", "res_id", "chain_id", "charge", "chem_comp_type"):
        if field in expected.get_annotation_categories() and not np.array_equal(getattr(expected, field), getattr(actual, field)):
            raise ValueError(f"Annotated CIF changed input {field}")
    def bond_inventory(array):
        if array.bonds is None:
            return set()
        return {(min(int(a), int(b)), max(int(a), int(b)), int(order))
                for a, b, order in array.bonds.as_array()}
    if bond_inventory(expected) != bond_inventory(actual):
        raise ValueError("Annotated CIF changed covalent topology; this chain mapping is unsupported")
    if not np.allclose(expected.coord, actual.coord, atol=0.002, rtol=0):
        raise ValueError("Annotated CIF changed input coordinates")
    for condition in CONDITIONS:
        if condition.has_annotation(expected):
            if not condition.has_annotation(actual):
                raise ValueError(f"Annotation lost in CIF: {condition.name}")
            first, second = condition.annotation(expected), condition.annotation(actual)
            if np.asarray(first).dtype.kind in "fc":
                equal = np.allclose(first, second, equal_nan=True)
            else:
                equal = np.array_equal(first, second)
            if not equal:
                raise ValueError(f"Annotation changed in CIF: {condition.name}")
        elif condition.has_annotation(actual):
            raise ValueError(f"Unexpected inherited condition in CIF: {condition.name}")


def _prepare_input_array(root, request, *, record_repairs=False,
                         snapshot_bound=False, declared_snapshot=None):
    arr, mapping = _normalize(root, request)
    written_snapshot = None
    if "peptide_reference" in request and request["peptide_reference"] is not None:
        from astrolabe.mutators.state_protocol import validate_reference, validate_reference_content
        from astrolabe.mutators.wrappers.rfd4_peptide_input import (
            needs_peptide_input_repair,
            peptide_reference_snapshot_name,
            repair_peptide_inputs,
        )
        ref = request["peptide_reference"]
        expected_snapshot = peptide_reference_snapshot_name(ref)
        snapshot_path = root / expected_snapshot
        proteins = {c["chain"] for c in request["chains"] if c.get("kind", "protein") == "protein"}
        needs_repair = needs_peptide_input_repair(arr, proteins)
        ligand_codes = {c["sequence"] for c in request["chains"] if c.get("kind") == "ligand"}
        topology = _topology(request)

        def _apply_repair(verified_path):
            reference = _raw_structure(
                verified_path,
                inverse=True,
                ligand_codes=ligand_codes,
                topology=topology,
            )
            _, _, fixed = _masks(arr, request)
            return repair_peptide_inputs(arr, reference, proteins, fixed)

        if record_repairs:
            ref_path = Path(validate_reference(ref))
            if snapshot_path.is_symlink():
                raise ValueError(f"Peptide reference snapshot must not be a symlink: {expected_snapshot}")
            if needs_repair:
                try:
                    snapshot_path.write_bytes(ref_path.read_bytes())
                    repairs = _apply_repair(Path(validate_reference_content(ref, snapshot_path)))
                except Exception:
                    snapshot_path.unlink(missing_ok=True)
                    raise
                if repairs:
                    (root / "peptide_input_repairs.json").write_text(json.dumps(repairs, indent=2))
                    written_snapshot = expected_snapshot
                else:
                    snapshot_path.unlink(missing_ok=True)
        elif snapshot_bound:
            verified = None
            if declared_snapshot is not None:
                if declared_snapshot != expected_snapshot:
                    raise ValueError(f"Unexpected peptide reference snapshot name: {declared_snapshot}")
                if snapshot_path.is_symlink():
                    raise ValueError(f"Peptide reference snapshot must not be a symlink: {expected_snapshot}")
                if not snapshot_path.is_file():
                    raise ValueError(f"Missing peptide reference snapshot: {expected_snapshot}")
                verified = Path(validate_reference_content(ref, snapshot_path))
                if not needs_repair:
                    raise ValueError("Unexpected peptide reference snapshot for input requiring no repair")
            if needs_repair:
                if verified is None:
                    raise ValueError("Peptide input repair requires a manifest-declared peptide reference snapshot")
                _apply_repair(verified)
        else:
            if snapshot_path.is_symlink():
                raise ValueError(f"Peptide reference snapshot must not be a symlink: {expected_snapshot}")
            if needs_repair:
                if snapshot_path.exists():
                    if not snapshot_path.is_file():
                        raise ValueError(f"Peptide reference snapshot must be a regular file: {expected_snapshot}")
                    verified = Path(validate_reference_content(ref, snapshot_path))
                else:
                    verified = Path(validate_reference(ref))
                _apply_repair(verified)
    elif snapshot_bound and declared_snapshot is not None:
        raise ValueError(f"Unexpected peptide reference snapshot: {declared_snapshot}")
    return _condition(arr, request), mapping, written_snapshot


def prepare(payload):
    if payload["request"]["plan"].get("reconstruction") is not None:
        return _unindexed_worker().prepare(payload, sys.modules[__name__])
    from atomworks.io.utils.io_utils import to_cif_file
    root, request = Path(payload["root"]), payload["request"]
    arr, mapping, written_snapshot = _prepare_input_array(root, request, record_repairs=True)
    path = root / "annotated_input.cif"
    to_cif_file(arr, path, save_standard_annotations=True, chain_disambiguation="chain_iid")
    _check_annotations(arr, _annotated(path))
    result = {"mapping": mapping, "atom_count": len(arr), "projection": _projection(mapping, len(arr))}
    if written_snapshot is not None:
        result["peptide_reference_snapshot"] = written_snapshot
    return result


def validate(payload):
    request = payload["request"]
    output_kind = request.get("output_kind", "structure")
    if output_kind not in {"structure", "sequence_only"}:
        raise ValueError("Unknown RFD4 output kind")
    if output_kind == "sequence_only" and (request.get("mode") != "inverse_folding"
            or request["plan"].get("fixed_backbone") is None or payload["max_fixed_atom_rmsd"] is not None):
        raise ValueError("sequence_only requires indexed inverse_folding with record_only geometry")
    if payload["request"]["plan"].get("reconstruction") is not None:
        return _unindexed_worker().validate(payload, sys.modules[__name__])
    import numpy as np
    root, request = Path(payload["root"]), payload["request"]
    arr, mapping, _ = _prepare_input_array(
        root,
        request,
        record_repairs=False,
        snapshot_bound="peptide_reference_snapshot" in payload,
        declared_snapshot=payload.get("peptide_reference_snapshot"),
    )
    _check_annotations(arr, _annotated(root / "annotated_input.cif"))
    ligand_codes = {chain["sequence"] for chain in request["chains"]
                    if chain.get("kind", "protein") == "ligand"}
    inverse = request.get("mode") == "inverse_folding"
    topology = _topology(request)
    output = _raw_structure(root / "generated.cif", ligand_codes=ligand_codes, inverse=inverse,
                            topology=topology, strict_covalent_cif=True)
    if (inverse and "auth_atom_id" in output.get_annotation_categories()
            and not np.array_equal(output.auth_atom_id, output.label_atom_id)):
        raise ValueError("Native output author/label atom mapping disagrees")
    if inverse and not np.array_equal(output.chain_id, output.label_asym_id):
        raise ValueError("Native output author/label chain mapping disagrees")
    by_native = {entry["native_chain"]: entry["chain"] for entry in mapping}
    if set(map(str, output.chain_id)) != set(by_native):
        raise ValueError("Native output changed physical chain inventory")
    specs = {chain["chain"]: chain for chain in request["chains"]}
    blocks = _inventory(output, {native: specs[chain] for native, chain in by_native.items()}, topology)
    source_ligands = {entry["chain"]: entry["retained_chemistry"] for entry in mapping
                      if entry.get("kind") == "ligand"}
    sequences = {c["chain"]: [] for c in request["chains"]}
    native_counts = {chain: 0 for chain in by_native}
    atoms = {}
    output_mapping = []
    for start, stop in blocks:
        native = str(output.chain_id[start])
        native_counts[native] += 1
        chain, ordinal = by_native[native], native_counts[native]
        ligand = specs[chain].get("kind", "protein") == "ligand"
        if inverse and (int(output.res_id[start]) != ordinal or str(output.ins_code[start]).strip()
                        or (not ligand and not np.all(output.label_seq_id[start:stop] == str(ordinal)))):
            raise ValueError(f"Native output changed residue mapping: {native}/{ordinal}")
        if ligand and _ligand_chemistry(output[start:stop]) != source_ligands[chain]:
            raise ValueError(f"Native output changed ligand heavy atoms, elements, charges or bond topology: {chain}")
        sequences[chain].append(str(output.res_name[start]) if ligand else _AA1[str(output.res_name[start])])
        output_mapping.append({"chain": chain, "position": ordinal,
                               "output_chain": native, "output_residue": int(output.res_id[start]),
                               "output_insertion_code": str(output.ins_code[start])})
        for index in range(start, stop):
            atoms[(chain, ordinal, str(output.atom_name[index]))] = index
    sites, release_mask, fixed_mask = _masks(arr, request)
    released = set(site for site, release in zip(sites, release_mask) if release)
    excluded = set(request["plan"]["excluded_amino_acids"])
    for chain in request["chains"]:
        actual = "".join(sequences[chain["chain"]])
        if chain.get("kind", "protein") == "ligand":
            if len(sequences[chain["chain"]]) != 1 or actual != chain["sequence"]:
                raise ValueError(f"Native output changed ligand CCD identity: {chain['chain']}")
            continue
        if len(actual) != len(chain["sequence"]):
            raise ValueError(f"Native output changed chain length: {chain['chain']}")
        for ordinal, (old, new) in enumerate(zip(chain["sequence"], actual), 1):
            if (chain["chain"], ordinal) not in released and old != new:
                raise ValueError(f"Native output changed a fixed identity: {chain['chain']}/{ordinal}")
            if ((chain["chain"], ordinal) in released and new in excluded
                    and not (old == new == "C")):
                raise ValueError(f"Native output violated a sequence exclusion: {chain['chain']}/{ordinal}")
    source_coords, generated_coords = [], []
    if inverse:
        source_ligand_atoms = {(*site, str(name)) for site, name in zip(sites, arr.atom_name)
                               if site[0] in source_ligands}
        if source_ligand_atoms != {key for key in atoms if key[0] in source_ligands}:
            raise ValueError("inverse_folding changed the fixed ligand atom inventory")
    for index in np.flatnonzero(fixed_mask):
        if not inverse and arr.element[index] in {"H", "D"}:
            continue
        key = (*sites[index], str(arr.atom_name[index]))
        if key not in atoms:
            raise ValueError(f"Fixed atom missing from output: {key}")
        source_coords.append(arr.coord[index])
        generated_coords.append(output.coord[atoms[key]])
    rmsd = unaligned = None
    rotation = translation = None
    inverse_evidence = {}
    legacy_frame_gate = inverse and request["plan"].get("fixed_backbone") is None
    rmsd_limit = payload["max_fixed_atom_rmsd"]
    if source_coords:
        first, second = np.asarray(source_coords, dtype=np.float64), np.asarray(generated_coords, dtype=np.float64)
        if inverse:
            # No alignment or averaging. Allow only the precision of the
            # native three-decimal CIF writer (Angstrom, per atom).
            displacement = np.linalg.norm(second - first, axis=1)
            maximum = float(displacement.max())
            if legacy_frame_gate and maximum > 0.001:
                raise ValueError(f"inverse_folding moved a fixed atom by {maximum:.6g} A in the source frame")
            inverse_evidence = {"fixed_atom_max_displacement_angstrom": maximum,
                                "fixed_atom_displacement_limit_angstrom": 0.001 if legacy_frame_gate else None}
        unaligned = float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))
        x, y = first - first.mean(0), second - second.mean(0)
        u, _, vt = np.linalg.svd(y.T @ x)
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(u @ vt)
        transform = u @ correction @ vt
        shift = first.mean(0) - second.mean(0) @ transform
        rmsd = float(np.sqrt(np.mean(np.sum((second @ transform + shift - first) ** 2, axis=1))))
        rotation, translation = transform.tolist(), shift.tolist()
        if not np.isfinite(rmsd) or rmsd_limit is not None and rmsd > rmsd_limit:
            raise ValueError(f"Native-representable fixed heavy atom RMSD {rmsd:.6g} A exceeds engineering gate {payload['max_fixed_atom_rmsd']} A")
    if topology is not None:
        p, l = topology.protein, topology.ligand
        a, b = (atoms[(r.chain, r.position, r.atom)] for r in (p, l))
        inverse_evidence["covalent_link"] = {
            "protein": vars(p), "ligand": vars(l), "order": "single", "source": "native struct_conn",
            "ligand_product_charge": int(output.charge[b]),
            "generated_distance_angstrom": float(np.linalg.norm(output.coord[a] - output.coord[b])),
        }
    return {**inverse_evidence, "mode": request.get("mode", "partial"),
            "sequences": [[c["chain"], "".join(sequences[c["chain"]])] for c in request["chains"]],
            "mapping": mapping, "output_mapping": output_mapping,
            "projection": _projection(mapping, len(arr)),
            "input_atom_count": len(arr), "generated_atom_count": len(output),
            "fixed_atom_rmsd_scope": ("explicit_protein_atom_masks_and_ligand_atoms" if request["plan"].get("fixed_backbone") is not None else
                                      "source_frame_protein_N_CA_C_O_and_ligand_atoms" if inverse else
                                      "native_representable_fixed_heavy_atoms_excluding_projected_OXT"),
            "fixed_heavy_atom_count": len(source_coords), "fixed_atom_rmsd_angstrom": rmsd,
            "fixed_atom_unaligned_rmsd_angstrom": unaligned,
            "fixed_atom_alignment": {"rotation": rotation, "translation": translation},
            "max_fixed_atom_rmsd_angstrom": payload["max_fixed_atom_rmsd"],
            "fixed_atom_gate": ("per_atom_source_frame_CIF_precision" if legacy_frame_gate else
                                "record_only" if rmsd_limit is None else "aligned_rmsd"),
            "structure_status": "sequence_evidence_only" if output_kind == "sequence_only" else "generated_unrefolded"}


def _unindexed_worker():
    if __package__:
        from . import rfd4_unindexed_worker
    else:
        import rfd4_unindexed_worker
    return rfd4_unindexed_worker


def interaction_metrics(payload):
    """The native terminal interaction reward inputs, without model construction."""
    import math
    from rfproteina.metrics.interaction_metrics import get_interaction_metrics
    values = get_interaction_metrics(_annotated(Path(payload["structure_path"])))
    required = {"hbond_atom_pair_count_coi", "hydrophobic_atom_pair_count_coi"}
    for key in required:
        if key not in values or not math.isfinite(float(values[key])):
            raise ValueError(f"Native interaction metric is missing or nonfinite: {key}")
    return {key: float(value) if math.isfinite(float(value)) else None
            for key, value in values.items()}


def _check_covalent_batch(batch, request):
    """Inspect the *collated* model input, not just the annotated CIF."""
    import numpy as np
    from atomworks.ml.conditions import C_CRD, C_SEQ
    from rfproteina.datapipes.pipeline import build_atom37_slots
    from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
    link = _topology(request)
    arr, = batch["atom_array_batch"]
    def endpoint(ref, component):
        index, = np.flatnonzero((arr.chain_id == ref.chain) & (arr.res_id == ref.position)
                                & (arr.res_name == component) & (arr.atom_name == ref.atom))
        return int(index)
    sg, cab = endpoint(link.protein, "CYS"), endpoint(link.ligand, "ZBV")
    neighbors, orders = arr.bonds.get_bonds(sg)
    if list(orders[neighbors == cab]) != [1]:
        raise ValueError("Proteina dataset lost the explicit SG–CAB single bond")
    i, j = int(arr.token_id[sg]), int(arr.token_id[cab])
    for u, v in ((i, j), (j, i)):
        if not (batch["bond_mask"][0, u, v].item() and batch["bond_order"][0, u, v].item() == 1
                and batch["token_bond_path_length"][0, u, v].item() == 1):
            raise ValueError("Proteina model input lost the covalent bond features")
    ligand = arr.chain_id == link.ligand.chain
    if not np.array_equal(batch["charge"][0, arr.token_id[ligand], 1].cpu().numpy(), arr.charge[ligand]):
        raise ValueError("Proteina changed bound ligand atom charges during featurization")
    ca = (arr.atom_name == "CA") & ~ligand
    released = (batch[C_SEQ.full_name][0, arr.token_id[ca]] == UNIFIED_ATOM37_ENCODING.token_to_idx["<M>"])
    observed = set(zip(arr.chain_id[ca][released.cpu().numpy()], arr.res_id[ca][released.cpu().numpy()]))
    expected = {(r["chain"], r["position"]) for r in request["plan"]["sequence_release"]}
    _, _, fixed = _masks(arr, request, physical_chains=arr.chain_id)
    coord_condition = batch[C_CRD.full_name][0, arr.token_id, build_atom37_slots(arr)]
    if (observed != expected or not np.array_equal(C_CRD.mask(arr), fixed)
            or not np.array_equal(coord_condition.isfinite().all(-1).cpu().numpy(), fixed)):
        raise ValueError("Proteina changed the coordinate or sequence-release mask")
    return {"tokens": [i, j], "bond_mask": True, "bond_order": 1, "token_bond_path_length": 1,
            "bound_CAB_charge": int(batch["charge"][0, j, 1]), "fixed_atoms": int(fixed.sum()),
            "sequence_release_count": len(observed)}


def _inverse_model_class(base):
    class InverseProteina(base):
        covalent_request = None
        covalent_features = None
        mobile_request = None

        def validation_step(self, batch, batch_idx, dataloader_idx=0):
            self.batch_widths.append(len(batch["example_id_batch"]))
            if self.covalent_request is not None:
                self.covalent_features = _check_covalent_batch(batch, self.covalent_request)
            if self.mobile_request is None:
                return super().validation_step(batch, batch_idx, dataloader_idx)
            from astrolabe.mutators.wrappers.rfd4_ligand_worker import mobile_ligand_sampling
            mobile, conformer = self.mobile_request
            with mobile_ligand_sampling(self.fm, mobile, conformer):
                return super().validation_step(batch, batch_idx, dataloader_idx)

        def _format_sample_local_latents(self, x, ret_mode, batch):
            # Constrain the sequence readout BEFORE the native coordinate decoder.
            # Only changing to a banned identity is forbidden; the parent identity remains legal.
            import torch
            from rfproteina.encoding import UNIFIED_ATOM37_ENCODING
            exclusions = getattr(self, "new_identity_exclusions", ())
            if exclusions and batch.get("sequence_logits") is not None:
                logits = batch["sequence_logits"].clone()
                for member, atoms in enumerate(batch["atom_array_batch"]):
                    for aa in exclusions:
                        component = _AA3[aa]
                        sites = (atoms.atom_name == "CA") & (atoms.res_name != component)
                        tokens = torch.as_tensor(atoms.token_id[sites].copy(), device=logits.device, dtype=torch.long)
                        logits[member, tokens, UNIFIED_ATOM37_ENCODING.token_to_idx[component]] = -torch.inf
                batch = {**batch, "sequence_logits": logits}
            return super()._format_sample_local_latents(x, ret_mode, batch)

        def _process_single_sample_to_atom_array(self, coords, residue_type, padding_mask,
                                                 input_atom_array, **kwargs):
            if self.covalent_request is not None:
                import numpy as np
                from atomworks.ml.conditions import C_CRD
                # CenterOnCoordinateConditionedAtoms subtracts this exact
                # centroid, including from C_CRD. Undo only that translation
                # at the tensor-to-structure boundary, before the native writer.
                # Never fit a transform here, move individual atoms or add edges.
                aa = input_atom_array.copy()
                fixed = C_CRD.mask(aa)
                origin = np.nanmean(aa.coord[fixed] if fixed.any() else aa.coord, axis=0)
                if not np.allclose(aa.coord_to_be_noised, aa.coord - origin, rtol=0, atol=1e-5):
                    raise ValueError("Unsupported Proteina inverse-folding export frame")
                if kwargs.get("atom_mask") is None:
                    raise ValueError("Covalent export requires the native decoded atom mask")
                coords = coords.float()
                coords = coords + coords.new_tensor(origin) * kwargs["atom_mask"][..., None]
                # atom_site is written at 0.001 Å, C_CRD retains higher
                # precision. Do not recreate C_CRD from rounded atom_site.
                if fixed.any():
                    C_CRD.set_annotation(aa, C_CRD.annotation(aa) + origin)
                input_atom_array = aa
            return super()._process_single_sample_to_atom_array(
                coords, residue_type, padding_mask, input_atom_array, **kwargs)

    return InverseProteina


def _register_resident_strategy():
    """Keep checkpoint tensors on the assigned GPU when a per-request Trainer exits."""
    import torch
    from lightning.pytorch.strategies import SingleDeviceStrategy, StrategyRegistry

    name = "astrolabe_rfd4_resident"
    if name in StrategyRegistry:
        return name

    class ResidentSingleDevice(SingleDeviceStrategy):
        def __init__(self):
            super().__init__(device=torch.device("cuda", torch.cuda.current_device()))

        def teardown(self):
            # Lightning owns the Trainer plugins. The daemon owns this module.
            # Detach only while Strategy.teardown would move it back to CPU.
            module = self._lightning_module
            self._lightning_module = None
            try:
                super().teardown()
            finally:
                self._lightning_module = module

    StrategyRegistry.register(name, ResidentSingleDevice)
    return name


def _load(settings):
    _compose(settings)
    from omegaconf import OmegaConf
    from rfproteina.proteina import Proteina
    from rfproteina.generate import run_generation
    loader = (_inverse_model_class(Proteina) if settings["generation"].get("mode") == "inverse_folding"
              else Proteina)
    strategy = _register_resident_strategy()
    load_start = time.monotonic()
    model = loader.from_pretrained(settings["model_dir"], local_files_only=True)

    load_seconds = time.monotonic() - load_start
    instance = uuid.uuid4().hex
    requests = 0

    def infer(payload):
        nonlocal requests
        requests += 1
        started = time.monotonic()
        mode = settings["generation"].get("mode", "partial")
        if payload["request"].get("mode", "partial") != mode:
            raise ValueError("RFD4 resident generation mode differs from request")
        root = Path(payload["root"])
        members = payload.get("members") or [payload]
        prepared = [prepare(member) for member in members]
        if len(members) > 1:
            # Unique stems are Proteina dataset IDs. Never infer sample order from a glob.
            inputs = []
            for index, member in enumerate(members):
                directory = Path(member["root"])
                path = directory / f"member_{index:03}.cif"
                os.link(directory / "annotated_input.cif", path)
                inputs.append(str(path))
        else:
            inputs = str(root / "annotated_input.cif")
        # A unique parent also isolates native results_<run>_<job>.csv skip checks.
        run_root = root / "native"
        run_root.mkdir(exist_ok=False)
        cfg = _compose(settings, inputs=inputs,
                       out_dir=str(run_root / "outputs"), seed=payload["request"]["seed"])
        resolved = OmegaConf.to_container(cfg, resolve=True)
        (root / "native_config.json").write_text(json.dumps(resolved, sort_keys=True, indent=2))
        covalent = payload["request"].get("topology") is not None
        mobile = _mobile_ligand_atoms(payload["request"])
        if mobile:
            model.mobile_request = (mobile, payload["request"]["plan"].get("conformer_ccd") is not None)
        if covalent:
            model.covalent_request = payload["request"]
            model.covalent_features = None
        # Native run_generation builds a fresh Trainer and seeds every request.
        # Lightning accepts registered strategies through its Trainer environment.
        # Only select ours for the standard single-device generation path.
        use_resident_strategy = (cfg.hardware.ngpus_per_node_ == cfg.hardware.nnodes_ == 1
                                 and "PL_TRAINER_STRATEGY" not in os.environ)
        if use_resident_strategy:
            os.environ["PL_TRAINER_STRATEGY"] = strategy
        devices_before = sorted({str(parameter.device) for parameter in model.parameters()})
        if mode == "inverse_folding":
            model.batch_widths = []
            model.new_identity_exclusions = [aa for aa in payload["request"]["plan"]["excluded_amino_acids"] if aa == "C"]
        sampling_start = time.monotonic()
        try:
            run_generation(cfg, model=model)
        finally:
            if use_resident_strategy:
                del os.environ["PL_TRAINER_STRATEGY"]
            if mobile:
                model.mobile_request = None
            if covalent:
                model.covalent_request = None
        sampling_seconds = time.monotonic() - sampling_start
        devices_after = sorted({str(parameter.device) for parameter in model.parameters()})
        if use_resident_strategy and not all(device.startswith("cuda:") for device in devices_after):
            raise RuntimeError(f"RFD4 resident weights left CUDA after inference: {devices_after}")
        if covalent and model.covalent_features is None:
            raise ValueError("No native covalent model batch was consumed")
        output_dir = run_root / "outputs/inference_samples"
        outputs = sorted(output_dir.rglob("*_generated.cif"))
        if len(outputs) != len(members):
            raise RuntimeError(f"Expected {len(members)} native RFD4 samples, got {len(outputs)}")
        if len(members) > 1 and model.batch_widths != [len(members)]:
            raise RuntimeError(f"RFD4 did not consume one model batch: {model.batch_widths}")
        validations = []
        for index, (member, expected) in enumerate(zip(members, prepared)):
            name = f"member_{index:03}" if len(members) > 1 else "annotated_input"
            path = output_dir / name / f"{name}_generated.cif" if len(members) > 1 else outputs[0]
            if not path.is_file() or not path.resolve().is_relative_to(run_root.resolve()):
                raise RuntimeError(f"Missing or misplaced RFD4 output: {name}")
            shutil.copyfile(path, Path(member["root"]) / "generated.cif")
            validate_member = {**member, "peptide_reference_snapshot": expected.get("peptide_reference_snapshot")}
            validation = validate(validate_member)
            if validation["mapping"] != expected["mapping"]:
                raise RuntimeError(f"Input mapping changed during generation: {name}")
            validations.append(validation)
        return {"validation": validations[0], "member_validations": validations, "provenance": {"mode": mode, "effective_config": resolved,
                "resident": {"model_instance": instance, "pid": os.getpid(), "request_number": requests,
                             "weight_load_seconds": load_seconds, "devices_before": devices_before,
                             "devices_after": devices_after, "sampling_seconds": sampling_seconds,
                             "batch_widths": getattr(model, "batch_widths", []),
                             "worker_seconds": time.monotonic() - started},
                **({"covalent_features": model.covalent_features} if covalent else {}),
                **({"sampled_ligand_atoms": len(mobile)} if mobile else {}),
                "loader": "Proteina.from_pretrained(local_files_only=True)",
                "generation": "run_generation(cfg, model=resident)", "uplift": False,
                "structure_status": ("sequence_evidence_only" if payload["request"].get("output_kind") == "sequence_only"
                                     else "generated_unrefolded")}}

    return infer, {"backend": "native_rfd4", "model_dir": settings["model_dir"]}


def create_handler(settings):
    from astrolabe.runtime.model_execution import kernel_handler
    return kernel_handler(settings, _load, torch_device="cuda")


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    operation = sys.argv[1]
    result = {"prepare": prepare, "validate": validate,
              "interaction_metrics": interaction_metrics}[operation](payload)
    print("RFD4_RESULT=" + json.dumps(result, sort_keys=True, allow_nan=False))
