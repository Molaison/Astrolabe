"""Read coordinate evidence once per selection context; analyse occurrence-local sites."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from astrolabe.selectors.selection import AtomName, Chain, Site


def read_model(path):
    import gemmi

    structure = gemmi.read_structure(str(path), merge_chain_parts=True)
    if len(structure) != 1:
        raise ValueError(f"Selector needs one coordinate model: {path} has {len(structure)}")
    return structure[0]


def _residue_kind(residue):
    import gemmi

    info = gemmi.find_tabulated_residue(residue.name)
    if info.is_amino_acid():
        return "p", info.one_letter_code.upper()
    if info.is_nucleic_acid():
        return "r", info.one_letter_code.upper()
    if info.is_water():
        return "water", None
    return "ligand", None


def infer_structure_chains(paths):
    models = {}
    chains = []
    for complex_name, path in paths.items():
        key = Path(path)
        if key not in models:
            models[key] = read_model(path)
        for chain in models[key]:
            residues = [_residue_kind(residue) for residue in chain]
            polymer = [(kind, code) for kind, code in residues if code is not None]
            if residues and all(kind == "water" for kind, _ in residues):
                continue
            kind = polymer[0][0] if polymer else "ligand"
            if polymer and any(group not in {kind, "water"} for group, _ in residues):
                raise ValueError(
                    f"Mixed polymer/non-polymer author chain {complex_name}.{chain.name}; "
                    "use coordinates with separate chain IDs"
                )
            sequence = "".join(code for _, code in polymer) if polymer else None
            # Equal author IDs across independent files do not establish chain identity.
            chains.append(Chain(complex_name, chain.name, f"{complex_name}:{chain.name}", sequence, polymer_type=kind))
    return tuple(chains), models


@dataclass(frozen=True)
class Atoms:
    sites: tuple[Site, ...]
    xyz: np.ndarray
    names: np.ndarray
    residue_names: np.ndarray
    elements: np.ndarray
    b_factors: np.ndarray
    residue_labels: dict[Site, tuple[str, int, str, str]]


class CoordinateAnalysis:
    def __init__(self, context):
        self.context = context
        self._atoms = {}
        self._trees = {}
        self._pair_distances = {}
        self._sasa = {}
        self._energy_poses = {}
        self._energies = {}

    def atoms(self, chain: Chain) -> Atoms:
        if chain.key not in self._atoms:
            self._atoms[chain.key] = self._read_atoms(chain)
        return self._atoms[chain.key]

    def _read_atoms(self, chain):
        model = self.context.model(chain.complex)
        candidates = [entry for entry in model if entry.name == chain.name]
        if len(candidates) != 1:
            raise ValueError(f"Expected one coordinate chain for {chain.key}, found {len(candidates)}")

        sites, xyz, names, residue_names, elements, b_factors = [], [], [], [], [], []
        polymer_codes = []
        residue_labels = {}
        for residue in candidates[0]:
            kind, code = _residue_kind(residue)
            if kind == "water":
                continue
            if chain.sequence is not None:
                if code is None:
                    continue
                if kind != ("r" if chain.polymer_type == "d" else chain.polymer_type):
                    raise ValueError(f"Unexpected polymer type on {chain.key} at {residue.seqid}")
                polymer_codes.append(code)
                site = chain.site(len(polymer_codes))
                residue_labels[site] = (chain.name, residue.seqid.num, residue.seqid.icode.strip(), residue.name)
            # Choose an alternate location per atom by occupancy, then prefer blank/A.
            atom_by_name = {}
            for atom in residue:
                if atom.element.is_hydrogen:
                    continue
                previous = atom_by_name.get(atom.name)
                priority = (atom.occ, atom.altloc in {"\0", " ", "A"}, -ord(atom.altloc))
                if previous is None or priority > previous[0]:
                    atom_by_name[atom.name] = (priority, atom)
            for _, atom in atom_by_name.values():
                if chain.sequence is None:
                    site = chain.site(AtomName(
                        residue.seqid.num, residue.seqid.icode.strip(), residue.name, atom.name,
                    ))
                sites.append(site)
                xyz.append((atom.pos.x, atom.pos.y, atom.pos.z))
                names.append(atom.name)
                residue_names.append(residue.name)
                elements.append(atom.element.name)
                b_factors.append(atom.b_iso)
        if chain.sequence is not None and "".join(polymer_codes) != chain.sequence.upper():
            raise ValueError(
                f"Coordinate residues do not match the declared sequence for {chain.key} "
                f"({len(polymer_codes)} vs {len(chain.sequence)} residues); "
                "selector will not infer a residue mapping"
            )
        if not sites or not np.all(np.isfinite(xyz)):
            raise ValueError(f"No usable heavy-atom coordinates for {chain.key}")
        if chain.sequence is None and len(sites) != len(set(sites)):
            raise ValueError(f"Ambiguous local ligand atom IDs on {chain.key}")
        return Atoms(
            tuple(sites), np.asarray(xyz), np.asarray(names), np.asarray(residue_names),
            np.asarray(elements), np.asarray(b_factors), residue_labels,
        )

    def _tree_input(self, chain, mode, elements):
        from scipy.spatial import cKDTree

        key = chain.key, mode, elements
        if key not in self._trees:
            atoms = self.atoms(chain)
            if chain.sequence is None or mode == "heavy_atom":
                indices = np.arange(len(atoms.sites))
            elif mode == "ca":
                indices = np.flatnonzero(atoms.names == "CA")
            else:
                indices = np.flatnonzero(~np.isin(atoms.names, ("N", "CA", "C", "O", "OXT")))
            if elements is not None:
                indices = indices[np.isin(atoms.elements[indices], elements)]
            points = atoms.xyz[indices]
            self._trees[key] = points, tuple(atoms.sites[i] for i in indices), cKDTree(points)
        return self._trees[key]

    def _nearest_sites(self, chain, partner, mode, elements):
        key = chain.key, partner.key, mode, elements
        if key not in self._pair_distances:
            points, sites, _ = self._tree_input(chain, mode, elements[0])
            _, _, tree = self._tree_input(partner, mode, elements[1])
            minimum = {}
            for site, distance in zip(sites, tree.query(points)[0]):
                minimum[site] = min(minimum.get(site, float("inf")), distance)
            self._pair_distances[key] = minimum
        return self._pair_distances[key]

    def _interface_pairs(self, left, right, side):
        left, right = {chain.key for chain in left}, {chain.key for chain in right}
        complexes = {}
        for key in sorted(left | right):
            complexes.setdefault(key[0], []).append(key)
        for keys in complexes.values():
            for first, second in combinations(keys, 2):
                for source, partner in ((first, second), (second, first)):
                    if ((side != "partner" and source in left and partner in right)
                            or (side != "source" and source in right and partner in left)):
                        yield self.context.by_chain[source], self.context.by_chain[partner]

    def interface(self, left, right, *, mode, side, lower, upper, element_filter=(None, None)):
        values = {}
        for source, partner in self._interface_pairs(left, right, side):
            for site, distance in self._nearest_sites(source, partner, mode, element_filter).items():
                values[site] = min(values.get(site, float("inf")), distance)
        return {site for site, distance in values.items() if lower <= distance <= upper}

    def atom_array(self, chain_keys):
        from biotite.structure import AtomArray

        parts = [self.atoms(self.context.by_chain[chain_key]) for chain_key in chain_keys]
        sites = tuple(site for atoms in parts for site in atoms.sites)
        array = AtomArray(len(sites))
        array.coord = np.concatenate([atoms.xyz for atoms in parts]).astype(np.float32)
        array.atom_name = np.concatenate([atoms.names for atoms in parts])
        array.res_name = np.concatenate([atoms.residue_names for atoms in parts])
        array.element = np.concatenate([atoms.elements for atoms in parts])
        array.chain_id = np.asarray([site.chain for site in sites])
        array.res_id = np.asarray([
            site.position.residue_number if isinstance(site.position, AtomName) else site.position
            for site in sites
        ])
        array.hetero = np.asarray([isinstance(site.position, AtomName) for site in sites])
        return array, sites

    def sasa(self, chains):
        """Heavy-atom SASA with explicit Gemmi radii and 1.4 Å probe."""
        import gemmi
        from biotite.structure import sasa

        key = tuple(sorted(chain.key for chain in chains))
        if key not in self._sasa:
            array, sites = self.atom_array(key)
            radii = np.asarray([gemmi.Element(element).vdw_r for element in array.element], dtype=np.float32)
            if not np.all(np.isfinite(radii) & (radii > 0)):
                raise ValueError(f"Invalid SASA element radii on chains {key}")
            areas = sasa(array, probe_radius=1.4, ignore_ions=False, point_number=512, vdw_radii=radii)
            values = {}
            for site, area in zip(sites, areas):
                if not np.isfinite(area):
                    raise ValueError(f"Biotite did not return SASA for {site}")
                values[site] = values.get(site, 0.0) + float(area)
            self._sasa[key] = values
        return self._sasa[key]

    def buried_interface(self, left, right, *, side, cutoff):
        sites = set()
        for source, partner in self._interface_pairs(left, right, side):
            unbound = self.sasa((source,))
            bound = self.sasa((source, partner))
            sites.update(site for site, area in unbound.items() if area - bound[site] > cutoff)
        return sites

    def interface_energy(self, left, right, *, term, side="both"):
        """TMol term values by residue, summed over the specified partner chains."""
        from astrolabe.selectors.interface_energy import tmol_pose, tmol_term

        pairs_by_complex = {}
        for source, partner in self._interface_pairs(left, right, side):
            pairs_by_complex.setdefault(source.complex, []).append((source.key, partner.key))
        energies = {}
        for pairs in pairs_by_complex.values():
            key = tuple(sorted({chain for pair in pairs for chain in pair}))
            if key not in self._energy_poses:
                chains = [self.context.by_chain[chain_key] for chain_key in key]
                if any(chain.polymer_type != "p" or chain.sequence is None for chain in chains):
                    raise ValueError("The selector TMol adapter currently requires protein chains")
                labels = {
                    label: site
                    for chain in chains
                    for site, label in self.atoms(chain).residue_labels.items()
                }
                if len(labels) != sum(len(chain.sequence) for chain in chains):
                    raise ValueError("Coordinate author labels do not uniquely identify TMol residues")
                self._energy_poses[key] = tmol_pose(
                    self.context.structures[key[0][0]], {chain.name for chain in chains}, labels,
                )
            pose, indexed_sites = self._energy_poses[key]
            if (key, term) not in self._energies:
                self._energies[key, term] = tmol_term(pose, term)
            matrix = self._energies[key, term]
            by_chain = {}
            for index, site in enumerate(indexed_sites):
                by_chain.setdefault((site.complex, site.chain), []).append(index)
            for source, partner in pairs:
                indices = by_chain[source]
                values = matrix[np.ix_(indices, by_chain[partner])].sum(axis=1)
                for index, value in zip(indices, values):
                    site = indexed_sites[index]
                    energies[site] = energies.get(site, 0.0) + float(value)
        return energies
