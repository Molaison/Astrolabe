"""Read coordinate evidence once per selection context; analyse occurrence-local sites."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType

import numpy as np

from astrolabe.selectors.selection import AtomName, Chain, Site


UNMEASURED_BFACTOR_REMARK = "ASTROLABE working_sequence_sync: B-factor confidence unavailable"


def require_bfactor_measurement(path, *, evaluation=None, assembly=None, coordinate_source=None):
    """Reject B-factor evidence invalidated by sequence threading.

    Follow the existing delivery lineage through later coordinate transforms.
    Native coordinate remarks also protect consumers that receive only a path
    rather than the Scores carrying that lineage. A selection context supplies
    its bound coordinate source so remarks and atoms describe the same content.
    """
    path = Path(path)
    unavailable = False
    histories = getattr(evaluation, "derived_structures", None) or {}
    for records in ([histories.get(assembly, ())] if assembly is not None else histories.values()):
        current = path.absolute()
        for record in reversed(records):
            if record.output_path is None or Path(record.output_path).absolute() != current:
                continue
            if record.operation == "working_sequence_sync":
                unavailable = True
                break
            current = Path(record.source_path).absolute()
    if not unavailable:
        import gemmi

        if coordinate_source is not None:
            contents = coordinate_source.contents
            format_name = coordinate_source.format_name
            if not isinstance(contents, bytes) or not contents or format_name not in {"Pdb", "Mmcif"}:
                raise ValueError(f"{assembly or path}: missing or invalid bound coordinate snapshot for B-factor selection")
            try:
                if format_name == "Mmcif":
                    block = gemmi.cif.read_string(contents.decode("utf-8")).sole_block()
                    remarks = block.find_values("_database_PDB_remark.text")
                    structure = gemmi.make_structure_from_block(block)
                else:
                    structure = gemmi.read_structure_string(contents, format=gemmi.CoorFormat.Pdb)
                    remarks = structure.raw_remarks
                if len(structure) != 1 or not any(
                    len(residue) for chain in structure[0] for residue in chain
                ):
                    raise ValueError("expected one nonempty coordinate model")
            except (RuntimeError, ValueError, TypeError) as error:
                raise ValueError(
                    f"{assembly or path}: invalid bound coordinate snapshot for B-factor selection: {error}"
                ) from error
        elif path.name.lower().endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")):
            block = gemmi.cif.read_file(str(path)).sole_block()
            remarks = block.find_values("_database_PDB_remark.text")
        else:
            remarks = gemmi.read_structure(str(path)).raw_remarks
        unavailable = any(UNMEASURED_BFACTOR_REMARK in str(remark) for remark in remarks)
    if unavailable:
        raise ValueError(
            f"{assembly or path}: B-factor measurement unavailable after "
            "working_sequence_sync; new atoms are unmeasured and retained parent B-factors "
            "are not confidence for the derived sequence. Use measured source coordinates "
            "or an explicitly requested new evaluation."
        )


def read_model(path, *, contents=None, format_name=None):
    import gemmi

    if contents is None:
        structure = gemmi.read_structure(str(path), merge_chain_parts=True)
    else:
        structure = gemmi.read_structure_string(
            contents, merge_chain_parts=True, format=getattr(gemmi.CoorFormat, format_name),
        )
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
    from astrolabe.selectors.preparation import prepare_coordinate_snapshot, read_coordinate_source

    snapshots = {}
    chains = []
    for complex_name, path in paths.items():
        key = Path(path)
        if key not in snapshots:
            snapshots[key] = prepare_coordinate_snapshot(read_coordinate_source(key))
        for chain in snapshots[key].model:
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
    return tuple(chains), snapshots


def _immutable_array(values):
    array = np.asarray(values)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class Atoms:
    sites: tuple[Site, ...]
    xyz: np.ndarray
    names: np.ndarray
    residue_names: np.ndarray
    elements: np.ndarray
    b_factors: np.ndarray
    residue_labels: Mapping[Site, tuple[str, int, str, str]]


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
            model = self.context._coordinate_model(chain.complex)
            candidates = [entry for entry in model if entry.name == chain.name]
            if len(candidates) != 1:
                raise ValueError(f"Expected one coordinate chain for {chain.key}, found {len(candidates)}")
            coordinate_chain = candidates[0]

            def prepare():
                return self._read_atoms(chain, coordinate_chain)

            snapshot = self.context._shared_coordinate_snapshot(chain.complex)
            if snapshot is None:
                atoms = prepare()
            else:
                # Gemmi's native chain state includes the ordered residue and
                # atom labels, altlocs, elements, occupancy, B and xyz. Compare
                # bytes, not rounded PDB text or sequence/shape equality.
                state = snapshot.chain_state(coordinate_chain)
                if not isinstance(state, bytes):
                    atoms = prepare()
                else:
                    atom_ids = frozenset(
                        (site, canonical) for site, canonical in self.context.ligand_atom_ids.items()
                        if (site.complex, site.chain) == chain.key
                    )
                    atoms = self._share("atoms", (chain,), (), (chain, atom_ids, state), prepare)
            self._atoms[chain.key] = atoms
        return self._atoms[chain.key]

    def _share(self, cache_name, chains, settings, dependencies, prepare):
        complex_names = {chain.complex for chain in chains}
        if len(complex_names) == 1:
            name = next(iter(complex_names))
            if self.context._shared_coordinate_snapshot(name) is not None:
                scope = self.context._coordinate_slots[name]
                slot = scope, tuple(chain.name for chain in chains), settings
                cache = getattr(self.context._preparation, cache_name)
                return cache.get(slot, dependencies, prepare)
        return prepare()

    def _read_atoms(self, chain, coordinate_chain):
        sites, xyz, names, residue_names, elements, b_factors = [], [], [], [], [], []
        polymer_codes = []
        residue_labels = {}
        for residue in coordinate_chain:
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
            tuple(sites), _immutable_array(xyz), _immutable_array(names), _immutable_array(residue_names),
            _immutable_array(elements), _immutable_array(b_factors), MappingProxyType(residue_labels),
        )

    def _tree_input(self, chain, mode, elements):
        key = chain.key, mode, elements
        if key not in self._trees:
            atoms = self.atoms(chain)
            self._trees[key] = self._share(
                "trees", (chain,), (mode, elements), (atoms,),
                lambda: self._build_tree(chain, atoms, mode, elements),
            )
        return self._trees[key]

    def _build_tree(self, chain, atoms, mode, elements):
        from scipy.spatial import cKDTree

        if chain.sequence is None or mode == "heavy_atom":
            indices = np.arange(len(atoms.sites))
        elif mode == "ca":
            indices = np.flatnonzero(atoms.names == "CA")
        else:
            indices = np.flatnonzero(~np.isin(atoms.names, ("N", "CA", "C", "O", "OXT")))
        if elements is not None:
            indices = indices[np.isin(atoms.elements[indices], elements)]
        points = _immutable_array(atoms.xyz[indices])
        return points, tuple(atoms.sites[i] for i in indices), cKDTree(points)

    def _nearest_sites(self, chain, partner, mode, elements):
        key = chain.key, partner.key, mode, elements
        if key not in self._pair_distances:
            self._pair_distances[key] = self._share(
                "distances", (chain, partner), (mode, elements), (self.atoms(chain), self.atoms(partner)),
                lambda: self._query_distances(chain, partner, mode, elements),
            )
        return self._pair_distances[key]

    def _query_distances(self, chain, partner, mode, elements):
        points, sites, _ = self._tree_input(chain, mode, elements[0])
        _, _, tree = self._tree_input(partner, mode, elements[1])
        minimum = {}
        for site, distance in zip(sites, tree.query(points)[0]):
            minimum[site] = min(minimum.get(site, float("inf")), distance)
        return MappingProxyType(minimum)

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
        key = tuple(sorted(chain.key for chain in chains))
        if key not in self._sasa:
            ordered = tuple(self.context.by_chain[chain_key] for chain_key in key)
            self._sasa[key] = self._share(
                "sasa", ordered, (), tuple(self.atoms(chain) for chain in ordered),
                lambda: self._calculate_sasa(key),
            )
        return self._sasa[key]

    def _calculate_sasa(self, key):
        import gemmi
        from biotite.structure import sasa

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
        return MappingProxyType(values)

    def residue_delta_sasa(self, source, partner):
        """Isolated source minus the same sites in the two-chain assembly (square angstroms)."""
        unbound = self.sasa((source,))
        bound = self.sasa((source, partner))
        return ((site, area - bound[site]) for site, area in unbound.items())

    def buried_interface(self, left, right, *, side, cutoff):
        sites = set()
        for source, partner in self._interface_pairs(left, right, side):
            sites.update(site for site, delta in self.residue_delta_sasa(source, partner) if delta > cutoff)
        return sites

    def _prepare_energy_pose(self, name, chain_ids, labels):
        from astrolabe.selectors.interface_energy import tmol_pose

        path = self.context.structures[name]
        snapshot = self.context._coordinate_snapshot(name)
        if snapshot.contents is None:
            return tmol_pose(path, chain_ids, labels)
        # TMol's native reader needs the complete file (including chemical
        # annotations). Never reopen a publish path that may have been replaced
        # after this context bound its coordinate labels. Pose preparation and
        # score matrices remain context-local.
        with NamedTemporaryFile(suffix=Path(path).suffix) as source:
            source.write(snapshot.contents)
            source.flush()
            return tmol_pose(Path(source.name), chain_ids, labels)

    def interface_energy(self, left, right, *, term, side="both"):
        """TMol term values by residue, summed over the specified partner chains."""
        from astrolabe.selectors.interface_energy import tmol_term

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
                self._energy_poses[key] = self._prepare_energy_pose(
                    key[0][0], {chain.name for chain in chains}, labels,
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
