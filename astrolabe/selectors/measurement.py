"""Project an evaluation-coordinate Selector onto physical measurement inputs."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from astrolabe.selectors.selection import AtomName, SelectionContext
from astrolabe.selectors.spec import EVALUATION, resolve_selector_spec
from astrolabe.selectors.utils import select, validate_selector_occurrences


def evaluation_metric_selector(spec):
    parsed = resolve_selector_spec(spec)
    if parsed.source not in (None, EVALUATION):
        raise ValueError("This metric requires an evaluation-coordinate Selector")
    return parsed


@dataclass(frozen=True)
class CoordinateSelection:
    context: SelectionContext
    assembly: str
    residues: dict[str, dict[tuple[int, str, str], int]]
    atoms: dict[str, set[AtomName]]

    @classmethod
    def from_evaluation(cls, evaluation, assembly, spec, *, context=None):
        parsed = evaluation_metric_selector(spec)
        if context is None:
            if parsed.identity == "complex":
                context = SelectionContext.from_structures({assembly: evaluation.complex_paths[assembly]})
            else:
                from astrolabe.core import global_config

                context = SelectionContext.from_evaluation(evaluation, global_config.protomers)
        validate_selector_occurrences(spec, context)
        residues, atoms = defaultdict(dict), defaultdict(set)
        for site in select(spec, context).sites:
            if site.complex != assembly:
                continue
            if isinstance(site.position, AtomName):
                atoms[site.chain].add(site.position)
            else:
                chain = context.by_chain[assembly, site.chain]
                label = context.coordinates.atoms(chain).residue_labels[site]
                residues[site.chain][label[1:]] = site.position
        if not residues and not atoms:
            raise ValueError(f"Selector selected no measurement sites in {assembly!r}")
        return cls(context, assembly, dict(residues), dict(atoms))

    def polymer_residues(self):
        if self.atoms:
            raise ValueError(f"Measurement requires polymer residues in {self.assembly!r}")
        return self.residues

    def polymer_ca_rows(self):
        rows = []
        for chain_id, labels in self.polymer_residues().items():
            positions = set(labels.values())
            atoms = self.context.coordinates.atoms(self.context.by_chain[self.assembly, chain_id])
            chain_rows = [
                (chain_id, site.position, *coordinate)
                for site, atom, coordinate in zip(atoms.sites, atoms.names, atoms.xyz, strict=True)
                if site.position in positions and atom == "CA"
            ]
            if {row[1] for row in chain_rows} != positions:
                raise ValueError(f"Selected polymer residues are missing CA atoms in {self.assembly}.{chain_id}")
            rows.extend(chain_rows)
        return np.array(rows, dtype=object)

    def includes_bond_endpoint(self, endpoint):
        chain, number, atom = endpoint
        residues = self.residues.get(chain, {})
        matches = [label for label in residues if label[0] == number]
        if len(matches) > 1 or any(label[1] for label in matches):
            raise ValueError(f"Ambiguous unqualified author residue {chain}:{number}")
        return bool(matches) or any(
            selected.residue_number == number and not selected.insertion_code and selected.name == atom
            for selected in self.atoms.get(chain, ())
        )

    def coordinates_by_chain(self, *, atom_mode="all"):
        if atom_mode not in {"all", "heavy", "ca", "cb"}:
            raise ValueError(f"Unsupported measurement atom mode {atom_mode!r}")
        by_chain = {}
        for chain in self.context.model(self.assembly):
            if chain.name not in self.residues and chain.name not in self.atoms:
                continue
            coords = []
            for residue in chain:
                label = (residue.seqid.num, residue.seqid.icode.strip(), residue.name)
                selected_residue = label in self.residues.get(chain.name, ())
                for atom in residue:
                    if not selected_residue and AtomName(*label, atom.name) not in self.atoms.get(chain.name, ()):
                        continue
                    if atom_mode == "heavy" and atom.element.is_hydrogen:
                        continue
                    if atom_mode in {"ca", "cb"} and atom.name != atom_mode.upper():
                        continue
                    coords.append((atom.pos.x, atom.pos.y, atom.pos.z))
            values = np.asarray(coords, dtype=float)
            if not coords or not np.isfinite(values).all():
                raise ValueError(f"No usable {atom_mode} atoms in selected chain {self.assembly}.{chain.name}")
            by_chain[chain.name] = values
        return by_chain


def pose_residue_indices(pose, selected):
    """Resolve exact coordinate residue labels in the uncropped Rosetta pose."""
    by_label = defaultdict(list)
    info = pose.pdb_info()
    for index in range(1, pose.total_residue() + 1):
        label = (info.chain(index), info.number(index), info.icode(index).strip(), pose.residue(index).name3())
        by_label[label].append(index)
    indices = set()
    for chain, labels in selected.items():
        for number, insertion, name in labels:
            matches = by_label[chain, number, insertion, name]
            if len(matches) != 1:
                raise ValueError(f"No unique Rosetta residue for selected {chain}:{number}{insertion} {name}")
            indices.add(matches[0])
    return indices
