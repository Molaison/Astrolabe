"""Project an evaluation-coordinate Selector onto physical measurement inputs."""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from astrolabe.selectors.selection import AtomName, SelectionContext
from astrolabe.selectors.preparation import coordinate_request_identity
from astrolabe.config.expression_typecheck import parse_expression
from astrolabe.selectors.spec import EVALUATION, resolve_selector_spec
from astrolabe.selectors.utils import (
    resolve_selector_runtime,
    select,
    validate_selector_occurrences,
)


def evaluation_metric_selector(spec):
    parsed = resolve_selector_spec(spec)
    if parsed.source not in (None, EVALUATION):
        raise ValueError("This metric requires an evaluation-coordinate Selector")
    return parsed


def whole_chain_selector(spec):
    """Only allow scopes which can be known to select complete chains before loading."""
    parsed = evaluation_metric_selector(spec)
    try:
        expression = parse_expression(parsed.expression).body
    except SyntaxError as exc:
        raise ValueError("Invalid whole-chain Selector expression") from exc

    def is_whole_chain(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return is_whole_chain(node.left) and is_whole_chain(node.right)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            return all(is_whole_chain(item) for item in node.values)
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
            return False
        fields = [keyword.arg for keyword in node.keywords]
        return (
            node.func.id in {"positions", "ligand_atoms"}
            and set(fields) <= {"chain", "protomer", "complex"}
            and len(fields) == len(set(fields))
        )

    if not is_whole_chain(expression):
        raise ValueError("requires whole chains selected by positions() or ligand_atoms(), with optional union")
    return parsed


def _validate_named_ligand_atoms(parsed, context):
    for node in ast.walk(parse_expression(parsed.expression)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "ligand_atoms":
            continue
        for keyword in node.keywords:
            if keyword.arg != "names":
                continue
            names = ast.literal_eval(keyword.value)
            if names is None:
                continue
            names = (names,) if isinstance(names, str) else names
            if not isinstance(names, (list, tuple, set)) or not names or not all(
                isinstance(name, str) and name for name in names
            ):
                raise ValueError("ligand_atoms(names=...) requires nonempty coordinate atom names")
            matches = select({"identity": parsed.identity, "expression": ast.unparse(node)}, context)
            absent = set(names) - {site.position.name for site in matches.sites}
            if absent:
                raise ValueError(f"Unmapped ligand atom names {sorted(absent)!r}")


@dataclass(frozen=True)
class CoordinateSelection:
    context: SelectionContext
    assembly: str
    residues: dict[str, dict[tuple[int, str, str], int]]
    atoms: dict[str, set[AtomName]]

    @classmethod
    def from_evaluation(cls, evaluation, assembly, spec, *, context=None, runtime_context=None):
        parsed = evaluation_metric_selector(spec)
        path = (getattr(evaluation, "complex_paths", None) or {}).get(assembly)
        if path is None:
            raise ValueError(f"No published evaluation coordinates for {assembly!r}")
        if context is None:
            if parsed.identity == "complex":
                context = SelectionContext.from_structures(
                    {assembly: path},
                    runtime_context=runtime_context,
                )
                context._coordinate_requests[assembly] = coordinate_request_identity(evaluation, assembly)
            else:
                runtime = resolve_selector_runtime(runtime_context)
                context = SelectionContext.from_evaluation(
                    evaluation,
                    runtime.protomers,
                    runtime_context=runtime_context,
                )
        else:
            bound_path = context.structures.get(assembly)
            if context.source != EVALUATION or bound_path is None or Path(bound_path) != Path(path):
                raise ValueError(f"{assembly!r}: measurement context belongs to another coordinate source")
            if context._coordinate_requests.get(assembly) != coordinate_request_identity(evaluation, assembly):
                raise ValueError(f"{assembly!r}: measurement context belongs to another evaluation request")
        validate_selector_occurrences(spec, context)
        _validate_named_ligand_atoms(parsed, context)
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

    @property
    def chains(self):
        return self.residues.keys() | self.atoms.keys()

    def residue_labels(self, *, whole_ligand_residues=False):
        labels = {chain: set(residues) for chain, residues in self.residues.items()}
        for chain, atoms in self.atoms.items():
            selected = {(atom.residue_number, atom.insertion_code, atom.component) for atom in atoms}
            if whole_ligand_residues:
                available = self.context.coordinates.atoms(
                    self.context.by_chain[self.assembly, chain]
                ).sites
                if any(
                    (site.position.residue_number, site.position.insertion_code, site.position.component)
                    in selected and site.position not in atoms
                    for site in available
                ):
                    raise ValueError(f"{self.assembly}.{chain} requires complete ligand residues")
            labels.setdefault(chain, set()).update(selected)
        return labels

    def covers_ligand_chain(self, chain):
        available = self.context.coordinates.atoms(self.context.by_chain[self.assembly, chain]).sites
        return {site.position for site in available} == self.atoms.get(chain)

    def native_chain_labels(self):
        """Map each selected author residue to its PDB or mmCIF label chain."""
        labels = self.residue_labels()
        native = {}
        cif = Path(self.context.structures[self.assembly]).suffix.lower() in {".cif", ".mmcif"}
        for chain in self.context.model(self.assembly):
            for residue in chain:
                label = (residue.seqid.num, residue.seqid.icode.strip(), residue.name)
                if label not in labels.get(chain.name, ()):
                    continue
                key = chain.name, label
                if key in native:
                    raise ValueError(f"Ambiguous native chain identity for selected {key!r}")
                native[key] = residue.subchain if cif else chain.name
        if len(native) != sum(len(residues) for residues in labels.values()) or not all(native.values()):
            raise ValueError(f"Missing native chain identity for selected residues in {self.assembly!r}")
        return native

    def includes_residue(self, residue):
        return (residue.id[1], residue.id[2].strip(), residue.resname) in self.residues.get(residue.parent.id, ())

    def pose_atoms(self, pose, *, chains=None):
        """Return native residue/atom indices for an exact atom or complete residue selection."""
        by_label = _pose_indices_by_label(pose)
        selected = {}
        for chain, labels in self.residues.items():
            if chains is not None and chain not in chains:
                continue
            for number, insertion, name in labels:
                index = _require_pose_residue(by_label, chain, number, insertion, name)
                selected[index] = set(range(1, pose.residue(index).natoms() + 1))
        for chain, atoms in self.atoms.items():
            if chains is not None and chain not in chains:
                continue
            for atom in atoms:
                index = _require_pose_residue(
                    by_label, chain, atom.residue_number, atom.insertion_code, atom.component,
                )
                residue = pose.residue(index)
                if not residue.has(atom.name):
                    raise ValueError(f"No Rosetta atom for selected {chain}:{atom}")
                selected.setdefault(index, set()).add(residue.atom_index(atom.name))
        return selected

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


def _pose_indices_by_label(pose):
    by_label = defaultdict(list)
    info = pose.pdb_info()
    if info is None:
        raise ValueError("Measurement requires Rosetta PDBInfo with physical residue labels")
    for index in range(1, pose.total_residue() + 1):
        label = (info.chain(index), info.number(index), info.icode(index).strip(), pose.residue(index).name3().strip())
        by_label[label].append(index)
    return by_label


def _require_pose_residue(by_label, chain, number, insertion, name):
    matches = by_label[chain, number, insertion, name]
    if len(matches) != 1:
        raise ValueError(f"No unique Rosetta residue for selected {chain}:{number}{insertion} {name}")
    return matches[0]


def pose_residue_indices(pose, selected):
    """Resolve exact coordinate residue labels in the uncropped Rosetta pose."""
    by_label = _pose_indices_by_label(pose)
    return {
        _require_pose_residue(by_label, chain, number, insertion, name)
        for chain, labels in selected.items()
        for number, insertion, name in labels
    }
