"""Shared structure expressions; parsing does not import structure or model runtimes."""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
import tempfile


_NAME = r"[A-Za-z0-9_][A-Za-z0-9_.+\-]*"
_SELECTOR = r"(?:(?:chain|protomer):)?[A-Za-z0-9]+(?:\[[0-9,\s-]+\])?"
_ALIGN = re.compile(
    rf"align\(\s*(?P<reference><{_NAME}>|{_NAME})\s*,\s*(?P<mobile>{_NAME})"
    rf"\s*,\s*by\s*=\s*\{{\s*(?P<ref_selector>{_SELECTOR})\s*,\s*"
    rf"(?P<mobile_selector>{_SELECTOR})\s*\}}\s*\)"
)


@dataclass(frozen=True)
class AlignmentSelector:
    chain: str
    residue_ranges: tuple[tuple[int, int], ...] = ()

    @classmethod
    def parse(cls, text):
        chain, bracket, ranges = text.partition("[")
        intervals = []
        if bracket:
            for item in ranges[:-1].split(","):
                match = re.fullmatch(r"(\d+)\s*(?:-\s*(\d+))?", item.strip())
                if match is None:
                    raise ValueError(f"invalid author residue range {item!r}")
                start = int(match[1])
                stop = int(match[2] or start)
                if start < 1 or stop < start or any(start <= hi and lo <= stop for lo, hi in intervals):
                    raise ValueError(f"invalid or overlapping author residue range {item!r}")
                intervals.append((start, stop))
        return cls(chain, tuple(intervals))


@dataclass(frozen=True)
class Align:
    reference: str
    mobile: str
    reference_selector: AlignmentSelector
    mobile_selector: AlignmentSelector
    explicit_named_reference: bool = False

    def reference_is_named(self, assemblies, named_files):
        if self.explicit_named_reference:
            if self.reference not in named_files:
                raise ValueError(f"unknown named_files alias {self.reference!r}")
            return True
        if self.reference in assemblies and self.reference in named_files:
            raise ValueError(f"ambiguous reference {self.reference!r}; use <{self.reference}> for the named file")
        if self.reference in assemblies:
            return False
        if self.reference in named_files:
            return True
        raise ValueError(f"unknown reference assembly or named_files alias {self.reference!r}")

    def validate_references(self, assemblies, named_files):
        if self.mobile not in assemblies:
            raise ValueError(f"unknown mobile assembly {self.mobile!r}")
        return self.reference_is_named(assemblies, named_files)


def parse_structure_expression(text: str) -> Align:
    match = _ALIGN.fullmatch(text.strip()) if isinstance(text, str) else None
    if match is None:
        raise ValueError("expected align(reference, mobile, by={reference_chain,mobile_chain})")
    reference = match["reference"]
    named = reference.startswith("<")
    return Align(
        reference[1:-1] if named else reference,
        match["mobile"],
        AlignmentSelector.parse(match["ref_selector"]),
        AlignmentSelector.parse(match["mobile_selector"]),
        named,
    )


def _author_chain(model, assembly, selector):
    token = selector.chain
    prefix, _, name = token.partition(":")
    if prefix != "protomer":
        chain_id = name if prefix == "chain" else token
        if chain_id in model:
            return model[chain_id]
        if prefix == "chain" or assembly is None:
            raise ValueError(f"structure has no author chain {chain_id!r}")
    if assembly is not None:
        from astrolabe.core.chain_resolution import protomer_to_chain_ids
        proto = name if prefix == "protomer" else token
        matches = protomer_to_chain_ids(assembly).get(proto, [])
        if len(matches) > 1:
            raise ValueError(f"protomer {proto!r} is repeated in {assembly!r}; specify chain:<ID>")
        if matches and matches[0] in model:
            return model[matches[0]]
    raise ValueError(f"cannot resolve alignment selector {token!r} in {assembly!r}")


def _selection(structure, assembly, selector, atom_name):
    import numpy as np
    from Bio.PDB.Polypeptide import is_aa, is_nucleic

    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError("structure has no models")
    chain = _author_chain(model, assembly, selector)
    polymer = [
        residue for residue in chain
        if residue.id[0] == " " or is_aa(residue) or is_nucleic(residue)
    ]
    if selector.residue_ranges:
        selected = []
        for start, stop in selector.residue_ranges:
            matches = [residue for residue in polymer if start <= residue.id[1] <= stop]
            # An author number with multiple insertion variants is not one correspondence.
            if len(matches) != stop - start + 1 or len({residue.id[1] for residue in matches}) != len(matches):
                raise ValueError(f"chain {chain.id!r} has missing or ambiguous author residues in {start}-{stop}")
            selected.extend(sorted(matches, key=lambda residue: residue.id[1]))
    else:
        selected = polymer
    missing = [residue.id[1:] for residue in selected if atom_name not in residue]
    if missing:
        raise ValueError(f"chain {chain.id!r} lacks {atom_name!r} at author residues {missing!r}")
    return np.asarray([residue[atom_name].coord for residue in selected], dtype=float)


def resolve_structure_expression(
    expression: str | Align,
    structures: Mapping[str, str | Path],
    *,
    named_files: Mapping[str, str | Path],
    output_dir: str | Path,
    atom_name: str = "CA",
) -> dict[str, Path]:
    """Keep reference positions fixed and return structures with only mobile replaced."""
    import numpy as np

    from astrolabe.core.repeat_symmetry import kabsch_transform, load_structure, save_structure

    command = parse_structure_expression(expression) if isinstance(expression, str) else expression
    named = command.validate_references(structures, named_files)
    from astrolabe.config.structure_references import named_structure_path
    reference_path = named_structure_path(command.reference, named_files) if named else Path(structures[command.reference])
    mobile_path = Path(structures[command.mobile])
    reference, mobile = load_structure(reference_path), load_structure(mobile_path)
    reference_coords = _selection(reference, None if named else command.reference, command.reference_selector, atom_name)
    mobile_coords = _selection(mobile, command.mobile, command.mobile_selector, atom_name)
    if reference_coords.shape != mobile_coords.shape or len(reference_coords) < 3:
        raise ValueError(f"align requires equally sized selections with at least 3 atoms; got {len(reference_coords)} and {len(mobile_coords)}")
    for coords in (reference_coords, mobile_coords):
        if not np.isfinite(coords).all() or np.linalg.matrix_rank(coords - coords.mean(axis=0)) < 2:
            raise ValueError("align requires finite, non-collinear atom correspondences")
    rotation, translation = kabsch_transform(mobile_coords, reference_coords)
    # Transform every atom, including unselected chains and alternate locations.
    for residue in mobile.get_residues():
        for variant in residue.disordered_get_list() if residue.is_disordered() == 2 else (residue,):
            for atom in variant.get_unpacked_list():
                atom.transform(rotation, translation)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    operation_dir = Path(tempfile.mkdtemp(prefix="align-", dir=directory))
    filename = mobile_path.name
    if filename.lower().endswith(".gz"):
        filename = filename[:-3]
    result_path = operation_dir / filename
    save_structure(mobile, result_path, like_input=mobile_path)
    return {**{assembly: Path(path) for assembly, path in structures.items()}, command.mobile: result_path}
