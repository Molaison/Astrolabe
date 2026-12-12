"""Bounded display geometry for an already authorized local coordinate file."""

import math
from io import StringIO
from pathlib import Path


_MAX_BYTES = 8 * 1024 * 1024
_MAX_POINTS = 12_000


def load_geometry(path: Path) -> dict:
    """Return first-model [x, y, z, chain, residue, atom] rows, including alternate sites.

    Count and total refer to the first model; truncated also flags omitted models.
    Missing files raise OSError and unreadable geometry raises ValueError.
    """
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.PDB.PDBExceptions import PDBConstructionException, PDBException

    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        file_format = "mmCIF"
        parser = MMCIFParser(QUIET=True)
    elif suffix in {".pdb", ".ent"}:
        file_format = "PDB"
        parser = PDBParser(PERMISSIVE=False, QUIET=True)
    else:
        raise ValueError("Expected a PDB or mmCIF coordinate file")
    if not path.is_file():
        raise FileNotFoundError(f"Coordinate file not found: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError(f"Coordinate file exceeds the {_MAX_BYTES} byte viewer limit")

    try:
        structure = parser.get_structure("viewer", StringIO(data.decode("utf-8")))
    except (PDBConstructionException, PDBException, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Cannot parse {file_format} coordinates: {exc}") from exc
    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError(f"No model in {file_format} file")

    points = []
    total = 0
    for chain in model:
        for residue in chain.get_unpacked_list():
            _, number, insertion = residue.id
            label = f"{residue.resname} {number}{insertion.strip()}"
            for atom in residue.get_unpacked_list():
                total += 1
                if total > _MAX_POINTS:
                    continue
                xyz = [float(value) for value in atom.coord]
                if not all(math.isfinite(value) for value in xyz):
                    raise ValueError(f"Non-finite coordinates at atom {atom.serial_number}")
                name = atom.name
                if atom.altloc.strip():
                    name += f" ({atom.altloc})"
                points.append([*xyz, chain.id.strip(), label, name])
    if not points:
        raise ValueError(f"No atoms in first {file_format} model")
    return {
        "format": file_format,
        "count": len(points),
        "total": total,
        "models": len(structure),
        "truncated": total > len(points) or len(structure) > 1,
        "points": points,
    }
