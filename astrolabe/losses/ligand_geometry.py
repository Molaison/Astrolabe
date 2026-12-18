"""Pure-geometry, zero-PyRosetta ligand pocket quality losses.

Provides three sub-second closed-loop losses operating directly on model-0 heavy
atoms from PDB/mmCIF structure files:

- ``ligand_pocket_cavity``: buried water-accessible internal pocket void volume (A^3).
- ``ligand_geometric_shape_complementarity``: Lawrence-Colman-style approximate
  geometric shape complementarity score on united-atom VDW surface dots.
- ``ligand_ring_orientation``: oriented plane-normal deviation (deg) of a target ring/moiety
  after proper SO(3) Kabsch alignment of a reference frame moiety.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
import gzip
import math
import pathlib
from typing import Any

import numpy as np

from astrolabe.config.loss_config import (
    normalize_ligand_pocket_cavity_metric,
    normalize_ligand_ring_atom_list,
    validate_bool_param,
    validate_bounded_int,
    validate_nonempty_string_param,
    validate_nonnegative_finite_float,
    validate_optional_chain_selector_param,
    validate_positive_finite_float,
)
from astrolabe.core.chain_resolution import (
    protomer_to_chain_ids,
    resolve_selector_chain_ids,
)
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.losses.base import loss_registry, resolve_loss_runtime_context
from astrolabe.losses.structure_cache import get_or_compute as _cache_get_or_compute


_LIGAND_TYPES = (ProtomerTypes.SMILES, ProtomerTypes.CCD)
_HYDROGEN_ELEMENTS = frozenset({"H", "D"})
_TWO_LETTER_ELEMENTS = frozenset(
    {
        "CL", "BR", "FE", "ZN", "MG", "MN", "CU", "CO", "NI", "SE", "SI",
        "NA", "CA", "HE", "HF", "HG", "HO", "HS", "DB", "DS", "DY",
    }
)
_MIN_RANK_SINGULAR_VALUE = 1e-6
_MAX_CAVITY_GRID_POINTS = 5_000_000
_CAVITY_QUERY_CHUNK_SIZE = 4096

_BONDI_VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}
_DEFAULT_BONDI_VDW_RADIUS = 1.70

_UNITED_ATOM_VDW_RADII: dict[str, float] = {
    "C": 1.85,
    "N": 1.65,
    "O": 1.52,
    "S": 1.85,
    "P": 1.85,
    "F": 1.47,
    "CL": 1.75,
}
_DEFAULT_UNITED_ATOM_VDW_RADIUS = 1.80

_MMCIF_ATOM_SITE_COLUMNS = (
    ("x", "_atom_site.Cartn_x"),
    ("y", "_atom_site.Cartn_y"),
    ("z", "_atom_site.Cartn_z"),
    ("group", "_atom_site.group_PDB"),
    ("model", "_atom_site.pdbx_PDB_model_num"),
    ("auth_asym", "_atom_site.auth_asym_id"),
    ("label_asym", "_atom_site.label_asym_id"),
    ("auth_seq", "_atom_site.auth_seq_id"),
    ("label_seq", "_atom_site.label_seq_id"),
    ("icode", "_atom_site.pdbx_PDB_ins_code"),
    ("label_atom", "_atom_site.label_atom_id"),
    ("auth_atom", "_atom_site.auth_atom_id"),
    ("label_comp", "_atom_site.label_comp_id"),
    ("auth_comp", "_atom_site.auth_comp_id"),
    ("alt", "_atom_site.label_alt_id"),
    ("type", "_atom_site.type_symbol"),
    ("occupancy", "_atom_site.occupancy"),
)

_MMCIF_CHEM_COMP_ATOM_COLUMNS = (
    ("atom_id", "_chem_comp_atom.atom_id"),
    ("comp_id", "_chem_comp_atom.comp_id"),
    ("type", "_chem_comp_atom.type_symbol"),
    ("x_ideal", "_chem_comp_atom.pdbx_model_Cartn_x_ideal"),
    ("y_ideal", "_chem_comp_atom.pdbx_model_Cartn_y_ideal"),
    ("z_ideal", "_chem_comp_atom.pdbx_model_Cartn_z_ideal"),
    ("x_model", "_chem_comp_atom.model_Cartn_x"),
    ("y_model", "_chem_comp_atom.model_Cartn_y"),
    ("z_model", "_chem_comp_atom.model_Cartn_z"),
)


def _build_ray_26_directions() -> np.ndarray:
    dirs = [
        [float(dx), float(dy), float(dz)]
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    arr = np.asarray(dirs, dtype=float)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    arr.setflags(write=False)
    return arr


_RAY_26_DIRECTIONS = _build_ray_26_directions()


def _is_hydrogen_element(element: str) -> bool:
    return element.strip().upper() in _HYDROGEN_ELEMENTS


def _normalize_icode(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).replace("\x00", "").strip()
    return "" if text in {"", ".", "?"} else text


def _cif_optional(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    return "" if text in {"", ".", "?"} else text


def _structure_format_from_path(path: str | pathlib.Path) -> tuple[str, bool]:
    name = pathlib.Path(path).name.lower()
    compressed = name.endswith(".gz")
    stem_name = name[:-3] if compressed else name
    if stem_name.endswith(".cif") or stem_name.endswith(".mmcif"):
        return "cif", compressed
    return "pdb", compressed


def _infer_pdb_element(raw_element: str, raw_atom_name: str) -> str:
    elem = raw_element.strip().upper()
    if elem:
        return elem
    stripped = raw_atom_name.strip()
    if not stripped:
        return ""
    raw_two = raw_atom_name[:2].strip().upper()
    if raw_atom_name[:1] != " " and len(raw_two) == 2 and raw_two in _TWO_LETTER_ELEMENTS:
        return raw_two
    alpha = stripped.lstrip("0123456789")
    return alpha[:1].upper() if alpha else ""


def _infer_cif_element(raw_element: str, atom_name: str) -> str:
    elem = raw_element.strip().upper()
    if elem:
        return elem
    stripped = atom_name.strip()
    if not stripped:
        return ""
    if len(stripped) <= 2 and stripped.upper() in _TWO_LETTER_ELEMENTS:
        return stripped.upper()
    alpha = stripped.lstrip("0123456789")
    return alpha[:1].upper() if alpha else ""


def _iter_pdb_model0_lines(handle: Iterable[str]) -> Iterable[tuple[int, str]]:
    model_count = 0
    for line_no, line in enumerate(handle, start=1):
        record = line[:6].strip()
        if record == "MODEL":
            model_count += 1
            if model_count > 1:
                break
            continue
        if record in {"ENDMDL", "END"}:
            break
        yield line_no, line


def _count_mmcif_data_blocks(resolved_path: pathlib.Path, *, compressed: bool) -> int:
    opener = gzip.open if compressed else open
    in_semicolon = False
    count = 0
    with opener(resolved_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(";"):
                in_semicolon = not in_semicolon
                continue
            if in_semicolon:
                continue
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            token = stripped.split(None, 1)[0]
            if token.lower().startswith("data_"):
                count += 1
    return count


def _mmcif_model0_row_indices(
    atom_site: Mapping[str, tuple[str, ...] | None],
) -> list[int]:
    col_x = atom_site["x"]
    assert col_x is not None
    n_rows = len(col_x)
    col_group = atom_site["group"]
    col_model = atom_site["model"]
    indices: list[int] = []
    first_model: str | None = None
    for idx in range(n_rows):
        if col_group is not None and col_group[idx].strip().upper() not in {"ATOM", "HETATM"}:
            continue
        if col_model is not None:
            model_val = _cif_optional(col_model[idx])
            if first_model is None:
                first_model = model_val
            elif model_val != first_model:
                continue
        indices.append(idx)
    return indices


def _load_cached_mmcif_tables(
    path: str | pathlib.Path,
    *,
    compressed: bool,
) -> Mapping[str, Any]:
    def _loader(resolved_path: pathlib.Path) -> dict[str, Any]:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        data_block_count = _count_mmcif_data_blocks(resolved_path, compressed=compressed)
        if compressed:
            with gzip.open(resolved_path, "rt", encoding="utf-8") as handle:
                cif = MMCIF2Dict(handle)
        else:
            cif = MMCIF2Dict(str(resolved_path))

        def _as_column(key: str) -> list[str] | None:
            value = cif.get(key)
            if value is None:
                return None
            return [value] if isinstance(value, str) else list(value)

        atom_site_cols = {
            short_key: _as_column(cif_key)
            for short_key, cif_key in _MMCIF_ATOM_SITE_COLUMNS
        }
        has_any_atom_site_coord = any(
            atom_site_cols[k] is not None for k in ("x", "y", "z")
        )
        atom_site: dict[str, list[str] | None] | None = None
        if has_any_atom_site_coord:
            col_x = atom_site_cols["x"]
            col_y = atom_site_cols["y"]
            col_z = atom_site_cols["z"]
            if col_x is None or col_y is None or col_z is None:
                raise ValueError(
                    f"{resolved_path} has incomplete _atom_site coordinate columns."
                )
            n_rows = len(col_x)
            if len(col_y) != n_rows or len(col_z) != n_rows:
                raise ValueError(
                    f"{resolved_path} has mismatched _atom_site coordinate column lengths."
                )
            for short_key, col in atom_site_cols.items():
                if col is not None and len(col) != n_rows:
                    raise ValueError(
                        f"{resolved_path} has mismatched _atom_site column length for {short_key!r}."
                    )
            atom_site = atom_site_cols

        chem_comp_cols = {
            short_key: _as_column(cif_key)
            for short_key, cif_key in _MMCIF_CHEM_COMP_ATOM_COLUMNS
        }
        chem_comp_atom: dict[str, list[str] | None] | None = None
        if chem_comp_cols["atom_id"] is not None:
            n_cc_rows = len(chem_comp_cols["atom_id"])
            for short_key, col in chem_comp_cols.items():
                if col is not None and len(col) != n_cc_rows:
                    raise ValueError(
                        f"{resolved_path} has mismatched _chem_comp_atom column length for {short_key!r}."
                    )
            chem_comp_atom = chem_comp_cols

        return {
            "data_block_count": data_block_count,
            "atom_site": atom_site,
            "chem_comp_ids": _as_column("_chem_comp.id"),
            "chem_comp_atom": chem_comp_atom,
        }

    return _cache_get_or_compute(
        path,
        "ligand_geometry_raw_mmcif_tables",
        _loader,
        extra_key=(compressed,),
        freeze=True,
    )


def _load_cached_mmcif_atom_site(
    path: str | pathlib.Path,
    *,
    compressed: bool,
) -> Mapping[str, tuple[str, ...] | None]:
    tables = _load_cached_mmcif_tables(path, compressed=compressed)
    atom_site = tables["atom_site"]
    if atom_site is None:
        raise ValueError(f"{path} has no _atom_site coordinate records.")
    return atom_site


def _parse_finite_coord(
    x_str: str, y_str: str, z_str: str, *, context: str
) -> tuple[float, float, float]:
    try:
        x = float(x_str)
        y = float(y_str)
        z = float(z_str)
    except ValueError as exc:
        raise ValueError(
            f"{context} has invalid coordinate ({x_str!r}, {y_str!r}, {z_str!r})."
        ) from exc
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(
            f"{context} has non-finite coordinate ({x!r}, {y!r}, {z!r})."
        )
    return x, y, z


def _parse_occupancy(raw: str) -> float:
    text = raw.strip()
    if not text or text in {".", "?"}:
        return 1.0
    try:
        val = float(text)
    except ValueError:
        return 1.0
    return val if math.isfinite(val) else 1.0


def _select_chain_atom_mask(
    auth_arr: np.ndarray,
    label_arr: np.ndarray,
    chain_id: str,
    *,
    context: str,
) -> np.ndarray:
    """Resolve one requested chain ID against (auth_asym_id, label_asym_id) safely."""
    label_mask = (label_arr == chain_id) & (label_arr != "")
    auth_mask = (auth_arr == chain_id) & (auth_arr != "")
    has_label = bool(np.any(label_mask))
    has_auth = bool(np.any(auth_mask))
    if not has_label and not has_auth:
        return np.zeros(auth_arr.shape[0], dtype=bool)
    if has_label and not has_auth:
        return label_mask
    if has_auth and not has_label:
        distinct_labels = {val for val in label_arr[auth_mask] if val}
        if len(distinct_labels) > 1:
            raise ValueError(
                f"{context} chain {chain_id!r} matches auth_asym_id spanning multiple distinct "
                f"label_asym_id molecules {sorted(distinct_labels)!r}; select by label_asym_id instead."
            )
        return auth_mask
    if np.array_equal(label_mask, auth_mask):
        return label_mask
    if np.all(auth_mask[label_mask]):
        # Polymer has (label=A, auth=A) and ligand/solvent shares auth=A with another label_asym_id:
        # label_mask isolates the single molecule cleanly without merging colliding auth_asym_id atoms.
        return label_mask
    raise ValueError(
        f"{context} chain {chain_id!r} is ambiguous between auth_asym_id and label_asym_id "
        "which select different atom sets."
    )


def _load_model0_heavy_atoms(
    structure_path: str | pathlib.Path,
) -> Mapping[str, Any]:
    """Load model-0 heavy atoms with residue-site-consistent altloc selection."""
    fmt, compressed = _structure_format_from_path(structure_path)

    def _loader(resolved_path: pathlib.Path) -> dict[str, Any]:
        # site_key -> altloc -> atom_name -> (coord, element, auth_asym, label_asym, occupancy)
        sites: dict[
            tuple[Any, ...],
            dict[str, dict[str, tuple[tuple[float, float, float], str, str, str, float]]],
        ] = {}

        def _record_atom(
            *,
            site_key: tuple[Any, ...],
            atom_name: str,
            altloc: str,
            occupancy: float,
            coord: tuple[float, float, float],
            element: str,
            auth_asym: str,
            label_asym: str,
        ) -> None:
            if not atom_name:
                raise ValueError(
                    f"{resolved_path} has heavy atom with empty name at residue site {site_key!r}."
                )
            alt_map = sites.setdefault(site_key, {}).setdefault(altloc, {})
            if atom_name in alt_map:
                raise ValueError(
                    f"{resolved_path} has duplicate heavy-atom name {atom_name!r} "
                    f"at residue site {site_key!r} (altloc={altloc!r})."
                )
            alt_map[atom_name] = (coord, element, auth_asym, label_asym, occupancy)

        if fmt == "cif":
            atom_site = _load_cached_mmcif_atom_site(resolved_path, compressed=compressed)
            col_x = atom_site["x"]
            col_y = atom_site["y"]
            col_z = atom_site["z"]
            assert col_x is not None and col_y is not None and col_z is not None
            col_auth_asym = atom_site["auth_asym"]
            col_label_asym = atom_site["label_asym"]
            col_auth_seq = atom_site["auth_seq"]
            col_label_seq = atom_site["label_seq"]
            col_icode = atom_site["icode"]
            col_label_atom = atom_site["label_atom"]
            col_auth_atom = atom_site["auth_atom"]
            col_alt = atom_site["alt"]
            col_type = atom_site["type"]
            col_occ = atom_site["occupancy"]

            for idx in _mmcif_model0_row_indices(atom_site):
                label_asym = _cif_optional(col_label_asym[idx]) if col_label_asym is not None else ""
                auth_asym = _cif_optional(col_auth_asym[idx]) if col_auth_asym is not None else ""
                atom_name = _cif_optional(col_label_atom[idx]) if col_label_atom is not None else ""
                if not atom_name and col_auth_atom is not None:
                    atom_name = _cif_optional(col_auth_atom[idx])
                raw_elem = _cif_optional(col_type[idx]) if col_type is not None else ""
                element = _infer_cif_element(raw_elem, atom_name)
                if _is_hydrogen_element(element):
                    continue
                coord = _parse_finite_coord(
                    col_x[idx].strip(),
                    col_y[idx].strip(),
                    col_z[idx].strip(),
                    context=f"{resolved_path} _atom_site row {idx + 1}",
                )
                altloc = _cif_optional(col_alt[idx]) if col_alt is not None else ""
                occ = _parse_occupancy(col_occ[idx]) if col_occ is not None else 1.0
                label_seq = _cif_optional(col_label_seq[idx]) if col_label_seq is not None else ""
                auth_seq = _cif_optional(col_auth_seq[idx]) if col_auth_seq is not None else ""
                icode = _normalize_icode(col_icode[idx]) if col_icode is not None else ""
                site_key = (label_asym, auth_asym, auth_seq or label_seq, icode)
                _record_atom(
                    site_key=site_key,
                    atom_name=atom_name,
                    altloc=altloc,
                    occupancy=occ,
                    coord=coord,
                    element=element,
                    auth_asym=auth_asym,
                    label_asym=label_asym,
                )
        else:
            opener = gzip.open if compressed else open
            segment_id = 0
            with opener(resolved_path, "rt", encoding="utf-8") as handle:
                for line_no, line in _iter_pdb_model0_lines(handle):
                    record = line[:6].strip()
                    if record == "TER":
                        segment_id += 1
                        continue
                    if record not in {"ATOM", "HETATM"}:
                        continue
                    if len(line) < 54:
                        raise ValueError(
                            f"{resolved_path} has truncated PDB {record} record on line {line_no}."
                        )
                    raw_atom_name = line[12:16]
                    atom_name = raw_atom_name.strip()
                    element = _infer_pdb_element(line[76:78], raw_atom_name)
                    if _is_hydrogen_element(element):
                        continue
                    coord = _parse_finite_coord(
                        line[30:38].strip(),
                        line[38:46].strip(),
                        line[46:54].strip(),
                        context=f"{resolved_path} PDB line {line_no}",
                    )
                    chain_id = line[21:22].strip()
                    resseq_str = line[22:26].strip()
                    icode = _normalize_icode(line[26:27])
                    altloc = line[16:17].strip()
                    occ = _parse_occupancy(line[54:60]) if len(line) >= 60 else 1.0
                    site_key = (segment_id, chain_id, resseq_str, icode)
                    _record_atom(
                        site_key=site_key,
                        atom_name=atom_name,
                        altloc=altloc,
                        occupancy=occ,
                        coord=coord,
                        element=element,
                        auth_asym=chain_id,
                        label_asym=chain_id,
                    )

        coords: list[tuple[float, float, float]] = []
        elements: list[str] = []
        auth_chains: list[str] = []
        label_chains: list[str] = []
        for site_key, alt_groups in sites.items():
            shared = alt_groups.get("", {})
            nonblank = {alt: atoms for alt, atoms in alt_groups.items() if alt}
            if nonblank:
                best_alt = min(
                    nonblank,
                    key=lambda alt: (
                        -(sum(entry[4] for entry in nonblank[alt].values()) / len(nonblank[alt])),
                        alt,
                    ),
                )
                selected = nonblank[best_alt]
                overlap = set(shared).intersection(selected)
                if overlap:
                    raise ValueError(
                        f"{resolved_path} has conflicting duplicate heavy-atom name(s) "
                        f"{sorted(overlap)!r} between blank altloc and selected altloc {best_alt!r} "
                        f"at residue site {site_key!r}."
                    )
                chosen_entries = list(shared.values()) + list(selected.values())
            else:
                chosen_entries = list(shared.values())

            for coord, element, auth_asym, label_asym, _occ in chosen_entries:
                coords.append(coord)
                elements.append(element)
                auth_chains.append(auth_asym)
                label_chains.append(label_asym)

        coord_arr = (
            np.asarray(coords, dtype=float)
            if coords
            else np.empty((0, 3), dtype=float)
        )
        return {
            "coords": coord_arr,
            "elements": elements,
            "auth_chains": auth_chains,
            "label_chains": label_chains,
        }

    return _cache_get_or_compute(
        structure_path,
        "ligand_geometry_model0_heavy_atoms_v2",
        _loader,
        extra_key=(fmt, compressed),
        freeze=True,
    )


def _format_residue_key(res_key: tuple[str, str, str]) -> str:
    chain_id, resseq, icode = res_key
    chain_label = chain_id or "<blank>"
    return f"{chain_label}:{resseq}{icode}"


class _StrictLigandResidueAccumulator:
    """Strict raw-record accumulator rejecting duplicates and ambiguous altlocs."""

    def __init__(self, *, context: str) -> None:
        self._context = context
        self._residues: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
        self._physical_ids: dict[tuple[str, str, str], tuple[Any, ...]] = {}
        self._resnames: dict[tuple[str, str, str], str] = {}
        self._atom_altlocs: dict[tuple[str, str, str], dict[str, list[str]]] = {}
        self._nonblank_altlocs: dict[tuple[str, str, str], dict[str, list[str]]] = {}

    def begin_residue_record(
        self,
        *,
        chain_id: str,
        resseq: str,
        icode: str,
        resname: str,
        physical_id: tuple[Any, ...],
    ) -> tuple[str, str, str]:
        res_key = (chain_id, resseq, icode)
        prev_physical_id = self._physical_ids.get(res_key)
        if prev_physical_id is None:
            self._physical_ids[res_key] = physical_id
            self._resnames[res_key] = resname
        elif prev_physical_id != physical_id:
            prev_resname = self._resnames.get(res_key, "")
            if resname and prev_resname and resname != prev_resname:
                raise ValueError(
                    f"{self._context} has duplicate ligand residue identity "
                    f"{_format_residue_key(res_key)} with conflicting residue names "
                    f"{prev_resname!r} and {resname!r}."
                )
            raise ValueError(
                f"{self._context} has duplicate ligand residue identity "
                f"{_format_residue_key(res_key)} "
                f"(conflicting physical residue keys {prev_physical_id!r} and {physical_id!r})."
            )
        return res_key

    def add_heavy_atom(
        self,
        *,
        res_key: tuple[str, str, str],
        atom_name: str,
        altloc: str,
        coord: np.ndarray,
    ) -> None:
        if not atom_name:
            raise ValueError(
                f"{self._context} encountered a heavy atom with an empty name "
                f"in ligand residue {_format_residue_key(res_key)}."
            )
        if not np.all(np.isfinite(coord)):
            raise ValueError(
                f"{self._context} has non-finite coordinate for heavy atom {atom_name!r} "
                f"in ligand residue {_format_residue_key(res_key)}."
            )
        res_altlocs = self._atom_altlocs.setdefault(res_key, {})
        if atom_name in res_altlocs:
            existing_alts = res_altlocs[atom_name]
            if altloc in existing_alts:
                raise ValueError(
                    f"{self._context} has duplicate heavy-atom name {atom_name!r} "
                    f"in ligand residue {_format_residue_key(res_key)}."
                )
            seen_alts = sorted(set(existing_alts) | {altloc})
            raise ValueError(
                f"{self._context} has ambiguous multi-conformer altlocs {seen_alts!r} "
                f"for heavy atom {atom_name!r} in ligand residue "
                f"{_format_residue_key(res_key)}."
            )
        res_altlocs[atom_name] = [altloc]
        self._residues.setdefault(res_key, {})[atom_name] = coord

        if altloc:
            nonblank = self._nonblank_altlocs.setdefault(res_key, {})
            nonblank.setdefault(altloc, []).append(atom_name)
            if len(nonblank) > 1:
                alts = sorted(nonblank)
                atom_summary = ", ".join(
                    f"{name}({alt})"
                    for alt in alts
                    for name in nonblank[alt][:2]
                )
                raise ValueError(
                    f"{self._context} has conflicting multi-conformer altlocs {alts!r} "
                    f"across heavy atoms ({atom_summary}) in ligand residue "
                    f"{_format_residue_key(res_key)}."
                )

    def finalize_single_residue(self) -> dict[str, np.ndarray]:
        if not self._residues:
            raise ValueError(f"{self._context} has no heavy atom coordinates.")
        if len(self._residues) > 1:
            keys = ", ".join(_format_residue_key(k) for k in sorted(self._residues))
            raise ValueError(
                f"{self._context} must contain a single ligand residue, "
                f"found {len(self._residues)} residues ({keys})."
            )
        return next(iter(self._residues.values()))


def _parse_chem_comp_atom_heavy_atoms(
    tables: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, np.ndarray]:
    """Parse a single-component CCD/chem-comp mmCIF (_chem_comp_atom) strictly."""
    block_count = int(tables["data_block_count"])
    if block_count > 1:
        raise ValueError(
            f"{context} must contain a single chemical component data block, "
            f"found {block_count} data_ blocks."
        )
    chem_comp_ids = tables["chem_comp_ids"]
    header_comp_ids = (
        {cid for raw in chem_comp_ids if (cid := _cif_optional(raw))}
        if chem_comp_ids is not None
        else set()
    )
    if len(header_comp_ids) > 1:
        raise ValueError(
            f"{context} must contain a single chemical component, "
            f"found multiple _chem_comp.id entries {sorted(header_comp_ids)!r}."
        )

    cc = tables["chem_comp_atom"]
    assert cc is not None
    col_atom_id = cc["atom_id"]
    assert col_atom_id is not None
    col_comp_id = cc["comp_id"]
    col_type = cc["type"]

    atom_comp_ids = (
        {cid for raw in col_comp_id if (cid := _cif_optional(raw))}
        if col_comp_id is not None
        else set()
    )
    if len(atom_comp_ids) > 1:
        raise ValueError(
            f"{context} must contain a single chemical component, "
            f"found multiple _chem_comp_atom.comp_id entries {sorted(atom_comp_ids)!r}."
        )
    if header_comp_ids and atom_comp_ids and header_comp_ids != atom_comp_ids:
        raise ValueError(
            f"{context} has conflicting _chem_comp.id {sorted(header_comp_ids)!r} "
            f"and _chem_comp_atom.comp_id {sorted(atom_comp_ids)!r}."
        )

    heavy_rows: list[tuple[int, str]] = []
    seen_names: set[str] = set()
    for idx in range(len(col_atom_id)):
        atom_name = _cif_optional(col_atom_id[idx])
        raw_elem = _cif_optional(col_type[idx]) if col_type is not None else ""
        element = _infer_cif_element(raw_elem, atom_name)
        if _is_hydrogen_element(element):
            continue
        if not atom_name:
            raise ValueError(
                f"{context} encountered a heavy atom with an empty atom_id "
                f"in _chem_comp_atom row {idx + 1}."
            )
        if atom_name in seen_names:
            raise ValueError(
                f"{context} has duplicate heavy-atom name {atom_name!r} in _chem_comp_atom."
            )
        seen_names.add(atom_name)
        heavy_rows.append((idx, atom_name))

    if not heavy_rows:
        raise ValueError(f"{context} has no heavy atom coordinates in _chem_comp_atom.")

    def _all_present(
        cx: Sequence[str] | None,
        cy: Sequence[str] | None,
        cz: Sequence[str] | None,
    ) -> bool:
        if cx is None or cy is None or cz is None:
            return False
        return all(
            bool(_cif_optional(cx[i]) and _cif_optional(cy[i]) and _cif_optional(cz[i]))
            for i, _ in heavy_rows
        )

    if _all_present(cc["x_ideal"], cc["y_ideal"], cc["z_ideal"]):
        cx, cy, cz = cc["x_ideal"], cc["y_ideal"], cc["z_ideal"]
    elif _all_present(cc["x_model"], cc["y_model"], cc["z_model"]):
        cx, cy, cz = cc["x_model"], cc["y_model"], cc["z_model"]
    else:
        raise ValueError(
            f"{context} _chem_comp_atom is missing complete heavy-atom coordinates "
            "(neither pdbx_model_Cartn_*_ideal nor model_Cartn_* is fully populated)."
        )
    assert cx is not None and cy is not None and cz is not None

    atoms: dict[str, np.ndarray] = {}
    for idx, atom_name in heavy_rows:
        coord = _parse_finite_coord(
            cx[idx].strip(),
            cy[idx].strip(),
            cz[idx].strip(),
            context=f"{context} _chem_comp_atom {atom_name!r}",
        )
        atoms[atom_name] = np.asarray(coord, dtype=float)
    return atoms


def _load_strict_single_ligand_residue_atoms(
    structure_path: str | pathlib.Path,
    *,
    allowed_chains: set[str] | None,
    allow_chem_comp: bool = False,
    context: str,
) -> Mapping[str, np.ndarray]:
    """Parse model-0 heavy atoms of a single ligand residue strictly from PDB/mmCIF."""
    fmt, compressed = _structure_format_from_path(structure_path)
    chain_key = tuple(sorted(allowed_chains)) if allowed_chains is not None else None

    def _loader(resolved_path: pathlib.Path) -> dict[str, np.ndarray]:
        accumulator = _StrictLigandResidueAccumulator(context=context)
        if fmt == "cif":
            tables = _load_cached_mmcif_tables(resolved_path, compressed=compressed)
            atom_site = tables["atom_site"]
            if atom_site is None:
                if allow_chem_comp and tables["chem_comp_atom"] is not None:
                    return _parse_chem_comp_atom_heavy_atoms(tables, context=context)
                raise ValueError(
                    f"{resolved_path} has no _atom_site coordinate records"
                    + (" or _chem_comp_atom records." if allow_chem_comp else ".")
                )

            col_x = atom_site["x"]
            col_y = atom_site["y"]
            col_z = atom_site["z"]
            assert col_x is not None and col_y is not None and col_z is not None
            col_auth_asym = atom_site["auth_asym"]
            col_label_asym = atom_site["label_asym"]
            col_auth_seq = atom_site["auth_seq"]
            col_label_seq = atom_site["label_seq"]
            col_icode = atom_site["icode"]
            col_label_atom = atom_site["label_atom"]
            col_auth_atom = atom_site["auth_atom"]
            col_label_comp = atom_site["label_comp"]
            col_auth_comp = atom_site["auth_comp"]
            col_alt = atom_site["alt"]
            col_type = atom_site["type"]

            model0_indices = _mmcif_model0_row_indices(atom_site)
            if allowed_chains is not None:
                row_auth = np.asarray(
                    [
                        _cif_optional(col_auth_asym[i]) if col_auth_asym is not None else ""
                        for i in model0_indices
                    ],
                    dtype=object,
                )
                row_label = np.asarray(
                    [
                        _cif_optional(col_label_asym[i]) if col_label_asym is not None else ""
                        for i in model0_indices
                    ],
                    dtype=object,
                )
                selected_mask = np.zeros(len(model0_indices), dtype=bool)
                for req_chain in sorted(allowed_chains):
                    selected_mask |= _select_chain_atom_mask(
                        row_auth, row_label, req_chain, context=context
                    )
                selected_indices = [
                    idx for idx, keep in zip(model0_indices, selected_mask) if keep
                ]
            else:
                selected_indices = model0_indices

            for idx in selected_indices:
                label_asym_id = _cif_optional(col_label_asym[idx]) if col_label_asym is not None else ""
                auth_asym_id = _cif_optional(col_auth_asym[idx]) if col_auth_asym is not None else ""
                chain_id = label_asym_id or auth_asym_id
                label_seq_id = _cif_optional(col_label_seq[idx]) if col_label_seq is not None else ""
                auth_seq_id = _cif_optional(col_auth_seq[idx]) if col_auth_seq is not None else ""
                resseq = auth_seq_id or label_seq_id
                icode = _normalize_icode(col_icode[idx]) if col_icode is not None else ""
                label_comp_id = _cif_optional(col_label_comp[idx]) if col_label_comp is not None else ""
                resname = label_comp_id or (
                    _cif_optional(col_auth_comp[idx]) if col_auth_comp is not None else ""
                )
                res_key = accumulator.begin_residue_record(
                    chain_id=chain_id,
                    resseq=resseq,
                    icode=icode,
                    resname=resname,
                    physical_id=(label_asym_id, auth_asym_id, label_seq_id, resname),
                )
                atom_name = _cif_optional(col_label_atom[idx]) if col_label_atom is not None else ""
                if not atom_name and col_auth_atom is not None:
                    atom_name = _cif_optional(col_auth_atom[idx])
                raw_elem = _cif_optional(col_type[idx]) if col_type is not None else ""
                element = _infer_cif_element(raw_elem, atom_name)
                if _is_hydrogen_element(element):
                    continue
                altloc = _cif_optional(col_alt[idx]) if col_alt is not None else ""
                coord = np.asarray(
                    _parse_finite_coord(
                        col_x[idx].strip(),
                        col_y[idx].strip(),
                        col_z[idx].strip(),
                        context=f"{context} atom {atom_name!r} in {_format_residue_key(res_key)}",
                    ),
                    dtype=float,
                )
                accumulator.add_heavy_atom(
                    res_key=res_key,
                    atom_name=atom_name,
                    altloc=altloc,
                    coord=coord,
                )
        else:
            opener = gzip.open if compressed else open
            segment_id = 0
            with opener(resolved_path, "rt", encoding="utf-8") as handle:
                for line_no, line in _iter_pdb_model0_lines(handle):
                    record = line[:6].strip()
                    if record == "TER":
                        segment_id += 1
                        continue
                    if record not in {"ATOM", "HETATM"}:
                        continue
                    chain_id = line[21:22].strip()
                    if allowed_chains is not None and chain_id not in allowed_chains:
                        continue
                    if len(line) < 54:
                        raise ValueError(
                            f"{context} has truncated PDB {record} record on line {line_no}."
                        )
                    resseq_str = line[22:26].strip()
                    try:
                        resseq = str(int(resseq_str))
                    except ValueError as exc:
                        raise ValueError(
                            f"{context} has invalid residue sequence number {resseq_str!r} "
                            f"on PDB line {line_no} for chain {chain_id!r}."
                        ) from exc
                    icode = _normalize_icode(line[26:27])
                    resname = line[17:20].strip()
                    res_key = accumulator.begin_residue_record(
                        chain_id=chain_id,
                        resseq=resseq,
                        icode=icode,
                        resname=resname,
                        physical_id=(segment_id, resname),
                    )
                    raw_atom_name = line[12:16]
                    atom_name = raw_atom_name.strip()
                    element = _infer_pdb_element(line[76:78], raw_atom_name)
                    if _is_hydrogen_element(element):
                        continue
                    altloc = line[16:17].strip()
                    coord = np.asarray(
                        _parse_finite_coord(
                            line[30:38].strip(),
                            line[38:46].strip(),
                            line[46:54].strip(),
                            context=f"{context} atom {atom_name!r} in {_format_residue_key(res_key)}",
                        ),
                        dtype=float,
                    )
                    accumulator.add_heavy_atom(
                        res_key=res_key,
                        atom_name=atom_name,
                        altloc=altloc,
                        coord=coord,
                    )
        return accumulator.finalize_single_residue()

    return _cache_get_or_compute(
        structure_path,
        "ligand_geometry_strict_single_ligand_residue_v2",
        _loader,
        extra_key=(fmt, compressed, chain_key, allow_chem_comp),
        freeze=True,
    )


def _normalize_selector_tokens(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [
            token.strip()
            for chunk in raw.split(",")
            for token in chunk.split()
            if token.strip()
        ]
    return [str(item).strip() for item in raw if str(item).strip()]


def _resolve_ligand_chains(
    oligo_name: str,
    ligand_targets: str | Sequence[str] | None = None,
    *,
    loss_name: str,
) -> list[tuple[str, str]]:
    protomers = resolve_loss_runtime_context().protomers
    prot2chain = protomer_to_chain_ids(oligo_name)
    tokens = _normalize_selector_tokens(ligand_targets)
    if not tokens:
        ligands: list[tuple[str, str]] = []
        seen: set[str] = set()
        for proto, chain_ids in prot2chain.items():
            protomer = protomers.get(proto)
            if protomer is None or protomer.type not in _LIGAND_TYPES:
                continue
            for chain_id in chain_ids:
                if chain_id not in seen:
                    ligands.append((proto, chain_id))
                    seen.add(chain_id)
        return ligands

    chain_to_proto = {
        chain_id: proto
        for proto, chain_ids in prot2chain.items()
        for chain_id in chain_ids
    }
    ligands = []
    seen = set()
    for token in tokens:
        matched = resolve_selector_chain_ids(oligo_name, token)
        valid_matched = [
            chain_id for chain_id in matched if chain_to_proto.get(chain_id) in protomers
        ]
        if not valid_matched:
            raise ValueError(
                f"{loss_name} ligand_targets selector {token!r} matched no chain for oligo {oligo_name!r}."
            )
        for chain_id in valid_matched:
            if chain_id not in seen:
                ligands.append((chain_to_proto[chain_id], chain_id))
                seen.add(chain_id)
    return ligands


def _resolve_ligand_atom_masks(
    oligo_name: str,
    ligand_chain_ids: Sequence[str],
    auth_arr: np.ndarray,
    label_arr: np.ndarray,
    *,
    loss_name: str,
    structure_path: str | pathlib.Path,
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:
    context = f"{loss_name} for oligo {oligo_name!r} in {structure_path}"
    lig_masks: list[tuple[str, np.ndarray]] = []
    all_lig_mask = np.zeros(auth_arr.shape[0], dtype=bool)
    for lig_chain in ligand_chain_ids:
        lig_mask = _select_chain_atom_mask(auth_arr, label_arr, lig_chain, context=context)
        if np.any(all_lig_mask & lig_mask):
            raise ValueError(
                f"{loss_name} ligand_targets chain {lig_chain!r} overlaps atoms already selected "
                f"by another ligand target for oligo {oligo_name!r} in {structure_path}."
            )
        all_lig_mask |= lig_mask
        lig_masks.append((lig_chain, lig_mask))
    return lig_masks, all_lig_mask


def _resolve_protein_atom_mask(
    oligo_name: str,
    protein_chains: str | Sequence[str] | None,
    ligand_chain_ids: Sequence[str],
    auth_arr: np.ndarray,
    label_arr: np.ndarray,
    *,
    ligand_atom_mask: np.ndarray | None = None,
    loss_name: str,
    structure_path: str | pathlib.Path,
) -> np.ndarray:
    ligand_set = set(ligand_chain_ids)
    n_atoms = auth_arr.shape[0]
    context = f"{loss_name} for oligo {oligo_name!r} in {structure_path}"

    if protein_chains is None:
        protomers = resolve_loss_runtime_context().protomers
        prot2chain = protomer_to_chain_ids(oligo_name)
        default_chains = [
            chain_id
            for proto, chain_ids in prot2chain.items()
            if (protomer := protomers.get(proto)) is not None
            and protomer.type not in _LIGAND_TYPES
            for chain_id in chain_ids
            if chain_id not in ligand_set
        ]
        prot_mask = np.zeros(n_atoms, dtype=bool)
        for chain_id in default_chains:
            prot_mask |= _select_chain_atom_mask(auth_arr, label_arr, chain_id, context=context)
        if ligand_atom_mask is not None:
            prot_mask &= ~ligand_atom_mask
        return prot_mask

    present_chains = {c for c in auth_arr if c} | {c for c in label_arr if c}
    tokens = _normalize_selector_tokens(protein_chains)
    resolved: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        matched = resolve_selector_chain_ids(oligo_name, token)
        if matched:
            candidates = matched
        elif token in present_chains:
            candidates = [token]
        elif token.upper() in present_chains:
            candidates = [token.upper()]
        else:
            raise ValueError(
                f"{loss_name} protein_chains selector {token!r} matched no chain for oligo {oligo_name!r}."
            )
        for cid in candidates:
            if cid not in seen:
                seen.add(cid)
                resolved.append(cid)

    overlap = set(resolved) & ligand_set
    if overlap:
        raise ValueError(
            f"{loss_name} protein_chains {sorted(overlap)!r} overlaps resolved ligand chains "
            f"{sorted(ligand_set)!r} for oligo {oligo_name!r}."
        )

    prot_mask = np.zeros(n_atoms, dtype=bool)
    for chain_id in resolved:
        chain_mask = _select_chain_atom_mask(auth_arr, label_arr, chain_id, context=context)
        if not np.any(chain_mask):
            raise ValueError(
                f"{loss_name} protein_chains chain {chain_id!r} has no heavy atoms in model 0 "
                f"for oligo {oligo_name!r} in {structure_path}."
            )
        prot_mask |= chain_mask
    if ligand_atom_mask is not None and np.any(prot_mask & ligand_atom_mask):
        raise ValueError(
            f"{loss_name} protein_chains {resolved!r} overlaps resolved ligand atoms "
            f"for oligo {oligo_name!r} in {structure_path}."
        )
    return prot_mask


def _resolve_eval_structure_map(
    eval_result: Any, *, loss_name: str
) -> tuple[list[str], Mapping[str, Any]]:
    names = list(getattr(eval_result, "names", []) or [])
    artifacts = getattr(eval_result, "artifacts", None)
    complex_paths = getattr(artifacts, "structures", None) or {}
    if not isinstance(complex_paths, Mapping):
        raise ValueError(f"{loss_name} requires structure files in eval_result.artifacts.structures.")
    if not names:
        names = list(complex_paths.keys())
    if not names:
        raise ValueError(f"{loss_name} requires structure files in eval_result.artifacts.structures.")
    return names, complex_paths


def _vdw_radii_array(
    elements: Sequence[str],
    table: Mapping[str, float],
    default: float,
) -> np.ndarray:
    return np.fromiter(
        (table.get(elem, default) for elem in elements),
        dtype=float,
        count=len(elements),
    )


def _largest_cluster_size(points: np.ndarray, neighbor_radius: float) -> int:
    n_pts = int(points.shape[0])
    if n_pts == 0:
        return 0
    if n_pts == 1:
        return 1
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    pairs = tree.query_pairs(r=neighbor_radius, output_type="ndarray")
    if pairs.size == 0:
        return 1

    parent = list(range(n_pts))
    size = [1] * n_pts

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    max_size = 1
    for a_raw, b_raw in pairs:
        ra = _find(int(a_raw))
        rb = _find(int(b_raw))
        if ra == rb:
            continue
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]
        if size[ra] > max_size:
            max_size = size[ra]
    return max_size


def _compute_pocket_cavity_volume(
    lig_coords: np.ndarray,
    lig_radii: np.ndarray,
    prot_coords: np.ndarray,
    prot_radii: np.ndarray,
    *,
    metric: str,
    radius: float,
    probe_radius: float,
    grid_spacing: float,
    enclosure_min_rays: int,
    ray_max_distance: float,
    ray_hit_radius: float,
) -> float:
    from scipy.spatial import cKDTree

    lig_min = lig_coords.min(axis=0)
    lig_max = lig_coords.max(axis=0)
    span = (lig_max - lig_min) + 2.0 * radius
    nx = int(math.floor((float(span[0]) + 1e-9) / grid_spacing)) + 1
    ny = int(math.floor((float(span[1]) + 1e-9) / grid_spacing)) + 1
    nz = int(math.floor((float(span[2]) + 1e-9) / grid_spacing)) + 1
    est_grid_points = nx * ny * nz
    if est_grid_points > _MAX_CAVITY_GRID_POINTS:
        raise ValueError(
            f"ligand_pocket_cavity 3D grid has {est_grid_points:,} points "
            f"({nx}x{ny}x{nz} for grid_spacing={grid_spacing!r}, radius={radius!r}), "
            f"exceeding the safety limit of {_MAX_CAVITY_GRID_POINTS:,} points."
        )

    xs = np.arange(lig_min[0] - radius, lig_max[0] + radius + 1e-9, grid_spacing)
    ys = np.arange(lig_min[1] - radius, lig_max[1] + radius + 1e-9, grid_spacing)
    zs = np.arange(lig_min[2] - radius, lig_max[2] + radius + 1e-9, grid_spacing)
    if xs.size == 0 or ys.size == 0 or zs.size == 0:
        return 0.0
    total_grid_points = int(xs.size) * int(ys.size) * int(zs.size)
    if total_grid_points > _MAX_CAVITY_GRID_POINTS:
        raise ValueError(
            f"ligand_pocket_cavity 3D grid has {total_grid_points:,} points "
            f"({xs.size}x{ys.size}x{zs.size} for grid_spacing={grid_spacing!r}, radius={radius!r}), "
            f"exceeding the safety limit of {_MAX_CAVITY_GRID_POINTS:,} points."
        )

    lig_tree = cKDTree(lig_coords)
    if prot_coords.shape[0] > 0:
        prot_d, _ = lig_tree.query(prot_coords, k=1)
        max_prot_vdw = float(np.max(prot_radii))
        prefilter_radius = radius + max(
            ray_max_distance + ray_hit_radius,
            max_prot_vdw + probe_radius,
        )
        keep_prot = prot_d <= prefilter_radius
        nearby_prot_coords = prot_coords[keep_prot]
        nearby_prot_radii = prot_radii[keep_prot]
    else:
        nearby_prot_coords = np.empty((0, 3), dtype=float)
        nearby_prot_radii = np.empty((0,), dtype=float)

    if nearby_prot_coords.shape[0] > 0:
        all_coords = np.vstack([nearby_prot_coords, lig_coords])
        all_radii = np.concatenate([nearby_prot_radii, lig_radii])
    else:
        all_coords = lig_coords
        all_radii = lig_radii

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    d_lig, _ = lig_tree.query(grid_pts, k=1)
    cand_pts = grid_pts[d_lig <= radius]
    if cand_pts.shape[0] == 0:
        return 0.0

    all_tree = cKDTree(all_coords)
    max_r = float(np.max(all_radii))
    search_r = max_r + probe_radius

    # Exact two-stage water-accessible void filter:
    # 1. Nearest atom already occludes -> reject; nearest atom >= max_r + probe_radius -> accept.
    # 2. Ambiguous band -> exact neighbor check via query_ball_point(pt, max_r + probe_radius).
    d_nearest, idx_nearest = all_tree.query(cand_pts, k=1)
    definite_void = d_nearest >= search_r
    maybe_void = (~definite_void) & (d_nearest >= (all_radii[idx_nearest] + probe_radius))
    if np.any(maybe_void):
        query_r = search_r * (1.0 + 1e-6) + 1e-6
        maybe_indices = np.flatnonzero(maybe_void)
        for start in range(0, maybe_indices.shape[0], _CAVITY_QUERY_CHUNK_SIZE):
            chunk_indices = maybe_indices[start : start + _CAVITY_QUERY_CHUNK_SIZE]
            chunk_pts = cand_pts[chunk_indices]
            chunk_nbr_lists = all_tree.query_ball_point(chunk_pts, query_r)
            for cand_idx, pt, nbrs in zip(chunk_indices, chunk_pts, chunk_nbr_lists):
                if not nbrs:
                    definite_void[cand_idx] = True
                    continue
                nbr_arr = np.asarray(nbrs, dtype=np.intp)
                dists = np.linalg.norm(all_coords[nbr_arr] - pt, axis=1)
                if np.all(dists >= (all_radii[nbr_arr] + probe_radius)):
                    definite_void[cand_idx] = True

    void_pts = cand_pts[definite_void]
    if void_pts.shape[0] == 0:
        return 0.0

    # Exact analytical finite ray-segment-vs-sphere intersection for t in [0, ray_max_distance]:
    # For each void point o and candidate atom a within ray_max_distance + ray_hit_radius:
    #   v = a - o, proj = v @ D.T, t = clip(proj, 0, ray_max_distance),
    #   d^2(a, o + t*d) = ||v||^2 - 2*t*proj + t^2 < ray_hit_radius^2.
    ray_search_r = (ray_max_distance + ray_hit_radius) * (1.0 + 1e-6) + 1e-6
    hit_r_sq = ray_hit_radius * ray_hit_radius
    occluded_counts = np.zeros(void_pts.shape[0], dtype=np.int32)
    ray_dirs_t = _RAY_26_DIRECTIONS.T
    for start in range(0, void_pts.shape[0], _CAVITY_QUERY_CHUNK_SIZE):
        stop = min(start + _CAVITY_QUERY_CHUNK_SIZE, void_pts.shape[0])
        chunk_pts = void_pts[start:stop]
        chunk_nbr_lists = all_tree.query_ball_point(chunk_pts, ray_search_r)
        for local_idx, nbrs in enumerate(chunk_nbr_lists):
            if not nbrs:
                continue
            nbr_arr = np.asarray(nbrs, dtype=np.intp)
            v = all_coords[nbr_arr] - chunk_pts[local_idx]
            v_sq = np.einsum("ij,ij->i", v, v)
            proj = v @ ray_dirs_t
            t = np.clip(proj, 0.0, ray_max_distance)
            d2 = v_sq[:, None] - 2.0 * t * proj + t * t
            occluded_counts[start + local_idx] = int(
                np.count_nonzero(np.any(d2 < hit_r_sq, axis=0))
            )

    buried_void = void_pts[occluded_counts >= enclosure_min_rays]
    if buried_void.shape[0] == 0:
        return 0.0

    voxel_volume = grid_spacing ** 3
    if metric == "total_volume":
        return float(buried_void.shape[0] * voxel_volume)
    cluster_voxels = _largest_cluster_size(buried_void, grid_spacing * 1.8)
    return float(cluster_voxels * voxel_volume)


@lru_cache(maxsize=16)
def _fibonacci_sphere_directions(n_points: int) -> np.ndarray:
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n_points, dtype=float)
    y = 1.0 - (2.0 * (idx + 0.5) / float(n_points))
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden_angle * idx
    dirs = np.column_stack([r * np.cos(theta), y, r * np.sin(theta)])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs.setflags(write=False)
    return dirs


def _exposed_surface_dots(
    coords: np.ndarray,
    radii: np.ndarray,
    *,
    probe_radius: float,
    sphere_dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if coords.shape[0] == 0:
        empty = np.empty((0, 3), dtype=float)
        return empty, empty

    from scipy.spatial import cKDTree

    sas_radii = radii + probe_radius
    sas_radii_sq = sas_radii * sas_radii
    max_sas = float(np.max(sas_radii))
    tree = cKDTree(coords)

    dots_chunks: list[np.ndarray] = []
    normals_chunks: list[np.ndarray] = []
    for i in range(coords.shape[0]):
        center_i = coords[i]
        sas_i = float(sas_radii[i])
        nbrs = tree.query_ball_point(center_i, (sas_i + max_sas) * (1.0 + 1e-6) + 1e-6)
        other = [j for j in nbrs if j != i]
        if not other:
            exposed_dirs = sphere_dirs
        else:
            other_arr = np.asarray(other, dtype=np.intp)
            probe_pts = center_i[None, :] + sas_i * sphere_dirs
            diff = probe_pts[:, None, :] - coords[other_arr][None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            exposed = np.all(d2 >= sas_radii_sq[other_arr][None, :], axis=1)
            if not np.any(exposed):
                continue
            exposed_dirs = sphere_dirs[exposed]
        dots_chunks.append(center_i[None, :] + float(radii[i]) * exposed_dirs)
        normals_chunks.append(exposed_dirs)

    if not dots_chunks:
        empty = np.empty((0, 3), dtype=float)
        return empty, empty
    return np.vstack(dots_chunks), np.vstack(normals_chunks)


def _compute_geometric_sc(
    lig_coords: np.ndarray,
    lig_radii: np.ndarray,
    prot_coords: np.ndarray,
    prot_radii: np.ndarray,
    *,
    interface_cutoff: float,
    distance_weight: float,
    probe_radius: float,
    n_sphere_points: int,
    neighbor_cutoff: float,
) -> float:
    if lig_coords.shape[0] == 0 or prot_coords.shape[0] == 0:
        return 0.0

    from scipy.spatial import cKDTree

    lig_tree = cKDTree(lig_coords)
    prot_d, _ = lig_tree.query(prot_coords, k=1)
    max_lig_vdw = float(np.max(lig_radii))
    max_prot_vdw = float(np.max(prot_radii))
    effective_neighbor_cutoff = max(
        neighbor_cutoff,
        interface_cutoff + max_lig_vdw + max_prot_vdw + 2.0 * probe_radius,
    )
    keep_prot = prot_d <= effective_neighbor_cutoff
    if not np.any(keep_prot):
        return 0.0

    nearby_prot_coords = prot_coords[keep_prot]
    nearby_prot_radii = prot_radii[keep_prot]
    sphere_dirs = _fibonacci_sphere_directions(n_sphere_points)

    lig_dots, lig_normals = _exposed_surface_dots(
        lig_coords,
        lig_radii,
        probe_radius=probe_radius,
        sphere_dirs=sphere_dirs,
    )
    prot_dots, prot_normals = _exposed_surface_dots(
        nearby_prot_coords,
        nearby_prot_radii,
        probe_radius=probe_radius,
        sphere_dirs=sphere_dirs,
    )
    if lig_dots.shape[0] == 0 or prot_dots.shape[0] == 0:
        return 0.0

    prot_dot_tree = cKDTree(prot_dots)
    d_lig, idx_prot = prot_dot_tree.query(lig_dots, k=1)
    mask_lig = d_lig <= interface_cutoff

    lig_dot_tree = cKDTree(lig_dots)
    d_prot, idx_lig = lig_dot_tree.query(prot_dots, k=1)
    mask_prot = d_prot <= interface_cutoff

    if not np.any(mask_lig) or not np.any(mask_prot):
        return 0.0

    s_lig = np.sum(
        lig_normals[mask_lig] * (-prot_normals[idx_prot[mask_lig]]), axis=1
    ) * np.exp(-distance_weight * (d_lig[mask_lig] ** 2))
    s_prot = np.sum(
        prot_normals[mask_prot] * (-lig_normals[idx_lig[mask_prot]]), axis=1
    ) * np.exp(-distance_weight * (d_prot[mask_prot] ** 2))
    return float(0.5 * (float(np.median(s_lig)) + float(np.median(s_prot))))


def _validate_nondegenerate_frame(coords: np.ndarray, *, label: str, context: str) -> None:
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] < 3:
        raise ValueError(
            f"{context} {label} frame_atoms require at least 3 3D coordinates, got {coords.shape}."
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"{context} {label} frame_atoms contain non-finite coordinates.")
    centered = coords - coords.mean(axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    second_sv = float(singular_values[1]) if singular_values.size >= 2 else 0.0
    if second_sv <= _MIN_RANK_SINGULAR_VALUE:
        raise ValueError(
            f"{context} {label} frame_atoms are degenerate or collinear "
            f"(second singular value={second_sv:.3e}); "
            "rigid Kabsch alignment rotation is not uniquely defined."
        )


def _unique_kabsch_so3(
    mobile: np.ndarray,
    target: np.ndarray,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return proper SO(3) rotation R and translation t with aligned = (R @ mobile.T).T + t."""
    _validate_nondegenerate_frame(mobile, label="current", context=context)
    _validate_nondegenerate_frame(target, label="reference", context=context)

    mobile_centroid = mobile.mean(axis=0)
    target_centroid = target.mean(axis=0)
    mobile_centered = mobile - mobile_centroid
    target_centered = target - target_centroid
    covariance = mobile_centered.T @ target_centered
    u, singular_values, vt = np.linalg.svd(covariance)
    scale = max(1.0, float(singular_values[0]))
    tol = _MIN_RANK_SINGULAR_VALUE * scale
    if float(singular_values[1]) <= tol:
        raise ValueError(
            f"{context} frame_atoms cross-covariance is degenerate "
            f"(singular values={[float(v) for v in singular_values]}, tol={tol:.3e}); "
            "rigid Kabsch alignment rotation is not uniquely defined."
        )
    det_sign = float(np.linalg.det(vt.T @ u.T))
    if det_sign < 0.0 and float(singular_values[1] - singular_values[2]) <= tol:
        raise ValueError(
            f"{context} frame_atoms alignment has an ambiguous reflection-plane tie "
            f"(det={det_sign:+.1f}, s1={float(singular_values[1]):.6g}, "
            f"s2={float(singular_values[2]):.6g}, tol={tol:.3e}); "
            "optimal proper SO(3) rotation is not uniquely defined."
        )
    d = 1.0 if det_sign >= 0.0 else -1.0
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    translation = target_centroid - rotation @ mobile_centroid
    return rotation, translation


def _oriented_plane_normal(
    points: np.ndarray,
    *,
    signed_orientation: bool = True,
    context: str,
) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        raise ValueError(
            f"{context} target_atoms require at least 3 3D coordinates, got {pts.shape}."
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{context} target_atoms contain non-finite coordinates.")

    centered = pts - pts.mean(axis=0)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    scale = max(1.0, float(singular_values[0]))
    tol = _MIN_RANK_SINGULAR_VALUE * scale
    if singular_values.size < 3 or float(singular_values[1]) <= tol:
        raise ValueError(
            f"{context} target_atoms are degenerate or collinear "
            f"(singular values={[float(v) for v in singular_values]}, tol={tol:.3e})."
        )
    if float(singular_values[1] - singular_values[2]) <= tol:
        raise ValueError(
            f"{context} target_atoms plane normal is ambiguous or degenerate "
            f"(singular values={[float(v) for v in singular_values]}, tol={tol:.3e})."
        )

    normal = vt[-1].copy()
    if signed_orientation:
        triangle = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        triangle_norm = float(np.linalg.norm(triangle))
        if triangle_norm < _MIN_RANK_SINGULAR_VALUE:
            raise ValueError(
                f"{context} target_atoms have degenerate or collinear orientation triangle "
                f"(cross norm={triangle_norm:.3e})."
            )
        dot_tri = float(np.dot(normal, triangle))
        if abs(dot_tri) <= _MIN_RANK_SINGULAR_VALUE * triangle_norm:
            raise ValueError(
                f"{context} target_atoms orientation triangle is orthogonal to the best-fit plane; "
                "oriented plane normal sign is ambiguous."
            )
        if dot_tri < 0.0:
            normal = -normal

    norm_val = float(np.linalg.norm(normal))
    if norm_val <= _MIN_RANK_SINGULAR_VALUE:
        raise ValueError(f"{context} target_atoms produced zero-length plane normal.")
    return normal / norm_val


def _extract_named_coords(
    atom_map: Mapping[str, np.ndarray],
    atom_names: Sequence[str],
    *,
    role: str,
    context: str,
) -> np.ndarray:
    missing = [name for name in atom_names if name not in atom_map]
    if missing:
        raise ValueError(
            f"{context} is missing {len(missing)} required {role} heavy atom(s): "
            f"{', '.join(missing)}."
        )
    return np.vstack([atom_map[name] for name in atom_names])


@loss_registry.register(
    result_scope="object",
    unit="A^3",
    name="ligand_pocket_cavity",
    description=(
        "Buried water-accessible internal pocket void volume (A^3) around the ligand "
        "using 3D probe-radius grid filtering and 26-direction ray-casting enclosure"
    ),
    optional_params=[
        "ligand_targets",
        "protein_chains",
        "metric",
        "radius",
        "probe_radius",
        "grid_spacing",
        "enclosure_min_rays",
        "ray_max_distance",
        "ray_hit_radius",
    ],
    supports_oligomer_specific=True,
)
def ligand_pocket_cavity(
    eval_result,
    ligand_targets: str | Sequence[str] | None = None,
    protein_chains: str | Sequence[str] | None = None,
    metric: str = "total_volume",
    radius: float = 6.5,
    probe_radius: float = 1.4,
    grid_spacing: float = 0.75,
    enclosure_min_rays: int = 18,
    ray_max_distance: float = 10.5,
    ray_hit_radius: float = 2.6,
) -> dict[str, float]:
    """Compute buried water-accessible internal pocket void volume (A^3) around the ligand."""
    loss_name = "ligand_pocket_cavity"
    norm_metric = normalize_ligand_pocket_cavity_metric(metric)
    radius_f = validate_positive_finite_float(radius, loss_name=loss_name, param_name="radius")
    probe_f = validate_positive_finite_float(probe_radius, loss_name=loss_name, param_name="probe_radius")
    spacing_f = validate_positive_finite_float(grid_spacing, loss_name=loss_name, param_name="grid_spacing")
    min_rays_i = validate_bounded_int(
        enclosure_min_rays,
        loss_name=loss_name,
        param_name="enclosure_min_rays",
        min_value=1,
        max_value=26,
    )
    ray_max_f = validate_positive_finite_float(
        ray_max_distance, loss_name=loss_name, param_name="ray_max_distance"
    )
    ray_hit_f = validate_positive_finite_float(
        ray_hit_radius, loss_name=loss_name, param_name="ray_hit_radius"
    )
    validate_optional_chain_selector_param(ligand_targets, loss_name=loss_name, param_name="ligand_targets")
    validate_optional_chain_selector_param(protein_chains, loss_name=loss_name, param_name="protein_chains")

    names, complex_paths = _resolve_eval_structure_map(eval_result, loss_name=loss_name)
    scores: dict[str, float] = {}

    for oligo_name in names:
        if oligo_name not in complex_paths:
            raise ValueError(f"{loss_name} has no structure file for oligo {oligo_name!r}.")
        structure_path = complex_paths[oligo_name]
        ligands = _resolve_ligand_chains(oligo_name, ligand_targets, loss_name=loss_name)
        if not ligands:
            raise ValueError(f"{loss_name} found no ligand chains for oligo {oligo_name!r}.")
        ligand_chain_ids = [chain for _, chain in ligands]

        atom_data = _load_model0_heavy_atoms(structure_path)
        coords: np.ndarray = atom_data["coords"]
        elements: tuple[str, ...] = atom_data["elements"]
        auth_arr = np.asarray(atom_data["auth_chains"], dtype=object)
        label_arr = np.asarray(atom_data["label_chains"], dtype=object)

        lig_masks, all_lig_mask = _resolve_ligand_atom_masks(
            oligo_name,
            ligand_chain_ids,
            auth_arr,
            label_arr,
            loss_name=loss_name,
            structure_path=structure_path,
        )
        prot_mask = _resolve_protein_atom_mask(
            oligo_name,
            protein_chains,
            ligand_chain_ids,
            auth_arr,
            label_arr,
            ligand_atom_mask=all_lig_mask,
            loss_name=loss_name,
            structure_path=structure_path,
        )
        if not np.any(prot_mask):
            continue

        radii_all = _vdw_radii_array(elements, _BONDI_VDW_RADII, _DEFAULT_BONDI_VDW_RADIUS)
        prot_coords = coords[prot_mask]
        prot_radii = radii_all[prot_mask]

        per_ligand_scores: list[float] = []
        for lig_chain, lig_mask in lig_masks:
            if not np.any(lig_mask):
                raise ValueError(
                    f"{loss_name} found no heavy atoms on ligand chain {lig_chain!r} "
                    f"for oligo {oligo_name!r} in {structure_path}."
                )
            if np.any(lig_mask & prot_mask):
                raise ValueError(
                    f"{loss_name} ligand chain {lig_chain!r} overlaps resolved protein atoms "
                    f"for oligo {oligo_name!r} in {structure_path}."
                )
            per_ligand_scores.append(
                _compute_pocket_cavity_volume(
                    coords[lig_mask],
                    radii_all[lig_mask],
                    prot_coords,
                    prot_radii,
                    metric=norm_metric,
                    radius=radius_f,
                    probe_radius=probe_f,
                    grid_spacing=spacing_f,
                    enclosure_min_rays=min_rays_i,
                    ray_max_distance=ray_max_f,
                    ray_hit_radius=ray_hit_f,
                )
            )
        scores[oligo_name] = float(np.mean(per_ligand_scores))
    return scores


@loss_registry.register(
    result_scope="object",
    unit="dimensionless",
    name="ligand_geometric_shape_complementarity",
    description=(
        "Lawrence-Colman-style approximate geometric shape complementarity score "
        "on united-atom VDW surface dots"
    ),
    optional_params=[
        "ligand_targets",
        "protein_chains",
        "interface_cutoff",
        "distance_weight",
        "probe_radius",
        "n_sphere_points",
        "neighbor_cutoff",
    ],
    supports_oligomer_specific=True,
)
def ligand_geometric_shape_complementarity(
    eval_result,
    ligand_targets: str | Sequence[str] | None = None,
    protein_chains: str | Sequence[str] | None = None,
    interface_cutoff: float = 3.5,
    distance_weight: float = 0.5,
    probe_radius: float = 1.4,
    n_sphere_points: int = 162,
    neighbor_cutoff: float = 10.0,
) -> dict[str, float]:
    """Compute Lawrence-Colman-style approximate geometric SC on united-atom VDW surface dots."""
    loss_name = "ligand_geometric_shape_complementarity"
    iface_f = validate_positive_finite_float(
        interface_cutoff, loss_name=loss_name, param_name="interface_cutoff"
    )
    weight_f = validate_nonnegative_finite_float(
        distance_weight, loss_name=loss_name, param_name="distance_weight"
    )
    probe_f = validate_positive_finite_float(
        probe_radius, loss_name=loss_name, param_name="probe_radius"
    )
    n_pts_i = validate_bounded_int(
        n_sphere_points,
        loss_name=loss_name,
        param_name="n_sphere_points",
        min_value=12,
    )
    nbr_f = validate_positive_finite_float(
        neighbor_cutoff, loss_name=loss_name, param_name="neighbor_cutoff"
    )
    validate_optional_chain_selector_param(ligand_targets, loss_name=loss_name, param_name="ligand_targets")
    validate_optional_chain_selector_param(protein_chains, loss_name=loss_name, param_name="protein_chains")

    names, complex_paths = _resolve_eval_structure_map(eval_result, loss_name=loss_name)
    scores: dict[str, float] = {}

    for oligo_name in names:
        if oligo_name not in complex_paths:
            raise ValueError(f"{loss_name} has no structure file for oligo {oligo_name!r}.")
        structure_path = complex_paths[oligo_name]
        ligands = _resolve_ligand_chains(oligo_name, ligand_targets, loss_name=loss_name)
        if not ligands:
            raise ValueError(f"{loss_name} found no ligand chains for oligo {oligo_name!r}.")
        ligand_chain_ids = [chain for _, chain in ligands]

        atom_data = _load_model0_heavy_atoms(structure_path)
        coords: np.ndarray = atom_data["coords"]
        elements: tuple[str, ...] = atom_data["elements"]
        auth_arr = np.asarray(atom_data["auth_chains"], dtype=object)
        label_arr = np.asarray(atom_data["label_chains"], dtype=object)

        lig_masks, all_lig_mask = _resolve_ligand_atom_masks(
            oligo_name,
            ligand_chain_ids,
            auth_arr,
            label_arr,
            loss_name=loss_name,
            structure_path=structure_path,
        )
        prot_mask = _resolve_protein_atom_mask(
            oligo_name,
            protein_chains,
            ligand_chain_ids,
            auth_arr,
            label_arr,
            ligand_atom_mask=all_lig_mask,
            loss_name=loss_name,
            structure_path=structure_path,
        )
        if not np.any(prot_mask):
            continue

        radii_all = _vdw_radii_array(
            elements, _UNITED_ATOM_VDW_RADII, _DEFAULT_UNITED_ATOM_VDW_RADIUS
        )
        prot_coords = coords[prot_mask]
        prot_radii = radii_all[prot_mask]

        per_ligand_scores: list[float] = []
        for lig_chain, lig_mask in lig_masks:
            if not np.any(lig_mask):
                raise ValueError(
                    f"{loss_name} found no heavy atoms on ligand chain {lig_chain!r} "
                    f"for oligo {oligo_name!r} in {structure_path}."
                )
            if np.any(lig_mask & prot_mask):
                raise ValueError(
                    f"{loss_name} ligand chain {lig_chain!r} overlaps resolved protein atoms "
                    f"for oligo {oligo_name!r} in {structure_path}."
                )
            per_ligand_scores.append(
                _compute_geometric_sc(
                    coords[lig_mask],
                    radii_all[lig_mask],
                    prot_coords,
                    prot_radii,
                    interface_cutoff=iface_f,
                    distance_weight=weight_f,
                    probe_radius=probe_f,
                    n_sphere_points=n_pts_i,
                    neighbor_cutoff=nbr_f,
                )
            )
        scores[oligo_name] = float(np.mean(per_ligand_scores))
    return scores


@loss_registry.register(
    result_scope="object",
    unit="deg",
    name="ligand_ring_orientation",
    description=(
        "Plane-normal orientation angle (deg) of target_atoms relative to reference_ligand_path "
        "after proper SO(3) Kabsch alignment of frame_atoms"
    ),
    required_params=["reference_ligand_path", "frame_atoms", "target_atoms"],
    optional_params=["ligand_targets", "signed_orientation"],
    supports_oligomer_specific=True,
)
def ligand_ring_orientation(
    eval_result,
    reference_ligand_path: str,
    frame_atoms: Sequence[str],
    target_atoms: Sequence[str],
    ligand_targets: str | Sequence[str] | None = None,
    signed_orientation: bool = True,
) -> dict[str, float]:
    """Measure target ring/moiety plane-normal angle (deg) after frame_atoms Kabsch fit."""
    loss_name = "ligand_ring_orientation"
    ref_path_str = validate_nonempty_string_param(
        str(reference_ligand_path) if isinstance(reference_ligand_path, pathlib.Path) else reference_ligand_path,
        loss_name=loss_name,
        param_name="reference_ligand_path",
    )
    frame_names = normalize_ligand_ring_atom_list(
        frame_atoms, loss_name=loss_name, param_name="frame_atoms"
    )
    target_names = normalize_ligand_ring_atom_list(
        target_atoms, loss_name=loss_name, param_name="target_atoms"
    )
    signed_flag = validate_bool_param(
        signed_orientation, loss_name=loss_name, param_name="signed_orientation"
    )
    validate_optional_chain_selector_param(ligand_targets, loss_name=loss_name, param_name="ligand_targets")

    ref_context = f"{loss_name} reference ligand {ref_path_str}"
    ref_atoms = _load_strict_single_ligand_residue_atoms(
        ref_path_str,
        allowed_chains=None,
        allow_chem_comp=True,
        context=ref_context,
    )
    frame_ref = _extract_named_coords(ref_atoms, frame_names, role="frame_atoms", context=ref_context)
    target_ref = _extract_named_coords(ref_atoms, target_names, role="target_atoms", context=ref_context)
    _validate_nondegenerate_frame(frame_ref, label="reference", context=ref_context)
    n_ref = _oriented_plane_normal(
        target_ref, signed_orientation=signed_flag, context=ref_context
    )

    names, complex_paths = _resolve_eval_structure_map(eval_result, loss_name=loss_name)
    scores: dict[str, float] = {}

    for oligo_name in names:
        if oligo_name not in complex_paths:
            raise ValueError(f"{loss_name} has no structure file for oligo {oligo_name!r}.")
        ligands = _resolve_ligand_chains(oligo_name, ligand_targets, loss_name=loss_name)
        if not ligands:
            raise ValueError(f"{loss_name} found no ligand chains for oligo {oligo_name!r}.")
        ligand_chain_ids = [chain for _, chain in ligands]
        structure_path = complex_paths[oligo_name]

        per_ligand_angles: list[float] = []
        for lig_chain in ligand_chain_ids:
            cur_context = (
                f"{loss_name} ligand chain {lig_chain!r} for oligo {oligo_name!r} "
                f"in {structure_path}"
            )
            pred_atoms = _load_strict_single_ligand_residue_atoms(
                structure_path,
                allowed_chains={lig_chain},
                allow_chem_comp=False,
                context=cur_context,
            )
            frame_pred = _extract_named_coords(
                pred_atoms, frame_names, role="frame_atoms", context=cur_context
            )
            target_pred = _extract_named_coords(
                pred_atoms, target_names, role="target_atoms", context=cur_context
            )
            rotation, translation = _unique_kabsch_so3(
                frame_pred, frame_ref, context=cur_context
            )
            target_aligned = (rotation @ target_pred.T).T + translation
            n_pred = _oriented_plane_normal(
                target_aligned, signed_orientation=signed_flag, context=cur_context
            )
            dot_val = float(np.dot(n_ref, n_pred))
            cos_angle = dot_val if signed_flag else abs(dot_val)
            angle_deg = math.degrees(math.acos(float(np.clip(cos_angle, -1.0, 1.0))))
            per_ligand_angles.append(angle_deg)
        scores[oligo_name] = float(np.mean(per_ligand_angles))
    return scores
