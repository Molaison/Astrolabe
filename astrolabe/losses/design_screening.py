from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from astrolabe.losses.base import loss_registry
from astrolabe.losses.structure_cache import (
    get_or_compute as _cache_get_or_compute,
    load_biopdb_model_copy,
    load_residue_structure as _load_cached_residue_structure,
)
from astrolabe.selectors.measurement import CoordinateSelection, pose_residue_indices, whole_chain_selector
from astrolabe.selectors.selection import AtomName
from astrolabe.selectors.structure import require_bfactor_measurement
from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized


def _require_ckdtree():
    try:
        from scipy.spatial import cKDTree
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "scipy is required for BindCraft-aligned clash/interface-residue losses."
        ) from exc
    return cKDTree


def _to_pdb_path(structure_path: Path) -> Path:
    """
    Some downstream tools (Bio.PDB DSSP, PyRosetta) are most reliable on PDB.
    Convert mmCIF to a temp PDB when needed.
    """
    structure_path = Path(structure_path)
    if structure_path.suffix.lower() in {".pdb", ".ent"}:
        return structure_path
    import gemmi

    st = _cache_get_or_compute(
        structure_path,
        "gemmi_structure",
        lambda resolved: gemmi.read_structure(str(resolved)),
        freeze=False,
    )
    f = tempfile.NamedTemporaryFile("w+", suffix=".pdb", delete=False)
    f.close()
    st.write_pdb(f.name)
    return Path(f.name)


def _mean_bfactor_values(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("No atom B-factor observations are available for the requested region")
    return float(sum(values) / len(values))


def _all_chains_in_structure(path: Path) -> list[str]:
    st = _load_biopython_structure(path)
    for model in st:
        return [str(ch.id) for ch in model.get_chains()]
    return []


def _mean_bfactor(path: Path, *, chain_ids: Optional[set[str]] = None, evaluation=None, assembly=None) -> float:
    require_bfactor_measurement(path, evaluation=evaluation, assembly=assembly)
    st = _load_biopython_structure(path)
    b: list[float] = []
    for model in st:
        for chain in model.get_chains():
            if chain_ids is not None and str(chain.id) not in chain_ids:
                continue
            for atom in chain.get_atoms():
                b.append(float(atom.bfactor))
        break
    return _mean_bfactor_values(b)


@loss_registry.register(
    name="bfactor_mean",
    result_scope="object",
    description="Mean B-factor over all atoms (common pLDDT proxy for structure files)",
    supports_oligomer_specific=True,
)
def bfactor_mean(eval_result):
    return {name: _mean_bfactor(Path(eval_result.artifacts.structures[name]), evaluation=eval_result, assembly=name)
            for name in eval_result.names}


@loss_registry.register(
    name="bfactor_mean_norm",
    result_scope="object",
    description="Mean B-factor normalized to [0,1] assuming 0..100 scale",
    supports_oligomer_specific=True,
)
def bfactor_mean_norm(eval_result):
    scores = {}
    for name in eval_result.names:
        mean = _mean_bfactor(Path(eval_result.artifacts.structures[name]), evaluation=eval_result, assembly=name)
        scores[name] = float(mean / 100.0) if mean > 1.5 else float(mean)
    return scores


@loss_registry.register(
    name="plddt_mean_norm",
    result_scope="object", unit="fraction",
    description="Alias for mean pLDDT in [0,1] (model-native per-residue pLDDT)",
    supports_oligomer_specific=True,
)
def plddt_mean_norm(eval_result):
    # Scores.plddt is assumed to already be in [0,1] in this codebase.
    return {name: eval_result.confidence.mean('plddt', name) for name in eval_result.names}


@loss_registry.register(
    name="plddt_mean",
    result_scope="object", unit="fraction",
    description="Alias for mean pLDDT (same as plddt_mean_norm in this codebase)",
    supports_oligomer_specific=True,
)
def plddt_mean(eval_result):
    return {name: eval_result.confidence.mean('plddt', name) for name in eval_result.names}


# BindCraft uses average binder-chain pLDDT >= 0.8 (as B-factor-derived proxy in many pipelines).
@loss_registry.register(
    name="bindcraft_binder_plddt_norm",
    result_scope="object",
    description="BindCraft-aligned binder pLDDT normalized to [0,1] from B-factors",
    required_params=["binder_chain"],
    supports_oligomer_specific=True,
)
def bindcraft_binder_plddt_norm(eval_result, binder_chain: str):
    scores = {}
    for name in eval_result.names:
        mean = _mean_bfactor(Path(eval_result.artifacts.structures[name]), chain_ids={str(binder_chain)},
                             evaluation=eval_result, assembly=name)
        scores[name] = float(mean / 100.0) if mean > 1.5 else float(mean)
    return scores


# ---------------------------------------------------------------------------
# HalluDesign-aligned B-factor (pLDDT proxy) aggregations
# ---------------------------------------------------------------------------


@loss_registry.register(
    name="halludesign_plddt",
    result_scope="object",
    description="HalluDesign-aligned average B-factor over all atoms (pLDDT proxy)",
    supports_oligomer_specific=True,
)
def halludesign_plddt(eval_result):
    return {name: _mean_bfactor(Path(eval_result.artifacts.structures[name]), evaluation=eval_result, assembly=name)
            for name in eval_result.names}


@loss_registry.register(
    name="halludesign_plddt_chain_A",
    result_scope="object",
    description="HalluDesign-aligned average B-factor over chain A (pLDDT proxy)",
    supports_oligomer_specific=True,
)
def halludesign_plddt_chain_A(eval_result):
    return {name: _mean_bfactor(Path(eval_result.artifacts.structures[name]), chain_ids={"A"},
                              evaluation=eval_result, assembly=name) for name in eval_result.names}


@loss_registry.register(
    name="halludesign_plddt_chain_B",
    result_scope="object",
    description="HalluDesign-aligned average B-factor over chain B (pLDDT proxy)",
    supports_oligomer_specific=True,
)
def halludesign_plddt_chain_B(eval_result):
    return {name: _mean_bfactor(Path(eval_result.artifacts.structures[name]), chain_ids={"B"},
                              evaluation=eval_result, assembly=name) for name in eval_result.names}


@loss_registry.register(
    name="halludesign_key_res_plddt",
    result_scope="object",
    description="HalluDesign-aligned key-region pLDDT (mean protein atom B-factors within cutoff of ligand/binder atoms; duplicates allowed)",
    required_params=["protein_chain"],
    optional_params=["ligand_chains", "cutoff"],
    supports_oligomer_specific=True,
)
def halludesign_key_res_plddt(
    eval_result,
    protein_chain: str,
    ligand_chains: str | None = None,
    cutoff: float = 5.0,
):
    cKDTree = _require_ckdtree()
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        path = Path(eval_result.artifacts.structures[oligo_name])
        require_bfactor_measurement(path, evaluation=eval_result, assembly=oligo_name)
        pdb_path = _to_pdb_path(path)
        st = _load_biopython_structure(pdb_path)

        prot_atoms = []
        prot_b = []
        lig_atoms = []

        target_chain_ids = {str(protein_chain)}
        if ligand_chains is None:
            ligand_chain_ids = set(c for c in _all_chains_in_structure(pdb_path) if c != str(protein_chain))
        else:
            ligand_chain_ids = {c.strip() for c in str(ligand_chains).split(",") if c.strip()}

        for model in st:
            for chain in model.get_chains():
                cid = str(chain.id)
                if cid in target_chain_ids:
                    for atom in chain.get_atoms():
                        prot_atoms.append(np.asarray(atom.coord, dtype=np.float64))
                        prot_b.append(float(atom.bfactor))
                elif cid in ligand_chain_ids:
                    for atom in chain.get_atoms():
                        lig_atoms.append(np.asarray(atom.coord, dtype=np.float64))
            break

        if not prot_atoms or not lig_atoms:
            logging.warning("halludesign_key_res_plddt unavailable for %s: requested protein or partner atoms are absent", oligo_name)
            continue

        prot_tree = cKDTree(np.stack(prot_atoms, axis=0))
        b_factors_near = []
        for lig in lig_atoms:
            idxs = prot_tree.query_ball_point(lig, r=float(cutoff))
            # duplicates allowed across ligand atoms
            b_factors_near.extend(prot_b[i] for i in idxs)
        if not b_factors_near:
            logging.warning("halludesign_key_res_plddt unavailable for %s: no atom B-factors within the requested cutoff", oligo_name)
            continue
        scores[oligo_name] = _mean_bfactor_values(b_factors_near)
    return scores


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (R, t) that best aligns P to Q: P @ R + t ~= Q (least squares).
    P, Q: (N,3)
    """
    Pc = P - np.mean(P, axis=0, keepdims=True)
    Qc = Q - np.mean(Q, axis=0, keepdims=True)
    C = Pc.T @ Qc
    V, _, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    R = V @ D @ Wt
    t = np.mean(Q, axis=0) - np.mean(P, axis=0) @ R
    return R, t


def _rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=1))))


# ---------------------------------------------------------------------------
# ODesign TMscore.cpp (exact parity by shelling out to upstream implementation)
# ---------------------------------------------------------------------------


_TM_RE = re.compile(r"TM-score\s*=\s*([0-9.]+)")
_RMSD_RE = re.compile(r"RMSD\s*of\s*the\s*common\s*residues\s*=\s*([0-9.]+)")


def _ensure_odesign_tmscore_binary(tmscore_cpp: Path | None = None) -> Path:
    from astrolabe.config.loss_config import odesign_tmscore_cache

    exe = odesign_tmscore_cache()
    exe.parent.mkdir(parents=True, exist_ok=True)
    if exe.exists():
        return exe

    candidates = []
    if tmscore_cpp is not None:
        candidates.append(Path(tmscore_cpp))
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        raise FileNotFoundError(
            "ODesign TMscore.cpp not found. Set `tmscore_cpp` to the upstream source file."
        )

    subprocess.run(
        ["g++", "-O3", "-ffast-math", "-o", str(exe), str(src)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return exe


def _run_odesign_tmscore(structure_a: Path, structure_b: Path, *, tmscore_bin: Path) -> tuple[float, float | None]:
    proc = subprocess.run(
        [str(tmscore_bin), str(structure_a), str(structure_b)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = proc.stdout or ""
    m_tm = _TM_RE.search(out)
    m_rmsd = _RMSD_RE.search(out)
    if not m_tm:
        raise RuntimeError(
            f"Failed to parse TM-score from TMscore output (exit={proc.returncode})."
        )
    tm = float(m_tm.group(1))
    rmsd = float(m_rmsd.group(1)) if m_rmsd else None
    return tm, rmsd


@loss_registry.register(
    name="odesign_tmscore",
    result_scope="object",
    description="ODesign TM-score (shells out to upstream TMscore.cpp; requires reference_structure)",
    required_params=["reference_structure"],
    optional_params=["tmscore_cpp", "tmscore_bin"],
    supports_oligomer_specific=True,
    # The first call compiles a shared binary path without a lock; concurrent
    # compile attempts would race on the same output file.
    thread_safe=False,
)
def odesign_tmscore(
    eval_result,
    reference_structure: str,
    tmscore_cpp: str | None = None,
    tmscore_bin: str | None = None,
):
    ref = Path(reference_structure)
    bin_path = Path(tmscore_bin) if tmscore_bin else _ensure_odesign_tmscore_binary(Path(tmscore_cpp) if tmscore_cpp else None)
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        pred = _to_pdb_path(Path(eval_result.artifacts.structures[oligo_name]))
        ref_pdb = _to_pdb_path(ref)
        tm, _ = _run_odesign_tmscore(pred, ref_pdb, tmscore_bin=bin_path)
        scores[oligo_name] = float(tm)
    return scores


def _load_biopython_structure(path: Path):
    """Return an isolated BioPython structure backed by one cached parse.

    B-factor readers need mutable BioPython atoms, so each caller receives a
    deep copy. Parsing happens once per file revision under the shared cache.
    """
    try:
        from Bio.PDB import Structure as BioStructure  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("biopython is required for structure parsing.") from exc

    model = load_biopdb_model_copy(path)
    structure = BioStructure.Structure("model")
    structure.add(model)
    return structure


def _extract_ca_coords(path: Path, *, chain_id: Optional[str]) -> np.ndarray:
    """
    Extract CA coordinates from a PDB/mmCIF.

    NOTE: PXDesignBench iterates residues in file order; we keep the same behavior.
    """
    try:
        from Bio.PDB.Polypeptide import is_aa  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("biopython is required for CA extraction.") from exc

    st = _load_biopython_structure(path)
    coords = []
    for model in st:
        for chain in model.get_chains():
            if chain_id is not None and str(chain.id) != str(chain_id):
                continue
            for res in chain:
                if not is_aa(res, standard=True):
                    continue
                if "CA" not in res:
                    continue
                coords.append(np.asarray(res["CA"].coord, dtype=np.float64))
        break  # first model only
    return np.asarray(coords, dtype=np.float64)


def _collect_ca_coords_by_key(path: Path, *, chain_id: Optional[str]) -> dict[tuple[str, int, str], np.ndarray]:
    """
    PXDesignBench fallback when CA counts differ: residue-key matching on (chain_id, resseq, icode).
    """
    try:
        from Bio.PDB.Polypeptide import is_aa  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("biopython is required for CA extraction.") from exc

    st = _load_biopython_structure(path)
    idx: dict[tuple[str, int, str], np.ndarray] = {}
    for model in st:
        for chain in model.get_chains():
            if chain_id is not None and str(chain.id) != str(chain_id):
                continue
            for res in chain:
                if not is_aa(res, standard=True):
                    continue
                if "CA" not in res:
                    continue
                het, resseq, icode = res.get_id()
                if het != " ":
                    continue
                key = (str(chain.id), int(resseq), str(icode or "").strip())
                idx[key] = np.asarray(res["CA"].coord, dtype=np.float64)
        break
    return idx


# ---------------------------------------------------------------------------
# PXDesignBench-aligned RMSD losses (CA-only, Kabsch)
# ---------------------------------------------------------------------------


def _pxdesign_align_and_calculate_rmsd(file1: Path, file2: Path) -> Optional[float]:
    P = _extract_ca_coords(file1, chain_id=None)
    Q = _extract_ca_coords(file2, chain_id=None)
    if P.shape[0] != Q.shape[0]:
        idx1 = _collect_ca_coords_by_key(file1, chain_id=None)
        idx2 = _collect_ca_coords_by_key(file2, chain_id=None)
        common = sorted(set(idx1.keys()) & set(idx2.keys()))
        if len(common) < 3:
            return None
        P = np.vstack([idx1[k] for k in common])
        Q = np.vstack([idx2[k] for k in common])
    if P.shape[0] < 3:
        return None
    R, t = _kabsch(P, Q)
    P_aligned = P @ R + t
    return _rmsd(P_aligned, Q)


def _pxdesign_binder_align_and_calculate_rmsd(
    file1: Path, file2: Path, *, chain_id: str
) -> Optional[float]:
    P = _extract_ca_coords(file1, chain_id=None)
    Q = _extract_ca_coords(file2, chain_id=str(chain_id))
    if P.shape[0] != Q.shape[0] or P.shape[0] < 3:
        return None
    R, t = _kabsch(P, Q)
    P_aligned = P @ R + t
    return _rmsd(P_aligned, Q)


@loss_registry.register(
    name="complex_rmsd",
    result_scope="object", unit="angstrom",
    description="PXDesignBench-style CA-only Kabsch RMSD over all chains (requires reference_complex)",
    required_params=["reference_complex"],
    supports_oligomer_specific=True,
)
def complex_rmsd(eval_result, reference_complex: str):
    ref = Path(reference_complex)
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        pred = Path(eval_result.artifacts.structures[oligo_name])
        v = _pxdesign_align_and_calculate_rmsd(pred, ref)
        if v is None:
            logging.warning("complex_rmsd unavailable for %s: fewer than three corresponding C-alpha atoms", oligo_name)
            continue
        scores[oligo_name] = float(v)
    return scores


@loss_registry.register(
    name="binder_rmsd",
    result_scope="object", unit="angstrom",
    description="PXDesignBench-style CA-only RMSD for binder_unbound_structure vs binder chain in reference_complex",
    required_params=["binder_unbound_structure", "reference_complex", "binder_chain"],
    supports_oligomer_specific=True,
)
def binder_rmsd(eval_result, binder_unbound_structure: str, reference_complex: str, binder_chain: str):
    binder_unbound = Path(binder_unbound_structure)
    ref = Path(reference_complex)
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        v = _pxdesign_binder_align_and_calculate_rmsd(binder_unbound, ref, chain_id=str(binder_chain))
        if v is None:
            logging.warning("binder_rmsd unavailable for %s: binder C-alpha atoms do not correspond to the reference chain", oligo_name)
            continue
        scores[oligo_name] = float(v)
    return scores


@loss_registry.register(
    name="binder_bound_unbound_binder_rmsd",
    result_scope="object", unit="angstrom",
    description="PXDesignBench-style CA-only RMSD for binder_unbound_structure vs binder chain in predicted complex",
    required_params=["binder_unbound_structure", "binder_chain"],
    supports_oligomer_specific=True,
)
def binder_bound_unbound_binder_rmsd(eval_result, binder_unbound_structure: str, binder_chain: str):
    binder_unbound = Path(binder_unbound_structure)
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        pred = Path(eval_result.artifacts.structures[oligo_name])
        v = _pxdesign_binder_align_and_calculate_rmsd(binder_unbound, pred, chain_id=str(binder_chain))
        if v is None:
            logging.warning("binder_bound_unbound_binder_rmsd unavailable for %s: binder C-alpha atoms do not correspond to the predicted chain", oligo_name)
            continue
        scores[oligo_name] = float(v)
    return scores


# ---------------------------------------------------------------------------
# BindCraft-aligned clash + interface residue identification
# ---------------------------------------------------------------------------


_THREE_TO_ONE_MAP: dict[str, str] = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}


@dataclass(frozen=True)
class _Atom:
    chain: str
    resseq: int
    insertion: str
    resname: str
    atom: str
    element: str
    coord: np.ndarray


def _iter_atoms(path: Path) -> list[_Atom]:
    st = _load_biopython_structure(path)
    atoms: list[_Atom] = []
    for model in st:
        for chain in model:
            for res in chain:
                resseq = int(res.id[1])
                resname = str(getattr(res, "resname", "") or "").upper()
                for atom in res.get_atoms():
                    element = str(getattr(atom, "element", "") or "").upper()
                    name = str(getattr(atom, "name", "") or "").strip()
                    coord = np.asarray(atom.coord, dtype=np.float64)
                    atoms.append(
                        _Atom(
                            chain=str(chain.id),
                            resseq=resseq,
                            insertion=res.id[2].strip(),
                            resname=resname,
                            atom=name,
                            element=element,
                            coord=coord,
                        )
                    )
        break
    return atoms


def _calculate_bindcraft_clash_score(
    structure_path: Path, *, threshold: float = 2.4, only_ca: bool = False, region=None,
) -> int:
    """
    BindCraft-aligned clash counting:
      - skip hydrogen atoms
      - exclude same-residue pairs
      - exclude sequential residues (|i-j|==1) within same chain
      - when only_ca=False: only count inter-chain clashes (skip same-chain pairs)
    """
    cKDTree = _require_ckdtree()
    atoms = _iter_atoms(structure_path)
    filtered: list[_Atom] = []
    coords: list[np.ndarray] = []
    for a in atoms:
        if a.element == "H":
            continue
        if only_ca and a.atom != "CA":
            continue
        if region is not None and (
            (a.resseq, a.insertion, a.resname) not in region.residues.get(a.chain, ())
            and AtomName(a.resseq, a.insertion, a.resname, a.atom) not in region.atoms.get(a.chain, ())
        ):
            continue
        filtered.append(a)
        coords.append(a.coord)

    if len(coords) < 2:
        return 0

    tree = cKDTree(np.stack(coords, axis=0))
    pairs = tree.query_pairs(threshold)

    valid = 0
    for i, j in pairs:
        ai = filtered[i]
        aj = filtered[j]

        if ai.chain == aj.chain and ai.resseq == aj.resseq:
            continue
        if ai.chain == aj.chain and abs(ai.resseq - aj.resseq) == 1:
            continue
        if (not only_ca) and ai.chain == aj.chain:
            continue
        valid += 1
    return int(valid)


def _bindcraft_hotspot_residues(
    structure_path: Path,
    *,
    binder_chain: str = "B",
    target_chain: str = "A",
    atom_distance_cutoff: float = 4.0,
) -> dict[int, str]:
    """
    BindCraft-aligned interface residue identification.

    Returns: {binder_resseq -> binder_aa_1letter} for binder residues with >=1 atom within cutoff
    of any target atom.
    """
    cKDTree = _require_ckdtree()
    atoms = _iter_atoms(structure_path)
    binder_atoms = [a for a in atoms if a.chain == str(binder_chain)]
    target_atoms = [a for a in atoms if a.chain == str(target_chain)]
    if not binder_atoms or not target_atoms:
        raise ValueError(
            f"Interface composition requires atoms in binder chain {binder_chain!r} "
            f"and target chain {target_chain!r}"
        )

    binder_coords = np.stack([a.coord for a in binder_atoms], axis=0)
    target_coords = np.stack([a.coord for a in target_atoms], axis=0)

    binder_tree = cKDTree(binder_coords)
    target_tree = cKDTree(target_coords)
    pairs = binder_tree.query_ball_tree(target_tree, atom_distance_cutoff)

    interacting: dict[int, str] = {}
    for binder_idx, close_indices in enumerate(pairs):
        if not close_indices:
            continue
        resname3 = binder_atoms[binder_idx].resname.upper()
        if resname3 not in _THREE_TO_ONE_MAP:
            continue
        interacting[int(binder_atoms[binder_idx].resseq)] = _THREE_TO_ONE_MAP[resname3]
    return interacting


@lru_cache(maxsize=256)
def _bindcraft_interface_aa_summary(
    structure_path_str: str,
    *,
    binder_chain: str,
    target_chain: str,
    atom_distance_cutoff: float = 4.0,
    selected_numbers: frozenset[int] | None = None,
) -> dict[str, float]:
    """
    BindCraft-aligned interface residue AA composition summary.

    Returns numeric fields used by filtering:
      - bindcraft_interface_nres
      - bindcraft_interface_hydrophobicity (0..100)
      - bindcraft_interface_aa_count_<AA> for AA in ACDEFGHIKLMNPQRSTVWY
    """
    structure_path = Path(structure_path_str)
    iface = _bindcraft_hotspot_residues(
        structure_path,
        binder_chain=binder_chain,
        target_chain=target_chain,
        atom_distance_cutoff=atom_distance_cutoff,
    )
    if selected_numbers is not None:
        iface = {number: aa for number, aa in iface.items() if number in selected_numbers}
    counts = {aa: 0 for aa in "ACDEFGHIKLMNPQRSTVWY"}
    for aa in iface.values():
        if aa in counts:
            counts[aa] += 1

    interface_nres = float(len(iface))
    hydrophobic = set("ACFILMPVWY")
    hydrophobic_count = float(sum(counts.get(aa, 0) for aa in hydrophobic))
    out: dict[str, float] = {
        "bindcraft_interface_nres": interface_nres,
    }
    if interface_nres > 0:
        out["bindcraft_interface_hydrophobicity"] = float(
            (hydrophobic_count / interface_nres) * 100.0
        )
    for aa, n in counts.items():
        out[f"bindcraft_interface_aa_count_{aa}"] = float(n)
    return out


@loss_registry.register(
    name="clash_pairs",
    result_scope="object", unit="count",
    optional_params=["selector"],
    description="BindCraft-aligned heavy-atom inter-chain clash count (<=2.4Å)",
    supports_oligomer_specific=True,
)
def clash_pairs(eval_result, selector=None):
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        path = Path(eval_result.artifacts.structures[oligo_name])
        region = None if selector is None else CoordinateSelection.from_evaluation(eval_result, oligo_name, selector)
        scores[oligo_name] = float(
            _calculate_bindcraft_clash_score(path, threshold=2.4, only_ca=False, region=region)
        )
    return scores


@loss_registry.register(
    name="clash_pairs_ca",
    result_scope="object", unit="count",
    optional_params=["selector"],
    description="BindCraft-aligned Cα clash count (<=2.5Å)",
    supports_oligomer_specific=True,
)
def clash_pairs_ca(eval_result, selector=None):
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        path = Path(eval_result.artifacts.structures[oligo_name])
        region = None if selector is None else CoordinateSelection.from_evaluation(eval_result, oligo_name, selector)
        scores[oligo_name] = float(
            _calculate_bindcraft_clash_score(path, threshold=2.5, only_ca=True, region=region)
        )
    return scores


# ---------------------------------------------------------------------------
# BindCraft-aligned RMSD metrics (PyRosetta/Bio.PDB; require reference inputs)
# ---------------------------------------------------------------------------


def _bindcraft_align_pdbs(
    *,
    reference_pdb: Path,
    align_pdb: Path,
    reference_chain_id: str,
    align_chain_id: str,
    pyrosetta_init: str,
) -> Path:
    _ensure_pyrosetta(pyrosetta_init)
    import pyrosetta as pr  # type: ignore
    from pyrosetta.rosetta.protocols.simple_moves import AlignChainMover  # type: ignore

    reference_pdb = _to_pdb_path(reference_pdb)
    align_pdb = _to_pdb_path(align_pdb)

    reference_pose = pr.pose_from_pdb(str(reference_pdb))
    align_pose = pr.pose_from_pdb(str(align_pdb))

    mover = AlignChainMover()
    mover.pose(reference_pose)

    reference_chain_id = str(reference_chain_id).split(",")[0]
    align_chain_id = str(align_chain_id).split(",")[0]

    reference_chain = pr.rosetta.core.pose.get_chain_id_from_chain(
        reference_chain_id, reference_pose
    )
    align_chain = pr.rosetta.core.pose.get_chain_id_from_chain(
        align_chain_id, align_pose
    )

    mover.source_chain(align_chain)
    mover.target_chain(reference_chain)
    mover.apply(align_pose)

    out = tempfile.NamedTemporaryFile("w+", suffix=".pdb", delete=False)
    out.close()
    align_pose.dump_pdb(out.name)
    return Path(out.name)


def _bindcraft_unaligned_rmsd(
    *,
    reference_pdb: Path,
    align_pdb: Path,
    reference_chain_id: str,
    align_chain_id: str,
    pyrosetta_init: str,
) -> float:
    _ensure_pyrosetta(pyrosetta_init)
    import pyrosetta as pr  # type: ignore
    from pyrosetta.rosetta.core.io import pose_from_pose  # type: ignore
    from pyrosetta.rosetta.core.select import get_residues_from_subset  # type: ignore
    from pyrosetta.rosetta.core.select.residue_selector import ChainSelector  # type: ignore
    from pyrosetta.rosetta.core.simple_metrics.metrics import RMSDMetric  # type: ignore

    reference_pdb = _to_pdb_path(reference_pdb)
    align_pdb = _to_pdb_path(align_pdb)

    reference_pose = pr.pose_from_pdb(str(reference_pdb))
    align_pose = pr.pose_from_pdb(str(align_pdb))

    reference_subset = ChainSelector(str(reference_chain_id)).apply(reference_pose)
    align_subset = ChainSelector(str(align_chain_id)).apply(align_pose)

    reference_indices = get_residues_from_subset(reference_subset)
    align_indices = get_residues_from_subset(align_subset)

    reference_chain_pose = pr.Pose()
    align_chain_pose = pr.Pose()
    pose_from_pose(reference_chain_pose, reference_pose, reference_indices)
    pose_from_pose(align_chain_pose, align_pose, align_indices)

    metric = RMSDMetric()
    metric.set_comparison_pose(reference_chain_pose)
    return float(round(float(metric.calculate(align_chain_pose)), 2))


def _bindcraft_target_pdb_rmsd(
    *,
    trajectory_pdb: Path,
    starting_pdb: Path,
    chain_ids_string: str,
) -> float:
    try:
        from Bio.PDB import Superimposer  # type: ignore
        from Bio.PDB.Polypeptide import is_aa  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("BindCraft target RMSD requires biopython (Bio.PDB).") from exc

    trajectory_pdb = _to_pdb_path(trajectory_pdb)
    starting_pdb = _to_pdb_path(starting_pdb)

    structure_trajectory = _load_biopython_structure(trajectory_pdb)
    structure_starting = _load_biopython_structure(starting_pdb)

    chain_trajectory = structure_trajectory[0]["A"]

    chain_ids = [c.strip() for c in str(chain_ids_string).split(",") if c.strip()]
    residues_starting = []
    for cid in chain_ids:
        chain = structure_starting[0][cid]
        for residue in chain:
            if is_aa(residue, standard=True):
                residues_starting.append(residue)

    residues_trajectory = [r for r in chain_trajectory if is_aa(r, standard=True)]

    min_length = min(len(residues_starting), len(residues_trajectory))
    residues_starting = residues_starting[:min_length]
    residues_trajectory = residues_trajectory[:min_length]

    atoms_starting = [r["CA"] for r in residues_starting if "CA" in r]
    atoms_trajectory = [r["CA"] for r in residues_trajectory if "CA" in r]

    sup = Superimposer()
    sup.set_atoms(atoms_starting, atoms_trajectory)
    return float(round(float(sup.rms), 2))


@loss_registry.register(
    name="bindcraft_hotspot_rmsd",
    result_scope="object", unit="angstrom",
    description="BindCraft-aligned hotspot RMSD (unaligned PyRosetta RMSDMetric on binder chain; requires bindcraft_trajectory_pdb)",
    required_params=["bindcraft_trajectory_pdb", "binder_chain"],
    optional_params=["pyrosetta_init"],
    supports_oligomer_specific=True,
)
def bindcraft_hotspot_rmsd(
    eval_result,
    bindcraft_trajectory_pdb: str,
    binder_chain: str,
    pyrosetta_init: str | None = None,
):
    traj = Path(bindcraft_trajectory_pdb)
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        pred = Path(eval_result.artifacts.structures[oligo_name])
        scores[oligo_name] = _bindcraft_unaligned_rmsd(
            reference_pdb=traj,
            align_pdb=pred,
            reference_chain_id=str(binder_chain),
            align_chain_id=str(binder_chain),
            pyrosetta_init=pyrosetta_init,
        )
    return scores


@loss_registry.register(
    name="bindcraft_binder_rmsd",
    result_scope="object", unit="angstrom",
    description="BindCraft-aligned binder RMSD (align binder-alone onto trajectory, then unaligned RMSD; requires bindcraft_trajectory_pdb + bindcraft_binder_alone_pdb)",
    required_params=["bindcraft_trajectory_pdb", "bindcraft_binder_alone_pdb", "binder_chain"],
    optional_params=["bindcraft_binder_alone_chain", "pyrosetta_init"],
    supports_oligomer_specific=True,
)
def bindcraft_binder_rmsd(
    eval_result,
    bindcraft_trajectory_pdb: str,
    bindcraft_binder_alone_pdb: str,
    binder_chain: str,
    bindcraft_binder_alone_chain: str = "A",
    pyrosetta_init: str | None = None,
):
    traj = Path(bindcraft_trajectory_pdb)
    binder_alone = Path(bindcraft_binder_alone_pdb)
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        aligned = _bindcraft_align_pdbs(
            reference_pdb=traj,
            align_pdb=binder_alone,
            reference_chain_id=str(binder_chain),
            align_chain_id=str(bindcraft_binder_alone_chain),
            pyrosetta_init=pyrosetta_init,
        )
        scores[oligo_name] = _bindcraft_unaligned_rmsd(
            reference_pdb=traj,
            align_pdb=aligned,
            reference_chain_id=str(binder_chain),
            align_chain_id=str(bindcraft_binder_alone_chain),
            pyrosetta_init=pyrosetta_init,
        )
    return scores


@loss_registry.register(
    name="bindcraft_target_rmsd",
    result_scope="object", unit="angstrom",
    description="BindCraft-aligned target RMSD (CA-only; requires bindcraft_starting_pdb + bindcraft_starting_target_chains)",
    required_params=["bindcraft_starting_pdb", "bindcraft_starting_target_chains"],
    supports_oligomer_specific=True,
)
def bindcraft_target_rmsd(
    eval_result,
    bindcraft_starting_pdb: str,
    bindcraft_starting_target_chains: str,
):
    start = Path(bindcraft_starting_pdb)
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        pred = Path(eval_result.artifacts.structures[oligo_name])
        scores[oligo_name] = _bindcraft_target_pdb_rmsd(
            trajectory_pdb=pred,
            starting_pdb=start,
            chain_ids_string=str(bindcraft_starting_target_chains),
        )
    return scores


# ---------------------------------------------------------------------------
# BindCraft-aligned DSSP loop% + pLDDT aggregation from B-factors
# ---------------------------------------------------------------------------


def _bindcraft_ss_metrics(
    structure_path: Path,
    *,
    binder_chain: str,
    target_chain: str,
    dssp_path: str = "mkdssp",
    atom_distance_cutoff: float = 4.0,
    region=None,
    require_confidence=True,
) -> dict[str, float]:
    if require_confidence:
        require_bfactor_measurement(structure_path)
    try:
        from Bio.PDB import DSSP  # type: ignore
        from Bio.PDB.Polypeptide import is_aa  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "BindCraft SS% losses require biopython (Bio.PDB) + DSSP (mkdssp)."
        ) from exc

    pdb_path = _to_pdb_path(structure_path)
    model = next(_load_biopython_structure(pdb_path).get_models())
    dssp = DSSP(model, str(pdb_path), dssp=dssp_path)

    chain = model[str(binder_chain)]
    interacting_residues = set(
        _bindcraft_hotspot_residues(
            structure_path,
            binder_chain=binder_chain,
            target_chain=target_chain,
            atom_distance_cutoff=atom_distance_cutoff,
        ).keys()
    )

    ss_counts = {"helix": 0, "sheet": 0, "loop": 0}
    ss_interface_counts = {"helix": 0, "sheet": 0, "loop": 0}
    plddts_interface: list[float] = []
    plddts_ss: list[float] = []

    for residue in chain:
        if not is_aa(residue, standard=True):
            continue
        if region is not None and not region.includes_residue(residue):
            continue
        residue_id = int(residue.id[1])
        if (str(binder_chain), residue_id) not in dssp:
            continue
        ss = dssp[(str(binder_chain), residue_id)][2]
        ss_type = "loop"
        if ss in ["H", "G", "I"]:
            ss_type = "helix"
        elif ss == "E":
            ss_type = "sheet"

        ss_counts[ss_type] += 1

        if require_confidence and ss_type != "loop":
            avg_plddt_ss = sum(atom.bfactor for atom in residue) / len(residue)
            plddts_ss.append(float(avg_plddt_ss))

        if residue_id in interacting_residues:
            ss_interface_counts[ss_type] += 1
            if require_confidence:
                avg_plddt_residue = sum(atom.bfactor for atom in residue) / len(residue)
                plddts_interface.append(float(avg_plddt_residue))

    total_residues = int(sum(ss_counts.values()))
    total_interface_residues = int(sum(ss_interface_counts.values()))
    if not total_residues:
        raise ValueError("BindCraft binder region has no native DSSP assignments")

    def _pct(total: int, helix: int, sheet: int) -> tuple[float, float, float]:
        helix_percentage = round((helix / total) * 100, 2) if total > 0 else 0
        sheet_percentage = round((sheet / total) * 100, 2) if total > 0 else 0
        loop_percentage = round(((total - helix - sheet) / total) * 100, 2) if total > 0 else 0
        return float(helix_percentage), float(sheet_percentage), float(loop_percentage)

    helix_pct, sheet_pct, loop_pct = _pct(
        total_residues, ss_counts["helix"], ss_counts["sheet"]
    )
    i_helix_pct, i_sheet_pct, i_loop_pct = _pct(
        total_interface_residues,
        ss_interface_counts["helix"],
        ss_interface_counts["sheet"],
    )

    metrics = {
        "bindcraft_binder_helix_pct": helix_pct,
        "bindcraft_binder_sheet_pct": sheet_pct,
        "bindcraft_binder_loop_pct": loop_pct,
    }
    if total_interface_residues:
        metrics.update(
            bindcraft_interface_helix_pct=i_helix_pct,
            bindcraft_interface_sheet_pct=i_sheet_pct,
            bindcraft_interface_loop_pct=i_loop_pct,
        )
    if require_confidence:
        if plddts_interface:
            metrics["bindcraft_interface_plddt_norm"] = float(round(sum(plddts_interface) / len(plddts_interface) / 100, 2))
        if plddts_ss:
            metrics["bindcraft_ss_plddt_norm"] = float(round(sum(plddts_ss) / len(plddts_ss) / 100, 2))
    return metrics


def _bindcraft_ss_field(
    eval_result, *, field: str, binder_chain: str, target_chain: str, selector=None,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        path = Path(eval_result.artifacts.structures[oligo_name])
        require_confidence = field in {"bindcraft_interface_plddt_norm", "bindcraft_ss_plddt_norm"}
        if require_confidence:
            require_bfactor_measurement(path, evaluation=eval_result, assembly=oligo_name)
        region = None
        if selector is not None:
            region = CoordinateSelection.from_evaluation(eval_result, oligo_name, selector)
            if region.polymer_residues().keys() != {binder_chain}:
                raise ValueError("BindCraft DSSP Selector must stay within its binder chain")
        vals = _bindcraft_ss_metrics(path, binder_chain=binder_chain, target_chain=target_chain, region=region,
                                     require_confidence=require_confidence)
        if field not in vals:
            logging.warning("%s unavailable for %s: no native DSSP/B-factor observations for the requested region", field, oligo_name)
            continue
        scores[oligo_name] = float(vals[field])
    return scores


@loss_registry.register(
    name="bindcraft_binder_loop_pct",
    result_scope="object", unit="percent",
    description="BindCraft-aligned binder loop% (DSSP; requires mkdssp)",
    required_params=["binder_chain", "target_chain"],
    optional_params=["selector"],
    supports_oligomer_specific=True,
)
def bindcraft_binder_loop_pct(eval_result, binder_chain: str, target_chain: str, selector=None):
    return _bindcraft_ss_field(eval_result, field="bindcraft_binder_loop_pct", binder_chain=binder_chain, target_chain=target_chain, selector=selector)


@loss_registry.register(
    name="bindcraft_interface_loop_pct",
    result_scope="object", unit="percent",
    description="BindCraft-aligned interface loop% (DSSP; requires mkdssp)",
    required_params=["binder_chain", "target_chain"],
    optional_params=["selector"],
    supports_oligomer_specific=True,
)
def bindcraft_interface_loop_pct(eval_result, binder_chain: str, target_chain: str, selector=None):
    return _bindcraft_ss_field(eval_result, field="bindcraft_interface_loop_pct", binder_chain=binder_chain, target_chain=target_chain, selector=selector)


@loss_registry.register(
    name="bindcraft_interface_plddt_norm",
    result_scope="object",
    description="BindCraft-aligned interface pLDDT normalized to [0,1] (from B-factors)",
    required_params=["binder_chain", "target_chain"],
    supports_oligomer_specific=True,
)
def bindcraft_interface_plddt_norm(eval_result, binder_chain: str, target_chain: str):
    return _bindcraft_ss_field(eval_result, field="bindcraft_interface_plddt_norm", binder_chain=binder_chain, target_chain=target_chain)


@loss_registry.register(
    name="bindcraft_ss_plddt_norm",
    result_scope="object",
    description="BindCraft-aligned non-loop pLDDT normalized to [0,1] (from B-factors)",
    required_params=["binder_chain", "target_chain"],
    supports_oligomer_specific=True,
)
def bindcraft_ss_plddt_norm(eval_result, binder_chain: str, target_chain: str):
    return _bindcraft_ss_field(eval_result, field="bindcraft_ss_plddt_norm", binder_chain=binder_chain, target_chain=target_chain)


# ---------------------------------------------------------------------------
# HalluDesign AF3 summary-style chain-pair aggregation (when available)
# ---------------------------------------------------------------------------


def _chain_pair_row_mean(
    eval_result,
    *,
    oligo_name: str,
    key: str,
    row: int = 0,
) -> float:
    chain_pair_scores = eval_result.overall.chain_pair_metrics or {}
    mats = (chain_pair_scores.get(oligo_name) or {}).get(key)
    if not mats:
        raise ValueError(f"No {key} observations for {oligo_name!r}")
    averaged = np.mean(np.stack(mats), axis=0)
    if averaged.ndim != 2 or averaged.shape[0] <= row:
        raise ValueError(f"Invalid {key} chain-pair matrix for {oligo_name!r}")
    vals = [float(x) for x in averaged[row, 1:].tolist()]
    if not vals:
        raise ValueError(f"No cross-chain {key} values for {oligo_name!r}")
    return float(sum(vals) / len(vals))


@loss_registry.register(
    name="halludesign_af3_iptm",
    result_scope="object",
    description="HalluDesign AF3 summary-style ipTM aggregation from chain_pair_iptm (row 0, cols 1..)",
    supports_oligomer_specific=True,
)
def halludesign_af3_iptm(eval_result):
    return {name: _chain_pair_row_mean(eval_result, oligo_name=name, key="chain_pair_iptm", row=0) for name in eval_result.names}


@loss_registry.register(
    name="halludesign_af3_ipae",
    result_scope="object",
    description="HalluDesign AF3 summary-style ipAE aggregation from chain_pair_pae_min (row 0, cols 1..)",
    supports_oligomer_specific=True,
)
def halludesign_af3_ipae(eval_result):
    return {name: _chain_pair_row_mean(eval_result, oligo_name=name, key="chain_pair_pae_min", row=0) for name in eval_result.names}


# ---------------------------------------------------------------------------
# Interface energy metrics (BindCraft-style PyRosetta InterfaceAnalyzerMover)
# ---------------------------------------------------------------------------



def _maybe_add_dalphaball(init_opts: str) -> str:
    from astrolabe.config.startup_dependencies import dalphaball_init_options

    return dalphaball_init_options(init_opts)


def _ensure_pyrosetta(
    init_opts: str | None = None,
) -> None:
    import pyrosetta  # type: ignore

    options = "-ignore_unrecognized_res -ignore_zero_occupancy -mute all" if init_opts is None else init_opts
    ensure_pyrosetta_initialized(
        pyrosetta, _maybe_add_dalphaball(options), explicit=init_opts is not None,
    )


def physical_interface_scores(
    structure_path: Path,
    *,
    chain_a: str,
    chain_b: str,
    init_opts: str | None = None,
) -> dict[str, float]:
    """
    Minimal InterfaceAnalyzer metrics for physical interface optimization.
    """
    _ensure_pyrosetta(init_opts)
    import pyrosetta  # type: ignore

    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover  # type: ignore

    pdb_path = _to_pdb_path(structure_path)
    pose = pyrosetta.pose_from_file(str(pdb_path))

    iam = InterfaceAnalyzerMover()
    iam.set_interface(f"{chain_a}_{chain_b}")
    iam.set_scorefunction(pyrosetta.create_score_function("ref2015"))
    iam.set_compute_interface_energy(True)
    iam.set_calc_dSASA(True)
    iam.set_compute_interface_sc(True)
    iam.set_pack_separated(True)
    iam.apply(pose)

    interface_data = iam.get_all_data()
    return {
        "interface_sc": float(interface_data.sc_value),
        "dG_separated": float(iam.get_interface_dG()),
        "dSASA_int": float(iam.get_interface_delta_sasa()),
    }


def _bindcraft_interface_scores(
    structure_path: Path,
    *,
    chain_a: str,
    chain_b: str,
    init_opts: str | None = None,
    field: str | None = None,
    regions=None,
) -> dict[str, float]:
    """
    Minimal subset of BindCraft `score_interface` outputs used for filtering.
    """
    _ensure_pyrosetta(init_opts)
    import pyrosetta  # type: ignore

    from pyrosetta.rosetta.core.select.residue_selector import ChainSelector  # type: ignore
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover  # type: ignore
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects  # type: ignore

    pdb_path = _to_pdb_path(structure_path)
    pose = pyrosetta.pose_from_file(str(pdb_path))
    selected = None if regions is None else [
        pose_residue_indices(pose, region.polymer_residues()) for region in regions
    ]
    if selected is not None and field in {"bindcraft_interface_dSASA", "bindcraft_interface_delta_unsat_hbonds"}:
        info = pose.pdb_info()
        full_pair = {index for index in range(1, pose.total_residue() + 1)
                     if info.chain(index) in {chain_a, chain_b}}
        if (selected[0] | selected[1]) == full_pair:
            # The legacy whole-interface readout may include contributions
            # from additional chains in the original analyzer pose.
            selected = None

    iam = InterfaceAnalyzerMover()
    iam.set_interface(f"{chain_a}_{chain_b}")
    scorefxn = pyrosetta.get_fa_scorefxn()
    iam.set_scorefunction(scorefxn)
    iam.set_compute_packstat(True)
    iam.set_compute_interface_energy(True)
    iam.set_calc_dSASA(True)
    iam.set_calc_hbond_sasaE(True)
    iam.set_compute_interface_sc(True)
    iam.set_pack_separated(True)
    iam.apply(pose)

    interfacescore = iam.get_all_data()
    interface_sc = float(interfacescore.sc_value)
    interface_interface_hbonds = float(interfacescore.interface_hbonds)
    interface_dG = float(iam.get_interface_dG())
    interface_dSASA = float(iam.get_interface_delta_sasa())
    if selected is not None and field == "bindcraft_interface_dSASA":
        native = iam.get_all_per_residue_data().dSASA
        if len(native) != pose.total_residue() or not math.isclose(
            sum(native), interface_dSASA, rel_tol=1e-8, abs_tol=1e-5,
        ):
            raise RuntimeError("Native per-residue dSASA does not sum to the full InterfaceAnalyzer dSASA")
        interface_dSASA = sum(native[index] for index in sorted(selected[0] | selected[1]))
    interface_nres_raw = interfacescore.interface_nres
    # PyRosetta exposes `interface_nres` as a vector1<unsigned long> with entries like:
    #   [total, chain1, chain2, ...]
    # Use the total count (index 1 in Rosetta's 1-based vector).
    try:
        interface_nres = float(interface_nres_raw[1])  # type: ignore[index]
    except (TypeError, IndexError):
        interface_nres = float(interface_nres_raw)  # type: ignore[arg-type]

    # Do not let an unrequested buried-unsat calculation fabricate a penalty
    # or prevent publication of another, independently available native field.
    interface_delta_unsat_hbonds = None
    if field in {None, "bindcraft_interface_delta_unsat_hbonds"}:
        buns_filter = XmlObjects.static_get_filter(
            '<BuriedUnsatHbonds report_all_heavy_atom_unsats="true" scorefxn="scorefxn" '
            'ignore_surface_res="false" use_ddG_style="true" dalphaball_sasa="1" probe_radius="1.1" '
            'burial_cutoff_apo="0.2" confidence="0" />'
        )
        if selected is not None:
            from astrolabe.losses.interaction import scoped_native_buns

            buns_filter = scoped_native_buns(buns_filter, selected[0] | selected[1])
        try:
            interface_delta_unsat_hbonds = float(buns_filter.report_sm(pose))
        except Exception as exc:
            raise RuntimeError(f"BindCraft buried-unsat calculation failed for {structure_path}") from exc

    chain_design = ChainSelector(chain_b)
    if selected is not None and field == "bindcraft_binder_score":
        chain_design = pyrosetta.rosetta.core.select.residue_selector.ResidueIndexSelector(
            ",".join(map(str, sorted(selected[1]))),
        )
    tem = pyrosetta.rosetta.core.simple_metrics.metrics.TotalEnergyMetric()
    tem.set_scorefunction(scorefxn)
    tem.set_residue_selector(chain_design)
    binder_score = float(tem.calculate(pose))

    # Surface hydrophobicity fraction on binder chain (BindCraft-style).
    binder_pose = {
        pose.pdb_info().chain(pose.conformation().chain_begin(i)): p
        for i, p in zip(range(1, pose.num_chains() + 1), pose.split_by_chain())
    }.get(str(chain_b))
    surface_hydrophobicity = float("nan")
    if binder_pose is not None:
        layer_sel = pyrosetta.rosetta.core.select.residue_selector.LayerSelector()
        layer_sel.set_layers(pick_core=False, pick_boundary=False, pick_surface=True)
        surface_res = layer_sel.apply(binder_pose)
        exp_apol_count = 0
        total_count = 0
        selected_binder = (
            pose_residue_indices(binder_pose, regions[1].polymer_residues())
            if regions is not None and field == "bindcraft_surface_hydrophobicity" else None
        )
        for i in range(1, len(surface_res) + 1):
            if selected_binder is not None and i not in selected_binder:
                continue
            if surface_res[i] is True:
                res = binder_pose.residue(i)
                if res.is_apolar() is True or res.name() in {"PHE", "TRP", "TYR"}:
                    exp_apol_count += 1
                total_count += 1
        surface_hydrophobicity = (
            exp_apol_count / total_count if total_count > 0 else float("nan")
        )

    results = {
        "bindcraft_interface_sc": float(round(interface_sc, 2)),
        "bindcraft_interface_dG": float(round(interface_dG, 2)),
        "bindcraft_interface_dSASA": float(round(interface_dSASA, 2)),
        "bindcraft_interface_nres": float(round(interface_nres, 2)),
        "bindcraft_interface_interface_hbonds": float(round(interface_interface_hbonds, 2)),
        "bindcraft_binder_score": float(round(binder_score, 2)),
    }
    if interface_delta_unsat_hbonds is not None:
        results["bindcraft_interface_delta_unsat_hbonds"] = float(round(interface_delta_unsat_hbonds, 2))
    if math.isfinite(surface_hydrophobicity):
        results["bindcraft_surface_hydrophobicity"] = float(round(surface_hydrophobicity, 4))
    return results


def _bindcraft_interface_field(
    eval_result, *, field: str, chain_a: str, chain_b: str, init_opts: str, left=None, right=None,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        scopes = None
        if (left is not None or right is not None) and field in {
            "bindcraft_interface_dSASA", "bindcraft_interface_delta_unsat_hbonds",
            "bindcraft_binder_score", "bindcraft_surface_hydrophobicity",
        }:
            if left is None or right is None:
                raise ValueError("BindCraft requires both left and right Selectors")
            if field in {"bindcraft_binder_score", "bindcraft_surface_hydrophobicity"}:
                whole_chain_selector(left)
            scopes = tuple(CoordinateSelection.from_evaluation(eval_result, oligo_name, spec) for spec in (left, right))
            if any(scope.polymer_residues().keys() != {chain}
                   for scope, chain in zip(scopes, (chain_a, chain_b), strict=True)):
                raise ValueError("BindCraft Selectors must stay within their configured chains")
        else:
            _require_interface_analyzer_chains(eval_result, oligo_name, chain_a, chain_b, left, right)
        path = Path(eval_result.artifacts.structures[oligo_name])
        vals = _bindcraft_interface_scores(
            path, chain_a=chain_a, chain_b=chain_b, init_opts=init_opts, field=field, regions=scopes,
        )
        if field not in vals:
            logging.warning("%s unavailable for %s: no native observations for the requested region", field, oligo_name)
            continue
        scores[oligo_name] = float(vals[field])
    return scores


def _require_interface_analyzer_chains(evaluation, name, chain_a, chain_b, left, right):
    if left is None and right is None:
        return
    if left is None or right is None:
        raise ValueError("InterfaceAnalyzer requires both left and right whole-chain Selectors")
    for spec, chain in ((left, chain_a), (right, chain_b)):
        whole_chain_selector(spec)
        selected = CoordinateSelection.from_evaluation(evaluation, name, spec)
        if selected.chains != {chain}:
            raise ValueError(f"InterfaceAnalyzer requires the complete configured chain {chain!r}")


@loss_registry.register(
    name="physical_interface_score",
    result_scope="object",
    description="Minimal physical interface score from InterfaceAnalyzerMover: normalized SC improvement minus normalized dG_separated increase.",
    required_params=["chain_a", "chain_b", "baseline_sc", "baseline_dg", "sc_scale", "dg_scale"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # InterfaceAnalyzerMover packs separated partners with the process-global
    # Rosetta RNG; concurrent aliases would share stochastic state.
    thread_safe=False,
)
def physical_interface_score(
    eval_result,
    chain_a: str,
    chain_b: str,
    baseline_sc: float,
    baseline_dg: float,
    sc_scale: float,
    dg_scale: float,
    pyrosetta_init: str | None = None,
    left=None,
    right=None,
) -> dict[str, float]:
    baseline_sc_f = float(baseline_sc)
    baseline_dg_f = float(baseline_dg)
    sc_scale_f = float(sc_scale)
    dg_scale_f = float(dg_scale)
    if sc_scale_f <= 0.0 or dg_scale_f <= 0.0:
        raise ValueError("physical_interface_score requires sc_scale > 0 and dg_scale > 0.")

    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        _require_interface_analyzer_chains(eval_result, oligo_name, chain_a, chain_b, left, right)
        path = Path(eval_result.artifacts.structures[oligo_name])
        vals = physical_interface_scores(
            path,
            chain_a=chain_a,
            chain_b=chain_b,
            init_opts=pyrosetta_init,
        )
        scores[oligo_name] = float(
            (vals["interface_sc"] - baseline_sc_f) / sc_scale_f
            - (vals["dG_separated"] - baseline_dg_f) / dg_scale_f
        )
    return scores


def _sap_score_single(
    structure_path: Path,
    *,
    included_protomers: str | None,
    oligo_name: str,
    init_opts: str | None = None,
) -> float:
    _ensure_pyrosetta(init_opts)
    import pyrosetta as pr  # type: ignore
    from pyrosetta.rosetta.core.io import pose_from_pose  # type: ignore

    pdb_path = _to_pdb_path(structure_path)
    pose = pr.pose_from_file(str(pdb_path))

    pose_to_score = pose
    include = [p.strip() for p in str(included_protomers or "").split(",") if p.strip()]
    if include:
        from astrolabe.utils.mmcif_ids import int_id_to_str_id

        selected_chains = [
            int_id_to_str_id(i + 1) for i, p in enumerate(str(oligo_name)) if p in include
        ]
        if selected_chains:
            if len(selected_chains) == 1:
                chain_id = selected_chains[0]
                chain_pose = {
                    pose.pdb_info().chain(pose.conformation().chain_begin(i)): p
                    for i, p in zip(range(1, pose.num_chains() + 1), pose.split_by_chain())
                }.get(str(chain_id))
                if chain_pose is not None:
                    pose_to_score = chain_pose
                else:
                    indices = pr.rosetta.utility.vector1_unsigned_long()
                    pdb_info = pose.pdb_info()
                    for i in range(1, pose.size() + 1):
                        if str(pdb_info.chain(i)) == str(chain_id):
                            indices.append(i)
                    if len(indices) > 0:
                        sub_pose = pr.Pose()
                        pose_from_pose(sub_pose, pose, indices)
                        pose_to_score = sub_pose
            else:
                indices = pr.rosetta.utility.vector1_unsigned_long()
                pdb_info = pose.pdb_info()
                sel = {str(c) for c in selected_chains}
                for i in range(1, pose.size() + 1):
                    if str(pdb_info.chain(i)) in sel:
                        indices.append(i)
                if len(indices) > 0:
                    sub_pose = pr.Pose()
                    pose_from_pose(sub_pose, pose, indices)
                    pose_to_score = sub_pose
        else:
            logging.warning(
                "sap_score: included_protomers=%r did not match oligomer %r; scoring full complex (%s).",
                included_protomers,
                oligo_name,
                structure_path,
            )

    # Prefer the core SapScoreMetric (matches RosettaScripts "SapScoreMetric").
    # API varies across PyRosetta builds, so try a couple import paths.
    metric = None
    try:
        from pyrosetta.rosetta.core.pack.guidance_scoreterms.sap import (  # type: ignore
            SapScoreMetric as _SapScoreMetric,
        )

        metric = _SapScoreMetric()
    except Exception:
        try:
            metric = pr.rosetta.core.simple_metrics.metrics.SapScoreMetric()  # type: ignore[attr-defined]
        except Exception:
            metric = None

    if metric is not None:
        return float(metric.calculate(pose_to_score))

    # Last-resort fallback: direct function call (not always available / signature may differ).
    try:
        from pyrosetta.rosetta.core.pack.guidance_scoreterms import sap as rosetta_sap  # type: ignore

        return float(rosetta_sap.calculate_sap(pose_to_score))
    except Exception as exc:
        raise RuntimeError(
            "PyRosetta does not expose SapScoreMetric/calculate_sap in this build."
        ) from exc


@loss_registry.register(
    name="sap_score",
    result_scope="object",
    description="Rosetta SAP score (SapScoreMetric). Set included_protomers to restrict to a subset of protomers; empty/None scores the full complex. Lower is better.",
    optional_params=["included_protomers", "pyrosetta_init"],
)
def sap_score(
    eval_result,
    included_protomers: str | None = None,
    pyrosetta_init: str | None = None,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        path = Path(eval_result.artifacts.structures[oligo_name])
        val = _sap_score_single(
            path,
            included_protomers=included_protomers,
            oligo_name=str(oligo_name),
            init_opts=pyrosetta_init,
        )
        scores[oligo_name] = float(round(val, 2))
    return scores


@loss_registry.register(
    name="bindcraft_interface_sc",
    result_scope="object",
    description="BindCraft-style interface shape complementarity (InterfaceAnalyzerMover sc_value)",
    required_params=["chain_a", "chain_b"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # InterfaceAnalyzerMover packs separated partners with the process-global
    # Rosetta RNG; concurrent aliases would share stochastic state.
    thread_safe=False,
)
def bindcraft_interface_sc(
    eval_result,
    chain_a: str,
    chain_b: str,
    pyrosetta_init: str | None = None,
    left=None, right=None,
):
    return _bindcraft_interface_field(eval_result, field="bindcraft_interface_sc", chain_a=chain_a, chain_b=chain_b, init_opts=pyrosetta_init, left=left, right=right)


@loss_registry.register(
    name="bindcraft_interface_dG",
    result_scope="object",
    description="BindCraft-style interface dG (InterfaceAnalyzerMover get_interface_dG)",
    required_params=["chain_a", "chain_b"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # InterfaceAnalyzerMover packs separated partners with the process-global
    # Rosetta RNG; concurrent aliases would share stochastic state.
    thread_safe=False,
)
def bindcraft_interface_dG(
    eval_result,
    chain_a: str,
    chain_b: str,
    pyrosetta_init: str | None = None,
    left=None, right=None,
):
    return _bindcraft_interface_field(eval_result, field="bindcraft_interface_dG", chain_a=chain_a, chain_b=chain_b, init_opts=pyrosetta_init, left=left, right=right)


@loss_registry.register(
    name="bindcraft_interface_dSASA",
    result_scope="object",
    description="BindCraft-style interface dSASA (InterfaceAnalyzerMover get_interface_delta_sasa)",
    required_params=["chain_a", "chain_b"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # InterfaceAnalyzerMover packs separated partners with the process-global
    # Rosetta RNG; concurrent aliases would share stochastic state.
    thread_safe=False,
)
def bindcraft_interface_dSASA(
    eval_result,
    chain_a: str,
    chain_b: str,
    pyrosetta_init: str | None = None,
    left=None, right=None,
):
    return _bindcraft_interface_field(eval_result, field="bindcraft_interface_dSASA", chain_a=chain_a, chain_b=chain_b, init_opts=pyrosetta_init, left=left, right=right)


@loss_registry.register(
    name="bindcraft_interface_nres",
    result_scope="object", unit="count",
    description="BindCraft-aligned interface residue count on binder chain (hotspot-residue definition)",
    required_params=["chain_a", "chain_b"],
    optional_params=["selector"],
    supports_oligomer_specific=True,
)
def bindcraft_interface_nres(eval_result, chain_a: str, chain_b: str, selector=None):
    return _bindcraft_interface_composition(eval_result, chain_a, chain_b, selector, "bindcraft_interface_nres")


def _bindcraft_interface_composition(evaluation, target_chain, binder_chain, selector, field):
    scores: dict[str, float] = {}
    for oligo_name in evaluation.names:
        path = Path(evaluation.artifacts.structures[oligo_name])
        selected_numbers = None
        if selector is not None:
            scope = CoordinateSelection.from_evaluation(evaluation, oligo_name, selector)
            selected = scope.polymer_residues()
            if selected.keys() != {binder_chain}:
                raise ValueError("BindCraft interface composition Selector must stay within its binder chain")
            chain = next(entry for entry in scope.context.model(oligo_name) if entry.name == binder_chain)
            selected_numbers = frozenset(number for number, _, _ in selected[binder_chain])
            if any(residue.seqid.num in selected_numbers and residue.seqid.icode.strip() for residue in chain):
                raise ValueError("BindCraft interface composition does not disambiguate author insertion codes")
        summary = _bindcraft_interface_aa_summary(
            str(path), binder_chain=str(binder_chain), target_chain=str(target_chain),
            selected_numbers=selected_numbers,
        )
        if field not in summary:
            logging.warning("%s unavailable for %s: no interface residues define the requested fraction", field, oligo_name)
            continue
        scores[oligo_name] = float(summary[field])
    return scores


@loss_registry.register(
    name="bindcraft_interface_interface_hbonds",
    result_scope="object",
    description="BindCraft-style interface hbonds (InterfaceAnalyzerMover interface_hbonds)",
    required_params=["chain_a", "chain_b"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # InterfaceAnalyzerMover packs separated partners with the process-global
    # Rosetta RNG; concurrent aliases would share stochastic state.
    thread_safe=False,
)
def bindcraft_interface_interface_hbonds(
    eval_result,
    chain_a: str,
    chain_b: str,
    pyrosetta_init: str | None = None,
    left=None, right=None,
):
    return _bindcraft_interface_field(eval_result, field="bindcraft_interface_interface_hbonds", chain_a=chain_a, chain_b=chain_b, init_opts=pyrosetta_init, left=left, right=right)


@loss_registry.register(
    name="bindcraft_interface_delta_unsat_hbonds",
    result_scope="object",
    description="BindCraft-style buried unsatisfied HBonds (RosettaScripts BuriedUnsatHbonds ddG-style)",
    required_params=["chain_a", "chain_b"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # InterfaceAnalyzerMover packs separated partners with the process-global
    # Rosetta RNG; concurrent aliases would share stochastic state.
    thread_safe=False,
)
def bindcraft_interface_delta_unsat_hbonds(
    eval_result,
    chain_a: str,
    chain_b: str,
    pyrosetta_init: str | None = None,
    left=None, right=None,
):
    return _bindcraft_interface_field(eval_result, field="bindcraft_interface_delta_unsat_hbonds", chain_a=chain_a, chain_b=chain_b, init_opts=pyrosetta_init, left=left, right=right)


@loss_registry.register(
    name="bindcraft_binder_score",
    result_scope="object",
    description="BindCraft-style binder chain energy score (TotalEnergyMetric)",
    required_params=["chain_a", "chain_b"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # The shared analyzer pose is packed with the process-global Rosetta RNG.
    thread_safe=False,
)
def bindcraft_binder_score(
    eval_result,
    chain_a: str,
    chain_b: str,
    pyrosetta_init: str | None = None,
    left=None, right=None,
):
    return _bindcraft_interface_field(eval_result, field="bindcraft_binder_score", chain_a=chain_a, chain_b=chain_b, init_opts=pyrosetta_init, left=left, right=right)


@loss_registry.register(
    name="bindcraft_surface_hydrophobicity",
    result_scope="object", unit="fraction",
    description="BindCraft-style binder surface hydrophobicity fraction (LayerSelector surface residues)",
    required_params=["chain_a", "chain_b"],
    optional_params=["pyrosetta_init", "left", "right"],
    supports_oligomer_specific=True,
    # The shared analyzer pose is packed with the process-global Rosetta RNG.
    thread_safe=False,
)
def bindcraft_surface_hydrophobicity(
    eval_result,
    chain_a: str,
    chain_b: str,
    pyrosetta_init: str | None = None,
    left=None, right=None,
):
    return _bindcraft_interface_field(eval_result, field="bindcraft_surface_hydrophobicity", chain_a=chain_a, chain_b=chain_b, init_opts=pyrosetta_init, left=left, right=right)


@loss_registry.register(
    name="bindcraft_interface_hydrophobicity",
    result_scope="object", unit="percent",
    description="BindCraft-aligned interface hydrophobicity (percent hydrophobic AA among hotspot residues)",
    required_params=["chain_a", "chain_b"],
    optional_params=["selector"],
    supports_oligomer_specific=True,
)
def bindcraft_interface_hydrophobicity(eval_result, chain_a: str, chain_b: str, selector=None):
    return _bindcraft_interface_composition(
        eval_result, chain_a, chain_b, selector, "bindcraft_interface_hydrophobicity",
    )


for _aa in "ACDEFGHIKLMNPQRSTVWY":

    @loss_registry.register(
        name=f"bindcraft_interface_aa_count_{_aa}",
        result_scope="object", unit="count",
        description=f"BindCraft-aligned interface AA count for {_aa} (hotspot residues)",
        required_params=["chain_a", "chain_b"],
        optional_params=["selector"],
        supports_oligomer_specific=True,
    )
    def _bindcraft_iface_aa_count(eval_result, chain_a: str, chain_b: str, _aa=_aa, *, selector=None):  # noqa: B023
        return _bindcraft_interface_composition(
            eval_result, chain_a, chain_b, selector, f"bindcraft_interface_aa_count_{_aa}",
        )


# ---------------------------------------------------------------------------
# PAE-derived iPAE metrics (Design-metrics convention: mean/min of cross-chain PAE)
# ---------------------------------------------------------------------------


def _stack_pae_matrices(value) -> list[np.ndarray]:
    if value is None:
        return []
    if isinstance(value, list):
        mats = value
    else:
        mats = [value]
    out = []
    for m in mats:
        try:
            arr = np.asarray(m, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Cross-chain PAE requires numeric matrix observations") from exc
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
            raise ValueError("Cross-chain PAE requires square matrix observations with at least two sites")
        out.append(arr)
    return out


def _chain_residue_indices(structure_path: Path, chain_id: str) -> np.ndarray:
    parsed = _load_cached_residue_structure(structure_path)
    pdb_idx = parsed.get("pdb_idx", [])
    idx = [i for i, (c, _r) in enumerate(pdb_idx) if str(c) == str(chain_id)]
    return np.asarray(idx, dtype=int)


def _ipae_from_pae_matrix(pae: np.ndarray, *, chain_a_idx: np.ndarray, chain_b_idx: np.ndarray) -> tuple[float, float]:
    if chain_a_idx.size == 0 or chain_b_idx.size == 0:
        raise ValueError("Cross-chain PAE requires residue observations for both requested chains")
    sub_ab = pae[np.ix_(chain_a_idx, chain_b_idx)]
    sub_ba = pae[np.ix_(chain_b_idx, chain_a_idx)]
    mean_val = float(np.mean([np.mean(sub_ab), np.mean(sub_ba)]))
    min_val = float(min(float(np.min(sub_ab)), float(np.min(sub_ba))))
    return mean_val, min_val


@loss_registry.register(
    name="ipae_mean",
    result_scope="object",
    description="Mean cross-chain PAE (AB+BA mean) from full PAE matrix",
    required_params=["chain_a", "chain_b"],
    supports_oligomer_specific=True,
)
def ipae_mean(eval_result, chain_a: str, chain_b: str):
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        mats = _stack_pae_matrices((eval_result.residue_pair.metrics.get("pae") or {}).get(oligo_name))
        if not mats:
            logging.warning("ipae_mean unavailable for %s: no full PAE matrix observations", oligo_name)
            continue
        path = Path(eval_result.artifacts.structures[oligo_name])
        a_idx = _chain_residue_indices(path, str(chain_a))
        b_idx = _chain_residue_indices(path, str(chain_b))
        vals = [_ipae_from_pae_matrix(m, chain_a_idx=a_idx, chain_b_idx=b_idx)[0] for m in mats]
        scores[oligo_name] = float(np.mean(vals))
    return scores


@loss_registry.register(
    name="interchain_pae_block_min",
    result_scope="object",
    description="Mean of per-sample AB/BA block minima for two physical chain IDs, without a contact cutoff",
    required_params=["chain_a", "chain_b"],
    supports_oligomer_specific=True,
)
def ipae_min(eval_result, chain_a: str, chain_b: str):
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        mats = _stack_pae_matrices((eval_result.residue_pair.metrics.get("pae") or {}).get(oligo_name))
        if not mats:
            logging.warning("interchain_pae_block_min unavailable for %s: no full PAE matrix observations", oligo_name)
            continue
        path = Path(eval_result.artifacts.structures[oligo_name])
        a_idx = _chain_residue_indices(path, str(chain_a))
        b_idx = _chain_residue_indices(path, str(chain_b))
        vals = [_ipae_from_pae_matrix(m, chain_a_idx=a_idx, chain_b_idx=b_idx)[1] for m in mats]
        scores[oligo_name] = float(np.mean(vals))
    return scores
