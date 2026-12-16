from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import io
import json
import logging
import math
import re
from dataclasses import dataclass, fields, replace
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import numpy as np
from Bio.PDB import MMCIFIO, MMCIFParser, PDBIO, PDBParser
from Bio.PDB.Chain import Chain as BioChain
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Model import Model as BioModel
from Bio.PDB.PDBExceptions import PDBConstructionException
from Bio.PDB.Residue import Residue as BioResidue
from Bio.PDB.Structure import Structure as BioStructure
from omegaconf import OmegaConf

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.evaluation_conditions import CoreFeature, CovalentBond, RF3ReplaceGroundTruthConformer
from astrolabe.core.folding_input import CoreInput, DnaChain, Input, Ligand, ProteinChain, RnaChain
from astrolabe.evaluators.async_io import get_default_writer, wait_for_path
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    Axis, CoreExecution, CoreInputField, EvaluatorContract, Metric, SampleKey,
    SamplePrediction, StatePrediction, UnsupportedCondition,
)
from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    StaticFileArtifactCache,
    file_stat_signature,
    preparation_reuse_enabled,
    sha256_bytes,
)
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.utils import shutdown_model_handles
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)
from astrolabe.evaluators.wrappers.rf3 import RF3RunnerRequest, RF3RunnerResponse
AMINO_ACID_1_TO_3 = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}
RF3_SMILES_RESNAME = "UNL"
PROTEIN_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
# AtomWorks' RF3 JSON assembly removes these crystallization aids/waters.
# Keep the adapter-side check independent of the daemon's vendor imports.
_RF3_FILTERED_CCD_IDS = frozenset({
    "ACT", "CD", "DMS", "DOD", "EDO", "EPE", "FMT", "GOL", "HOH",
    "IOD", "MES", "MPD", "PEG", "PG4", "PGE", "PO4", "SO4", "TRS",
})


def _get_current_step(runtime_config: dict[str, Any] | None = None) -> int:
    if runtime_config and hasattr(runtime_config, "get"):
        value = runtime_config.get("step")
        if value is not None:
            return int(value)
    try:
        return int(resolve_runtime_context().current_run_state.step or 0)
    except Exception:
        return 0


def _default_request_seed(input_obj: Input, runtime_config: dict[str, Any] | None = None) -> int | None:
    if runtime_config and hasattr(runtime_config, "get"):
        value = runtime_config.get("seed")
        if value is not None:
            return int(value)
    rng_seeds = list(getattr(input_obj, "rng_seeds", []) or [])
    if rng_seeds:
        return int(rng_seeds[0])
    return None


def _materialize_msa(
    *,
    chain_id: str,
    jobname: str,
    unpaired_msa: str | None,
    paired_msa: str | None,
    archive: Path | None = None,
    artifact_cache: StaticFileArtifactCache | None = None,
) -> str | None:
    msa_text = str(unpaired_msa or "").strip() or str(paired_msa or "").strip()
    if not msa_text:
        return None

    msa_dir = Path(resolve_runtime_context().runtime_resources.out_dir) / "sequences" / "rf3" / jobname if archive is None else archive
    msa_path = msa_dir / f"{chain_id}.a3m"
    payload_text = msa_text + ("\n" if not msa_text.endswith("\n") else "")
    if artifact_cache is not None:
        artifact_cache.stage_text(msa_path, payload_text)
    else:
        msa_dir.mkdir(parents=True, exist_ok=True)
        msa_path.write_text(payload_text, encoding="utf-8")
    return str(msa_path)


def _ligand_residue_name(chain: Ligand) -> str:
    if chain.ccd_ids:
        if len(chain.ccd_ids) != 1:
            raise ValueError(
                f"RF3 evaluator supports one CCD code per ligand chain, got {list(chain.ccd_ids)!r} for {chain.id!r}."
            )
        return str(chain.ccd_ids[0])
    if chain.smiles:
        return RF3_SMILES_RESNAME
    raise ValueError(f"Ligand chain {chain.id!r} requires either `smiles` or `ccd_ids`.")


def _rf3_ligand_residue_name(
    chain: Ligand,
    *,
    fixed_ligands: dict[str, Any] | None = None,
) -> str:
    ligand_cfg = _fixed_ligand_cfg_for_chain(chain, fixed_ligands=fixed_ligands or {})
    if ligand_cfg:
        ccd_id = str(ligand_cfg.get("ccd_id") or "").strip()
        if ccd_id:
            return ccd_id
    return _ligand_residue_name(chain)


def _rf3_output_ligand_residue_name(
    chain: Ligand,
    *,
    fixed_ligands: dict[str, Any] | None = None,
) -> str:
    ligand_cfg = _fixed_ligand_cfg_for_chain(chain, fixed_ligands=fixed_ligands or {})
    if ligand_cfg:
        output_resname = str(ligand_cfg.get("output_resname") or "").strip()
        if output_resname:
            return output_resname
    return _rf3_ligand_residue_name(chain, fixed_ligands=fixed_ligands)


def _normalize_rf3_conf_container(rf3_conf: Any) -> dict[str, Any]:
    if rf3_conf is None:
        return {}
    if isinstance(rf3_conf, dict):
        container = dict(rf3_conf)
    else:
        container = OmegaConf.to_container(rf3_conf, resolve=True)
    if not isinstance(container, dict):
        return {}
    return dict(container)


def _structure_parser(structure_path: Path):
    name = structure_path.name.lower()
    return MMCIFParser(QUIET=True) if any(ext in name for ext in (".cif", ".mmcif")) else PDBParser(QUIET=True)


def _format_pdb_atom_line(
    *,
    serial: int,
    record_name: str,
    atom_name: str,
    altloc: str,
    resname: str,
    chain_id: str,
    resseq: int,
    icode: str,
    x: float,
    y: float,
    z: float,
    occupancy: float,
    bfactor: float,
    element: str,
) -> str:
    return (
        f"{record_name:<6}{serial:5d} {atom_name[:4]:<4}{altloc[:1]:1}"
        f"{resname[:3]:>3} {chain_id[:1]:1}{resseq:4d}{icode[:1]:1}   "
        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}"
        f"{float(occupancy):6.2f}{float(bfactor):6.2f}          "
        f"{element[:2]:>2}"
    )


@dataclass(frozen=True, slots=True)
class _TemplateAtom:
    name: str
    element: str
    altloc: str
    coordinates: tuple[float, float, float]
    occupancy: float
    bfactor: float


@lru_cache(maxsize=8)
def _protein_residues_from_template_mmcif(mmcif_text: str):
    """Cache immutable source atoms by full template text, never by candidate length."""
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("rf3_protein_template", io.StringIO(mmcif_text))
    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError("Protein template mmCIF does not contain any models.")
    chain = next(model.get_chains(), None)
    if chain is None:
        raise ValueError("Protein template mmCIF does not contain any chains.")
    residues = []
    for residue in chain.get_residues():
        hetflag, _resseq, _icode = residue.get_id()
        if str(hetflag).strip():
            continue
        atoms = []
        for atom in residue.get_atoms():
            name = str(atom.get_name()).strip()
            element = str(getattr(atom, "element", "") or "").strip().upper()
            if element == "H" or name.upper().startswith("H"):
                continue
            x, y, z = atom.get_coord()
            atoms.append(_TemplateAtom(
                name, element or name[:1], str(atom.get_altloc() or " ").replace(".", " "),
                (float(x), float(y), float(z)),
                float(atom.get_occupancy() or 1.0), float(atom.get_bfactor() or 0.0),
            ))
        residues.append((str(residue.get_resname()).strip().upper(), tuple(atoms)))
    if not residues:
        raise ValueError("Protein template mmCIF does not contain protein residues.")
    return tuple(residues)


def _select_protein_template(chain: ProteinChain):
    templates = list(getattr(chain, "templates", None) or [])
    for template in templates:
        mmcif_text = getattr(template, "mmcif", None)
        if isinstance(mmcif_text, str) and mmcif_text.strip():
            return template
    return None


def _render_protein_template_pdb_text(
    *,
    chain_id: str,
    sequence: str,
    mmcif_text: str,
) -> str:
    residues = _protein_residues_from_template_mmcif(mmcif_text)
    if len(residues) != len(sequence):
        raise ValueError(
            f"RF3 protein template for chain {chain_id!r} has {len(residues)} residues, "
            f"but the designed sequence has {len(sequence)} residues. "
            "RF3 structure-start currently requires a full-chain template."
        )

    lines: list[str] = []
    serial = 1
    for resseq, ((source_resname, atoms), target_aa) in enumerate(
        zip(residues, sequence, strict=True), start=1
    ):
        target_resname = AMINO_ACID_1_TO_3.get(target_aa)
        if target_resname is None:
            raise ValueError(
                f"Cannot materialize RF3 protein template for chain {chain_id!r}: "
                f"unsupported residue {target_aa!r} at position {resseq}."
            )
        keep_atoms = None
        if source_resname != target_resname:
            keep_atoms = set(PROTEIN_BACKBONE_ATOMS)
            if target_resname != "GLY":
                keep_atoms.add("CB")
        for atom in atoms:
            if keep_atoms is not None and atom.name not in keep_atoms:
                continue
            x, y, z = atom.coordinates
            lines.append(
                _format_pdb_atom_line(
                    serial=serial,
                    record_name="ATOM",
                    atom_name=atom.name,
                    altloc=atom.altloc,
                    resname=target_resname,
                    chain_id=chain_id,
                    resseq=resseq,
                    icode="",
                    x=x,
                    y=y,
                    z=z,
                    occupancy=atom.occupancy,
                    bfactor=atom.bfactor,
                    element=atom.element,
                )
            )
            serial += 1
    lines.append(f"TER   {serial:5d}")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _materialize_protein_template_component(
    *,
    chain: ProteinChain,
    jobname: str,
    output_dir: Path,
    msa_path: str | None,
    artifact_cache: StaticFileArtifactCache | None = None,
    template_text_cache: PreparationCache | None = None,
) -> dict[str, Any] | None:
    template = _select_protein_template(chain)
    if template is None:
        return None

    sequence = str(chain.sequence).strip().upper()
    if not sequence:
        raise ValueError(f"Protein chain {chain.id!r} has an empty sequence.")
    mmcif_text = str(template.mmcif)
    chain_id = str(chain.id)

    if template_text_cache is not None and preparation_reuse_enabled():
        cache_key = (sha256_bytes(mmcif_text.encode("utf-8")), chain_id, sequence)
        pdb_text = template_text_cache.get_or_compute(
            cache_key,
            lambda: _render_protein_template_pdb_text(
                chain_id=chain_id,
                sequence=sequence,
                mmcif_text=mmcif_text,
            ),
        )
    else:
        pdb_text = _render_protein_template_pdb_text(
            chain_id=chain_id,
            sequence=sequence,
            mmcif_text=mmcif_text,
        )

    template_path = output_dir / f"{jobname}__{chain.id}_protein_template.pdb"
    if artifact_cache is not None:
        artifact_cache.stage_text(template_path, pdb_text)
    else:
        template_path.parent.mkdir(parents=True, exist_ok=True)
        template_path.write_text(pdb_text, encoding="utf-8")

    component: dict[str, Any] = {"path": str(template_path)}
    if msa_path:
        component["msa_paths"] = {chain_id: msa_path}
    return component


def _extract_ligand_residue_cif_text(
    *,
    structure_path: Path,
    residue_chain_id: str,
    residue_resname: str,
    residue_resseq: int,
    residue_icode: str,
    output_chain_id: str,
    output_resname: str,
    output_resseq: int,
    output_icode: str,
) -> str:
    parser = _structure_parser(structure_path)
    handle = None
    try:
        if structure_path.name.lower().endswith(".gz"):
            handle = gzip.open(structure_path, "rt", encoding="utf-8", errors="replace")
            structure = parser.get_structure("rf3_ligand", handle)
        else:
            structure = parser.get_structure("rf3_ligand", str(structure_path))
    finally:
        if handle is not None:
            handle.close()

    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError(f"No models found in ligand source structure: {structure_path}")

    match_residue = None
    for chain in model.get_chains():
        if str(chain.id).strip() != residue_chain_id:
            continue
        for residue in chain.get_residues():
            _hetflag, resseq, icode = residue.get_id()
            if int(resseq) != int(residue_resseq):
                continue
            if str(icode or "").strip() != str(residue_icode or "").strip():
                continue
            if str(residue.get_resname()).strip() != residue_resname:
                continue
            match_residue = copy.deepcopy(residue)
            break
        if match_residue is not None:
            break
    if match_residue is None:
        raise ValueError(
            f"Ligand residue {residue_chain_id}:{residue_resname}:{residue_resseq}"
            f"{':' + residue_icode if residue_icode else ''} not found in {structure_path}"
        )

    return _render_residue_to_cif_text(
        residue=match_residue,
        output_chain_id=output_chain_id,
        output_resname=output_resname,
        output_resseq=output_resseq,
        output_icode=output_icode,
    )


def _extract_ligand_residue_to_cif(
    *,
    structure_path: Path,
    residue_chain_id: str,
    residue_resname: str,
    residue_resseq: int,
    residue_icode: str,
    output_chain_id: str,
    output_resname: str,
    output_resseq: int,
    output_icode: str,
    output_path: Path,
    artifact_cache: StaticFileArtifactCache | None = None,
    conformer_cif_cache: PreparationCache | None = None,
) -> Path:
    stat_sig = file_stat_signature(structure_path) if conformer_cif_cache is not None else None
    if conformer_cif_cache is not None and stat_sig is not None and preparation_reuse_enabled():
        cache_key = (
            "structure_residue",
            str(structure_path.resolve(strict=False)),
            stat_sig,
            residue_chain_id,
            residue_resname,
            int(residue_resseq),
            str(residue_icode or "").strip(),
            output_chain_id,
            output_resname,
            int(output_resseq),
            str(output_icode or "").strip(),
        )
        cif_text = conformer_cif_cache.get_or_compute(
            cache_key,
            lambda: _extract_ligand_residue_cif_text(
                structure_path=structure_path,
                residue_chain_id=residue_chain_id,
                residue_resname=residue_resname,
                residue_resseq=residue_resseq,
                residue_icode=residue_icode,
                output_chain_id=output_chain_id,
                output_resname=output_resname,
                output_resseq=output_resseq,
                output_icode=output_icode,
            ),
        )
    else:
        cif_text = _extract_ligand_residue_cif_text(
            structure_path=structure_path,
            residue_chain_id=residue_chain_id,
            residue_resname=residue_resname,
            residue_resseq=residue_resseq,
            residue_icode=residue_icode,
            output_chain_id=output_chain_id,
            output_resname=output_resname,
            output_resseq=output_resseq,
            output_icode=output_icode,
        )

    if artifact_cache is not None:
        artifact_cache.stage_text(output_path, cif_text)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(cif_text, encoding="utf-8")
    return output_path


def _residue_geometry_fingerprint(residue) -> tuple[Any, ...]:
    hetflag = residue.get_id()[0] if hasattr(residue, "get_id") else ""
    return (
        str(hetflag),
        tuple(
            (
                str(atom.get_name()).strip(),
                str(getattr(atom, "element", "") or "").strip().upper(),
                str(atom.get_altloc() or "") if hasattr(atom, "get_altloc") else "",
                tuple(float(v) for v in atom.get_coord()),
                float(atom.get_occupancy() if atom.get_occupancy() is not None else 1.0),
                float(atom.get_bfactor() if atom.get_bfactor() is not None else 0.0),
            )
            for atom in residue.get_atoms()
        ),
    )


def _render_residue_to_cif_text(
    *,
    residue,
    output_chain_id: str,
    output_resname: str,
    output_resseq: int,
    output_icode: str,
) -> str:
    out_struct = BioStructure("ligand")
    out_model = BioModel(0)
    out_chain = BioChain(output_chain_id)
    out_chain.add(copy.deepcopy(residue))
    out_model.add(out_chain)
    out_struct.add(out_model)

    buffer = io.StringIO()
    io_out = MMCIFIO()
    io_out.set_structure(out_struct)
    io_out.save(buffer)
    return _rewrite_atom_site_identity_text(
        buffer.getvalue(),
        chain_id=output_chain_id,
        resname=output_resname,
        resseq=output_resseq,
        icode=output_icode,
    )


def _write_residue_to_cif(
    *,
    residue,
    output_chain_id: str,
    output_resname: str,
    output_resseq: int,
    output_icode: str,
    output_path: Path,
    artifact_cache: StaticFileArtifactCache | None = None,
    conformer_cif_cache: PreparationCache | None = None,
) -> Path:
    if conformer_cif_cache is not None and preparation_reuse_enabled():
        cache_key = (
            "residue_cif",
            output_chain_id,
            output_resname,
            int(output_resseq),
            str(output_icode or ""),
            _residue_geometry_fingerprint(residue),
        )
        cif_text = conformer_cif_cache.get_or_compute(
            cache_key,
            lambda: _render_residue_to_cif_text(
                residue=residue,
                output_chain_id=output_chain_id,
                output_resname=output_resname,
                output_resseq=output_resseq,
                output_icode=output_icode,
            ),
        )
    else:
        cif_text = _render_residue_to_cif_text(
            residue=residue,
            output_chain_id=output_chain_id,
            output_resname=output_resname,
            output_resseq=output_resseq,
            output_icode=output_icode,
        )

    if artifact_cache is not None:
        artifact_cache.stage_text(output_path, cif_text)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(cif_text, encoding="utf-8")
    return output_path


def _matching_residue(
    *,
    structure_path: Path,
    residue_chain_id: str,
    residue_resname: str,
    residue_resseq: int,
    residue_icode: str,
):
    parser = _structure_parser(structure_path)
    handle = None
    try:
        if structure_path.name.lower().endswith(".gz"):
            handle = gzip.open(structure_path, "rt", encoding="utf-8", errors="replace")
            structure = parser.get_structure("rf3_ligand", handle)
        else:
            structure = parser.get_structure("rf3_ligand", str(structure_path))
    finally:
        if handle is not None:
            handle.close()

    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError(f"No models found in ligand source structure: {structure_path}")

    for chain in model.get_chains():
        if str(chain.id).strip() != residue_chain_id:
            continue
        for residue in chain.get_residues():
            _hetflag, resseq, icode = residue.get_id()
            if int(resseq) != int(residue_resseq):
                continue
            if str(icode or "").strip() != str(residue_icode or "").strip():
                continue
            if str(residue.get_resname()).strip() != residue_resname:
                continue
            return residue
    return None


def _count_heavy_atoms_in_residue(residue) -> int:
    return sum(1 for atom in residue.get_atoms() if str(atom.element or "").strip().upper() != "H")


def _heavy_atom_names_in_residue(residue) -> list[str]:
    return [
        str(atom.get_name()).strip()
        for atom in residue.get_atoms()
        if str(atom.element or "").strip().upper() != "H"
    ]


def _extract_single_matching_residue(
    *,
    structure_path: Path,
    residue_resname: str,
):
    parser = _structure_parser(structure_path)
    handle = None
    try:
        if structure_path.name.lower().endswith(".gz"):
            handle = gzip.open(structure_path, "rt", encoding="utf-8", errors="replace")
            structure = parser.get_structure("rf3_ligand", handle)
        else:
            structure = parser.get_structure("rf3_ligand", str(structure_path))
    finally:
        if handle is not None:
            handle.close()

    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError(f"No models found in ligand source structure: {structure_path}")

    matches = []
    for chain in model.get_chains():
        for residue in chain.get_residues():
            if str(residue.get_resname()).strip() != residue_resname:
                continue
            matches.append(residue)
    if not matches:
        raise ValueError(f"Residue {residue_resname!r} not found in {structure_path}")
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {residue_resname!r} residue in {structure_path}, found {len(matches)} matches."
        )
    return matches[0]


def _generated_standalone_conformer_path(ligand_name: str) -> Path | None:
    out_dir = resolve_runtime_context().runtime_resources.out_dir
    if out_dir in (None, ""):
        return None
    raw_model_results_dir = Path(out_dir).expanduser() / "raw_model_results"
    candidates = [
        raw_model_results_dir / f"{ligand_name}_0001.pdb",
        raw_model_results_dir / f"{ligand_name}_0001.cif",
        raw_model_results_dir / f"{ligand_name}_0001.mmcif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def _chemical_component_atom_names_from_cif(
    structure_path: Path,
    *,
    component_id: str,
) -> list[str] | None:
    suffixes = [suffix.lower() for suffix in structure_path.suffixes]
    if ".cif" not in suffixes and ".mmcif" not in suffixes:
        return None

    cif = MMCIF2Dict(str(structure_path))
    chem_comp_id = cif.get("_chem_comp.id")
    if isinstance(chem_comp_id, (list, tuple)):
        chem_comp_id = chem_comp_id[0] if chem_comp_id else ""
    chem_comp_id = str(chem_comp_id or "").strip()
    if chem_comp_id and chem_comp_id != component_id:
        raise ValueError(
            f"RF3 ligand component override {structure_path} has _chem_comp.id={chem_comp_id!r}, "
            f"but fixed_ligands expects {component_id!r}."
        )
    atom_ids = cif.get("_chem_comp_atom.atom_id")
    if atom_ids is None:
        return None
    if isinstance(atom_ids, str):
        atom_ids = [atom_ids]
    else:
        atom_ids = list(atom_ids)

    comp_ids = cif.get("_chem_comp_atom.comp_id")
    if isinstance(comp_ids, str):
        comp_ids = [comp_ids]
    elif comp_ids is not None:
        comp_ids = list(comp_ids)
    else:
        comp_ids = [component_id] * len(atom_ids)

    type_symbols = cif.get("_chem_comp_atom.type_symbol")
    if isinstance(type_symbols, str):
        type_symbols = [type_symbols]
    elif type_symbols is not None:
        type_symbols = list(type_symbols)
    else:
        type_symbols = [""] * len(atom_ids)

    names: list[str] = []
    for idx, atom_id in enumerate(atom_ids):
        comp_id = str(comp_ids[idx] if idx < len(comp_ids) else component_id).strip()
        if comp_id and comp_id != component_id:
            continue
        atom_name = str(atom_id).strip()
        if not atom_name:
            continue
        type_symbol = str(type_symbols[idx] if idx < len(type_symbols) else "").strip().upper()
        if type_symbol == "H" or atom_name.upper().startswith("H"):
            continue
        names.append(atom_name)
    if not names:
        raise ValueError(
            f"RF3 ligand component override {structure_path} contains no heavy atoms for {component_id!r}."
        )
    return names


def _allowed_atom_names_for_fixed_ligand(
    *,
    chain: Ligand,
    fixed_ligands: dict[str, Any],
) -> list[str] | None:
    ligand_name = _rf3_ligand_residue_name(chain, fixed_ligands=fixed_ligands)
    ligand_cfg = _fixed_ligand_cfg_for_chain(chain, fixed_ligands=fixed_ligands)
    if not ligand_cfg:
        return None

    residue_cfg = dict(ligand_cfg.get("residue") or {})
    residue_chain_id = str(residue_cfg.get("chain_id") or chain.id).strip()
    residue_resname = str(residue_cfg.get("resname") or ligand_name).strip()
    residue_resseq = int(residue_cfg.get("resseq") or 1)
    residue_icode = str(residue_cfg.get("icode") or "").strip()
    source = str(ligand_cfg.get("source") or "").strip()

    if source == "structure_residue":
        structure_path = Path(str(ligand_cfg.get("structure_path") or "")).expanduser().resolve()
        residue = _matching_residue(
            structure_path=structure_path,
            residue_chain_id=residue_chain_id,
            residue_resname=residue_resname,
            residue_resseq=residue_resseq,
            residue_icode=residue_icode,
        )
        if residue is None:
            raise ValueError(
                f"Ligand residue {residue_chain_id}:{residue_resname}:{residue_resseq}"
                f"{':' + residue_icode if residue_icode else ''} not found in {structure_path}"
            )
        return _heavy_atom_names_in_residue(residue)

    if source == "override":
        override_path = Path(str(ligand_cfg.get("path") or "")).expanduser().resolve()
        atom_names = _chemical_component_atom_names_from_cif(
            override_path,
            component_id=ligand_name,
        )
        if atom_names is not None:
            return atom_names
        residue = _extract_single_matching_residue(
            structure_path=override_path,
            residue_resname=ligand_name,
        )
        return _heavy_atom_names_in_residue(residue)

    return None


def _trim_structure_residue_to_atom_names(
    *,
    structure_path: Path,
    chain_id: str,
    resname: str,
    allowed_atom_names: list[str],
) -> None:
    allowed = {str(name).strip() for name in allowed_atom_names}
    parser = _structure_parser(structure_path)
    handle = None
    try:
        if structure_path.name.lower().endswith(".gz"):
            handle = gzip.open(structure_path, "rt", encoding="utf-8", errors="replace")
            structure = parser.get_structure("rf3_model", handle)
        else:
            structure = parser.get_structure("rf3_model", str(structure_path))
    finally:
        if handle is not None:
            handle.close()

    matched_residue = False
    for model in structure:
        for chain in model:
            if str(chain.id).strip() != chain_id:
                continue
            for residue in chain:
                if str(residue.get_resname()).strip() != resname:
                    continue
                matched_residue = True
                for atom in list(residue.get_atoms()):
                    atom_name = str(atom.get_name()).strip()
                    if atom_name not in allowed:
                        residue.detach_child(atom.id)
    if not matched_residue:
        raise ValueError(f"Residue {chain_id}/{resname} not found in predicted structure {structure_path}")

    if structure_path.suffix.lower() == ".cif":
        io_writer = MMCIFIO()
    else:
        io_writer = PDBIO()
    io_writer.set_structure(structure)
    io_writer.save(str(structure_path))


def _rename_structure_residue(
    *,
    structure_path: Path,
    chain_id: str,
    source_resname: str,
    target_resname: str,
) -> None:
    if source_resname == target_resname:
        return
    parser = _structure_parser(structure_path)
    handle = None
    try:
        if structure_path.name.lower().endswith(".gz"):
            handle = gzip.open(structure_path, "rt", encoding="utf-8", errors="replace")
            structure = parser.get_structure("rf3_model", handle)
        else:
            structure = parser.get_structure("rf3_model", str(structure_path))
    finally:
        if handle is not None:
            handle.close()

    matched_residue = False
    for model in structure:
        for chain in model:
            if str(chain.id).strip() != chain_id:
                continue
            for residue in chain:
                if str(residue.get_resname()).strip() != source_resname:
                    continue
                matched_residue = True
                residue.resname = target_resname
    if not matched_residue:
        raise ValueError(
            f"Residue {chain_id}/{source_resname} not found in predicted structure {structure_path}"
        )

    io_writer = MMCIFIO() if structure_path.suffix.lower() == ".cif" else PDBIO()
    io_writer.set_structure(structure)
    io_writer.save(str(structure_path))


def _rewrite_atom_site_identity_text(
    cif_text: str,
    *,
    chain_id: str,
    resname: str,
    resseq: int,
    icode: str,
) -> str:
    lines = cif_text.splitlines()
    header_lines: list[str] = []
    in_atom_site_loop = False
    data_started = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "loop_":
            in_atom_site_loop = False
            data_started = False
            header_lines = []
            continue
        if stripped.startswith("_atom_site."):
            in_atom_site_loop = True
            header_lines.append(stripped)
            continue
        if not in_atom_site_loop:
            continue
        if stripped.startswith(("ATOM", "HETATM")):
            data_started = True
            tokens = line.split()
            index_by_header = {
                header: header_lines.index(header)
                for header in header_lines
                if header in header_lines
            }
            replacements = {
                "_atom_site.label_comp_id": resname,
                "_atom_site.label_asym_id": chain_id,
                "_atom_site.label_seq_id": str(int(resseq)),
                "_atom_site.pdbx_PDB_ins_code": str(icode or "."),
                "_atom_site.auth_seq_id": str(int(resseq)),
                "_atom_site.auth_asym_id": chain_id,
            }
            for header, value in replacements.items():
                token_idx = index_by_header.get(header)
                if token_idx is not None and token_idx < len(tokens):
                    tokens[token_idx] = value
            lines[idx] = " ".join(tokens)
        elif data_started:
            break
    return "\n".join(lines) + "\n"


def _rewrite_atom_site_identity(
    cif_path: Path,
    *,
    chain_id: str,
    resname: str,
    resseq: int,
    icode: str,
) -> None:
    rewritten = _rewrite_atom_site_identity_text(
        cif_path.read_text(encoding="utf-8"),
        chain_id=chain_id,
        resname=resname,
        resseq=resseq,
        icode=icode,
    )
    cif_path.write_text(rewritten, encoding="utf-8")


def _fixed_ligand_cfg_for_chain(
    chain: Ligand,
    *,
    fixed_ligands: dict[str, Any],
) -> dict[str, Any] | None:
    cfg = fixed_ligands.get(str(chain.id))
    if not isinstance(cfg, dict):
        return None
    return dict(cfg)


def _as_selection_list(value: Any, *, explicit_empty: bool = False) -> list[str] | None:
    if value in (None, "") or (value == [] and not explicit_empty):
        return None
    if isinstance(value, str):
        return [value]
    return [str(item) for item in list(value) if str(item)]


def _dedupe_selections(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _ligand_component_and_selection(
    chain: Ligand,
    *,
    jobname: str,
    output_dir: Path,
    fixed_ligands: dict[str, Any] | None = None,
    artifact_cache: StaticFileArtifactCache | None = None,
    conformer_cif_cache: PreparationCache | None = None,
) -> tuple[dict[str, Any], str]:
    fixed_ligands = fixed_ligands or {}
    ligand_cfg = _fixed_ligand_cfg_for_chain(chain, fixed_ligands=fixed_ligands)
    ligand_name = _rf3_ligand_residue_name(chain, fixed_ligands=fixed_ligands)
    if not ligand_cfg:
        return {"ccd_code": ligand_name, "chain_id": str(chain.id)}, f"{chain.id}/{ligand_name}/1/*"

    residue_cfg = dict(ligand_cfg.get("residue") or {})
    residue_chain_id = str(residue_cfg.get("chain_id") or chain.id).strip()
    residue_resname = str(residue_cfg.get("resname") or ligand_name).strip()
    residue_resseq = int(residue_cfg.get("resseq") or 1)
    residue_icode = str(residue_cfg.get("icode") or "").strip()
    selection = f"{chain.id}/{ligand_name}/1/*"

    source = str(ligand_cfg.get("source") or "").strip()
    if source == "structure_residue":
        conformer_path = output_dir / f"{jobname}__{chain.id}_conformer.cif"
        structure_path = Path(str(ligand_cfg.get("structure_path") or "")).expanduser().resolve()
        _extract_ligand_residue_to_cif(
            structure_path=structure_path,
            residue_chain_id=residue_chain_id,
            residue_resname=residue_resname,
            residue_resseq=residue_resseq,
            residue_icode=residue_icode,
            output_chain_id=str(chain.id),
            output_resname=ligand_name,
            output_resseq=1,
            output_icode="",
            output_path=conformer_path,
            artifact_cache=artifact_cache,
            conformer_cif_cache=conformer_cif_cache,
        )
        return {"path": str(conformer_path)}, selection
    if source == "override":
        override_path = Path(str(ligand_cfg.get("path") or "")).expanduser().resolve()
        if not override_path.exists():
            raise FileNotFoundError(f"RF3 ligand conformer override not found: {override_path}")
        return {"path": str(override_path)}, selection
    return {"ccd_code": ligand_name, "chain_id": str(chain.id)}, selection


def _component_from_chain(
    chain: Any,
    *,
    jobname: str,
    output_dir: Path,
    core: bool = False,
    artifact_cache: StaticFileArtifactCache | None = None,
    template_text_cache: PreparationCache | None = None,
    conformer_cif_cache: PreparationCache | None = None,
) -> dict[str, Any]:
    if isinstance(chain, ProteinChain):
        if getattr(chain, "ptms", None):
            raise ValueError("RF3 evaluator does not yet support protein PTMs in prepared inputs.")
        msa_path = _materialize_msa(
            chain_id=str(chain.id),
            jobname=jobname,
            unpaired_msa=getattr(chain, "unpaired_msa", None),
            paired_msa=getattr(chain, "paired_msa", None),
            archive=output_dir if core else None,
            artifact_cache=artifact_cache,
        )
        template_component = _materialize_protein_template_component(
            chain=chain,
            jobname=jobname,
            output_dir=output_dir,
            msa_path=msa_path,
            artifact_cache=artifact_cache,
            template_text_cache=template_text_cache,
        )
        if template_component is not None:
            return template_component
        component = {
            "seq": str(chain.sequence),
            "chain_id": str(chain.id),
        }
        if msa_path:
            component["msa_path"] = msa_path
        if core:
            # Foundry's autodetection treats e.g. protein CGGC as RNA.
            component["chain_type"] = "polypeptide(L)"
        return component
    if isinstance(chain, (RnaChain, DnaChain)):
        if isinstance(chain, RnaChain):
            chain_type = "polyribonucleotide" if core else "rna"
        else:
            chain_type = "polydeoxyribonucleotide" if core else "dna"
        return {"seq": str(chain.sequence), "chain_id": str(chain.id), "chain_type": chain_type}
    if isinstance(chain, Ligand):
        component, _selection = _ligand_component_and_selection(
            chain,
            jobname=jobname,
            output_dir=output_dir,
            artifact_cache=artifact_cache,
            conformer_cif_cache=conformer_cif_cache,
        )
        return component
    raise TypeError(f"Unsupported RF3 chain type: {type(chain).__name__}")


def _resolve_bond_residue_name(
    chain: Any,
    residue_index: int,
    *,
    fixed_ligands: dict[str, Any] | None = None,
    core: bool = False,
) -> str:
    if isinstance(chain, ProteinChain):
        sequence = str(chain.sequence)
        if residue_index < 1 or residue_index > len(sequence):
            raise ValueError(
                f"Residue index {residue_index} is out of range for chain {chain.id!r} with length {len(sequence)}."
            )
        residue_code = sequence[residue_index - 1].upper()
        if residue_code not in AMINO_ACID_1_TO_3:
            raise ValueError(
                f"Cannot derive RF3 bond residue name for chain {chain.id!r} residue {residue_index}: {residue_code!r}."
            )
        return AMINO_ACID_1_TO_3[residue_code]
    if isinstance(chain, Ligand):
        return _rf3_ligand_residue_name(chain, fixed_ligands=fixed_ligands)
    if isinstance(chain, RnaChain | DnaChain):
        base = str(chain.sequence[residue_index - 1]).upper()
        return f"D{base}" if core and isinstance(chain, DnaChain) else base
    raise TypeError(f"Unsupported RF3 bond chain type: {type(chain).__name__}")


def _build_bonds(
    input_obj: Input,
    *,
    fixed_ligands: dict[str, Any] | None = None,
    core: bool = False,
) -> list[list[str]]:
    bonds: list[list[str]] = []
    chain_by_id = {str(getattr(chain, "id")): chain for chain in input_obj.chains}
    for atom1, atom2 in list(getattr(input_obj, "bonded_atom_pairs", None) or []):
        chain_id1, res_id1, atom_name1 = atom1
        chain_id2, res_id2, atom_name2 = atom2
        chain1 = chain_by_id[str(chain_id1)]
        chain2 = chain_by_id[str(chain_id2)]
        bonds.append(
            [
                f"{chain_id1}/{_resolve_bond_residue_name(chain1, int(res_id1), fixed_ligands=fixed_ligands, core=core)}/{int(res_id1)}/{atom_name1}",
                f"{chain_id2}/{_resolve_bond_residue_name(chain2, int(res_id2), fixed_ligands=fixed_ligands, core=core)}/{int(res_id2)}/{atom_name2}",
            ]
        )
    return bonds


def _extract_per_residue_plddt_from_structure(structure_path: Path | str) -> dict[str, Any]:
    structure_path = Path(structure_path)
    parser = MMCIFParser(QUIET=True) if structure_path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    structure = parser.get_structure("rf3", str(structure_path))

    overall: list[float] = []
    by_chain: dict[str, list[float]] = defaultdict(list)
    for model in structure:
        for chain in model:
            for residue in chain:
                atom_bfactors = [
                    float(atom.get_bfactor())
                    for atom in residue.get_atoms()
                    if atom.get_bfactor() is not None
                ]
                if not atom_bfactors:
                    continue
                residue_plddt = float(np.mean(atom_bfactors))
                overall.append(residue_plddt)
                by_chain[str(chain.id)].append(residue_plddt)

    return {
        "overall": np.asarray(overall, dtype=float),
        "by_chain": {
            chain_id: np.asarray(values, dtype=float) for chain_id, values in by_chain.items()
        },
    }


def _coerce_chain_pair_scores(summary_confidences: dict[str, Any] | None) -> dict[str, list[np.ndarray]] | None:
    if not summary_confidences:
        return None

    chain_pair_scores: dict[str, list[np.ndarray]] = {}
    for field_name in (
        "chain_ptm",
        "chain_pair_pae",
        "chain_pair_pde",
        "chain_pair_pae_min",
        "chain_pair_pde_min",
    ):
        value = summary_confidences.get(field_name)
        if value is None:
            continue
        chain_pair_scores[field_name] = [np.asarray(value, dtype=float)]
    return chain_pair_scores or None


def _rf3_sample_metrics(summary, confidences, structure=None, polymer_chains=(), native_metrics=None):
    for name, unit in (
        ("ptm", "fraction"), ("iptm", "fraction"), ("ranking_score", "unitless"),
        ("overall_plddt", "percent"), ("overall_pae", "angstrom"), ("overall_pde", "angstrom"),
    ):
        if summary.get(name) is not None:
            yield Metric(name, float(summary[name]), unit)
    chain = Axis("chain")
    for name in ("chain_pair_pae", "chain_pair_pae_min", "chain_pair_pde", "chain_pair_pde_min"):
        if summary.get(name) is not None:
            yield Metric(name, np.asarray(summary[name], dtype=float), "angstrom", (chain, chain))
    if native_metrics is not None:
        yield from native_metrics
        return
    if structure is not None and "native_atoms" in confidences:
        from astrolabe.evaluators.rf3_samples import rf3_native_sample_metrics

        try:
            native = rf3_native_sample_metrics(structure, confidences, polymer_chains)
        except (OSError, KeyError, ValueError) as error:
            logging.getLogger(__name__).warning("RF3 %s sample axes unavailable: %s", structure, error)
        else:
            yield from native
            return
    # Older Foundry sidecars expose global token indices without residue IDs.
    token = Axis("token")
    if confidences.get("pae") is not None:
        yield Metric("pae", np.asarray(confidences["pae"], dtype=float), "angstrom", (token, token))
    if confidences.get("atom_plddts") is not None:
        yield Metric(
            "atom_plddt", np.asarray(confidences["atom_plddts"], dtype=float),
            "percent", (Axis("atom"),),
        )


def _rf3_archive_predictions(
    state, response, polymer_chains=(), *, sample_scoring=None, fold_input=None, expected_seed=None,
):
    selected_structure = Path(response.predicted_structure_path)
    if response.ranking_scores_path is None:
        if sample_scoring is not None:
            raise ValueError("RF3 ligand scoring requires the native per-sample ranking and artifact receipt")
        # Older transports only exposed a single, already-selected artifact.
        # Its identity is the native model filename, not a guessed seed/index.
        key = SampleKey(Path(response.predicted_structure_path).name)
        summary = response.summary_confidences
        if summary is None and response.summary_confidence_path is not None:
            summary = json.loads(response.summary_confidence_path.read_text(encoding="utf-8"))
        confidences = (
            json.loads(response.confidences_path.read_text(encoding="utf-8"))
            if response.confidences_path is not None else {}
        )
        sample = SamplePrediction(
            key, selected_structure if selected_structure.is_file() else None,
            tuple(_rf3_sample_metrics(summary or {}, confidences, selected_structure, polymer_chains)),
        )
        return StatePrediction(state, (sample,), key)

    ranking_path = response.ranking_scores_path
    with ranking_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"RF3 ranking receipt has no sample rows: {ranking_path}")
    samples = []
    ranks = []
    parsed = []
    for row in rows:
        seed, index = int(row["seed"]), int(row["sample"])
        key = SampleKey(f"seed-{seed}_sample-{index}", seed)
        sample_dir = ranking_path.parent / key.native_id
        prefix = sample_dir / f"{response.request_id}_{key.native_id}"
        structure = next(
            (path for suffix in (".cif", ".cif.gz", ".pdb")
             if (path := prefix.with_name(f"{prefix.name}_model{suffix}")).is_file()),
            None,
        )
        rank = float(row["ranking_score"]) if row.get("ranking_score") else None
        ranks.append(rank)
        summary_path = prefix.with_name(f"{prefix.name}_summary_confidences.json")
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.is_file() else {}
        )
        if rank is not None:
            summary.setdefault("ranking_score", rank)
        confidence_path = prefix.with_name(f"{prefix.name}_confidences.json")
        confidences = (
            json.loads(confidence_path.read_text(encoding="utf-8"))
            if confidence_path.is_file() else {}
        )
        parsed.append({"key": key, "structure": structure, "summary": summary,
                       "confidences": confidences})

    # Native atom/token metric translation is independent per sample; compute
    # it concurrently while preserving ranking order. A batch failure falls
    # back to the original per-sample warning/fallback path.
    native_by_index = {}
    eligible = [
        (position, item["structure"], item["confidences"])
        for position, item in enumerate(parsed)
        if item["structure"] is not None and "native_atoms" in item["confidences"]
    ]
    if len(eligible) > 1:
        from astrolabe.evaluators.rf3_samples import rf3_native_sample_metrics_batch

        try:
            batch = rf3_native_sample_metrics_batch(
                [(structure, confidences) for _, structure, confidences in eligible],
                polymer_chains,
            )
            native_by_index = {
                position: metrics
                for (position, _, _), metrics in zip(eligible, batch, strict=True)
            }
        except (OSError, KeyError, ValueError):
            native_by_index = {}
    for position, item in enumerate(parsed):
        metrics = tuple(_rf3_sample_metrics(
            item["summary"], item["confidences"], item["structure"], polymer_chains,
            native_metrics=native_by_index.get(position),
        ))
        samples.append(SamplePrediction(item["key"], item["structure"], metrics))

    # The vendor dumps row order before max(...), which uses the first tied row.
    # Mixed missing/explicit ranks aren't enough to reconstruct this selection.
    if all(rank is None for rank in ranks):
        selected = 0
    elif all(rank is not None and np.isfinite(rank) for rank in ranks):
        selected = max(range(len(ranks)), key=ranks.__getitem__)
    else:
        selected = None
    if selected is not None and samples[selected].structure is None and selected_structure.is_file():
        samples[selected] = replace(samples[selected], structure=selected_structure)
    prediction = StatePrediction(
        state, tuple(samples), samples[selected].key if selected is not None else None,
    )
    if sample_scoring is not None:
        from astrolabe.evaluators.ligand_sample_metrics import score_prediction

        prediction = score_prediction(
            prediction, {row["key"]: row["summary"] for row in parsed},
            fold_input, sample_scoring, response.output_dir,
            expected_seed=expected_seed,
        )
    return prediction


def _rf3_configured_sample_count(settings: dict[str, Any]) -> int:
    batch = settings.get("diffusion_batch_size")
    legacy = settings.get("samples")
    for raw in (batch, legacy):
        if raw is not None and (isinstance(raw, (bool, float)) or int(raw) < 1):
            raise ValueError("RF3 sample count must be a positive integer")
    if batch is not None and legacy is not None and int(batch) != int(legacy):
        raise ValueError("RF3 diffusion_batch_size conflicts with samples")
    chosen = batch if batch is not None else legacy
    return 5 if chosen is None else int(chosen)


def _validate_untemplated_sequence_config(config: dict[str, Any]) -> None:
    if config.get("require_untemplated_sequence", False) and (
        config.get("template_selection") != [] or config.get("sample_scoring") is not None
    ):
        raise ValueError("RF3 untemplated sequence handoff requires template_selection: [] and no sample_scoring")


def _should_apply_sample_scoring(state: str, fold_input: Any, sample_scoring: dict[str, Any] | None) -> bool:
    if sample_scoring is None:
        return False
    assemblies = sample_scoring.get("assemblies")
    explicitly_selected = False
    if assemblies is not None:
        allowed = (
            {assemblies.strip()}
            if isinstance(assemblies, str)
            else {str(item).strip() for item in assemblies}
        )
        if state not in allowed:
            return False
        explicitly_selected = True
    if fold_input is None:
        return True
    protein_chain = str(sample_scoring.get("protein_chain", "A"))
    ligand_chain = str(sample_scoring.get("ligand_chain", "B"))
    ligand_ccd = sample_scoring.get("ligand_ccd")
    has_protein = any(chain.id == protein_chain for chain in getattr(fold_input, "protein_chains", ()))
    matching_ligands = [chain for chain in getattr(fold_input, "ligands", ()) if chain.id == ligand_chain]
    if not has_protein or not matching_ligands:
        if explicitly_selected:
            raise ValueError(
                f"RF3 sample_scoring explicitly selects assembly {state!r}, "
                f"which lacks protein chain {protein_chain!r} or ligand chain {ligand_chain!r}"
            )
        return False
    if ligand_ccd is not None:
        wanted = str(ligand_ccd).strip().lstrip("+")
        has_ccd = any(
            wanted in {str(code).strip().lstrip("+") for code in (ligand.ccd_ids or ())}
            for ligand in matching_ligands
        )
        if not has_ccd:
            if explicitly_selected:
                raise ValueError(
                    f"RF3 sample_scoring explicitly selects assembly {state!r}, "
                    f"which does not contain ligand CCD {wanted!r} on chain {ligand_chain!r}"
                )
            return False
    return True


@dataclass(frozen=True, slots=True, kw_only=True)
class _RF3Input(CoreInput):
    replace_conformers: tuple[tuple[str, BioResidue], ...] = ()


def _reference_ligand_residue(value: RF3ReplaceGroundTruthConformer, ligand: Ligand) -> BioResidue:
    reference = value.reference
    path = reference.path.expanduser()
    suffix = path.with_suffix("").suffix if path.suffix.lower() == ".gz" else path.suffix
    structure_format = reference.format or {
        ".pdb": "pdb", ".cif": "mmcif", ".mmcif": "mmcif",
    }.get(suffix.lower())
    if structure_format not in {"pdb", "mmcif"}:
        raise UnsupportedCondition("RF3 REPLACE requires PDB or mmCIF coordinates")
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        if structure_format == "pdb":
            structure = PDBParser(QUIET=True).get_structure("rf3_conformer", handle)
        else:
            # Native CIF writers may omit the presentation fields Bio.PDB requires.
            cif = MMCIF2Dict(handle)
            atom_site = {key: values for key, values in cif.items() if key.startswith("_atom_site.")}
            count = len(atom_site["_atom_site.id"])
            atom_site.setdefault("_atom_site.B_iso_or_equiv", ["0"] * count)
            atom_site.setdefault("_atom_site.occupancy", ["1"] * count)
            buffer = io.StringIO()
            writer = MMCIFIO()
            writer.set_dict({"data_": "ligand_reference", **atom_site})
            writer.save(buffer)
            buffer.seek(0)
            structure = MMCIFParser(QUIET=True).get_structure("rf3_conformer", buffer)
    models = list(structure.get_models())
    index = reference.model_index
    if index is None and len(models) == 1:
        index = 0
    if type(index) is not int or not 0 <= index < len(models):
        raise UnsupportedCondition(f"RF3 REPLACE source needs one model or a valid model_index: {path}")
    ccd_id = _ligand_residue_name(ligand)
    matches = [
        residue for chain in models[index]
        if reference.source_chain is None or chain.id == reference.source_chain
        for residue in chain
        if residue.resname == ccd_id
        and (reference.source_residue is None or residue.id[1] == reference.source_residue)
    ]
    if len(matches) != 1:
        raise UnsupportedCondition(
            f"RF3 REPLACE for {ligand.id!r} needs one {ccd_id!r} residue in {path}; "
            f"matched {len(matches)} with chain={reference.source_chain!r}, residue={reference.source_residue!r}"
        )
    residue = matches[0]
    if (residue.is_disordered() or not _heavy_atom_names_in_residue(residue)
            or any(not np.isfinite(atom.coord).all() for atom in residue.get_atoms())):
        raise UnsupportedCondition("RF3 REPLACE needs a finite, unambiguous ligand geometry")
    residue.detach_parent()
    return residue


def _copy_file_and_wait(source, target) -> None:
    """Copy through the artifact writer and block before the target is read."""
    future = get_default_writer().copy_file(source, target)
    if future is None:
        wait_for_path(target)
    else:
        future.result()


class RoseTTAFold3Evaluator(Evaluator):
    core_contract = EvaluatorContract(
        # The model reads ref_pos. Foundry ADD only fills ref_pos_ground_truth.
        frozenset({CoreFeature.BOND, CoreFeature.CYCLIC_BOND, CoreFeature.GROUNDTRUTH_CONFORMER_REPLACE}),
        CoreExecution.MIXED,
        frozenset({
            CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA, CoreInputField.CCD,
            CoreInputField.UNPAIRED_MSA, CoreInputField.TEMPLATES,
            CoreInputField.USER_CCD, CoreInputField.LEGACY_BONDS,
        }),
    )

    def __init__(self, model_runner, output_dir, rf3_conf=None):
        self.model_runner = model_runner
        self.output_dir = Path(output_dir)
        self.rf3_conf = rf3_conf or OmegaConf.create({})
        settings = _normalize_rf3_conf_container(self.rf3_conf)
        scoring = settings.get("sample_scoring")
        if scoring is not None:
            if (not isinstance(scoring, dict) or not scoring.get("reference_structure_path")
                    or not scoring.get("atom_mappings")):
                raise ValueError("RF3 sample_scoring requires reference_structure_path and complete atom_mappings")
            assemblies = scoring.get("assemblies")
            if assemblies is not None:
                if isinstance(assemblies, str):
                    if not assemblies.strip():
                        raise ValueError("RF3 sample_scoring.assemblies must contain nonempty assembly names")
                elif (
                    not isinstance(assemblies, (list, tuple))
                    or not assemblies
                    or any(not isinstance(item, str) or not item.strip() for item in assemblies)
                ):
                    raise ValueError("RF3 sample_scoring.assemblies must be a nonempty assembly name or list of names")
            ligand_ccd = scoring.get("ligand_ccd")
            if ligand_ccd is not None and (not isinstance(ligand_ccd, str) or not ligand_ccd.strip()):
                raise ValueError("RF3 sample_scoring.ligand_ccd must be a nonempty CCD identifier")
            scoring_samples = scoring.get("sample_count")
            if scoring_samples is not None and (isinstance(scoring_samples, (bool, float)) or int(scoring_samples) < 1):
                raise ValueError("RF3 sample_scoring.sample_count must be a positive integer")
            configured_samples = _rf3_configured_sample_count(settings)
            if int(5 if scoring_samples is None else scoring_samples) != configured_samples:
                raise ValueError("RF3 sample_scoring.sample_count must equal the actual native sample count")
            from astrolabe.evaluators.ligand_sample_metrics import (
                covalent_bond_distance_range,
                geometry_thresholds,
            )

            covalent_bond_distance_range(scoring)
            limits = geometry_thresholds(scoring)
            if limits:
                regions = scoring.get("reference_regions") or {}
                known = (
                    {"ligand_pose_rmsd", "protein_backbone_rmsd", "pocket_contact_retention"}
                    | {f"{label}_backbone_rmsd" for label in regions}
                )
                unknown = sorted(set(limits) - known)
                if unknown:
                    raise ValueError(
                        f"RF3 sample_scoring.geometry_thresholds names unmeasured metrics: {unknown}"
                    )
        execution = CoreExecution.DAEMON if getattr(model_runner, "python_bin", None) else CoreExecution.LOCAL
        self.core_contract = replace(type(self).core_contract, execution=execution)
        self._artifact_cache = StaticFileArtifactCache()
        self._template_text_cache = PreparationCache(
            max_entries=128,
            max_bytes=32 * 1024 * 1024,
        )
        self._conformer_cif_cache = PreparationCache(
            max_entries=128,
            max_bytes=16 * 1024 * 1024,
        )
        self._reference_residue_cache = PreparationCache(
            max_entries=64,
            max_bytes=16 * 1024 * 1024,
            copy_fn=copy.deepcopy,
        )

    def preparation_cache_stats(self) -> dict[str, Any]:
        return {
            "enabled": preparation_reuse_enabled(),
            "artifacts": self._artifact_cache.stats(),
            "template_text": self._template_text_cache.stats(),
            "conformer_cif": self._conformer_cif_cache.stats(),
            "reference_residue": self._reference_residue_cache.stats(),
        }

    def _project_core_condition(self, state, fold, value):
        if isinstance(value, CovalentBond):
            if value.order not in (None, "single"):
                raise UnsupportedCondition("RF3 explicit endpoint topology only supports single bonds")
            fixed_ligands = dict(_normalize_rf3_conf_container(self.rf3_conf).get("fixed_ligands") or {})
            chains = {chain.id: chain for chain in fold.chains}
            for ref in (value.first, value.second):
                chain = chains.get(ref.chain_id)
                if chain is None:
                    raise UnsupportedCondition(f"Unknown RF3 bond chain {ref.chain_id!r}")
                if isinstance(chain, Ligand) and ref.residue_index != 1:
                    raise UnsupportedCondition("RF3 ligand bonds must address its sole residue (1)")
                try:
                    _resolve_bond_residue_name(chain, ref.residue_index, fixed_ligands=fixed_ligands, core=True)
                except (TypeError, ValueError, IndexError) as exc:
                    raise UnsupportedCondition(str(exc)) from exc
                if any(character in ref.atom_name + ref.chain_id for character in "/*"):
                    raise UnsupportedCondition("RF3 bond endpoints require literal chain and atom names")
            pair = value.first.as_triple(), value.second.as_triple()
            pairs = tuple(fold.bonded_atom_pairs or ())
            if not any(tuple(map(tuple, existing)) in (pair, pair[::-1]) for existing in pairs):
                pairs += (pair,)
            return replace(fold, bonded_atom_pairs=pairs)
        if isinstance(value, RF3ReplaceGroundTruthConformer):
            ligand = next((chain for chain in fold.ligands if chain.id == value.chain_id), None)
            if ligand is None or not ligand.ccd_ids or len(ligand.ccd_ids) != 1:
                raise UnsupportedCondition("RF3 REPLACE targets one CCD ligand per condition")
            ccd_id = ligand.ccd_ids[0]
            if ccd_id in _RF3_FILTERED_CCD_IDS:
                raise UnsupportedCondition(f"RF3 JSON assembly filters out CCD {ccd_id!r}")
            if any(character in ligand.id + ccd_id for character in "/*"):
                raise UnsupportedCondition("RF3 REPLACE requires literal chain and CCD names")
            fixed_ligands = _normalize_rf3_conf_container(self.rf3_conf).get("fixed_ligands") or {}
            conformers = getattr(fold, "replace_conformers", ())
            if ligand.id in fixed_ligands or any(chain_id == ligand.id for chain_id, _ in conformers):
                raise UnsupportedCondition(f"RF3 conformer for {ligand.id!r} already has a coordinate source")
            try:
                ref_path = value.reference.path.expanduser()
                ref_sig = file_stat_signature(ref_path)
                if ref_sig is not None and preparation_reuse_enabled():
                    ref_key = (
                        str(ref_path.resolve(strict=False)),
                        ref_sig,
                        value.reference.format,
                        value.reference.model_index,
                        value.reference.source_chain,
                        value.reference.source_residue,
                        ccd_id,
                    )
                    residue = self._reference_residue_cache.get_or_compute(
                        ref_key,
                        lambda: _reference_ligand_residue(value, ligand),
                    )
                else:
                    residue = _reference_ligand_residue(value, ligand)
            except UnsupportedCondition:
                raise
            except (OSError, ValueError, KeyError, IndexError, PDBConstructionException) as exc:
                raise UnsupportedCondition(f"RF3 REPLACE cannot read {value.reference.path}: {exc}") from exc
            return _RF3Input(
                **{field.name: getattr(fold, field.name) for field in fields(CoreInput)},
                replace_conformers=conformers + ((ligand.id, residue),),
            )
        return super()._project_core_condition(state, fold, value)

    def _evaluate_core_projected(self, inputs, runtime_config):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        archive = Path(mkdtemp(prefix="core-", dir=self.output_dir))
        config = _normalize_rf3_conf_container(self.rf3_conf)
        if config.get("initial_sample") is not None and _get_current_step(runtime_config) == 0:
            return self._load_initial_sample(inputs, config, archive)
        scoring_cfg = config.get("sample_scoring")
        with self._stage_span("prepare"):
            score_assembly = {
                state: _should_apply_sample_scoring(state, fold_input, scoring_cfg)
                for state, fold_input in inputs.items()
            }
            requests = self._prepare_input(inputs, runtime_config, archive=archive)
        with self._stage_span("infer"):
            outputs = self.run_function(requests)
        with self._stage_span("postprocess"):
            scores = self._prepare_output(outputs, inputs, archive=archive)
            predictions = tuple(
                _rf3_archive_predictions(
                    state,
                    response,
                    {
                        chain.id for chain in (*inputs[state].protein_chains,
                                               *inputs[state].rna_chains, *inputs[state].dna_chains)
                    },
                    sample_scoring=(scoring_cfg if score_assembly[state] else None),
                    fold_input=inputs[state],
                    expected_seed=requests[state].rf3_overrides.get("seed"),
                )
                for state, response in outputs.items()
            )
        return scores, predictions

    def _load_initial_sample(self, inputs, config, archive):
        """Import the retained native root through the normal Core evidence path."""
        from Bio.SeqUtils import seq1
        from astrolabe.evaluators.ligand_sample_metrics import (
            DEFAULT_COVALENT_BOND_DISTANCE_RANGE,
            covalent_bond_distance_range,
            ligand_sample_geometry_metrics,
            measure_covalent_bond_distances,
            metric_definition,
            score_metrics,
            scoring_target_identity,
            validate_covalent_bond_distances,
        )
        from astrolabe.evaluators.rf3_ccd import validate_custom_prediction
        from astrolabe.runtime.runtime_support import atomic_text_writer

        _validate_untemplated_sequence_config(config)
        initial = config["initial_sample"]
        if (not isinstance(initial, dict) or set(initial) != {"structure_path", "request_dir", "sample_id"}
                or len(inputs) != 1 or not config.get("sample_scoring")):
            raise ValueError("RF3 initial_sample requires one input, structure_path, request_dir, sample_id and sample_scoring")
        (assembly, fold), = inputs.items()
        scoring_cfg = config["sample_scoring"]
        if not _should_apply_sample_scoring(assembly, fold, scoring_cfg):
            raise ValueError(
                f"RF3 initial_sample assembly {assembly!r} does not match sample_scoring target filtering"
            )
        if not fold.user_ccd:
            raise ValueError("RF3 retained initial_sample requires the validated custom CCD")
        sample_id = str(initial["sample_id"])
        match = re.fullmatch(r"seed-([0-9]+)_sample-([0-9]+)", sample_id)
        if match is None or sample_id != f"seed-{int(match[1])}_sample-{int(match[2])}":
            raise ValueError("RF3 initial_sample must identify a native seed-N_sample-I")
        path = Path(initial["structure_path"]).expanduser().resolve(strict=True)
        request_dir = Path(initial["request_dir"]).expanduser().resolve(strict=True)
        scores_path = request_dir / "ligand_sample_scores.json"
        record = json.loads(scores_path.read_text())
        expected = {chain.id: chain.sequence for chain in fold.protein_chains}
        if record["oligo"] != assembly or record["protein_sequences"] != expected:
            raise ValueError("RF3 initial_sample receipt differs from the configured assembly or protein sequences")
        rows = [row for row in record["samples"] if row["sample_id"] == sample_id]
        if len(rows) != 1 or rows[0]["valid"] is not True:
            raise ValueError("RF3 initial_sample requires one valid recorded native sample")
        row = rows[0]
        source = Path(row["structure_path"])
        job = request_dir.name
        if (not source.is_absolute() or source.parent.name != sample_id or source.parent.parent.name != job
                or source.name != f"{job}_{sample_id}_model.cif"):
            raise ValueError("RF3 initial_sample structure does not have its recorded native sample identity")
        if not source.is_file():
            source = request_dir / job / sample_id / source.name
        coordinates = path.read_bytes()
        if coordinates != source.read_bytes():
            raise ValueError("RF3 initial_sample selected CIF differs from the recorded native sample")
        model = MMCIFParser(QUIET=True).get_structure("retained", str(path))[0]
        observed = {chain.id: "".join(seq1(residue.resname) for residue in model[chain.id]
                                      if residue.id[0] == " ") for chain in fold.protein_chains}
        if observed != expected or set(model.child_dict) != {chain.id for chain in fold.chains}:
            raise ValueError("RF3 initial_sample coordinates do not encode the complete input complex")
        fixed = dict(config.get("fixed_ligands", {}) or {})
        validate_custom_prediction(fold, path, _build_bonds(fold, fixed_ligands=fixed, core=True))
        metrics = row["metrics"]
        score = metrics["weighted_score"]
        components = [metrics[name] for name in ("ligand_plddt", "ligand_ipsae_min", "ligand_pose_rmsd", "protein_backbone_rmsd")]
        if not all(type(value) in (int, float) and np.isfinite(value) for value in [score, *components]):
            raise ValueError("RF3 initial_sample has missing or nonfinite recorded metrics")
        plddt, ipsae, ligand_rmsd, backbone_rmsd = components
        reconstructed = (plddt / 100 + ipsae + 1 / (1 + (ligand_rmsd / 5)**2)
                         + 1 / (1 + (backbone_rmsd / 2)**2)) / 4
        if (not 0 <= score <= 1 or not 0 <= plddt <= 100 or not 0 <= ipsae <= 1
                or min(ligand_rmsd, backbone_rmsd) < 0 or not np.isclose(score, reconstructed, rtol=0, atol=1e-12)):
            raise ValueError("RF3 initial_sample does not match the original four-term objective")
        scoring_cfg = config["sample_scoring"]
        expected_bond_range = covalent_bond_distance_range(scoring_cfg)
        expected_definition = metric_definition(expected_bond_range)
        if "covalent_bond_distance_range" in record:
            if record["covalent_bond_distance_range"] is None:
                raise ValueError("RF3 initial_sample receipt has invalid covalent_bond_distance_range")
            recorded_bond_range = covalent_bond_distance_range(record)
        elif (
            isinstance(record.get("scoring_target"), dict)
            and "covalent_bond_distance_range" in record["scoring_target"]
        ):
            if record["scoring_target"]["covalent_bond_distance_range"] is None:
                raise ValueError("RF3 initial_sample receipt has invalid covalent_bond_distance_range")
            recorded_bond_range = covalent_bond_distance_range(record["scoring_target"])
        else:
            recorded_bond_range = DEFAULT_COVALENT_BOND_DISTANCE_RANGE
        if recorded_bond_range != expected_bond_range:
            raise ValueError(
                "RF3 initial_sample receipt was scored with a different covalent_bond_distance_range"
            )
        if "definition" in record and record["definition"] != expected_definition:
            raise ValueError(
                "RF3 initial_sample receipt definition does not match the current sample_scoring policy"
            )
        if "scoring_target" in record:
            recorded_target = record["scoring_target"]
            if isinstance(recorded_target, dict):
                if (
                    "covalent_bond_distance_range" in recorded_target
                    and recorded_target["covalent_bond_distance_range"] is None
                ):
                    raise ValueError("RF3 initial_sample receipt has invalid covalent_bond_distance_range")
                recorded_target = {
                    "ligand_ccd": None,
                    "assemblies": None,
                    "covalent_bond_distance_range": list(DEFAULT_COVALENT_BOND_DISTANCE_RANGE),
                    **recorded_target,
                }
                recorded_target["covalent_bond_distance_range"] = list(
                    covalent_bond_distance_range(recorded_target)
                )
            expected_target = {
                "ligand_ccd": None,
                "assemblies": None,
                "covalent_bond_distance_range": list(DEFAULT_COVALENT_BOND_DISTANCE_RANGE),
                **scoring_target_identity(scoring_cfg),
            }
            if recorded_target != expected_target:
                raise ValueError("RF3 initial_sample receipt was scored with a different sample_scoring target")
        if fold.bonded_atom_pairs:
            measured_bonds = measure_covalent_bond_distances(model, fold.bonded_atom_pairs)
            validate_covalent_bond_distances(measured_bonds, expected_bond_range)
            if "covalent_bond_distances" in row:
                recorded_bonds = row["covalent_bond_distances"]
                if (
                    not isinstance(recorded_bonds, list)
                    or len(recorded_bonds) != len(measured_bonds)
                    or any(
                        type(val) not in (int, float)
                        or not np.isfinite(val)
                        or not math.isclose(val, measured, rel_tol=0.0, abs_tol=1e-6)
                        for val, measured in zip(recorded_bonds, measured_bonds)
                    )
                ):
                    raise ValueError(
                        "RF3 initial_sample recorded covalent_bond_distances do not match the retained structure"
                    )
        geometry = ligand_sample_geometry_metrics(path, config=scoring_cfg)
        if (
            not math.isclose(ligand_rmsd, geometry["ligand_pose_rmsd"], rel_tol=0.0, abs_tol=1e-6)
            or not math.isclose(backbone_rmsd, geometry["protein_backbone_rmsd"], rel_tol=0.0, abs_tol=1e-6)
        ):
            raise ValueError(
                "RF3 initial_sample recorded geometry metrics do not match the current sample_scoring target"
            )
        for label in (scoring_cfg.get("reference_regions") or {}):
            region_key = f"{label}_backbone_rmsd"
            recorded = metrics.get(region_key)
            if (
                type(recorded) not in (int, float)
                or not np.isfinite(recorded)
                or not math.isclose(recorded, geometry[region_key], rel_tol=0.0, abs_tol=1e-6)
            ):
                raise ValueError(
                    f"RF3 initial_sample recorded {region_key} does not match the current sample_scoring target"
                )
        if "pocket_contact_retention" in metrics and "pocket_contact_retention" in geometry:
            recorded = metrics["pocket_contact_retention"]
            if (
                type(recorded) not in (int, float)
                or not np.isfinite(recorded)
                or not math.isclose(recorded, geometry["pocket_contact_retention"], rel_tol=0.0, abs_tol=1e-6)
            ):
                raise ValueError(
                    "RF3 initial_sample recorded pocket_contact_retention does not match the current sample_scoring target"
                )
        key = SampleKey(sample_id, int(match[1]))
        # The retained native receipt qualifies this scalar, not unavailable
        # confidence arrays that historical exports need not retain.
        prediction = StatePrediction(
            assembly,
            (SamplePrediction(key, path, score_metrics(metrics, valid=True, definition=expected_definition)),),
            key,
        )
        per_residue = _extract_per_residue_plddt_from_structure(path)
        scores = Scores(
            names=[assembly],
            overall=OverallScores(),
            per_residue=PerResidueScores(
                metrics={"plddt": {assembly: Scores._maybe_scale_unit_interval_list([per_residue["overall"]])}},
                units={"plddt": "fraction"},
            ),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures={assembly: path}),
        )
        receipt = {"sample_id": sample_id, "structure_path": str(path), "scores_path": str(scores_path),
                   "structure_sha256": hashlib.sha256(coordinates).hexdigest(),
                   "scores_sha256": hashlib.sha256(scores_path.read_bytes()).hexdigest(),
                   "metrics": metrics, "inference_calls": 0}
        with atomic_text_writer(archive / "retained_initial_sample.json") as stream:
            stream.write(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
        logging.info("RF3 retained step 0: %s weighted_score=%.17g structure=%s (no inference)", sample_id, score, path)
        return scores, (prediction,)

    def shutdown(self) -> None:
        shutdown_model_handles(self.model_runner)

    def prepare_input(self, inputs, runtime_config=None):
        return self._prepare_input(inputs, runtime_config)

    @staticmethod
    def _validate_core_input(input_obj):
        if len({chain.id for chain in input_obj.chains}) != len(input_obj.chains):
            raise ValueError("RF3 needs distinct chain IDs")
        if input_obj.bonded_atom_pair_meta:
            raise UnsupportedCondition("RF3 legacy bond metadata is not consumed; use a typed bond")
        for chain in input_obj.chains:
            if not chain.id or Path(chain.id).name != chain.id or chain.id in (".", ".."):
                raise ValueError(f"RF3 needs a safe non-empty chain ID: {chain.id!r}")
            if isinstance(chain, Ligand) and _ligand_residue_name(chain) in _RF3_FILTERED_CCD_IDS:
                raise UnsupportedCondition(f"RF3 JSON assembly filters out CCD {chain.ccd_ids[0]!r}")
            if isinstance(chain, (DnaChain, RnaChain)) and chain.unpaired_msa:
                raise UnsupportedCondition("RF3 component preparation only consumes protein MSAs")
            if isinstance(chain, ProteinChain) and chain.templates:
                if len(chain.templates) != 1 or _select_protein_template(chain) is None:
                    raise UnsupportedCondition("RF3 uses exactly one full-chain protein template")
                mapping = chain.templates[0].query_to_template_map
                if mapping and mapping != {i: i for i in range(len(chain.sequence))}:
                    raise UnsupportedCondition("RF3 cannot apply a non-identity query/template mapping")

    def _prepare_input(self, inputs, runtime_config=None, *, archive=None):
        runtime_config = runtime_config or {}
        step = _get_current_step(runtime_config)
        requests: dict[str, RF3RunnerRequest] = {}
        base_overrides = _normalize_rf3_conf_container(self.rf3_conf)
        base_overrides.pop("_type", None)
        fixed_ligands = dict(base_overrides.pop("fixed_ligands", {}) or {})
        _validate_untemplated_sequence_config(base_overrides)
        require_sequence = base_overrides.pop("require_untemplated_sequence", False)
        template_override = base_overrides.pop("template_selection", None)
        base_overrides.pop("sample_scoring", None)
        base_overrides.pop("initial_sample", None)
        conformer_override = base_overrides.pop("ground_truth_conformer_selection", None)
        for oligo_name, input_obj in inputs.items():
            jobname = f"step_{step:03d}_{oligo_name}"
            if archive is not None:
                if Path(jobname).name != jobname:
                    raise ValueError(f"RF3 state requires a safe native job name: {oligo_name!r}")
                self._validate_core_input(input_obj)
            output_dir = (archive if archive is not None else self.output_dir) / jobname
            output_dir.mkdir(parents=True, exist_ok=True)
            derived_template_selections: list[str] = []
            derived_conformer_selections: list[str] = []
            derived_protein_template_selections: list[str] = []
            components: list[dict[str, Any]] = []
            has_path_backed_ligand = False
            replace_conformers = dict(getattr(input_obj, "replace_conformers", ()))
            # The standalone protocol and REPLACE distinguish an explicit
            # empty selection from omission. Existing callers keep inference.
            explicit_empty = bool(replace_conformers or runtime_config.get("rf3_explicit_core"))
            template_selection_override = _as_selection_list(template_override, explicit_empty=(explicit_empty or require_sequence))
            conformer_selection_override = _as_selection_list(conformer_override, explicit_empty=explicit_empty)
            replace_selections: list[str] = []
            bonds = _build_bonds(input_obj, fixed_ligands=fixed_ligands, core=archive is not None)
            custom_chain = None
            if input_obj.user_ccd:
                from astrolabe.evaluators.rf3_ccd import stage_custom_ligand

                custom_chain, custom_component = stage_custom_ligand(
                    input_obj, fixed_ligands, bonds, output_dir, self._artifact_cache,
                )
            for chain in input_obj.chains:
                if isinstance(chain, Ligand):
                    if chain.id in replace_conformers:
                        ccd_id = _ligand_residue_name(chain)
                        conformer_path = output_dir / f"{jobname}__{chain.id}_conformer.cif"
                        _write_residue_to_cif(
                            residue=replace_conformers[chain.id], output_chain_id=chain.id,
                            output_resname=ccd_id, output_resseq=1, output_icode="",
                            output_path=conformer_path,
                            artifact_cache=self._artifact_cache,
                            conformer_cif_cache=self._conformer_cif_cache,
                        )
                        components.append({"path": str(conformer_path)})
                        replace_selections.append(f"{chain.id}/{ccd_id}/1/*")
                        has_path_backed_ligand = True
                        continue
                    if chain.id == custom_chain:
                        component = custom_component
                        selection = f"{chain.id}/{_ligand_residue_name(chain)}/1/*"
                    else:
                        component, selection = _ligand_component_and_selection(
                            chain,
                            jobname=jobname,
                            output_dir=output_dir,
                            fixed_ligands=fixed_ligands,
                            artifact_cache=self._artifact_cache,
                            conformer_cif_cache=self._conformer_cif_cache,
                        )
                    components.append(component)
                    has_path_backed_ligand = has_path_backed_ligand or ("path" in component)
                    derived_template_selections.append(selection)
                    derived_conformer_selections.append(selection)
                else:
                    component = _component_from_chain(
                        chain,
                        jobname=jobname,
                        output_dir=output_dir,
                        core=archive is not None,
                        artifact_cache=self._artifact_cache,
                        template_text_cache=self._template_text_cache,
                        conformer_cif_cache=self._conformer_cif_cache,
                    )
                    components.append(component)
                    if isinstance(chain, ProteinChain) and "path" in component:
                        selection = str(chain.id)
                        derived_template_selections.append(selection)
                        derived_protein_template_selections.append(selection)
            if require_sequence and derived_protein_template_selections:
                raise ValueError("RF3 untemplated sequence handoff cannot consume protein coordinates")
            template_selection = (
                _dedupe_selections(
                    list(template_selection_override) + derived_protein_template_selections
                )
                if template_selection_override is not None
                else _dedupe_selections(derived_template_selections)
            )
            conformer_selection = (
                list(conformer_selection_override)
                if conformer_selection_override is not None
                else _dedupe_selections(derived_conformer_selections)
            )
            if custom_chain is not None:
                ligand, = input_obj.ligands
                required = f"{custom_chain}/{_ligand_residue_name(ligand)}/1/*"
                if required not in conformer_selection:
                    raise ValueError(f"RF3 USER_CCD ground_truth_conformer_selection must include {required}")
            payload = {
                "name": jobname,
                "components": components,
                "bonds": bonds,
                "template_selection": template_selection,
                "ground_truth_conformer_selection": conformer_selection,
            }
            prepared_input_path = output_dir / f"{jobname}__input.json"
            prepared_input_path.write_text(
                json.dumps(payload, indent=2, sort_keys=False) + "\n",
                encoding="utf-8",
            )
            request_overrides = dict(base_overrides)
            if "seed" not in request_overrides:
                request_seed = _default_request_seed(input_obj, runtime_config)
                if request_seed is not None:
                    request_overrides["seed"] = request_seed
            if has_path_backed_ligand and "add_missing_atoms" not in request_overrides:
                request_overrides["add_missing_atoms"] = False
            requests[oligo_name] = RF3RunnerRequest(
                request_id=jobname,
                prepared_input_path=prepared_input_path,
                output_dir=output_dir,
                template_selection=list(payload["template_selection"]),
                ground_truth_conformer_selection=list(
                    payload["ground_truth_conformer_selection"]
                ),
                rf3_overrides=request_overrides,
                ground_truth_conformer_replace=tuple(replace_selections),
                capture_confidence=archive is not None,
            )
        return requests

    def run_function(self, input_feat):
        outputs: dict[str, RF3RunnerResponse] = {}
        for oligo_name, request in input_feat.items():
            response = self.model_runner.submit(request)
            if response.status != "success":
                raise RuntimeError(
                    f"RF3 request {request.request_id!r} failed: {response.error or 'unknown error'}"
                )
            outputs[oligo_name] = response
        return outputs

    def prepare_output(self, outputs, inputs, runtime_config):
        return self._prepare_output(outputs, inputs)

    def _prepare_output(self, outputs, inputs, *, archive=None):
        names = list(inputs.keys())
        plddt: dict[str, list[np.ndarray]] = {}
        ptm: dict[str, list[float]] = {}
        iptm: dict[str, list[float]] = {}
        complex_paths: dict[str, Path] = {}
        per_proto_scores: dict[str, list[np.ndarray]] = defaultdict(list)
        chain_pair_scores: dict[str, dict[str, list[np.ndarray]]] = {}
        alias = getattr(self, "alias", None)
        out_dir = resolve_runtime_context().runtime_resources.out_dir if archive is None else None
        structures_dir = structure_directory(out_dir if archive is None else archive, alias)
        fixed_ligands = dict(_normalize_rf3_conf_container(self.rf3_conf).get("fixed_ligands", {}) or {})

        for oligo_name, response in outputs.items():
            if response.predicted_structure_path is None:
                raise FileNotFoundError(f"RF3 output for {oligo_name!r} does not include a predicted structure path.")

            native_structure = Path(response.predicted_structure_path)
            fold = inputs[oligo_name]
            if fold.user_ccd:
                from astrolabe.evaluators.rf3_ccd import validate_custom_prediction

                # The native CIF is already canonical. Rewriting it through Bio.PDB
                # discards struct_conn, even when no ligand atoms were trimmed.
                bonds = _build_bonds(fold, fixed_ligands=fixed_ligands, core=archive is not None)
                validate_custom_prediction(fold, native_structure, bonds)
            canonical_path = structures_dir / f"{response.request_id}_model{native_structure.suffix}"
            scored_structure = native_structure
            if archive is not None:
                with self._stage_span("write_io"):
                    _copy_file_and_wait(native_structure, canonical_path)
                scored_structure = canonical_path

            for chain in fold.chains:
                if fold.user_ccd or not isinstance(chain, Ligand):
                    continue
                allowed_atom_names = _allowed_atom_names_for_fixed_ligand(
                    chain=chain,
                    fixed_ligands=fixed_ligands,
                )
                if not allowed_atom_names:
                    continue
                rf3_resname = _rf3_ligand_residue_name(
                    chain,
                    fixed_ligands=fixed_ligands,
                )
                _trim_structure_residue_to_atom_names(
                    structure_path=scored_structure,
                    chain_id=str(chain.id),
                    resname=rf3_resname,
                    allowed_atom_names=allowed_atom_names,
                )
                _rename_structure_residue(
                    structure_path=scored_structure,
                    chain_id=str(chain.id),
                    source_resname=rf3_resname,
                    target_resname=_rf3_output_ligand_residue_name(
                        chain,
                        fixed_ligands=fixed_ligands,
                    ),
                )

            summary = response.summary_confidences
            if summary is None and response.summary_confidence_path is not None:
                summary = json.loads(response.summary_confidence_path.read_text(encoding="utf-8"))
            if summary is None:
                raise FileNotFoundError(
                    f"RF3 output for {oligo_name!r} does not include summary confidences."
                )

            residue_scores = _extract_per_residue_plddt_from_structure(
                scored_structure
            )
            plddt[oligo_name] = [np.asarray(residue_scores["overall"], dtype=float)]
            ptm_value = summary.get("ptm")
            iptm_value = summary.get("iptm")
            if ptm_value is not None:
                ptm[oligo_name] = [float(ptm_value)]
            if iptm_value is not None:
                iptm[oligo_name] = [float(iptm_value)]

            if archive is None:
                with self._stage_span("write_io"):
                    _copy_file_and_wait(native_structure, canonical_path)
                    project_structure(canonical_path, out_dir, alias)
            complex_paths[oligo_name] = canonical_path
            chain_pair_score_payload = _coerce_chain_pair_scores(summary)
            if chain_pair_score_payload is not None:
                chain_pair_scores[oligo_name] = chain_pair_score_payload

            for chain in inputs[oligo_name].chains:
                if not isinstance(chain, ProteinChain):
                    continue
                chain_id = str(chain.id)
                if chain_id in residue_scores["by_chain"]:
                    per_proto_scores[chain_id].append(
                        np.asarray(residue_scores["by_chain"][chain_id], dtype=float)
                    )

        scaled_plddt = {
            oligo: Scores._maybe_scale_unit_interval_list(values)
            for oligo, values in plddt.items()
        }
        protomer_plddt = {
            proto: Scores._maybe_scale_unit_interval_list(values)
            for proto, values in per_proto_scores.items()
        }
        overall_metrics = {}
        overall_units = {}
        if ptm:
            overall_metrics["ptm"] = ptm
            overall_units["ptm"] = "fraction"
        if iptm:
            overall_metrics["iptm"] = iptm
            overall_units["iptm"] = "fraction"
        return Scores(
            names=names,
            overall=OverallScores(
                metrics=overall_metrics,
                units=overall_units,
                chain_pair_metrics=chain_pair_scores or None,
            ),
            per_residue=PerResidueScores(
                metrics={"plddt": scaled_plddt},
                units={"plddt": "fraction"} if (scaled_plddt or protomer_plddt) else {},
                protomer_plddt=protomer_plddt or None,
            ),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures=complex_paths),
        )
