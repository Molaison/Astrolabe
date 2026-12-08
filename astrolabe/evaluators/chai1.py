from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
import re
from threading import RLock
from typing import Any

import numpy as np

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.evaluation_conditions import (
    AtomRef, CoreFeature, CovalentBond, CyclicBond, CyclicEncoding, DistanceConstraint, FocusSites,
)
from astrolabe.core.folding_input import CoreInput, Ligand, ProteinChain
from astrolabe.evaluators.runtime_stages import local_evaluator_guard
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    Axis, CoordinateLabel, CoreExecution, CoreInputField, EvaluatorContract, Metric, SampleKey,
    SamplePrediction, StatePrediction, UnsupportedCondition,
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
from astrolabe.evaluators.x_masking import (
    patch_chai1_get_esm_embedding_context,
    preserve_unknown_residue_sequence,
)


_CHAI1_MODULE = None
_CHAI1_SUPPORTS_CONSTRAINTS: bool | None = None
_CHAI1_MODULE_PATH: str | None = None
_CCD_SMILES_CACHE: dict[tuple[str, str], str] = {}
_CHAI_WRITER_LOCK = RLock()


def _ccd_components_file() -> Path:
    candidates = [
        os.environ.get("GH_PROTENIX_CCD"),
        os.environ.get("CHAI_CCD_COMPONENTS_FILE"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(str(candidate))
        if path.exists():
            return path
    raise FileNotFoundError(
        "No CCD components CIF found for Chai1 ligand conversion. "
        "Set GH_PROTENIX_CCD or CHAI_CCD_COMPONENTS_FILE."
    )


def _smiles_from_ccd(code: str) -> str:
    ccd_code = str(code or "").strip().upper()
    if not ccd_code:
        raise ValueError("Chai1 ligand CCD code cannot be empty.")

    ccd_path = _ccd_components_file()
    cache_key = (str(ccd_path), ccd_code)
    if cache_key in _CCD_SMILES_CACHE:
        return _CCD_SMILES_CACHE[cache_key]

    import gemmi

    doc = gemmi.cif.read_file(str(ccd_path))
    block = doc.find_block(ccd_code)
    if block is None:
        raise KeyError(f"CCD code {ccd_code!r} not found in {ccd_path}.")
    loop_item = block.find_loop("_pdbx_chem_comp_descriptor.type")
    if loop_item is None:
        raise ValueError(f"CCD code {ccd_code!r} has no descriptor loop in {ccd_path}.")
    loop = loop_item.get_loop()
    tags = list(loop.tags)
    type_idx = tags.index("_pdbx_chem_comp_descriptor.type")
    descriptor_idx = tags.index("_pdbx_chem_comp_descriptor.descriptor")

    fallback = ""
    for row_idx in range(loop.length()):
        typ = str(loop[row_idx, type_idx]).strip()
        descriptor = str(loop[row_idx, descriptor_idx]).strip().strip('"')
        if not descriptor or descriptor in {"?", ".", "None"}:
            continue
        if "SMILES_CANONICAL" in typ.upper():
            _CCD_SMILES_CACHE[cache_key] = descriptor
            return descriptor
        if not fallback and "SMILES" in typ.upper():
            fallback = descriptor

    if fallback:
        _CCD_SMILES_CACHE[cache_key] = fallback
        return fallback
    raise ValueError(f"CCD code {ccd_code!r} has no SMILES descriptor in {ccd_path}.")


def _chai_ligand_sequence(chain: Ligand) -> str:
    if chain.smiles is not None:
        smiles = str(chain.smiles).strip()
        if not smiles:
            raise ValueError(f"Chai1 ligand chain {chain.id!r} has empty SMILES.")
        return smiles

    if chain.ccd_ids is not None:
        ccd_ids = [str(ccd).strip().upper() for ccd in chain.ccd_ids if str(ccd).strip()]
        if len(ccd_ids) != 1:
            raise ValueError(
                f"Chai1 ligand chain {chain.id!r} requires exactly one CCD id; got {ccd_ids!r}."
            )
        return _smiles_from_ccd(ccd_ids[0])

    raise ValueError(f"Chai1 ligand chain {chain.id!r} must have smiles or ccd_ids.")


def _load_chai1_module(*, preserve_provider_module=False):
    """Prefer vendored chai_lab (supports constraints) over site-packages chai_lab."""
    global _CHAI1_MODULE, _CHAI1_SUPPORTS_CONSTRAINTS, _CHAI1_MODULE_PATH
    if _CHAI1_MODULE is not None and _CHAI1_SUPPORTS_CONSTRAINTS is not None:
        return _CHAI1_MODULE

    import importlib
    import inspect
    import sys

    def _supports_constraints(mod: Any) -> bool:
        try:
            sig = inspect.signature(mod.run_inference)
        except Exception:
            return False
        return "constraint_path" in sig.parameters

    # If a chai_lab package is already imported but lacks constraint support, purge it so we
    # can re-import from vendor/ (if available).
    def _purge_chai_lab() -> None:
        for k in list(sys.modules.keys()):
            if k == "chai_lab" or k.startswith("chai_lab."):
                del sys.modules[k]

    repo_root = Path(__file__).resolve().parents[2]
    vendor_root = repo_root / "vendor" / "chai_lab"

    # Try vendored first.
    if not preserve_provider_module and vendor_root.exists():
        sys.path.insert(0, str(vendor_root))
        _purge_chai_lab()
        try:
            chai1_mod = importlib.import_module("chai_lab.chai1")
            _CHAI1_MODULE_PATH = getattr(chai1_mod, "__file__", None)
            _CHAI1_SUPPORTS_CONSTRAINTS = _supports_constraints(chai1_mod)
            _CHAI1_MODULE = chai1_mod
            return chai1_mod
        except Exception:
            # Fall back to site-packages below.
            pass

    # Fallback: whatever chai_lab is installed in the environment.
    chai1_mod = importlib.import_module("chai_lab.chai1")
    _CHAI1_MODULE_PATH = getattr(chai1_mod, "__file__", None)
    _CHAI1_SUPPORTS_CONSTRAINTS = _supports_constraints(chai1_mod)
    _CHAI1_MODULE = chai1_mod
    return chai1_mod


def _maybe_write_aligned_pqt(
    *,
    msas_dir: Path,
    query_sequence: str,
    unpaired_a3m: str | None,
    paired_a3m: str | None,
    max_unpaired_rows: int | None = None,
    max_paired_rows: int | None = None,
) -> Path | None:
    """Materialize Chai MSAs for a protein sequence when MSA strings exist.

    Chai expects `msa_directory/<sha>.aligned.pqt` files (schema: sequence/source_database/pairing_key/comment).
    Writing these requires a Parquet engine (pyarrow/fastparquet) in the runtime env.

    We currently materialize:
      - unpaired MSA (when provided) as an `.aligned.pqt` file.

    Notes:
      - `paired_a3m` is accepted for API completeness but not yet used (we don't know
        the provenance/source for AF3 paired MSAs; mislabeling it would be subtle).
    """
    query_sequence = str(query_sequence or "").strip()
    if not query_sequence:
        raise ValueError("Chai MSA writing requires a non-empty query_sequence.")

    unpaired_a3m = None if unpaired_a3m is None else str(unpaired_a3m).strip()
    paired_a3m = None if paired_a3m is None else str(paired_a3m).strip()
    if not unpaired_a3m and not paired_a3m:
        return None

    def _ensure_parquet_engine() -> None:
        try:
            import pyarrow  # noqa: F401
            return
        except Exception:
            pass
        try:
            import fastparquet  # noqa: F401
            return
        except Exception:
            pass
        raise ModuleNotFoundError(
            "Chai precomputed MSA writing requires a Parquet engine (pyarrow or fastparquet). "
            "Install it in the `gh` env (see docs/third_party_envs.md)."
        )

    def _expected_basename(seq: str) -> str:
        import hashlib

        seqhash = hashlib.sha256(seq.upper().encode()).hexdigest()
        return f"{seqhash}.aligned.pqt"

    def _parse_a3m_records(text: str) -> list[tuple[str, str]]:
        records: list[tuple[str, str]] = []
        header = ""
        seq_lines: list[str] = []
        for raw in (text or "").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_lines:
                    records.append((header, "".join(seq_lines)))
                header = line[1:].strip()
                seq_lines = []
                continue
            seq_lines.append(line)
        if seq_lines:
            records.append((header, "".join(seq_lines)))
        return records

    msas_dir.mkdir(parents=True, exist_ok=True)
    out_path = msas_dir / _expected_basename(query_sequence)
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    if not unpaired_a3m:
        # Paired MSAs are intentionally ignored for now.
        return None

    _ensure_parquet_engine()
    records = _parse_a3m_records(unpaired_a3m)
    if not records:
        return None

    # Ensure query row exists and is first.
    if records[0][1].replace("-", "").replace(".", "").upper() != query_sequence.upper():
        records.insert(0, ("query", query_sequence))

    if max_unpaired_rows is not None and max_unpaired_rows > 0:
        records = records[: max(1, int(max_unpaired_rows))]

    import pandas as pd

    out_rows: list[dict[str, str]] = []
    for i, (header, seq) in enumerate(records):
        out_rows.append(
            {
                "sequence": str(seq),
                "source_database": "query" if i == 0 else "uniref90",
                "pairing_key": "",
                "comment": str(header or ""),
            }
        )

    aligned_df = pd.DataFrame.from_records(out_rows)
    tmp_out = out_path.with_suffix(out_path.suffix + f".{os.getpid()}.tmp")
    aligned_df.to_parquet(tmp_out, index=False)
    os.replace(str(tmp_out), str(out_path))
    return out_path


def _normalize_explicit_chai_restraints(
    raw_cfg: Any,
    *,
    oligo_name: str,
    seq_by_chain: Mapping[str, str],
) -> list[dict[str, object]]:
    """Normalize explicit Chai restraint rows from config.

    Supported forms:
      chai_restraints:
        - {chainA: A, res_idxA: Q76, chainB: B, res_idxB: C15, connection_type: contact}

      chai_restraints:
        AB:
          - {chainA: A, res_idxA: Q76, chainB: B, res_idxB: C15, connection_type: contact}
    """
    if raw_cfg is None:
        return []

    def _to_plain(value: Any) -> Any:
        if hasattr(value, "items") and not isinstance(value, dict):
            return {k: _to_plain(value[k]) for k in value.keys()}
        if isinstance(value, list):
            return [_to_plain(x) for x in value]
        return value

    cfg = _to_plain(raw_cfg)
    direct_keys = {
        "chainA",
        "res_idxA",
        "chainB",
        "res_idxB",
        "connection_type",
        "confidence",
        "min_distance_angstrom",
        "max_distance_angstrom",
        "comment",
        "restraint_id",
    }

    if isinstance(cfg, Mapping) and not (set(cfg.keys()) & direct_keys):
        cfg = cfg.get(str(oligo_name))
        if cfg is None:
            return []

    if isinstance(cfg, Mapping):
        raw_rows: list[Any] = [cfg]
    elif isinstance(cfg, Sequence) and not isinstance(cfg, (str, bytes)):
        raw_rows = list(cfg)
    else:
        raise ValueError(
            "chai_restraints must be a row mapping, a list of row mappings, or a per-oligomer mapping."
        )

    def _normalize_res_idx(raw_value: Any, *, chain_id: str, field_name: str) -> str:
        if raw_value is None:
            raise ValueError(f"chai_restraints.{field_name} is required")
        text = str(raw_value).strip()
        if not text:
            raise ValueError(f"chai_restraints.{field_name} must be non-empty")
        if text.isdigit():
            pos = int(text)
            seq = seq_by_chain.get(chain_id)
            if seq is None:
                raise ValueError(f"chai_restraints references unknown chain {chain_id!r}")
            if pos <= 0 or pos > len(seq):
                raise ValueError(
                    f"chai_restraints.{field_name} position {pos} is out of range for chain {chain_id!r} (1..{len(seq)})."
                )
            return f"{seq[pos - 1]}{pos}"
        return text

    rows: list[dict[str, object]] = []
    for idx, raw_row in enumerate(raw_rows):
        if not isinstance(raw_row, Mapping):
            raise ValueError(f"chai_restraints row #{idx} must be a mapping, got {type(raw_row)!r}")
        missing = [key for key in ("chainA", "res_idxA", "chainB", "res_idxB", "connection_type") if key not in raw_row]
        if missing:
            raise ValueError(f"chai_restraints row #{idx} is missing keys: {missing}")

        chain_a = str(raw_row["chainA"]).strip()
        chain_b = str(raw_row["chainB"]).strip()
        if chain_a not in seq_by_chain or chain_b not in seq_by_chain:
            raise ValueError(
                f"chai_restraints row #{idx} references unknown chains {(chain_a, chain_b)!r}; present={sorted(seq_by_chain)}"
            )

        rows.append(
            {
                "chainA": chain_a,
                "res_idxA": _normalize_res_idx(raw_row["res_idxA"], chain_id=chain_a, field_name="res_idxA"),
                "chainB": chain_b,
                "res_idxB": _normalize_res_idx(raw_row["res_idxB"], chain_id=chain_b, field_name="res_idxB"),
                "connection_type": str(raw_row["connection_type"]).strip(),
                "confidence": float(raw_row.get("confidence", 1.0)),
                "min_distance_angstrom": float(raw_row.get("min_distance_angstrom", 0.0)),
                "max_distance_angstrom": float(raw_row.get("max_distance_angstrom", 6.0)),
                "comment": str(raw_row.get("comment", "user_chai_restraint")),
                "restraint_id": str(raw_row.get("restraint_id", f"user_restraint_{idx}")),
            }
        )
    return rows


class _ChaiCoreRestraints(dict):
    """Projected native rows, distinct from any caller's legacy constraint_ir."""


@dataclass(frozen=True)
class ChaiWrittenSample:
    path: Path
    coordinates: bytes
    plddt_axis: Axis
    pair_axis: Axis


@dataclass(frozen=True)
class ChaiCoreOutput:
    candidates: Any
    written_samples: tuple[ChaiWrittenSample, ...]


def _chai_writer_axes(batch, chain_names):
    """Use the same batch and asym IDs as the native confidence heads and CIF writer."""
    token = Axis("token")
    fields = ("token_asym_id", "token_residue_index", "token_exists_mask",
              "atom_token_index", "atom_exists_mask")
    if any(field not in batch for field in fields):
        return token, token
    asym, residue, token_exists, atom_to_token, atom_exists = (
        np.asarray(batch[field])[0] for field in fields
    )
    # run_folding_on_context applies token_exists_mask independently to both
    # pair dimensions. Its pLDDT is a bincount over unpadded atom_token_index.
    pair_indices = np.flatnonzero(token_exists)
    plddt_indices = np.unique(atom_to_token[atom_exists.astype(bool)])

    def axis(indices):
        labels = []
        for index in indices:
            chain = chain_names.get(int(asym[index]))
            position = int(residue[index]) + 1  # same numbering as save_to_cif
            if chain is None or position < 1:
                return token
            labels.append(CoordinateLabel(chain, position))
        return Axis("token", tuple(labels)) if labels else token

    pair_axis = axis(pair_indices)
    plddt_axis = (
        axis(plddt_indices)
        if np.array_equal(plddt_indices, np.arange(len(plddt_indices)))
        else token
    )
    return plddt_axis, pair_axis


def run_chai_inference(module, *, capture_samples=False, **options):
    """Capture labelled observations at the native writer, within one call."""
    with _CHAI_WRITER_LOCK, patch_chai1_get_esm_embedding_context(module):
        writer = getattr(module, "save_to_cif", None)
        if not capture_samples or writer is None:
            return module.run_inference(**options)
        written = []
        async_writer = getattr(writer, "chai1_opt_lever", None) == "tailasync"

        @wraps(writer)
        def save_to_cif(coords, output_batch, write_path, asym_entity_names, bfactors=None):
            writer(coords=coords, output_batch=output_batch, write_path=write_path,
                   asym_entity_names=asym_entity_names, bfactors=bfactors)
            plddt, pair = _chai_writer_axes(output_batch, asym_entity_names)
            path = Path(write_path).resolve()
            written.append((path, None if async_writer else path.read_bytes(), plddt, pair))

        module.save_to_cif = save_to_cif
        try:
            candidates = module.run_inference(**options)
        finally:
            module.save_to_cif = writer
        if not written:
            return candidates
        # The tailasync provider joins all writes before returning candidates.
        samples = tuple(
            ChaiWrittenSample(path, path.read_bytes() if contents is None else contents, plddt, pair)
            for path, contents, plddt, pair in written
        )
    return ChaiCoreOutput(candidates, samples)


def _chai_core_samples(prepared, candidates, *, seed, written_samples=()):
    """StructureCandidates owns the joint ordering of paths, ranking and confidence."""
    paths = candidates.cif_paths
    if not (len(paths) == len(candidates.ranking_data) == len(candidates.plddt)
            == len(candidates.pae) == len(candidates.pde)):
        raise ValueError("Chai1 native candidate paths and confidence axes differ in size")
    samples = []
    root = Path(prepared["output_dir"]).resolve()
    token_axis, chain_axis = Axis("token"), Axis("chain")
    written = {sample.path: sample for sample in written_samples}
    resolved_paths = tuple(Path(path).resolve() for path in paths)
    if len(set(resolved_paths)) != len(paths):
        raise ValueError("Chai1 native sample coordinate paths are duplicated")
    if written_samples and (len(written) != len(written_samples) or written.keys() != set(resolved_paths)):
        raise ValueError("Chai1 writer receipt does not match the native sample paths")
    for index, (path, ranking) in enumerate(zip(resolved_paths, candidates.ranking_data, strict=True)):
        native_id = path.relative_to(root).as_posix()
        observed = written.get(path)
        if observed is not None and (not path.is_file() or path.read_bytes() != observed.coordinates):
            raise ValueError(f"Chai1 {native_id}: coordinates differ from the native writer receipt")
        plddt_axis = observed.plddt_axis if observed is not None else token_axis
        pair_axis = observed.pair_axis if observed is not None else token_axis
        match = re.fullmatch(r"(?:trunk_(\d+)/)?pred\.model_idx_\d+\.cif", native_id)
        sample_seed = (int(seed) + int(match[1] or 0)) if match and seed is not None else None
        chain_ptm = np.asarray(ranking.ptm_scores.per_chain_ptm, dtype=float)
        pair_iptm = np.asarray(ranking.ptm_scores.per_chain_pair_iptm, dtype=float)
        metrics = (
            Metric("ranking_score", np.asarray(ranking.aggregate_score).item(), "native"),
            Metric("ptm", np.asarray(ranking.ptm_scores.complex_ptm).item(), "fraction"),
            Metric("iptm", np.asarray(ranking.ptm_scores.interface_ptm).item(), "fraction"),
            Metric("token_plddt", np.asarray(candidates.plddt[index]), "fraction", (plddt_axis,)),
            Metric("pae", np.asarray(candidates.pae[index]), "angstrom", (pair_axis, pair_axis)),
            Metric("pde", np.asarray(candidates.pde[index]), "angstrom", (pair_axis, pair_axis)),
            Metric("chain_ptm", chain_ptm.reshape(chain_ptm.shape[-1:]), "fraction", (chain_axis,)),
            Metric("chain_pair_iptm", pair_iptm.reshape(pair_iptm.shape[-2:]), "fraction", (chain_axis, chain_axis)),
        )
        samples.append(SamplePrediction(SampleKey(native_id, sample_seed), path if path.is_file() else None, metrics))
    return tuple(samples)


class Chai1Evaluator(Evaluator):
    core_contract = EvaluatorContract(
        conditions=frozenset({CoreFeature.BOND, CoreFeature.CYCLIC_BOND, CoreFeature.CYCLIC_ENCODING,
                              CoreFeature.FOCUS, CoreFeature.DISTANCE, CoreFeature.CHAI_RESTRAINTS}),
        execution=CoreExecution.MIXED,
        inputs=frozenset({CoreInputField.PROTEIN, CoreInputField.SMILES, CoreInputField.CCD,
                          CoreInputField.UNPAIRED_MSA, CoreInputField.LEGACY_BONDS}),
    )

    def _project_core_condition(self, state: str, fold: CoreInput, value) -> CoreInput:
        from astrolabe.core.evaluation_conditions import BackendConstraint

        if not isinstance(value, (CovalentBond, CyclicEncoding, DistanceConstraint, FocusSites, BackendConstraint)):
            return super()._project_core_condition(state, fold, value)
        if len(fold.name) != len(fold.chains):
            raise UnsupportedCondition("Chai1 legacy FASTA writer requires one state-name entry per input chain")
        proteins = {chain.id: chain.sequence for chain in fold.protein_chains}
        if len({chain.id for chain in fold.chains}) != len(fold.chains):
            raise UnsupportedCondition("Chai1 conditions require unique physical chain IDs")
        native_chains = self._core_native_chains(fold)

        def residue(ref):
            sequence = proteins.get(ref.chain_id)
            if not sequence or ref.residue_index > len(sequence):
                raise UnsupportedCondition(f"Chai1 endpoint {ref!r} is not a present protein residue")
            return f"{sequence[ref.residue_index - 1]}{ref.residue_index}"

        if isinstance(value, CyclicEncoding):
            import inspect

            names = ("cyclic_subchains", "cyclic_relative_patches")
            if self.model_runner is None:
                available = inspect.signature(_load_chai1_module().run_inference).parameters
                capable = all(name in available for name in names)
            else:
                capable = getattr(self.model_runner, "supports_cyclic_encoding", False)
            if capable is not True:
                raise UnsupportedCondition("Chai1 owner does not attest support for cyclic encoding")
            if (fold.cyclic_chain_ids or fold.cyclic_relative_patches
                    or (fold.constraint_ir or {}).get("cyclic_encoding")):
                raise UnsupportedCondition("Chai1 cyclic encoding must be supplied once per input")
            for chain in value.chain_ids:
                if len(proteins.get(chain, "")) <= 2:
                    raise UnsupportedCondition("Chai1 cyclic wrapping needs a present protein chain of length >2")
            for patch in value.relative_patches:
                size = len(proteins.get(patch.chain_id, ""))
                if not patch.offsets or any(not (1 <= rel.residue_i <= size and 1 <= rel.residue_j <= size)
                                            for rel in patch.offsets):
                    raise UnsupportedCondition(f"Chai1 invalid protein cyclic offsets for {patch.chain_id!r}")
            outgoing = _ChaiCoreRestraints(fold.constraint_ir or {})
            outgoing["cyclic_encoding"] = (
                [native_chains[chain] for chain in value.chain_ids] or None,
                [{"chain_id": native_chains[patch.chain_id],
                  "offsets": [(rel.residue_i, rel.residue_j, rel.offset) for rel in patch.offsets]}
                 for patch in value.relative_patches] or None,
            )
            return replace(fold, constraint_ir=outgoing)

        if self.model_runner is None:
            _load_chai1_module()
            supports_restraints = _CHAI1_SUPPORTS_CONSTRAINTS
        else:
            supports_restraints = getattr(self.model_runner, "supports_constraints", None)
        if supports_restraints is not True:
            raise UnsupportedCondition("Chai1 owner has no native constraint_path support")

        if isinstance(value, BackendConstraint):
            if value.backend != "chai1":
                raise UnsupportedCondition("Chai1 cannot consume a constraint payload for another backend")
            seq_by_chain = {chain.id: chain.sequence for chain in fold.protein_chains}
            rows = _normalize_explicit_chai_restraints(
                value.payload, oligo_name=state, seq_by_chain=seq_by_chain,
            )
            if not rows:
                raise UnsupportedCondition(f"Chai restraint payload has no rows for {state!r}")
            outgoing = _ChaiCoreRestraints(fold.constraint_ir or {})
            outgoing["rows"] = (*outgoing.get("rows", ()), *rows)
            return replace(fold, constraint_ir=outgoing)

        if isinstance(value, CovalentBond):
            if isinstance(value, CyclicBond) and (value.target_distance is not None or value.is_head_to_tail):
                raise UnsupportedCondition("Chai1 legacy bonds do not encode cyclic distance/head-to-tail metadata")
            if value.order is not None:
                raise UnsupportedCondition("Chai1 covalent restraints have no explicit bond-order channel")
            for endpoint in (value.first, value.second):
                residue(endpoint)
                if native_chains[endpoint.chain_id] != endpoint.chain_id:
                    raise UnsupportedCondition("Chai1 legacy bond writer needs FASTA names to match native subchains")
            pair = (value.first.as_triple(), value.second.as_triple())
            existing = tuple(fold.bonded_atom_pairs or ())
            if any({tuple(a), tuple(b)} == set(pair) for a, b in existing):
                return fold
            return replace(fold, bonded_atom_pairs=(*existing, pair))

        outgoing = _ChaiCoreRestraints(fold.constraint_ir or {})
        rows = list(outgoing.get("rows", ()))

        def add_row(chain_a, residue_a, chain_b, residue_b, kind, upper):
            rows.append({
                "chainA": native_chains[chain_a], "res_idxA": residue_a,
                "chainB": native_chains[chain_b], "res_idxB": residue_b,
                "connection_type": kind, "confidence": 1.0,
                "min_distance_angstrom": 0.0, "max_distance_angstrom": upper,
                "comment": "astrolabe_core", "restraint_id": f"core_restraint_{len(rows)}",
            })

        if isinstance(value, FocusSites):
            if value.max_distance != 6.0:
                # Chai restraint CSV carries the maximum-distance field directly.
                focus_distance = value.max_distance
            else:
                focus_distance = 6.0
            if not value.partner_chains or any(isinstance(site, AtomRef) for site in value.sites):
                raise UnsupportedCondition("Chai1 pocket needs residue sites and explicit partner chains")
            for site in value.sites:
                label = residue(site)
                for partner in value.partner_chains:
                    if partner == site.chain_id or partner not in native_chains:
                        raise UnsupportedCondition("Chai1 pocket requires a different present partner chain")
                    # The typed focus hint uses Astrolabe's existing pocket default.
                    add_row(partner, "", site.chain_id, label, "pocket", focus_distance)
        else:
            if (isinstance(value.first, AtomRef) or isinstance(value.second, AtomRef)
                    or value.lower_angstrom not in (None, 0)):
                raise UnsupportedCondition("Chai1 contact features consume residue endpoints and only the upper bound")
            if value.first.chain_id == value.second.chain_id:
                raise UnsupportedCondition("Chai1 contact restraints require different chains")
            first, second = residue(value.first), residue(value.second)
            endpoints = {(native_chains[value.first.chain_id], first), (native_chains[value.second.chain_id], second)}
            if any(row["connection_type"] == "contact"
                   and {(row["chainA"], row["res_idxA"]), (row["chainB"], row["res_idxB"])} == endpoints
                   for row in rows):
                raise UnsupportedCondition("Chai1 would overwrite a distance condition for the same endpoints")
            add_row(value.first.chain_id, first, value.second.chain_id, second,
                    "contact", value.upper_angstrom)
        outgoing["rows"] = tuple(rows)
        return replace(fold, constraint_ir=outgoing)

    def _core_native_chains(self, fold):
        from astrolabe.utils.mmcif_ids import int_id_to_str_id

        named = self.model_config.get("fasta_names_as_cif_chains", False)
        return {chain.id: chain.id if named else int_id_to_str_id(index)
                for index, chain in enumerate(fold.chains, 1)}

    def _evaluate_core_projected(self, inputs, runtime_config):
        for fold in inputs.values():
            msa_by_sequence = {}
            for chain in fold.protein_chains:
                msa = str(chain.unpaired_msa or "").strip()
                sequence = chain.sequence.upper()
                if sequence in msa_by_sequence and msa_by_sequence[sequence] != msa:
                    raise UnsupportedCondition("Chai1 cannot assign different MSAs to identical query sequences")
                msa_by_sequence[sequence] = msa
            if len(fold.name) != len(fold.chains):
                raise UnsupportedCondition("Chai1 legacy FASTA writer requires one state-name entry per input chain")
            if any(ligand.smiles is None and len(ligand.ccd_ids or ()) != 1 for ligand in fold.ligands):
                raise UnsupportedCondition("Chai1 only converts one CCD component per ligand chain")
            if fold.bonded_atom_pair_meta:
                raise UnsupportedCondition("Chai1 does not consume legacy bond metadata")
            if fold.bonded_atom_pairs:
                lengths = {chain.id: len(chain.sequence) for chain in fold.protein_chains}
                native = self._core_native_chains(fold)
                for pair in fold.bonded_atom_pairs:
                    for chain, position, _ in pair:
                        if native.get(chain) != chain or not 1 <= position <= lengths.get(chain, 0):
                            raise UnsupportedCondition("Chai1 legacy bonds require native-matching protein endpoints")
        if self.model_config.get("use_msa_server", False) and any(
            chain.unpaired_msa for fold in inputs.values() for chain in fold.protein_chains
        ):
            raise UnsupportedCondition("Chai1 server mode would disregard a supplied unpaired MSA")
        prepared = self.prepare_input(inputs, runtime_config, core=True)
        # Upstream Chai has neither cyclic keyword; do not send absent options
        # on the Core route.
        for values in prepared.values():
            for key in ("cyclic_subchains", "cyclic_relative_patches"):
                if values.get(key) is None:
                    values.pop(key, None)
        output = self.run_function(prepared, core=True)
        candidates_by_state = {
            state: result.candidates if isinstance(result, ChaiCoreOutput) else result
            for state, result in output.items()
        }
        predictions = []
        for state, candidates in candidates_by_state.items():
            result = output[state]
            samples = _chai_core_samples(
                prepared[state], candidates, seed=self.model_config.get("seed"),
                written_samples=result.written_samples if isinstance(result, ChaiCoreOutput) else (),
            )
            selected = np.argmax([rank.aggregate_score for rank in candidates.ranking_data])
            predictions.append(StatePrediction(state, samples, samples[selected].key))
        scores = self.prepare_output(candidates_by_state, inputs, runtime_config)
        return scores, tuple(predictions)
    def __init__(self, model_config, output_dir, model_runner=None):
        self.output_dir = output_dir
        self.model_config = model_config
        self.model_runner = model_runner
        from astrolabe.evaluators.native_daemons import NativeChai1Runner

        if model_runner is None:
            execution = CoreExecution.LOCAL
        elif isinstance(model_runner, NativeChai1Runner):
            execution = CoreExecution.DAEMON
        else:
            execution = CoreExecution.MIXED
        self.core_contract = replace(self.core_contract, execution=execution)

    def shutdown(self) -> None:
        shutdown_model_handles(self.model_runner)

    @local_evaluator_guard("chai1", "model_runner")
    def run_function(self, input_feat, *, core=False):
        output = {}
        start = time.time()
        import torch

        model_kwargs = dict(self.model_config)
        if model_kwargs.get("device") is None:
            model_kwargs["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.model_runner is not None:
            supports_constraints = getattr(self.model_runner, "supports_constraints", None)
            run_inference = (
                getattr(self.model_runner, "run_core_inference", self.model_runner.run_inference)
                if core else self.model_runner.run_inference
            )
            for oligo_name, cplx_input in input_feat.items():
                if (
                    cplx_input.get("constraint_path") is not None
                    and supports_constraints is not True
                ):
                    raise TypeError(
                        "The configured Chai1 model owner does not support `constraint_path`."
                    )
                output[oligo_name] = run_inference(
                    **cplx_input,
                    **model_kwargs,
                )
            return output

        chai1 = _load_chai1_module()
        for oligo_name, cplx_input in input_feat.items():
            if cplx_input.get("constraint_path") is not None and _CHAI1_SUPPORTS_CONSTRAINTS is not True:
                raise TypeError(
                    "This chai_lab installation does not support `constraint_path` "
                    f"(chai1={_CHAI1_MODULE_PATH}). Use the vendored version under "
                    f"{Path(__file__).resolve().parents[2] / 'vendor' / 'chai_lab'}."
                )
            output[oligo_name] = run_chai_inference(
                chai1, capture_samples=core, **cplx_input, **model_kwargs,
            )
        end = time.time()
        logging.info(f"Chai1 inference took {end - start:.2f} seconds")
        return output

    def prepare_input(self, inputs, runtime_config, *, core=False):
        runtime_ctx = resolve_runtime_context()
        step = runtime_ctx.current_run_state.step
        out_dir = runtime_ctx.runtime_resources.out_dir
        result = {}
        from astrolabe.core.binding_site import parse_binding_site

        for oligo_name, inp in inputs.items():
            fasta_file = (
                out_dir
                / "sequences"
                / f"step_{step:03d}_{oligo_name}_input.fasta"
            )
            output_dir = self.output_dir / f"step_{step:03d}_{oligo_name}"
            if core:
                output_dir.parent.mkdir(parents=True, exist_ok=True)
                # Native Chai requires an empty output directory. A second
                # request at the same step must not reopen the first sample.
                output_dir = Path(tempfile.mkdtemp(prefix=f"{output_dir.name}-core-", dir=output_dir.parent))
            msas_dir = (
                out_dir
                / "sequences"
                / "chai1_msas"
                / str(oligo_name)
            )

            fasta_file.parent.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Chai expects a fasta on disk; write it from the current chains.
            lines = []
            chains_with_msa: list[str] = []
            use_msa_server = bool(dict(self.model_config).get("use_msa_server", False))
            for fallback_chain_id, chain in zip(inp.name, inp.chains):
                chain_id = str(getattr(chain, "id", fallback_chain_id))
                if isinstance(chain, ProteinChain):
                    seq = getattr(chain, "sequence", None)
                    if not seq:
                        raise ValueError(f"Empty sequence for chain {chain_id}")
                    seq = preserve_unknown_residue_sequence(str(seq), evaluator="chai1")
                    lines.append(f">protein|{chain_id}")
                    lines.append(seq)
                    if not use_msa_server and str(getattr(chain, "unpaired_msa", "") or "").strip():
                        chains_with_msa.append(str(chain_id))
                    continue

                if isinstance(chain, Ligand):
                    lines.append(f">ligand|{chain_id}")
                    lines.append(_chai_ligand_sequence(chain))
                    continue

                if not isinstance(chain, ProteinChain):
                    raise TypeError(
                        f"Chai1Evaluator only supports ProteinChain and Ligand, got {type(chain)}"
                    )

            tmp_path = fasta_file.with_suffix(fasta_file.suffix + f".{os.getpid()}.tmp")
            tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(str(tmp_path), str(fasta_file))

            seq_by_chain = {}
            for fallback_chain_id, chain in zip(inp.name, inp.chains):
                if not isinstance(chain, ProteinChain):
                    continue
                seq_by_chain[str(getattr(chain, "id", fallback_chain_id))] = (
                    preserve_unknown_residue_sequence(
                        str(getattr(chain, "sequence")), evaluator="chai1"
                    )
                )

            def _aa_at(chain_id: str, pos: int) -> str:
                seq = seq_by_chain.get(str(chain_id))
                if seq is None:
                    raise ValueError(f"Unknown chain {chain_id!r}")
                if pos <= 0 or pos > len(seq):
                    raise ValueError(f"Residue position {pos} out of range (1..{len(seq)})")
                return seq[pos - 1]

            rows: list[dict[str, object]] = []

            core_restraints = inp.constraint_ir if isinstance(getattr(inp, "constraint_ir", None), _ChaiCoreRestraints) else {}
            rows.extend(core_restraints.get("rows", ()))

            bonded = getattr(inp, "bonded_atom_pairs", None) or []
            if bonded:
                offset = len(rows)
                for idx, (atom1, atom2) in enumerate(bonded):
                    c1, r1, a1 = atom1
                    c2, r2, a2 = atom2
                    c1s = str(c1)
                    c2s = str(c2)
                    # Skip constraints for single-chain stages (e.g. "A" before "AB").
                    if c1s not in seq_by_chain or c2s not in seq_by_chain:
                        logging.info(
                            "Skip cyclization covalent bond for '%s': missing chains (c1=%s present=%s, c2=%s present=%s)",
                            oligo_name,
                            c1s,
                            c1s in seq_by_chain,
                            c2s,
                            c2s in seq_by_chain,
                        )
                        continue

                    rows.append(
                        {
                            "chainA": c1s,
                            "res_idxA": f"{_aa_at(c1s, int(r1))}{int(r1)}@{str(a1)}",
                            "chainB": c2s,
                            "res_idxB": f"{_aa_at(c2s, int(r2))}{int(r2)}@{str(a2)}",
                            "connection_type": "covalent",
                            "confidence": 1.0,
                            "min_distance_angstrom": 0.0,
                            "max_distance_angstrom": 0.0,
                            "comment": "auto_cyclization",
                            "restraint_id": f"restraint_{offset + idx}",
                        }
                    )

            constraint_path: Path | None = None
            if rows:
                constraint_path = (
                    out_dir
                    / "sequences"
                    / "chai1_constraints"
                    / f"step_{step:03d}_{oligo_name}.restraints"
                )
                constraint_path.parent.mkdir(parents=True, exist_ok=True)
                import csv

                header = [
                    "chainA",
                    "res_idxA",
                    "chainB",
                    "res_idxB",
                    "connection_type",
                    "confidence",
                    "min_distance_angstrom",
                    "max_distance_angstrom",
                    "comment",
                    "restraint_id",
                ]
                tmp = constraint_path.with_suffix(
                    constraint_path.suffix + f".{os.getpid()}.tmp"
                )
                with tmp.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=header)
                    w.writeheader()
                    for row in rows:
                        w.writerow(row)
                os.replace(str(tmp), str(constraint_path))

            msa_directory: Path | None = None
            if not use_msa_server:
                if core and chains_with_msa:
                    # Chai indexes by query sequence and treats every file in
                    # the supplied directory as eligible. Don't reuse stale
                    # rows from a preceding request with the same sequence.
                    msas_dir.mkdir(parents=True, exist_ok=True)
                    msas_dir = Path(tempfile.mkdtemp(prefix=f"core_step_{step:03d}_", dir=msas_dir))
                wrote_any = False
                for chain_id, chain in zip(inp.name, inp.chains):
                    if not isinstance(chain, ProteinChain):
                        continue
                    unpaired = getattr(chain, "unpaired_msa", None)
                    paired = getattr(chain, "paired_msa", None)
                    query_sequence = preserve_unknown_residue_sequence(
                        str(getattr(chain, "sequence")), evaluator="chai1"
                    )
                    out = _maybe_write_aligned_pqt(
                        msas_dir=msas_dir,
                        query_sequence=query_sequence,
                        unpaired_a3m=unpaired,
                        paired_a3m=paired,
                    )
                    wrote_any = wrote_any or (out is not None)
                if wrote_any:
                    msa_directory = msas_dir
                    logging.info(
                        "Chai1Evaluator using msa_directory=%s (chains_with_unpaired_msa=%s)",
                        msa_directory,
                        ",".join(chains_with_msa) if chains_with_msa else "<none>",
                    )

            result[oligo_name] = {
                "fasta_file": fasta_file,
                "output_dir": output_dir,
                "constraint_path": constraint_path,
                "msa_directory": msa_directory,
                "cyclic_subchains": [
                    str(proto_chain_id)
                    for proto_chain_id, chain in zip(inp.name, inp.chains)
                    if str(getattr(chain, "id", "")) in {
                        str(cid)
                        for cid in (getattr(inp, "cyclic_chain_ids", None) or ())
                    }
                ]
                or None,
                "cyclic_relative_patches": [
                    {
                        "chain_id": str(patch.chain_id),
                        "offsets": [
                            (int(rel.residue_i), int(rel.residue_j), int(rel.offset))
                            for rel in patch.offsets
                        ],
                    }
                    for patch in (getattr(inp, "cyclic_relative_patches", None) or ())
                ]
                or None,
            }
            if cyclic_encoding := core_restraints.get("cyclic_encoding"):
                result[oligo_name]["cyclic_subchains"], result[oligo_name]["cyclic_relative_patches"] = cyclic_encoding

        return result

    def prepare_output(self, output, inputs, runtime_config):
        per_chain_plddt = defaultdict(list)
        pae = {}
        ptm = {}
        iptm = {}
        pde = {}
        plddt_per_complex = {}
        chain_pair_scores = {}
        complex_paths = {}
        for oligo_name, input in inputs.items():
            res_idx = 0
            this_score = output[oligo_name]
            sample_plddt = np.asarray(this_score.plddt)
            for chain_id, chain in zip(input.name, input.chains):
                if isinstance(chain, ProteinChain):
                    per_chain_plddt[chain_id] = [
                        plddt
                        for plddt in sample_plddt[
                            :, res_idx : res_idx + len(chain.sequence)
                        ]
                        * 100
                    ]
                    res_idx += len(chain.sequence)

            plddt_per_complex[oligo_name] = Scores._maybe_scale_unit_interval_list(
                [np.mean(sample_plddt)]
            )
            ptm[oligo_name] = [
                np.asarray(score.ptm_scores.complex_ptm).item()
                for score in this_score.ranking_data
            ]
            iptm[oligo_name] = [
                np.asarray(score.ptm_scores.interface_ptm).item()
                for score in this_score.ranking_data
            ]
            chain_pair_scores[oligo_name] = {
                "chain_ptm": [
                    np.asarray(score.ptm_scores.per_chain_ptm, dtype=float)
                    for score in this_score.ranking_data
                ],
                "chain_pair_iptm": [
                    np.asarray(score.ptm_scores.per_chain_pair_iptm, dtype=float)
                    for score in this_score.ranking_data
                ],
                "chain_plddt": [
                    np.asarray(score.plddt_scores.per_chain_plddt, dtype=float)
                    for score in this_score.ranking_data
                ],
            }
            # Native arrays carry an explicit candidate batch dimension. Keep
            # the evaluation series unbound to SampleKey, and keep each matrix
            # in residue_pair instead of treating batch as another site axis.
            pde[oligo_name] = [np.asarray(matrix) for matrix in this_score.pde]
            pae[oligo_name] = [np.asarray(matrix) for matrix in this_score.pae]
            ranking = [score.aggregate_score for score in this_score.ranking_data]
            which_best = np.argmax(ranking)
            runtime_ctx = resolve_runtime_context()
            out_dir = runtime_ctx.runtime_resources.out_dir
            complex_paths[oligo_name] = (
                structure_directory(out_dir, getattr(self, "alias", None))
                / f"step_{runtime_ctx.current_run_state.step:03d}_{oligo_name}_model.cif"
            )
            shutil.copy(this_score.cif_paths[which_best], complex_paths[oligo_name])
            project_structure(complex_paths[oligo_name], out_dir, getattr(self, "alias", None))

        protomer_plddt = {
            proto: Scores._maybe_scale_unit_interval_list(values)
            for proto, values in per_chain_plddt.items()
        }
        overall_units = {}
        if plddt_per_complex:
            overall_units["plddt"] = "fraction"
        if ptm:
            overall_units["ptm"] = "fraction"
        if iptm:
            overall_units["iptm"] = "fraction"
        pair_units = {}
        if pae:
            pair_units["pae"] = "angstrom"
        if pde:
            pair_units["pde"] = "angstrom"
        return Scores(
            names=list(inputs.keys()),
            overall=OverallScores(
                metrics={"plddt": plddt_per_complex, "ptm": ptm, "iptm": iptm},
                units=overall_units,
                chain_pair_metrics=chain_pair_scores or None,
            ),
            per_residue=PerResidueScores(
                protomer_plddt=protomer_plddt,
                units={"plddt": "fraction"} if protomer_plddt else {},
            ),
            residue_pair=ResiduePairScores(
                metrics={"pae": pae, "pde": pde},
                units=pair_units,
            ),
            artifacts=ScoreArtifacts(structures=complex_paths),
        )
