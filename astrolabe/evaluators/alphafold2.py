from __future__ import annotations

import gzip
import logging
import threading
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Dict, Iterable, List, Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBParser

from alphafold.common import protein

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.chain_resolution import chain_ids_for_oligo
from astrolabe.core.cyclization import build_cyclic_offset_matrix
from astrolabe.core.evaluation_conditions import AF2InitialGuess, CoreFeature, CyclicEncoding
from astrolabe.core.folding_input import CoreInput
from astrolabe.core.msa_utils import parse_a3m_sequences
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.async_io import get_default_writer, wait_for_path
from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    diff_same_length_sequences,
    preparation_reuse_enabled,
)
from astrolabe.evaluators.runtime_stages import local_evaluator_guard
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    Axis, CompilationStrategy, CoordinateLabel, CoreExecution, CoreInputField,
    EvaluatorContract, Metric, SampleKey, SamplePrediction, StatePrediction, UnsupportedCondition,
)
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.utils import shutdown_model_handles
from astrolabe.evaluators.scores import OverallScores, PerResidueScores, ResiduePairScores, ScoreArtifacts, Scores
from astrolabe.evaluators.wrappers.alphafold import (
    _make_msa_features_from_homology,
    _make_template_features_from_af3,
    make_AF2_features,
    make_AFM_features,
)
from astrolabe.utils.constant import DEFAULT_SEEDS

logger = logging.getLogger(__name__)


def _replace_a3m_query(sequence: str, msa_text: str | None) -> str | None:
    if not msa_text:
        return msa_text
    records = parse_a3m_sequences(msa_text)
    if not records or records[0][1] == sequence:
        return msa_text
    lines = msa_text.splitlines()
    first_header = next(
        (index for index, line in enumerate(lines) if line.lstrip().startswith(">")),
        None,
    )
    if first_header is None:
        return msa_text
    next_header = next(
        (index for index in range(first_header + 1, len(lines))
         if lines[index].lstrip().startswith(">")),
        len(lines),
    )
    rebuilt = lines[:first_header + 1] + [sequence] + lines[next_header:]
    return "\n".join(rebuilt) + ("\n" if msa_text.endswith("\n") else "")


def _af2_template_signature(chain) -> tuple:
    """Stable identity for a chain's templates, independent of query residues."""
    rows = []
    for template in getattr(chain, "templates", None) or ():
        mapping = getattr(template, "query_to_template_map", None) or {}
        rows.append((
            getattr(template, "mmcif", None) or getattr(template, "pdb", None) or "",
            tuple(sorted((int(k), int(v)) for k, v in dict(mapping).items())),
        ))
    return tuple(rows)

@dataclass(frozen=True, slots=True, kw_only=True)
class _AF2Input(CoreInput):
    initial_guess: AF2InitialGuess | None = None


def _af2_sample(index: int, result, structure, residue, chain):
    key = SampleKey(f"prediction-{index}", int(result["seed"]))
    prediction = result["prediction"]
    metrics = []
    for native_name, name, unit, axes in (
        ("plddt", "plddt", "percent", (residue,)),
        ("ptm", "ptm", "fraction", ()),
        ("iptm", "iptm", "fraction", ()),
        ("predicted_aligned_error", "pae", "angstrom", (residue, residue)),
        ("chain_ptm", "chain_ptm", "fraction", (chain,)),
        ("chain_pair_iptm", "chain_pair_iptm", "fraction", (chain, chain)),
        ("ranking_confidence", "ranking_confidence", "unitless", ()),
    ):
        value = prediction.get(native_name)
        if value is not None:
            shape = np.shape(value)
            axes = tuple(
                axis if axis.labels is None or len(axis.labels) == size else Axis(axis.kind)
                for axis, size in zip(axes, shape, strict=True)
            )
            metrics.append(Metric(name, np.asarray(value) if axes else float(value), unit, axes))
    return SamplePrediction(key, structure, tuple(metrics))


class AlphaFold2Evaluator(Evaluator):
    """AlphaFold2 evaluator using the same prepare/run/output interface as AF3."""

    _staged_evaluation = True
    core_contract = EvaluatorContract(
        frozenset({CoreFeature.INITIAL_GUESS, CoreFeature.CYCLIC_ENCODING}),
        CoreExecution.MIXED,
        frozenset({
            CoreInputField.PROTEIN, CoreInputField.UNPAIRED_MSA, CoreInputField.TEMPLATES,
            CoreInputField.LEGACY_CYCLIC_ENCODING,
        }),
        compilation=CompilationStrategy.COMPILE,
    )

    def __init__(
        self,
        model_runners: Dict[str, Any],
        output_dir: str | Path | None = None,
    ) -> None:
        self.model_runners = model_runners
        modes = {
            CoreExecution.DAEMON if getattr(runner, "_client", None) is not None else CoreExecution.LOCAL
            for runner in model_runners.values()
        }
        self.core_contract = replace(
            type(self).core_contract, execution=next(iter(modes)) if len(modes) == 1 else CoreExecution.MIXED,
        )
        self._evaluation_lock = threading.RLock()
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self._raw_features: Dict[str, Dict[str, np.ndarray]] = {}
        self._seeds: Dict[str, List[int]] = {}
        self._is_multimer: Dict[str, bool] = {}
        self._inputs: Dict[str, Any] = {}
        self._core_positions: dict[str, np.ndarray] = {}
        self._core_chain_order: dict[str, tuple[str, ...]] = {}
        # Same-length mutation reuse: MSA/template feature arrays are invariant
        # while chain identity, lengths and static configuration are unchanged.
        self._preparation_cache = PreparationCache(max_entries=64, max_bytes=64 * 1024 * 1024)
        self._template_feature_cache = PreparationCache(max_entries=256, max_bytes=128 * 1024 * 1024)
        self._same_length_snapshot: dict[str, dict[str, Any]] = {}
        self._reuse_hits = 0
        self._reuse_invalidations = 0

    def preparation_cache_stats(self):
        return {
            "enabled": preparation_reuse_enabled(),
            "preparation": self._preparation_cache.stats(),
            "template_features": self._template_feature_cache.stats(),
            "same_length_hits": self._reuse_hits,
            "invalidations": self._reuse_invalidations,
        }

    @staticmethod
    def _as_projected_input(fold):
        if isinstance(fold, _AF2Input):
            return fold
        return _AF2Input(**{field.name: getattr(fold, field.name) for field in fields(CoreInput)})

    def _project_core_condition(self, state, fold, value):
        from astrolabe.evaluators.af2_stages import validate_condition_features

        runner = self.model_runners[state]
        if isinstance(value, AF2InitialGuess):
            if getattr(fold, "initial_guess", None) is not None or self._initial_guess_enabled(
                self._resolve_initial_guess_cfg(runner, state)
            ):
                raise UnsupportedCondition(f"AF2 {state!r} initial guess already has a coordinate source")
            reference = value.reference
            if reference.format not in (None, "pdb", "mmcif"):
                raise UnsupportedCondition("AF2 initial guess requires PDB or mmCIF coordinates")
            if reference.source_chain is not None or reference.source_residue is not None:
                raise UnsupportedCondition("AF2 initial guess selects full chains through chain_map")
            target_ids = {chain.id for chain in fold.protein_chains}
            if not target_ids:
                raise UnsupportedCondition("AF2 initial guess needs at least one protein chain")
            chain_map = dict(value.chain_map)
            for target, source in value.chain_map:
                if target not in target_ids or (source is not None and (not source or source == "-")):
                    raise UnsupportedCondition(f"Invalid AF2 initial guess chain mapping {target!r}: {source!r}")
            if all(chain_id in chain_map and chain_map[chain_id] is None for chain_id in target_ids):
                raise UnsupportedCondition("AF2 initial guess cannot omit every chain")
            if value.template_features and any(chain.templates for chain in fold.protein_chains):
                raise UnsupportedCondition("AF2 initial guess template features conflict with input templates")
            validate_condition_features(runner, self._initial_guess_feature_names(value))
            return replace(self._as_projected_input(fold), initial_guess=value)
        if isinstance(value, CyclicEncoding):
            lengths = {chain.id: len(chain.sequence) for chain in fold.protein_chains}
            for chain in value.chain_ids:
                if lengths.get(chain, 0) <= 2:
                    raise UnsupportedCondition(f"AF2 cyclic encoding needs a protein chain of >2 residues: {chain!r}")
            for patch in value.relative_patches:
                if patch.chain_id not in lengths or not patch.offsets:
                    raise UnsupportedCondition(f"AF2 cyclic patch needs offsets on a known protein chain: {patch.chain_id!r}")
            validate_condition_features(runner, ("cyclic_offset",))
            chains = tuple(dict.fromkeys((*(fold.cyclic_chain_ids or ()), *value.chain_ids)))
            patches = (*(fold.cyclic_relative_patches or ()), *value.relative_patches)
            return replace(fold, cyclic_chain_ids=chains, cyclic_relative_patches=patches)
        return super()._project_core_condition(state, fold, value)

    @staticmethod
    def _initial_guess_feature_names(value):
        names = []
        if value.initial_positions:
            names.append("initial_prev_pos")
        if value.template_features:
            names.append("template_all_atom_positions")
        return tuple(names)

    def _evaluate_core_projected(self, inputs, runtime_config):
        with self._evaluation_lock:
            with self._stage_span("prepare"):
                self._prepare_input(inputs, runtime_config, core=True)
            with self._stage_span("infer"):
                outputs = self.run_function(inputs)
            with self._stage_span("postprocess"):
                root = self.output_dir or (Path(resolve_runtime_context().runtime_resources.out_dir) / "alphafold2")
                root.mkdir(parents=True, exist_ok=True)
                archive = Path(mkdtemp(prefix="core-", dir=root))
                step = (runtime_config or {}).get("step")
                return self._prepare_output(outputs, inputs, archive=archive, step=step)

    def shutdown(self) -> None:
        for runner in self.model_runners.values():
            kernel = getattr(runner, "_astrolabe_staged_kernel", None)
            if kernel is not None:
                kernel.close()
        shutdown_model_handles(self.model_runners)

    def evaluate(self, inputs=None, runtime_config=None):
        with self._evaluation_lock:
            return super().evaluate(inputs, runtime_config)

    @staticmethod
    def _resolve_initial_guess_cfg(
        runner: Any, oligo_name: str | None = None
    ) -> Dict[str, Any] | None:
        cfg = getattr(runner, "_gh_initial_guess_cfg", None)
        if cfg is None:
            return None
        if isinstance(cfg, dict):
            cfg_dict = dict(cfg)
        elif hasattr(cfg, "items"):
            cfg_dict = dict(cfg.items())
        else:
            raise TypeError(
                "evaluator.alphafold2.initial_guess must be a mapping when provided"
            )

        if oligo_name and isinstance(cfg_dict.get(oligo_name), Mapping):
            base = {
                key: value
                for key, value in cfg_dict.items()
                if key not in {oligo_name, "references", "paths", "chain_maps"}
            }
            base.update(dict(cfg_dict[oligo_name]))
            return base
        if oligo_name and isinstance(cfg_dict.get("references"), Mapping):
            references = cfg_dict["references"]
            if isinstance(references.get(oligo_name), Mapping):
                base = {
                    key: value
                    for key, value in cfg_dict.items()
                    if key != "references"
                }
                base.update(dict(references[oligo_name]))
                return base
        if oligo_name and isinstance(cfg_dict.get("paths"), Mapping):
            paths = cfg_dict["paths"]
            if oligo_name in paths:
                cfg_dict = dict(cfg_dict)
                cfg_dict["path"] = paths[oligo_name]
        if oligo_name and isinstance(cfg_dict.get("chain_maps"), Mapping):
            chain_maps = cfg_dict["chain_maps"]
            if isinstance(chain_maps.get(oligo_name), Mapping):
                cfg_dict = dict(cfg_dict)
                cfg_dict["chain_map"] = chain_maps[oligo_name]
        return cfg_dict

    @staticmethod
    def _initial_guess_enabled(cfg: Dict[str, Any] | None) -> bool:
        if not cfg:
            return False
        enabled = cfg.get("enabled")
        if enabled is None:
            return bool(cfg.get("path"))
        return bool(enabled)

    @staticmethod
    def _initial_guess_use_initial_prev_pos(cfg: Dict[str, Any] | None) -> bool:
        if not cfg:
            return False
        return bool(cfg.get("use_initial_prev_pos", True))

    @staticmethod
    def _initial_guess_use_template_features(cfg: Dict[str, Any] | None) -> bool:
        if not cfg:
            return False
        return bool(cfg.get("use_template_features", True))

    @staticmethod
    def _load_initial_guess_structure(path: Path, structure_format=None):
        if structure_format is not None:
            parser = PDBParser(QUIET=True) if structure_format == "pdb" else MMCIFParser(QUIET=True)
            opener = gzip.open if path.suffix.lower() == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as handle:
                return parser.get_structure("af2_initial_guess", handle)
        suffixes = {suffix.lower() for suffix in path.suffixes}
        if ".cif" in suffixes or ".mmcif" in suffixes:
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        return parser.get_structure("af2_initial_guess", str(path))

    @classmethod
    def _initial_guess_source(
        cls,
        *,
        cfg: Dict[str, Any],
        oligo_name: str,
    ):
        path_value = cfg.get("path") or cfg.get("init_guess_path")
        if path_value is None:
            raise ValueError(
                f"AF2 initial_guess is enabled for '{oligo_name}' but no path was provided."
            )
        path = Path(path_value).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"AF2 initial_guess path not found: {path}")

        structure_format = cfg.get("_core_format")
        structure = (
            cls._load_initial_guess_structure(path, structure_format)
            if structure_format is not None else cls._load_initial_guess_structure(path)
        )
        models = list(structure.get_models())
        model_index = cfg.get("_core_model_index")
        if model_index is None:
            if len(models) != 1:
                raise ValueError(
                    f"AF2 initial_guess requires a single-model structure, got {len(models)}: {path}"
                )
            model_index = 0
        elif type(model_index) is not int or not 0 <= model_index < len(models):
            raise ValueError(f"AF2 initial guess model_index is out of range: {model_index!r} in {path}")
        chain_map = cfg.get("chain_map") or {}
        if not isinstance(chain_map, Mapping):
            raise TypeError("evaluator.alphafold2.initial_guess.chain_map must be a mapping")
        return (
            path,
            models[model_index],
            chain_map,
            bool(cfg.get("allow_missing_chains", False)),
            bool(cfg.get("allow_missing_residues", False)),
        )

    @staticmethod
    def _iter_protein_residues(chain):
        for residue in chain.get_residues():
            hetflag, _, icode = residue.id
            if hetflag.strip():
                continue
            if icode.strip():
                raise ValueError(
                    "AF2 initial_guess structures with insertion codes are not supported "
                    f"(chain={chain.id!r}, residue={residue.id!r})."
                )
            yield residue

    @staticmethod
    def _residue_sequence(residues: Sequence[Any]) -> str:
        seq = []
        for residue in residues:
            resname = str(residue.resname).upper()
            seq.append(protein.residue_constants.restype_3to1.get(resname, "X"))
        return "".join(seq)

    @staticmethod
    def _fill_positions_from_residues(
        positions: np.ndarray,
        residues: Sequence[Any],
        target_indices: Sequence[int],
        masks: np.ndarray | None = None,
    ) -> int:
        filled = 0
        for residue, target_index in zip(residues, target_indices):
            for atom_name, atom_index in protein.residue_constants.atom_order.items():
                if atom_name in residue:
                    positions[target_index, atom_index] = residue[atom_name].get_coord().astype(
                        np.float32
                    )
                    if masks is not None:
                        masks[target_index, atom_index] = 1.0
            filled += 1
        return filled

    @staticmethod
    def _fill_template_metadata_from_residues(
        *,
        residues: Sequence[Any],
        target_indices: Sequence[int],
        template_aatype: np.ndarray,
        template_sequence: list[str],
        template_confidence: np.ndarray,
    ) -> None:
        aa_to_idx = protein.residue_constants.HHBLITS_AA_TO_ID
        unknown_idx = aa_to_idx["X"]
        for residue, target_index in zip(residues, target_indices):
            aa = protein.residue_constants.restype_3to1.get(
                str(residue.resname).upper(),
                "X",
            )
            aa_idx = aa_to_idx.get(aa, unknown_idx)
            template_aatype[target_index, :] = 0.0
            template_aatype[target_index, aa_idx] = 1.0
            template_sequence[target_index] = aa
            template_confidence[target_index] = 1.0

    @staticmethod
    def _empty_initial_guess_template_features(sequence: str) -> dict[str, np.ndarray]:
        atom_type_num = protein.residue_constants.atom_type_num
        hhblits_aatype_count = (
            max(protein.residue_constants.HHBLITS_AA_TO_ID.values()) + 1
        )
        template_aatype = np.zeros(
            (1, len(sequence), hhblits_aatype_count),
            dtype=np.float32,
        )
        template_aatype[0, :, protein.residue_constants.HHBLITS_AA_TO_ID["-"]] = 1.0
        return {
            "template_all_atom_positions": np.zeros(
                (1, len(sequence), atom_type_num, 3),
                dtype=np.float32,
            ),
            "template_all_atom_masks": np.zeros(
                (1, len(sequence), atom_type_num),
                dtype=np.float32,
            ),
            "template_sequence": np.array(
                [("-" * len(sequence)).encode()],
                dtype=object,
            ),
            "template_aatype": template_aatype,
            "template_confidence_scores": -np.ones((1, len(sequence)), dtype=np.float32),
            "template_domain_names": np.array(["none".encode()], dtype=object),
            "template_release_date": np.array(["1970-01-01".encode()], dtype=object),
            "template_sum_probs": np.zeros((1,), dtype=np.float32),
        }

    @classmethod
    def _initial_guess_chain_atom_arrays(
        cls,
        *,
        residues: Sequence[Any],
        expected_sequence: str,
        atom_type_num: int,
        oligo_name: str,
        chain_id: str,
        source_chain_id: str,
        path: Path,
        allow_missing_residues: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, np.ndarray]:
        expected = len(expected_sequence)
        positions = np.zeros((expected, atom_type_num, 3), dtype=np.float32)
        masks = np.zeros((expected, atom_type_num), dtype=np.float32)
        hhblits_aatype_count = (
            max(protein.residue_constants.HHBLITS_AA_TO_ID.values()) + 1
        )
        template_aatype = np.zeros(
            (expected, hhblits_aatype_count),
            dtype=np.float32,
        )
        template_aatype[:, protein.residue_constants.HHBLITS_AA_TO_ID["-"]] = 1.0
        template_sequence = ["-"] * expected
        template_confidence = np.zeros(expected, dtype=np.float32)
        if len(residues) == expected:
            target_indices = range(expected)
            cls._fill_positions_from_residues(
                positions,
                residues,
                target_indices,
                masks=masks,
            )
            cls._fill_template_metadata_from_residues(
                residues=residues,
                target_indices=target_indices,
                template_aatype=template_aatype,
                template_sequence=template_sequence,
                template_confidence=template_confidence,
            )
            return (
                positions,
                masks,
                template_aatype,
                "".join(template_sequence),
                template_confidence,
            )

        if not allow_missing_residues:
            raise ValueError(
                "AF2 initial_guess residue count mismatch for "
                f"oligo '{oligo_name}' chain {chain_id!r}: expected {expected}, "
                f"got {len(residues)} from source chain {source_chain_id!r} in {path}. "
                "Set allow_missing_residues=true to sequence-align and zero-fill "
                "missing residues."
            )

        source_sequence = cls._residue_sequence(residues)
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -2.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5
        alignments = aligner.align(expected_sequence, source_sequence)
        if not alignments:
            raise ValueError(
                f"AF2 initial_guess could not align source chain {source_chain_id!r} "
                f"to oligo '{oligo_name}' chain {chain_id!r}."
            )
        alignment = alignments[0]
        target_indices: list[int] = []
        source_indices: list[int] = []
        for target_block, source_block in zip(alignment.aligned[0], alignment.aligned[1]):
            target_start, target_end = map(int, target_block)
            source_start, source_end = map(int, source_block)
            span = min(target_end - target_start, source_end - source_start)
            for offset in range(span):
                target_index = target_start + offset
                source_index = source_start + offset
                if expected_sequence[target_index] == source_sequence[source_index]:
                    target_indices.append(target_index)
                    source_indices.append(source_index)

        if not target_indices:
            raise ValueError(
                f"AF2 initial_guess alignment placed no matching residues for "
                f"oligo '{oligo_name}' chain {chain_id!r} from {path}."
            )
        mapped_residues = [residues[index] for index in source_indices]
        cls._fill_positions_from_residues(
            positions,
            mapped_residues,
            target_indices,
            masks=masks,
        )
        cls._fill_template_metadata_from_residues(
            residues=mapped_residues,
            target_indices=target_indices,
            template_aatype=template_aatype,
            template_sequence=template_sequence,
            template_confidence=template_confidence,
        )
        logger.info(
            "AF2 initial_guess sequence-aligned chain %s/%s from %s: filled=%s/%s",
            oligo_name,
            chain_id,
            path,
            len(target_indices),
            expected,
        )
        return (
            positions,
            masks,
            template_aatype,
            "".join(template_sequence),
            template_confidence,
        )

    @classmethod
    def _initial_guess_chain_positions(cls, **kwargs) -> np.ndarray:
        positions, _, _, _, _ = cls._initial_guess_chain_atom_arrays(**kwargs)
        return positions

    @staticmethod
    def _initial_guess_source_chain_id(
        *,
        chain: Any,
        proto_name: str,
        chain_map: Mapping,
    ) -> Any:
        if str(chain.id) in chain_map:
            return chain_map[str(chain.id)]
        if proto_name in chain_map:
            return chain_map[proto_name]
        return str(chain.id)

    @classmethod
    def _initial_guess_positions(
        cls,
        *,
        cfg: Dict[str, Any],
        oligo_name: str,
        input_obj: Any,
    ) -> np.ndarray:
        path, model, chain_map, allow_missing_chains, allow_missing_residues = (
            cls._initial_guess_source(cfg=cfg, oligo_name=oligo_name)
        )

        atom_type_num = protein.residue_constants.atom_type_num
        all_positions: list[np.ndarray] = []
        protein_chains = list(input_obj.protein_chains)
        proto_names = list(getattr(input_obj, "name", "") or "")
        for index, chain in enumerate(protein_chains):
            proto_name = proto_names[index] if index < len(proto_names) else str(chain.id)
            source_chain_id = cls._initial_guess_source_chain_id(
                chain=chain,
                proto_name=proto_name,
                chain_map=chain_map,
            )
            expected = len(chain.sequence)
            if source_chain_id in {None, "", "-"}:
                if not allow_missing_chains:
                    raise ValueError(
                        "AF2 initial_guess chain_map explicitly omitted source chain "
                        f"for oligo '{oligo_name}' chain {chain.id!r}/{proto_name!r}; "
                        "set allow_missing_chains=true to zero-fill omitted chains."
                    )
                all_positions.append(
                    np.zeros((expected, atom_type_num, 3), dtype=np.float32)
                )
                continue

            if source_chain_id not in model:
                raise ValueError(
                    "AF2 initial_guess chain_map could not resolve source chain "
                    f"{source_chain_id!r} for oligo '{oligo_name}' chain "
                    f"{chain.id!r}/{proto_name!r} in {path}."
                )
            residues = list(cls._iter_protein_residues(model[source_chain_id]))
            positions = cls._initial_guess_chain_positions(
                residues=residues,
                expected_sequence=str(chain.sequence),
                atom_type_num=atom_type_num,
                oligo_name=oligo_name,
                chain_id=str(chain.id),
                source_chain_id=str(source_chain_id),
                path=path,
                allow_missing_residues=allow_missing_residues,
            )
            all_positions.append(positions)

        if not all_positions:
            raise ValueError(f"AF2 initial_guess for '{oligo_name}' has no protein chains.")
        return np.concatenate(all_positions, axis=0).astype(np.float32, copy=False)

    @classmethod
    def _initial_guess_template_features_by_chain(
        cls,
        *,
        cfg: Dict[str, Any],
        oligo_name: str,
        input_obj: Any,
    ) -> dict[str, dict[str, np.ndarray]]:
        path, model, chain_map, allow_missing_chains, allow_missing_residues = (
            cls._initial_guess_source(cfg=cfg, oligo_name=oligo_name)
        )
        atom_type_num = protein.residue_constants.atom_type_num
        protein_chains = list(input_obj.protein_chains)
        proto_names = list(getattr(input_obj, "name", "") or "")
        feature_by_chain: dict[str, dict[str, np.ndarray]] = {}
        for index, chain in enumerate(protein_chains):
            proto_name = proto_names[index] if index < len(proto_names) else str(chain.id)
            source_chain_id = cls._initial_guess_source_chain_id(
                chain=chain,
                proto_name=proto_name,
                chain_map=chain_map,
            )
            if source_chain_id in {None, "", "-"}:
                if not allow_missing_chains:
                    raise ValueError(
                        "AF2 initial_guess chain_map explicitly omitted source chain "
                        f"for oligo '{oligo_name}' chain {chain.id!r}/{proto_name!r}; "
                        "set allow_missing_chains=true to zero-fill omitted chains."
                    )
                feature_by_chain[str(chain.id)] = cls._empty_initial_guess_template_features(
                    str(chain.sequence)
                )
                continue
            if source_chain_id not in model:
                raise ValueError(
                    "AF2 initial_guess chain_map could not resolve source chain "
                    f"{source_chain_id!r} for oligo '{oligo_name}' chain "
                    f"{chain.id!r}/{proto_name!r} in {path}."
                )
            residues = list(cls._iter_protein_residues(model[source_chain_id]))
            positions, masks, template_aatype, template_sequence, confidence = (
                cls._initial_guess_chain_atom_arrays(
                    residues=residues,
                    expected_sequence=str(chain.sequence),
                    atom_type_num=atom_type_num,
                    oligo_name=oligo_name,
                    chain_id=str(chain.id),
                    source_chain_id=str(source_chain_id),
                    path=path,
                    allow_missing_residues=allow_missing_residues,
                )
            )
            feature_by_chain[str(chain.id)] = {
                "template_all_atom_positions": positions[None],
                "template_all_atom_masks": masks[None],
                "template_sequence": np.array([template_sequence.encode()], dtype=object),
                "template_aatype": template_aatype[None],
                "template_confidence_scores": confidence[None],
                "template_domain_names": np.array(
                    [f"initial_guess_{source_chain_id}".encode()],
                    dtype=object,
                ),
                "template_release_date": np.array(["1970-01-01".encode()], dtype=object),
                "template_sum_probs": np.array([1.0], dtype=np.float32),
            }
        return feature_by_chain

    @classmethod
    def _maybe_add_initial_guess(
        cls,
        processed_features: Dict[str, np.ndarray],
        *,
        cfg: Dict[str, Any] | None,
        oligo_name: str,
        input_obj: Any,
    ) -> bool:
        if not cls._initial_guess_enabled(cfg):
            return False
        if not cls._initial_guess_use_initial_prev_pos(cfg):
            logger.info("AF2 initial_prev_pos injection disabled for %s", oligo_name)
            return False
        positions = cls._initial_guess_positions(
            cfg=cfg or {}, oligo_name=oligo_name, input_obj=input_obj
        )
        processed_features["initial_prev_pos"] = positions
        logger.info(
            "AF2 initial_guess injected for %s: path=%s residues=%s",
            oligo_name,
            (cfg or {}).get("path") or (cfg or {}).get("init_guess_path"),
            positions.shape[0],
        )
        return True

    @staticmethod
    def _maybe_add_multichain_residue_index_offsets(
        processed_features: Dict[str, np.ndarray],
        *,
        input_obj: Any,
        multimer_mode: bool,
        offset: int = 200,
        oligo_name: str | None = None,
    ) -> bool:
        if multimer_mode:
            return False
        protein_chains = [chain for chain in input_obj.protein_chains]
        chain_lengths = [len(chain.sequence) for chain in protein_chains]
        if len(chain_lengths) <= 1:
            return False
        if "residue_index" not in processed_features:
            raise KeyError("Cannot apply multi-chain residue_index offsets: feature missing")
        original = np.asarray(processed_features["residue_index"])
        total_length = sum(chain_lengths)
        if original.shape and original.shape[-1] == total_length:
            updated = original.copy()
        elif original.size == total_length:
            updated = original.reshape(total_length).copy()
        else:
            raise ValueError(
                "Cannot apply multi-chain residue_index offsets: residue_index shape "
                f"{original.shape} is incompatible with total protein length {total_length}"
            )
        starts = np.cumsum([0] + chain_lengths[:-1])
        for chain_idx, (start, length) in enumerate(zip(starts, chain_lengths)):
            if chain_idx == 0:
                continue
            updated[..., start : start + length] += chain_idx * offset
        processed_features["residue_index"] = updated.reshape(original.shape).astype(
            original.dtype, copy=False
        )
        logger.info(
            "AF2 automatic multi-chain residue_index offsets applied for %s: "
            "chain_lengths=%s offset=%s",
            oligo_name or "<unknown>",
            chain_lengths,
            offset,
        )
        return True

    @staticmethod
    def _select_query_residue_index_jumps(
        cfg: Dict[str, Any] | None,
        *,
        oligo_name: str,
    ) -> list[dict[str, int]]:
        if not cfg:
            return []
        raw = cfg.get("query_residue_index_jumps") or cfg.get("residue_index_jumps")
        if raw is None:
            return []
        if isinstance(raw, Mapping):
            raw = raw.get(oligo_name, raw.get("*", raw.get("default", [])))
        if isinstance(raw, Mapping):
            raw = [raw]
        specs: list[dict[str, int]] = []
        for item in raw or []:
            if not isinstance(item, Mapping):
                raise TypeError("query_residue_index_jumps entries must be mappings")
            after = item.get("after") or item.get("jump_after") or item.get("break_after")
            offset = item.get("offset") or item.get("jump") or item.get("gap")
            if after is None or offset is None:
                raise ValueError("query_residue_index_jumps entries require after and offset")
            specs.append({"after": int(after), "offset": int(offset)})
        return specs

    @classmethod
    def _maybe_add_query_residue_index_jumps(
        cls,
        processed_features: Dict[str, np.ndarray],
        *,
        cfg: Dict[str, Any] | None,
        oligo_name: str,
        input_obj: Any,
    ) -> bool:
        specs = cls._select_query_residue_index_jumps(cfg, oligo_name=oligo_name)
        if not specs:
            return False
        if "residue_index" not in processed_features:
            raise KeyError("Cannot apply query_residue_index_jumps: residue_index feature missing")
        original = np.asarray(processed_features["residue_index"])
        protein_chains = [chain for chain in input_obj.protein_chains]
        chain_lengths = [len(chain.sequence) for chain in protein_chains]
        total_length = sum(chain_lengths)
        if original.shape and original.shape[-1] == total_length:
            updated = original.copy()
        elif original.size == total_length:
            updated = original.reshape(total_length).copy()
        else:
            raise ValueError(
                "Cannot apply query_residue_index_jumps: residue_index shape "
                f"{original.shape} is incompatible with total protein length {total_length}"
            )
        starts = np.cumsum([0] + chain_lengths[:-1])
        for spec in specs:
            after = spec["after"]
            offset = spec["offset"]
            for start, length in zip(starts, chain_lengths):
                if after <= 0 or after >= length:
                    raise ValueError(
                        f"query_residue_index_jumps after={after} is outside chain length {length}"
                    )
                updated[..., start + after : start + length] += offset
        processed_features["residue_index"] = updated.reshape(original.shape).astype(original.dtype, copy=False)
        logger.info(
            "AF2 query residue_index jump applied for %s: specs=%s",
            oligo_name,
            specs,
        )
        return True

    @staticmethod
    def _normalise_seed_input(seed_value: Any) -> List[int]:
        """Convert a variety of seed specifications into a concrete list."""
        if seed_value is None:
            seed_value = DEFAULT_SEEDS
        if isinstance(seed_value, int):
            return [int(seed_value)]
        if isinstance(seed_value, Iterable):
            seeds = [int(seed) for seed in seed_value]
            if not seeds:
                raise ValueError("random_seed iterable must not be empty")
            return seeds
        raise TypeError("random_seed must be an int or an iterable of ints")

    @staticmethod
    def _build_feature_dict(
        input_obj,
        runner,
        initial_guess_cfg: Dict[str, Any] | None = None,
        oligo_name: str | None = None,
        initial_guess_templates: dict[str, dict[str, np.ndarray]] | None = None,
        native_chain_ids: dict[int, str] | None = None,
        msa_features_by_chain: dict[str, dict[str, np.ndarray]] | None = None,
        template_features_by_chain: dict[str, dict[str, np.ndarray]] | None = None,
    ):
        """Construct AlphaFold2 features using the official helpers."""
        protein_chains = [chain for chain in input_obj.protein_chains]
        if not protein_chains:
            raise ValueError("AlphaFold evaluator requires at least one protein chain.")
        is_multimer = getattr(runner, "multimer_mode", False)
        if initial_guess_templates is None:
            initial_guess_templates = {}
        if (
            AlphaFold2Evaluator._initial_guess_enabled(initial_guess_cfg)
            and AlphaFold2Evaluator._initial_guess_use_template_features(initial_guess_cfg)
        ):
            if oligo_name is None:
                raise ValueError("oligo_name is required when AF2 initial_guess is enabled.")
            initial_guess_templates = (
                AlphaFold2Evaluator._initial_guess_template_features_by_chain(
                    cfg=initial_guess_cfg or {},
                    oligo_name=oligo_name,
                    input_obj=input_obj,
                )
            )
        if is_multimer:
            chain_id_map = {
                chain.id: SimpleNamespace(sequence=chain.sequence)
                for chain in protein_chains
            }
            unique_sequences = {chain.sequence for chain in protein_chains}
            chain_homology = {}
            for chain in protein_chains:
                templates = getattr(chain, "templates", None)
                chain_data = {
                    "unpaired_msa": getattr(chain, "unpaired_msa", None),
                    "paired_msa": getattr(chain, "paired_msa", None),
                    "templates": templates,
                }
                if not templates and str(chain.id) in initial_guess_templates:
                    chain_data["template_features"] = initial_guess_templates[str(chain.id)]
                # Reused arrays must win over recomputation inside the wrapper;
                # keys are only supplied when they are provably invariant.
                if template_features_by_chain and str(chain.id) in template_features_by_chain:
                    chain_data["template_features"] = template_features_by_chain[str(chain.id)]
                if msa_features_by_chain and str(chain.id) in msa_features_by_chain:
                    chain_data["msa_features"] = msa_features_by_chain[str(chain.id)]
                chain_homology[chain.id] = chain_data
            pair_and_merge_fn = getattr(runner, "pair_and_merge", None)
            if pair_and_merge_fn is None:
                from functools import partial
                from astrolabe.evaluators.af2_stages import staged_pair_and_merge

                pair_and_merge_fn = partial(staged_pair_and_merge, runner)
            if native_chain_ids is not None:
                merge = pair_and_merge_fn

                def pair_and_merge_fn(*, all_chain_features):
                    for chain_features in all_chain_features.values():
                        native_chain_ids[int(chain_features["asym_id"][0])] = str(
                            chain_features["auth_chain_id"].item()
                        )
                    return merge(all_chain_features=all_chain_features)

            feature_dict = make_AFM_features(
                chain_id_map=chain_id_map,
                is_homomer_or_monomer=len(unique_sequences) == 1,
                chain_homology=chain_homology,
                pair_and_merge_fn=pair_and_merge_fn,
            )
        else:
            query_sequence = "".join(chain.sequence for chain in protein_chains)
            feature_dict = make_AF2_features(query_sequence)
            if initial_guess_templates:
                merged_templates = [
                    initial_guess_templates[str(chain.id)]
                    for chain in protein_chains
                    if str(chain.id) in initial_guess_templates
                ]
                if len(merged_templates) == len(protein_chains):
                    for key in (
                        "template_all_atom_positions",
                        "template_all_atom_masks",
                        "template_aatype",
                        "template_confidence_scores",
                    ):
                        feature_dict[key] = np.concatenate(
                            [template[key] for template in merged_templates],
                            axis=1,
                        )
                    feature_dict["template_sequence"] = np.array(
                        [
                            "".join(
                                template["template_sequence"][0].decode()
                                for template in merged_templates
                            ).encode()
                        ],
                        dtype=object,
                    )
                    feature_dict["template_domain_names"] = np.array(
                        [f"initial_guess_{oligo_name}".encode()],
                        dtype=object,
                    )
                    feature_dict["template_release_date"] = np.array(
                        ["1970-01-01".encode()],
                        dtype=object,
                    )
                    feature_dict["template_sum_probs"] = np.array([1.0], dtype=np.float32)
        return feature_dict, is_multimer

    @staticmethod
    def _apply_plddt_to_b_factors(prot: protein.Protein, prediction: Dict[str, Any]) -> protein.Protein:
        """Return a protein whose B-factors encode per-residue pLDDT."""

        if prediction is None or "plddt" not in prediction:
            return prot

        plddt = prediction["plddt"]
        if plddt is None:
            return prot

        plddt = np.asarray(plddt, dtype=np.float32).reshape(-1)
        num_res = prot.aatype.shape[0]
        if plddt.shape[0] != num_res:
            logger.warning(
                "Cannot map pLDDT to B-factors: residue count mismatch (expected %s, got %s)",
                num_res,
                plddt.shape[0],
            )
            return prot

        tiled_plddt = np.repeat(
            plddt[:, None],
            protein.residue_constants.atom_type_num,
            axis=-1,
        ).astype(np.float32, copy=False)

        return protein.Protein(
            atom_positions=prot.atom_positions,
            atom_mask=prot.atom_mask,
            aatype=prot.aatype,
            residue_index=prot.residue_index,
            chain_index=prot.chain_index,
            b_factors=tiled_plddt,
        )

    def prepare_input(self, inputs, runtime_config=None):
        """Prepare AlphaFold2 features while keeping the AF3-style interface."""
        return self._prepare_input(inputs, runtime_config)

    def _prepare_input(self, inputs, runtime_config=None, *, core=False):
        runtime_config = runtime_config or {}

        self._raw_features.clear()
        self._seeds.clear()
        self._is_multimer.clear()
        self._core_positions.clear()
        self._core_chain_order.clear()
        self._inputs = inputs

        global_seed = runtime_config.get("random_seed") if hasattr(runtime_config, "get") else None

        for oligo_name, input_obj in inputs.items():
            if core:
                if Path(oligo_name).name != oligo_name or oligo_name in (".", ".."):
                    raise ValueError(f"AF2 state requires a safe native job name: {oligo_name!r}")
            elif any(
                resolve_runtime_context().design_state.protomers[proto].type != ProtomerTypes.PROTEIN
                for proto in oligo_name
            ):
                raise ValueError(
                    "AlphaFold evaluator currently supports protein-only oligomers."
            )

            runner = self.model_runners[oligo_name]
            initial_guess_cfg = self._resolve_initial_guess_cfg(runner, oligo_name)
            typed_guess = getattr(input_obj, "initial_guess", None)
            templates = None
            ordered_chains = input_obj.protein_chains
            if core:
                if any(not chain.sequence for chain in ordered_chains) or (
                    len({chain.id for chain in ordered_chains}) != len(ordered_chains)
                ):
                    raise ValueError("AF2 needs non-empty chains with distinct chain IDs")
                if not runner.multimer_mode and any(chain.unpaired_msa or chain.templates for chain in ordered_chains):
                    raise UnsupportedCondition("AF2 monomer feature preparation ignores input MSA and templates")
                # The multimer wrapper reuses MSA features from the first copy
                # of each sequence, even when subsequent copies have a different MSA.
                msas_by_sequence = {}
                for chain in ordered_chains:
                    msa = chain.unpaired_msa or None
                    if msas_by_sequence.setdefault(chain.sequence, msa) != msa:
                        raise UnsupportedCondition("AF2 multimer cannot use different MSAs for identical chains")
            if typed_guess is not None:
                reference = typed_guess.reference
                suffix = reference.path.with_suffix("").suffix if reference.path.suffix.lower() == ".gz" else reference.path.suffix
                structure_format = reference.format or {
                    ".pdb": "pdb", ".cif": "mmcif", ".mmcif": "mmcif",
                }.get(suffix.lower())
                if structure_format is None:
                    raise ValueError(f"Cannot determine AF2 initial guess structure format: {reference.path}")
                cfg = {
                    "path": reference.path,
                    "chain_map": dict(typed_guess.chain_map),
                    "allow_missing_chains": any(source is None for _, source in typed_guess.chain_map),
                    "_core_format": structure_format,
                    "_core_model_index": reference.model_index,
                }
                prepared_guess = self._initial_guess_template_features_by_chain(
                    cfg=cfg, oligo_name=oligo_name, input_obj=input_obj,
                )
                for chain in ordered_chains:
                    guess_features = prepared_guess[chain.id]
                    if guess_features["template_sum_probs"][0] and not np.any(
                        guess_features["template_all_atom_masks"]
                    ):
                        raise ValueError(f"AF2 initial guess has no mapped atoms for chain {chain.id!r}")
                if typed_guess.template_features:
                    templates = prepared_guess
            native_chain_ids = {} if core and runner.multimer_mode else None
            # Same-length mutation reuse: only reuse when chain order, lengths,
            # runner/config identity and template/cyclic configuration are
            # unchanged. Any length/topology change strictly invalidates.
            seq_map = {chain.id: chain.sequence for chain in ordered_chains}
            static_signature = (
                tuple(chain.id for chain in ordered_chains),
                tuple(len(chain.sequence) for chain in ordered_chains),
                id(runner),
                bool(typed_guess is not None),
                tuple(_af2_template_signature(chain) for chain in ordered_chains),
                tuple(getattr(input_obj, "cyclic_chain_ids", ()) or ()),
                tuple(getattr(input_obj, "cyclic_relative_patches", ()) or ()),
                bool(core),
            )
            previous = self._same_length_snapshot.get(oligo_name)
            diff = (
                diff_same_length_sequences(previous["seq_map"], seq_map)
                if previous is not None and previous["static"] == static_signature
                else None
            )
            reuse = diff is not None and preparation_reuse_enabled()
            if previous is not None and not reuse:
                self._reuse_invalidations += 1
            elif diff is not None and not diff.is_identical:
                self._reuse_hits += 1
            msa_features_by_chain: dict[str, Any] = {}
            template_features_by_chain: dict[str, Any] = {}
            if getattr(runner, "multimer_mode", False):
                for chain in ordered_chains:
                    unpaired = getattr(chain, "unpaired_msa", None) or ""
                    paired = getattr(chain, "paired_msa", None) or ""
                    template_key = (str(chain.id), len(chain.sequence), _af2_template_signature(chain))
                    if reuse:
                        cached_template = self._template_feature_cache.get(template_key)
                        if cached_template is not None:
                            template_features_by_chain[chain.id] = cached_template
                    if chain.id not in msa_features_by_chain and (unpaired or paired):
                        computed_msa = _make_msa_features_from_homology(
                            chain.sequence, {
                                "unpaired_msa": _replace_a3m_query(chain.sequence, unpaired),
                                "paired_msa": _replace_a3m_query(chain.sequence, paired),
                            },
                        )
                        if computed_msa is not None:
                            msa_features_by_chain[chain.id] = computed_msa
                    if chain.id not in template_features_by_chain and getattr(chain, "templates", None):
                        computed_template = _make_template_features_from_af3(
                            chain.sequence, chain.templates,
                        )
                        if computed_template is not None:
                            self._template_feature_cache.put(template_key, computed_template)
                            template_features_by_chain[chain.id] = computed_template
            feature_dict, is_multimer = self._build_feature_dict(
                input_obj,
                runner,
                initial_guess_cfg=initial_guess_cfg if typed_guess is None else None,
                oligo_name=oligo_name,
                initial_guess_templates=templates,
                native_chain_ids=native_chain_ids,
                msa_features_by_chain=msa_features_by_chain,
                template_features_by_chain=template_features_by_chain,
            )
            self._same_length_snapshot[oligo_name] = {
                "seq_map": dict(seq_map),
                "static": static_signature,
            }
            if native_chain_ids is not None:
                chains_by_id = {chain.id: chain for chain in ordered_chains}
                native_ids = np.asarray(feature_dict["asym_id"]).reshape(-1)
                native_order = tuple(dict.fromkeys(map(int, native_ids)))
                if set(native_order) != native_chain_ids.keys():
                    raise ValueError("AF2 merged asym_id does not match native assembly chain IDs")
                ordered_chains = [chains_by_id[native_chain_ids[index]] for index in native_order]
                if not np.array_equal(
                    native_ids,
                    np.repeat(native_order, [len(chain.sequence) for chain in ordered_chains]),
                ):
                    raise ValueError("AF2 merged residue order cannot be mapped to input chains")
            if core:
                self._core_chain_order[oligo_name] = tuple(chain.id for chain in ordered_chains)
            if typed_guess is not None and typed_guess.initial_positions:
                self._core_positions[oligo_name] = np.concatenate([
                    prepared_guess[chain.id]["template_all_atom_positions"][0]
                    for chain in ordered_chains
                ], axis=0)
            self._raw_features[oligo_name] = feature_dict
            self._is_multimer[oligo_name] = is_multimer

            per_oligo_cfg = None
            if hasattr(runtime_config, "get"):
                per_oligo_cfg = runtime_config.get(oligo_name)
            seed_value = None
            if per_oligo_cfg and hasattr(per_oligo_cfg, "get"):
                seed_value = per_oligo_cfg.get("random_seed")
            if seed_value is None:
                if isinstance(global_seed, dict):
                    seed_value = global_seed.get(oligo_name)
                else:
                    seed_value = global_seed
            if core and seed_value is None and input_obj.rng_seeds:
                seed_value = input_obj.rng_seeds
            self._seeds[oligo_name] = self._normalise_seed_input(seed_value)

        return inputs

    @staticmethod
    def _maybe_add_cyclic_offset(processed_features, input_obj, *, chain_order=None) -> None:
        cyclic_chain_ids = tuple(
            str(chain_id)
            for chain_id in (getattr(input_obj, "cyclic_chain_ids", None) or ())
        )
        cyclic_relative_patches = tuple(
            getattr(input_obj, "cyclic_relative_patches", None) or ()
        )
        if not cyclic_chain_ids and not cyclic_relative_patches:
            return

        protein_chains = [chain for chain in input_obj.protein_chains]
        if not protein_chains:
            return

        residue_index = np.asarray(processed_features.get("residue_index"))
        if residue_index.size == 0:
            return

        if chain_order is not None:
            chains_by_id = {chain.id: chain for chain in protein_chains}
            protein_chains = [chains_by_id[chain_id] for chain_id in chain_order]
        chain_lengths = [len(chain.sequence) for chain in protein_chains]

        def offsets(indices):
            return build_cyclic_offset_matrix(
                indices, chain_lengths=chain_lengths, cyclic_chain_ids=cyclic_chain_ids,
                chain_ids=[str(chain.id) for chain in protein_chains],
                cyclic_relative_patches=cyclic_relative_patches,
            )

        if chain_order is not None:
            # AF2 monomer slices its leading ensemble/recycle dimension before
            # relative encoding. Each slice must supply a full pair matrix.
            length = sum(chain_lengths)
            if residue_index.shape[-1:] != (length,):
                raise ValueError(f"AF2 cyclic encoding cannot align residue_index shape {residue_index.shape}")
            matrices = [offsets(row) for row in residue_index.reshape(-1, length)]
            processed_features["cyclic_offset"] = np.stack(matrices).reshape(
                *residue_index.shape[:-1], length, length,
            )
        else:
            processed_features["cyclic_offset"] = offsets(residue_index.reshape(-1))

    @local_evaluator_guard("alphafold2", "model_runners")
    def run_function(self, input_feat):
        """Execute AlphaFold2 inference for each oligomer."""
        names = list(input_feat.keys())
        results = self._map_concurrent(
            self._predict_oligo, names, workers_per_gpu=1,
        )
        return dict(zip(names, results, strict=True))

    def _predict_oligo(self, oligo_name):
        runner = self.model_runners[oligo_name]
        initial_guess_cfg = self._resolve_initial_guess_cfg(runner, oligo_name)
        seeds = self._seeds[oligo_name]
        raw_features = self._raw_features[oligo_name]
        is_multimer = self._is_multimer[oligo_name]
        remove_leading_dim = not getattr(runner, "multimer_mode", False)

        per_seed_results = []
        for seed in seeds:
            processed_features = runner.process_features(
                deepcopy(raw_features), random_seed=seed
            )
            self._maybe_add_multichain_residue_index_offsets(
                processed_features,
                input_obj=self._inputs[oligo_name],
                multimer_mode=is_multimer,
                oligo_name=oligo_name,
            )
            self._maybe_add_query_residue_index_jumps(
                processed_features,
                cfg=initial_guess_cfg,
                oligo_name=oligo_name,
                input_obj=self._inputs[oligo_name],
            )
            chain_order = self._core_chain_order.get(oligo_name)
            if chain_order is not None and is_multimer and not np.array_equal(
                processed_features["asym_id"], raw_features["asym_id"],
            ):
                raise ValueError("AF2 feature processing changed merged asym_id")
            input_obj = self._inputs[oligo_name]
            self._maybe_add_cyclic_offset(processed_features, input_obj, chain_order=chain_order)
            typed_guess = getattr(input_obj, "initial_guess", None)
            required_features = ()
            if typed_guess is None:
                self._maybe_add_initial_guess(
                    processed_features, cfg=initial_guess_cfg,
                    oligo_name=oligo_name, input_obj=input_obj,
                )
            else:
                if typed_guess.initial_positions:
                    processed_features["initial_prev_pos"] = self._core_positions[oligo_name].copy()
                required_features += self._initial_guess_feature_names(typed_guess)
            if chain_order is not None:
                if "cyclic_offset" in processed_features:
                    required_features += ("cyclic_offset",)
                if any(chain.templates for chain in input_obj.protein_chains):
                    required_features += ("template_all_atom_positions",)
            from astrolabe.evaluators.af2_stages import staged_predict

            prediction = staged_predict(
                runner, processed_features, random_seed=seed, required_features=required_features,
            )
            b_factors = np.tile(
                prediction["plddt"][:, None],
                (1, protein.residue_constants.atom_type_num),
            )
            predicted_protein = protein.from_prediction(
                features=processed_features,
                result=prediction,
                b_factors=b_factors,
                remove_leading_feature_dimension=remove_leading_dim,
            )
            chain_index = (
                np.asarray(predicted_protein.chain_index)
                .reshape(-1)
                .astype(np.int32, copy=False)
            )
            if chain_index.size > 0:
                chain_index = chain_index - chain_index.min()
            predicted_protein = protein.Protein(
                atom_positions=predicted_protein.atom_positions,
                atom_mask=predicted_protein.atom_mask,
                aatype=np.asarray(predicted_protein.aatype).reshape(-1),
                residue_index=np.asarray(predicted_protein.residue_index)
                .reshape(-1)
                .astype(np.int32, copy=False),
                chain_index=chain_index,
                b_factors=predicted_protein.b_factors,
            )
            if (
                not getattr(runner, "multimer_mode", False)
                and self._inputs
                and len(self._inputs[oligo_name].chains) > 1
            ):
                seq_lengths = [
                    len(chain.sequence)
                    for chain in self._inputs[oligo_name].chains
                    if hasattr(chain, "sequence")
                ]
                total_len = sum(seq_lengths)
                if total_len == predicted_protein.chain_index.shape[0]:
                    new_chain_index = np.zeros_like(
                        predicted_protein.chain_index, dtype=np.int32
                    )
                    new_residue_index = np.zeros_like(
                        predicted_protein.residue_index, dtype=np.int32
                    )
                    start = 0
                    for chain_idx, chain_len in enumerate(seq_lengths):
                        end = start + chain_len
                        new_chain_index[start:end] = chain_idx
                        new_residue_index[start:end] = np.arange(
                            1, chain_len + 1, dtype=np.int32
                        )
                        start = end
                    predicted_protein = protein.Protein(
                        atom_positions=predicted_protein.atom_positions,
                        atom_mask=predicted_protein.atom_mask,
                        aatype=predicted_protein.aatype,
                        residue_index=new_residue_index,
                        chain_index=new_chain_index,
                        b_factors=predicted_protein.b_factors,
                    )

            predicted_protein = self._apply_plddt_to_b_factors(
                predicted_protein, prediction
            )
            per_seed_results.append(
                {
                    "seed": seed,
                    "prediction": prediction,
                    "protein": predicted_protein,
                }
            )
        return per_seed_results

    def _core_multimer_pdb_protein(self, state, fold, prot):
        """Project verified native asym IDs to physical PDB labels, without moving rows."""
        prefix = f"AF2 {state!r} Core PDB"
        chain_order = self._core_chain_order[state]
        chains = {chain.id: chain for chain in fold.protein_chains}
        pdb_indices = {label: index for index, label in enumerate(protein.PDB_CHAIN_IDS)}
        unsupported = set(chains) - pdb_indices.keys()
        if unsupported:
            raise ValueError(f"{prefix} cannot represent physical chain IDs {sorted(unsupported)}")
        if len(chain_order) != len(chains) or set(chain_order) != chains.keys():
            raise ValueError(f"{prefix} native chain order does not cover the input chains exactly once")

        lengths = [len(chains[label].sequence) for label in chain_order]
        residue_count = sum(lengths)
        features = self._raw_features[state]
        native_asym = np.asarray(features["asym_id"])
        if not residue_count or native_asym.shape != (residue_count,):
            raise ValueError(f"{prefix} native asym_id does not match the input residue rows")
        # Preparation already verified this correspondence using the native
        # auth_chain_id, before any sample was generated. Equal sequences are
        # not evidence that two physical chains are interchangeable.
        native_order = tuple(dict.fromkeys(native_asym.tolist()))
        if (len(native_order) != len(chain_order)
                or any(not np.isfinite(asym_id) or asym_id <= 0 or asym_id != int(asym_id)
                       for asym_id in native_order)
                or not np.array_equal(native_asym, np.repeat(native_order, lengths))
                or not np.array_equal(prot.chain_index, native_asym - min(native_order))):
            raise ValueError(f"{prefix} prediction rows do not match the native asym_id chain boundaries")

        residue_types = protein.residue_constants.restype_order_with_x
        try:
            expected_types = [residue_types[residue] for label in chain_order for residue in chains[label].sequence]
        except KeyError as exc:
            raise ValueError(f"{prefix} has no exact native residue type for {exc.args[0]!r}") from exc
        if (not np.array_equal(features["aatype"], expected_types)
                or not np.array_equal(prot.aatype, expected_types)):
            raise ValueError(f"{prefix} prediction residue types do not match the dispatched input")
        positions = np.concatenate([np.arange(1, length + 1) for length in lengths])
        if (max(lengths) > 9999 or not np.array_equal(features["residue_index"], positions - 1)
                or not np.array_equal(prot.residue_index, positions)):
            # Do not replace scientific/model residue offsets with guessed
            # coordinate labels, even when the arrays have the same length.
            raise ValueError(f"{prefix} requires exact 1-based input residue labels")

        atom_shape = (residue_count, protein.residue_constants.atom_type_num)
        if (prot.atom_positions.shape != (*atom_shape, 3) or prot.atom_mask.shape != atom_shape
                or prot.b_factors.shape != atom_shape):
            raise ValueError(f"{prefix} atom tensors do not match the native residue rows")
        if not np.all(np.any(prot.atom_mask >= 0.5, axis=1)):
            raise ValueError(f"{prefix} would omit input residue labels without atoms")

        pdb_by_asym = {
            asym_id: pdb_indices[label] for asym_id, label in zip(native_order, chain_order, strict=True)
        }
        pdb_chain_index = np.asarray([pdb_by_asym[asym_id] for asym_id in native_asym], dtype=np.int32)
        return replace(prot, chain_index=pdb_chain_index)

    def prepare_output(self, outputs, inputs, runtime_config):
        """Aggregate AlphaFold2 outputs into Scores."""
        scores, _ = self._prepare_output(outputs, inputs)
        return scores

    def _prepare_output(self, outputs, inputs, *, archive=None, step=None):
        names = list(inputs.keys())
        alias = getattr(self, "alias", None)
        runtime_ctx = resolve_runtime_context()
        structure_dir = structure_directory(runtime_ctx.runtime_resources.out_dir if archive is None else archive, alias)
        states = []

        per_proto_plddt: defaultdict[str, List[np.ndarray]] = defaultdict(list)
        plddt: Dict[str, List[np.ndarray]] = {}
        ptm: Dict[str, List[float]] = {}
        iptm: Dict[str, List[float]] = {}
        pae: Dict[str, List[np.ndarray]] = {}
        chain_pair_scores: Dict[str, Dict[str, List[np.ndarray]]] = {}
        complex_paths: Dict[str, Path] = {}
        residue_order = {}

        for oligo_name in names:
            if oligo_name not in outputs:
                raise ValueError(f"Missing prediction outputs for '{oligo_name}'.")

            per_seed_results = outputs[oligo_name]
            if not per_seed_results:
                raise ValueError(f"No predictions produced for '{oligo_name}'.")

            ranked_results = sorted(
                enumerate(per_seed_results),
                key=lambda item: item[1]["prediction"].get("ranking_confidence", 0.0),
                reverse=True,
            )
            sorted_results = [result for _, result in ranked_results]

            best_result = sorted_results[0]
            best_result["protein"] = self._apply_plddt_to_b_factors(
                best_result["protein"], best_result["prediction"]
            )
            output_step = runtime_ctx.current_run_state.step if archive is None or step is None else int(step)
            if archive is not None and output_step is None:
                output_step = 0
            jobname = f"step_{output_step:03d}_{oligo_name}"
            pdb_path = structure_dir / f"{jobname}_model.pdb"
            writer_protein = best_result["protein"]
            if archive is not None and self._is_multimer.get(oligo_name):
                writer_protein = self._core_multimer_pdb_protein(oligo_name, inputs[oligo_name], writer_protein)
            with self._stage_span("write_io"):
                get_default_writer().write_text(pdb_path, protein.to_pdb(writer_protein))
                wait_for_path(pdb_path)
            if archive is None:
                project_structure(pdb_path, runtime_ctx.runtime_resources.out_dir, alias)
            else:
                selected_index = ranked_results[0][0]
                chain_order = self._core_chain_order[oligo_name]
                lengths = {chain.id: len(chain.sequence) for chain in inputs[oligo_name].protein_chains}
                residue_axis = Axis("residue", tuple(
                    CoordinateLabel(chain_id, position)
                    for chain_id in chain_order for position in range(1, lengths[chain_id] + 1)
                ))
                chain_axis = Axis("chain", tuple(CoordinateLabel(chain_id) for chain_id in chain_order))
                samples = tuple(self._parallel_map(
                    lambda item: _af2_sample(
                        item[0], item[1],
                        pdb_path if item[0] == selected_index else None,
                        residue_axis, chain_axis,
                    ),
                    list(enumerate(per_seed_results)),
                ))
                states.append(StatePrediction(oligo_name, samples, samples[selected_index].key))
            complex_paths[oligo_name] = pdb_path

            plddt[oligo_name] = [
                np.asarray(result["prediction"]["plddt"], dtype=np.float32) / 100.0
                for result in sorted_results
            ]
            input_chains = inputs[oligo_name].chains
            chain_ids = chain_ids_for_oligo(oligo_name)
            if len(chain_ids) == len(input_chains) and all(
                str(chain.id) == chain_id and hasattr(chain, "sequence")
                and index < len(protein.PDB_CHAIN_IDS) and chain_id == protein.PDB_CHAIN_IDS[index]
                for index, (chain, chain_id) in enumerate(zip(input_chains, chain_ids))
            ):
                lengths = [len(chain.sequence) for chain in input_chains]
                expected_indices = np.repeat(np.arange(len(lengths)), lengths)
                residue_types = protein.residue_constants.restype_order_with_x
                expected_aatype = np.asarray([
                    residue_types.get(letter, residue_types["X"])
                    for chain in input_chains for letter in chain.sequence
                ])
                if all(
                    np.array_equal(result["protein"].chain_index, expected_indices)
                    and np.array_equal(result["protein"].aatype, expected_aatype)
                    and np.shape(result["prediction"]["plddt"]) == expected_indices.shape
                    for result in sorted_results
                ):
                    residue_order[oligo_name] = tuple(
                        (chain_id, pos)
                        for chain_id, length in zip(chain_ids, lengths)
                        for pos in range(1, length + 1)
                    )

            ptm_scores = [
                float(result["prediction"]["ptm"])
                for result in sorted_results
                if "ptm" in result["prediction"]
            ]
            if ptm_scores:
                ptm[oligo_name] = ptm_scores

            iptm_scores = [
                float(result["prediction"]["iptm"])
                for result in sorted_results
                if "iptm" in result["prediction"]
            ]
            if iptm_scores:
                iptm[oligo_name] = iptm_scores

            chain_pair_iptm = [
                np.asarray(
                    result["prediction"]["chain_pair_iptm"], dtype=np.float32
                )
                for result in sorted_results
                if "chain_pair_iptm" in result["prediction"]
            ]
            if chain_pair_iptm:
                chain_pair_scores[oligo_name] = {
                    "chain_pair_iptm": chain_pair_iptm
                }

            chain_ptm = [
                np.asarray(result["prediction"]["chain_ptm"], dtype=np.float32)
                for result in sorted_results
                if "chain_ptm" in result["prediction"]
            ]
            if chain_ptm:
                chain_pair_scores.setdefault(oligo_name, {})["chain_ptm"] = chain_ptm

            pae_matrices = [
                np.asarray(
                    result["prediction"]["predicted_aligned_error"], dtype=np.float32
                )
                for result in sorted_results
                if "predicted_aligned_error" in result["prediction"]
            ]
            if pae_matrices:
                pae[oligo_name] = pae_matrices

            for result in sorted_results:
                chain_plddt = (
                    np.asarray(result["prediction"]["plddt"], dtype=np.float32) / 100.0
                )
                res_idx = 0
                input_obj = inputs[oligo_name]
                if archive is None:
                    chain_rows = zip(input_obj.name, input_obj.chains)
                else:
                    by_id = {chain.id: chain for chain in input_obj.protein_chains}
                    chain_rows = ((chain_id, by_id[chain_id]) for chain_id in self._core_chain_order[oligo_name])
                for proto_name, chain in chain_rows:
                    if archive is None:
                        protomer = runtime_ctx.design_state.protomers.get(proto_name)
                        if protomer is None or protomer.type != ProtomerTypes.PROTEIN:
                            continue
                    chain_length = len(chain.sequence)
                    per_proto_plddt[proto_name].append(
                        chain_plddt[res_idx : res_idx + chain_length]
                    )
                    res_idx += chain_length

        scores = Scores(
            names=names,
            overall=OverallScores(metrics={"ptm": ptm or None, "iptm": iptm or None},
                                  units={"ptm": "fraction", "iptm": "fraction"},
                                  chain_pair_metrics=chain_pair_scores or None),
            per_residue=PerResidueScores(metrics={"plddt": plddt}, units={"plddt": "fraction"},
                                         protomer_plddt=dict(per_proto_plddt)),
            residue_pair=ResiduePairScores(metrics={"pae": pae or None, "pde": None}, units={"pae": "angstrom"}),
            artifacts=ScoreArtifacts(structures=complex_paths),
            producer=str(getattr(self, "alias", None) or type(self).__name__),
        )
        if residue_order:
            scores.residue_order = residue_order
        return scores, tuple(states)
