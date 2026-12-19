"""Task-neutral native refinement assembled from an existing run configuration.

The builder reuses Astrolabe's normal argument parsing, component construction,
mutator pipeline, evaluator pipeline, and :class:`LossEngine`.  Search control
comes from the generic branching owner.  Configuration errors for legacy
trajectory features that this search cannot preserve are rejected before any
model prediction runs.

Proposal seeds use the stable formula
``sha256("astrolabe.configured-refinement.proposal/v1:<run seed>:<step>")``.
Prediction calls always receive the repeat seed unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import json
import math
import os
import logging
import re
import shutil
from pathlib import Path
from typing import Any

from astrolabe.config.configuration import (
    BEAM_OPTION_FIELDS, BeamOptions, SearchAlgorithm, beam_control_values,
    proposal_mutator_cycle, validate_execution_selection,
)
from astrolabe.design.beam.reporting import beam_report
from astrolabe.config.loss_metadata import (
    CONTACT_PROBS_LOSSES,
    PAE_MATRIX_LOSSES,
    PDE_MATRIX_LOSSES,
)
from astrolabe.design.refinement_execution import refinement_model_sharing
from astrolabe.design.repeats import RepeatRun
from astrolabe.design.owner import SCIENTIFIC_OWNER
from astrolabe.design.retention import PersistenceLayout, resolve_retention_policy
from astrolabe.design.store import BlobUnavailable, DataStore, DataclassCodec, design_codec
from astrolabe.design.types import Blob, Candidate, Chemical, Key, SequenceEntity, key_for
from astrolabe.runtime.runtime_requirements import task_requirements
from astrolabe.evaluators.aggregation import evaluator_aliases
from astrolabe.evaluators.async_io import flush_default_writer
from astrolabe.profiling.stages import stage_span


LOGGER = logging.getLogger(__name__)


_SEARCH_KEYS = frozenset(
    {
        "algorithm",
        "width",
        "proposals_per_parent",
        "proposal_mutator_cycle",
        "max_evaluations",
        "max_generations",
        "proposal_cap",
        "measurement",
        "resume",
        "summary_format",
        "proposal_batch_size",
        "execution",
        "prediction_rng",
        "prediction_artifact",
        "retain_pde_matrix",
        "inverse_temperature",
        "resampling",
        *BEAM_OPTION_FIELDS,
        "exploration_constant",
    }
)
_WEIGHTED_SCORE_MEASUREMENTS = frozenset({None, "", "score", "loss", "weighted_score"})
_FROZEN_AF3 = "af3_frozen_confidence"
_DEFAULT_REUSE_DURABLE_CLOSURES = True
_DURABLE_UNSAFE_INITIALIZERS = frozenset({"generator", "from_mutator"})
_EXCLUDED_SCIENTIFIC_KEYS = frozenset(
    {
        "debug",
        "logging",
        "profiling",
        "out_dir",
        "raw_model_results_dir",
        "repeat_index",
        "repeat_plan",
        "repeats",
        "resume",
        "scheduling",
        "summary_format",
        "task_name",
        "root_prediction_receipt",
    }
)
_RAW_SCRATCH_FIELDS = (
    "_raw_model_results_dir_auto_managed",
    "_raw_model_results_dir_marker",
)
_ASSET_MANIFEST_SCHEMA = "astrolabe.configured-refinement.assets/v1"
# Component aliases in this set have no externally selected model assets.
_WEIGHTLESS_COMPONENT_TYPES = frozenset(
    {
        "dummy",
        "fake",
        "mcmc",
        "motifbreaker",
        "pore_blocker_mcmc",
        "sequence",
        "xmix",
    }
)
_ASSET_DIRECTORY_KEYS = frozenset(
    {
        "cache",
        "checkpoint_dir",
        "data_dir",
        "model_dir",
        "opendde_root_dir",
        "source_dir",
        "weights_dir",
    }
)
_ASSET_FILE_KEYS = frozenset(
    {
        "checkpoint",
        "checkpoint_path",
        "ckpt",
        "ckpt_path",
        "load_checkpoint_path",
        "model_ckpt",
        "model_features",
        "model_config",
        "model_path",
        "weights",
        "weights_path",
    }
)
_UNSUPPORTED_STAGE_FIELDS = (
    "_entrance",
    "acceptance_gate",
    "acceptance_threshold",
    "early_stopping",
    "prefix_early_stopping",
    "transition_consistency_gate",
)


@dataclass(frozen=True)
class _SearchSettings:
    algorithm: SearchAlgorithm
    width: int
    proposals_per_parent: int
    max_evaluations: int
    proposal_cap: int
    measurement: str
    summary_format: str | None
    resume: bool
    proposal_batch_size: int
    execution_mode: str
    workers: int
    score_workers: int
    evaluation_width: int
    prediction_rng: str
    model_sharing: str
    proposal_mutator_cycle: tuple[str, ...] = ()
    prediction_artifact: str | None = None
    retain_pde_matrix: bool = False
    reuse_durable_closures: bool = _DEFAULT_REUSE_DURABLE_CLOSURES
    async_mutator: bool = False
    score_queue_size: int = 0
    score_startup_timeout_s: float | None = None
    max_generations: int | None = None
    inverse_temperature: float | None = None
    resampling: str | None = None
    selection_rule: str | None = None
    exploration_constant: float | None = None
    retention: str | None = None
    beam: BeamOptions | None = None

    def mutator_for_slot(self, proposal_index: int) -> str | None:
        cycle = self.proposal_mutator_cycle
        return cycle[proposal_index % len(cycle)] if cycle else None


@dataclass(frozen=True)
class _AssetFile:
    role: str
    path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class _AssetComponent:
    role: str
    type: str
    state: str
    detail: str | None = None


@dataclass(frozen=True)
class _SelectedAssetManifest:
    components: tuple[_AssetComponent, ...]
    files: tuple[_AssetFile, ...]

    @property
    def complete(self) -> bool:
        return all(item.state != "unsupported" for item in self.components)

    def record(self) -> dict[str, Any]:
        return _asset_manifest_record(self)


@dataclass(frozen=True)
class _OwnedComponent:
    """Keep component shutdown with the run lifecycle that constructed it."""

    value: Any

    def shutdown(self) -> None:
        return None


@dataclass(frozen=True)
class _PipelineSession:
    loss_computer: Any
    stage_manager: Any
    inputs: Any


@dataclass(frozen=True)
class _PreparedCheckpoint:
    """Prepared state under the scientific and selected-asset identities."""

    protocol: Key
    candidate: Blob
    rng_before: Blob
    rng_after: Blob


_PREPARED_CHECKPOINT_CODEC = DataclassCodec(
    _PreparedCheckpoint,
    "astrolabe.configured-refinement.prepared/v1",
    nested_types=(Blob, Key),
)


def _positive_int(search: Mapping[str, Any], name: str) -> int:
    value = search.get(name)
    if type(value) is not int or value < 1:
        raise ValueError(f"cfg.search.{name} must be a positive integer")
    return value


def _search_settings(cfg: Any) -> _SearchSettings:
    if cfg is None or not hasattr(cfg, "get"):
        raise TypeError("cfg must be a composed configuration")
    search = cfg.get("search")
    if not isinstance(search, Mapping):
        raise TypeError("cfg.search must be a mapping")
    algorithm = validate_execution_selection(cfg)
    if algorithm not in {
        SearchAlgorithm.BEAM, SearchAlgorithm.FEYNMAN_KAC, SearchAlgorithm.MCTS,
    }:
        raise ValueError("configured refinement requires beam, feynman_kac or mcts")
    return _search_setting_values(cfg, search)


def _search_setting_values(cfg: Any, search: Mapping[str, Any]) -> _SearchSettings:
    """Validate journal settings independently of new-run algorithm selection."""
    unknown = set(str(key) for key in search) - _SEARCH_KEYS
    if unknown:
        raise ValueError(f"cfg.search has unsupported fields: {sorted(unknown)!r}")
    algorithm = SearchAlgorithm(str(search.get("algorithm", "beam")))
    if algorithm not in {
        SearchAlgorithm.BEAM, SearchAlgorithm.FEYNMAN_KAC, SearchAlgorithm.MCTS,
    }:
        raise ValueError("configured refinement requires beam, feynman_kac or mcts")
    beam = None
    if algorithm != SearchAlgorithm.BEAM and (set(search) & set(BEAM_OPTION_FIELDS)) - {"selection_rule"}:
        raise ValueError("Beam diversity and stagnation settings require beam search")
    if algorithm == SearchAlgorithm.FEYNMAN_KAC:
        inverse_temperature = search.get("inverse_temperature", 1.0)
        resampling = search.get("resampling", "systematic")
        if (type(inverse_temperature) not in (int, float)
                or not math.isfinite(float(inverse_temperature))
                or inverse_temperature <= 0.0):
            raise ValueError("search.inverse_temperature must be positive and finite")
        if resampling != "systematic":
            raise ValueError("search.resampling must be 'systematic'")
        if search.get("selection_rule") is not None or search.get("exploration_constant") is not None:
            raise ValueError("Feynman-Kac does not accept MCTS selection settings")
        inverse_temperature = float(inverse_temperature)
        selection_rule = exploration_constant = None
    elif algorithm == SearchAlgorithm.MCTS:
        selection_rule = search.get("selection_rule", "uct")
        exploration_constant = search.get("exploration_constant", math.sqrt(2.0))
        if selection_rule != "uct":
            raise ValueError("search.selection_rule must be 'uct'")
        if (type(exploration_constant) not in (int, float)
                or not math.isfinite(float(exploration_constant))
                or exploration_constant <= 0.0):
            raise ValueError("search.exploration_constant must be positive and finite")
        if search.get("inverse_temperature") is not None or search.get("resampling") is not None:
            raise ValueError("MCTS does not accept Feynman-Kac selection settings")
        inverse_temperature = resampling = None
        selection_rule = str(selection_rule)
        exploration_constant = float(exploration_constant)
    else:
        if any(search.get(key) is not None for key in (
            "inverse_temperature", "resampling", "exploration_constant",
        )):
            raise ValueError("beam does not accept Feynman-Kac or MCTS selection settings")
        beam = BeamOptions.from_mapping(search)
        selection_rule = beam.selection_rule
        inverse_temperature = resampling = exploration_constant = None

    raw_measurement = search.get("measurement")
    measurement = (
        None
        if raw_measurement is None
        else str(raw_measurement).strip().lower()
    )
    if measurement not in _WEIGHTED_SCORE_MEASUREMENTS:
        raise ValueError(
            "configured refinement measurement must use the existing "
            "LossEngine weighted score; got "
            f"{raw_measurement!r}"
        )

    raw_summary = search.get("summary_format")
    summary_format = None if raw_summary is None else str(raw_summary).strip().lower()
    if summary_format not in (None, "json"):
        raise ValueError(
            "search.summary_format must be null or 'json', "
            f"got {raw_summary!r}"
        )
    resume = search.get("resume", False)
    if type(resume) is not bool:
        raise ValueError("cfg.search.resume must be boolean")
    controls = beam_control_values(search)
    max_evaluations = controls.get("max_evaluations")
    if max_evaluations is None:
        max_evaluations = _positive_int({"max_evaluations": cfg.get("steps")}, "max_evaluations")
    max_generations = search.get("max_generations")
    if max_generations is not None and (type(max_generations) is not int or max_generations < 0):
        raise ValueError("cfg.search.max_generations must be null or a non-negative integer")
    raw_proposal_cap = search.get("proposal_cap")
    proposal_cap = (
        max(1, max_evaluations - 1)
        if raw_proposal_cap is None
        else raw_proposal_cap
    )
    if type(proposal_cap) is not int or proposal_cap < 1:
        raise ValueError("cfg.search.proposal_cap must be a positive integer")
    execution = search.get("execution", {})
    mode, sharing, score_queue_size = refinement_model_sharing(execution)
    unknown_execution = set(execution) - {"mode", "workers", "score_workers", "in_flight", "model_sharing",
                                            "reuse_durable_closures", "async_mutator", "score_queue_size",
                                            "score_startup_timeout_s", "retention"}
    if unknown_execution:
        raise ValueError(f"Unsupported search.execution fields: {sorted(unknown_execution)}")
    retention = execution.get("retention")
    resolved_retention = resolve_retention_policy(retention, resume=resume)
    if retention is not None:
        retention = resolved_retention.mode
    available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = execution.get("workers", min(2, available_cpus) if mode == "isolated" else 1)
    score_workers = execution.get("score_workers", workers)
    score_startup_timeout_s = execution.get("score_startup_timeout_s")
    if score_startup_timeout_s is not None and (
            type(score_startup_timeout_s) not in (int, float)
            or not math.isfinite(score_startup_timeout_s)
            or score_startup_timeout_s <= 0):
        raise ValueError(
            "search.execution.score_startup_timeout_s must be null (disabled) or finite positive seconds"
        )
    if score_startup_timeout_s is not None and (mode != "isolated" or sharing != "shared"):
        raise ValueError(
            "search.execution.score_startup_timeout_s requires isolated shared-model execution"
        )
    in_flight = execution.get("in_flight", workers)
    if type(workers) is not int or workers < 1:
        raise ValueError("search.execution.workers must be a positive integer")
    if type(score_workers) is not int or score_workers < 1:
        raise ValueError("search.execution.score_workers must be a positive integer")
    if type(in_flight) is not int or in_flight < 1:
        raise ValueError("search.execution.in_flight must be positive")
    if mode == "serial" and (workers != 1 or in_flight != 1 or score_workers != 1):
        raise ValueError("Multiple evaluator workers require search.execution.mode='isolated'")
    if score_workers != workers and (mode != "isolated" or sharing != "shared"):
        raise ValueError("Independent score_workers requires isolated shared-model execution")
    for name, default in (
        ("reuse_durable_closures", _DEFAULT_REUSE_DURABLE_CLOSURES),
        ("async_mutator", False),
    ):
        if type(execution.get(name, default)) is not bool:
            raise ValueError(f"search.execution.{name} must be a boolean")
    if score_queue_size and (mode != "isolated" or sharing != "shared"):
        raise ValueError(
            "search.execution.score_queue_size requires search.execution.mode='isolated' "
            "and search.execution.model_sharing='shared'"
        )
    width = controls.get("width", 2)
    per_parent = controls.get("proposals_per_parent", 2)
    batch = controls.get("proposal_batch_size", width * per_parent if mode == "isolated" else 1)
    prediction_rng = str(search.get(
        "prediction_rng", "fixed_request" if mode == "isolated" else "continuation",
    ))
    if prediction_rng not in {"fixed_request", "continuation"}:
        raise ValueError("search.prediction_rng must be fixed_request or continuation")
    if mode == "isolated" and prediction_rng != "fixed_request":
        raise ValueError("Isolated prediction requires search.prediction_rng='fixed_request'")
    if algorithm == SearchAlgorithm.MCTS and (
        mode != "serial" or workers != 1 or in_flight != 1 or batch != 1
        or score_queue_size != 0 or execution.get("async_mutator", False)
    ):
        raise ValueError(
            "MCTS requires serial execution, one worker/in-flight item, "
            "proposal_batch_size=1 and no Score queue or async mutator"
        )
    prediction_artifact = search.get("prediction_artifact")
    if prediction_artifact not in (None, _FROZEN_AF3):
        raise ValueError(f"search.prediction_artifact must be null or {_FROZEN_AF3!r}")
    retain_pde_matrix = search.get("retain_pde_matrix", False)
    if type(retain_pde_matrix) is not bool:
        raise ValueError("search.retain_pde_matrix must be boolean")
    return _SearchSettings(
        algorithm=algorithm,
        width=width,
        proposals_per_parent=per_parent,
        proposal_mutator_cycle=proposal_mutator_cycle(cfg),
        max_evaluations=max_evaluations,
        proposal_cap=proposal_cap,
        measurement="weighted_score",
        summary_format=summary_format,
        resume=resume,
        proposal_batch_size=batch,
        execution_mode=mode,
        workers=workers,
        score_workers=score_workers,
        score_startup_timeout_s=(None if score_startup_timeout_s is None
                                 else float(score_startup_timeout_s)),
        evaluation_width=in_flight,
        prediction_rng=prediction_rng,
        model_sharing=sharing,
        prediction_artifact=prediction_artifact,
        retain_pde_matrix=retain_pde_matrix,
        reuse_durable_closures=execution.get(
            "reuse_durable_closures", _DEFAULT_REUSE_DURABLE_CLOSURES,
        ),
        async_mutator=execution.get("async_mutator", False),
        score_queue_size=score_queue_size,
        max_generations=max_generations,
        inverse_temperature=inverse_temperature,
        resampling=resampling,
        selection_rule=selection_rule,
        beam=beam,
        exploration_constant=exploration_constant,
        retention=retention,
    )


def _plain_mapping(value: Any) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            converted = OmegaConf.to_container(value, resolve=True)
            return dict(converted) if isinstance(converted, Mapping) else {}
    except Exception:
        pass
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _resolved_mapping(value: Any) -> dict[str, Any]:
    from omegaconf import OmegaConf

    if value is None:
        return {}
    if OmegaConf.is_config(value):
        resolved = OmegaConf.to_container(
            value,
            resolve=True,
            throw_on_missing=True,
        )
    else:
        resolved = value
    if not isinstance(resolved, Mapping):
        raise TypeError("selected component configuration must be a mapping")
    return dict(resolved)


def _case_value(mapping: Mapping[str, Any], name: str) -> Any:
    selected = name.lower()
    for key, value in mapping.items():
        if str(key).lower() == selected:
            return value
    return None


def _merge_component_mapping(
    base: Mapping[str, Any] | None,
    override: Mapping[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for mapping in (base, override):
        if not isinstance(mapping, Mapping):
            continue
        for key, value in mapping.items():
            for existing in tuple(result):
                if existing.lower() == str(key).lower():
                    del result[existing]
                    break
            result[str(key)] = value
    if _case_value(result, "turboab") is not None:
        base_paths = _case_value(base or {}, "datapipeline")
        override_paths = _case_value(override, "datapipeline")
        if isinstance(base_paths, Mapping) and isinstance(override_paths, Mapping):
            result["datapipeline"] = _merge_component_mapping(base_paths, override_paths)
    return result


def _matching_component_base(
    container: Mapping[str, Any],
    component_type: str,
) -> Mapping[str, Any] | None:
    selected = _component_base_name(component_type)
    for key, value in container.items():
        if str(key).lower() == selected and isinstance(value, Mapping):
            return value
    return None


def _component_base_name(component_type: str) -> str:
    selected = component_type.lower()
    return {
        "mol-1": "mol1",
        "proteinmpnn": "ligandmpnn",
        "multistate_proteinmpnn": "ligandmpnn",
        "far_apart_tied_multitarget_ligandmpnn": "ligandmpnn",
        "grouped_ligandmpnn": "ligandmpnn",
        "proton_pottsmpnn": "protonpottsmpnn",
        "proton-pottsmpnn": "protonpottsmpnn",
    }.get(selected, selected)


def _config_path(value: Any) -> Path | None:
    if isinstance(value, Path):
        path = value
    elif isinstance(value, str):
        text = os.path.expandvars(value.strip())
        if not text or text.lower() in {"none", "null"}:
            return None
        path = Path(os.path.expanduser(text))
    else:
        return None
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _walk_asset_values(
    value: Any,
    *,
    path: str,
) -> tuple[tuple[str, str, Any], ...]:
    if not isinstance(value, Mapping):
        return ()
    values: list[tuple[str, str, Any]] = []
    for raw_key, item in value.items():
        key = str(raw_key)
        item_path = f"{path}.{key}" if path else key
        if isinstance(item, Mapping):
            values.extend(_walk_asset_values(item, path=item_path))
        else:
            values.append((key.lower(), item_path, item))
    return tuple(values)


def _hash_selected_file(role: str, path: Path) -> _AssetFile:
    from astrolabe.utils.asset_download import sha256_file

    if not path.is_file():
        raise FileNotFoundError(
            f"Selected model asset for {role} is unavailable: {path}"
        )
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    before_identity = (
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
        before.st_dev,
        before.st_ino,
    )
    after_identity = (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
        after.st_dev,
        after.st_ino,
    )
    if before_identity != after_identity:
        raise RuntimeError(
            f"Selected model asset changed while hashing: {path}"
        )
    return _AssetFile(
        role=role,
        path=str(path),
        sha256=digest,
        size_bytes=after.st_size,
    )


def _files_below(role: str, path: Path) -> tuple[_AssetFile, ...]:
    if not path.is_dir():
        raise FileNotFoundError(
            f"Selected model asset directory for {role} is unavailable: {path}"
        )
    before = tuple(sorted(item.resolve() for item in path.rglob("*") if item.is_file()))
    files = tuple(
        _hash_selected_file(role, item)
        for item in before
    )
    after = tuple(sorted(item.resolve() for item in path.rglob("*") if item.is_file()))
    if before != after:
        raise RuntimeError(
            f"Selected model asset directory changed while hashing: {path}"
        )
    if not files:
        raise FileNotFoundError(
            f"Selected model asset directory for {role} contains no files: {path}"
        )
    return files


def _generic_selected_files(
    role: str,
    mapping: Mapping[str, Any],
) -> tuple[_AssetFile, ...]:
    values = _walk_asset_values(mapping, path=role)
    directories: list[Path] = []
    candidates: list[Path] = []
    for key, _item_path, value in values:
        if key in _ASSET_DIRECTORY_KEYS:
            path = _config_path(value)
            if path is not None:
                directories.append(path)
        elif key in _ASSET_FILE_KEYS or key.startswith("checkpoint_"):
            path = _config_path(value)
            if path is not None:
                candidates.append(path)
        elif key == "model_name":
            path = _config_path(value)
            if path is not None and path.exists():
                candidates.append(path)
        elif key == "experiment_path":
            path = _config_path(value)
            if path is not None:
                directories.append(path)

    files: list[_AssetFile] = []
    for directory in directories:
        files.extend(_files_below(role, directory))
    for candidate in candidates:
        if candidate.exists():
            if candidate.is_dir():
                files.extend(_files_below(role, candidate))
            else:
                files.append(_hash_selected_file(role, candidate))
            continue
        matches = [
            directory / candidate
            for directory in directories
            if (directory / candidate).is_file()
        ]
        if matches:
            files.extend(_hash_selected_file(role, item) for item in matches)
            continue
        raise FileNotFoundError(
            f"Configured model asset for {role} is unavailable: {candidate}"
        )
    return tuple(files)


def _model_component_assets(
    role: str,
    component_type: str,
    mapping: Mapping[str, Any],
) -> tuple[_AssetComponent, tuple[_AssetFile, ...]]:
    selected = component_type.lower()
    if selected in {"mol1", "mol-1"}:
        from astrolabe.evaluators.mol1_contract import local_assets

        # Config-wide assets include both weights for auto/base (late Input IR
        # can upgrade base). This is not a single native request's asset set.
        paths, _ = local_assets(mapping)
        files = tuple(_hash_selected_file(role, path) for path in paths)
        return _AssetComponent(role, "mol1", "hashed"), _deduplicate_asset_files(files)
    if selected == "rosetta_crystal":
        states = _case_value(mapping, "states")
        if not isinstance(states, Mapping) or not states:
            raise ValueError(f"{role} requires crystal states for asset verification")
        files: list[_AssetFile] = []
        for state, config in states.items():
            if not isinstance(config, Mapping):
                raise ValueError(f"{role} crystal state {state!r} must be a mapping")
            params = _config_path(config.get("params"))
            references = config.get("references") or {}
            if not isinstance(references, Mapping):
                raise ValueError(f"{role} crystal references must be a mapping")
            reference_values = list(references.values())
            if config.get("reference") is not None:
                reference_values.append(config["reference"])
            if params is None or not reference_values:
                raise ValueError(f"{role} crystal state {state!r} lacks params or reference")
            for value in (params, *reference_values):
                path = _config_path(value)
                if path is None:
                    raise ValueError(f"{role} crystal state {state!r} has an invalid asset path")
                files.append(_hash_selected_file(role, path))
        return _AssetComponent(role, selected, "hashed"), _deduplicate_asset_files(files)
    if selected in _WEIGHTLESS_COMPONENT_TYPES:
        return _AssetComponent(role, selected, "weight_free"), ()
    if selected == "alphafold3":
        from astrolabe.evaluators.af3_turboab import turboab_settings

        raw_model_dir = _case_value(mapping, "model_dir")
        model_dir = _config_path(raw_model_dir)
        if model_dir is None:
            raise ValueError(
                f"{role} alphafold3 model_dir is not resolvable for durable resume"
            )
        files = _files_below(role, model_dir)
        turboab = turboab_settings(mapping, check_paths=True)
        if turboab is not None:
            files += tuple(
                _hash_selected_file(role, path)
                for path in (*turboab.database_files(), turboab.jackhmmer)
            )
        return _AssetComponent(role, selected, "hashed"), files
    if selected == "alphafold2":
        raw_data_dir = _case_value(mapping, "data_dir")
        data_dir = _config_path(raw_data_dir)
        if data_dir is None:
            raise ValueError(
                f"{role} alphafold2 data_dir is not resolvable for durable resume"
            )
        model_id = _case_value(mapping, "model_id")
        suffix = _case_value(mapping, "suffix")
        model_name = f"model_{3 if model_id is None else model_id}_{'multimer_v3' if suffix is None else suffix}"
        files = (_hash_selected_file(role, data_dir / "params" / f"params_{model_name}.npz"),)
        return _AssetComponent(role, selected, "hashed"), files

    checkpoint_location = {
        "surfdesign": ("experiment_path", "checkpoints", "best.ckpt"),
        "surfpro": ("checkpoint_dir", "", "checkpoint_best.pt"),
    }.get(selected)
    if checkpoint_location is not None:
        directory_key, subdirectory, default_name = checkpoint_location
        checkpoint = Path(str(_case_value(mapping, "checkpoint") or default_name)).expanduser()
        if not checkpoint.is_absolute():
            directory = _config_path(_case_value(mapping, directory_key))
            if directory is None:
                raise ValueError(f"{role} requires {directory_key} for a relative checkpoint")
            checkpoint = directory / subdirectory / checkpoint
        mapping = _merge_component_mapping(mapping, {"checkpoint": str(checkpoint)})

    files = _generic_selected_files(role, mapping)
    if files:
        return _AssetComponent(role, selected, "hashed"), files
    return (
        _AssetComponent(
            role,
            selected,
            "unsupported",
            "no selected weight/config file path can be content-verified",
        ),
        (),
    )


def _deduplicate_asset_files(
    files: list[_AssetFile],
) -> tuple[_AssetFile, ...]:
    roles: dict[str, set[str]] = {}
    digests: dict[str, tuple[str, int]] = {}
    for item in files:
        roles.setdefault(item.path, set()).add(item.role)
        digests[item.path] = (item.sha256, item.size_bytes)
    return tuple(
        _AssetFile(
            role=",".join(sorted(roles[path])),
            path=path,
            sha256=digests[path][0],
            size_bytes=digests[path][1],
        )
        for path in sorted(roles)
    )


def _selected_asset_manifest(cfg: Any) -> _SelectedAssetManifest:
    config = _resolved_active_config(cfg, apply_run_lifecycle=False)
    stages = _resolved_mapping(config.get("stages"))
    stage = _resolved_mapping(stages.get("default"))
    mutator_config = _resolved_mapping(config.get("mutator"))
    evaluator_config = _resolved_mapping(config.get("evaluator"))
    mutator_terms = _resolved_mapping(mutator_config.get("mutator_terms"))
    evaluator_terms = _resolved_mapping(
        evaluator_config.get("evaluator_terms")
    )

    components: list[_AssetComponent] = []
    files: list[_AssetFile] = []

    mutator_aliases = stage.get("mutators") or ()
    if isinstance(mutator_aliases, str):
        mutator_aliases = (mutator_aliases,)
    for raw_alias in mutator_aliases:
        alias = str(raw_alias)
        term = _resolved_mapping(mutator_terms.get(alias))
        from astrolabe.config.mutator_config import MUTATOR_DEFAULTS, mutator_implementation
        component_type = mutator_implementation(term)
        base: dict[str, Any] = {}
        for default_name in MUTATOR_DEFAULTS.get(component_type, (component_type,)):
            base = _merge_component_mapping(
                base, _case_value(mutator_config, default_name) or {},
            )
        effective = _merge_component_mapping(base, term)
        component, selected_files = _model_component_assets(
            f"mutator:{alias}",
            component_type,
            effective,
        )
        components.append(component)
        files.extend(selected_files)

    for evaluator_alias in evaluator_aliases(stage.get("evaluator")):
        evaluator_term = _resolved_mapping(evaluator_terms.get(evaluator_alias))
        evaluator_type = str(evaluator_term.get("_type") or "").strip()
        evaluator_base = _matching_component_base(evaluator_config, evaluator_type)
        evaluator_effective = _merge_component_mapping(evaluator_base, evaluator_term)
        component, selected_files = _model_component_assets(
            f"evaluator:{evaluator_alias}", evaluator_type, evaluator_effective,
        )
        components.append(component)
        files.extend(selected_files)

    initializer = _resolved_mapping(config.get("initializer"))
    initializer_mode = str(initializer.get("kind") or "sequence_sampling").strip().lower()
    components.append(
        _AssetComponent(
            f"initializer:{initializer_mode}",
            initializer_mode,
            "config_only",
        )
    )

    loss = _resolved_mapping(config.get("loss"))
    expression_terms = _resolved_mapping(loss.get("expression_terms"))
    loss_terms = _resolved_mapping(loss.get("loss_terms"))
    try:
        from astrolabe.losses.base import extract_loss_terms

        objective_names = set(
            extract_loss_terms(
                (
                    stage.get("weighted_score_expression"),
                    stage.get("acceptance_gate"),
                    stage.get("acceptance_threshold"),
                    stage.get("early_stopping"),
                    stage.get("prefix_early_stopping"),
                    *expression_terms.values(),
                ), loss_aliases=set(loss_terms) | set(expression_terms),
            )
        )
    except (ImportError, TypeError, ValueError):
        objective_names = set()
    for name in sorted(objective_names):
        if name in expression_terms and name not in loss_terms:
            # Derived score expressions are strings, not component mappings.
            # Their exact formulas are already bound by the canonical config.
            components.append(_AssetComponent(f"objective:{name}", "expression", "config_only"))
            continue
        configured = loss_terms.get(name, expression_terms.get(name))
        if configured is None:
            continue
        mapping = _resolved_mapping(configured)
        objective_type = str(mapping.get("_type") or name)
        components.append(
            _AssetComponent(
                f"objective:{name}",
                objective_type,
                "config_only",
            )
        )

    return _SelectedAssetManifest(
        components=tuple(components),
        files=_deduplicate_asset_files(files),
    )


def _asset_manifest_record(manifest: _SelectedAssetManifest) -> dict[str, Any]:
    return {
        "schema": _ASSET_MANIFEST_SCHEMA,
        "complete": manifest.complete,
        "components": [
            {
                "role": item.role,
                "type": item.type,
                "state": item.state,
                "detail": item.detail,
            }
            for item in manifest.components
        ],
        "files": [
            {
                "role": item.role,
                "path": item.path,
                "sha256": item.sha256,
                "size_bytes": item.size_bytes,
            }
            for item in manifest.files
        ],
    }


def _asset_manifest_identity(manifest: _SelectedAssetManifest) -> Key:
    return key_for(
        (
            _ASSET_MANIFEST_SCHEMA,
            _asset_manifest_record(manifest),
        )
    )


def _read_asset_manifest(path: Path) -> _SelectedAssetManifest:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {
        "schema",
        "complete",
        "components",
        "files",
    }:
        raise ValueError(f"Invalid selected-asset manifest: {path}")
    if raw["schema"] != _ASSET_MANIFEST_SCHEMA or type(raw["complete"]) is not bool:
        raise ValueError(f"Unsupported selected-asset manifest: {path}")
    components = []
    for item in raw["components"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"role", "type", "state", "detail"}
            or not all(
                isinstance(item[name], str)
                for name in ("role", "type", "state")
            )
            or (
                item["detail"] is not None
                and not isinstance(item["detail"], str)
            )
            or item["state"]
            not in {"config_only", "hashed", "unsupported", "weight_free"}
        ):
            raise ValueError(f"Invalid selected-asset component in {path}")
        components.append(_AssetComponent(**item))
    files = []
    for item in raw["files"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"role", "path", "sha256", "size_bytes"}
            or not all(
                isinstance(item[name], str)
                for name in ("role", "path", "sha256")
            )
            or type(item["size_bytes"]) is not int
            or item["size_bytes"] < 0
            or len(item["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in item["sha256"])
        ):
            raise ValueError(f"Invalid selected-asset file in {path}")
        files.append(_AssetFile(**item))
    manifest = _SelectedAssetManifest(tuple(components), tuple(files))
    if manifest.complete != raw["complete"]:
        raise ValueError(f"Inconsistent selected-asset completeness in {path}")
    return manifest


def _validate_resume_assets(
    cfg: Any,
    search: _SearchSettings,
    current: _SelectedAssetManifest,
) -> None:
    if not search.resume:
        return
    manifest_path = PersistenceLayout.for_output(
        Path(str(cfg.get("out_dir"))).expanduser().resolve()
    ).assets_manifest_path
    saved = _read_asset_manifest(manifest_path)
    if not saved.complete:
        unsupported = [
            item.role
            for item in saved.components
            if item.state == "unsupported"
        ]
        raise ValueError(
            "Cannot resume configured refinement because selected assets "
            f"cannot be content-verified: {unsupported!r}"
        )
    if saved != current:
        raise ValueError(
            "Selected model asset content changed on resume: "
            f"{manifest_path}"
        )


def _contains_enabled_hook(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    for hook in value.values():
        if isinstance(hook, Mapping) and bool(hook.get("enabled", False)):
            return True
    return False


def _validate_configured_losses(cfg: Any):
    """Inspect registered loss functions without constructing a LossEngine."""

    try:
        import astrolabe.losses  # noqa: F401
    except Exception as exc:
        raise ValueError(
            "configured refinement cannot preflight registered losses"
        ) from exc
    from astrolabe.config.loss_config import (
        PAIR_PAE_LOSSES, SAMPLE_CONFIDENCE_LOSSES, loss_oligomers, resolve_confidence_selectors,
    )
    from astrolabe.config.loss_metadata import PYROSETTA_LOSS_TYPES
    from astrolabe.losses.base import (
        extract_best_namespace_terms,
        extract_loss_terms,
        loss_registry,
    )
    from astrolabe.runtime.pipeline_init import _selects_hipae
    from astrolabe.runtime.pipeline_outputs import POST_EVAL_HOOK_LOSS_TYPES
    from astrolabe.runtime.runtime_usage import selected_explicit_losses
    from astrolabe.selectors.spec import SAMPLE
    from .configured_sample_confidence import (
        ConfiguredSamplePlan, SampleConfidenceQuery, configured_sample_metrics, require_frozen_pde_selectors,
    )
    from .native_mixed_ipsae2 import MIXED_IPSAE2_LOSS, mixed_requests, normalize_mixed_plan
    from .native_mixed_ipsae2_summary import (
        SUMMARY_IPSAE2_LOSS, mixed_summary_requests, normalize_mixed_summary_plan,
    )
    from .native_region_ipsae2 import REGION_IPSAE2_LOSS, normalize_region_plan, region_requests

    loss_cfg = cfg.get("loss") or {}
    stages = _plain_mapping(cfg.get("stages"))
    stage = _plain_mapping(stages.get("default"))
    expression_terms = _plain_mapping(loss_cfg.get("expression_terms"))
    defined_losses = loss_cfg.get("loss_terms") or {}
    expressions = [
        stage.get("weighted_score_expression"),
        stage.get("acceptance_gate"),
        stage.get("acceptance_threshold"),
        stage.get("early_stopping"),
        stage.get("prefix_early_stopping"),
        *expression_terms.values(),
    ]
    referenced = set(extract_loss_terms(
        expressions, loss_aliases=set(defined_losses) | set(expression_terms) | set(loss_registry.valid_losses),
    ))
    referenced.update(extract_best_namespace_terms(stage.get("prefix_early_stopping")))
    isolated = _plain_mapping(
        _plain_mapping(cfg.get("search")).get("execution")
    ).get("mode", "serial") == "isolated"
    search = _plain_mapping(cfg.get("search"))
    frozen = search.get("prediction_artifact") == _FROZEN_AF3
    evaluator_section = cfg.get("evaluator") or {}
    evaluator_terms = evaluator_section.get("evaluator_terms") or {}
    from astrolabe.evaluators.aggregation import evaluator_aliases

    selected_evaluators = evaluator_aliases(stage.get("evaluator"))
    evaluator_term = (
        evaluator_terms.get(selected_evaluators[0]) or {}
        if len(selected_evaluators) == 1 else {}
    )
    evaluator_kind = str(evaluator_term.get("_type", "")).strip().lower()
    sample_options = None
    if evaluator_kind == "boltz":
        from astrolabe.config.component_config import merge_component_config

        sample_options = merge_component_config(
            evaluator_section, ("boltz",), evaluator_term, family="evaluator", resolve=False,
        )
    sample_metrics = configured_sample_metrics(evaluator_kind, options=sample_options)
    if sample_metrics and _selects_hipae(cfg):
        sample_metrics = frozenset()
    retain_pde_matrix = search.get("retain_pde_matrix", False)
    if retain_pde_matrix and "pde" not in sample_metrics:
        raise ValueError("search.retain_pde_matrix requires an evaluator with configured sample PDE evidence")
    unsupported_frozen_losses = PAIR_PAE_LOSSES | {
        "pae", "pde", "ipsae", "ipsae_min", "smooth_ipsae", "pae_min", "scaled_pae_min",
        "target_hotspot_plddt", "binder_iptm", "binder_ptm", "chain_pair_iptm",
        "intra_contact_lis", "intra_iptm", "intra_lis", "intra_pae_min",
        "cross_contact_lis", "cross_iptm", "cross_lis", "cross_pae_min",
    }
    active = stage.get("active_loss_terms")
    assemblies = tuple(stage.get("oligo") or ())
    measured = (
        referenced | set(selected_explicit_losses(cfg)) if active is None else set(active)
    )
    frozen_queries, contact_plan, region_plan, mixed_plan, summary_plan = {}, [], [], [], []
    required_samples = []
    ipsae_plans = {
        REGION_IPSAE2_LOSS: (region_requests, region_plan),
        MIXED_IPSAE2_LOSS: (mixed_requests, mixed_plan),
        SUMMARY_IPSAE2_LOSS: (mixed_summary_requests, summary_plan),
    }

    # With no explicit selection, keep inspecting all configured terms.
    inspected = referenced | set(defined_losses) | measured if active is None else measured
    for name in sorted(inspected):
        configured_sample = False
        configured = defined_losses.get(name)
        if configured is None:
            if name not in loss_registry.valid_losses:
                continue
            spec_name = name
        else:
            configured = _plain_mapping(configured)
            spec_name = str(configured.get("_type", "")).strip()
            if not spec_name:
                continue
            if spec_name in SAMPLE_CONFIDENCE_LOSSES:
                path = f"loss.loss_terms.{name}"
                try:
                    source, specs = resolve_confidence_selectors(spec_name, configured)
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                if source == SAMPLE:
                    if spec_name not in sample_metrics:
                        raise ValueError(f"{path}: source: sample has no configured Raw {spec_name} evidence")
                    configured_sample = True
                    if name in measured:
                        selectors = ((specs["selector"],) * (1 if spec_name == "plddt" else 2)
                                     if "selector" in specs else (specs["left"], specs["right"]))
                        if spec_name == "pde" and not retain_pde_matrix:
                            try:
                                require_frozen_pde_selectors(selectors)
                            except ValueError as exc:
                                raise ValueError(f"{path}: {exc}") from exc
                        selected = loss_oligomers(configured) or assemblies
                        if missing := set(selected) - set(assemblies):
                            raise ValueError(f"{path}: sample confidence state(s) not evaluated: {sorted(missing)}")
                        required_samples.extend(
                            (name, SampleConfidenceQuery.from_specs(state, spec_name, selectors))
                            for state in selected
                        )
        planned_contact = frozen and spec_name == "contact_pae" and name in measured
        needs_native_confidence = spec_name in unsupported_frozen_losses or (
            spec_name == "plddt" and configured is not None and configured.get("selector") is not None
        )
        if frozen and name in measured and needs_native_confidence and not (planned_contact or configured_sample):
            raise ValueError(
                f"loss {name!r} ({spec_name}): {_FROZEN_AF3} does not supply this legacy confidence query"
            )
        if planned_contact:
            from astrolabe.losses.frozen_af3 import contact_requests

            selected = loss_oligomers(configured or {})
            states = tuple(state for state in stage.get("oligo") or ()
                           if selected is None or state in selected)
            contact_plan.extend(contact_requests(states, name, configured or {}))
        if spec_name == "frozen_af3_confidence" and name in measured:
            from astrolabe.losses.frozen_af3 import confidence_query

            if not frozen:
                raise ValueError(f"loss {name!r} needs search.prediction_artifact={_FROZEN_AF3}")
            if configured is None or "quantity" not in configured:
                raise ValueError(f"loss.loss_terms.{name}.quantity is required")
            query = confidence_query(**{
                key: configured[key]
                for key in ("quantity", "chains", "direction", "reduction", "cutoff")
                if key in configured
            })
            selected = loss_oligomers(configured)
            for state in stage.get("oligo") or ():
                if selected is None or state in selected:
                    frozen_queries.setdefault(state, []).append(query)
        if spec_name in ipsae_plans and name in measured:
            if not frozen:
                raise ValueError(f"loss {name!r} needs search.prediction_artifact={_FROZEN_AF3}")
            options = configured or {}
            mandatory = {"quantity", "left", "right"}
            if spec_name == MIXED_IPSAE2_LOSS:
                mandatory.add("direction")
            if not mandatory <= options.keys():
                raise ValueError(f"loss {name!r} requires {', '.join(sorted(mandatory))}")
            selected = loss_oligomers(options)
            states = tuple(state for state in stage.get("oligo") or ()
                           if selected is None or state in selected)
            query_options = {
                key: options[key] for key in ("quantity", "left", "right", "direction", "cutoff")
                if key in options
            }
            requests, plan = ipsae_plans[spec_name]
            plan.extend(requests(states, name, **query_options))
        try:
            function = loss_registry.get_function(spec_name)
        except (KeyError, ValueError) as exc:
            if name in referenced:
                raise ValueError(
                    f"configured refinement cannot resolve active loss {name!r}"
                ) from exc
            continue
        code = getattr(function, "__code__", None)
        needs_pose = spec_name in PYROSETTA_LOSS_TYPES or (
            code is not None and "_require_pyrosetta" in code.co_names
        )
        if spec_name in POST_EVAL_HOOK_LOSS_TYPES or (needs_pose and not isolated):
            raise ValueError(
                "configured refinement loss requires live complex poses or a "
                f"post-eval hook ({name!r}); an exact pose codec is required"
            )
    states = stage.get("oligo") or ()
    frozen_plan = (frozen_queries, tuple(contact_plan), normalize_region_plan(region_plan, states),
                   normalize_mixed_plan(mixed_plan, states), normalize_mixed_summary_plan(summary_plan, states))
    # Outside the existing AF3 route, capture the sample projection only for
    # explicit sample Loss terms or an explicit PDE retention request.
    non_af3 = evaluator_kind != "alphafold3"
    if non_af3 and not (required_samples or retain_pde_matrix):
        sample_metrics = frozenset()
    return frozen_plan, ConfiguredSamplePlan(
        sample_metrics, retain_pde_matrix, tuple(required_samples), retain_coordinates=non_af3,
    )


def _required_pair_metrics(
    cfg: Any,
    frozen_plan: Any,
    sample_plan: Any,
) -> tuple[str, ...]:
    """Compute residue-pair metrics required by active losses, selectors, or plans."""
    from astrolabe.evaluators.scores import CONFIDENCE_ALIASES
    from astrolabe.config.loss_config import SAMPLE_CONFIDENCE_LOSSES, resolve_confidence_selectors
    from astrolabe.losses.base import (
        extract_best_namespace_terms,
        extract_loss_terms,
        loss_registry,
    )
    from astrolabe.runtime.pipeline_init import _selects_hipae
    from astrolabe.runtime.runtime_usage import selected_explicit_losses
    from astrolabe.selectors.spec import SAMPLE

    required: set[str] = set()
    loss_cfg = cfg.get("loss") or {}
    stages = _plain_mapping(cfg.get("stages"))
    stage = _plain_mapping(stages.get("default"))
    expression_terms = _plain_mapping(loss_cfg.get("expression_terms"))
    defined_losses = loss_cfg.get("loss_terms") or {}
    expressions = [
        stage.get("weighted_score_expression"),
        stage.get("acceptance_gate"),
        stage.get("acceptance_threshold"),
        stage.get("early_stopping"),
        stage.get("prefix_early_stopping"),
        *expression_terms.values(),
    ]
    referenced = set(
        extract_loss_terms(
            expressions,
            loss_aliases=(
                set(defined_losses)
                | set(expression_terms)
                | set(loss_registry.valid_losses)
            ),
        )
    )
    referenced.update(extract_best_namespace_terms(stage.get("prefix_early_stopping")))
    active = stage.get("active_loss_terms")
    measured = (
        referenced | set(selected_explicit_losses(cfg)) if active is None else set(active)
    )
    frozen = _plain_mapping(cfg.get("search")).get("prediction_artifact") == _FROZEN_AF3

    for name in sorted(measured):
        configured = defined_losses.get(name)
        if configured is None:
            spec_name = name
        else:
            configured = _plain_mapping(configured)
            spec_name = str(configured.get("_type", "")).strip() or name
        configured_sample = False
        if configured is not None and spec_name in SAMPLE_CONFIDENCE_LOSSES:
            source, _ = resolve_confidence_selectors(spec_name, configured)
            configured_sample = source == SAMPLE
        planned_contact = frozen and spec_name == "contact_pae"
        if spec_name in PAE_MATRIX_LOSSES and not (planned_contact or configured_sample):
            required.update(CONFIDENCE_ALIASES["pae"])
        if spec_name in PDE_MATRIX_LOSSES and not configured_sample:
            required.update(CONFIDENCE_ALIASES["pde"])
        if spec_name in CONTACT_PROBS_LOSSES or name == "contact_probs":
            required.add("contact_probs")

    if _selects_hipae(cfg):
        required.update(CONFIDENCE_ALIASES["pae"])
    if sample_plan is not None and getattr(sample_plan, "retain_pde_matrix", False):
        required.update(CONFIDENCE_ALIASES["pde"])
    # frozen_plan materializes its own frozen evidence blobs at prediction time;
    # keep the parameter explicit at this boundary for callers and future plans.
    _ = frozen_plan
    return tuple(sorted(required))


def _cleanup_ephemeral_native_scratch(layout: PersistenceLayout) -> None:
    """Remove empty or ephemeral scratch directories under ``.native_refinement``."""
    root = layout.native_refinement_root
    if not root.is_dir():
        return
    ephemeral_prefixes = (
        "proposal-input_",
        "measurement-input_",
        "worker-check_",
        "worker-score-check_",
        "evaluation_",
    )
    for child in list(root.iterdir()):
        if child == layout.dedup_structures_root:
            continue
        if child.is_dir():
            if child.name.startswith(ephemeral_prefixes):
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    if not any(child.iterdir()):
                        child.rmdir()
                except OSError:
                    pass
    if layout.dedup_structures_root.is_dir():
        try:
            if not any(layout.dedup_structures_root.iterdir()):
                layout.dedup_structures_root.rmdir()
        except OSError:
            pass
    try:
        if not any(root.iterdir()):
            root.rmdir()
    except OSError:
        pass


def _validate_static_preflight(args: Any):
    """Reject trajectory-only controls before constructing any model owner."""
    from astrolabe.runtime.pipeline_init import _resolve_initializer_mode, _selects_hipae

    stages = _plain_mapping(getattr(args, "stages", None))
    active_stages = {
        str(name): value for name, value in stages.items() if value is not None
    }
    if set(active_stages) != {"default"}:
        raise ValueError(
            "configured refinement supports exactly one static stage named "
            f"'default'; got {sorted(active_stages)!r}"
        )
    stage = _plain_mapping(active_stages["default"])
    if _plain_mapping(args.get("search")).get("prediction_artifact") == _FROZEN_AF3:
        evaluator = _plain_mapping(args.get("evaluator"))
        terms = _plain_mapping(evaluator.get("evaluator_terms"))
        aliases = evaluator_aliases(stage.get("evaluator"))
        alias = aliases[0] if len(aliases) == 1 else None
        term = _plain_mapping(terms.get(alias))
        if str(term.get("_type", "")).strip().lower() != "alphafold3":
            raise ValueError(f"search.prediction_artifact={_FROZEN_AF3} requires an AlphaFold3 evaluator")
        if _selects_hipae(args):
            raise ValueError(f"search.prediction_artifact={_FROZEN_AF3} cannot supply a live HiPAE matrix")
    search_execution = _plain_mapping(
        _plain_mapping(getattr(args, "search", None)).get("execution")
    )
    search_execution.setdefault("mode", "serial")
    if search_execution.get("mode") == "isolated":
        predockers = _plain_mapping(
            _plain_mapping(getattr(args, "predocker", None)).get("predocker_terms")
        )
        loss = args.get("loss") or {}
        loss_specs = loss.get("loss_terms") or {}
        active = stage.get("active_loss_terms")
        expressions = [
            str(stage.get("weighted_score_expression") or ""),
            *[str(item) for item in _plain_mapping(loss.get("expression_terms")).values()],
        ]
        if (
            any(value is not None for value in predockers.values())
            or any(
                str(_plain_mapping(value).get("_type", alias)).lower() == "autodock_penalty"
                for alias in loss_specs if active is None or alias in active
                if (value := loss_specs[alias]) is not None
            )
            or any("autodock_penalty" in expression for expression in expressions)
        ):
            raise ValueError(
                "isolated refinement cannot preserve predocker/out_dir measurement "
                "dependencies; use serial refinement for this configuration"
            )
    unsupported = [
        name
        for name in _UNSUPPORTED_STAGE_FIELDS
        if stage.get(name) not in (None, "", [], {})
    ]
    if unsupported:
        raise ValueError(
            "configured refinement cannot preserve stage controls "
            f"{unsupported!r}; use the trajectory pipeline"
        )

    mutator = getattr(args, "mutator", None)
    # Stateful adapters below restore their private scientific projection.
    # Shared disk queues and predocker sidecars lack that exclusive contract.
    terms = _plain_mapping(_plain_mapping(mutator).get("mutator_terms"))
    for alias in stage.get("mutators") or ():
        term = _plain_mapping(terms.get(alias))
        kind = str(term.get("_type", "")).lower()
        if kind == "dplm":
            from astrolabe.config.component_config import merge_component_config
            effective = merge_component_config(mutator, ("DPLM",), terms[alias])
            if effective.get("response_cache", True):
                raise ValueError("durable DPLM requires response_cache=false; shared disk queue is live-only")
    if any(value is not None for value in _plain_mapping(
        _plain_mapping(getattr(args, "predocker", None)).get("predocker_terms")
    ).values()):
        raise ValueError("configured refinement cannot restore predocker scientific sidecars; use the trajectory pipeline")
    if bool(getattr(mutator, "stack_pre_update", False)):
        raise ValueError(
            "configured refinement does not support mutator.stack_pre_update"
        )
    if getattr(mutator, "stack_pre_update_max_entropy", None) not in (
        None,
        "",
        "null",
        "None",
    ):
        raise ValueError(
            "configured refinement does not support "
            "mutator.stack_pre_update_max_entropy without stack_pre_update"
        )
    if getattr(args, "reference_selection", None) is not None:
        raise ValueError("configured refinement does not support reference_selection")
    if bool(getattr(args, "enable_pyrosetta", False)) and search_execution.get("mode") != "isolated":
        raise ValueError(
            "configured refinement cannot persist live PyRosetta poses"
        )
    if bool(getattr(args, "use_metropolis_acceptance", False)):
        raise ValueError(
            "configured refinement uses BranchingPolicy selection, not "
            "Metropolis acceptance"
        )
    initializer_mode = _resolve_initializer_mode(args)
    if initializer_mode in _DURABLE_UNSAFE_INITIALIZERS:
        raise ValueError(
            "configured refinement cannot resume model-backed initialization "
            f"({initializer_mode!r}) before the paid model receipt"
        )
    if _contains_enabled_hook(getattr(args, "post_eval_hooks", None)):
        raise ValueError(
            "configured refinement does not support post-eval hooks that "
            "create or rewrite live pose state"
        )

    from astrolabe.evaluators.per_residue_scores import per_residue_scores_requires_complex_poses

    if per_residue_scores_requires_complex_poses(
        getattr(args, "per_residue_scores", None)
    ):
        raise ValueError(
            "configured refinement cannot persist live per-residue pose scores"
        )
    return _validate_configured_losses(args)


def _generic_proposal_seed(run_seed: int, proposal_step: int) -> int:
    if type(run_seed) is not int or type(proposal_step) is not int:
        raise TypeError("proposal seed inputs must be integers")
    payload = (
        f"astrolabe.configured-refinement.proposal/v1:"
        f"{run_seed}:{proposal_step}"
    ).encode("ascii")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    return value or 1


def _candidate_state(candidate: Candidate) -> dict[str, Any]:
    assignments: dict[str, Any] = {}
    for assignment in candidate.assignments:
        value = assignment.value
        if isinstance(value, SequenceEntity):
            assignments[assignment.variable] = {
                "kind": value.kind,
                "sequence": "".join(value.tokens),
                "modifications": [
                    {"index": index, "name": name}
                    for index, name in value.modifications
                ],
            }
        elif isinstance(value, Chemical):
            assignments[assignment.variable] = {
                "kind": "chemical",
                "graph": value.graph.identity.digest,
            }
        else:  # pragma: no cover - validated by the design system
            raise TypeError(
                f"unsupported candidate assignment {type(value).__name__}"
            )
    return {
        "identity": candidate.identity.digest,
        "system": candidate.system.digest,
        "assignments": assignments,
    }


def _candidate_label(candidate: Candidate) -> str:
    return key_for(
        ("astrolabe.configured-refinement.candidate/v1", candidate.assignments)
    ).digest


def _structure_paths(scores: Any, assemblies: tuple[str, ...]) -> dict[str, str]:
    raw = getattr(scores, "complex_paths", None)
    if not isinstance(raw, Mapping):
        return {}
    return {
        assembly: str(raw[assembly])
        for assembly in assemblies
        if assembly in raw and raw[assembly] is not None
    }


def measure_configured_scores(
    loss_computer, scores, runtime_config, assemblies, *, data=None, frozen_request_id=None,
    sample_plan=None, sample_request_id=None,
    candidate_id=None, proposal_id=None, request_id=None, system_id=None,
    comparison_context=None, producer=None,
    deliver_to: Path | None = None,
) -> NativeMeasurement:
    """Keep registry order, reductions and the configured expression unchanged."""
    from contextlib import ExitStack
    from .configured_sample_confidence import configured_sample_score_view
    from .native_refinement import NativeMeasurement
    from astrolabe.losses.base import project_loss_context

    if candidate_id is not None and any(
        row.producer_kind == "evaluator_aggregate" for row in scores.overall.native
    ):
        # The score job has its own request ID. Do not relabel model samples
        # with it when binding the actual group reply to its candidate.
        scores.bind_candidate(candidate_id, request_id=scores.group_request_id())

    producer_scores = runtime_config.get("producer_scores")
    if producer_scores is not None:
        from astrolabe.evaluators.evaluation_metric_reference import bind_producer_scores

        bind_producer_scores(scores, producer_scores, candidate_id=candidate_id)

    with ExitStack() as stack:
        frozen_af3 = None
        if frozen_request_id is not None or getattr(scores, "frozen_af3_raw", None) is not None:
            from astrolabe.losses.frozen_af3 import frozen_af3_score_context
            from .configured_frozen_af3 import read_configured_frozen_af3_evidence

            evidence = read_configured_frozen_af3_evidence(scores, data, request_id=frozen_request_id)
            frozen_af3 = evidence.base
            stack.enter_context(frozen_af3_score_context(
                frozen_af3, evidence.named_contact_pae, evidence.protein_ipsae2,
                evidence.region_ipsae2, evidence.mixed_ipsae2, evidence.mixed_summary,
            ))
        view = scores if sample_plan is None else stack.enter_context(configured_sample_score_view(
            scores, data, request_id=sample_request_id, plan=sample_plan, frozen_af3=frozen_af3,
        ))
        binding = dict(candidate_id=candidate_id, proposal_id=proposal_id,
                       system_id=system_id, request_id=request_id)
        weighted_score, terms = loss_computer.compute_loss(
            view, runtime_config, **(binding if any(value is not None for value in binding.values()) else {}),
        )
        score = float(weighted_score)
        if not math.isfinite(score):
            raise ValueError(f"configured refinement score is not finite: {score!r}")
        if view is not scores and any(value is not None for value in binding.values()):
            loss_computer.publish_results(scores, terms, score, **binding, source_scores=view)
    score_paths = _structure_paths(scores, assemblies)
    if deliver_to is not None:
        from .retention import materialize_structure
        for assembly, path in score_paths.items():
            source = Path(path)
            target, _ = materialize_structure(deliver_to, source.read_bytes(), suffix=source.suffix)
            scores.complex_paths[assembly] = target
            score_paths[assembly] = str(target)
    metrics = {
        "structure_paths": score_paths,
        "loss": project_loss_context(loss_computer, terms, assemblies),
    }
    if sample_plan is not None and sample_plan.metrics and comparison_context is not None:
        from .configured_sample_confidence import saved_sample_evidence

        metrics["raw_evidence"] = saved_sample_evidence(
            scores, data, request_id=sample_request_id, plan=sample_plan,
            candidate_id=candidate_id, system_id=system_id,
            comparison_context=comparison_context, producer=producer,
        )
    return NativeMeasurement(
        score=score,
        metrics=metrics,
        structure_path=next(iter(score_paths.values()), ""),
    )


@dataclass(frozen=True)
class _RawEvidenceRetention:
    data: DataStore
    references: tuple[Blob, ...]
    resolved: bool
    reason: str | None = None

    def validate_cleanup(self, raw_dir: Path) -> None:
        if not self.resolved or not self.references:
            raise ValueError(self.reason or "best candidate native evidence has incomplete saved references/coverage")
        root = self.data.root
        if root is None or Path(root).resolve().is_relative_to(raw_dir.resolve()):
            raise ValueError("retained evidence DataStore must be outside raw cleanup directory")


def retain_best_sample_evidence(result, *, data, comparison_context, producer):
    """Publish all scalar ties from one explicit configured comparison context.

    The search frontier and recovery snapshots are left intact. Only references
    already attached by measurement may enter this output selection.
    """
    from .native_scores import (
        NATIVE_SCORES_ENVELOPE_CODEC, NATIVE_SCORES_FIELD_CODEC, _decode_score_reference,
    )
    from .configured_sample_confidence import CONFIGURED_SAMPLE_REFERENCE_CODECS

    for codec in CONFIGURED_SAMPLE_REFERENCE_CODECS:
        data.register(codec)

    items = result.member_items()
    if not items or any(not math.isfinite(member.score) for _, member in items):
        raise ValueError("raw retention requires completed finite scalar measurements")
    best = max(member.score for _, member in items)
    retained = []
    references = []
    for evaluation_id, member in items:
        if member.score != best:
            continue
        evidence = result.metrics(member).get("raw_evidence")
        if evidence is None:
            evidence = {
                "availability": "unavailable", "raw": None,
                "reason": "measurement has no explicitly bound native sample evidence",
            }
        else:
            expected = {
                "candidate_identity": member.candidate.identity.digest,
                "system_identity": member.candidate.system.digest,
                "comparison_context": comparison_context, "producer": producer,
            }
            if any(evidence.get(name) != value for name, value in expected.items()):
                raise ValueError(f"evaluation {evaluation_id}: raw evidence identity/context mismatch")
            reference = evidence.get("raw")
            if reference is not None:
                # Resolve the same Raw to check the request; never relabel it.
                from .configured_sample_confidence import CONFIGURED_SAMPLE_RAW_CODECS

                blob = Blob(Key(reference["identity"]), reference["codec"])
                envelope = data.get(member.scores, NATIVE_SCORES_ENVELOPE_CODEC)
                field = next((row for row in envelope.fields if row.name == "configured_sample_raw"), None)
                saved = None if field is None else _decode_score_reference(
                    data.get(field.value, NATIVE_SCORES_FIELD_CODEC), "configured_sample_raw", data,
                )
                if blob != saved:
                    raise ValueError(f"evaluation {evaluation_id}: raw differs from its Scores snapshot")
                codec = next((codec for codec in CONFIGURED_SAMPLE_RAW_CODECS
                              if codec.identity == blob.codec), None)
                if codec is None or data.get(blob, codec).request_id != evidence.get("request_id"):
                    raise ValueError(f"evaluation {evaluation_id}: raw evidence request mismatch")
                references.append(blob)
        retained.append({
            "evaluation_id": evaluation_id, "score": member.score,
            "candidate_identity": member.candidate.identity.digest,
            "system_identity": member.candidate.system.digest,
            "evidence": evidence,
        })
    # Persist existing closures, without another per-candidate JSON/blob.
    data.persist(tuple(references))
    availability = {row["evidence"]["availability"] for row in retained}
    summary = {
        "rule": "scalar_best_with_all_ties", "comparison_context": comparison_context,
        "producer": producer, "best_score": best, "retained": retained,
        "availability": ("present" if availability == {"present"} else
                         "unavailable" if availability == {"unavailable"} else "partial"),
        "coverage": "saved configured native sample fields only; not all Loss inputs or new queries",
        "pending": ["Pareto", "cross-stage comparison contexts", "additional filters",
                    "other output owners and backend raw formats"],
    }
    resolved = len(references) == len(retained) and availability == {"present"}
    return summary, _RawEvidenceRetention(data, tuple(references), resolved)


def configured_sample_retention_output(result, *, execution_mode, sample_plan, data,
                                       comparison_context, producer, raw_dir):
    """Resolve the output handoff separately from scientific evaluation success."""
    if not sample_plan.metrics:
        return {
            "availability": "not_applicable",
            "reason": "no configured native sample retention required",
        }, None
    reason = f"native sample retention handoff pending for execution mode {execution_mode!r}"
    summary = {
        "availability": "unavailable", "reason": reason,
        "comparison_context": comparison_context, "producer": producer,
    }
    retention = _RawEvidenceRetention(data, (), False, reason)
    if execution_mode == "serial":
        try:
            summary, retention = retain_best_sample_evidence(
                result, data=data, comparison_context=comparison_context, producer=producer,
            )
        except (OSError, BlobUnavailable) as error:
            reason = f"saved native sample reference closure unavailable: {error}"
            summary["reason"] = reason
            retention = _RawEvidenceRetention(data, (), False, reason)
    if raw_dir is not None:
        path = Path(str(raw_dir))
        try:
            retention.validate_cleanup(path)
        except (OSError, ValueError) as error:
            summary["raw_cleanup"] = {
                "action": "preserve", "availability": "unavailable",
                "path": str(path), "reason": str(error),
            }
        else:
            summary["raw_cleanup"] = {"action": "eligible", "path": str(path)}
    return summary, retention


def snapshot_score_context(runtime_config, data) -> Blob:
    """Reuse the exact native value codec, including structured contributions."""
    from omegaconf import OmegaConf
    from astrolabe.evaluators.scores import (
        OverallScores,
        PerResidueScores,
        ResiduePairScores,
        ScoreArtifacts,
        Scores,
    )
    from .native_scores import snapshot_scores

    def plain(value):
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        if type(value) is dict:
            return {key: plain(item) for key, item in value.items()}
        if type(value) is list:
            return [plain(item) for item in value]
        if type(value) is tuple:
            return tuple(plain(item) for item in value)
        return value

    envelope = Scores(
        names=[],
        overall=OverallScores(),
        per_residue=PerResidueScores(),
        residue_pair=ResiduePairScores(),
        artifacts=ScoreArtifacts(),
    )
    envelope.configured_runtime_config = plain(runtime_config)
    reference = snapshot_scores(envelope, data)
    data.persist((reference,))
    return reference


def _prediction_capture(
    mode,
    data,
    directory,
    request_id,
    frozen_plan,
    sample_plan,
    *,
    deduplicate_structures: bool = False,
    sync_files: bool = True,
):
    if mode is None:
        if not sample_plan.metrics:
            return {}
        from functools import partial
        from .configured_sample_confidence import capture_sample_confidence

        return {"capture": partial(capture_sample_confidence, request_id=request_id,
                                   plan=sample_plan, data=data, directory=directory)}
    from .configured_frozen_af3 import capture_frozen_af3

    required, contact_plan, region_plan, mixed_plan, summary_plan = frozen_plan

    def capture(evaluator, inputs, runtime_config):
        return capture_frozen_af3(
            evaluator, inputs, runtime_config, data=data, directory=directory, request_id=request_id,
            required_queries=required, contact_plan=contact_plan, region_plan=region_plan,
            mixed_plan=mixed_plan, summary_plan=summary_plan,
            sample_plan=sample_plan,
            protein_ipsae2=any(len(fold.chains) > 1 for fold in inputs.values()),
            deduplicate_structures=deduplicate_structures,
            sync_files=sync_files,
        )

    return {"capture": capture}


def _canonical_config(cfg: Any, repeat: RepeatRun, search: _SearchSettings) -> Any:
    from omegaconf import OmegaConf, open_dict

    if repeat.output is None:
        raise ValueError("RepeatRun.output is required for configured refinement")
    value = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    value._set_flag("allow_objects", True)
    with open_dict(value):
        if value.get("repeat_plan") is not None:
            del value.repeat_plan
        value.seed = repeat.seed
        value.repeats = 1
        value.repeat_index = repeat.index
        value.out_dir = str(Path(repeat.output).expanduser())
        value.search = {
            "algorithm": search.algorithm.value,
            "width": search.width,
            "proposals_per_parent": search.proposals_per_parent,
            "max_evaluations": search.max_evaluations,
            "max_generations": search.max_generations,
            "proposal_cap": search.proposal_cap,
            "measurement": search.measurement,
            "summary_format": search.summary_format,
            "resume": search.resume,
            "proposal_batch_size": search.proposal_batch_size,
            "prediction_rng": search.prediction_rng,
            "execution": {
                "mode": search.execution_mode,
                "workers": search.workers,
                "score_workers": search.score_workers,
                **({"score_startup_timeout_s": search.score_startup_timeout_s}
                   if search.score_startup_timeout_s is not None else {}),
                **({"retention": search.retention}
                   if search.retention is not None else {}),
                "in_flight": search.evaluation_width,
                "reuse_durable_closures": search.reuse_durable_closures,
                "async_mutator": search.async_mutator,
                "score_queue_size": search.score_queue_size,
                "model_sharing": search.model_sharing,
            },
        }
        if search.prediction_artifact is not None:
            value.search.prediction_artifact = search.prediction_artifact
        if search.retain_pde_matrix:
            value.search.retain_pde_matrix = True
        if search.inverse_temperature is not None:
            value.search.inverse_temperature = search.inverse_temperature
            value.search.resampling = search.resampling
        if search.beam is not None:
            value.search.update(asdict(search.beam))
        elif search.selection_rule is not None:
            value.search.selection_rule = search.selection_rule
            value.search.exploration_constant = search.exploration_constant
    return value


def _resolved_active_config(
    args: Any,
    *,
    apply_run_lifecycle: bool = True,
) -> dict[str, Any]:
    """Resolve selected science inputs without optional inactive roots."""

    from astrolabe.config import run_config_lifecycle
    from omegaconf import OmegaConf

    persisted = (
        run_config_lifecycle.build_persisted_run_config(args)
        if apply_run_lifecycle
        else args
    )
    unresolved = OmegaConf.to_container(persisted, resolve=False)
    if not isinstance(unresolved, Mapping):
        raise ValueError("scientific configuration must resolve to a mapping")

    # A pruned run config can still contain implementation roots retained by an
    # older lifecycle serializer. Resolve selected component subtrees while
    # dropping inactive roots whose optional assets are deliberately unset.
    active_component_names: set[str] = set()
    overwritten_defaults: dict[tuple[str, str], set[str]] = {}
    known_component_names: dict[str, set[str]] = {}
    sections: dict[str, Mapping[str, Any]] = {}
    for section_name, terms_name, selector_name in (
        ("evaluator", "evaluator_terms", "evaluator"),
        ("mutator", "mutator_terms", "mutators"),
    ):
        section = unresolved.get(section_name)
        if not isinstance(section, Mapping):
            continue
        sections[section_name] = section
        terms = section.get(terms_name)
        if not isinstance(terms, Mapping):
            continue
        section_components: set[str] = set()
        for key, value in section.items():
            if key not in {
                terms_name,
                "enabled_aliases",
                "pre_eval_hooks",
                "scheduling",
                "selectors",
            } and isinstance(value, Mapping):
                section_components.add(str(key).casefold())
        known_component_names[section_name] = section_components
        stages = unresolved.get("stages")
        default_stage = (
            stages.get("default", {})
            if isinstance(stages, Mapping)
            else {}
        )
        selected = default_stage.get(selector_name) if isinstance(
            default_stage, Mapping
        ) else None
        aliases = (
            [selected]
            if isinstance(selected, str)
            else list(selected or ())
        )
        for raw_alias in aliases:
            term = terms.get(str(raw_alias))
            if not isinstance(term, Mapping):
                continue
            component_type = str(term.get("_type") or "").strip()
            default_names = (_component_base_name(component_type),)
            if section_name == "mutator":
                from astrolabe.config.mutator_config import MUTATOR_DEFAULTS, mutator_implementation
                component_type = mutator_implementation(term)
                default_names = MUTATOR_DEFAULTS.get(component_type, (component_type,))
            if component_type:
                active_component_names.add(component_type.casefold())
                override_keys = {str(key).casefold() for key in term}
                for default_name in default_names:
                    base_name = str(default_name).casefold()
                    active_component_names.add(base_name)
                    overwritten_defaults.setdefault(
                        (section_name, base_name), set(override_keys)
                    ).intersection_update(override_keys)

    unresolved_cfg = OmegaConf.create(unresolved)
    filtered = dict(unresolved)
    for section_name, section in sections.items():
        selected_section = dict(section)
        for key in tuple(selected_section):
            folded = str(key).casefold()
            if (
                folded in known_component_names[section_name]
                and folded not in active_component_names
            ):
                del selected_section[key]
        filtered[section_name] = selected_section

    for key in tuple(filtered):
        folded = str(key).casefold()
        if folded in active_component_names:
            continue
        value = filtered[key]
        if not isinstance(value, Mapping):
            continue
        if any(
            folded in names
            for names in known_component_names.values()
        ):
            del filtered[key]
            continue

    initializer = filtered.get("initializer")
    if isinstance(initializer, Mapping):
        mode = initializer.get("generator")
        selected_initializer = dict(initializer)
        if mode != "rfd3":
            selected_initializer.pop("rfd3", None)
        filtered["initializer"] = selected_initializer

    # Recompute environment requirements after inactive component sections were
    # removed, so unrelated replay-only paths do not enter scientific identity.
    run_config_lifecycle._prune_env_sections(filtered)
    required_env_keys = {
        str(key)
        for key in (
            task_requirements(filtered).get("required_env_keys") or ()
        )
    }

    def is_required(path: str, key: str) -> bool:
        parts = path.split(".")
        if len(parts) == 3:
            section, backend, option = parts
            # Environment pruning follows the effective alias. A default can
            # still contain an interpolation that no selected alias reads.
            if option.casefold() in overwritten_defaults.get(
                (section, backend.casefold()), ()
            ):
                return False
        top_level = path.split(".", 1)[0].casefold()
        selected_component_path = (
            top_level in active_component_names
            or path.startswith("evaluator.")
            or path.startswith("mutator.")
        )
        return (
            path.startswith("loss.")
            or path.startswith("stages.")
            or (
                selected_component_path
                and key.casefold()
                in _ASSET_FILE_KEYS | _ASSET_DIRECTORY_KEYS
            )
            or any(
                path == required_key
                or path.startswith(f"{required_key}.")
                or required_key.startswith(f"{path}.")
                for required_key in required_env_keys
            )
            or (
                (path.startswith("evaluator.") or path.startswith("mutator."))
                and key.casefold()
                in {"python_bin", "repo_path", "repo_paths"}
            )
        )

    raw = _resolve_config_values(OmegaConf.create(filtered), is_required=is_required)
    if not isinstance(raw, Mapping):
        raise ValueError("scientific configuration must resolve to a mapping")
    result = {str(name): value for name, value in raw.items()}
    for name in tuple(result):
        original = unresolved_cfg[name]
        if (
            result[name] == {}
            and OmegaConf.is_dict(original)
            and len(original) > 0
        ):
            del result[name]
    return result


def _resolve_config_values(
    cfg: Any,
    *,
    is_required: Callable[[str, str], bool],
    preserve_mandatory: bool = False,
) -> Any:
    from omegaconf import OmegaConf
    from omegaconf.errors import (
        InterpolationKeyError, InterpolationResolutionError, MissingMandatoryValue,
    )

    # Configured refinement has one static stage. A null list enables all
    # declared terms, while an explicit list can leave definitions dormant.
    active = OmegaConf.select(cfg, "stages.default.active_loss_terms")
    loss_terms = OmegaConf.select(cfg, "loss.loss_terms") or {}
    inactive_losses = set(loss_terms) - set(active) if active is not None else set()
    missing = object()

    def missing_value(
        error: Exception,
        *,
        path: str,
        key: str,
        inactive_loss: bool,
    ) -> Any:
        # Keep readable values for existing scientific identities. An active
        # reference still resolves through the original OmegaConf subtree.
        if inactive_loss:
            return missing
        if preserve_mandatory and isinstance(error, MissingMandatoryValue):
            return "???"
        if (
            not isinstance(error, (InterpolationKeyError, MissingMandatoryValue))
            or is_required(path, key)
        ):
            raise error
        return missing

    def resolve_node(node: Any, path: str, key: str, inactive_loss: bool = False) -> Any:
        if OmegaConf.is_dict(node):
            result = {}
            for raw_child_name in node.keys():
                child_name = str(raw_child_name)
                child_path = f"{path}.{child_name}" if path else child_name
                child_inactive = inactive_loss or (
                    path == "loss.loss_terms" and child_name in inactive_losses
                )
                try:
                    child = node[raw_child_name]
                except (InterpolationResolutionError, MissingMandatoryValue) as exc:
                    resolved = missing_value(
                        exc,
                        path=child_path,
                        key=child_name,
                        inactive_loss=child_inactive,
                    )
                    if resolved is not missing:
                        result[child_name] = resolved
                    continue
                if child == "???":
                    resolved = missing_value(
                        MissingMandatoryValue(
                            f"Missing mandatory value at {child_path}"
                        ),
                        path=child_path,
                        key=child_name,
                        inactive_loss=child_inactive,
                    )
                    if resolved is not missing:
                        result[child_name] = resolved
                    continue
                resolved = resolve_node(child, child_path, child_name, child_inactive)
                if resolved is not missing:
                    result[child_name] = resolved
            return result
        if OmegaConf.is_list(node):
            result = []
            for index in range(len(node)):
                try:
                    child = node[index]
                except (InterpolationResolutionError, MissingMandatoryValue) as exc:
                    resolved = missing_value(
                        exc,
                        path=f"{path}[{index}]",
                        key=key,
                        inactive_loss=inactive_loss,
                    )
                    if resolved is not missing:
                        result.append(resolved)
                    continue
                resolved = resolve_node(
                    child,
                    f"{path}[{index}]",
                    key,
                    inactive_loss,
                )
                if resolved is not missing:
                    result.append(resolved)
            return result
        if not OmegaConf.is_config(node):
            return node
        try:
            if bool(getattr(node, "_is_missing", lambda: False)()):
                raise MissingMandatoryValue(f"Missing value at {path}")
            return OmegaConf.to_container(
                node,
                resolve=True,
                throw_on_missing=True,
            )
        except (InterpolationResolutionError, MissingMandatoryValue) as exc:
            return missing_value(exc, path=path, key=key, inactive_loss=inactive_loss)

    return resolve_node(cfg, "", "")


def _worker_config_yaml(cfg: Any) -> str:
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationResolutionError

    try:
        return OmegaConf.to_yaml(cfg, resolve=True)
    except InterpolationResolutionError:
        # Transfer resolved values before the worker sets its own output paths.
        # Outside dormant Loss terms, retain the YAML serializer's requirements.
        resolved = _resolve_config_values(
            cfg, is_required=lambda _path, _key: True, preserve_mandatory=True,
        )
        return OmegaConf.to_yaml(OmegaConf.create(resolved, flags={"allow_objects": True}))


def _scientific_config_payload(args: Any) -> dict[str, Any]:
    """Return the complete model-affecting config with lifecycle fields removed."""

    raw = _resolved_active_config(args)

    def normalize(value: Any, *, path: str) -> Any:
        if value is None or type(value) in (bool, int, str):
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError(f"scientific configuration has non-finite value at {path}")
            return value
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, Mapping):
            result = {}
            for name, item in value.items():
                key = str(name)
                # Optional execution-only controls (CPU readiness deadline and
                # operational persistence retention) never change the scientific
                # payload; do not exempt similarly named backend/scientific fields.
                if path == "cfg.search.execution" and key in {
                    "score_startup_timeout_s",
                    "retention",
                }:
                    continue
                if key in _EXCLUDED_SCIENTIFIC_KEYS:
                    continue
                result[key] = normalize(item, path=f"{path}.{key}")
            return result
        if isinstance(value, (list, tuple)):
            return [
                normalize(item, path=f"{path}[{index}]")
                for index, item in enumerate(value)
            ]
        if isinstance(value, (set, frozenset)):
            return sorted(
                (normalize(item, path=f"{path}{{set}}") for item in value),
                key=lambda item: key_for(item).digest,
            )
        value = getattr(value, "value", value)
        if value is None or type(value) in (bool, int, str):
            return value
        raise ValueError(
            f"scientific configuration value at {path} has no stable codec: "
            f"{type(value).__module__}.{type(value).__qualname__}"
        )

    payload = normalize(raw, path="cfg")
    if not isinstance(payload, dict):
        raise TypeError("scientific configuration payload must be a mapping")
    # Fail before any paid model initialization if a value has no design codec.
    key_for(("astrolabe.configured-refinement.scientific/v1", payload))
    return payload


def _validate_resume_root(cfg: Any, search: _SearchSettings, repeat: RepeatRun) -> None:
    if not search.resume:
        return
    if repeat.total != 1 or repeat.index != 0:
        raise ValueError("search.resume=true requires exactly one repeat")
    configured = Path(str(cfg.get("out_dir"))).expanduser().resolve()
    if repeat.output is None or Path(repeat.output).expanduser().resolve() != configured:
        raise ValueError("search.resume=true requires cfg.out_dir to be the original run root")
    if not configured.is_dir():
        raise FileNotFoundError(f"Resume run directory does not exist: {configured}")
    layout = PersistenceLayout.for_output(configured)
    required = (
        layout.journal_path,
        layout.assets_manifest_path,
        configured / "config.yaml",
        configured / "provenance.json",
        configured / "01_evaluations.jsonl",
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot resume configured refinement without durable run files: "
            + ", ".join(str(path) for path in missing)
        )


def _match_saved_beam_defaults(saved: dict, current: dict) -> None:
    """Compare against the pre-options Beam wire format without rehashing its journal."""
    old = saved.get("search") or {}
    new = current.get("search") or {}
    if (old.get("algorithm") == new.get("algorithm") == "beam"
            and old.keys().isdisjoint(BEAM_OPTION_FIELDS)
            and all(key in new and new[key] == default
                    for key, default in asdict(BeamOptions()).items())):
        for key in BEAM_OPTION_FIELDS:
            del new[key]


def _validate_persisted_scientific_config(args: Any) -> dict[str, Any]:
    from omegaconf import OmegaConf

    current = _scientific_config_payload(args)
    saved_path = Path(args.out_dir) / "config.yaml"
    saved = _scientific_config_payload(OmegaConf.load(saved_path))
    # The parser can allocate new scratch after an interrupted attempt.
    # Retain the values already included in this journal's scientific identity.
    for key in _RAW_SCRATCH_FIELDS:
        current.pop(key, None)
        if key in saved:
            current[key] = saved[key]
    _match_saved_beam_defaults(saved, current)
    if current != saved:
        raise ValueError(
            f"Scientific configuration changed on resume: {saved_path}"
        )
    return current


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        _write_json(temporary, value)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_root_prediction_import(args, search, selected_assets, candidate, *, frozen_plan, sample_plan):
    """Verify a raw-only root in a separate source epoch, before model loading.

    Deliberately not resume/migration: only loss configuration and the stage's
    derived score expression may differ. Candidate/System bind the initialized
    sequence, assembly, templates/MSAs and fixed constraints by content.
    """
    from omegaconf import OmegaConf
    from .refinement_worker import read_root_prediction, _blob
    from .runtime import ContractConflict

    value = args.get("root_prediction_receipt")
    if value is None:
        return None
    if (search.resume or search.execution_mode != "isolated"
            or search.prediction_rng != "fixed_request"
            or int(args.get("repeats", 1)) != 1):
        raise ContractConflict("root_prediction_receipt requires one fresh isolated fixed_request run")
    path = Path(str(value)).expanduser().resolve(strict=True)
    source_root = path.parents[2]
    if Path(args.out_dir).resolve() == source_root:
        raise ContractConflict("root prediction import must use a NEW run directory")
    receipt, source_data, original = read_root_prediction(path)
    saved_path = source_root / "config.yaml"
    saved_bytes = saved_path.read_bytes()
    provenance = json.loads((source_root / "provenance.json").read_text())
    if hashlib.sha256(saved_bytes).hexdigest() != provenance["config"]["sha256"]:
        raise ContractConflict("source persisted config differs from its provenance")
    saved = OmegaConf.create(saved_bytes.decode())
    saved_search = _search_settings(saved)
    if saved_search.prediction_rng != "fixed_request" or saved_search.execution_mode != "isolated":
        raise ContractConflict("source root has no fixed-request isolated prediction contract")
    saved_assets = _read_asset_manifest(PersistenceLayout.for_output(source_root).assets_manifest_path)
    old_science, new_science = _scientific_config_payload(saved), _scientific_config_payload(args)
    old_protocol = key_for((
        "astrolabe.configured-refinement.protocol/v3",
        key_for(("astrolabe.configured-refinement.scientific/v1", old_science)),
        _asset_manifest_identity(saved_assets),
    ))
    if receipt["scoring_identity"] != old_protocol.digest:
        raise ContractConflict("source receipt is not bound to its saved config/assets")
    for payload in (old_science, new_science):
        for key in _RAW_SCRATCH_FIELDS:
            payload.pop(key, None)
        payload.pop("loss", None)
        # These broker-only controls cannot change a completed prediction.
        # Device allocation, execution mode and all prediction controls remain
        # exact; import never relaxes live resource admission.
        for key in ("telemetry_path", "telemetry_recovery"):
            payload.get("execution", {}).pop(key, None)
        # A future generation stop cannot change an already completed root.
        payload.get("search", {}).pop("max_generations", None)
        for stage in payload.get("stages", {}).values():
            stage.pop("weighted_score_expression", None)
    _match_saved_beam_defaults(old_science, new_science)
    if old_science != new_science:
        raise ContractConflict("root import prediction/input configuration changed")
    # Ignore mutator/objective qualification: neither produced this root.
    def prediction_assets(manifest):
        record = _asset_manifest_record(manifest)
        components = [item for item in record["components"] if item["role"].startswith("evaluator:")]
        if not components or any(item["state"] not in {"hashed", "weight_free"} for item in components):
            raise ContractConflict("root import evaluator assets cannot be content-verified")
        return (components, [item for item in record["files"] if item["role"].startswith("evaluator:")])
    if prediction_assets(saved_assets) != prediction_assets(selected_assets):
        raise ContractConflict("root import selected prediction asset contents changed")
    source_candidate = source_data.get(_blob(receipt["candidate_blob"]), design_codec)
    if (source_candidate != candidate or receipt["seed"] != int(args.seed)
            or receipt["sequence"] != _candidate_label(candidate)):
        raise ContractConflict("root import initialized Candidate/System/sequence/seed changed")
    # Confirm the original raw structures cover precisely the selected assembly.
    from .native_scores import NATIVE_SCORES_ENVELOPE_CODEC
    envelope = source_data.get(_blob(receipt["raw_scores"]), NATIVE_SCORES_ENVELOPE_CODEC)
    assemblies = tuple(args.stages.default.oligo)
    if {item.assembly for item in envelope.structures} != set(assemblies):
        raise ContractConflict("root import raw structures do not match the selected assemblies")
    if search.prediction_artifact == _FROZEN_AF3 or sample_plan.required:
        from tempfile import TemporaryDirectory
        from astrolabe.losses.frozen_af3 import (
            covered_confidence, covered_contact_pae, covered_mixed_ipsae2, covered_mixed_summary,
            covered_region_ipsae2,
        )
        from .configured_frozen_af3 import read_configured_frozen_af3_evidence
        from .configured_sample_confidence import require_configured_sample_queries
        from .native_scores import restore_scores

        frozen_queries, contact_plan, region_plan, mixed_plan, summary_plan = frozen_plan
        try:
            with TemporaryDirectory(prefix="astrolabe-frozen-root-") as destination:
                scores = restore_scores(_blob(receipt["raw_scores"]), source_data, destination)
                evidence = None
                if search.prediction_artifact == _FROZEN_AF3:
                    evidence = read_configured_frozen_af3_evidence(
                        scores, source_data, request_id=receipt["_request_hash"],
                        required_region_plan=region_plan, required_mixed_plan=mixed_plan,
                        required_summary_plan=summary_plan,
                    )
                require_configured_sample_queries(
                    scores, source_data, request_id=receipt["_request_hash"], plan=sample_plan,
                    frozen_af3=evidence.base if evidence is not None else None,
                )
            if evidence is not None:
                for state in evidence.base.states:
                    for query in frozen_queries.get(state.state, ()):
                        covered_confidence(state, query, evidence.protein_ipsae2)
                for entry in contact_plan:
                    covered_contact_pae(evidence.named_contact_pae, entry)
                for entry in region_plan:
                    covered_region_ipsae2(evidence.region_ipsae2, entry)
                for entry in mixed_plan:
                    covered_mixed_ipsae2(evidence.mixed_ipsae2, entry)
                for entry in summary_plan:
                    covered_mixed_summary(evidence.mixed_summary, entry)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ContractConflict(f"root import confidence evidence: {error}") from error
    return {"path": str(path), "source_sha256": hashlib.sha256(original).hexdigest()}


def run_configured_refinement(cfg: Any, repeat: RepeatRun) -> dict[str, Any]:
    """Run one refinement repeat under the shared scientific state owner."""

    if not isinstance(repeat, RepeatRun):
        raise TypeError("repeat must be a design.repeats.RepeatRun")
    from astrolabe.config.startup_validation import _check_evaluator_aggregation

    errors = []
    _check_evaluator_aggregation(cfg, errors)
    if errors:
        raise ValueError("; ".join(errors))
    search = _search_settings(cfg)
    if (search.score_startup_timeout_s is not None
            and cfg.get("root_prediction_receipt") is not None
            and (search.max_evaluations == 1 or search.max_generations == 0)):
        raise ValueError(
            "search.execution.score_startup_timeout_s is unsupported for root_score_only; "
            "remove it or set null to use the existing raw-import Score path without a deadline"
        )
    if cfg.get("root_prediction_receipt") is not None and (repeat.total != 1 or repeat.index != 0):
        raise ValueError("root_prediction_receipt requires exactly one repeat")
    run_cfg = _canonical_config(cfg, repeat, search)
    _validate_resume_root(run_cfg, search, repeat)
    selected_assets = _selected_asset_manifest(run_cfg)
    _validate_resume_assets(run_cfg, search, selected_assets)
    from astrolabe.runtime.session import resource_session

    with resource_session(_plain_mapping(run_cfg.get("execution"))) as resources:
        if search.execution_mode == "isolated" and resources is None:
            # The asset owner already resolved the static stage's selection.
            # Inactive model terms must not block a CPU-only candidate lane.
            if any(
                component.type.lower() != "dummy"
                for component in selected_assets.components
                if component.role.startswith("evaluator:")
            ):
                raise ValueError(
                    "Isolated evaluator workers require a shared resource owner: "
                    "set execution.mode=resident_serial/adaptive, or inherit "
                    "ASTROLABE_RESOURCE_SOCKET"
                )
        with SCIENTIFIC_OWNER:
            return _run_configured_refinement_locked(
                run_cfg, repeat, search, selected_assets,
            )


def _run_configured_refinement_locked(
    run_cfg: Any,
    repeat: RepeatRun,
    search: _SearchSettings,
    selected_assets: _SelectedAssetManifest,
) -> dict[str, Any]:
    """Run one generic refinement repeat over the selected single stage.

    The configured components are constructed once by the normal pipeline
    initializer.  The returned summary contains only nested search metrics,
    complete candidate assignments, and evaluation artifact paths.
    """

    from astrolabe.cli.argparser import parse_arguments, set_random_seeds
    from astrolabe.core.runtime_context import reset_runtime_context, resolve_runtime_context
    from astrolabe.design.branching import BranchingPolicy
    from astrolabe.design.legacy import LegacyContext
    from astrolabe.design.native_mutation import (
        MutationStepRequest,
        execute_mutation_continuation,
    )
    from astrolabe.design.native_refinement import (
        DeferredEvaluator,
        NativeMeasurement,
        NativeProposal,
        NativeRefinementSpec,
        _PROPOSAL_CODEC,
        run_native_refinement,
        run_parallel_native_refinement,
    )
    from astrolabe.design.runtime import ContractConflict, Runtime
    from astrolabe.design.store import DataStore
    from astrolabe.runtime import (
        pipeline_driver,
        pipeline_eval,
        pipeline_logging,
        pipeline_outputs,
        pipeline_setup,
    )
    from astrolabe.utils.base import construct_standard_input

    args = None
    runtime = None
    raw_retention = None
    succeeded = False
    completed_existing = False
    reset_runtime_context()

    frozen_plan, sample_plan = _validate_static_preflight(run_cfg)
    retention_policy = resolve_retention_policy(search.retention, resume=search.resume)
    effective_retention = retention_policy.to_dict()["effective_retention"]
    required_pair_metrics = _required_pair_metrics(
        run_cfg, frozen_plan, sample_plan,
    )
    try:
        existing_run_dir = (
            Path(str(run_cfg.out_dir)).expanduser().resolve()
            if search.resume
            else None
        )
        args = parse_arguments(
            run_cfg,
            existing_run_dir=existing_run_dir,
            persist_config=not search.resume,
        )
        pipeline_logging.setup_logging(args.out_dir, getattr(args, "logging", None))
        LOGGER.info(
            "Configured refinement effective retention: %s",
            json.dumps(effective_retention, sort_keys=True),
        )
        output = Path(args.out_dir)
        provenance_path = output / "provenance.json"
        if search.resume:
            provenance = json.loads(
                provenance_path.read_text(encoding="utf-8")
            )
            completed_existing = provenance.get("state") == "completed"
        if provenance_path.is_file() and not completed_existing:
            provenance_record = json.loads(
                provenance_path.read_text(encoding="utf-8")
            )
            if isinstance(provenance_record, dict):
                provenance_record["effective_retention"] = effective_retention
                _write_json_atomic(provenance_path, provenance_record)

        scientific_config = (
            _validate_persisted_scientific_config(args)
            if search.resume
            else _scientific_config_payload(args)
        )
        scientific_identity = key_for(
            (
                "astrolabe.configured-refinement.scientific/v1",
                scientific_config,
            )
        )
        asset_identity = _asset_manifest_identity(selected_assets)
        protocol = key_for(
            (
                "astrolabe.configured-refinement.protocol/v3",
                scientific_identity,
                asset_identity,
            )
        )

        layout = PersistenceLayout.for_output(output)
        checkpointed = retention_policy.mode != "normal"
        runtime_root = layout.framework_root if checkpointed else None
        if not search.resume:
            if checkpointed:
                runtime_root.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(
                layout.assets_manifest_path if checkpointed else output / "assets.json",
                _asset_manifest_record(selected_assets),
            )
        data = DataStore(layout.checkpoint_data_root if checkpointed else layout.score_data_root)
        data.reuse_durable_closures = search.reuse_durable_closures
        if search.prediction_artifact == _FROZEN_AF3 or sample_plan.metrics:
            from .configured_frozen_af3 import CONFIGURED_FROZEN_AF3_CODECS
            from .configured_sample_confidence import CONFIGURED_SAMPLE_REFERENCE_CODECS

            for codec in (*CONFIGURED_FROZEN_AF3_CODECS, *CONFIGURED_SAMPLE_REFERENCE_CODECS):
                data.register(codec)
        runtime = Runtime(
            root=runtime_root,
            data=data,
            scientific_contract=scientific_identity,
            retention=retention_policy.mode,
        )
        runtime.data.register(_PREPARED_CHECKPOINT_CODEC)

        stage = _plain_mapping(_plain_mapping(args.stages).get("default"))
        mutator_aliases = tuple(
            str(alias) for alias in (stage.get("mutators") or ())
        )
        if not mutator_aliases:
            raise ValueError("configured refinement stage selects no mutators")
        selected_evaluators = evaluator_aliases(stage.get("evaluator"))
        # This names the existing Score-only operation, not a model/backend.
        evaluator_alias = "+".join(selected_evaluators) if selected_evaluators else "score-only"
        assemblies = tuple(str(name) for name in (stage.get("oligo") or ()))
        if not assemblies:
            raise ValueError("configured refinement stage selects no assemblies")

        prepared_checkpoint = runtime.load(
            "configured_refinement/prepare",
            _PREPARED_CHECKPOINT_CODEC,
        )
        if search.resume and prepared_checkpoint is None:
            raise ContractConflict(
                "Configured refinement resume has no prepared initial state"
            )
        if prepared_checkpoint is not None:
            if prepared_checkpoint.protocol != protocol:
                raise ContractConflict(
                    "Configured refinement scientific configuration changed on resume"
                )
            runtime._restore_rng(prepared_checkpoint.rng_before)
            prepared = pipeline_setup.prepare_pipeline_state(
                args,
                apply_initialization=False,
            )
        else:
            rng_before = runtime._capture_rng()
            prepared = pipeline_setup.prepare_pipeline_state(args)

        context = LegacyContext()
        translation = context.capture_candidate(assemblies=assemblies, data=data)
        if prepared_checkpoint is None:
            initial_candidate = translation.candidate
            rng_after = runtime._capture_rng()
            candidate_ref = data.put(initial_candidate, design_codec)
            runtime.save(
                "configured_refinement/prepare",
                _PreparedCheckpoint(
                    protocol,
                    candidate_ref,
                    rng_before,
                    rng_after,
                ),
                _PREPARED_CHECKPOINT_CODEC,
            )
        else:
            initial_candidate = data.get(
                prepared_checkpoint.candidate,
                design_codec,
            )
            if initial_candidate.system != translation.system.identity:
                raise ContractConflict(
                    "Prepared initial candidate belongs to another molecular System"
                )
            context.apply_candidate(
                initial_candidate,
                translation=translation,
                data=data,
            )
            runtime._restore_rng(prepared_checkpoint.rng_after)

        runtime_config = {
            "mutator_stack_pre_update": False,
            "state_conflict_diagnostics": getattr(
                getattr(args, "mutator", None),
                "state_conflict_diagnostics",
                None,
            ),
        }
        session_holder: dict[str, _PipelineSession] = {}
        proposal_score_evidence = {}

        def retain_producer_scores(step):
            source = runtime_config.get("producer_scores")
            if source is None or runtime_config.get("producer_scores_step") != step:
                return
            from .native_scores import snapshot_scores

            reference = snapshot_scores(
                source,
                data,
                retain_legacy_projection=retention_policy.retain_legacy_score_projection,
                retain_pair_matrices=retention_policy.retain_all_pair_matrices,
                required_pair_metrics=required_pair_metrics,
            )
            data.persist((reference,))
            runtime.save(f"configured-refinement/producer-scores/{step}", reference)
            # A duplicate proposal still owns real observations. Retain them
            # without forcing another evaluation or changing search dedup.
            proposal_score_evidence[str(step)] = {
                "schema": "astrolabe.scores.reference/v1", "store": str(data.storage_path),
                "reference": {"codec": reference.codec, "digest": reference.identity.digest},
            }
        from .mutator_state import MutatorStateJournal, STATEFUL_MUTATORS
        mutator_terms = _plain_mapping(_plain_mapping(getattr(args, "mutator", None)).get("mutator_terms"))
        stateful_aliases = tuple(
            alias for alias in mutator_aliases
            if str(_plain_mapping(mutator_terms[alias]).get("_type", "")).lower() in STATEFUL_MUTATORS
        )
        mutator_state = MutatorStateJournal(runtime, protocol, stateful_aliases)
        proposal_batch = getattr(getattr(args, "mutator", None), "proposal_batch", None)
        if proposal_batch is not None:
            from astrolabe.config.mutator_config import ProposalBatchConfig

            if ProposalBatchConfig.parse(proposal_batch).count <= 1:
                proposal_batch = None
        proposal_supplies = None
        proposal_daemons = None
        proposal_router = None
        proposal_scores_by_parent = {}
        proposal_runtime_contexts = {}
        proposal_evaluations_by_slot = {}
        if proposal_batch is not None:
            from astrolabe.mutators.proposal_batch import (
                ProposalDaemonPool, ProposalSupplyRouter, TrajectoryProposalSupply,
            )

            proposal_supplies = {}
            proposal_daemons = ProposalDaemonPool()
            proposal_router = ProposalSupplyRouter()
            resolve_runtime_context().components.proposal_supply = proposal_router
        translated_assembly_names = tuple(
            str(item.identity) for item in translation.assemblies
        )
        if translated_assembly_names != assemblies:
            raise ValueError("translated assemblies differ from selected stage assemblies")
        expected_assemblies = assemblies
        root_prediction_import = _prepare_root_prediction_import(
            args, search, selected_assets, initial_candidate, frozen_plan=frozen_plan, sample_plan=sample_plan,
        )
        root_score_only = root_prediction_import is not None and (
            search.max_evaluations == 1 or search.max_generations == 0
        )

        def score_context(step):
            name = f"configured-refinement/score-context/{step}"
            reference = runtime.load(name)
            if reference is None:
                if step != 0:
                    raise ContractConflict("Proposal has no frozen scoring context")
                reference = snapshot_score_context(runtime_config, data)
                runtime.save(name, reference)
            return reference

        def load_mutator() -> _OwnedComponent:
            overrides = {}
            if search.execution_mode == "isolated" and (
                search.model_sharing == "replicated" or root_score_only
            ):
                def deferred_factory(*_args, **_kwargs):
                    return {alias: DeferredEvaluator(alias) for alias in selected_evaluators}

                overrides["evaluator_factory"] = deferred_factory
            session = _PipelineSession(
                *pipeline_setup.load_pipeline_components(args, prepared, **overrides)
            )
            loaded_mutators = tuple(
                str(alias)
                for alias in (
                    getattr(session.stage_manager.current_setting, "mutators", None)
                    or ()
                )
            )
            if loaded_mutators != mutator_aliases:
                raise ValueError(
                    "loaded stage mutators differ from the prepared configuration"
                )
            if tuple(session.stage_manager.current_oligo or ()) != assemblies:
                raise ValueError(
                    "loaded stage assemblies differ from the prepared configuration"
                )
            if evaluator_aliases(session.stage_manager.resolve_stage_evaluator(
                session.stage_manager.execution_setting
            )) != selected_evaluators:
                raise ValueError(
                    "loaded stage evaluator differs from the prepared configuration"
                )
            mutator_state.restore(resolve_runtime_context().components.mutators)
            session_holder["session"] = session
            return _OwnedComponent(session.stage_manager.current_mutators)

        def load_evaluator() -> _OwnedComponent:
            try:
                session = session_holder["session"]
            except KeyError:
                raise RuntimeError(
                    "pipeline session must be loaded before its evaluator"
                ) from None
            return _OwnedComponent(session.stage_manager.current_evaluator)

        def propose_continuation(
            mutators: _OwnedComponent,
            parent: Candidate,
            scores: Any,
            *,
            seed: int,
            step: int,
            generation: int,
            parent_id: int,
            proposal_index: int,
            output: Path,
        ) -> NativeProposal:
            del output
            set_random_seeds(seed)
            runtime_config["proposal_seed"] = seed
            resolve_runtime_context().current_run_state.step = int(step)
            try:
                session = session_holder["session"]
            except KeyError:
                raise RuntimeError("pipeline session is not loaded") from None
            if tuple(mutators.value) != tuple(session.stage_manager.current_mutators):
                raise ValueError("mutation callback received another pipeline session")
            # Spawned Score workers do not initialize Rosetta in this process,
            # and their poses are deliberately absent from the score receipt.
            # Rebuild the parent's private selector view without rescoring.
            # skip_complex_poses suppresses eager score views, not the native
            # runtime required by a mutator's lazy pose-backed selector.
            if bool(getattr(args, "enable_pyrosetta", False)) and bool(getattr(args, "skip_complex_poses", False)):
                pipeline_outputs.init_pyrosetta_runtime(structure_files=scores.complex_paths)
            pipeline_eval._ensure_evaluation_complex_poses(
                args, scores, session.loss_computer,
            )
            mutator_state_committed = False
            try:
                # Candidate permissions and generated evidence belong to one
                # proposal, never to the next parent restored by LegacyContext.
                for name in ("proposal_supply_slot", "generated_structure_records",
                             "mutator_selector_score_contexts", "producer_scores",
                             "producer_scores_step"):
                    runtime_config.pop(name, None)
                runtime_config["producer_candidate_binding"] = (
                    translation.system, parent,
                    {variable.identity: variable.segment_name for variable in translation.variables},
                )
                if proposal_supplies is None:
                    selected = mutators.value
                    allocation = nullcontext()
                    if (alias := search.mutator_for_slot(proposal_index)) is not None:
                        from astrolabe.core.mutation_budget import current_mutation_count, proposal_allocation

                        selected = [mutators.value[mutator_aliases.index(alias)]]
                        sibling_slots = [i for i in range(search.proposals_per_parent)
                                         if search.mutator_for_slot(i) == alias]
                        runtime_config["sibling_proposal"] = {
                            "generation": generation, "parent_id": parent_id,
                            "ordinal": sibling_slots.index(proposal_index), "count": len(sibling_slots),
                        }
                        allocation = proposal_allocation(alias, current_mutation_count())
                    with allocation:
                        yield from execute_mutation_continuation(
                            MutationStepRequest(
                                selected, scores, runtime_config, int(step), cooperative=search.async_mutator,
                            )
                        )
                else:
                    from astrolabe.config.mutator_config import ProposalBatchConfig
                    from astrolabe.mutators.proposal_batch import ProposalInfeasible

                    parent_key = (generation, parent_id, parent.identity,
                                  session.stage_manager.current_stage, selected_evaluators)
                    # Keep compatible parents within this generation. A new
                    # generation/stage cannot inherit their unused draw suffix.
                    for old_key in tuple(proposal_supplies):
                        if old_key[0] != generation or old_key[3:] != parent_key[3:]:
                            proposal_supplies.pop(old_key).invalidate("branch_context_changed")
                            proposal_scores_by_parent.pop(old_key, None)
                    supply = proposal_supplies.get(parent_key)
                    if supply is None:
                        supply = TrajectoryProposalSupply(
                            daemons=proposal_daemons,
                            supply_id=f"generation-{generation:06d}-parent-{parent_id:06d}",
                        )
                        proposal_supplies[parent_key] = supply
                    # Restoring Scores for another sibling creates a new Python
                    # object/path. Retain this parent's immutable evidence view
                    # so the supply's semantic and file dependencies stay stable.
                    batch_scores = proposal_scores_by_parent.setdefault(parent_key, scores)
                    batch = ProposalBatchConfig.parse(proposal_batch)
                    draw_limit = min(
                        batch.count,
                        search.proposals_per_parent - proposal_index,
                        search.proposal_cap - step + 1,
                    )
                    if draw_limit < 1:
                        raise RuntimeError("branch policy requested a proposal beyond its configured quota")
                    with stage_span(
                        "mutator", "propose", step=int(step), alias="proposal_batch",
                    ):
                        rejection = supply.stage_next(
                            args, session.stage_manager, batch_scores, runtime_config,
                            step=int(step), accepted_revision=int(parent_id), draw_limit=draw_limit,
                        )
                    slot = runtime_config.get("proposal_supply_slot")
                    if slot is not None:
                        proposal_router.register(supply, slot["slot_id"])
                    if supply.last_refilled:
                        mutator_state.commit(resolve_runtime_context().components.mutators, step=int(step))
                        mutator_state_committed = True
                    if isinstance(rejection, ProposalInfeasible):
                        raise rejection
                    resolve_runtime_context().design_state.segment_manager.apply_mutations()
                    runtime_config.pop("producer_candidate_binding", None)
                    retain_producer_scores(int(step))
                    proposal_runtime_contexts[int(step)] = copy.deepcopy(runtime_config)
                    if search.execution_mode == "isolated":
                        runtime.save(
                            f"configured-refinement/score-context/{step}",
                            snapshot_score_context(runtime_config, data),
                        )
                    child = context.capture_candidate(
                        assemblies=assemblies,
                        state=translation.state,
                        data=data,
                    ).candidate
                    return NativeProposal(child, _candidate_label(child))
            except BaseException as error:
                if not mutator_state_committed:
                    try:
                        mutator_state.commit(resolve_runtime_context().components.mutators, step=int(step))
                    except BaseException as state_error:
                        error.outcome_unknown = True
                        error.scientific_state_error = state_error
                        error.add_note(f"Mutator state publication also failed: {state_error}")
                raise
            else:
                # Consumption belongs to the proposal call, including a
                # rejected proposal; mutation acceptance must not rewind it.
                mutator_state.commit(resolve_runtime_context().components.mutators, step=int(step))
            # Mutators queue whole-step changes.  Apply them before translating
            # the child Candidate; pre-update stacks remain explicitly rejected.
            resolve_runtime_context().design_state.segment_manager.apply_mutations()
            runtime_config.pop("producer_candidate_binding", None)
            retain_producer_scores(int(step))
            proposal_runtime_contexts[int(step)] = copy.deepcopy(runtime_config)
            if search.execution_mode == "isolated":
                runtime.save(
                    f"configured-refinement/score-context/{step}",
                    snapshot_score_context(runtime_config, data),
                )
            child = context.capture_candidate(
                assemblies=assemblies,
                state=translation.state,
                data=data,
            ).candidate
            return NativeProposal(child, _candidate_label(child))

        def propose(*args, **kwargs):
            from .continuation import complete
            return complete(propose_continuation(*args, **kwargs))

        if search.async_mutator:
            propose.continuation = propose_continuation

        def confidence_request_id(proposal_id, candidate):
            if search.prediction_artifact == _FROZEN_AF3:
                label = "configured-frozen-af3"
            elif sample_plan.metrics:
                label = "configured-sample-confidence"
            else:
                return None
            return key_for((label, protocol, proposal_id, candidate.identity)).digest

        def evaluate(
            evaluator: _OwnedComponent,
            candidate: Candidate,
            *,
            seed: int,
            step: int,
            assemblies: tuple[str, ...],
            output: Path,
            proposal_id: int,
        ) -> Any:
            if seed != repeat.seed:
                raise ValueError("native prediction seed differs from the repeat seed")
            if tuple(assemblies) != expected_assemblies:
                raise ValueError("native prediction assemblies changed during the run")
            if search.prediction_rng == "fixed_request":
                set_random_seeds(seed)
            resolve_runtime_context().current_run_state.step = int(step)
            try:
                session = session_holder["session"]
            except KeyError:
                raise RuntimeError("pipeline session is not loaded") from None
            if evaluator.value is not session.stage_manager.current_evaluator:
                raise ValueError("evaluation callback received another pipeline session")
            evaluation_runtime = proposal_runtime_contexts.get(int(step), runtime_config)
            slot = evaluation_runtime.get("proposal_supply_slot")
            if proposal_router is not None and slot is not None:
                supply = proposal_router.owner_for(slot["slot_id"])
                work_items = pipeline_eval._build_evaluation_work_items(
                    args, evaluator.value, evaluation_runtime, int(step), list(assemblies),
                    session.loss_computer,
                )
                supply.bind_evaluator_input(
                    slot["slot_id"],
                    input_identity=pipeline_logging._proposal_work_item_identity(work_items),
                    input_identities=pipeline_logging._proposal_work_item_identities(work_items),
                    stage=session.stage_manager.current_stage,
                    evaluator=session.stage_manager.execution_setting.evaluator,
                    step=int(step),
                )
                proposal_evaluations_by_slot[slot["slot_id"]] = int(proposal_id)
            with stage_span(
                "controller", "step", step=int(step), alias="configured_refinement",
            ):
                return pipeline_eval.perform_evaluation(
                    args,
                    evaluator.value,
                    evaluation_runtime,
                    int(step),
                    list(assemblies),
                    loss_computer=session.loss_computer,
                    **_prediction_capture(
                        search.prediction_artifact,
                        data,
                        (
                            layout.dedup_structures_root
                            if not retention_policy.keep_ephemeral_inputs
                            else output / "frozen-af3"
                        ),
                        confidence_request_id(proposal_id, candidate),
                        frozen_plan,
                        sample_plan,
                        deduplicate_structures=not retention_policy.keep_ephemeral_inputs,
                        sync_files=retention_policy.sync_worker_sidecars,
                    ),
                )

        def measure(
            candidate: Candidate,
            scores: Any,
            job: Any,
        ) -> NativeMeasurement:
            try:
                session = session_holder["session"]
            except KeyError:
                raise RuntimeError("pipeline session is not loaded") from None
            active_assemblies = tuple(session.stage_manager.current_oligo or ())
            if active_assemblies != assemblies:
                raise ValueError("measurement callback stage assemblies changed")
            request_id = confidence_request_id(job.id, candidate)
            # Evaluation IDs are allocated only after deduplication. The
            # proposal keeps its original step even when prior siblings were
            # duplicates or rejected, as does its frozen scoring context.
            proposal_step = 0 if job.proposal is None else job.proposal.id
            measurement_runtime = proposal_runtime_contexts.get(int(proposal_step), runtime_config)
            return measure_configured_scores(
                session.loss_computer, scores, measurement_runtime, active_assemblies, data=data,
                frozen_request_id=request_id if search.prediction_artifact == _FROZEN_AF3 else None,
                sample_plan=sample_plan, sample_request_id=request_id,
                candidate_id=candidate.identity.digest, system_id=candidate.system.digest,
                request_id=job.identity,
                comparison_context=protocol.digest, producer=evaluator_alias,
                deliver_to=None if checkpointed else layout.dedup_structures_root,
            )

        def member_sequences(member):
            # Configured labels are assignment digests, not residue strings.
            candidate = data.get(member.value).candidate
            return {
                item.variable: item.value.tokens for item in candidate.assignments
                if isinstance(item.value, SequenceEntity)
            }

        selection_options = {"selection_rule": search.selection_rule}
        if search.beam is not None:
            selection_options = asdict(search.beam)
            selection_options.update(
                member_sequences=member_sequences,
                member_sequences_identity="candidate-sequence-variables/v1",
            )
        policy = BranchingPolicy(
            algorithm=search.algorithm.value,
            width=search.width,
            proposals_per_parent=search.proposals_per_parent,
            max_evaluations=search.max_evaluations,
            proposal_cap=search.proposal_cap,
            seed=repeat.seed,
            evaluation_seed=repeat.seed,
            proposal_seed=_generic_proposal_seed,
            proposal_seed_identity=(
                "astrolabe.configured-refinement.proposal-seed/v1"
            ),
            quota_mode="attempts",
            expansion="round_robin",
            proposal_batch_size=search.proposal_batch_size,
            evaluation_width=search.evaluation_width,
            score_queue_size=search.score_queue_size,
            pipeline=search.execution_mode == "isolated",
            immediate_evaluation=(
                search.execution_mode == "serial"
                and search.proposal_batch_size == 1
            ),
            # Attempts, including duplicates, consume the proposal budget.
            # Exhausting that budget is a normal stop with a final beam.
            max_generations=search.max_generations,
            cap_error=False,
            inverse_temperature=search.inverse_temperature,
            resampling=search.resampling,
            **selection_options,
            exploration_constant=search.exploration_constant,
        )

        journal_path = output / "01_evaluations.jsonl"
        if search.resume and not journal_path.is_file():
            raise FileNotFoundError(journal_path)
        prior_events = ()
        if search.resume:
            prior_events = tuple(
                json.loads(line)["event"]
                for line in journal_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        with journal_path.open(
            "a" if search.resume else "x",
            encoding="utf-8",
        ) as journal:
            def event(kind: str, fields: Mapping[str, Any] | None = None) -> None:
                if fields and kind.startswith("proposal_") and "proposal_index" in fields:
                    alias = search.mutator_for_slot(fields["proposal_index"])
                    if alias is not None:
                        fields = {**fields, "mutator_alias": alias}
                with stage_span(
                    "controller", "checkpoint", alias="evaluation_journal",
                ):
                    journal.write(
                        json.dumps(
                            {"event": kind, **dict(fields or {})},
                            sort_keys=True,
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    journal.flush()

            try:
                if not search.resume:
                    started = {
                            "algorithm": search.algorithm.value,
                            "seed": repeat.seed,
                            "width": search.width,
                            "proposals_per_parent": search.proposals_per_parent,
                            "max_evaluations": search.max_evaluations,
                            "max_generations": search.max_generations,
                            "proposal_cap": search.proposal_cap,
                            "assemblies": assemblies,
                            "proposal_batch_size": search.proposal_batch_size,
                            "execution": {
                                "mode": search.execution_mode,
                                "workers": search.workers,
                                "score_workers": search.score_workers,
                                **({"score_startup_timeout_s": search.score_startup_timeout_s}
                                   if search.score_startup_timeout_s is not None else {}),
                                **({"retention": search.retention}
                                   if search.retention is not None else {}),
                                "in_flight": search.evaluation_width,
                                "reuse_durable_closures": search.reuse_durable_closures,
                                "async_mutator": search.async_mutator,
                                "score_queue_size": search.score_queue_size,
                                "model_sharing": search.model_sharing,
                                "prediction_rng": (
                                    "fixed-request-seed/v1"
                                    if search.prediction_rng == "fixed_request"
                                    else "legacy-continuation"
                                ),
                            },
                            "effective_retention": effective_retention,
                        }
                    if search.inverse_temperature is not None:
                        started["inverse_temperature"] = search.inverse_temperature
                        started["resampling"] = search.resampling
                    if search.beam is not None:
                        started.update(asdict(search.beam))
                    elif search.selection_rule is not None:
                        started["selection_rule"] = search.selection_rule
                        started["exploration_constant"] = search.exploration_constant
                    event(
                        "search_started",
                        started,
                    )
                if search.prediction_artifact == _FROZEN_AF3 and root_prediction_import is None:
                    from .configured_frozen_af3 import validate_frozen_af3_inputs
                    from .control_journal import _CHECKPOINT

                    # Once control has admitted work, recovery owns its outcome.
                    if not search.resume or runtime.load("control/state", _CHECKPOINT) is None:
                        required, contacts, regions, mixed, summaries = frozen_plan
                        inputs = construct_standard_input(list(assemblies), args.seed)
                        validate_frozen_af3_inputs(
                            inputs, required_queries=required, contact_plan=contacts,
                            region_plan=regions, mixed_plan=mixed, summary_plan=summaries,
                        )
                spec = NativeRefinementSpec(
                    output=output,
                    seed=repeat.seed,
                    width=search.width,
                    proposals_per_parent=search.proposals_per_parent,
                    max_evaluations=search.max_evaluations,
                    evaluator_alias=evaluator_alias,
                    mutator_alias=("cycle:" + ",".join(search.proposal_mutator_cycle) if search.proposal_mutator_cycle
                                   else "stack:" + ",".join(mutator_aliases)),
                    assemblies=assemblies,
                    initial_candidate=initial_candidate,
                    context=context,
                    translation=translation,
                    data=data,
                    load_mutator=load_mutator,
                    load_evaluator=load_evaluator,
                    propose=propose,
                    evaluate=evaluate,
                    measure=measure,
                    label=_candidate_label,
                    proposal_seed=_generic_proposal_seed,
                    on_event=event,
                    retention_policy=retention_policy,
                    required_pair_metrics=required_pair_metrics,
                )
                worker_output = layout.worker_root
                if search.execution_mode == "isolated":
                    if not checkpointed:
                        import tempfile
                        worker_output = Path(tempfile.mkdtemp(prefix=".worker-exchange-", dir=output))
                    result = run_parallel_native_refinement(
                        spec, policy=policy, protocol=protocol, runtime=runtime,
                        config_yaml=_worker_config_yaml(run_cfg),
                        workers=search.workers,
                        score_workers=search.score_workers,
                        score_startup_timeout_s=search.score_startup_timeout_s,
                        worker_output=worker_output,
                        model_sharing=search.model_sharing,
                        score_queue_size=search.score_queue_size,
                        prediction_width=search.evaluation_width,
                        async_mutator=search.async_mutator,
                        loss_order=lambda: tuple(session_holder["session"].loss_computer.loss_specs),
                        score_context=score_context,
                        root_prediction_import=root_prediction_import,
                        root_score_only=root_score_only,
                        retention_policy=retention_policy,
                        required_pair_metrics=required_pair_metrics,
                    )
                else:
                    result = run_native_refinement(
                        spec, policy=policy, protocol=protocol, runtime=runtime,
                    )
                if not result.selected:
                    raise RuntimeError("configured refinement selected no candidate")

                selected_ids = {member.id for member in result.selected}
                if proposal_router is not None:
                    for slot_id, evaluation_id in proposal_evaluations_by_slot.items():
                        proposal_router.owner_for(slot_id).consume_current(
                            slot_id, step=evaluation_id, accepted=evaluation_id in selected_ids,
                            assessment_id=evaluation_id,
                        )
                def score_evidence(record):
                    # The native owner snapshots Scores after process-local Pose
                    # cleanup. Expose that committed reference, never snapshot
                    # the live measurement view here or inside compute_loss.
                    return {
                        "schema": "astrolabe.scores.reference/v1", "store": str(data.storage_path),
                        "reference": {"codec": record.scores.codec,
                                      "digest": record.scores.identity.digest},
                        "candidate_id": record.candidate.identity.digest,
                        "system_id": record.candidate.system.digest,
                    }

                evaluations = []
                for evaluation_id, member in result.member_items():
                    metrics = result.metrics(member)
                    evaluations.append(
                        {
                            "evaluation_id": evaluation_id,
                            "generation": member.generation,
                            "parent_id": member.parent_id,
                            "score": member.score,
                            "candidate_identity": member.candidate.identity.digest,
                            "system_identity": member.candidate.system.digest,
                            "structure_paths": metrics["structure_paths"],
                            "loss": metrics["loss"],
                            "score_evidence": score_evidence(member),
                            "selected": evaluation_id in selected_ids,
                        }
                    )
                state = result.state
                for step in range(1, result.proposals + 1):
                    reference = runtime.load(f"configured-refinement/producer-scores/{step}")
                    if reference is not None:
                        proposal_score_evidence[str(step)] = {
                            "schema": "astrolabe.scores.reference/v1", "store": str(data.storage_path),
                            "reference": {"codec": reference.codec, "digest": reference.identity.digest},
                        }
                beam = []
                for member, record in zip(
                    result.selected,
                    result.members(),
                    strict=True,
                ):
                    metrics = result.metrics(record)
                    beam.append(
                        {
                            "evaluation_id": member.id,
                            "score": member.score,
                            "candidate": _candidate_state(record.candidate),
                            "structure_paths": metrics["structure_paths"],
                            "loss": metrics["loss"],
                            "score_evidence": score_evidence(record),
                        }
                    )
                summary = {
                    "out_dir": str(output),
                    "routing": {"algorithm": search.algorithm.value},
                    "seed": repeat.seed,
                    "repeats": 1,
                    "search": {
                        "algorithm": search.algorithm.value,
                        "width": search.width,
                        "proposals_per_parent": search.proposals_per_parent,
                        "max_evaluations": search.max_evaluations,
                        "max_generations": search.max_generations,
                        "proposal_cap": search.proposal_cap,
                        "proposal_batch_size": search.proposal_batch_size,
                        "execution": {
                            "mode": search.execution_mode,
                            "workers": search.workers,
                            "score_workers": search.score_workers,
                            **({"score_startup_timeout_s": search.score_startup_timeout_s}
                               if search.score_startup_timeout_s is not None else {}),
                            **({"retention": search.retention}
                               if search.retention is not None else {}),
                            "in_flight": search.evaluation_width,
                            "reuse_durable_closures": search.reuse_durable_closures,
                            "async_mutator": search.async_mutator,
                            "score_queue_size": search.score_queue_size,
                            "prediction_rng": search.prediction_rng,
                            "model_sharing": search.model_sharing,
                        },
                        "evaluations": result.evaluations,
                        "proposals": result.proposals,
                        "duplicates": int(getattr(state, "duplicates", 0)),
                        "stop_reason": getattr(state, "stop_reason", None),
                        "budget_complete": result.evaluations >= search.max_evaluations,
                    },
                    "effective_retention": effective_retention,
                    "components": {
                        "mutators": list(mutator_aliases),
                        "evaluator": evaluator_alias,
                        "load_order": ["mutator", "evaluator"],
                    },
                    "evaluations": evaluations,
                    "proposal_score_evidence": proposal_score_evidence,
                }
                if search.algorithm == SearchAlgorithm.BEAM:
                    summary["beam"] = beam
                    summary["search"].update(asdict(search.beam))
                    summary.update(beam_report(
                        state, candidate_state=lambda item: _candidate_state(data.get(item.value).candidate),
                    ))
                    summary_path = "03_final_beam.json"
                elif search.algorithm == SearchAlgorithm.FEYNMAN_KAC:
                    population = state.feynman_kac
                    summary["feynman_kac"] = {
                        "inverse_temperature": search.inverse_temperature,
                        "resampling": search.resampling,
                        "particles": [
                            {
                                "particle_id": item.id,
                                "member_id": item.member_id,
                                "score": next(record.score for record in state.records if record.id == item.member_id),
                                "weight": item.weight,
                                "ancestor_id": item.ancestor_id,
                            }
                            for item in population.particles
                        ],
                        "weighted_particles": [
                            {
                                "particle_id": item.id,
                                "member_id": item.member_id,
                                "weight": item.weight,
                                "ancestor_id": item.ancestor_id,
                            }
                            for item in population.weighted_particles
                        ],
                        "resampling_ancestry": list(population.resampling_ancestry),
                    }
                    summary["selected"] = beam
                    summary_path = "03_final_feynman_kac.json"
                else:
                    tree = state.mcts
                    summary["mcts"] = {
                        "selection_rule": search.selection_rule,
                        "exploration_constant": search.exploration_constant,
                        "nodes": [
                            {
                                "member_id": node.member_id,
                                "parent_id": node.parent_id,
                                "children": list(node.children),
                                "visits": node.visits,
                                "value_sum": node.value_sum,
                                "mean_value": (
                                    node.value_sum / node.visits if node.visits else None
                                ),
                                "expansion_attempts": node.expansion_attempts,
                            }
                            for node in tree.nodes
                        ],
                    }
                    summary["selected"] = beam
                    summary_path = "03_final_mcts.json"
                if search.algorithm != SearchAlgorithm.BEAM:
                    summary["search"].update({
                        "inverse_temperature": search.inverse_temperature,
                        "resampling": search.resampling,
                        "selection_rule": search.selection_rule,
                        "exploration_constant": search.exploration_constant,
                    })
                summary["raw_evidence_retention"], raw_retention = configured_sample_retention_output(
                    result, execution_mode=search.execution_mode, sample_plan=sample_plan, data=data,
                    comparison_context=protocol.digest, producer=evaluator_alias,
                    raw_dir=getattr(args, "raw_model_results_dir", None),
                )
                _write_json(output / summary_path, summary)
                # Synchronous archival barrier before the completion marker so
                # a background write failure takes the search_failed path.
                flush_default_writer()
                if "search_completed" not in prior_events:
                    event(
                        "search_completed",
                        {
                            "evaluations": result.evaluations,
                            "proposals": result.proposals,
                            "duplicates": summary["search"]["duplicates"],
                        },
                    )
                if retention_policy.compact_on_finish:
                    # The controller has no durable journal in normal mode.
                    # The shared store also transported isolated-worker inputs;
                    # retain only the evidence advertised by the public result.
                    retained = [member.scores for _, member in result.member_items()]
                    retained.extend(
                        runtime.load(f"configured-refinement/producer-scores/{step}")
                        for step in proposal_score_evidence
                    )
                    if raw_retention is not None:
                        retained.extend(raw_retention.references)
                    data.persist(tuple(retained))
                    data.compact(tuple(retained))
                    _cleanup_ephemeral_native_scratch(layout)
                    if search.execution_mode == "isolated":
                        shutil.rmtree(worker_output)
            except BaseException as error:
                event("search_failed", {"error": repr(error)})
                raise

        # Never advertise completion (or allow raw cleanup to delete evidence)
        # until pending archival writes have been flushed successfully.
        flush_default_writer()
        succeeded = True
        if not completed_existing:
            pipeline_driver._finish_run_provenance(args, "completed")
        return summary
    except BaseException as error:
        if not completed_existing:
            pipeline_driver._finish_run_provenance(args, "failed", error=error)
        raise
    finally:
        try:
            proposal_router = locals().get("proposal_router")
            if proposal_router is not None:
                proposal_router.invalidate("configured_search_ended")
        finally:
            try:
                pipeline_setup._shutdown_pipeline_resources()
            finally:
                try:
                    pipeline_logging._cleanup_auto_managed_raw_dir(
                        args=args,
                        succeeded=succeeded,
                        raw_retention=raw_retention,
                    )
                finally:
                    try:
                        if runtime is not None:
                            runtime.close()
                    finally:
                        try:
                            # Surface a background archival write failure
                            # synchronously, but never mask an exception that is
                            # already unwinding (for example KeyboardInterrupt).
                            from .native_flow import _flush_exit_barrier
                            _flush_exit_barrier()
                        finally:
                            reset_runtime_context()


__all__ = ["run_configured_refinement"]
