"""Spawn-pool entry points for prediction and whole-candidate CPU Score.

The parent owns proposals, member commits and search state. Each spawned process
owns one evaluator session and inherits the parent's GPU broker environment.
An issued request without a complete receipt is never automatically replayed.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import hashlib
import fcntl
import json
import logging
from multiprocessing.util import Finalize
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any

from astrolabe.profiling import profiled
from astrolabe.utils.atomic_io import publish_bytes_exclusive

from .legacy import LegacyContext
from .native_refinement import REFINEMENT_REFERENCE_CODECS, ScoreReceipt, _SCORE_RECEIPT_CODEC
from .native_scores import NATIVE_SCORES_ENVELOPE_CODEC, _write_exact, restore_scores, snapshot_scores
from .reference_codecs import LEGACY_REFERENCE_CODECS
from .retention import PersistenceLayout
from .runtime import ContractConflict, OutcomeUnknown
from .store import ArrayCodec, DataStore, JSONCodec, design_codec
from .types import Blob, Candidate, Key


_SCHEMA = "astrolabe.refinement-worker.receipt/v1"
_WORKER: _Worker | None = None
_RESULT_KEYS = {
    "raw_scores", "worker_pid", "constructor_count", "timing", "request", "schema",
    "prediction_wall_s", "job_raw_dir", "sidecars",
    "prediction_after_rng",
    "score_receipt", "score_worker_pid", "score_sidecars", "score_raw_dir",
    "root_prediction_import",
}


def _worker_codecs():
    from .configured_frozen_af3 import CONFIGURED_FROZEN_AF3_CODECS
    from .configured_sample_confidence import CONFIGURED_SAMPLE_RAW_CODECS

    return {codec.identity: codec for codec in (
        *REFINEMENT_REFERENCE_CODECS, *LEGACY_REFERENCE_CODECS,
        *CONFIGURED_FROZEN_AF3_CODECS, *CONFIGURED_SAMPLE_RAW_CODECS,
        design_codec, ArrayCodec(), JSONCodec(), _SCORE_RECEIPT_CODEC,
    )}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _blob(record: dict[str, Any]) -> Blob:
    if not isinstance(record, dict) or set(record) != {"identity", "codec"}:
        raise ValueError("expected a dataclasses.asdict Blob")
    identity = record["identity"]
    if not isinstance(identity, dict) or set(identity) != {"digest"}:
        raise ValueError("expected a dataclasses.asdict Key")
    if not isinstance(identity["digest"], str) or not isinstance(record["codec"], str):
        raise ValueError("Blob digest and codec must be strings")
    return Blob(Key(identity["digest"]), record["codec"])


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _complete(path: Path, receipt: dict[str, Any]) -> None:
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".receipt-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(_json(receipt))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_dir(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _sidecars(root: Path, *, sync: bool = False) -> list[dict[str, Any]]:
    manifest = []
    directories = {root}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ContractConflict(f"Prediction sidecar must be a private regular file: {path}")
        if not stat.S_ISREG(path.lstat().st_mode):
            continue
        digest, size = hashlib.sha256(), 0
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
            if sync:
                os.fsync(handle.fileno())
        manifest.append({"path": str(path), "sha256": digest.hexdigest(), "size_bytes": size})
        directories.update(path.parents)
    if sync:
        for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
            if directory == root or root in directory.parents:
                _fsync_dir(directory)
    return manifest


def _prediction_capture(
    mode, data, directory, request_id, frozen_plan, sample_plan, *,
    deduplicate_structures: bool = False, sync_files: bool = True,
):
    """Bind worker materialization options at the existing capture boundary."""
    from .configured_refinement import _prediction_capture as configured_capture

    return configured_capture(
        mode, data, directory, request_id, frozen_plan, sample_plan,
        deduplicate_structures=deduplicate_structures, sync_files=sync_files,
    )


def _private_score_paths(value, raw_root, score_root):
    """Rebind sidecar references while retaining their native container types."""
    from dataclasses import fields, replace
    from astrolabe.evaluators.scores import ScoreArtifact, ScoreArtifacts, ScoreObservation, ScoreScope, Scores

    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.is_absolute() and path.is_relative_to(raw_root):
            target = score_root / path.relative_to(raw_root)
            return str(target) if isinstance(value, str) else target
        return value
    if isinstance(value, dict):
        return {key: _private_score_paths(item, raw_root, score_root) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_private_score_paths(item, raw_root, score_root) for item in value)
    if isinstance(value, (ScoreArtifact, ScoreArtifacts, ScoreObservation, ScoreScope)):
        return replace(value, **{member.name: _private_score_paths(getattr(value, member.name), raw_root, score_root)
                                 for member in fields(value)})
    if isinstance(value, Scores):
        for name, item in vars(value).items():
            setattr(value, name, _private_score_paths(item, raw_root, score_root))
    return value


def _require_root(task):
    if any(task.get(name) != value for name, value in (
        ("kind", "evaluate"), ("id", 0), ("generation", 0),
        ("parent_id", None), ("step", 0),
    )):
        raise ContractConflict("raw prediction import is restricted to evaluate root0")


def validate_root_import_proof(root, task, receipt):
    """Check the copied source receipt before consuming an imported Raw or Score."""
    if "root_prediction_import" not in receipt:
        return None
    try:
        _require_root(task)
        bridge = receipt["root_prediction_import"]
        digest = bridge["source_sha256"]
        if (bridge["schema"] != "astrolabe.root-prediction-import/v1"
                or bridge["inference_count"] != 0
                or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise ValueError("invalid import metadata")
        proof = root / "imports" / (digest + ".json")
        if bridge["source_proof"] != str(proof):
            raise ValueError(f"expected copied receipt at {proof}")
        original = proof.read_bytes()
        if hashlib.sha256(original).hexdigest() != digest:
            raise ValueError(f"copied receipt contents changed at {proof}")
        prior = json.loads(original)
        _require_root(prior["request"])
        if any(prior[name] != receipt[name] for name in (
            "raw_scores", "prediction_after_rng", "worker_pid",
            "constructor_count", "prediction_wall_s", "timing",
            "candidate_blob", "candidate_identity", "system_identity", "seed", "sequence",
        )):
            raise ValueError(f"copied receipt differs from the imported result at {proof}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ContractConflict(f"root prediction import source proof invalid: {error}") from error
    return prior


def read_root_prediction(path):
    """Read original completed raw evidence with the native worker validator.

    No worker construction, model access, journal recovery or source writes.
    The returned store is deliberately fresh so cached bytes cannot mask damage.
    """
    path = Path(path).expanduser().resolve(strict=True)
    reader = _Worker.__new__(_Worker)
    reader.root = path.parent.parent
    layout = PersistenceLayout.for_output(reader.root.parent)
    if path.parent.name != "receipts" or reader.root != layout.worker_root:
        raise ContractConflict("expected an original prediction-workers receipt")
    original = path.read_bytes()
    task = json.loads(original)["request"]
    _require_root(task)
    if path.name != task["_request_hash"] + ".json":
        raise ContractConflict("expected a completed raw receipt, not an issued/Score receipt")
    reader.data = DataStore(layout.checkpoint_data_root)
    reader.codecs = _worker_codecs()
    for codec in reader.codecs.values():
        reader.data.register(codec)
    receipt = reader._read(path, task)
    if "score_receipt" in receipt or "root_prediction_import" in receipt:
        raise ContractConflict("only original raw-only prediction receipts can be imported")
    if path.read_bytes() != original:
        raise ContractConflict("source receipt changed during validation")
    candidate = reader.data.get(_blob(task["candidate_blob"]), design_codec)
    if (not isinstance(candidate, Candidate)
            or candidate.identity.digest != task["candidate_identity"]
            or candidate.system.digest != task["system_identity"]):
        raise ContractConflict("source root Candidate/System proof differs from its request")
    return receipt, reader.data, original


def import_root_prediction(path, *, source_sha256, task, data, output_root):
    """Publish a new raw receipt, preserving original blobs and provenance."""
    _require_root(task)
    receipt, source, original = read_root_prediction(path)
    if hashlib.sha256(original).hexdigest() != source_sha256:
        raise ContractConflict("source root receipt changed after preflight")
    for name in ("candidate_blob", "candidate_identity", "system_identity", "seed", "sequence"):
        if task[name] != receipt[name]:
            raise ContractConflict(f"root prediction import changed {name}")
    root = Path(output_root)
    complete = root / "receipts" / (task["_request_hash"] + ".json")
    issued = complete.with_suffix(".issued.json")
    if complete.exists() or issued.exists():
        raise ContractConflict("root prediction import requires an unissued fresh request")
    # Copy only the reachable immutable raw/RNG closure, not a checkpoint tree.
    references = tuple(_blob(receipt[name]) for name in ("raw_scores", "prediction_after_rng"))
    data.import_references(source, references)
    data.persist(references)
    raw = root / "requests" / task["_request_hash"] / "raw_model_results"
    shutil.copytree(receipt["job_raw_dir"], raw)
    sidecars = _sidecars(raw, sync=True)
    old_root = Path(receipt["job_raw_dir"])
    expected = [{**item, "path": str(raw / Path(item["path"]).relative_to(old_root))}
                for item in receipt["sidecars"]]
    if sidecars != expected:
        raise ContractConflict("imported sidecars differ from original completed evidence")
    proof = root / "imports" / (source_sha256 + ".json")
    proof.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes_exclusive(
        proof,
        original,
        allow_identical=True,
        mode=0o600,
        sync=True,
        sync_parent=False,
        conflict_message=f"restore destination already contains different data: {proof}",
    )
    imported = {
        **receipt, **task, "request": task, "job_raw_dir": str(raw), "sidecars": sidecars,
        "root_prediction_import": {
            "schema": "astrolabe.root-prediction-import/v1", "inference_count": 0,
            "source_receipt": str(Path(path).resolve()), "source_sha256": source_sha256,
            "source_proof": str(proof),
        },
    }
    complete.parent.mkdir(parents=True, exist_ok=True)
    _complete(complete, imported)
    return imported


def delivered_root_raw_receipt_blobs(worker_root: Path | str) -> tuple[Blob, ...]:
    """Collect DataStore roots referenced by delivered root raw worker receipts.

    Preserves the Candidate, raw_scores, and prediction_after_rng closures so
    ``root_prediction_receipt`` reuse remains valid after default compaction.
    Fails closed when any candidate receipt file cannot be read, parsed, or
    resolved to its required root references so compaction cannot prune live
    evidence under a transient read or malformed receipt error.
    """
    worker_root = Path(worker_root)
    if worker_root.is_symlink():
        raise ContractConflict(f"symlink worker root before compaction: {worker_root}")
    receipts_dir = worker_root / "receipts"
    try:
        receipt_mode = receipts_dir.lstat().st_mode
    except FileNotFoundError:
        return ()
    if not stat.S_ISDIR(receipt_mode):
        raise ContractConflict(
            f"worker receipts path is not a directory before compaction: {receipts_dir}"
        )
    blobs: list[Blob] = []
    for path in sorted(receipts_dir.iterdir()):
        if path.name.startswith(".") or path.suffix != ".json":
            continue
        if path.name.endswith((".issued.json", ".score.json", ".score.lock")):
            continue
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ContractConflict(
                f"cannot inspect candidate root raw receipt before compaction: {path}"
            )
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ContractConflict(
                f"cannot read candidate root raw receipt {path} before compaction: {error}"
            ) from error
        if not isinstance(receipt, dict) or receipt.get("schema") != _SCHEMA:
            raise ContractConflict(
                f"malformed or unsupported candidate root raw receipt before compaction: {path}"
            )
        if "score_receipt" in receipt or "root_prediction_import" in receipt:
            continue
        task = receipt.get("request")
        identity_fields = ("kind", "id", "generation", "parent_id", "step", "_request_hash")
        if not isinstance(task, dict) or not all(name in task for name in identity_fields):
            raise ContractConflict(
                f"candidate root raw receipt {path} is missing its request payload"
            )
        if any(key in receipt and receipt[key] != task[key] for key in identity_fields):
            raise ContractConflict(f"worker receipt and request disagree before compaction: {path}")
        if path.name != f"{task.get('_request_hash')}.json":
            raise ContractConflict(
                f"root raw receipt {path} filename does not match request hash {task.get('_request_hash')!r}"
            )
        if task["id"] != 0:
            continue  # Only a delivered root0 can authorize a later import.
        _require_root(task)
        for field_name, field_value, codec in (
            ("request.candidate_blob", task.get("candidate_blob"), design_codec),
            ("raw_scores", receipt.get("raw_scores"), NATIVE_SCORES_ENVELOPE_CODEC),
            ("prediction_after_rng", receipt.get("prediction_after_rng"), design_codec),
        ):
            if not isinstance(field_value, dict):
                raise ContractConflict(
                    f"root raw receipt {path} is missing required reference {field_name}"
                )
            try:
                reference = _blob(field_value)
                if reference.codec != codec.identity or not re.fullmatch(r"[a-f0-9]{64}", reference.identity.digest):
                    raise ValueError("invalid content address or codec")
                blobs.append(reference)
            except (KeyError, TypeError, ValueError) as error:
                raise ContractConflict(
                    f"root raw receipt {path} has invalid reference {field_name}: {error}"
                ) from error
    return tuple(dict.fromkeys(blobs))


class _Worker:
    @profiled("refinement.worker_init")
    def __init__(self, config_yaml, data_root, assemblies, state, output_root,
                 role="combined", *, sync_sidecars: bool = True,
                 deduplicate_structures: bool = False, structure_store: Path | None = None,
                 retain_legacy_projection: bool = True, retain_pair_matrices: bool = True,
                 required_pair_metrics: tuple[str, ...] = ()):
        from omegaconf import OmegaConf, open_dict
        from astrolabe.cli.argparser import parse_arguments
        from astrolabe.core.runtime_context import reset_runtime_context, resolve_runtime_context
        from astrolabe.evaluators import utils as evaluator_utils
        from astrolabe.runtime import (
            pipeline_init,
            pipeline_outputs,
            pipeline_setup,
        )

        started = time.perf_counter()
        started_unix = time.time()
        self.pid = os.getpid()
        if role not in {"combined", "prediction", "score"}:
            raise ValueError(f"unknown refinement worker role: {role}")
        self.role = role
        self.sync_sidecars = sync_sidecars
        self.deduplicate_structures = deduplicate_structures
        self.structure_store = None if structure_store is None else Path(structure_store).expanduser().resolve()
        self.snapshot_options = {
            "retain_legacy_projection": retain_legacy_projection,
            "retain_pair_matrices": retain_pair_matrices,
            "required_pair_metrics": tuple(required_pair_metrics),
        }
        self.lock = threading.Lock()
        self.closed = False
        self._cleanup_requested = False
        from astrolabe.runtime.runtime_support import ResourceOwner
        self._cleanup = ResourceOwner()
        self.evaluators = {}
        self.constructor_count = 0
        self.finalizer = Finalize(self, self.shutdown, exitpriority=10)
        atexit.register(self.shutdown)
        self.root = Path(output_root).expanduser().resolve()
        self.receipts = self.root / "receipts"
        self.receipts.mkdir(parents=True, exist_ok=True)
        self.assemblies = tuple(assemblies)
        self.data = DataStore(Path(data_root))
        self.codecs = _worker_codecs()
        for codec in self.codecs.values():
            self.data.register(codec)
        reset_runtime_context()
        self.session_root = self.root / "workers" / str(self.pid)
        self.session_root.mkdir(parents=True, exist_ok=True)
        cfg = OmegaConf.create(config_yaml)
        cfg._set_flag("allow_objects", True)
        self.prediction_artifact = OmegaConf.select(cfg, "search.prediction_artifact")
        from .configured_refinement import (
            _DEFAULT_REUSE_DURABLE_CLOSURES,
            _validate_configured_losses,
        )

        self.frozen_plan, self.sample_plan = _validate_configured_losses(cfg)
        self.data.reuse_durable_closures = bool(
            OmegaConf.select(
                cfg, "search.execution.reuse_durable_closures",
                default=_DEFAULT_REUSE_DURABLE_CLOSURES,
            )
        )
        with open_dict(cfg):
            cfg.out_dir = self.session_root
            cfg.raw_model_results_dir = self.session_root / "raw_model_results"
        try:
            self.args = parse_arguments(
                cfg, existing_run_dir=self.session_root, persist_config=False
            )
            try:
                prepared = pipeline_setup.prepare_pipeline_state(self.args, apply_initialization=False)
            finally:
                self.pipeline_owner = resolve_runtime_context().components.resource_owner
                if self.pipeline_owner is not None:
                    self._cleanup.add(SimpleNamespace(shutdown=self._close_pipeline), "worker.pipeline")
            # requires_mutators initializers report pending even when replay was
            # disabled. Deliberately bypass load_pipeline_components/initializer.
            if prepared.initializer_pending:
                resolve_runtime_context().initializer_state.result = None
            self.loss, self.stages = pipeline_setup._initialize_pipeline_math(self.args, prepared)
            if tuple(self.stages.current_oligo) != self.assemblies:
                raise ContractConflict("worker assemblies differ from configured stage")
            if role != "score":
                from astrolabe.evaluators.aggregation import evaluator_aliases

                aliases = evaluator_aliases(
                    self.stages.resolve_stage_evaluator(self.stages.execution_setting)
                )
                self.evaluators = evaluator_utils.construct_evaluators(
                    self.args.evaluator,
                    self.args.raw_model_results_dir,
                    self.stages.all_oligos,
                    enabled_aliases=list(aliases),
                )
                self.constructor_count += 1
                resolve_runtime_context().components.evaluators = self.evaluators
                self.evaluator = self.stages.current_evaluator
            pipeline_setup._initialize_pipeline_inputs(
                self.args, self.loss, self.stages, include_predockers=role != "score",
            )
            warmed_score_resources = []
            if (role == "score" and pipeline_outputs.evaluation_result_needs_complex_poses(
                    self.args, SimpleNamespace(complex_poses=None), self.loss,
                )
                    and not pipeline_init._needs_molfile_to_params(self.args)):
                pipeline_outputs.init_pyrosetta_runtime()
                # Rosetta's first XML filter construction lazily loads scoring
                # resources even after init(). Warm only the configured factory;
                # never apply a filter, retain a mutable filter, or score a pose.
                buns_options = {
                    bool(spec[2].get("ignore_surface_res", False))
                    for spec in self.loss.loss_specs.values()
                    if spec[0] == "interface_buried_unsatisfied_hbonds"
                }
                if buns_options:
                    from astrolabe.losses.interaction import _make_interface_buns_filter

                    for ignore_surface_res in sorted(buns_options):
                        _make_interface_buns_filter(ignore_surface_res=ignore_surface_res)
                        warmed_score_resources.append(
                            {"filter": "BuriedUnsatHbonds", "ignore_surface_res": ignore_surface_res}
                        )
            self.context = LegacyContext()
            self.translation = self.context.capture_candidate(
                assemblies=self.assemblies, state=state, data=self.data
            )
            self.runtime_config = {
                "mutator_stack_pre_update": False,
                "state_conflict_diagnostics": getattr(
                    getattr(self.args, "mutator", None), "state_conflict_diagnostics", None,
                ),
            }
            self.initialization_seconds = time.perf_counter() - started
            finished_unix = time.time()
            if role == "score":
                from astrolabe.utils.pyrosetta_init import pyrosetta_was_initialized

                pyrosetta = sys.modules.get("pyrosetta")
                self.readiness = {
                    "pid": self.pid, "role": role,
                    "started_unix": started_unix,
                    "finished_unix": finished_unix,
                    "initialization_seconds": self.initialization_seconds,
                    "warmed_score_resources": warmed_score_resources,
                    "pyrosetta_initialized": bool(
                        pyrosetta is not None and pyrosetta_was_initialized(pyrosetta)
                    ),
                }
                _complete(self.session_root / "ready.json", self.readiness)
        except BaseException as error:
            try:
                self.shutdown()
            except BaseException as cleanup_error:
                error.add_note(f"refinement worker cleanup failed: {cleanup_error!r}")
                error.cleanup_owner = self
            raise

    def _close_pipeline(self):
        from astrolabe.runtime.runtime_support import cleanup_retry_allowed

        report = self.pipeline_owner.close(retry_failed=cleanup_retry_allowed())
        if report.failed:
            raise report.failed[0].error
        if not report.complete:
            raise RuntimeError("Worker pipeline cleanup is still in progress")

    def shutdown(self):
        from astrolabe.runtime.runtime_support import cleanup_retry_allowed
        if self.closed:
            return
        self._cleanup_requested = True
        for evaluator in self.evaluators.values():
            self._cleanup.add(evaluator, "worker.evaluator")
        report = self._cleanup.close(retry_failed=cleanup_retry_allowed())
        self.closed = report.complete
        if report.failed:
            raise report.failed[0].error
        if not report.complete:
            raise RuntimeError("Refinement worker cleanup is still in progress")

    @contextmanager
    def _output(self, root: Path, seed: int):
        """Redirect global and evaluator-held output paths without model reload."""
        from omegaconf import open_dict
        from astrolabe.core.runtime_context import resolve_runtime_context

        raw = root / "raw_model_results"
        for directory in (raw, root / "structures", root / "sequences"):
            directory.mkdir(parents=True, exist_ok=True)
        previous = (self.args.out_dir, self.args.raw_model_results_dir, self.args.seed)
        runtime_resources = resolve_runtime_context().runtime_resources
        global_previous = (runtime_resources.out_dir, runtime_resources.raw_model_results_dir)
        paths = []
        try:
            with open_dict(self.args):
                self.args.out_dir, self.args.raw_model_results_dir, self.args.seed = root, raw, seed
            runtime_resources.out_dir = root
            runtime_resources.raw_model_results_dir = raw
            # Native evaluator implementations retain their constructor output_dir.
            # Preserve backend-specific suffixes inside the request directory.
            for evaluator in self.evaluators.values():
                for attribute in (
                    "output_dir", "raw_model_results_dir",
                    "_raw_model_results_dir", "_structure_dir",
                ):
                    value = getattr(evaluator, attribute, None)
                    if value is not None:
                        relative = Path(value).relative_to(Path(previous[1]))
                        paths.append((evaluator, attribute, value))
                        destination = raw / relative
                        setattr(evaluator, attribute, destination)
                        destination.mkdir(parents=True, exist_ok=True)
            yield raw
        finally:
            for evaluator, attribute, value in paths:
                setattr(evaluator, attribute, value)
            with open_dict(self.args):
                self.args.out_dir, self.args.raw_model_results_dir, self.args.seed = previous
            runtime_resources.out_dir = global_previous[0]
            runtime_resources.raw_model_results_dir = global_previous[1]

    def _read(self, path, task):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if _json(receipt["request"]) != _json(task):
                raise ContractConflict("worker request hash has conflicting request identity")
            if any(_json(receipt[key]) != _json(value) for key, value in task.items()):
                raise ContractConflict("worker receipt task identity changed")
            if receipt["schema"] != _SCHEMA:
                raise ValueError("unknown worker receipt schema")
            validate_root_import_proof(self.root, task, receipt)
            scores = _blob(receipt["raw_scores"])
            if scores.codec != NATIVE_SCORES_ENVELOPE_CODEC.identity:
                raise ValueError("receipt does not contain native raw scores")
            # Validate every referenced blob from disk, not the process cache.
            data = DataStore(self.data.root)
            for codec in self.codecs.values():
                data.register(codec)
            after_rng = _blob(receipt["prediction_after_rng"])
            if after_rng.codec != design_codec.identity:
                raise ValueError("invalid prediction RNG codec")
            pending, seen = [scores, after_rng], set()
            if "score_receipt" in receipt:
                reference = _blob(receipt["score_receipt"])
                score = data.get(reference, _SCORE_RECEIPT_CODEC)
                if (score.request_identity != Key(task["_request_hash"])
                        or score.raw_scores != scores
                        or score.scoring_identity != Key(task["scoring_identity"])):
                    raise ContractConflict("Score receipt identity changed")
                score_raw = self.root / "measurements" / task["_request_hash"] / "raw_model_results"
                if receipt["score_raw_dir"] != str(score_raw) or not score_raw.is_dir():
                    raise ValueError("invalid Score output directory")
                if _json(receipt["score_sidecars"]) != _json(_sidecars(score_raw.resolve())):
                    raise ValueError("Score sidecars changed after completion")
                pending.append(reference)
            while pending:
                reference = pending.pop()
                if reference in seen:
                    continue
                seen.add(reference)
                value = data.get(reference)
                pending.extend(self.codecs[reference.codec].references(value))
            if type(receipt["worker_pid"]) is not int or receipt["constructor_count"] != 1:
                raise ValueError("incomplete worker construction metadata")
            if set(receipt["timing"]) != {"initialization_seconds", "evaluation_seconds", "persistence_seconds", "total_seconds"}:
                raise ValueError("incomplete worker timing metadata")
            raw_dir = self.root / "requests" / task["_request_hash"] / "raw_model_results"
            if receipt["job_raw_dir"] != str(raw_dir) or not raw_dir.is_dir():
                raise ValueError("invalid job raw directory")
            if _json(receipt["sidecars"]) != _json(_sidecars(raw_dir)):
                raise ValueError("worker sidecars changed after completion")
            if receipt["prediction_wall_s"] != receipt["timing"]["evaluation_seconds"]:
                raise ValueError("inconsistent prediction timing")
            _json(receipt)
            return receipt
        except ContractConflict:
            raise
        except Exception as error:
            raise OutcomeUnknown(f"incomplete worker receipt: {path}") from error

    def _score(self, task, raw_receipt, complete):
        with complete.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise OutcomeUnknown("CPU Score still has a live owner") from error
            return self._compute_score(task, raw_receipt, complete)

    def _compute_score(self, task, raw_receipt, complete):
        from astrolabe.core.runtime_context import resolve_runtime_context
        from astrolabe.runtime.model_execution import capture_random_state, restore_random_state
        from .configured_refinement import measure_configured_scores

        if complete.exists():
            return self._read(complete, task)
        prior = validate_root_import_proof(self.root, task, raw_receipt)
        candidate = self.data.get(_blob(task["candidate_blob"]), design_codec)
        root = self.root / "measurements" / task["_request_hash"]
        # A retry starts from immutable raw evidence, never a half-written view.
        if root.exists():
            shutil.rmtree(root)
        raw_source = Path(raw_receipt["job_raw_dir"])
        transient = self.deduplicate_structures and not self.sync_sidecars
        # A non-resumable run has one Score consumer and does not publish its
        # worker exchange. Use its raw input in place; durable raw receipts
        # remain immutable, with a private writable Score view.
        raw = root / "raw_model_results"
        if transient:
            root.mkdir(parents=True)
            raw.symlink_to(raw_source, target_is_directory=True)
        else:
            shutil.copytree(raw_source, raw)
        scores = restore_scores(_blob(raw_receipt["raw_scores"]), self.data,
                                self.structure_store if transient else root / "structures",
                                deduplicate_structures=transient, sync_files=self.sync_sidecars)
        envelope = self.data.get(_blob(raw_receipt["raw_scores"]), NATIVE_SCORES_ENVELOPE_CODEC)
        structure_source = raw_source.parent / "structures"
        for structure in envelope.structures:
            original = Path(structure.original_path)
            if not original.is_absolute():
                continue
            if original.is_relative_to(raw_source):
                source_root, private_root = raw_source, raw
                target = raw / original.relative_to(raw_source)
                mirror = False
            elif original.is_relative_to(structure_source):
                source_root, private_root = structure_source, root / "structures"
                target = root / original.relative_to(raw_source.parent)
                mirror = True
            else:
                continue
            if ".." in original.parts:
                raise ContractConflict(f"Score native structure contains parent traversal: {original}")
            if (original == source_root
                    or not original.resolve().is_relative_to(source_root.resolve())
                    or not target.resolve().is_relative_to(private_root.resolve())
                    or (not transient and not target.resolve().is_relative_to(root.resolve()))
                    or target.resolve() == private_root.resolve()):
                raise ContractConflict(f"Score native structure escapes private directory: {original}")
            restored = scores.complex_paths.get(structure.assembly)
            if not transient and restored != root / "structures" / structure.restored_name:
                raise ContractConflict(f"Score native structure assembly mismatch: {structure.assembly}")
            if mirror:
                # Restore provenance, not raw-native CIF bytes: the exact alias
                # and filename locate confidence in the private copied raw tree.
                target.parent.mkdir(parents=True, exist_ok=True)
                if transient:
                    if not target.is_symlink() or target.resolve() != restored.resolve():
                        target.symlink_to(restored)
                else:
                    _write_exact(target, restored.read_bytes())
            else:
                if not target.is_file():
                    raise ContractConflict(f"Score native structure is missing: {target}")
                if target.read_bytes() != restored.read_bytes():
                    raise ContractConflict(f"Score native structure content mismatch: {target}")
            scores.complex_paths[structure.assembly] = target
        _private_score_paths(scores, Path(raw_receipt["job_raw_dir"]), raw)
        if prior is not None:
            _private_score_paths(scores, Path(prior["job_raw_dir"]), raw)
        runtime_config = dict(self.runtime_config)
        if task.get("score_context") is not None:
            envelope = restore_scores(_blob(task["score_context"]), self.data, root / "context")
            runtime_config = envelope.configured_runtime_config
            runtime_config = _private_score_paths(runtime_config, Path(raw_receipt["job_raw_dir"]), raw)
        order = task.get("loss_order")
        if order is not None:
            if (not isinstance(order, list) or len(order) != len(set(order))
                    or set(order) != set(self.loss.loss_specs)):
                raise ContractConflict("Worker loss terms differ from the parent registry order")
            self.loss.loss_specs = {name: self.loss.loss_specs[name] for name in order}
            self.loss.loss_names = list(order)
        self.loss._clear_score_cache()
        lease = nullcontext()
        if os.environ.get("ASTROLABE_RESOURCE_SOCKET"):
            from astrolabe.runtime.admission import ResourceClient
            from astrolabe.runtime.cpu_scope import cpu_work_scope
            lease = cpu_work_scope(
                ResourceClient.from_env(), backend="configured-score", phase="score",
                identity=task["_request_hash"],
            )
        request_id = (prior or raw_receipt)["_request_hash"]
        with lease:
            with self.context.activate(candidate, translation=self.translation, data=self.data):
                with self._output(root, task["seed"]):
                    from astrolabe.runtime import pipeline_eval
                    restore_random_state(self.data.get(_blob(raw_receipt["prediction_after_rng"]), design_codec))
                    resolve_runtime_context().current_run_state.step = task["step"]
                    pipeline_eval._ensure_evaluation_complex_poses(self.args, scores, self.loss)
                    try:
                        measurement = measure_configured_scores(
                            self.loss, scores, runtime_config, self.assemblies, data=self.data,
                            frozen_request_id=request_id if self.prediction_artifact is not None else None,
                            sample_plan=self.sample_plan, sample_request_id=request_id,
                            candidate_id=candidate.identity.digest, system_id=candidate.system.digest,
                            request_id=task["_request_hash"],
                            deliver_to=self.structure_store if transient else None,
                        )
                    finally:
                        # Poses are process-local scratch, not transport state.
                        scores.complex_poses = None
                    measured = snapshot_scores(scores, self.data, **self.snapshot_options)
                    after_rng = self.data.put(capture_random_state(), design_codec)
                    reference = self.data.put(ScoreReceipt(
                        Key(task["_request_hash"]), _blob(raw_receipt["raw_scores"]),
                        Key(task["scoring_identity"]), measured, measurement, after_rng,
                    ), _SCORE_RECEIPT_CODEC)
                    self.data.persist((reference,))
                    sidecars = _sidecars(raw.resolve(), sync=self.sync_sidecars)
        receipt = {
            **raw_receipt, "score_receipt": asdict(reference),
            "score_worker_pid": self.pid, "score_raw_dir": str(raw),
            "score_sidecars": sidecars,
        }
        _complete(complete, receipt)
        return receipt

    @profiled("refinement.worker")
    def execute(self, task):
        from astrolabe.cli.argparser import set_random_seeds
        from astrolabe.core.runtime_context import resolve_runtime_context
        from astrolabe.runtime.model_execution import capture_random_state

        started = time.perf_counter()
        if self.closed or self._cleanup_requested or os.getpid() != self.pid:
            raise RuntimeError("worker must be initialized in this spawned process")
        # Take an independent, JSON-only request snapshot before any side effects.
        task = json.loads(_json(task))
        required = {"id", "kind", "generation", "parent_id", "seed", "sequence", "step", "_request_hash", "candidate_blob", "candidate_identity", "system_identity", "scoring_identity"}
        if not isinstance(task, dict) or required - task.keys() or _RESULT_KEYS & task.keys():
            raise ValueError("invalid or incomplete worker task")
        request_hash = task["_request_hash"]
        if not isinstance(request_hash, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", request_hash):
            raise ValueError("invalid worker request hash")
        if task["kind"] != "evaluate":
            raise ValueError("worker only accepts evaluate tasks")
        if type(task["step"]) is not int or task["step"] < 0:
            raise ValueError("worker step must be a nonnegative integer")
        if type(task["seed"]) is not int or not 1 <= task["seed"] <= 2**32 - 1:
            raise ValueError("worker seed must be in 1..2**32-1")
        # Score and replay consume the same verified Candidate/System as prediction.
        candidate = self.data.get(_blob(task["candidate_blob"]), design_codec)
        if not isinstance(candidate, Candidate):
            raise TypeError("worker candidate_blob does not contain a Candidate")
        for name, key in (("candidate_identity", candidate.identity), ("system_identity", candidate.system)):
            if task[name] not in (key.digest, asdict(key)):
                raise ContractConflict(f"worker {name} mismatch")
        self.translation.system.edit(candidate, (), data=self.data)
        with self.lock:
            complete = self.receipts / f"{request_hash}.json"
            issued = self.receipts / f"{request_hash}.issued.json"
            scored = self.receipts / f"{request_hash}.score.json"
            if self.role == "score":
                if not complete.exists():
                    raise OutcomeUnknown(f"missing raw prediction receipt: {complete}")
                raw_receipt = self._read(complete, task)
                return self._score(task, raw_receipt, scored)
            if complete.exists():
                raw_receipt = self._read(complete, task)
                return (raw_receipt if self.role == "prediction" else
                        self._score(task, raw_receipt, scored))
            if issued.exists():
                try:
                    prior = json.loads(issued.read_text(encoding="utf-8"))
                    if not isinstance(prior, dict) or "request" not in prior:
                        raise ValueError("incomplete issued receipt")
                except Exception as error:
                    raise OutcomeUnknown(str(issued)) from error
                if _json(prior.get("request")) != _json(task):
                    raise ContractConflict("issued worker request identity changed")
                raise OutcomeUnknown(str(issued))
            try:
                publish_bytes_exclusive(
                    issued,
                    _json({"request": task, "worker_pid": self.pid}).encode("utf-8"),
                    allow_identical=False,
                    mode=0o600,
                    sync=True,
                    sync_parent=True,
                )
            except FileExistsError as error:
                raise OutcomeUnknown(str(issued)) from error
            prediction_returned = False
            try:
                with self.context.activate(candidate, translation=self.translation, data=self.data):
                    with self._output(self.root / "requests" / request_hash, task["seed"]) as raw:
                        set_random_seeds(task["seed"])
                        resolve_runtime_context().current_run_state.step = task["step"]
                        evaluation_started = time.perf_counter()
                        from astrolabe.runtime import pipeline_eval
                        skip_poses = self.args.skip_complex_poses
                        try:
                            self.args.skip_complex_poses = True
                            scores = pipeline_eval.perform_evaluation(
                                self.args, self.evaluator,
                                {"step": task["step"], "raw_model_results_dir": str(raw)},
                                task["step"], list(self.assemblies), loss_computer=self.loss,
                                **_prediction_capture(
                                    self.prediction_artifact, self.data,
                                    (self.structure_store if self.deduplicate_structures
                                     and self.structure_store is not None else
                                     raw.parent / "structures" / "frozen-af3"), request_hash,
                                    self.frozen_plan, self.sample_plan,
                                    deduplicate_structures=self.deduplicate_structures,
                                    sync_files=self.sync_sidecars,
                                ),
                            )
                            prediction_returned = True
                        finally:
                            self.args.skip_complex_poses = skip_poses
                        after_rng = self.data.put(capture_random_state(), design_codec)
                        evaluation_seconds = time.perf_counter() - evaluation_started
                        persistence_started = time.perf_counter()
                        scores_blob = snapshot_scores(scores, self.data, **self.snapshot_options)
                        self.data.persist((scores_blob, after_rng))
                        sidecars = _sidecars(raw, sync=self.sync_sidecars)
                        persistence_seconds = time.perf_counter() - persistence_started
                receipt = {
                    **task, "request": task, "schema": _SCHEMA,
                    "raw_scores": asdict(scores_blob), "worker_pid": self.pid,
                    "prediction_after_rng": asdict(after_rng),
                    "constructor_count": self.constructor_count,
                    "prediction_wall_s": evaluation_seconds,
                    "job_raw_dir": str(raw), "sidecars": sidecars,
                    "timing": {
                        "initialization_seconds": self.initialization_seconds,
                        "evaluation_seconds": evaluation_seconds,
                        "persistence_seconds": persistence_seconds,
                        "total_seconds": time.perf_counter() - started,
                    },
                }
                _complete(complete, receipt)
            except Exception as error:
                if prediction_returned:
                    # Computation returned but its immutable raw result was
                    # not committed: a failure here cannot authorize replay.
                    raise OutcomeUnknown(f"worker completion unpublished: {issued}") from error
                # Preserve the transport/compute owner's own classification.
                raise
            return (receipt if self.role == "prediction" else
                    self._score(task, receipt, scored))



def read_raw_receipt(data_root, output_root, task):
    """Verify durable raw completion without constructing a scientific worker.

    Uses the same strict disk/closure/sidecar verifier as Score recovery; this
    is the prediction-credit boundary, never a mere Future completion check.
    """
    reader = SimpleNamespace(
        root=Path(output_root).expanduser().resolve(),
        data=SimpleNamespace(root=Path(data_root)),
        codecs=_worker_codecs(),
    )
    return _Worker._read(reader, reader.root / "receipts" / (task["_request_hash"] + ".json"), task)


def initializer(config_yaml: str, data_root: str, assemblies: tuple[str, ...], state: str,
                output_root: str, role: str = "combined", readiness_barrier=None, *,
                sync_sidecars: bool = True, deduplicate_structures: bool = False,
                structure_store: Path | None = None, retain_legacy_projection: bool = True,
                retain_pair_matrices: bool = True, required_pair_metrics: tuple[str, ...] = ()) -> None:
    """Initialize once through a multiprocessing ``spawn`` pool initializer."""
    global _WORKER
    if _WORKER is not None and not _WORKER.closed:
        raise RuntimeError("refinement worker already initialized")
    if role == "score":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["GH_CUDA_PREINITIALIZE"] = "0"
    _WORKER = _Worker(
        config_yaml, data_root, assemblies, state, output_root, role,
        sync_sidecars=sync_sidecars, deduplicate_structures=deduplicate_structures,
        structure_store=structure_store, retain_legacy_projection=retain_legacy_projection,
        retain_pair_matrices=retain_pair_matrices, required_pair_metrics=required_pair_metrics,
    )
    if readiness_barrier is not None:
        # No readiness task can succeed while another resident is still
        # initializing. An initializer failure breaks the existing pool, which
        # also terminates peers waiting here; it never authorizes a retry.
        readiness_barrier.wait()


def ready() -> dict[str, Any]:
    """Start a resident worker while the parent is still bootstrapping models."""
    if _WORKER is None or _WORKER.role != "score":
        raise RuntimeError("Score worker is not ready")
    return dict(_WORKER.readiness)


def execute(task: dict) -> dict:
    """Evaluate and score, or resume only Score from verified raw evidence."""
    if _WORKER is None:
        raise RuntimeError("refinement worker initializer has not run")
    from astrolabe.runtime.evaluator_journal import executing
    with executing(_WORKER.root.parent, task["_request_hash"], task["id"], _WORKER.role):
        return _WORKER.execute(task)


# The pool owner uses this spelling; keep initializer for direct callers.
initialize = initializer
