"""Durable continuation of an ordinary Trial through Runtime-owned records.

The ``.trajectory/journal.sqlite`` file stores request attempts and named
checkpoints. Content-addressed candidate and evidence payloads live in its
companion data store. Neither entry is a human event log.
"""
from __future__ import annotations

from .native_flow import NativeDecisionBindings

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version
import logging
import os
import re
from pathlib import Path
import sys

from omegaconf import OmegaConf

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.config.mutator_config import (
    ProposalBatchConfig, legacy_mutator_selectors,
    mutator_implementation, mutator_position_selector,
)
from astrolabe.config.predocker_config import (
    merge_predocker_config, predocker_implementation, referenced_predockers, vina_trajectory_assets,
)
from .runtime import ContractConflict, RecoveryDataUnavailable
from .retention import PersistenceLayout
from .store import BlobUnavailable, design_codec


JOURNAL_DIR = PersistenceLayout.for_output(Path(".")).trajectory_root.name
_PROTEIN_MPNN_ALIASES = frozenset({
    "proteinmpnn", "multistateproteinmpnn", "multistate_proteinmpnn",
    "faraparttiedmultitargetligandmpnn", "far_apart_tied_multitarget_ligandmpnn",
})
_NATIVE_EVALUATORS = frozenset({"alphafold3"})
_COORDINATE_PREDOCKERS = frozenset({"all_alanine", "align"})
_NATIVE_PREDOCKERS = frozenset({"haddock3", "autodock_vina"})


@dataclass(frozen=True)
class TrajectoryRecoveryPolicy:
    mode: str
    resume: bool
    reevaluate_missing: bool = False
    retry_failed_attempt: str | None = None


def _portable_selector(selector):
    # Recovery recomputes a selector from restored evidence; it does not restore
    # a cached Selection. Parent-bound alone does not prove backend portability.
    from astrolabe.selectors.backends import NATIVE_COORDINATES, NATIVE_DISTANCES, SEQUENCE
    from astrolabe.selectors.utils import is_parent_bound_selector, selector_backends

    return is_parent_bound_selector(selector, default_identity="chain", mutation=True) and all(
        backend in {SEQUENCE, NATIVE_COORDINATES, NATIVE_DISTANCES}
        for _, backend in selector_backends(selector, default_identity="chain", mutation=True)
    )


def _uses_protein_mpnn(term):
    kind = mutator_implementation(term)
    return kind in _PROTEIN_MPNN_ALIASES or (
        kind == "mpnn" and (
            term.get("model_type") == "protein_mpnn"
            or term.get("backend") == "proteinmpnn"
            or term.get("multistate") == "tied"
        )
    )


def selects_trajectory_recovery(cfg):
    recovery = cfg.get("recovery")
    if recovery is None:
        return False
    if recovery.get("owner") == "trajectory" or (cfg.get("mutator") or {}).get("proposal_batch") is not None:
        return True
    if recovery.get("resume") is True and cfg.get("out_dir"):
        return (Path(cfg.out_dir).expanduser() / JOURNAL_DIR).exists()
    return False


def _batch_settings(mutator):
    batch = mutator.get("proposal_batch")
    return None if batch is None else ProposalBatchConfig.parse(batch)


def _default_pipeline():
    from types import SimpleNamespace
    from astrolabe.cli.argparser import parse_arguments
    from astrolabe.runtime import pipeline_eval, pipeline_setup

    return SimpleNamespace(
        parse_arguments=parse_arguments,
        prepare_pipeline_state=pipeline_setup.prepare_pipeline_state,
        load_pipeline_components=pipeline_setup.load_pipeline_components,
        perform_evaluation=pipeline_eval.perform_evaluation,
        _evaluate_trajectory_proposal=pipeline_eval._evaluate_trajectory_proposal,
    )


def open_trajectory(cfg, pipeline=None):
    from astrolabe.config.component_config import merge_component_config
    from astrolabe.config.mutator_config import MUTATOR_DEFAULTS, effective_mutator_fields

    active_pipeline = _default_pipeline() if pipeline is None else pipeline
    mutator = cfg.mutator
    terms = {
        alias: merge_component_config(mutator, MUTATOR_DEFAULTS.get(mutator_implementation(term), ()),
                                      OmegaConf.merge(term, effective_mutator_fields(term)), resolve=False)
        for alias, term in mutator.mutator_terms.items() if term is not None
    }
    recovery = validate_trajectory_recovery(
        cfg, cfg.stages, terms, cfg.evaluator.evaluator_terms,
    )
    OmegaConf.update(cfg, "recovery.reevaluate_missing", recovery.reevaluate_missing, force_add=True)
    existing_dir = Path(cfg.out_dir).expanduser().resolve() if recovery.resume else None
    if existing_dir is not None and not (existing_dir / JOURNAL_DIR / "journal.sqlite").is_file():
        raise ValueError("No ordinary trajectory journal in out_dir; legacy run receipts cannot authorize recovery")
    args = active_pipeline.parse_arguments(
        cfg, existing_run_dir=existing_dir, persist_config=not recovery.resume,
        retain_default_raw=True,
    )
    return args, DurableTrajectory(args, active_pipeline, recovery)


def ordinary_retry_approval(cfg):
    """Read an explicit one-attempt grant; never infer it from resume alone."""
    from astrolabe.runtime.model_execution import execution_mode

    raw = cfg.get("recovery") or {}
    approval = raw.get("retry_failed_attempt")
    if approval is None:
        return None
    mutator = cfg.get("mutator") or {}
    if (raw.get("owner") != "trajectory" or raw.get("mode") != "durable"
            or raw.get("resume") is not True or cfg.get("search") is not None
            or mutator.get("proposal_batch") is not None or mutator.get("trajectory_mode", "auto") != "auto"
            or execution_mode() != "daemon" or not isinstance(approval, str)
            or not re.fullmatch(r"[0-9a-f]{64}", approval)):
        raise ValueError("recovery.retry_failed_attempt requires one original attempt ID, "
                         "owner=trajectory, mode=durable, resume=true and ordinary auto daemon execution")
    return approval


def validate_trajectory_recovery(cfg, stages, mutator_terms, evaluator_terms):
    """Bound the live owners whose complete scientific state can be restored."""
    from astrolabe.evaluators.aggregation import evaluator_aliases
    from .portable_native_builder import PortableRecoveryPolicy

    raw = cfg["recovery"]
    owner = raw.get("owner", "trajectory")
    if (owner != "trajectory" or set(raw) - {"mode", "resume", "owner", "reevaluate_missing", "retry_failed_attempt"}
            or not {"mode", "resume"} <= raw.keys()):
        raise ValueError("ordinary trajectory recovery requires mode and resume with optional "
                         "owner=trajectory, reevaluate_missing=false and retry_failed_attempt=<original ID>")
    PortableRecoveryPolicy(raw["mode"], raw["resume"])
    reevaluate_missing = raw.get("reevaluate_missing", False)
    if type(reevaluate_missing) is not bool:
        raise ValueError("recovery.reevaluate_missing must be boolean (default false)")
    approval = ordinary_retry_approval(cfg)
    recovery = TrajectoryRecoveryPolicy(raw["mode"], raw["resume"], reevaluate_missing, approval)
    if recovery.resume and (cfg.get("repeats", 1) != 1 or cfg.get("repeat_plan")):
        raise ValueError("ordinary trajectory recovery.resume requires one repeat")
    batch = _batch_settings(cfg["mutator"])
    if batch is None:
        try:
            from astrolabe.config.mutator_config import ordinary_mutation_mode
            from astrolabe.mutators import proposal_batch
        except ImportError as error:
            raise ValueError("ordinary trajectory recovery requires the prepared ordinary Mutator owner") from error

        if (not hasattr(proposal_batch, "OrdinaryProposalBinding")
                or ordinary_mutation_mode(cfg["mutator"]) != "auto"):
            raise ValueError("ordinary trajectory recovery requires the prepared ordinary Mutator owner")
    if cfg.get("explicit_core") is not None or cfg.get("search") is not None:
        raise ValueError("ordinary trajectory recovery requires the ordinary evaluation route")
    unsupported = (
        "reference_selection", "pre_eval_hooks", "post_eval_hooks", "enable_pyrosetta",
        "user_ccd", "homologies", "root_prediction_receipt",
    )
    if batch is not None and cfg.get("dynamic_binding_site_enabled"):
        raise ValueError("ordinary trajectory recovery of dynamic binding sites requires the ordinary Mutator owner")
    for name in unsupported:
        if cfg.get(name):
            raise ValueError(f"ordinary trajectory recovery cannot restore {name}")
    if os.environ.get("DEBUG") == "1":
        raise ValueError("ordinary trajectory recovery requires DEBUG unset (live initial cache)")
    initializer = cfg.get("initializer") or {}
    if initializer.get("kind") != "sequence_sampling" or initializer.get("sampling", {}).get("method") not in {"random", "aa_set", "mask_mix"}:
        raise ValueError("ordinary trajectory recovery requires supported local sequence sampling")
    default = stages["default"]
    for alias, term in ((cfg.get("loss") or {}).get("loss_terms") or {}).items():
        if term is not None and term.get("_type", alias) not in {
            "plddt", "sequence_residue_fraction",
        }:
            raise ValueError(f"ordinary trajectory recovery cannot restore Loss {alias!r}")
    evaluators = set()
    aliases = set()
    stage_stacks = []
    for stage in stages.values():
        if stage is None:
            continue
        selection = stage.get("evaluator")
        if selection is None:
            selection = default["evaluator"]
        evaluators.update(evaluator_aliases(selection))
        if gate := stage.get("transition_consistency_gate"):
            evaluators.update(evaluator_aliases(gate.get("evaluator") or selection))
        names = stage.get("mutators") or default["mutators"]
        stack = (names,) if isinstance(names, str) else tuple(names)
        stage_stacks.append(stack)
        aliases.update(stack)
    for alias in evaluators:
        term = evaluator_terms.get(alias) or {}
        kind = str(term.get("_type", "")).lower()
        if recovery.reevaluate_missing:
            from astrolabe.evaluators import utils as evaluator_utils

            contract = evaluator_utils.EvaluatorRegistry.contract(kind)
            if contract is None or not contract.deterministic_recovery:
                raise ValueError(
                    f"Evaluator {alias!r} ({kind}) cannot use recovery.reevaluate_missing=true: "
                    "deterministic recovery is unsupported; the backend has not declared "
                    "exact replay of outputs and RNG without external side effects. "
                    "Use recovery.reevaluate_missing=false and restore the original result."
                )
        if kind not in {"sequence", "dummy", "generated_structure"} | _NATIVE_EVALUATORS:
            raise ValueError(f"ordinary trajectory recovery does not support evaluator {alias!r}")
        if kind in _NATIVE_EVALUATORS:
            from astrolabe.runtime.model_execution import execution_mode

            if execution_mode() != "daemon":
                raise ValueError(f"ordinary trajectory recovery requires the native daemon for {alias!r}")
            if cfg.get("skip_complex_poses") is not True:
                raise ValueError(f"ordinary trajectory recovery of {alias!r} requires skip_complex_poses=true")
        if term.get("structure_dir"):
            raise ValueError("ordinary trajectory recovery owns Dummy's coordinate output paths")
        if term.get("write_structure") and cfg.get("skip_complex_poses") is not True:
            raise ValueError("ordinary trajectory recovery of Dummy coordinates requires skip_complex_poses=true")
    predocker_config = cfg.get("predocker") or {}
    predockers = predocker_config.get("predocker_terms") or {}
    legacy_selectors = legacy_mutator_selectors(cfg["mutator"].get("selector_expression"), aliases)
    for alias in aliases:
        term = mutator_terms.get(alias) or {}
        kind = mutator_implementation(term)
        protein_mpnn = _uses_protein_mpnn(term)
        joint = (
            kind == "rfd4" and aliases == {alias}
            and all(stack == (alias,) for stack in stage_stacks)
            and (batch is None or not batch.prefetch)
        )
        if joint and batch is None:
            from astrolabe.mutators.rfd4 import RFD4Mutator

            joint = callable(getattr(RFD4Mutator, "generate_prepared", None))
        ligand = (kind == "vdm_ligand" and term.get("multi_site") is True
                  and batch is not None and all(stack == (alias,) for stack in stage_stacks))
        if (not protein_mpnn and not joint and not ligand and kind not in {"mcmc", "xmix"}) or (
            kind == "mcmc" and term.get("mode", "substitution") != "substitution"
        ):
            raise ValueError(f"ordinary trajectory recovery does not support mutator {alias!r} ({kind})")
        selector, _ = mutator_position_selector(alias, kind, term, legacy_selectors)
        if term.get("supplemental_structures") or any(term.get(name) for name in (
            "membrane_selector", "membrane_label_selectors", "initial_structure_reference",
        )) or not _portable_selector(selector):
            raise ValueError(
                f"ordinary trajectory recovery cannot restore {alias!r} Selector outside "
                "the bound sequence and native-coordinate evidence"
            )
        for processor in referenced_predockers((term.get("predocker"),)):
            predocker_term = predockers.get(processor) or {}
            kind = predocker_implementation(str(predocker_term.get("_type", "")), predocker_term)
            supported = _COORDINATE_PREDOCKERS if batch is not None else _COORDINATE_PREDOCKERS | _NATIVE_PREDOCKERS
            if not protein_mpnn or kind not in supported:
                raise ValueError(f"ordinary trajectory recovery cannot restore Predocker {processor!r} for {alias!r}")
            if kind == "autodock_vina":
                options = merge_predocker_config(predocker_config, predocker_term)
                if (not options.get("cache_enabled", True) or not options.get("rank_vina_order")
                        or options.get("rank_alpha_shape_occupancy")
                        or options.get("binding_site_strategy") not in {
                            "aligned_reference_pocket", "reference_pocket_aligned",
                        } or options.get("docking_failure_policy") != "fallback_to_input"):
                    raise ValueError(
                        f"ordinary trajectory recovery requires rank-first Vina with a cached aligned "
                        f"reference and fallback_to_input for Predocker {processor!r}"
                    )
                vina_trajectory_assets(options)
    return recovery


def _dependency_versions():
    versions = {}
    for name in ("numpy", "torch", "omegaconf", "biotite", "pyrosetta", "prody", "pandas"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _native_evaluator_assets(args):
    from astrolabe.core.component_contracts import af3_service_socket
    from astrolabe.evaluators.utils import _execution_controls, _merge_conf_with_defaults
    from .configured_refinement import _model_component_assets
    from .portable_native_builder import _runtime_package_records, _selected_evaluator_assets

    dependencies, weights, sources = {}, [], []
    for alias in args.evaluator.enabled_aliases:
        term = args.evaluator.evaluator_terms[alias]
        kind = str(term["_type"]).lower()
        if kind not in _NATIVE_EVALUATORS:
            continue
        merged = _merge_conf_with_defaults(args.evaluator, kind, term, alias=alias)
        if _execution_controls(OmegaConf.create(OmegaConf.to_container(merged)))[0].value != "daemon" or (
            af3_service_socket(merged.get("service_socket"))
        ):
            raise ValueError(f"Cannot restore {alias!r} outside the verified native daemon owner")
        effective = OmegaConf.to_container(merged, resolve=True)
        if effective.get("run_data_pipeline"):
            raise ValueError(f"Cannot restore {alias!r} with external data-pipeline databases")
        component, files = _model_component_assets(f"evaluator:{alias}", kind, effective)
        if component.state != "hashed":
            raise ValueError(f"Cannot verify weights for ordinary trajectory evaluator {alias!r}")
        weights.extend((item.role, item.path, item.sha256, item.size_bytes) for item in files)
        dependencies.update({f"{alias}/{role}": path for role, path in _selected_evaluator_assets(effective).items()})
        sources.extend(_runtime_package_records(f"runtime/{alias}/{kind}", kind))
    return dependencies, tuple(weights), tuple(sources)


def _scientific_contract(args, pipeline=None):
    from astrolabe.config.component_config import merge_component_config
    from astrolabe.config.run_config_lifecycle import build_persisted_run_config
    from .portable_native_builder import content_manifest, source_manifest
    from .types import key_for

    config = OmegaConf.to_container(build_persisted_run_config(args, resolve=True), resolve=False)
    config.pop("recovery", None)
    # Preserve ordering where it defines stage priority or the shared graph.
    order = [tuple(config.get(name, {})) for name in ("stages", "seqs")]
    named_files = resolve_runtime_context().initializer_state.named_files
    files = {f"named/{name}": value.file_path for name, value in named_files.items()}
    weight_paths = {}
    for alias in args.mutator.enabled_aliases:
        term = args.mutator.mutator_terms[alias]
        if _uses_protein_mpnn(term):
            options = merge_component_config(args.mutator, ("LigandMPNN",), term, resolve=False)
            weight_paths[f"mutator/{alias}/weights"] = options.checkpoint_protein_mpnn
        if mutator_implementation(term) == "vdm_ligand":
            for name in ("python_bin", "cg_atommap", "database_path"):
                weight_paths[f"mutator/{alias}/{name}"] = term[name]
            from astrolabe.mutators.vdm_ligand_assets import configured_catalog_files

            import vdm_design
            vdm_pkg = Path(vdm_design.__file__).resolve().parent
            for source in sorted(vdm_pkg.glob("*.py")):
                weight_paths[f"mutator/{alias}/vdm_design/{source.name}"] = source
            catalog_files, index_backend = configured_catalog_files(term)
            bundled_core = vdm_pkg / "vdm_core"
            backend_core = (
                Path(index_backend) / "vdm_core"
                if index_backend is not None
                else bundled_core if bundled_core.is_dir() else Path(term.repo_path) / "vdm_core"
            )
            weight_paths[f"mutator/{alias}/source"] = backend_core
            for role, selected in catalog_files.items():
                weight_paths[f"mutator/{alias}/{role}"] = selected
        if mutator_implementation(term) == "rfd4":
            options = merge_component_config(args.mutator, ("rfd4",), term)
            weight_paths[f"mutator/{alias}/python_bin"] = options.python_bin
            source = Path(options.source_dir)
            for name in ("src", "configs"):
                weight_paths[f"mutator/{alias}/{name}"] = source / name
            model = Path(options.model_dir)
            for name in ("config.json", "model.safetensors"):
                weight_paths[f"mutator/{alias}/{name}"] = model / name
            if path := (options.get("feedback") or {}).get("fixed_plan_path"):
                weight_paths[f"mutator/{alias}/fixed_plan"] = path
    for alias in args.evaluator.enabled_aliases:
        evaluator = args.evaluator.evaluator_terms[alias]
        if str(evaluator["_type"]).lower() == "generated_structure":
            for assembly, path in evaluator.initial_structures.items():
                files[f"evaluator/{alias}/initial/{assembly}"] = path
    predocker_config = args.predocker or {}
    for alias in predocker_config.get("enabled_aliases") or ():
        term = predocker_config["predocker_terms"][alias]
        if predocker_implementation(str(term["_type"]), term) == "autodock_vina":
            assets = vina_trajectory_assets(merge_predocker_config(predocker_config, term))
            files.update({f"predocker/{alias}/{role}": path for role, path in assets.items()})
    files.update(weight_paths)
    native_assets, native_weights, native_sources = _native_evaluator_assets(args)
    files.update(native_assets)
    sources = (*source_manifest(pipeline), *native_sources)
    return key_for((
        "astrolabe.ordinary-trajectory/v1", config, order, sources,
        content_manifest(files, prefix="trajectory"), native_weights,
        sys.executable, tuple(sys.version_info[:3]), _dependency_versions(),
        {name: os.environ.get(name) for name in (
            "ASTROLABE_MODEL_EXECUTION", "ASTROLABE_MODEL_OWNER", "CUDA_VISIBLE_DEVICES",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        )},
    ))


@dataclass(frozen=True)
class TrajectoryCall:
    inputs: str


@dataclass(frozen=True)
class PreparedTrajectoryCall:
    inputs: str
    references: tuple


class DurableTrajectory(NativeDecisionBindings):
    """Persist component calls and accepted trajectory state for resume.

    Runtime owns call binding, budget/RNG receipts and completed-result reuse.
    This owner stores trajectory snapshots and rebuilds native runtime state.
    """

    fail_fast = True

    def __init__(self, args, pipeline, recovery):
        from .default_confidence import DEFAULT_CONFIDENCE_CODECS
        from .reference_codecs import LEGACY_REFERENCE_CODECS
        from .generated_structure import GENERATED_STRUCTURE_REFERENCE_CODECS
        from .native_prediction import FOLDING_INPUT_CODEC
        from .native_core_prediction import CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC
        from .operations import Components, operation
        from .portable_native_state import PORTABLE_NATIVE_REFERENCE_CODECS
        from .runtime import Runtime
        from .types import Blob

        self.args = args
        self.pipeline = _default_pipeline() if pipeline is None else pipeline
        self.resuming = recovery.resume
        self.reevaluate_missing = recovery.reevaluate_missing
        self.root_dir = Path(args.out_dir).resolve() / JOURNAL_DIR
        self.identity = _scientific_contract(args, self.pipeline)
        if recovery.resume and not (self.root_dir / "journal.sqlite").is_file():
            raise ValueError("No ordinary trajectory journal in out_dir; legacy run receipts cannot authorize recovery")
        if not recovery.resume and self.root_dir.exists():
            raise FileExistsError(f"Ordinary trajectory journal already exists: {self.root_dir}")
        reference_codecs = PORTABLE_NATIVE_REFERENCE_CODECS + LEGACY_REFERENCE_CODECS + GENERATED_STRUCTURE_REFERENCE_CODECS + (
            FOLDING_INPUT_CODEC, CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC,
        ) + DEFAULT_CONFIDENCE_CODECS
        settings = _batch_settings(args.mutator)
        names = ("native_prediction", "native_proposal_batch")
        self.operations = {name: operation(
            name, PreparedTrajectoryCall if name == "native_prediction" else TrajectoryCall, Blob, self._invoke,
            version="ordinary-trajectory/v1", model_identity=self.identity,
            result_codec=design_codec, paid_boundary=name, reference_codecs=reference_codecs,
        ) for name in names}
        if settings is None:
            from .ordinary_mcmc_recovery import reconcile as reconcile_mcmc

            for name in ("native_proposal", "native_predocker"):
                self.operations[name] = operation(
                    name, PreparedTrajectoryCall, Blob, self._invoke,
                    version="ordinary-trajectory/v1", model_identity=self.identity,
                    result_codec=design_codec, paid_boundary=name, reference_codecs=reference_codecs,
                    reconciler=reconcile_mcmc if name == "native_proposal" else None,
                )
        self.prefetch_journal = None
        if settings is not None and settings.prefetch:
            from astrolabe.mutators.prefetch_journal import PrefetchJournal

            self.prefetch_journal = PrefetchJournal(self.identity)
            adapter = self.prefetch_journal.operation
            self.operations[adapter.descriptor.alias] = adapter
        self.parts = Components(self.operations)
        self.requirements = self.parts.requirements(tuple(self.operations))
        self.runtime = Runtime(
            self.parts, root=self.root_dir, scientific_contract=self.identity,
            require_existing=recovery.resume,
        )
        if self.prefetch_journal is not None:
            self.prefetch_journal.runtime = self.runtime
        self.data = self.runtime.data
        try:
            if recovery.retry_failed_attempt is not None:
                self.runtime.approve_failed_retry(recovery.retry_failed_attempt, self.operations["native_proposal"])
            self.previously_completed = self.runtime.load("run/manifest") is not None
        except BaseException:
            self.close()
            raise
        self._pending = None
        self._live = None
        self._generated = None
        self._retained_generation = {}

    def close(self):
        self.runtime.close()

    def prepare_pipeline(self, pipeline=None):
        """Restore the initial accepted input without replaying its initializer."""
        from .legacy import LegacyContext
        from .portable_native_builder import _INITIALIZER_RESULT_CODEC

        active = self.pipeline if pipeline is None else pipeline
        self.data.register(_INITIALIZER_RESULT_CODEC)
        initial = self.runtime.load("trajectory/initial")
        if self.resuming and initial is None:
            raise ContractConflict(
                "No committed initial trajectory boundary; initialization receipts "
                "alone cannot authorize replay. Preserve this run and use a separate "
                "out_dir with recovery.resume=false for a new attempt."
            )
        prepared = active.prepare_pipeline_state(
            self.args, apply_initialization=initial is None,
        )
        context = LegacyContext()
        translation = context.capture_candidate(data=self.data)
        if initial is None:
            self.runtime.save("trajectory/initial", {
                "candidate": translation.candidate,
                "rng": self.runtime._capture_rng(),
                "initializer_result": self.data.put(prepared.initializer_result, _INITIALIZER_RESULT_CODEC),
            })
        else:
            context.apply_candidate(initial["candidate"], translation=translation, data=self.data)
            try:
                self.runtime._restore_rng(initial["rng"])
                result = self.data.get(initial["initializer_result"], _INITIALIZER_RESULT_CODEC)
            except (BlobUnavailable, FileNotFoundError) as error:
                raise RecoveryDataUnavailable("initial trajectory result", error) from error
            resolve_runtime_context().initializer_state.result = result
            prepared = replace(prepared, initializer_result=result)
        return active.load_pipeline_components(self.args, prepared)

    def _invoke(self, request):
        if self._pending is None:
            raise RuntimeError("Ordinary trajectory request has no live producer")
        return self._pending()

    def _record(self, phase, inputs, produce, *, references=None, reevaluate=None, consume=None, issue_scope=None):
        from .types import key_for

        ordinal = self._ordinals.get(phase, 0)
        self._ordinals[phase] = ordinal + 1
        previous = self._pending
        self._pending = lambda: self.data.put(produce(), design_codec)
        try:
            identity = key_for(inputs).digest
            request = TrajectoryCall(identity) if references is None else PreparedTrajectoryCall(identity, references)
            named_round = f"{phase}/{ordinal}"

            def read(reference):
                payload = self.data.get(reference)
                return payload if consume is None else consume(payload)

            try:
                reference = self.runtime.call(named_round, self.operations[phase], request, issue_scope=issue_scope)
                try:
                    return read(reference)
                except (BlobUnavailable, FileNotFoundError) as error:
                    raise RecoveryDataUnavailable(
                        f"{self.runtime._work}/{named_round}", error,
                        attempt=key_for((self.runtime._work, named_round)).digest, result_missing=True,
                    ) from error
            except RecoveryDataUnavailable as error:
                if not (self.reevaluate_missing and reevaluate is not None and error.result_missing):
                    raise
                provenance = {
                    "original_attempt": error.attempt, "original_status": "completed",
                    "policy": "recovery.reevaluate_missing=true",
                    "result_source": "explicit_reevaluation", "missing": str(error.missing),
                }
                logging.warning(
                    "Explicit Evaluator re-evaluation of completed attempt %s; "
                    "this produces a linked new attempt, not the original response", error.attempt,
                )
                self._pending = lambda: self.data.put(reevaluate(provenance), design_codec)
                return read(self.runtime.recover_completed(
                    named_round, self.operations[phase], request, provenance=provenance,
                ))
        finally:
            self._pending = previous

    def _restore_scores(self, blob):
        from .native_scores import restore_scores

        return restore_scores(blob, self.data, self.root_dir, preserve_paths=True)

    def _bank_states(self):
        return {alias: processor.snapshot_trajectory_state(binding=self.identity.digest)
                for alias, processor in resolve_runtime_context().components.predockers.items()}

    def _restore_banks(self, states):
        predockers = resolve_runtime_context().components.predockers
        if states.keys() != predockers.keys():
            raise ValueError("Checkpoint Predocker aliases differ from the current trajectory")
        for alias, state in states.items():
            predockers[alias].restore_trajectory_state(state, binding=self.identity.digest)

    def predocker(self, processor, scores, input_role):
        """Commit one processor's delivered structure and mutable bank in the same paid call."""
        if "native_predocker" not in self.operations:
            return processor.transform_scores(scores, input_role=input_role)
        from astrolabe.mutators.state_protocol import file_reference
        from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC, snapshot_scores

        parent = snapshot_scores(scores, self.data)
        site = resolve_runtime_context().current_run_state.dynamic_binding_site
        if hasattr(processor, "trajectory_assets"):
            asset = {role: file_reference(path) for role, path in processor.trajectory_assets().items()}
            asset["native_cpu_count"] = processor.num_cpu_cores
        else:
            asset = file_reference(processor.haddock3_bin) if hasattr(processor, "haddock3_bin") else None

        def transform():
            result = processor.transform_scores(scores, input_role=input_role)
            sidecars = {}
            for records in (result.derived_structures or {}).values():
                for record in records:
                    for path in (record.receipt, record.native_receipt):
                        if path is not None:
                            sidecars[str(path)] = self.data.put(path.read_bytes(), NATIVE_STRUCTURE_BYTES_CODEC)
            return {
                "scores": snapshot_scores(result, self.data), "sidecars": sidecars,
                "bank": processor.snapshot_trajectory_state(binding=self.identity.digest),
                "site": resolve_runtime_context().current_run_state.dynamic_binding_site,
            }

        delivered = self._record("native_predocker", (
            resolve_runtime_context().current_run_state.step, self.stages.current_stage, self.stages.execution_setting.evaluator,
            processor.alias, input_role, parent, site, asset,
        ), transform, references=(parent,))
        for path, reference in delivered["sidecars"].items():
            if Path(path).read_bytes() != self.data.get(reference, NATIVE_STRUCTURE_BYTES_CODEC):
                raise ContractConflict(f"Predocker sidecar changed: {path}")
        result = self._restore_scores(delivered["scores"])
        processor.restore_trajectory_state(delivered["bank"], binding=self.identity.digest)
        resolve_runtime_context().current_run_state.dynamic_binding_site = delivered["site"]
        return result

    def call(self, phase, function, args, kwargs):
        if phase != "prediction":
            # Decisions, stage transactions and draw consumption run on the
            # restored graph. Only producers of external results are journaled.
            return function(*args, **kwargs)
        return self._prediction(function, *args, **kwargs)

    def _prediction(self, function, evaluator, inputs, runtime_config, **kwargs):
        from astrolabe.evaluators.evidence import observe_evaluation_inputs
        from astrolabe.runtime.execution_audit import _json_value
        from dataclasses import replace
        from .default_confidence import DEFAULT_CONFIDENCE_RAW_CODEC, write_default_confidence_pointer
        from .native_core_prediction import TypedFoldingInputs, TYPED_FOLDING_INPUT_CODEC, store_core_conditions
        from .native_prediction import FOLDING_INPUT_CODEC
        from .native_scores import snapshot_scores

        journal = resolve_runtime_context().components.evaluation_journal
        observations = observe_evaluation_inputs(inputs)
        conditions = {name: fold.conditions for name, fold in inputs.items() if fold.conditions}
        folding = self.data.put({
            name: replace(fold, conditions=()) if fold.conditions else fold for name, fold in inputs.items()
        }, FOLDING_INPUT_CODEC)
        if conditions:
            folding = self.data.put(TypedFoldingInputs(folding, store_core_conditions(self.data, conditions)),
                                    TYPED_FOLDING_INPUT_CODEC)
        ordinal = self._ordinals.get("native_prediction", 0)
        # Dummy can write its CPU control structure. Give each invocation an
        # immutable address even when a rejected stage reuses a step number.
        runtime_config = dict(runtime_config, _trajectory_coordinate_slot=str(
            self.root_dir / "coordinates" / self.runtime._work / str(ordinal)
        ))
        begin = len(journal.invocations)
        kind = str(self.args.evaluator.evaluator_terms[evaluator.alias]["_type"]).lower()

        def produce(recovery=None):
            if kind in _NATIVE_EVALUATORS:
                kwargs["confidence_data"] = self.data
            run_id = journal.run_id
            if recovery is not None:
                contract = evaluator.core_contract
                if contract is None or not contract.deterministic_recovery:
                    raise ValueError(f"Evaluator {evaluator.alias!r} does not declare deterministic recovery")
                journal.run_id = f"{run_id}::reevaluation-of-{recovery['original_attempt']}"
            try:
                scores = function(evaluator, inputs, runtime_config, **kwargs)
            finally:
                journal.run_id = run_id
            invocations = _json_value(journal.invocations[begin:])
            if recovery is not None:
                invocations = [dict(item, recovery=recovery) for item in invocations]
                journal.invocations[begin:] = invocations
            return {"scores": snapshot_scores(scores, self.data), "invocations": invocations,
                    "result_source": "original" if recovery is None else "explicit_reevaluation"}

        result, scores = self._record("native_prediction", (
            evaluator.alias, kwargs["step"], kwargs["detail"], self.stages.current_stage,
            journal.current_execution_stage, _json_value(observations), folding,
            runtime_config.get("generated_structure_records"),
        ), produce, references=(folding,), reevaluate=produce,
            consume=lambda payload: (payload, self._restore_scores(payload["scores"])))
        if len(journal.invocations) == begin:
            journal.invocations.extend(result["invocations"])
        # A pointer becomes visible only after Runtime commits the score and Raw closure.
        for reference in dict.fromkeys(getattr(scores, "default_confidence_raws", {}).values()):
            raw = self.data.get(reference, DEFAULT_CONFIDENCE_RAW_CODEC)
            write_default_confidence_pointer(Path(self.args.out_dir), reference, raw, store="trajectory")
        return scores

    def ordinary_proposal(self, binding, prepared, scores, mutator, produce):
        """Freeze one already prepared alias request, then hand its reply to the original apply."""
        from astrolabe.mutators.proposal_batch import OrdinaryProposalComputation
        from astrolabe.core.mutation_budget import current_mutation_count
        from astrolabe.core.proposal_input_files import file_stamp, observe_proposal_input_files
        from .native_scores import snapshot_scores
        from .portable_native_state import NUMERIC_TREE_CODEC, read_numeric_tree

        def coordinate_stamps(value):
            if isinstance(value, Mapping):
                for name, item in value.items():
                    if name in {"pdb_path", "structure_path"} and isinstance(item, (str, Path)):
                        yield file_stamp(item)
                    else:
                        yield from coordinate_stamps(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from coordinate_stamps(item)

        input_files = tuple(dict.fromkeys(coordinate_stamps(prepared)))
        projection = self.data.put(prepared, NUMERIC_TREE_CODEC)
        evidence = snapshot_scores(scores, self.data)
        budget = current_mutation_count(alias=binding.alias, maximum=getattr(mutator, "max_mutations", None))
        joint = binding.implementation == "rfd4"

        def compute():
            with observe_proposal_input_files() as observed:
                value = produce()
            files = tuple(dict.fromkeys((*input_files, *observed.values())))
            if any(file_stamp(stamp[0]) != stamp for stamp in files):
                raise ContractConflict("An external proposal input changed during the ordinary proposal")
            generated = {}
            cache_hit = None
            sequence_evidence = None
            if joint and value.output is not None and mutator.output_kind == "sequence_only":
                _, native = value.output
                sequence_evidence, cache_hit = native.request_digest, native.cache_hit
            elif joint and value.output is not None:
                attempt = f"{binding.step}:{binding.alias}"
                generated[attempt], cache_hit = self._publish_ordinary_generation(
                    mutator, prepared, value.output, attempt,
                )
            result = ({"output": None, "requests": value.requests, "infeasible": value.infeasible}
                      if joint else asdict(value))
            return {"result": self.data.put(result, NUMERIC_TREE_CODEC), "files": files,
                    "generated": generated, "cache_hit": cache_hit, "sequence_evidence": sequence_evidence}

        from astrolabe.mutators.random_substitution import RandomSubstitutionMutator
        from astrolabe.runtime.model_execution import execution_mode
        from .ordinary_mcmc_recovery import issue_scope

        private_mcmc = (type(mutator) is RandomSubstitutionMutator and binding.phase == "primary"
                        and mutator.predocker is None and execution_mode() == "daemon")
        record = self._record("native_proposal", (asdict(binding), budget, projection, evidence, input_files),
                              compute, references=(projection, evidence),
                              issue_scope=issue_scope if private_mcmc else None)
        for expected in record["files"]:
            if file_stamp(expected[0]) != expected:
                raise ContractConflict(f"External proposal input changed: {expected[0]}")
        result = read_numeric_tree(self.data, record["result"])
        if record.get("sequence_evidence") is not None:
            result["output"] = mutator.restore_sequence_evidence(
                prepared, record["sequence_evidence"], record["cache_hit"],
            )
        generated = record.get("generated", {})
        if generated:
            from astrolabe.mutators.rfd4_types import GeneratedStructure

            (attempt, (index, _, _)), = generated.items()
            native = self._verify_generated(generated)[attempt]
            source = prepared.get("structure_path") or str(scores.complex_paths[native.assembly])
            if Path(source).read_bytes() != bytes.fromhex(prepared["input_hex"]):
                raise ContractConflict("RFD4 prepared source differs from its accepted coordinates")
            directory = Path(index).parent
            request = mutator.restore_prepared_request(prepared, source, manifest_path=directory / "rfd4.backend.json")
            result["output"] = (request, GeneratedStructure(
                str(directory / "rfd4.generated.cif"), str(directory / "rfd4.annotated.cif"),
                str(directory / "rfd4.backend.json"), native.sequences, native.request_digest,
                native.structure_digest, record["cache_hit"],
            ))
            self._retained_generation.update(generated)
        return OrdinaryProposalComputation(**result)

    def _publish_ordinary_generation(self, mutator, prepared, output, attempt):
        from .generated_structure import publish_generated_structure

        request, generated = output
        if request != mutator.restore_prepared_request(prepared, request.structure_path,
                                                       manifest_path=generated.manifest_path):
            raise ContractConflict("RFD4 result belongs to a different prepared request")
        result, staged = mutator._decode_generated(request, generated)
        runtime_context = resolve_runtime_context()
        sequences = {
            name: staged[id(segment)][1] for name, segment in runtime_context.design_state.segments.items()
            if id(segment) in staged
        }
        index = publish_generated_structure(
            result, Path(runtime_context.runtime_resources.out_dir) / "generated_structures", attempt=attempt,
        )
        return self._bind_generated(result, sequences, seed=request.seed, attempt=attempt,
                                    index_path=index), generated.cache_hit

    def _snapshot_lookahead(self, prepared):
        from .native_scores import snapshot_scores

        results, input_files = prepared
        payload = {"input_files": input_files}
        if isinstance(results, Exception):
            if type(results).__module__ != "builtins":
                raise TypeError("Cannot persist an external Evaluator exception") from results
            payload["error"] = (type(results).__name__, results.args)
        else:
            payload["scores"] = [snapshot_scores(item, self.data) for item in results]
        return payload

    def _restore_lookahead(self, payload):
        if "error" in payload:
            name, args = payload["error"]
            error_class = getattr(builtins, name, None)
            if not isinstance(error_class, type) or not issubclass(error_class, (OSError, ValueError, TypeError, KeyError)):
                raise ValueError(f"Unsupported durable lookahead error class {name!r}")
            results = error_class(*args)
        else:
            results = [self._restore_scores(blob) for blob in payload["scores"]]
        return results, tuple(tuple(stamp) for stamp in payload["input_files"])

    def proposal_lookahead(self, function, work_items):
        from astrolabe.evaluators.evidence import observe_evaluation_inputs
        from astrolabe.runtime.execution_audit import _json_value

        journal = resolve_runtime_context().components.evaluation_journal
        begin = len(journal.invocations)

        def produce():
            prepared = self._snapshot_lookahead(function(work_items))
            return {"prepared": prepared, "invocations": _json_value(journal.invocations[begin:])}

        result = self._record("native_proposal_lookahead", [
            (item.step, item.stage, item.evaluator_alias, item.oligo_names, item.detail,
             _json_value(observe_evaluation_inputs(item.inputs)))
            for item in work_items
        ], produce)
        if len(journal.invocations) == begin:
            journal.invocations.extend(result["invocations"])
        return self._restore_lookahead(result["prepared"])

    def proposal_refill(self, function, parent, scores, step):
        from astrolabe.mutators.state_protocol import file_reference, validate_reference
        from astrolabe.core.proposal_input_files import (
            file_stamp, observe_proposal_input_file, observe_proposal_input_files,
        )
        from .native_scores import snapshot_scores
        from .portable_native_state import NUMERIC_TREE_CODEC, read_numeric_tree

        if self.supply.prefetch is not None:
            self.supply.prefetch.require_verified()

        def produce():
            self._generated = {}
            try:
                with observe_proposal_input_files() as observed:
                    batch = function()
                generated = self._generated
            finally:
                self._generated = None
            input_files = tuple(observed.values())
            if any(file_stamp(stamp[0]) != stamp for stamp in input_files):
                raise ContractConflict("An external proposal input changed while preparing the batch")
            receipt = batch[0]
            paths = {
                path for call in receipt["proposal_calls"]
                for binding in call["structures"].values()
                for role in ("source", "prepared", "path") if (path := binding.get(role))
            }
            return {
                "batch": self.data.put(batch, NUMERIC_TREE_CODEC),
                "banks": self._bank_states(),
                "coordinates": [file_reference(path) for path in sorted(paths)],
                "input_files": input_files,
                "generated": generated,
                "mutators": self._mutator_states(),
            }

        from astrolabe.design.decision_policy import rejection_supply_binding

        # Bind a new refill to its completed decisions. A restored prepared batch
        # is consumed by the existing supply cursor and never reweighted.
        binding = rejection_supply_binding()
        request = (step, parent, snapshot_scores(scores, self.data))
        if binding is not None:
            request = (*request, binding)
        result = self._record("native_proposal_batch", request, produce)
        for reference in result["coordinates"]:
            validate_reference(reference)
        for expected in result["input_files"]:
            stamp = tuple(expected)
            if file_stamp(stamp[0]) != stamp:
                raise ContractConflict(f"External proposal input changed since the recorded refill: {stamp[0]}")
            observe_proposal_input_file(stamp[0])
        self._restore_banks(result["banks"])
        self._restore_mutators(result["mutators"])
        generated = result["generated"]
        self._verify_generated(generated)
        self._retained_generation.update(generated)
        return read_numeric_tree(self.data, result["batch"])

    def _mutator_states(self):
        return {
            alias: mutator.snapshot_state(binding=self.identity.digest).to_dict()
            for alias, mutator in resolve_runtime_context().components.mutators.items()
            if getattr(mutator, "proposal_kind", None) in {"rfd4", "vdm_ligand"}
        }

    def _restore_mutators(self, states):
        mutators = resolve_runtime_context().components.mutators
        for alias, state in states.items():
            mutators[alias].restore_state(state, binding=self.identity.digest)

    def bind_generated_proposal(self, result, segment_sequences, *, seed, attempt, index_path):
        """Keep the published coordinates and the actual candidate in the same refill receipt."""
        if self._generated is None:
            raise RuntimeError("Generated candidate is outside its durable proposal operation")
        self._generated[attempt] = self._bind_generated(
            result, segment_sequences, seed=seed, attempt=attempt, index_path=index_path,
        )

    def _bind_generated(self, result, segment_sequences, *, seed, attempt, index_path):
        from dataclasses import replace
        from .generated_structure import bind_generated_structure
        from .reference_codecs import LegacyFileBytesCodec
        from .types import Dependency, Proposal, Sample, key_for, manifest

        translated = self.context.capture_candidate(assemblies=self.stages.all_oligos, data=self.data)
        if translated.system != self.system:
            raise ContractConflict("Generated proposal no longer belongs to the declared topology")
        original = translated.candidate
        variables = {variable.segment_name: variable.identity for variable in translated.variables}
        sequences = {variables[name]: sequence for name, sequence in segment_sequences.items()}
        proposed = self.system.edit(original, tuple(
            replace(assignment, value=replace(assignment.value, tokens=tuple(sequences[assignment.variable])))
            for assignment in original.assignments if assignment.variable in sequences
        ), data=self.data)
        protocol = key_for("astrolabe.ordinary-trajectory.generated/v1")
        sample = Sample(protocol, result.assembly, int(seed), attempt)
        request = key_for(result.generated.request_digest)
        artifact = bind_generated_structure(
            result, data=self.data, system=self.system, base=original, proposed=proposed, sample=sample,
            inputs=manifest((Dependency("native-request", request),)),
        )
        proposal = Proposal(key_for((original.identity, proposed.identity, artifact.identity)), (original.identity,),
                            original.identity, proposed, (), protocol, (artifact,))
        index = self.data.put(index_path.read_bytes(), LegacyFileBytesCodec())
        return str(index_path), proposal, index

    def generated_publication(self, result, *, attempt):
        generated = {attempt: self._retained_generation[attempt]}
        native = self._verify_generated(generated)[attempt]
        index = Path(generated[attempt][0])
        if (native.assembly != result.assembly
                or native.chains != result.chains or native.sequences != result.generated.sequences
                or native.request_digest != result.generated.request_digest
                or native.structure_digest != result.generated.structure_digest
                or Path(result.generated.structure_path) != index.parent / "rfd4.generated.cif"):
            raise ContractConflict("Applied RFD4 result differs from the durable joint proposal")
        return index

    def _verify_generated(self, generated):
        from .generated_structure import read_generated_structures
        from .reference_codecs import LegacyFileBytesCodec

        records = {}
        for attempt, (index_path, proposal, index_content) in generated.items():
            record, = read_generated_structures(proposal, self.data)
            if record.sample.index != attempt:
                raise ContractConflict("Generated proposal attempt differs from its native sample")
            index = Path(index_path)
            codec = LegacyFileBytesCodec()
            if index.read_bytes() != self.data.get(index_content, codec):
                raise ContractConflict(f"Generated proposal index changed: {index}")
            for name, ref in (
                ("rfd4.generated.cif", record.generated_cif),
                ("rfd4.annotated.cif", record.annotated_input),
                ("rfd4.backend.json", record.metadata),
            ):
                if (index.parent / name).read_bytes() != self.data.get(ref, codec):
                    raise ContractConflict(f"Generated proposal artifact changed: {name}")
            records[attempt] = record
        return records

    def _snapshot(self):
        from astrolabe.runtime.execution_audit import _json_value
        from .native_flow import _project, _translate
        from .native_scores import snapshot_scores
        from .portable_native_state import DECISION_STATE_CODEC, NUMERIC_TREE_CODEC, snapshot_decision_state

        translated = _translate(self.stages, self.data)
        if translated.system != self.system:
            raise ValueError("Ordinary trajectory changed its declared topology")
        runtime_context = resolve_runtime_context()
        journal = runtime_context.components.evaluation_journal
        state = {
            "candidate": translated.candidate,
            "step": runtime_context.current_run_state.step,
            "stage": self.stages.current_stage, "last_stage": self.stages.last_stage,
            "stage_references": {
                name: snapshot_scores(scores, self.data)
                for name, scores in self.stages.stage_entry_reference_scores.items()
            },
            "current": snapshot_scores(self.current, self.data),
            "decisions": self.data.put(snapshot_decision_state(self.decisions, self.data), DECISION_STATE_CODEC),
            "supply": self.data.put(None if self.supply is None else self.supply.checkpoint(self.current),
                                    NUMERIC_TREE_CODEC),
            "generated_structure_records": self.runtime_config.get("generated_structure_records", {}),
            "accepted_generated_structures": self.runtime_config.get("accepted_generated_structures", {}),
            "banks": self._bank_states(),
            "dynamic_binding_site": runtime_context.current_run_state.dynamic_binding_site,
            "mutators": self._mutator_states(),
            "audit": _json_value({name: getattr(journal, name) for name in (
                "invocations", "transitions", "cache_reuses", "observation_errors",
            )}),
        }
        if self.decisions.sequence_dedup is not None:
            state["sequence_dedup"] = self.decisions.sequence_dedup.totals()
        gate = self.stages.snapshot_transition_gate(lambda scores: snapshot_scores(scores, self.data))
        if gate is not None:
            state["transition_gate"] = gate
        if self._retained_generation:
            receipt = None if self.supply is None else self.supply.receipt
            records = (receipt or {}).get("candidates", ())
            ready = {item["attempt"] for candidate in records for item in candidate["generated"].values()}
            self._retained_generation = {
                attempt: value for attempt, value in self._retained_generation.items()
                if attempt in ready or (
                    value[1].candidate == translated.candidate
                    and (self.supply is not None or attempt.partition(":")[0] == str(self.decisions.last_accepted))
                )
            }
            state["generated"] = self._retained_generation
        reference = self.data.put(state, design_codec)
        self.runtime.save(f"trajectory/state/{reference.identity.digest}", state)
        self._live = _project(self.current, translated, self.data, self.decisions,
                              self.stages, self.runtime.history, checkpoint=reference)
        return self._live

    def _restore(self, parent, *, final=False):
        from .portable_native_state import DECISION_STATE_CODEC, read_numeric_tree, restore_decision_state

        if parent == self._live:
            return
        checkpoint, = (dep.identity for dep in parent.assessment.inputs.dependencies
                       if dep.role == "trajectory-state")
        state = self.runtime.load(f"trajectory/state/{checkpoint.digest}")
        if (state is None or self.data.put(state, design_codec).identity != checkpoint
                or state["candidate"] != parent.candidate):
            raise ContractConflict("Ordinary trajectory predecessor checkpoint is missing or inconsistent")
        record = self.data.get(state["decisions"], DECISION_STATE_CODEC)
        decisions = restore_decision_state(record, self.data, self.root_dir, preserve_paths=True)
        if self.scientific_context.dedup_policy.enabled:
            from .sequence_dedup import SequenceDeduplication

            decisions.sequence_dedup = SequenceDeduplication.from_decisions(
                decisions, **state.get("sequence_dedup", {}),
            )
        accepted = next(item.value for item in record.evaluation_scores if item.step == record.last_accepted)
        current = (decisions.evaluation_results[record.last_accepted] if state["current"] == accepted
                   else self._restore_scores(state["current"]))
        stage_refs = {name: self._restore_scores(blob) for name, blob in state["stage_references"].items()}
        runtime_context = resolve_runtime_context()
        self._restore_banks(state["banks"])
        runtime_context.current_run_state.dynamic_binding_site = state["dynamic_binding_site"]
        self._restore_mutators(state["mutators"])
        generated = state.get("generated", {})
        self._verify_generated(generated)
        self._retained_generation = dict(generated)
        self.context.apply_candidate(parent.candidate, data=self.data)
        runtime_context.current_run_state.step = state["step"]
        self.stages.restore_trajectory_stage(
            state["stage"], state["last_stage"], stage_refs,
            transition_gate=state.get("transition_gate"), restore_scores=self._restore_scores,
        )
        runtime_context.components.decisions = decisions
        self.decisions, self.current = decisions, current
        supply = read_numeric_tree(self.data, state["supply"])
        if self.supply is not None:
            self.supply.restore_checkpoint(supply, current, final=final)
        elif supply is not None:
            raise ContractConflict("This trajectory checkpoint has a different proposal supply")
        self.runtime_config.clear()
        self.runtime_config.update(self._runtime_defaults)
        self.runtime_config["generated_structure_records"] = state["generated_structure_records"]
        self.runtime_config["accepted_generated_structures"] = state.get("accepted_generated_structures", {})
        for name, values in state["audit"].items():
            setattr(runtime_context.components.evaluation_journal, name, values)
        self._live = parent

    @property
    def revision(self):
        return resolve_runtime_context().current_run_state.step

    def root(self, candidate, runtime):
        self._ordinals = {}
        from .native_flow import NativeInitializationRequest, initialize_optimization
        context = self.decision_candidate_context()
        if candidate != context.candidate:
            raise ContractConflict("Durable root differs from its initial candidate")
        scores = self.admit_scores(self.initial_loader(), context)
        result = initialize_optimization(NativeInitializationRequest(self.scientific_context, scores))
        self.decisions, self.current = result.decisions, result.scores
        return self._snapshot()

    def perform(self, work, runtime):
        from .types import Continuation, TrialOutcome

        parent, = work.parents
        self._restore(parent)
        self._ordinals = {}
        from .native_flow import NativeStepRequest, advance_optimization
        result = advance_optimization(NativeStepRequest(
            self.scientific_context, self.current, self.decisions, int(work.sample.index)))
        self.current = result.scores
        successor = self._snapshot()
        children = () if result.duplicate_exhausted else (successor,)
        return TrialOutcome(work.identity, "completed", (), children, (),
                            Continuation(successor, result.stop_reason))

    def optimize(self, loss, stages, runtime_config, *, initial_loader):
        from .coordinator import run
        from .legacy import LegacyContext
        from .native_flow import _ACTIVE, _write_execution_summary
        from .successor_search import AcceptedSuccessorPolicy

        self.loss, self.stages, self.runtime_config = loss, stages, runtime_config
        # Pipeline settings are reconstructed from the verified configuration.
        # Trial-local selector, mutation and gate scratch state is rebuilt by
        # its producer before the next consumer, rather than checkpointed.
        self._runtime_defaults = dict(runtime_config)
        runtime_context = resolve_runtime_context()
        for processor in runtime_context.components.predockers.values():
            processor.seed_trajectory_bank(self.args.seed)
        self.supply = None if _batch_settings(self.args.mutator) is None else runtime_context.components.proposal_supply
        if self.supply is None:
            proposals = runtime_context.components.ordinary_mutation_proposals
            proposals.journal = self
        if self.supply is not None and self.supply.prefetch is not None:
            self.supply.prefetch.journal = self.prefetch_journal
        from .native_flow import (
            NativeScientificContext, _trajectory_callback_buffer,
            _flush_exit_barrier,
        )
        self.initial_loader = initial_loader
        self.decisions = self.current = None
        self.context = LegacyContext()
        for mutator in runtime_context.components.mutators.values():
            declare = getattr(mutator, "declare_variable_topology", None)
            if callable(declare):
                declare()
        translation = self.context.capture_candidate(assemblies=stages.all_oligos, data=self.data)
        self.system = translation.system
        if any(domain.length_bounds is not None for domain in self.system.domains):
            from astrolabe.mutators.rfd4 import RFD4Mutator

            mutators = tuple(runtime_context.components.mutators.values())
            if len(mutators) != 1 or not isinstance(mutators[0], RFD4Mutator):
                raise ValueError("Ordinary variable-length recovery requires an exclusive RFD4 Mutator")
        policy = AcceptedSuccessorPolicy(rounds=max(0, int(self.args.steps) - 1), seed=int(self.args.seed))
        # Capture the trajectory-owned buffer only once setup can no longer
        # raise, so its reference is always balanced by the ``finally`` release.
        self.scientific_context = NativeScientificContext(
            self.args, loss, stages, runtime_config,
            self._owned_evaluation(self.pipeline.perform_evaluation),
            self._owned_evaluation(self.pipeline._evaluate_trajectory_proposal),
            proposal_buffer=_trajectory_callback_buffer(self.args, recoverable=True),
        )
        token = _ACTIVE.set(self)
        state = "failed"
        try:
            result = run(self.system, translation.candidate, self, policy, self.runtime)
            self._restore(result.selected[0], final=True)
            if self.supply is not None:
                self.supply.shutdown()
            self.decisions.dump_results(Path(self.args.out_dir), incremental=False)
            # Flush archival writes before recording the terminal state; a
            # background failure must not be reported as a completed run.
            from astrolabe.evaluators.async_io import flush_default_writer
            flush_default_writer()
            state = "completed"
            return self.current
        except (BlobUnavailable, FileNotFoundError) as error:
            raise RecoveryDataUnavailable(
                f"trajectory {self.root_dir}, work {self.runtime._work or 'accepted boundary'}", error,
            ) from error
        finally:
            _ACTIVE.reset(token)
            try:
                if state == "completed" or not self.previously_completed:
                    try:
                        _write_execution_summary(
                            self.args, self.runtime, state=state, recovery="durable", decisions=self.decisions,
                        )
                    except Exception:
                        logging.exception("Could not write ordinary trajectory execution summary")
            finally:
                _flush_exit_barrier()
