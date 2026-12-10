"""Verified native scalar reductions for one stage's Evaluator selection."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import warnings

from astrolabe.core.folding_input import ProteinChain, snapshot_folding_inputs
from astrolabe.evaluators.contract import CoreProjectionRejected, EvaluationRequest


@dataclass(frozen=True)
class EvaluatorScalarContract:
    backend: str
    implementation: tuple[str, str]
    sample_id: str | None
    reduction: str
    # Public name, native scalar name, unit, common metric definition.
    metrics: tuple[tuple[str, str, str, str], ...]


# These are output contracts, not the old Scores field vocabulary. ESMFold
# publishes one prediction. ESMFold2's _job_result chooses decoded[0]; retain
# that native selection even when the diffusion batch contains more samples.
SCALAR_CONTRACTS = {
    "dummy": EvaluatorScalarContract(
        "dummy", ("astrolabe.evaluators.dummy", "DummyEvaluator"),
        None, "configured CPU control scalar (no model sample)",
        (("plddt", "plddt", "fraction", "configured Dummy control pLDDT"),),
    ),
    "esmfold": EvaluatorScalarContract(
        "esmfold", ("astrolabe.evaluators.esmfold", "ESMFoldEvaluator"),
        "prediction", "single native prediction",
        (("plddt", "plddt_mean", "fraction", "ESMFold native mean_plddt"),
         ("ptm", "ptm", "fraction", "native predicted TM score")),
    ),
    "esmfold2": EvaluatorScalarContract(
        "esmfold2", ("astrolabe.evaluators.esmfold2", "ESMFold2Evaluator"),
        "diffusion:0", "first native decoded diffusion sample",
        (("plddt", "plddt_mean", "fraction", "ESMFold2 native mean token pLDDT"),
         ("ptm", "ptm", "fraction", "native predicted TM score")),
    ),
}


def evaluator_aliases(value):
    """Resolve one stage selection without interpreting a result as membership."""
    from omegaconf import ListConfig

    values = list(value) if isinstance(value, (list, tuple, ListConfig)) else [value]
    if any(not isinstance(alias, str) or not alias.strip() for alias in values):
        raise ValueError("evaluator selection requires a nonempty alias or a list of aliases")
    if len(set(values)) != len(values):
        raise ValueError(f"evaluator selection contains duplicate aliases: {values}")
    return tuple(values)


def optional_members(value, aliases, *, stage):
    from omegaconf import ListConfig

    if value is None:
        return ()
    if not isinstance(value, (list, tuple, ListConfig)):
        raise ValueError(f"stages.{stage}.optional_evaluators must be a list of selected aliases")
    optional = evaluator_aliases(value)
    if optional and (len(aliases) < 2 or set(optional) - set(aliases) or set(optional) == set(aliases)):
        raise ValueError(f"stages.{stage}.optional_evaluators must be a proper subset of a multi-Evaluator selection")
    return optional


def configured_group_backends(section, aliases, *, stage):
    """Use the factory's effective backend settings, not just the type label."""
    from astrolabe.config.component_config import merge_component_config
    from astrolabe.runtime.model_execution import ExecutionMode, execution_mode

    terms = section.get("evaluator_terms") or {}
    backends = {}
    for alias in aliases:
        if terms.get(alias) is None:
            raise ValueError(f"stages.{stage}: undefined/disabled Evaluator {alias!r}")
        if not isinstance(terms[alias], Mapping):
            raise ValueError(f"evaluator.evaluator_terms.{alias}: expected a backend mapping")
        backend = str(terms[alias].get("_type", "")).strip().lower()
        backends[alias] = backend
        if backend == "esmfold":
            conf = merge_component_config(section, backend, terms[alias], family="evaluator")
            mode_value = conf.get("execution_mode")
            mode = execution_mode(conf.get("execution") if mode_value is None else mode_value)
            if (mode is not ExecutionMode.IN_PROCESS
                    or conf.get("model_name", "esmfold_3B_v1") != "esmfold_3B_v1"
                    or str(conf.get("device") or "cuda").split(":")[0] != "cuda"):
                raise ValueError(f"stages.{stage}/{alias}: multi-Evaluator ESMFold1 qualified only for "
                                 "esmfold_3B_v1, in_process CUDA; other weights/modes lack native group receipts")
    return backends


class ConfirmedMemberFailure(RuntimeError):
    """An identified group member could not produce its requested output."""


@contextmanager
def member_failure_boundary(member, request):
    """Do not infer a native request outcome from a Python/transport I/O error."""
    try:
        yield
    except FileExistsError as exc:
        from astrolabe.design.runtime import outcome_is_unknown
        from astrolabe.evaluators.dummy import DummyEvaluator

        # The synchronous CPU control's required directory is an existing
        # regular file. The reported OS path must be that exact configured
        # destination. A failed model reply, journal write or other filesystem
        # error is not proof that an external request failed.
        if type(member) is not DummyEvaluator or not member._write_structure or outcome_is_unknown(exc):
            raise
        directory = member._structure_dir
        if (directory is None or exc.filename is None or Path(exc.filename) != directory
                or not directory.is_file()
                or request.runtime_config.get("_trajectory_coordinate_slot")
                or request.runtime_config.get("proposal_supply_slot")):
            raise
        raise ConfirmedMemberFailure(
            f"{member.alias}, request {request.request_id}: {type(exc).__name__}: {exc}"
        ) from exc


def scalar_aggregation_plan(backends, *, stage, warn=True):
    """Freeze expected membership before constructing or dispatching models."""
    if len(backends) < 2:
        raise ValueError("A multi-Evaluator plan requires at least two aliases")
    if "evaluator_mean" in backends or any("+" in alias for alias in backends):
        raise ValueError(f"stages.{stage}: group member aliases cannot use the aggregate name evaluator_mean or '+' separator")
    unknown = {alias: name for alias, name in backends.items() if name not in SCALAR_CONTRACTS}
    contracts = {alias: SCALAR_CONTRACTS[name] for alias, name in backends.items() if name in SCALAR_CONTRACTS}
    metrics = {}
    incompatible = []
    for alias, contract in contracts.items():
        for metric, _native, unit, definition in contract.metrics:
            if metric in metrics and metrics[metric][1:] != (unit, definition):
                incompatible.append(metric)
            metrics.setdefault(metric, ([], unit, definition))[0].append(alias)
    if unknown:
        raise ValueError(f"stages.{stage}: no qualified scalar membership or reduction for {unknown}")
    if any(contract.backend == "esmfold2" for contract in contracts.values()):
        raise ValueError(f"stages.{stage}: ESMFold2 diffusion sample selection and multi-source Loss have not been qualified together")
    if incompatible:
        raise ValueError(f"stages.{stage}: incompatible/unverified native metric definitions for "
                         f"{sorted(set(incompatible))}; no cross-backend averaging is dispatched")
    if warn:
        overlaps = {name: aliases for name, (aliases, _unit, _definition) in metrics.items() if len(aliases) > 1}
        warnings.warn(
            f"stages.{stage}: multi-Evaluator aliases={list(backends)}; "
            f"possible scalar means={overlaps}; native reductions="
            f"{ {alias: contract.reduction for alias, contract in contracts.items()} }; "
            "equal weight per expected Evaluator after its native sample reduction; "
            "missing expected sources make the aggregate unavailable. "
            "other objects and unqualified non-scalar metrics are unsupported",
            UserWarning, stacklevel=2,
        )
    return contracts


def native_current_slot_members(backends):
    """The staged lane is not permission to prepare speculative sibling inputs."""
    return len(backends) == 2 and all(backend == "esmfold" for backend in backends)


class EvaluatorGroup:
    """A stage selection using existing model owners and the Core request path."""

    @property
    def supports_candidate_input_preparation(self):
        # This is qualification of the group, not the union of its members.
        return all(contract.backend == "dummy" for contract in self.contracts.values())

    @property
    def supports_current_proposal_slot(self):
        return self.supports_candidate_input_preparation or native_current_slot_members(
            tuple(contract.backend for contract in self.contracts.values())
        )

    def __init__(self, evaluators, backends, *, stage):
        self.stage = stage
        self.optional = ()
        self.dependencies = {}
        self.contracts = scalar_aggregation_plan(backends, stage=stage)
        self.evaluators = evaluators
        self.aliases = tuple(backends)
        self.alias = "+".join(self.aliases)
        missing = [alias for alias in self.aliases if alias not in evaluators]
        if missing:
            raise ValueError(f"stages.{stage}: undefined/disabled Evaluators {missing}")

    @classmethod
    def from_instances(cls, evaluators, aliases, *, stage):
        implementations = {contract.implementation: name for name, contract in SCALAR_CONTRACTS.items()}
        backends = {}
        for alias in aliases:
            if alias not in evaluators:
                raise ValueError(f"stages.{stage}: unknown/disabled evaluator alias {alias!r}")
            member_type = type(evaluators[alias])
            backends[alias] = implementations.get((member_type.__module__, member_type.__name__))
        return cls(evaluators, backends, stage=stage)

    def evaluate(self, inputs, runtime_config=None, *, dispatch=None, score_capture=None):
        from astrolabe.evaluators.evidence import attach_evaluation_records, observe_evaluation_inputs
        from astrolabe.evaluators.scores import Scores

        source = snapshot_folding_inputs(inputs)
        if not source:
            raise ValueError("Multi-Evaluator evaluation requires at least one object")
        for state, fold in source.items():
            if (not fold.chains or fold.user_ccd
                    or fold.bonded_atom_pairs or fold.bonded_atom_pair_meta
                    or fold.cyclic_chain_ids or fold.cyclic_relative_patches or fold.constraint_ir
                    or any(not isinstance(chain, ProteinChain) or not chain.sequence
                           or chain.ptms or chain.templates or chain.unpaired_msa or chain.paired_msa
                           for chain in fold.chains)):
                raise ValueError(
                    f"stages.{self.stage}/{state}: multi-Evaluator scalar comparability is verified "
                    "only for unmodified protein sequences without additional conditions, MSA or templates"
                )
            for index, condition in enumerate(fold.conditions):
                if condition.required:
                    raise CoreProjectionRejected(
                        f"stages.{self.stage}/{state}: required condition {index} "
                        f"({condition.feature.value}) is unsupported by {self.aliases}"
                    )
        request = EvaluationRequest(source, runtime_config or {})
        if score_capture is not None:
            score_capture.issue(request, self.contracts, stage=self.stage)
        # Materialize only after all object/capability checks. Constructors and
        # model resources remain with the existing evaluator map.
        members = {}
        for alias, contract in self.contracts.items():
            member = self.evaluators[alias]
            implementation = (type(member).__module__, type(member).__name__)
            if implementation != contract.implementation or getattr(member, "alias", None) != alias:
                raise ValueError(f"{alias}: evaluator implementation/alias disagrees with verified {contract.backend} contract")
            if contract.backend == "esmfold" and (
                member._uses_daemon(member._model) or member._model_name != "esmfold_3B_v1"
                or str(member._device or "cuda").split(":")[0] != "cuda"
            ):
                raise ValueError(f"{alias}: actual ESMFold owner differs from qualified in-process CUDA model")
            if contract.backend == "esmfold":
                import torch
                if not torch.cuda.is_available():
                    raise ValueError(f"{alias}: multi-Evaluator native ESMFold1 CPU execution is not qualified")
            members[alias] = member
        results = {}
        failures = {}
        for alias, member in members.items():
            try:
                if dispatch is None:
                    with member_failure_boundary(member, request):
                        core = member.evaluate_core(request)
                    for receipt in core.condition_receipts:
                        if receipt.status == "skipped":
                            warnings.warn(f"{alias}/{request.request_id}: {receipt}", UserWarning)
                    result = core.scores
                    attach_evaluation_records(
                        result, observe_evaluation_inputs(source), invocation_id=request.request_id,
                        step=int(request.runtime_config.get("step", 0)),
                        committed_stage=self.stage, execution_stage=self.stage,
                        backend_alias=alias, evaluator_alias=alias,
                    )
                else:
                    result = dispatch(member, request)
            except ConfirmedMemberFailure as exc:
                if alias not in self.optional or score_capture is not None:
                    raise ConfirmedMemberFailure(
                        f"stages.{self.stage}/{alias}, request {request.request_id}: required member failed: {exc}"
                    ) from exc
                if alias in self.dependencies:
                    raise ConfirmedMemberFailure(
                        f"{alias}: optional Evaluator failed but is required by {self.dependencies[alias]}: {exc}"
                    ) from exc
                failures[alias] = str(exc)
                warnings.warn(f"stages.{self.stage}/{alias}: optional Evaluator failed: {exc}", UserWarning)
                continue
            if score_capture is not None:
                score_capture.member(alias, result)
            results[alias] = result
        aggregate = Scores.aggregate_evaluators(
            results, contracts=self.contracts, assemblies=tuple(source),
            request_id=request.request_id, stage=self.stage, failures=failures,
        )
        if score_capture is not None:
            score_capture.complete(aggregate)
        return aggregate
