"""Verified native scalar reductions for one stage's Evaluator selection."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

from astrolabe.core.folding_input import ProteinChain, snapshot_folding_inputs
from astrolabe.evaluators.contract import EvaluationRequest


@dataclass(frozen=True)
class EvaluatorScalarContract:
    backend: str
    implementation: tuple[str, str]
    sample_id: str
    reduction: str
    # Public name, native scalar name, unit, common metric definition.
    metrics: tuple[tuple[str, str, str, str], ...]


# These are output contracts, not the old Scores field vocabulary. ESMFold
# publishes one prediction. ESMFold2's _job_result chooses decoded[0]; retain
# that native selection even when the diffusion batch contains more samples.
SCALAR_CONTRACTS = {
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


def scalar_aggregation_plan(backends, *, stage, warn=True):
    """Freeze expected membership before constructing or dispatching models."""
    if len(backends) < 2:
        raise ValueError("A multi-Evaluator plan requires at least two aliases")
    unknown = {alias: name for alias, name in backends.items() if name not in SCALAR_CONTRACTS}
    contracts = {alias: SCALAR_CONTRACTS[name] for alias, name in backends.items() if name in SCALAR_CONTRACTS}
    metrics = {}
    incompatible = []
    for alias, contract in contracts.items():
        for metric, _native, unit, definition in contract.metrics:
            if metric in metrics and metrics[metric][1:] != (unit, definition):
                incompatible.append(metric)
            metrics.setdefault(metric, ([], unit, definition))[0].append(alias)
    if warn:
        overlaps = {name: aliases for name, (aliases, _unit, _definition) in metrics.items() if len(aliases) > 1}
        warnings.warn(
            f"stages.{stage}: multi-Evaluator aliases={list(backends)}; "
            f"possible scalar means={overlaps}; native reductions="
            f"{ {alias: contract.reduction for alias, contract in contracts.items()} }; "
            "equal weight per expected Evaluator after its native sample reduction; "
            "missing expected sources make the aggregate unavailable. "
            f"Uncertainty: unknown capabilities={unknown}; incompatible/unverified definitions={incompatible}; "
            "other objects and unqualified non-scalar metrics are unsupported",
            UserWarning, stacklevel=2,
        )
    if unknown:
        raise ValueError(
            f"stages.{stage}: unknown verified output capability/expected membership for {unknown}; "
            "multi-Evaluator execution supports only esmfold and esmfold2 protein scalars"
        )
    if incompatible:
        raise ValueError(f"stages.{stage}: incompatible/unverified native metric definitions for {sorted(set(incompatible))}; no cross-backend averaging is dispatched")
    return contracts


class EvaluatorGroup:
    """A stage selection using existing model owners and the Core request path."""

    supports_candidate_input_preparation = False

    def __init__(self, evaluators, backends, *, stage):
        self.stage = stage
        self.contracts = scalar_aggregation_plan(backends, stage=stage)
        self.evaluators = evaluators
        self.aliases = tuple(backends)
        self.alias = "+".join(self.aliases)
        missing = [alias for alias in self.aliases if alias not in evaluators]
        if missing:
            raise ValueError(f"stages.{stage}: undefined/disabled Evaluators {missing}")

    def evaluate(self, inputs, runtime_config=None, *, dispatch=None, score_capture=None):
        from astrolabe.evaluators.evidence import attach_evaluation_records, observe_evaluation_inputs
        from astrolabe.evaluators.scores import Scores

        source = snapshot_folding_inputs(inputs)
        if not source:
            raise ValueError("Multi-Evaluator evaluation requires at least one object")
        for state, fold in source.items():
            if (not fold.chains or fold.conditions or fold.user_ccd
                    or fold.bonded_atom_pairs or fold.bonded_atom_pair_meta
                    or fold.cyclic_chain_ids or fold.cyclic_relative_patches or fold.constraint_ir
                    or any(not isinstance(chain, ProteinChain) or not chain.sequence
                           or chain.ptms or chain.templates or chain.unpaired_msa or chain.paired_msa
                           for chain in fold.chains)):
                raise ValueError(
                    f"stages.{self.stage}/{state}: multi-Evaluator scalar comparability is verified "
                    "only for unmodified protein sequences without additional conditions, MSA or templates"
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
            members[alias] = member
        results = {}
        for alias, member in members.items():
            # Each member gets the same candidate, seeds and runtime values.
            # No model samples are redrawn and execution errors propagate.
            if dispatch is None:
                result = member.evaluate_core(request).scores
                attach_evaluation_records(
                    result, observe_evaluation_inputs(source), invocation_id=request.request_id,
                    step=int(request.runtime_config.get("step", 0)),
                    committed_stage=self.stage, execution_stage=self.stage,
                    backend_alias=alias, evaluator_alias=alias,
                )
            else:
                result = dispatch(member, request)
            if score_capture is not None:
                score_capture.member(alias, result)
            results[alias] = result
        aggregate = Scores.aggregate_evaluators(
            results, contracts=self.contracts, assemblies=tuple(source),
            request_id=request.request_id, stage=self.stage,
        )
        if score_capture is not None:
            score_capture.complete(aggregate)
        return aggregate
