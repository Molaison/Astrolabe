"""Request-local proposals with the ordinary trajectory's sampling order."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
from typing import TYPE_CHECKING
import uuid

import numpy as np

from astrolabe.core import global_config
from astrolabe.design.continuation import complete
from astrolabe.design.native_flow import native_call
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.design.runtime import ContractConflict, outcome_is_unknown
from astrolabe.design.types import key_for
from astrolabe.model_daemon import RequestOutcomeUnknown
from astrolabe.model_execution import NativeModelClient, capture_native_proposal_requests, kernel_handler
from astrolabe.mutator_config import MPNN_PROPOSAL_TYPES, PROPOSAL_ADAPTERS
from astrolabe.mutators.random_substitution import (
    PoreBlockingSubstitutionMutator, RandomSubstitutionMutator,
)
from astrolabe.mutators.utils import (
    propagate_evaluation_scores_to_protomers, state_conflict_diagnostics_enabled,
    state_conflict_output_path,
)
from astrolabe.mutators.x_mix import XMixMutator
from astrolabe.runtime_support import atomic_text_writer

if TYPE_CHECKING:
    from astrolabe.evaluators.scores import Scores


TRAJECTORY_PROPOSAL_PROTOCOL = "astrolabe-mutator-trajectory/1"
_CPU_FACTORY = "astrolabe.mutators.trajectory_proposal:trajectory_cpu_daemon_factory"


@dataclass(frozen=True)
class OrdinaryProposalBinding:
    """Position and working parent of one prepared ordinary alias request."""

    step: int
    stage: str | None
    accepted_revision: int | None
    slot: int
    alias: str
    implementation: str
    phase: str
    working_sequences: tuple[tuple[str, str], ...]
    pending_segments: tuple[tuple[str, str | None, tuple[tuple[int, str, str], ...]], ...]
    execution_stage: str | None
    evaluation_invocations: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreparedOrdinaryProposal:
    """Bind the prepared native inputs to one phase of the working proposal."""

    binding: OrdinaryProposalBinding
    features: object
    scores: Scores


@dataclass(frozen=True)
class OrdinaryProposalComputation:
    output: object
    requests: tuple
    infeasible: tuple[str, str] | None = None


@dataclass(frozen=True)
class _CPUProposalResult:
    output: object
    random_state: tuple


def _pending_segments(manager):
    return tuple(
        (manager.primary_names[key], segment.pending_sequence,
         tuple((int(i), str(old), str(new)) for i, old, new, *_ in segment.mutations or ()))
        for key, segment in manager.unique_segments.items()
    )


def sample_trajectory_proposal(request):
    """Advance a private copy of the caller's RNG after receiving frozen input."""
    if request.get("protocol") != TRAJECTORY_PROPOSAL_PROTOCOL:
        raise ValueError("Unsupported ordinary trajectory Mutator protocol")
    policy = request["policy"]
    if policy == "mcmc":
        rng = np.random.RandomState(0)
        rng.set_state(request["random_state"])
        mutations = [
            (name, mutation)
            for name, segment in request["segments"]
            for mutation in segment.sample_mutations(rng=rng)
        ]
        # Equal parent scores preserve Segment traversal and per-Segment entropy order.
        result = sorted(mutations, key=lambda item: item[1][-1])
        state = rng.get_state()
    elif policy == "xmix":
        rng = random.Random(0)
        rng.setstate(request["random_state"])
        result = XMixMutator._sample_sequences(
            request["features"], request["x_fraction"], request["residue_set"], rng,
        )
        state = rng.getstate()
    else:
        raise ValueError(f"Unknown ordinary trajectory proposal policy {policy!r}")
    return {
        "request_id": request["request_id"], "alias": request["alias"],
        "policy": policy, "result": result, "random_state": state,
    }


def trajectory_cpu_daemon_factory(settings):
    def load(_):
        return sample_trajectory_proposal, {
            "device": "cpu", "proposal_protocol": TRAJECTORY_PROPOSAL_PROTOCOL,
            "explicit_seed_only": True,
        }

    return kernel_handler(
        settings, load, torch_device="cpu",
        lifecycle={"backend": "mcmc_proposal", "resource": "cpu", "weights_loaded": False},
    )


class OrdinaryMutationProposals:
    """Adapt one ordinary alias invocation while preserving the existing stack."""

    def __init__(self, journal=None):
        self.cpu_client = None
        self.journal = journal

    def _compute_request(
        self, request: PreparedOrdinaryProposal, mutator, produce,
    ) -> OrdinaryProposalComputation:
        if self.journal is None:
            return produce()
        return self.journal.ordinary_proposal(
            request.binding, request.features, request.scores, mutator, produce,
        )

    def _request(self, alias, policy, payload, *, random_state) -> _CPUProposalResult:
        if self.cpu_client is None:
            self.cpu_client = NativeModelClient(
                "mcmc_proposal", _CPU_FACTORY, {}, poolable=False, explicit_seed_only=True,
            )
            global_config.components.resource_owner.add(self.cpu_client, "mutator.ordinary_cpu_proposals")
        client = self.cpu_client
        request_id = uuid.uuid4().hex
        reply = client.request({
            "protocol": TRAJECTORY_PROPOSAL_PROTOCOL, "request_id": request_id,
            "alias": alias, "policy": policy, "random_state": random_state, **payload,
        })
        if (not isinstance(reply, dict)
                or (reply.get("request_id"), reply.get("alias"), reply.get("policy"))
                != (request_id, alias, policy)
                or not {"result", "random_state"} <= reply.keys()):
            raise RequestOutcomeUnknown(f"Unverified ordinary Mutator reply for {request_id}")
        return _CPUProposalResult(reply["result"], reply["random_state"])

    def mutate(self, mutator, protomers, scores, runtime, *, slot, stage, accepted_revision):
        manager = global_config.design_state.segment_manager
        local = manager.sampling_copy(include_pending=True)
        requests = []
        phases = []
        compute = prepare = None
        budget = None
        kind = mutator.proposal_kind
        if kind not in PROPOSAL_ADAPTERS:
            raise ValueError(f"{mutator.alias!r} has no ordinary proposal adapter for {kind!r}")
        if type(mutator) in (RandomSubstitutionMutator, PoreBlockingSubstitutionMutator):
            policy = "mcmc"

            def prepare(protomers, scores, runtime):
                return mutator.prepare_mutation_input(protomers, scores, runtime, clear_segment_scores=False)

            def compute(features):
                mutator._project_probabilities(features, segments=local.segments)
                propagate_evaluation_scores_to_protomers(scores, runtime, segments=local.segments)
                sampled = self._request(mutator.alias, policy, {
                    "segments": tuple((local.primary_names[key], segment)
                                      for key, segment in local.unique_segments.items()),
                }, random_state=np.random.get_state())
                np.random.set_state(sampled.random_state)
                return sampled.output

            def apply(edits, _protomers, _scores, _runtime):
                nonlocal budget
                budget = mutator._stage_ranked_mutations(edits, mutation_manager=local)

        elif type(mutator) is XMixMutator:
            policy = "xmix"

            def compute(features):
                sampled = self._request(mutator.alias, policy, {
                    "features": features, "x_fraction": mutator.x_fraction,
                    "residue_set": mutator.residue_set,
                }, random_state=random.getstate())
                output, telemetry = sampled.output
                random.setstate(sampled.random_state)
                return output, telemetry, sum(len(entry["sampled_positions"]) for entry in features.values())

            def apply(output, protomers, scores, runtime):
                nonlocal budget
                sequences, mutator.last_mutation_telemetry, budget = output
                return mutator.prepare_mutation_output(
                    sequences, protomers, scores, runtime, mutation_manager=local,
                )

        elif kind in MPNN_PROPOSAL_TYPES or kind in {"esm2", "esmif", "esm3"}:
            policy = mutator.multistate if kind in MPNN_PROPOSAL_TYPES else kind

            def apply(output, _protomers, scores, runtime):
                nonlocal budget
                edits, budget = mutator._sample_mutation_output(
                    output, scores, runtime, sampling_manager=local,
                )
                local.add_mutations(edits, budget)

        elif kind == "rfd4":
            policy = kind
            prepare = mutator.prepare_native_mutation
            compute = mutator.generate_prepared

            def apply(output, _protomers, _scores, runtime):
                mutator._validate_boundary(runtime)
                return mutator.apply_prepared_generation(output, local)

        else:
            policy = kind
            if kind == "vdm_pair":
                mutator.begin_mutation(runtime)

                def prepare(protomers, scores, runtime):
                    return mutator.prepare_mutation_input(
                        protomers, scores, runtime, _pin_proposal_inputs=True,
                    )

            if kind == "dynamicmpnn" and mutator.runner.builtin_multichain:
                from astrolabe.mutators.proposal_specialized import (
                    compute_ordinary_dynamic, prepare_ordinary_dynamic,
                )

                def prepare(_protomers, scores, runtime):
                    return prepare_ordinary_dynamic(mutator, scores, runtime)

                compute = compute_ordinary_dynamic

            def apply(output, protomers, scores, runtime):
                nonlocal budget
                result = mutator.prepare_mutation_output(
                    output, protomers, scores, runtime, mutation_manager=local,
                )
                if kind in {"carbondesign", "dynamicmpnn", "motifbreaker"}:
                    budget = result
                    return None
                return result

        working = tuple(
            (name, str(proto.sequence)) for name, proto in global_config.design_state.protomers.items()
        )
        gate = runtime.get("transition_consistency_gate_context")
        binding = OrdinaryProposalBinding(
            int(runtime["step"]), stage, accepted_revision, slot, mutator.alias,
            mutator.proposal_kind, "primary", working, _pending_segments(manager),
            gate.target_stage if gate is not None else stage,
        )
        pending = {name: len(edits) for name, _, edits in binding.pending_segments}

        def compute_prepared(phase, prepared, input_scores, compute_sync):
            evaluations = tuple(dict.fromkeys(
                row.invocation_id for row in getattr(input_scores, "evaluation_records", ()) or ()
            ))
            request = PreparedOrdinaryProposal(
                replace(binding, phase=phase, evaluation_invocations=evaluations),
                prepared, input_scores,
            )

            def produce():
                infeasible = None
                output = None
                with capture_native_proposal_requests(require_daemon=False) as native_requests:
                    try:
                        output = compute_sync(request.features)
                    except ProposalInfeasible as error:
                        if outcome_is_unknown(error):
                            raise
                        infeasible = (error.reason, str(error))
                return OrdinaryProposalComputation(output, tuple(native_requests), infeasible)

            result = native_call(
                "mutation", self._compute_request, request, mutator, produce,
            )
            if not isinstance(result, OrdinaryProposalComputation):
                raise RequestOutcomeUnknown(f"Unverified ordinary Mutator computation for {request.binding!r}")
            requests.extend(result.requests)
            phase_record = {
                "phase": phase, "requests": list(result.requests),
                "proposal_id": key_for((TRAJECTORY_PROPOSAL_PROTOCOL, request.binding)).digest,
                "evaluation_invocations": evaluations,
            }
            if kind == "dynamicmpnn" and mutator.runner.builtin_multichain:
                phase_record["native_sampling"] = {
                    assembly: output["native_sampling"] for assembly, output in (result.output or {}).items()
                }
            phases.append(phase_record)
            if result.infeasible is not None:
                raise ProposalInfeasible(*result.infeasible)
            return result.output

        rejection = None
        try:
            result = complete(mutator._mutate_steps(
                protomers, scores, runtime, cooperative=False, compute_sync=compute,
                apply_output=apply, compute_prepared=compute_prepared, prepare_input=prepare,
                clear_segment_scores=False, record_selector_scores=kind != "rfd4",
            ))
        except ProposalInfeasible as error:
            if outcome_is_unknown(error):
                raise
            rejection = error
        else:
            if _pending_segments(manager) != binding.pending_segments:
                raise ContractConflict("The working mutation queue changed while preparing a proposal")
            # Stage the edits for the existing scoring and acceptance boundary.
            manager.apply_proposal_queue(local)
        diagnostic = None
        if rejection is None and state_conflict_diagnostics_enabled(runtime):
            path = state_conflict_output_path(runtime)
            if path.is_file():
                diagnostic = str(path)
        directory = Path(global_config.runtime_resources.out_dir) / "mutation_proposals" / f"{binding.step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        queued = [
            {"segment": name, "position": int(position) + 1,
             "from": str(current), "to": str(replacement)}
            for name in pending
            for position, current, replacement, _, _ in (manager.segments[name].mutations or ())[pending[name]:]
        ]
        with atomic_text_writer(directory / f"{slot:02d}.json") as stream:
            json.dump({
                "protocol": TRAJECTORY_PROPOSAL_PROTOCOL, "step": binding.step,
                "alias": mutator.alias, "policy": policy, "budget": budget, "requests": requests,
                "working_sequences": dict(binding.working_sequences), "queued_edits": queued,
                "proposed_sequences": {name: proto.mutated_sequence for name, proto in protomers.items()},
                "complete_segment_proposals": {
                    manager.primary_names[key]: segment.pending_sequence
                    for key, segment in manager.unique_segments.items() if segment.pending_sequence is not None
                },
                "binding": asdict(binding), "phases": phases,
                "state_conflict_diagnostics": diagnostic,
                "status": "completed" if rejection is None else "infeasible",
                "reason": None if rejection is None else rejection.reason,
            }, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if rejection is not None:
            raise rejection
        return result
