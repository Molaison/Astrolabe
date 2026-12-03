"""Request-local proposals with the ordinary trajectory's sampling order."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
import uuid

import numpy as np

from astrolabe.core import global_config
from astrolabe.design.continuation import complete
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.model_daemon import RequestOutcomeUnknown
from astrolabe.model_execution import NativeModelClient, capture_native_proposal_requests, kernel_handler
from astrolabe.mutator_config import MPNN_PROPOSAL_TYPES
from astrolabe.mutators.random_substitution import (
    PoreBlockingSubstitutionMutator, RandomSubstitutionMutator,
)
from astrolabe.mutators.utils import propagate_evaluation_scores_to_protomers
from astrolabe.mutators.x_mix import XMixMutator
from astrolabe.runtime_support import atomic_text_writer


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
    working_sequences: tuple
    pending_segments: tuple


@dataclass(frozen=True)
class OrdinaryProposalComputation:
    output: object
    requests: tuple
    infeasible: tuple[str, str] | None = None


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

    def _request(self, alias, policy, payload):
        if self.cpu_client is None:
            self.cpu_client = NativeModelClient(
                "mcmc_proposal", _CPU_FACTORY, {}, poolable=False, explicit_seed_only=True,
            )
            global_config.resource_owner.add(self.cpu_client, "mutator.ordinary_cpu_proposals")
        client = self.cpu_client
        request_id = uuid.uuid4().hex
        reply = client.request({
            "protocol": TRAJECTORY_PROPOSAL_PROTOCOL, "request_id": request_id,
            "alias": alias, "policy": policy, **payload,
        })
        if (not isinstance(reply, dict)
                or (reply.get("request_id"), reply.get("alias"), reply.get("policy"))
                != (request_id, alias, policy)
                or not {"result", "random_state"} <= reply.keys()):
            raise RequestOutcomeUnknown(f"Unverified ordinary Mutator reply for {request_id}")
        return reply["result"], reply["random_state"]

    def mutate(self, mutator, protomers, scores, runtime, *, slot, stage, accepted_revision):
        from astrolabe.mutators.ligandmpnn import LigandMPNNMutator

        manager = global_config.segment_manager
        requests = []
        phases = []
        compute = apply = None
        budget = None
        if type(mutator) in (RandomSubstitutionMutator, PoreBlockingSubstitutionMutator):
            policy = "mcmc"

            def compute(features):
                local = manager.sampling_copy()
                mutator._project_probabilities(features, segments=local.segments)
                propagate_evaluation_scores_to_protomers(scores, runtime, segments=local.segments)
                edits, state = self._request(mutator.alias, policy, {
                    "segments": tuple((local.primary_names[key], segment)
                                      for key, segment in local.unique_segments.items()),
                    "random_state": np.random.get_state(),
                })
                np.random.set_state(state)
                return edits

            def apply(edits, _protomers, _scores, _runtime):
                nonlocal budget
                budget = mutator._stage_ranked_mutations(edits)

        elif type(mutator) is XMixMutator:
            policy = "xmix"

            def compute(features):
                nonlocal budget
                budget = sum(len(entry["sampled_positions"]) for entry in features.values())
                (output, telemetry), state = self._request(mutator.alias, policy, {
                    "features": features, "x_fraction": mutator.x_fraction,
                    "residue_set": mutator.residue_set, "random_state": random.getstate(),
                })
                random.setstate(state)
                return output, telemetry

            def apply(output, protomers, scores, runtime):
                sequences, mutator.last_mutation_telemetry = output
                return mutator.prepare_mutation_output(sequences, protomers, scores, runtime)

        else:
            kind = getattr(mutator, "proposal_kind", None)
            if (kind in MPNN_PROPOSAL_TYPES
                    and type(mutator).prepare_mutation_output is LigandMPNNMutator.prepare_mutation_output):
                policy = mutator.multistate
            elif kind in {"esm2", "esmif", "esm3"}:
                policy = kind
            else:
                return mutator.mutate(protomers, scores, runtime)

            def apply(output, _protomers, scores, runtime):
                nonlocal budget
                edits, budget = mutator._sample_mutation_output(
                    output, scores, runtime, sampling_manager=manager.sampling_copy(),
                )
                manager.add_mutations(edits, budget)

        working = {name: str(proto.sequence) for name, proto in global_config.protomers.items()}
        binding = OrdinaryProposalBinding(
            int(runtime["step"]), stage, accepted_revision, slot, mutator.alias,
            mutator.proposal_kind, "primary", tuple(working.items()),
            tuple(
                (manager.primary_names[key], segment.pending_sequence,
                 tuple((int(i), str(old), str(new)) for i, old, new, *_ in segment.mutations or ()))
                for key, segment in manager.unique_segments.items()
            ),
        )
        pending = {key: len(segment.mutations or ()) for key, segment in manager.unique_segments.items()}

        def compute_prepared(phase, prepared, input_scores, compute_sync):
            identity = replace(binding, phase=phase)

            def produce():
                infeasible = None
                output = None
                with capture_native_proposal_requests(require_daemon=False) as native_requests:
                    try:
                        output = compute_sync(prepared)
                    except ProposalInfeasible as error:
                        from astrolabe.design.runtime import outcome_is_unknown

                        if outcome_is_unknown(error):
                            raise
                        infeasible = (error.reason, str(error))
                return OrdinaryProposalComputation(output, tuple(native_requests), infeasible)

            result = (
                produce() if self.journal is None
                else self.journal.ordinary_proposal(identity, prepared, input_scores, mutator, produce)
            )
            if not isinstance(result, OrdinaryProposalComputation):
                raise RequestOutcomeUnknown(f"Unverified ordinary Mutator computation for {identity!r}")
            requests.extend(result.requests)
            phases.append({"phase": phase, "requests": list(result.requests)})
            if result.infeasible is not None:
                raise ProposalInfeasible(*result.infeasible)
            return result.output

        rejection = None
        try:
            result = complete(mutator._mutate_steps(
                protomers, scores, runtime, cooperative=False, compute_sync=compute,
                apply_output=apply, compute_prepared=compute_prepared,
            ))
        except ProposalInfeasible as error:
            rejection = error
        directory = Path(global_config.out_dir) / "mutation_proposals" / f"{binding.step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        queued = [
            {"segment": manager.primary_names[key], "position": int(position) + 1,
             "from": str(current), "to": str(replacement)}
            for key, segment in manager.unique_segments.items()
            for position, current, replacement, _, _ in (segment.mutations or ())[pending[key]:]
        ]
        with atomic_text_writer(directory / f"{slot:02d}.json") as stream:
            json.dump({
                "protocol": TRAJECTORY_PROPOSAL_PROTOCOL, "step": binding.step,
                "alias": mutator.alias, "policy": policy, "budget": budget, "requests": requests,
                "working_sequences": working, "queued_edits": queued,
                "proposed_sequences": {name: proto.mutated_sequence for name, proto in protomers.items()},
                "binding": asdict(binding), "phases": phases,
                "status": "completed" if rejection is None else "infeasible",
                "reason": None if rejection is None else rejection.reason,
            }, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if rejection is not None:
            raise rejection
        return result
