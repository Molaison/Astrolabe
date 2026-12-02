"""Request-local proposals with the ordinary trajectory's sampling order."""

import json
from pathlib import Path
import random
import uuid

import numpy as np

from astrolabe.core import global_config
from astrolabe.design.continuation import complete
from astrolabe.model_daemon import RequestOutcomeUnknown
from astrolabe.model_execution import NativeModelClient, capture_native_proposal_requests, kernel_handler
from astrolabe.mutator_config import MPNN_PROPOSAL_TYPES
from astrolabe.mutators.native_daemons import (
    NativeESM3Runner, NativeESMRunner, NativeSequenceRunner, proposal_daemon_receipt,
)
from astrolabe.mutators.random_substitution import (
    PoreBlockingSubstitutionMutator, RandomSubstitutionMutator,
)
from astrolabe.mutators.utils import propagate_evaluation_scores_to_protomers
from astrolabe.mutators.x_mix import XMixMutator
from astrolabe.runtime_support import atomic_text_writer


TRAJECTORY_PROPOSAL_PROTOCOL = "astrolabe-mutator-trajectory/1"
_CPU_FACTORY = "astrolabe.mutators.trajectory_proposal:trajectory_cpu_daemon_factory"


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

    def __init__(self):
        self.cpu_client = None

    def _request(self, alias, policy, receipts, payload):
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
        receipts.append(proposal_daemon_receipt(client))
        return reply["result"], reply["random_state"]

    def mutate(self, mutator, protomers, scores, runtime):
        from astrolabe.mutators.ligandmpnn import LigandMPNNMutator

        if runtime.get("mutator_stack_pre_update") or runtime.get("transition_consistency_gate_context"):
            return mutator.mutate(protomers, scores, runtime)
        manager = global_config.segment_manager
        requests = []
        capture_requests = None
        compute = apply = None
        budget = None
        if type(mutator) in (RandomSubstitutionMutator, PoreBlockingSubstitutionMutator):
            policy = "mcmc"

            def compute(features):
                local = manager.sampling_copy()
                mutator._project_probabilities(features, segments=local.segments)
                propagate_evaluation_scores_to_protomers(scores, runtime, segments=local.segments)
                edits, state = self._request(mutator.alias, policy, requests, {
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
                (output, telemetry), state = self._request(mutator.alias, policy, requests, {
                    "features": features, "x_fraction": mutator.x_fraction,
                    "residue_set": mutator.residue_set, "random_state": random.getstate(),
                })
                random.setstate(state)
                mutator.last_mutation_telemetry = telemetry
                return output

        else:
            kind = getattr(mutator, "proposal_kind", None)
            runner = getattr(mutator, "runner", None)
            if (kind in MPNN_PROPOSAL_TYPES and type(runner) is NativeSequenceRunner
                    and type(mutator).prepare_mutation_output is LigandMPNNMutator.prepare_mutation_output):
                policy = mutator.multistate
                capture_requests = runner.capture_proposal_requests
            elif (
                (kind in {"esm2", "esmif"} and type(runner) is NativeESMRunner)
                or (kind == "esm3" and type(runner) is NativeESM3Runner)
            ):
                policy = kind
                capture_requests = capture_native_proposal_requests
            if (capture_requests is None or not getattr(runner.client.owner, "socket_path", None)
                    or (runtime.get("state_conflict_diagnostics") or {}).get("enabled")):
                return mutator.mutate(protomers, scores, runtime)

            def apply(output, _protomers, scores, runtime):
                nonlocal budget
                edits, budget = mutator._sample_mutation_output(
                    output, scores, runtime, sampling_manager=manager.sampling_copy(),
                )
                manager.add_mutations(edits, budget)

        step = runtime["step"]
        working = {name: str(proto.sequence) for name, proto in protomers.items()}
        pending = {key: len(segment.mutations or ()) for key, segment in manager.unique_segments.items()}
        if capture_requests is not None:
            with capture_requests() as native_requests:
                result = complete(mutator._mutate_steps(
                    protomers, scores, runtime, cooperative=False, apply_output=apply,
                ))
            requests.extend(native_requests)
        else:
            result = complete(mutator._mutate_steps(
                protomers, scores, runtime, cooperative=False, compute_sync=compute, apply_output=apply,
            ))
        directory = Path(global_config.out_dir) / "mutation_proposals" / f"{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        # The alias is user-authored. A numeric slot keeps it out of the path.
        slot = runtime.setdefault("ordinary_mutation_proposal_slot", 0)
        runtime["ordinary_mutation_proposal_slot"] = slot + 1
        queued = [
            {"segment": manager.primary_names[key], "position": int(position) + 1,
             "from": str(current), "to": str(replacement)}
            for key, segment in manager.unique_segments.items()
            for position, current, replacement, _, _ in (segment.mutations or ())[pending[key]:]
        ]
        with atomic_text_writer(directory / f"{slot:02d}.json") as stream:
            json.dump({
                "protocol": TRAJECTORY_PROPOSAL_PROTOCOL, "step": step,
                "alias": mutator.alias, "policy": policy, "budget": budget, "requests": requests,
                "working_sequences": working, "queued_edits": queued,
                "proposed_sequences": {name: proto.mutated_sequence for name, proto in protomers.items()},
            }, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return result
