"""Native coupled proposals; the coordinator owns staging and composition."""

from __future__ import annotations

from pathlib import Path
import random

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.mutators.proposal_contract import AliasProposal, AtomicSample, StructureProposal
from astrolabe.mutators.proton_pottsmpnn import ProtonPottsMPNNMutator
from astrolabe.mutators.rfd4 import RFD4Mutator
from astrolabe.mutators.vdm_proton import VdmProtonMutator
from astrolabe.utils.mmcif_ids import int_id_to_str_id


def _proposal_seeds(request):
    """Bind a 64-bit coordinator seed to distinct native uint32 draws."""
    first_seed = request.seed % (2**32)
    yield first_seed
    if request.count > 1:
        rng = random.Random(f"{request.seed}:coupled-native")
        used = {first_seed}
        while len(used) < request.count:
            seed = rng.getrandbits(32)
            if seed not in used:
                used.add(seed)
                yield seed


def _protected_positions(base):
    return {
        name: {position for position, site in enumerate(base.sites[name]) if site in base.protected}
        for name in base.mutable_protomers
    }


def _point_assignments(base, edits):
    if base.protected.intersection(edits):
        raise ValueError("Coupled proposal changed a protected Segment site")
    sequences = {}
    for (name, position), residue in edits.items():
        sequence = sequences.setdefault(name, list(base.segments[name].sequence))
        sequence[position] = residue
    return {name: "".join(sequence) for name, sequence in sequences.items()}


def _proton_proposal(request):
    mutator = request.mutator
    base = request.base
    runtime = dict(request.runtime, proposal_selector_protomers=base.protomers)
    protected = _protected_positions(base)
    is_vdm = isinstance(mutator, VdmProtonMutator)
    if is_vdm:
        live = "vdm_pair_roles" in runtime
        total = runtime["proposal_total_budget"] if live else request.budget
        if type(total) is not int or total < request.budget:
            raise ValueError("vdm_proton requires the resolved total and local stack allocations")
        allocation = {"total_allocation": total, "consumer_allocation": request.budget}
    else:
        total = request.budget
        allocation = {"allocation": total}
    if mutator.preserve_placed_residues:
        source = runtime.get("proposal_structure_source_alias")
        placements = request.structures.get(source)
        if not placements:
            raise ValueError("Proton placement constraints require an explicit upstream structure with placed residues")
        runtime["proton_bound_placements"] = placements
    prepared = mutator.prepare_mutation_input(
        base.mutable_protomers, request.scores, runtime,
        protected_positions=protected, **allocation,
    )
    if len(prepared) != 1:
        raise ValueError("Proton coupled proposals require one complete native context")
    mutator._validate_input_contract(base.protomers, prepared, **allocation)
    canonical_by_id = {id(segment): name for name, segment in base.segments.items()}
    receipts = []
    samples = []
    for seed in _proposal_seeds(request):
        outputs = mutator._compute_joint({
            assembly: dict(features, proposal_seed=seed) for assembly, features in prepared.items()
        })
        if is_vdm:
            normalized, audits = mutator._decode_vdm_output(outputs, budget=total)
        else:
            normalized, audits = outputs, {}
        pending, telemetry, roles = mutator._decode_joint_output(
            normalized, base.protomers, budget=request.budget,
        )
        active_segments = resolve_runtime_context().design_state.segments
        edits = {
            (canonical_by_id[id(active_segments[name])], position): after
            for name, (position, before, after, *_scores) in pending
        }
        projected = base.apply(edits)
        assembly, native = next(iter(normalized.items()))
        feature = native["feature_dict"]
        designed = native["selected"]["canonical_sequence"]
        for index, name in enumerate(assembly, 1):
            chain = int_id_to_str_id(index)
            expected = designed if chain == feature["binder_chain"] else feature.get("chain_sequences", {}).get(chain)
            if expected is not None and projected[name] != expected:
                raise ValueError("Canonical Segment assignments do not reproduce the complete Proton genotype")
        if is_vdm:
            roles = audits[assembly]["input"]["vdm_proton"]["role_contract"]["network_pair_roles"]
        reference_constraints = ()
        if mutator.max_total_mutations is not None:
            reference_constraints = ((feature["binder_protomer"], mutator.reference_sequence,
                                      int(mutator.max_total_mutations)),)
        samples.append(AtomicSample(
            segment_sequences=_point_assignments(base, edits),
            handoff={"network_pair_roles": roles} if roles else {},
            reference_constraints=reference_constraints,
        ))
        receipts.append({
            "request_id": native["request_id"], "backend": mutator.name,
            "pid": native["daemon_pid"], "device": native["daemon_device"],
            "model_load_count": native["model_load_count"], "request_count": native["request_count"],
            "seed": native["seed"], "seed_provenance": native["seed_provenance"],
            "raw_output_path": native["raw_output_path"],
            "designs_considered": native["designs_considered"],
            "native_designable_budget": feature["criteria"]["max_mutations"],
            "pin_budget": feature["pin_budget"],
            "realized_edits": telemetry[assembly]["n_edits"],
            **({key: native["selected"][key] for key in (
                "selective_energy", "selective_energy_definition", "potts_energy", "contrast_potts_energy",
            ) if key in native["selected"]} if "selective_energy_definition" in native["selected"] else {}),
            **({"center_states": native["selected"]["center_state_observations"]}
               if "center_state_observations" in native["selected"] else {}),
            **({"placement_source": {
                "producer": request.structures[source][assembly].producer,
                "request_id": request.structures[source][assembly].request_id,
                "structure_path": feature["pdb_path"],
                "centers": feature["criteria"].get("explicit_centers", []),
            }} if mutator.preserve_placed_residues else {}),
            **({"vdm_budget": audits[assembly]["input"]["vdm_proton"]["budget"]} if is_vdm else {}),
        })
    return AliasProposal(mutator.alias, request.budget, requests=tuple(receipts), atomic_samples=tuple(samples))


def _rfd4_proposal(request):
    mutator = request.mutator
    base = request.base
    trial = request.runtime.get("proposal_trial", False)
    if trial and mutator.feedback.get("repair_unsatisfied_attempts", False) and request.count != 1:
        raise ValueError("RFD4 with attempt feedback requires one actual Trial proposal at a time")
    runtime = dict(request.runtime, proposal_selector_protomers=base.protomers)
    canonical_by_id = {id(segment): name for name, segment in base.segments.items()}
    protected = _protected_positions(base)
    samples = []
    receipts = []
    for seed in _proposal_seeds(request):
        native = mutator.prepare_generation(
            base.mutable_protomers, request.scores, runtime, allocation=request.budget,
            proposal_seed=seed, protected_positions=protected,
        )
        if native is None:
            samples.append(AtomicSample())
            continue
        if any(base.sequences[chain.protomer] != chain.sequence for chain in native.chains):
            raise ValueError("RFD4 prepared input does not reproduce the working proposal base")
        generated, receipt = mutator.backend.generate_proposal(native)
        result, staged = mutator._decode_generated(native, generated)
        reconstruction = native.plan.reconstruction is not None
        if reconstruction and len(staged) != 1:
            raise ValueError("RFD4 reconstruction must replace one declared Segment")
        sequences = {
            canonical_by_id[key]: sequence
            for key, (_, sequence, mutations) in staged.items() if reconstruction or mutations
        }
        if not reconstruction:
            edits = {
                (canonical_by_id[key], position): after
                for key, (_, _, mutations) in staged.items()
                for position, _before, after, *_scores in mutations
            }
            if len(edits) > request.budget or base.protected.intersection(edits):
                raise ValueError("RFD4 point sample exceeds its eligible allocation")
        if native.output_kind == "sequence_only":
            samples.append(AtomicSample(segment_sequences=sequences))
            receipts.append({**receipt, "output_kind": "sequence_only", "released_count": len(native.plan.mutable_sites),
                             "native_evidence_manifest": generated.manifest_path})
            continue
        assembly = result.assembly
        generated_by_chain = dict(generated.sequences)
        preview = StructureProposal(
            mutator.alias, assembly, Path(generated.structure_path),
            {chain.protomer: generated_by_chain[chain.chain] for chain in result.chains},
            receipt["request_id"],
        )
        samples.append(AtomicSample(
            segment_sequences=sequences, structures={assembly: preview}, generated={assembly: result},
            budget_kind="bounded_reconstruction" if reconstruction else "point_sites",
        ))
        receipts.append({**receipt, "released_count": len(native.plan.mutable_sites)})
        if trial:
            mutator._observe_hbond_attempt(native, generated)
    return AliasProposal(mutator.alias, request.budget, requests=tuple(receipts), atomic_samples=tuple(samples))


def propose_coupled(request):
    """Run each selected native draw once and return its complete genotype."""
    if not 1 <= request.count <= 2**32:
        raise ValueError("Coupled proposals require a positive draw count within the native seed space")
    if request.budget == 0:
        return AliasProposal(request.mutator.alias, 0, atomic_samples=(AtomicSample(),) * request.count)
    if any(str(proto.sequence) != request.base.sequences[name] for name, proto in request.base.protomers.items()):
        raise ValueError("Coupled proposal requires the physical graph to match the working sequence")
    if isinstance(request.mutator, RFD4Mutator):
        return _rfd4_proposal(request)
    if isinstance(request.mutator, ProtonPottsMPNNMutator):
        return _proton_proposal(request)
    raise TypeError(f"Unsupported coupled Mutator {type(request.mutator).__name__}")
