"""Unified bounded batch and ordinary-trajectory Mutator proposals."""

from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import threading
import time
import uuid

import numpy as np

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.protomer_config_parser import MutableTypes, ProtomerTypes, Segment, get_aa_order
from astrolabe.design.continuation import complete
from astrolabe.design.native_flow import native_call
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.design.runtime import ContractConflict, outcome_is_unknown
from astrolabe.evaluators.scores import (
    OverallScores, PerResidueScores, ResiduePairScores, ScoreArtifacts, Scores,
)
from astrolabe.runtime.model_daemon import RequestOutcomeUnknown
from astrolabe.runtime.model_execution import KernelStages, NativeModelClient, capture_native_proposal_requests, kernel_handler
from astrolabe.core.mutation_budget import (
    current_mutation_count, exceeded_stack_reference_budget, proposal_allocation, stack_reference_constraints,
)
from astrolabe.config.mutator_config import (
    MPNN_PROPOSAL_TYPES, PROPOSAL_ADAPTERS, ProposalBatchConfig, is_sequence_proposal_selector,
    structure_source_alias,
)
from astrolabe.mutators.native_daemons import NativeSequenceRunner, proposal_daemon_receipt
from astrolabe.mutators.proposal_composition import AtomicDraws, Draw, proposal_entropy, realized_pool_draw
from astrolabe.mutators.proposal_contract import (
    AliasProposal, AtomicSample, MutationSequenceProvenance, ProposalRequest, StructureProposal, mutation_sequence_view,
)
from astrolabe.mutators.parent_draw_window import DrawBinding, ParentDrawWindow
from astrolabe.mutators.proposal_prefetch import (
    FrozenCpuProposal, FrozenGenericProposal, ProposalPrefetch,
)
from astrolabe.mutators.random_substitution import (
    PoreBlockingSubstitutionMutator, RandomSubstitutionMutator, generate_aa_freqs,
)
from astrolabe.mutators.vdm import VDM_PAIR_DAEMON_FACTORY, _structure_sequences
from astrolabe.mutators.x_mix import XMixMutator
from astrolabe.mutators.utils import (
    EmptyMutationSelection,
    aggregate_per_proto_scores,
    build_mutator_runtime_config,
    collect_proto_probabilities,
    probabilities_to_numpy,
    prepare_exclude_sites,
    propagate_evaluation_scores_to_protomers,
    sort_probabilities_by_aaorder,
)
from astrolabe.core.proposal_input_files import file_stamp, observe_proposal_input_files
from astrolabe.utils.mmcif_ids import int_id_to_str_id
from astrolabe.runtime.runtime_support import atomic_text_writer
from astrolabe.structure_processors.base import proposal_condition_scores


_CPU_FACTORY = "astrolabe.mutators.proposal_batch:mcmc_daemon_factory"
_TRAJECTORY_CPU_FACTORY = "astrolabe.mutators.proposal_batch:trajectory_cpu_daemon_factory"
_CPU_FACTORIES = frozenset({_CPU_FACTORY, _TRAJECTORY_CPU_FACTORY})
_PROTOCOL = "astrolabe-mutator-proposal/1"
TRAJECTORY_PROPOSAL_PROTOCOL = "astrolabe-mutator-trajectory/1"
_READINESS_EVENT_LIMIT = 128


def _sample_segment_mutations(named_segments, rng):
    return [
        (name, mutation)
        for name, segment in named_segments
        for mutation in segment.sample_mutations(rng=rng)
    ]


def _cpu_proposal_daemon_handler(settings, handler, protocol):
    def load(_):
        return handler, {
            "device": "cpu",
            "proposal_protocol": protocol,
            "explicit_seed_only": True,
        }

    return kernel_handler(
        settings, load,
        lifecycle={"backend": "mcmc_proposal", "resource": "cpu", "weights_loaded": False},
    )


def _verify_cpu_reply_header(response, *, request_id, alias, policy=None):
    if (not isinstance(response, Mapping) or response.get("request_id") != request_id
            or response.get("alias") != alias
            or (policy is not None and response.get("policy") != policy)):
        raise ValueError("reply does not match the proposal request")


def _evaluation_invocation_ids(scores):
    return tuple(dict.fromkeys(
        record.invocation_id
        for record in (getattr(scores, "evaluation_records", None) or ())
    ))


def _prepare_cpu_batch(request):
    if request["protocol"] != _PROTOCOL:
        raise ValueError("unsupported MCMC proposal protocol")
    if request.get("policy") in {"xmix", "motifbreaker"}:
        return request, None
    segments = {}
    for name, kind, sequence, probabilities, scores in request["segments"]:
        segment = Segment(sequence, {}, False, kind)
        segment.add_probs(probabilities)
        if scores:
            for values in scores:
                segment.add_scores(values)
        segments[name] = segment
    return request, segments


def _sample_cpu_batch(prepared):
    request, segments = prepared
    if request.get("policy") == "xmix":
        return request, _sample_xmix(request)
    if request.get("policy") == "motifbreaker":
        return request, (_place_motifs(request),)
    rng = np.random.default_rng(request["seed"])
    samples = []
    for _ in range(request["count"]):
        mutations = _sample_segment_mutations(segments.items(), rng)
        mutations.sort(key=lambda entry: (entry[1][-1], entry[0], entry[1][0]))
        samples.append({
            (name, int(position)): str(after)
            for name, (position, _, after, _, _) in mutations[:request["budget"]]
        })
    return request, samples


def _cpu_batch_reply(sampled):
    request, samples = sampled
    return {"request_id": request["request_id"], "alias": request["alias"], "samples": samples}


def mcmc_daemon_factory(settings):
    """Sample with the existing Segment algorithm; consume no coordinator state."""
    stages = KernelStages(_prepare_cpu_batch, _sample_cpu_batch, _cpu_batch_reply, resource="cpu")
    return _cpu_proposal_daemon_handler(settings, stages, _PROTOCOL)


def sample_trajectory_proposal(request):
    """Advance a private copy of the caller's RNG after receiving frozen input."""
    if request.get("protocol") != TRAJECTORY_PROPOSAL_PROTOCOL:
        raise ValueError("Unsupported ordinary trajectory Mutator protocol")
    policy = request["policy"]
    if policy == "mcmc":
        rng = np.random.RandomState(0)
        rng.set_state(request["random_state"])
        mutations = _sample_segment_mutations(request["segments"], rng)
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
    return _cpu_proposal_daemon_handler(
        settings, sample_trajectory_proposal, TRAJECTORY_PROPOSAL_PROTOCOL,
    )


def _sample_xmix(request):
    sequence_rows = request["sites"]
    quota = min(request["budget"], len(sequence_rows))
    select = np.random.default_rng(request["seed"])
    substitute = random.Random(request["seed"])
    samples = []
    for _ in range(request["count"]):
        edits = {}
        for index in sorted(select.choice(len(sequence_rows), size=quota, replace=False)):
            site, before = sequence_rows[index]
            residue = "X" if substitute.random() < request["x_fraction"] else substitute.choice(request["residue_set"])
            if residue != before:
                edits[site] = residue
        samples.append(edits)
    return samples


def _place_motifs(request):
    edits = {}
    for motif in request["targets"]:
        planned = {site: new for site, old, new in motif if old != new}
        if any(site in edits and edits[site] != new for site, new in planned.items()):
            continue
        if len(edits.keys() | planned.keys()) <= request["budget"]:
            edits.update(planned)
    return edits


class _Base:
    """Map an occurrence to a shared Segment, without staging any mutation."""

    def __init__(self, protomers, manager):
        self.protomers = protomers
        self.mutable_protomers = {name: proto for name, proto in protomers.items() if proto.type in MutableTypes}
        self.segments = {manager.primary_names[key]: value for key, value in manager.unique_segments.items()}
        self.segment_sequences = {name: str(segment.sequence) for name, segment in self.segments.items()}
        self.sequences = {name: str(proto.sequence) for name, proto in protomers.items()}
        self.components = {}
        self.sites = {}
        self.site_kind = {}
        self.before = {}
        self.protected = set()
        for name, proto in protomers.items():
            sites = []
            components = []
            mutable = name in self.mutable_protomers
            mask = proto.mutable_mask if mutable else None
            modified = proto.ptm_dict if mutable else {}
            for component, span in zip(proto.components, proto.components_slices, strict=True):
                segment = manager.segments[component]
                if segment.identity is None:
                    raise ValueError(f"Proposal has an unregistered Segment {component!r}")
                canonical = segment.identity.name
                if manager.primary_names[id(segment)] != canonical:
                    raise ValueError(f"Proposal has a stale Segment identity for {component!r}")
                components.append(canonical)
                if segment.mutations or segment.pending_sequence is not None:
                    raise ValueError("proposal batch requires a base without pending edits")
                for position in range(span.start, span.stop):
                    site = (canonical, position - span.start)
                    sites.append(site)
                    if not mutable:
                        continue
                    self.site_kind[site] = proto.type
                    self.before[site] = self.sequences[name][position]
                    if not mask[position] or position in modified:
                        self.protected.add(site)
            self.sites[name] = tuple(sites)
            self.components[name] = tuple(components)

    def map_rows(self, probabilities, exclusions):
        rows = defaultdict(list)
        for name, values in probabilities.items():
            sites = self.sites[name]
            matrix = np.asarray(values, dtype=float)
            if matrix.ndim == 3:
                matrix = matrix.mean(axis=0)
            if matrix.ndim != 2 or matrix.shape[0] != len(sites):
                raise ValueError(f"proposal probabilities have incompatible shape for {name!r}: {matrix.shape}")
            excluded = set(exclusions.get(name, ()))
            for position, site in enumerate(sites):
                if site in self.protected or position in excluded or site not in self.site_kind:
                    continue
                row = matrix[position]
                if not np.isfinite(row).all() or (row < 0).any() or len(row) != len(get_aa_order(self.site_kind[site])):
                    raise ValueError(f"invalid sampling probabilities for Segment site {site!r}")
                if row.sum() > 0:
                    rows[site].append(row / row.sum())
        return {site: np.mean(values, axis=0) for site, values in rows.items()}

    def apply(self, edits, reconstructed=None):
        if self.protected.intersection(edits) or any(site not in self.before for site in edits):
            raise ValueError("proposal edited an unknown or protected Segment site")
        return self.project_segments(reconstructed or {}, edits)

    def project_segments(self, replacements, edits=None):
        if replacements.keys() - self.segments.keys():
            raise ValueError("proposal contains an unknown Segment")
        changes = defaultdict(dict)
        for (name, position), residue in (edits or {}).items():
            if name in replacements:
                raise ValueError("proposal mixed reconstruction and point changes within a Segment")
            changes[name][position] = residue
        working = {
            name: "".join(per_position.get(index, residue)
                          for index, residue in enumerate(self.segment_sequences[name]))
            for name, per_position in changes.items()
        }
        working.update(replacements)
        return {
            name: ("".join(working.get(component, self.segment_sequences[component])
                           for component in self.components[name])
                   if name in self.mutable_protomers else sequence)
            for name, sequence in self.sequences.items()
        }


def _rng_seed(seed, purpose):
    return random.Random(f"{seed}:{purpose}").getrandbits(64)


def _proposal_seed(seed, step, purpose):
    # Keep the published proposal-only step-1 seed mapping.
    return _rng_seed(seed, purpose if step == 1 else f"{step}:{purpose}")


def _mcmc_payload(mutator, base, scores, runtime):
    if isinstance(mutator, PoreBlockingSubstitutionMutator):
        features = mutator.prepare_mutation_input(base.mutable_protomers, scores, runtime)
        exclusions = features["excluded_pos_per_proto"]
    else:
        exclusions = prepare_exclude_sites(
            mutator.position_selector, scores, base.mutable_protomers, runtime_config=runtime,
            mutator_alias=mutator.alias,
        )
    probabilities = {}
    for name, proto in base.mutable_protomers.items():
        if proto.type not in mutator.enabled_types:
            continue
        values = generate_aa_freqs(
            proto.length, type=proto.type,
            allowed_residues=mutator.allowed_residues,
            disallowed_residues=mutator.disallowed_residues,
        )
        probabilities[name] = mutator._apply_avoid_current_residue(
            proto, values, exclusions.get(name, ()),
        )
    rows = base.map_rows(probabilities, exclusions)
    score_arrays = aggregate_per_proto_scores(scores, runtime)
    segment_scores = defaultdict(list)
    for name, proto in base.mutable_protomers.items():
        if name not in score_arrays:
            continue
        values = np.asarray(score_arrays[name], dtype=float)
        if not values.ndim or values.shape[-1] != proto.length:
            raise ValueError(f"invalid MCMC position scores for {name!r}")
        if values.ndim > 1:
            values = values.mean(axis=0)
        for span in proto.components_slices:
            if span.start == span.stop:
                continue
            canonical = base.sites[name][span.start][0]
            segment_scores[canonical].append(values[span])
    frozen = []
    for name, segment in sorted(base.segments.items()):
        alphabet = get_aa_order(segment.type)
        if alphabet is None:
            continue
        matrix = np.zeros((len(segment.sequence), len(alphabet)))
        for position, row in enumerate(matrix):
            if (name, position) in rows:
                row[:] = rows[name, position]
        if matrix.any():
            frozen.append((name, segment.type, str(segment.sequence), matrix, segment_scores[name]))
    return {"segments": frozen}


def _xmix_payload(mutator, base, scores, runtime):
    excluded = prepare_exclude_sites(
        mutator.position_selector, scores, base.mutable_protomers, runtime_config=runtime,
        mutator_alias=mutator.alias,
    )
    eligible = set()
    for name, proto in base.mutable_protomers.items():
        if proto.type != ProtomerTypes.PROTEIN:
            continue
        blocked = set(excluded.get(name, ()))
        eligible.update(
            site for position, site in enumerate(base.sites[name])
            if position not in blocked and site not in base.protected
        )
    return {
        "policy": "xmix", "sites": [(site, base.before[site]) for site in sorted(eligible)],
        "x_fraction": mutator.x_fraction, "residue_set": tuple(mutator.residue_set),
    }


def _motif_proposal(request):
    from astrolabe.evaluators.utils import ComplexPoses

    mutator, base, scores = request.mutator, request.base, request.scores
    if not getattr(scores.complex_poses, "poses", None):
        scores = copy.copy(scores)
        if not scores.complex_paths:
            raise ValueError("MotifBreaker requires evaluated complex coordinates for DSSP")
        scores.complex_poses = ComplexPoses.construct_complex_poses(scores)
    features = mutator.prepare_mutation_input(base.mutable_protomers, scores, request.runtime)
    exclusions = prepare_exclude_sites(
        mutator.position_selector, scores, base.mutable_protomers,
        runtime_config=request.runtime, mutator_alias=mutator.alias,
        fallback_to_all_mutable_if_selector_empty=False,
    )
    targets = []
    for name, found in features["motif_targets"].items():
        blocked = set(exclusions.get(name, ()))
        for target in found[:mutator.max_targets_per_proto]:
            current = []
            for index, new in enumerate(target.motif, target.start):
                site = base.sites[name][index]
                old = base.before[site]
                if old != new and (site in base.protected or index in blocked):
                    break
                current.append((site, old, new))
            else:
                targets.append(current)
    client = request.pool.client("mcmc_proposal", _CPU_FACTORY)
    request_id = uuid.uuid4().hex
    result = client.request({
        "protocol": _PROTOCOL, "request_id": request_id, "alias": mutator.alias,
        "policy": "motifbreaker", "budget": request.budget, "targets": targets,
    })
    if result["request_id"] != request_id or result["alias"] != mutator.alias:
        raise RuntimeError("MotifBreaker daemon response does not match the proposal request")
    sample, = result["samples"]
    touched = {name for name, _ in sample}
    replacements = {
        name: "".join(sample.get((name, index), old) for index, old in enumerate(base.segment_sequences[name]))
        for name in touched
    }
    return AliasProposal(
        mutator.alias, request.budget, requests=(proposal_daemon_receipt(client),),
        atomic_samples=(AtomicSample(replacements),) if replacements else (),
    )


def _dispatch_cpu_proposal(client, alias, budget, count, seed, payload, *, proposal_request_id=None):
    request_id = proposal_request_id or uuid.uuid4().hex
    response = client.request({
        "protocol": _PROTOCOL, "request_id": request_id, "alias": alias,
        "budget": budget, "count": count, "seed": seed, **payload,
    })
    try:
        _verify_cpu_reply_header(response, request_id=request_id, alias=alias)
        samples = response.get("samples")
        if (not isinstance(samples, (list, tuple)) or len(samples) != count
                or any(not isinstance(sample, dict) for sample in samples)):
            raise ValueError(f"reply does not contain {count} valid draw records")
        receipt = {**proposal_daemon_receipt(client), "seed": seed}
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        raise RequestOutcomeUnknown(
            f"CPU mutator proposal {request_id} has an unverified reply: {error}"
        ) from error
    return AliasProposal(alias, budget, tuple(samples), {}, (receipt,), {})


def _cpu_payload(request):
    prepare = _xmix_payload if isinstance(request.mutator, XMixMutator) else _mcmc_payload
    return prepare(request.mutator, request.base, request.scores, request.runtime)


_PREFETCH_ALL_ENV = "ASTROLABE_PROPOSAL_PREFETCH_ALL"
_ISOLATED_PREFETCH_FAMILIES = frozenset({
    "mpnn", "vdm_pair", "vdm_ligand", "coupled", "sequence", "specialized",
})


def _prefetch_all_enabled(allow_all=None):
    if allow_all is not None:
        return bool(allow_all)
    return os.environ.get(_PREFETCH_ALL_ENV, "").strip().lower() in {"1", "true", "yes"}


def _cpu_prefetch_compatible(mutator):
    return (type(mutator) in (RandomSubstitutionMutator, XMixMutator)
            and getattr(mutator, "proposal_kind", None) in {"mcmc", "xmix"}
            and not getattr(mutator, "predocker", None)
            and is_sequence_proposal_selector(getattr(mutator, "position_selector", None)))


def _prefetch_capability(mutator, *, allow_all=None):
    """Return the safe prefetch mode for ``mutator``, or ``None`` if uncertified/unsafe.

    Returns:
      - ``"cpu_frozen"`` for exact MCMC/XMix sequence-only CPU daemon prefetch.
      - ``"generic_isolated"`` for mutators/adapters that support isolated or
        parent-bound batch proposal generation without per-attempt side effects.
      - ``None`` when the mutator opts out, has per-attempt blockers, or is uncertified.
    """
    if getattr(mutator, "supports_proposal_prefetch", None) is False:
        return None
    if _cpu_prefetch_compatible(mutator):
        return "cpu_frozen"
    if _parent_batch_blockers((mutator,)):
        return None
    kind = getattr(mutator, "proposal_kind", None)
    family = PROPOSAL_ADAPTERS.get(kind)
    # A bare ``prepare_frozen_prefetch``/``prepare_proposal`` callable is not an
    # isolation contract: it can still close over mutable module/global state.
    # Only an explicit boolean declaration or a known isolated adapter family
    # certifies that prefetch captures frozen inputs and derives explicit seeds.
    declares_capability = (
        getattr(mutator, "supports_proposal_prefetch", None) is True
        or getattr(mutator, "supports_batch_proposal", None) is True
        or getattr(mutator, "isolated_seed_mode", None) is True
    )
    if declares_capability or family in _ISOLATED_PREFETCH_FAMILIES:
        return "generic_isolated"
    if _prefetch_all_enabled(allow_all) and (
        family is not None or callable(getattr(mutator, "propose", None))
    ):
        return "generic_isolated"
    return None


def _prefetch_compatible(mutator, *, allow_all=None):
    return _prefetch_capability(mutator, allow_all=allow_all) is not None


def _structure_scores(scores, reference):
    if reference is None:
        return scores
    from astrolabe.config.structure_references import resolve_structure_paths

    alias = structure_source_alias(reference)
    # This branch only admits evaluator deliveries. The shared resolver also
    # checks for collisions with other sources and missing coordinate files.
    for assembly in scores.names:
        if not any(getattr(record, "evaluator_alias", None) == alias and record.input.oligomer == assembly
                   for record in scores.evaluation_records or ()):
            raise ValueError(f"{reference} requires a configured evaluator source for {assembly!r}")
    selected = resolve_structure_paths(scores, reference)
    result = copy.copy(scores)
    result.complex_paths = selected
    # A cached pose belongs to the old coordinate selection.
    result.complex_poses = None
    return result


def _project_structure(scores, state, reference, structures):
    alias = structure_source_alias(reference) if reference is not None else None
    if alias is not None:
        bound = structures.get(alias)
        if bound is None:
            return _structure_scores(scores, reference)
        if set(scores.names) != bound.keys():
            raise ValueError(f"{alias}.structure does not cover the requested assemblies")
        if any(not item.matches(state.sequences) for item in bound.values()):
            raise ValueError(f"{alias}.structure is stale for its downstream working sequence")
    else:
        bound = {}
        for previous in structures.values():
            bound.update({name: item for name, item in previous.items() if item.matches(state.sequences)})
        if not bound:
            return scores
    # This is a geometry view, not new Evaluator confidence or observations.
    paths = dict(scores.complex_paths or {})
    paths.update({assembly: item.path for assembly, item in bound.items()})
    return Scores(
        names=list(scores.names),
        overall=OverallScores(),
        per_residue=PerResidueScores(metrics={"plddt": {}}),
        residue_pair=ResiduePairScores(),
        artifacts=ScoreArtifacts(structures=paths),
    )


def _vdm_proposal(request):
    mutator, base, scores, runtime, budget, pool = (
        request.mutator, request.base, request.scores, request.runtime, request.budget, request.pool,
    )
    prepared = mutator.prepare_proposal(base.mutable_protomers, scores, runtime)
    client = pool.client("vdm_pair_proposal", VDM_PAIR_DAEMON_FACTORY)
    previous_receipt = client.last_runtime_receipt
    draw = {"count": request.count, "seed": request.seed, "parent": runtime.get("vdm_sample_parent")}
    try:
        response = mutator.compute_proposal(prepared, client=client, draw=draw)
    except ProposalInfeasible as error:
        if client.last_runtime_receipt is not previous_receipt:
            error.proposal_request = proposal_daemon_receipt(client)
            if getattr(error, "placement_inventory", None) is not None:
                error.proposal_request["placement_inventory"] = error.placement_inventory
            if getattr(error, "placement_sampling", None) is not None:
                error.proposal_request["placement_sampling"] = error.placement_sampling
        raise
    receipt = proposal_daemon_receipt(client)
    if mutator.samples_pair_bank:
        outputs, sampling = response
        samples = tuple(
            _vdm_sample(request, prepared, output, f"{receipt['request_id']}-{index}")
            for index, output in zip(sampling["indices"], outputs, strict=True)
        )
        return AliasProposal(mutator.alias, budget, requests=(receipt,), atomic_samples=samples,
                             native_sampling={"placement_bank": sampling})
    outputs = response
    sample = _vdm_sample(request, prepared, outputs, receipt["request_id"])
    assembly, = outputs
    inventory = outputs[assembly]["result"]["metadata"].get("placement_inventory")
    return AliasProposal(
        mutator.alias, budget, requests=(receipt,),
        structures={assembly: sample.structures[assembly].payload()},
        native_sampling={"placement_inventory": inventory} if inventory is not None else {},
        atomic_samples=(sample,),
    )


def _vdm_sample(request, prepared, outputs, placement_id):
    from astrolabe.mutators.proposal_contract import PlacedResidue

    mutator, base, scores, budget = request.mutator, request.base, request.scores, request.budget
    mutator.prepare_mutation_output(outputs, base.mutable_protomers, scores, prepared.runtime)
    ctx = resolve_runtime_context()
    manager = ctx.design_state.segment_manager
    edits = {
        (name, position): after
        for name, segment in base.segments.items()
        for position, before, after, *_ in segment.mutations or ()
    }
    if len(edits) > budget:
        raise ValueError("vdm_pair returned more coupled edits than the native allocation")
    sequences = base.apply(edits)
    assembly = next(iter(outputs))
    preview = prepared.runtime.get("vdm_pair_preview")
    if preview is None:
        raise ValueError("vdm_pair did not publish a geometry artifact for its coupled proposal")
    path = Path(preview["structure_path"])
    observed, _positions, _author = _structure_sequences(path)
    expected = {int_id_to_str_id(index + 1): sequences[name] for index, name in enumerate(assembly)}
    if observed != expected:
        raise ValueError("vdm_pair geometry does not encode its proposed sequences")
    directory = Path(ctx.runtime_resources.out_dir) / "proposal_structures"
    directory.mkdir(exist_ok=True)
    published = directory / f"{placement_id}{path.suffix}"
    shutil.copyfile(path, published)
    roles = prepared.runtime.get("vdm_pair_roles")
    placed = tuple(
        PlacedResidue(site["protomer"], site["chain_label"], site["position_0based"],
                      site["pdb_number"], site["insertion_code"], site["selected_identity"])
        for pair in (roles or {}).get("pairs", ()) for site in pair["sites"]
    )
    bound = StructureProposal(
        mutator.alias, assembly, published, {name: sequences[name] for name in dict.fromkeys(assembly)},
        placement_id, placed,
    )
    manager.clear_mutations()
    replacements = {
        name: "".join(edits.get((name, index), residue) for index, residue in enumerate(base.segment_sequences[name]))
        for name in {name for name, _ in edits}
    }
    handoff = {
        "vdm_pair_roles": roles,
        "vdm_pair_preview": {**preview, "structure_path": str(published)},
    }
    return AtomicSample(replacements, {assembly: bound}, handoff=handoff,
                        reference_constraints=tuple(stack_reference_constraints(mutator)))


def _bind_mpnn_features(mutator, base, prepared, exclusions):
    """Use the exact coordinate numbering for fixed sites, ties and masks."""
    for assembly, features in prepared.items():
        chain_protos = tuple(
            (int_id_to_str_id(index + 1), proto)
            for index, proto in enumerate(assembly)
            if base.protomers[proto].type == ProtomerTypes.PROTEIN
        )
        expected_sequences = {chain: base.sequences[proto] for chain, proto in chain_protos}
        inputs = [features, *(item["features"] for item in features.get("supplemental_inputs", ()))]
        for native in inputs:
            path = native["pdb_path"]
            observed, _, author_chains = _structure_sequences(path)
            by_author = {author_chains[chain]: sequence for chain, sequence in observed.items()}
            if set(by_author) != set(expected_sequences) or any(
                len(by_author[chain]) != len(sequence) for chain, sequence in expected_sequences.items()
            ):
                raise ValueError(f"{mutator.alias!r}: {assembly!r} has incompatible coordinate chains or residue counts")
            if getattr(mutator, "multistate", None) != "logits" and by_author != expected_sequences:
                raise ValueError(f"{mutator.alias!r}: {assembly!r} coordinates do not encode the working sequences")
            identifiers = mutator._pdb_residue_ids_by_chain(path)
            mapping = {
                f"{chain}{position + 1}": residue
                for chain, proto in chain_protos
                for position, residue in enumerate(identifiers[chain])
            }
            native["fixed_residues"] = " ".join(
                mapping[f"{chain}{position + 1}"]
                for chain, proto in chain_protos
                for position in exclusions.get(proto, ())
            )
            for key in ("symmetry_residues", "membrane_interface", "membrane_buried"):
                if native.get(key):
                    native[key] = re.sub(r"[^,|\s]+", lambda token: mapping[token.group()], native[key])


def _state_probability_rows(base, outputs, scores, exclusions, mutator):
    # Each state has one vote per independent Segment position, even when
    # an assembly repeats a protomer or when two chains share the Segment.
    rows_by_site = defaultdict(list)
    for assembly, output in sorted(outputs.items()):
        views = scores.filter_by_oligomer([assembly])
        protomer_rows = collect_proto_probabilities(views, {assembly: output})
        rows = base.map_rows({
            name: sort_probabilities_by_aaorder(values, mutator.aa_order)
            for name, values in protomer_rows.items()
        }, exclusions)
        for site, row in rows.items():
            rows_by_site[site].append(row)
    return {site: np.mean(values, axis=0) for site, values in rows_by_site.items()}


def _mpnn_proposal(mutator, base, scores, runtime, budget):
    from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator

    runner = mutator.runner
    if not isinstance(runner, NativeSequenceRunner) or not getattr(runner.client.owner, "socket_path", None):
        raise ValueError(f"{mutator.alias!r} does not use a daemon MPNN runner")
    if mutator.enforce_mutation_num:
        raise ValueError(f"{mutator.alias!r} requests unsupported exact-count MPNN sampling")
    if not scores.complex_paths or any(
        not Path(scores.complex_paths.get(assembly, "")).is_file()
        for assembly in scores.names
    ):
        raise ValueError(f"{mutator.alias!r} requires a structure for every selected assembly")
    exclusions = {}
    protected = {
        name: [position for position, site in enumerate(base.sites[name]) if site in base.protected]
        for name in base.mutable_protomers
    }
    if any(proto.type != ProtomerTypes.PROTEIN for proto in base.mutable_protomers.values()):
        raise ValueError("v1 MPNN proposals require protein-only polymer inputs")
    prepared = mutator.prepare_mutation_input(
        base.mutable_protomers, scores, {
            **runtime, "proposal_site_exclusions": exclusions, "proposal_protected_positions": protected,
        },
    )
    if not prepared:
        raise ValueError(f"{mutator.alias!r}: no structures available after assembly filtering")
    _bind_mpnn_features(mutator, base, prepared, exclusions)
    with runner.capture_proposal_requests() as requests:
        outputs = mutator.compute_proposal(prepared, working_sequences=base.sequences)
    # The legacy probability aggregator slices rows in assembly chain order.
    # Require native row counts and chain identity before using that projection.
    for assembly, output in outputs.items():
        expected = tuple(
            int_id_to_str_id(index + 1)
            for index, proto in enumerate(assembly)
            if base.protomers[proto].type == ProtomerTypes.PROTEIN
            for _ in base.sequences[proto]
        )
        probabilities = probabilities_to_numpy(output["sampling_probs"])
        if probabilities.ndim != 3 or probabilities.shape[1] != len(expected):
            raise ValueError(f"{mutator.alias!r} returned the wrong number of probability rows for {assembly!r}")
        expected_sequence = "".join(
            base.sequences[name] for name in assembly
            if base.protomers[name].type == ProtomerTypes.PROTEIN
        )
        if output.get("native_input_sequence") != expected_sequence:
            raise ValueError(f"{mutator.alias!r} returned probabilities for a different working sequence in {assembly!r}")
        if not isinstance(mutator, MultistateProteinMPNNMutator):
            if tuple(output.get("chain_letters", ())) != expected:
                raise ValueError(f"{mutator.alias!r} returned a different chain row order for {assembly!r}")
    structures = {
        name: {
            "source": str(scores.complex_paths[name]),
            "prepared": str(features.get("pdb_path", "")),
        }
        for name, features in prepared.items()
    }
    if getattr(mutator, "proposal_multistate", None) == "probability":
        rows = _state_probability_rows(base, outputs, scores, exclusions, mutator)
    else:
        probabilities = collect_proto_probabilities(scores, outputs)
        rows = base.map_rows({
            name: sort_probabilities_by_aaorder(values, mutator.aa_order)
            for name, values in probabilities.items()
        }, exclusions)
    native_sampling = {
        assembly: {
            "sample_count": int(output.get("native_sample_count", len(output["sampling_probs"]))),
            "value_domain": "sampling_probs",
            "input_sequence": output["native_input_sequence"],
            "native_residue_ids": list(output["native_residue_ids"]),
            "designed_residue_ids": [
                residue for residue, selected in zip(output["native_residue_ids"], output["chain_mask"], strict=True)
                if selected
            ],
        }
        for assembly, output in outputs.items()
    }
    return AliasProposal(
        mutator.alias, budget, (), rows,
        tuple(requests), structures, mutator.entropy_cutoff, native_sampling=native_sampling,
        realization={
            "kind": "independent_plan_from_native_probability_reduction",
            "value_domain": "sampling_probs",
            "reduction": ("per-state mean followed by equal state and shared-Segment projection"
                          if getattr(mutator, "proposal_multistate", None) == "probability"
                          else "native probability planes and shared-Segment projection"),
            "native_samples": native_sampling,
            # The plan is resampled from declared reduced probabilities. It is
            # not any selected S row of the original native sequence bank.
            "selected_native_sample": None,
        },
    )


def _commit_confident_rows(result, base, threshold):
    if threshold is None or not result.distributions:
        return result
    if result.atomic_samples:
        return result  # Native correlated samples are not decomposed into edits.
    confident = []
    for site, row in result.distributions.items():
        if site in result.committed:
            continue
        index = int(np.argmax(row))
        residue = str(get_aa_order(base.site_kind[site])[index])
        if (row[index] >= threshold and residue != base.before[site]
                and (result.entropy_cutoff is None or proposal_entropy(row) <= result.entropy_cutoff)):
            confident.append((-float(row[index]), site, residue))
    available = max(0, result.budget - len(result.committed))
    committed = {**result.committed, **{site: residue for _, site, residue in sorted(confident)[:available]}}
    return replace(result, committed=committed)


def _draw(results, base, rng, atomic_draws, *, total=None, draw_index=None):
    return realized_pool_draw(results, base, rng, atomic_draws, total=total, draw_index=draw_index)


def _edits_payload(edits, base, sources):
    return [
        {"segment": site[0], "position": site[1] + 1, "from": base.before[site],
         "to": residue, "sources": sources[site]}
        for site, residue in sorted(edits.items())
    ]


def _result_payload(result, base):
    return {
        "requests": result.requests, "structures": result.structures,
        "native_sampling": result.native_sampling,
        "concrete_samples": len(result.samples) + len(result.atomic_samples),
        "atomic_samples": [
            {
                "budget_kind": sample.budget_kind, "segment_sequences": sample.segment_sequences,
                "structures": {key: value.payload() for key, value in sample.structures.items()},
                "generated": sample.generated,
                "native_metadata": sample.native_metadata,
                "reference_constraints": [
                    {"protomer": binder, "reference": reference, "limit": limit}
                    for binder, reference, limit in sample.reference_constraints
                ],
            }
            for sample in result.atomic_samples
        ],
        "sampled_edits": [
            _edits_payload(sample, base, {site: [result.alias] for site in sample})
            for sample in result.samples
        ],
        "high_confidence_edits": _edits_payload(
            result.committed, base, {site: [result.alias] for site in result.committed},
        ),
        "distribution_sites": len(result.distributions),
        "entropy_cutoff": result.entropy_cutoff, "entropy_unit": "nats",
        "distribution": [
            {
                "segment": site[0], "position": site[1] + 1, "from": base.before[site],
                "alphabet": get_aa_order(base.site_kind[site]).tolist(),
                "sampling_probs": row.tolist(),
            }
            for site, row in sorted(result.distributions.items())
        ],
    }


def _structure_payload(structures):
    return {
        alias: next(iter(items.values())).payload() if len(items) == 1
        else {assembly: item.payload() for assembly, item in items.items()}
        for alias, items in structures.items() if items
    }


def _candidate_payload(base, draw, total):
    if len(draw.edits) > total:
        raise RuntimeError("composed proposal exceeds the stage mutation budget")
    return {
        "sequences": base.apply(draw.edits, draw.reconstruction),
        "edits": _edits_payload(draw.edits, base, draw.sources),
        "reconstruction": {
            name: {"from": base.segment_sequences[name], "to": sequence}
            for name, sequence in draw.reconstruction.items()
        },
        "structures": _structure_payload(draw.structures),
        "generated": draw.generated,
        "native_samples": draw.native_samples,
        "alias_plans": draw.alias_plans,
        **({"ranked_selection": draw.ranking} if draw.ranking else {}),
        **({"pool_eligibility": draw.eligibility} if draw.eligibility else {}),
    }


def _publish_native_generation(result, *, step, draw_index):
    from astrolabe.design.generated_structure import publish_generated_structure
    from astrolabe.design.native_flow import native_generated_proposal

    samples = []
    requests = iter(result.requests)
    for index, sample in enumerate(result.atomic_samples):
        if not sample.generated:
            samples.append(sample)
            continue
        structures = dict(sample.structures)
        records = {}
        request = next(requests)
        for assembly, native in sample.generated.items():
            if native.assembly != assembly:
                raise ValueError("native generation assembly differs from its atomic sample")
            attempt = f"{step}:{result.alias}:{draw_index}:{index}"
            index_path = publish_generated_structure(
                native, Path(resolve_runtime_context().runtime_resources.out_dir) / "generated_structures", attempt=attempt,
            )
            if index_path is None:
                raise ValueError("native generation did not publish its sequence-bound coordinates")
            native_generated_proposal(
                native, sample.segment_sequences, seed=request["seed"], attempt=attempt, index_path=index_path,
            )
            generated = native.generated
            sequences = {}
            by_chain = dict(generated.sequences)
            for chain in native.chains:
                previous = sequences.setdefault(chain.protomer, by_chain[chain.chain])
                if previous != by_chain[chain.chain]:
                    raise ValueError("generated chains disagree at a shared protomer")
            structures[assembly] = StructureProposal(
                result.alias, assembly, index_path.parent / "rfd4.generated.cif", sequences,
                generated.request_digest,
            )
            records[assembly] = {
                "step": step, "attempt": attempt, "index_path": str(index_path.resolve()),
                "request_digest": generated.request_digest, "structure_digest": generated.structure_digest,
            }
        samples.append(replace(sample, structures=structures, generated=records))
    return replace(result, atomic_samples=tuple(samples))


@contextmanager
def _stack_workspace(manager):
    """Expose only one branch at a time through the legacy sequence facade."""
    snapshot = [
        (segment, segment.sequence, copy.copy(segment.mutations), segment.pending_sequence,
         copy.copy(segment.probs), copy.copy(segment.scores))
        for segment in manager.unique_segments.values()
    ]
    run_state = resolve_runtime_context().current_run_state
    mutation_num = run_state.mutation_num
    try:
        yield
    finally:
        for segment, sequence, mutations, pending, probs, scores in snapshot:
            segment.sequence, segment.mutations, segment.pending_sequence = sequence, mutations, pending
            segment.probs, segment.scores = probs, scores
        manager.refresh_protomers()
        run_state.mutation_num = mutation_num


def _queue_draw(manager, base, draw):
    manager.add_mutations(
        [(name, (position, base.before[name, position], residue, 0., 0.))
         for (name, position), residue in draw.edits.items()],
        len(draw.edits),
    )
    for name, sequence in draw.reconstruction.items():
        manager.segments[name].stage_sequence(sequence)


def _adapter(request):
    from astrolabe.mutators.structure_inputs import mutation_structure_input

    # The composition owner prepares the selected coordinates before any
    # adapter can build native features, including in sequential branches.
    working = request.runtime.get("mutator_visible_upstream_sequences")
    structure_kwargs = {} if working is None else {
        "working_sequences": working,
        "sequence_binding": request.runtime.get("mutator_visible_upstream_binding"),
    }
    with mutation_structure_input(request.mutator, request.scores, request.runtime, **structure_kwargs) as prepared:
        return _prepared_adapter(replace(request, scores=prepared))


def _prepared_adapter(request):
    mutator = request.mutator
    family = PROPOSAL_ADAPTERS[mutator.proposal_kind]
    if family == "local":
        payload = _cpu_payload(request)
        client = request.pool.client("mcmc_proposal", _CPU_FACTORY)
        return _dispatch_cpu_proposal(client, mutator.alias, request.budget, request.count,
                                      request.seed, payload)
    if family == "mpnn":
        return _mpnn_proposal(
            mutator, request.base, request.scores, request.runtime, request.budget,
        )
    if family == "vdm_pair":
        return _vdm_proposal(request)
    if family == "vdm_ligand":
        from astrolabe.mutators.vdm_ligand import propose_ligand_batch
        return propose_ligand_batch(request)
    if family == "motifbreaker":
        return _motif_proposal(request)
    if family == "sequence":
        from astrolabe.mutators.proposal_sequence import propose_sequence
        return propose_sequence(request)
    if family == "specialized":
        from astrolabe.mutators.proposal_specialized import propose_specialized
        return propose_specialized(request)
    if family == "coupled":
        from astrolabe.mutators.proposal_coupled import propose_coupled
        return propose_coupled(request)
    raise ValueError(f"{mutator.alias!r}: no unified proposal adapter")


class ProposalDaemonPool:
    """Lazy owners for one trajectory, not one owner per alias/step/candidate."""

    def __init__(self):
        self.clients = {}

    def client(self, backend, factory, *, label=None):
        if (backend, factory) not in self.clients:
            client = NativeModelClient(
                backend, factory, {}, poolable=False, explicit_seed_only=(factory in _CPU_FACTORIES),
            )
            resolve_runtime_context().components.resource_owner.add(
                client, label or f"mutator.proposal_batch.{backend}",
            )
            self.clients[backend, factory] = client
        return self.clients[backend, factory]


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


class OrdinaryMutationProposals:
    """Adapt one ordinary alias invocation while preserving the existing stack."""

    def __init__(self, journal=None, *, daemons=None):
        self.daemons = daemons if daemons is not None else ProposalDaemonPool()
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
            self.cpu_client = self.daemons.client(
                "mcmc_proposal", _TRAJECTORY_CPU_FACTORY,
                label="mutator.ordinary_cpu_proposals",
            )
        client = self.cpu_client
        request_id = uuid.uuid4().hex
        reply = client.request({
            "protocol": TRAJECTORY_PROPOSAL_PROTOCOL, "request_id": request_id,
            "alias": alias, "policy": policy, "random_state": random_state, **payload,
        })
        try:
            _verify_cpu_reply_header(reply, request_id=request_id, alias=alias, policy=policy)
            if not {"result", "random_state"} <= reply.keys():
                raise ValueError("reply missing result or random_state")
        except ValueError as error:
            raise RequestOutcomeUnknown(f"Unverified ordinary Mutator reply for {request_id}") from error
        return _CPUProposalResult(reply["result"], reply["random_state"])

    def mutate(self, mutator, protomers, scores, runtime, *, slot, stage, accepted_revision):
        design_state = resolve_runtime_context().design_state
        manager = design_state.segment_manager
        local = manager.sampling_copy(include_pending=True)
        compute = prepare = None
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
                mutator._stage_ranked_mutations(edits, mutation_manager=local)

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
                sequences, mutator.last_mutation_telemetry, _ = output
                return mutator.prepare_mutation_output(
                    sequences, protomers, scores, runtime, mutation_manager=local,
                )

        elif kind in MPNN_PROPOSAL_TYPES or kind in {"esm2", "esmif", "esm3"}:
            def apply(output, _protomers, scores, runtime):
                edits, budget = mutator._sample_mutation_output(
                    output, scores, runtime, sampling_manager=local,
                )
                local.add_mutations(edits, budget)

        elif kind == "rfd4":
            prepare = mutator.prepare_native_mutation
            compute = mutator.generate_prepared

            def apply(output, _protomers, _scores, runtime):
                mutator._validate_boundary(runtime)
                return mutator.apply_prepared_generation(output, local)

        else:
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
                result = mutator.prepare_mutation_output(
                    output, protomers, scores, runtime, mutation_manager=local,
                )
                if kind in {"carbondesign", "dynamicmpnn", "motifbreaker"}:
                    return None
                return result

        working = tuple(
            (name, str(proto.sequence)) for name, proto in design_state.protomers.items()
        )
        gate = runtime.get("transition_consistency_gate_context")
        binding = OrdinaryProposalBinding(
            int(runtime["step"]), stage, accepted_revision, slot, mutator.alias,
            mutator.proposal_kind, "primary", working, _pending_segments(manager),
            gate.target_stage if gate is not None else stage,
        )

        def compute_prepared(phase, prepared, input_scores, compute_sync):
            request = PreparedOrdinaryProposal(
                replace(binding, phase=phase, evaluation_invocations=_evaluation_invocation_ids(input_scores)),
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
        if rejection is not None:
            raise rejection
        return result


def run_proposal_batch(args, stage_manager, scores, runtime_config, *, step=1, pool=None,
                       draw_limit=None, selector_contexts=None, claim_cpu_refill=None):
    """Return bounded proposals; do not evaluate or accept them."""
    settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
    ctx = resolve_runtime_context()
    manager = ctx.design_state.segment_manager
    mutators = stage_manager.current_mutators
    raw_settings = args.mutator.proposal_batch
    if ("rank_by" in raw_settings or "rank_temperature" in raw_settings
            or raw_settings.get("selection") == "ranked_pool"):
        raise ValueError("Cross-Mutator ranking is unsupported: remove rank_by, rank_temperature and "
                         "selection: ranked_pool; realized pool overlaps are resolved randomly")
    if settings.selection == "auto" and stage_manager.has_explicit_mutator_weights:
        settings = replace(settings, selection="allocated")
    elif settings.selection in {"auto", "ranked_pool"}:
        settings = replace(settings, selection="remaining" if settings.mode in {"stack", "sequential"}
                           else "realized", rank_by=None)
    for mutator in mutators:
        declare = getattr(mutator, "declare_variable_topology", None)
        if callable(declare):
            declare()
    base = _Base(ctx.design_state.protomers, manager)
    ctx.current_run_state.step = step
    runtime = build_mutator_runtime_config(step=step, former_config=dict(runtime_config))
    total = current_mutation_count(runtime=ctx)
    runtime["proposal_total_budget"] = total
    runtime["vdm_ligand_batch_reservations"] = set()
    pool = pool if pool is not None else ProposalDaemonPool()
    count = settings.count if draw_limit is None else min(settings.count, draw_limit)
    placement_banks = {mutator.alias for mutator in mutators if getattr(mutator, "samples_pair_bank", False)}

    def seeded(purpose):
        return _proposal_seed(args.seed, step, purpose)

    first_results = {}
    proposal_calls = []
    budgets = {}
    frames = {}
    failures = []
    pool_failures = []
    empty_selections = set()

    def allocated_budget(mutator, remaining=None):
        if settings.selection in {"realized", "remaining"}:
            limit = total if remaining is None else remaining
            maximum = getattr(mutator, "max_mutations", None)
            return limit if maximum is None else min(limit, maximum)
        budget = current_mutation_count(
            alias=mutator.alias, maximum=getattr(mutator, "max_mutations", None),
            unordered=(settings.mode == "unordered"),
            runtime=ctx,
        )
        return budget if remaining is None else min(budget, remaining)

    def prepare_request(mutator, current, structures, handoff, draw_index, budget, sequence_binding=None):
        contexts = []
        alias_runtime = {
            **runtime, **handoff, "proposal_selector_protomers": current.protomers,
            "mutator_visible_upstream_sequences": (
                current.sequences if current.sequences != base.sequences
                and mutator.see_previous_mutations is not False else None
            ),
            "proposal_protected_positions": {
                name: [position for position, site in enumerate(current.sites[name]) if site in current.protected]
                for name in current.mutable_protomers
            },
            "current_mutator_alias": mutator.alias, "mutator_selector_score_contexts": contexts,
            "mutator_visible_upstream_binding": sequence_binding,
        }
        reference = settings.structure_refs.get(mutator.alias)
        if reference:
            alias_runtime["proposal_structure_source_alias"] = structure_source_alias(reference)
        input_scores = _project_structure(scores, current, reference, structures)
        native_seed = seeded(mutator.alias if not draw_index else f"{mutator.alias}:branch:{draw_index}")
        native_count = 1 if reference and structure_source_alias(reference) in placement_banks else count
        request = ProposalRequest(
            mutator, current, input_scores, alias_runtime, budget, native_count, native_seed, pool,
            settings.commit_probability, step, draw_index, structures,
        )
        return request, contexts

    def obtain(mutator, current, structures, handoff, handoff_keys, draw_index, *, prepared=None, remaining=None,
               sequence_binding=None):
        budget = (min(allocated_budget(mutator, remaining), len(current.before.keys() - current.protected))
                  if prepared is None else prepared[0].budget)
        key = (
            mutator.alias, budget, tuple(current.segment_sequences.items()), tuple(sorted(current.protected)),
            tuple((alias, name, str(bound.path), bound.request_id)
                  for alias, items in structures.items() for name, bound in items.items()),
            tuple(handoff_keys),
            () if sequence_binding is None else sequence_binding.edits,
            # The Designer adapter emits one combination per request. Its
            # native geometry pool already reuses the same search across draws.
            draw_index if mutator.proposal_kind == "vdm_ligand" else None,
        )
        if key in frames:
            cached = frames[key]
            if isinstance(cached, ProposalInfeasible):
                raise cached
            return cached
        if prepared is None:
            request, contexts = prepare_request(mutator, current, structures, handoff, draw_index, budget, sequence_binding)
        else:
            request, contexts, frozen, result = prepared
        with capture_native_proposal_requests() as receipts, proposal_condition_scores(scores), proposal_allocation(mutator.alias, budget):
            try:
                if prepared is None:
                    result = _adapter(request)
                elif result is None:
                    client = (
                        pool.client("mcmc_proposal", _CPU_FACTORY)
                        if isinstance(frozen, FrozenCpuProposal) else None
                    )
                    result = frozen.dispatch(client, _dispatch_cpu_proposal)
            except EmptyMutationSelection:
                empty_selections.add(mutator.alias)
                frames[key] = None
                return None
            except ProposalInfeasible as error:
                if receipts and not getattr(error, "proposal_request", None):
                    error.proposal_request = receipts[-1]
                frames[key] = error
                raise
        if result.alias != mutator.alias or result.budget != budget:
            raise ValueError("native proposal changed the assigned alias or point budget")
        if not result.requests and receipts:
            result = replace(result, requests=tuple(receipts))
        result = _commit_confident_rows(result, current, request.commit_probability)
        result = _publish_native_generation(result, step=step, draw_index=draw_index)
        budgets[result.alias] = result.budget
        payload = _result_payload(result, current)
        first_results.setdefault(result.alias, payload)
        ordinal = len(proposal_calls)
        proposal_calls.append({
            "alias": result.alias, "before_sequences": current.sequences,
            "draw_index": draw_index, **payload,
        })
        frame = (result, tuple(contexts), ordinal)
        frames[key] = frame
        return frame

    purpose = "stack" if settings.mode == "sequential" else settings.mode
    rng = np.random.default_rng(seeded(f"{purpose}-composition"))
    diagnostic_rng = not runtime.get("proposal_trial")
    rng_before = copy.deepcopy(rng.bit_generator.state) if diagnostic_rng else None
    atomic_draws = AtomicDraws(rng)
    duplicates = 0
    draw_order = []
    draw_sources = []
    draw_attempts = []
    candidates = []
    seen = {}

    def retain(candidate, contexts):
        nonlocal duplicates
        identity = (
            tuple(sorted(candidate["sequences"].items())),
            tuple((alias, json.dumps(value, sort_keys=True)) for alias, value in sorted(candidate["structures"].items())),
            tuple(sorted(candidate["generated"])),
        )
        if identity in seen:
            index = seen[identity]
            candidates[index]["draws"] += 1
            duplicates += 1
        else:
            index = seen[identity] = len(candidates)
            candidates.append({**candidate, "draws": 1})
        draw_order.append(index)
        draw_sources.append(candidate["edits"])
        draw_attempts.append({
            "candidate_index": index, "edits": candidate["edits"], "native_samples": candidate["native_samples"],
            "alias_plans": candidate["alias_plans"],
            **({"steps": candidate["steps"]} if "steps" in candidate else {}),
            **({"ranked_selection": candidate["ranked_selection"]} if "ranked_selection" in candidate else {}),
            **({"pool_eligibility": candidate["pool_eligibility"]} if "pool_eligibility" in candidate else {}),
        })
        if selector_contexts is not None:
            selector_contexts.append(tuple(contexts))

    def reject(error):
        failures.append(error)
        draw_attempts.append({
            "candidate_index": None, "reason": error.reason,
            "request": getattr(error, "proposal_request", None),
        })
        if selector_contexts is not None:
            selector_contexts.append(())

    def check_reference_budget(constraints, candidate, *, request=None):
        exceeded = exceeded_stack_reference_budget(constraints, candidate["sequences"].__getitem__)
        if exceeded is not None:
            binder, limit = exceeded
            error = ProposalInfeasible(
                "vdm_stack_reference_budget_exceeded",
                f"composed proposal exceeds the original-parent reference budget of {limit} for {binder}",
            )
            error.proposal_request = request
            raise error

    def stack_candidate(draw_index):
        steps = []
        last_source = {}
        occupied = set()
        sequence_constraints = []
        structures, handoff, generated, native_samples, reconstructions = {}, {}, {}, {}, set()
        handoff_keys = []
        contexts = []
        alias_plans = []
        with _stack_workspace(manager):
            sequence_provenance = MutationSequenceProvenance(manager)
            for mutator in mutators:
                working = _Base(ctx.design_state.protomers, manager)
                consumed = sum(working.before[site] != letter for site, letter in base.before.items()
                               if site[0] not in reconstructions)
                remaining = total - consumed
                if settings.selection == "remaining":
                    if remaining == 0:
                        steps.append({"alias": mutator.alias, "status": "skipped_budget_exhausted", "edits": []})
                        continue
                parent_view = base.segment_sequences if mutator.see_previous_mutations is False else None
                with mutation_sequence_view(manager, parent_sequences=parent_view, occupied=occupied):
                    current = _Base(ctx.design_state.protomers, manager)
                    current.protected.update(occupied)
                    frame = obtain(
                        mutator, current, structures, handoff, handoff_keys, draw_index, remaining=remaining,
                        sequence_binding=(sequence_provenance.binding(occupied) if parent_view is None else None),
                    )
                    if frame is None:
                        steps.append({"alias": mutator.alias, "status": "skipped_empty_selection"})
                        continue
                    result, selected_contexts, call = frame
                    selected = _draw((result,), current, rng, atomic_draws, total=remaining, draw_index=draw_index)
                alias_plans.extend(selected.alias_plans)
                contexts.extend(selected_contexts)
                occupied.update(selected.edits)
                occupied.update((name, position) for name, sequence in selected.reconstruction.items()
                                for position in range(len(sequence)))
                step_payload = _candidate_payload(working, selected, result.budget)
                sequence_constraints.extend(selected.reference_constraints)
                check_reference_budget(sequence_constraints, step_payload,
                                       request=result.requests[-1] if result.requests else None)
                branch_structures = result.structures
                if result.alias in placement_banks:
                    branch_structures = {
                        assembly: bound.payload()
                        for assembly, bound in selected.structures.get(result.alias, {}).items()
                    }
                steps.append({
                    "alias": result.alias, "before_sequences": current.sequences,
                    **step_payload, "structures": branch_structures, "proposal_call": call,
                })
                last_source.update(selected.sources)
                reconstructions.update(selected.reconstruction)
                if mutator.proposal_kind in {"vdm_pair", "vdm_ligand", "rfd4"}:
                    structures.setdefault(mutator.alias, {})
                structures.update(selected.structures)
                generated.update(selected.generated)
                native_samples.update(selected.native_samples)
                handoff.update(selected.handoff)
                handoff_keys.extend(selected.handoff_keys)
                _queue_draw(manager, working, selected)
                sequence_provenance.record_pending(manager, f"{step}:{call}:{mutator.alias}")
                sequence_provenance.apply(manager)
            final = _Base(ctx.design_state.protomers, manager)
            net = Draw(
                edits={site: residue for site, residue in final.before.items()
                       if site[0] not in reconstructions and residue != base.before[site]},
                sources=last_source,
                reconstruction={name: final.segment_sequences[name] for name in reconstructions},
                native_samples=native_samples,
                alias_plans=alias_plans,
                structures={
                    alias: {name: item for name, item in items.items() if item.matches(final.sequences)}
                    for alias, items in structures.items()
                },
            )
            net.generated = {
                assembly: record for assembly, record in generated.items()
                if any(assembly in items and items[assembly].request_id == record["request_digest"]
                       for items in net.structures.values())
            }
            return {**_candidate_payload(base, net, total), "steps": steps}, contexts

    if settings.mode in ("stack", "sequential"):
        for index in range(count):
            try:
                candidate, contexts = stack_candidate(index)
                retain(candidate, contexts)
            except ProposalInfeasible as error:
                reject(error)
    else:
        with _stack_workspace(manager):
            try:
                ordered = ([] if settings.selection == "realized" and total == 0
                           else sorted(mutators, key=lambda item: item.alias))
                prepared = {}
                skipped_aliases = set()
                if claim_cpu_refill is not None:
                    for mutator in ordered:
                        request, contexts = prepare_request(mutator, base, {}, {}, 0, allocated_budget(mutator))
                        try:
                            with proposal_condition_scores(scores), proposal_allocation(mutator.alias, request.budget):
                                if _cpu_prefetch_compatible(mutator):
                                    frozen = FrozenCpuProposal.prepare(
                                        mutator.alias, request.budget, request.count, request.seed, _cpu_payload(request),
                                    )
                                elif callable(getattr(mutator, "prepare_frozen_prefetch", None)):
                                    frozen = mutator.prepare_frozen_prefetch(request)
                                    if not isinstance(frozen, (FrozenCpuProposal, FrozenGenericProposal)):
                                        raise TypeError(
                                            f"{mutator.alias!r}.prepare_frozen_prefetch must return "
                                            "FrozenCpuProposal or FrozenGenericProposal"
                                        )
                                else:
                                    continue
                        except EmptyMutationSelection:
                            empty_selections.add(mutator.alias)
                            skipped_aliases.add(mutator.alias)
                            continue
                        prepared[mutator.alias] = request, contexts, frozen
                    # Check the entire next batch against actual next-step inputs
                    # before composing or issuing any replacement alias request.
                    claimed = claim_cpu_refill(tuple(item[2] for item in prepared.values()))
                    prepared = {alias: (*item, claimed.get(alias)) for alias, item in prepared.items()}
                frames_for_draw = []
                for mutator in ordered:
                    if mutator.alias in skipped_aliases:
                        continue
                    try:
                        frame = obtain(mutator, base, {}, {}, (), 0, prepared=prepared.get(mutator.alias))
                        if frame is not None:
                            frames_for_draw.append(frame)
                    except ProposalInfeasible as error:
                        if settings.selection != "realized":
                            raise
                        pool_failures.append({"alias": mutator.alias, "reason": error.reason,
                                              "request": getattr(error, "proposal_request", None)})
                        last_pool_error = error
                if not frames_for_draw and pool_failures:
                    raise last_pool_error
                proposals = [frame[0] for frame in frames_for_draw]
                contexts = [item for frame in frames_for_draw for item in frame[1]]
                for draw_index in range(count):
                    selected = _draw(proposals, base, rng, atomic_draws, total=total, draw_index=draw_index)
                    candidate = _candidate_payload(base, selected, total)
                    try:
                        check_reference_budget(selected.reference_constraints, candidate)
                    except ProposalInfeasible as error:
                        reject(error)
                    else:
                        retain(candidate, contexts)
            except ProposalInfeasible as error:
                reject(error)
    if mutators and len(empty_selections) == len(mutators) and not proposal_calls:
        logging.warning("All Mutators at step %s have empty Position Selectors; no mutation was proposed.", step)
    rejection = failures[0] if failures and not candidates else None
    return {
        "protocol": _PROTOCOL, "status": "proposed" if rejection is None else "infeasible",
        "reason": rejection.reason if rejection is not None else None, "mode": settings.mode,
        **({"selection": settings.selection, "rank_by": settings.rank_by, "pool_infeasible": pool_failures}
           if settings.selection != "allocated" else {}),
        "rejection_request": getattr(rejection, "proposal_request", None),
        "outcome": "infeasible" if rejection is not None else "zero_budget" if total == 0 else (
            "edits" if any(candidate["edits"] or candidate["reconstruction"] for candidate in candidates)
            else "structure" if any(candidate["structures"] for candidate in candidates) else "no_edit"
        ),
        "seed": args.seed, "step": step, "before_sequences": base.sequences,
        # Trial recovery uses Runtime's RNGReceipt and the retained draw cursor.
        # This local generator has completed; its state is diagnostic only.
        **({"composition_rng": {"seed": seeded(f"{purpose}-composition"),
                              "before": rng_before, "after": rng.bit_generator.state}}
           if diagnostic_rng else {}),
        "requested_candidates": settings.count, "returned_candidates": len(candidates),
        "duplicate_draws": duplicates, "global_mutation_budget": total,
        "stage_budgets": budgets,
        "mutators": first_results,
        "proposal_calls": proposal_calls,
        "draw_order": draw_order,
        "draw_sources": draw_sources,
        "draw_attempts": draw_attempts,
        "candidates": candidates,
    }


def _parent_batch_blockers(mutators):
    """Per-attempt scientific dependencies, not a list of supported backends."""
    from astrolabe.selectors.utils import is_parent_bound_selector

    blockers = []
    for mutator in mutators:
        alias = getattr(mutator, "alias", type(mutator).__name__)
        owner = getattr(mutator, "proposal_input_owner", mutator)
        selectors = {option: getattr(owner, option, None)
                     for option in ("position_selector", "helix_selector", "loop_selector")}
        membrane_labels = getattr(owner, "membrane_label_selectors", None)
        if membrane_labels:
            selectors.update({f"membrane_label_selectors.{label}": selector
                              for label, selector in membrane_labels.items()})
        else:
            selectors["membrane_selector"] = getattr(owner, "membrane_selector", None)
        for option, selector in selectors.items():
            if not is_parent_bound_selector(selector, default_identity="chain", mutation=True):
                blockers.append(f"{alias}.{option}")
        if not is_parent_bound_selector(getattr(mutator, "center_selector", None), default_identity="complex"):
            blockers.append(f"{alias}.center_selector")
        predocker_names = getattr(owner, "predocker", None)
        if predocker_names:
            names = (predocker_names,) if isinstance(predocker_names, str) else tuple(predocker_names)
            predockers = resolve_runtime_context().components.predockers
            for name in names:
                processor = predockers.get(name)
                if processor is None or not getattr(processor, "supports_parent_batch_reuse", False):
                    blockers.append(f"{alias}.predocker:{name}.not_parent_batch_reusable")
        if (getattr(mutator, "feedback", None) or {}).get("repair_unsatisfied_attempts", False):
            blockers.append(f"{alias}.attempt_feedback")
        if isinstance(mutator, PoreBlockingSubstitutionMutator) and (
            mutator.active_steps is not None or mutator.active_step_interval is not None or len(mutators) != 1
        ):
            blockers.append(f"{alias}.activation_schedule")
    return blockers


def _proposal_parent_files(mutators, scores):
    # Published Evaluator evidence is immutable. A replaced or rewritten input
    # cannot inherit the ready queue; the next native scan rechecks its digest.
    paths = {str(value) for value in scores.complex_paths.values() if value}
    for mutator in mutators:
        for option in ("library_path", "site_map_path", "cg_atommap"):
            if value := getattr(mutator, option, None):
                paths.add(str(value))
        if value := (getattr(mutator, "feedback", None) or {}).get("fixed_plan_path"):
            paths.add(str(value))
    return tuple(file_stamp(path) for path in sorted(paths))


class ProposalSupplyRouter:
    """Route evaluator receipts to the parent-local proposal supply that issued them."""

    def __init__(self):
        self._owners = {}
        self._lock = threading.RLock()

    def register(self, supply, slot_id):
        with self._lock:
            existing = self._owners.get(slot_id)
            if existing is not None and existing is not supply:
                raise ValueError(f"proposal slot {slot_id!r} has multiple supply owners")
            self._owners[slot_id] = supply

    def _owner(self, slot_id):
        with self._lock:
            try:
                return self._owners[slot_id]
            except KeyError:
                raise KeyError(f"proposal slot {slot_id!r} has no registered supply owner") from None

    def owner_for(self, slot_id):
        return self._owner(slot_id)

    def verify_evaluator_input(self, slot_id, input_identity):
        return self._owner(slot_id).verify_evaluator_input(slot_id, input_identity)

    def bind_evaluator_input(self, slot_id, **kwargs):
        return self._owner(slot_id).bind_evaluator_input(slot_id, **kwargs)

    def record_evaluation(self, slot_id, **kwargs):
        return self._owner(slot_id).record_evaluation(slot_id, **kwargs)

    def consume_current(self, slot_id, **kwargs):
        return self._owner(slot_id).consume_current(slot_id, **kwargs)

    def invalidate(self, reason="invalidated"):
        with self._lock:
            owners = tuple(dict.fromkeys(self._owners.values()))
        for supply in owners:
            supply.invalidate(reason)


class TrajectoryProposalSupply:
    """Bounded ready draws for the existing Trial/Evaluator consumer.

    count caps retained draw attempts, dispatch_count caps candidate evaluator
    inputs prepared for bounded handoff. Preparation never invokes the Evaluator;
    its calls and Decisions remain serial and within the configured run budget.
    """

    def __init__(self, *, prefetch=False, daemons=None, supply_id=None, buffer_capacity=None):
        if buffer_capacity is not None and (type(buffer_capacity) is not int or buffer_capacity < 1 or prefetch):
            raise ValueError("buffer_capacity requires a positive capacity and synchronous batch supply")
        self.buffer_capacity = buffer_capacity
        self._in_flight_slots = 0
        if supply_id is not None and (not isinstance(supply_id, str) or not supply_id
                                      or supply_id in {".", ".."}
                                      or Path(supply_id).name != supply_id):
            raise ValueError("supply_id must be one path component")
        self.daemons = daemons if daemons is not None else ProposalDaemonPool()
        self.supply_id = supply_id
        self.last_refilled = False
        self.prefetch = ProposalPrefetch(self._publish_prefetch) if prefetch else None
        self.draw_window = ParentDrawWindow(self._publish) if prefetch else None
        self.slot_records = {}
        self._slot_lock = threading.RLock()
        self.readiness = {"requests": 0, "queue_empty_requests": 0,
                          "proposal_request_latency_ns": 0,
                          "starvation_wait_ns": 0,
                          "ready_hits": 0,
                          "refill_count": 0,
                          "discarded_on_parent_change": 0,
                          "preparation_barrier_wait_ns": 0,
                          "prefetch_claim_wait_ns": 0,
                          "producer_overlap_sample_ns": 0, "producer_windows_omitted": 0,
                          "producer_window_samples": 0, "producer_duration_ns": 0,
                          "preparation_overlap_ns": 0,
                          "evaluator_handoffs": 0, "ready_handoffs": 0,
                          "ready_slot_total": 0, "dispatch_capacity_total": 0,
                          "evaluator_windows": [], "handoffs": [],
                          "preparation_failures": [],
                          "evaluator_windows_omitted": 0, "handoffs_omitted": 0,
                          "preparation_failures_omitted": 0}
        self.receipt_dir = None
        self._clear_pool()

    def _clear_pool(self):
        self.parent = None
        self.scores = None
        self.receipt = None
        self.selector_contexts = ()
        self.cpu_requests = ()
        self.next_draw = 0
        self.input_files = ()
        self.evaluations = {}
        self.parent_identity = None
        self.active_slot_id = None

    @property
    def ready_draws(self):
        return 0 if self.receipt is None else len(self.receipt["draw_attempts"]) - self.next_draw

    @property
    def _retained_slots(self):
        # Even consumed draw positions remain in the immutable native receipt
        # until refill/invalidation. Prepared sibling inputs are separate copies.
        draws = 0 if self.receipt is None else len(self.receipt["draw_attempts"])
        return draws + len(self.evaluations)

    @contextmanager
    def _reserve_slots(self, count, *, optional=False):
        if self.buffer_capacity is None:
            yield True
            return
        with self._slot_lock:
            occupied = self._retained_slots + self._in_flight_slots
            admitted = occupied + count <= self.buffer_capacity
            if admitted:
                self._in_flight_slots += count
                if occupied + count > self.readiness.get("slot_high_water", 0):
                    self.readiness["slot_high_water"] = occupied + count
                    self.readiness["slot_peak"] = {
                        "batch_draws": self._retained_slots - len(self.evaluations),
                        "prepared_siblings": len(self.evaluations), "in_flight": self._in_flight_slots,
                    }
            elif optional:
                self.readiness["preparation_deferrals"] = self.readiness.get("preparation_deferrals", 0) + 1
            else:
                raise ValueError(f"Cannot admit indivisible refill of {count} draws: "
                                 f"{occupied}/{self.buffer_capacity} supply slots occupied")
        try:
            yield admitted
        finally:
            if admitted:
                with self._slot_lock:
                    self._in_flight_slots -= count
                    self.readiness["retained_high_water"] = max(
                        self.readiness.get("retained_high_water", 0), self._retained_slots,
                    )

    def prepare_sibling_if_space(self, step, build):
        """One preparation lane; transfer its reservation to a retained input."""
        with self._reserve_slots(1, optional=True) as admitted:
            if admitted:
                prepared = build()
                if prepared is not None:
                    self.evaluations[step] = prepared
                    if self.buffer_capacity is not None:
                        self.readiness["siblings_prepared"] = self.readiness.get("siblings_prepared", 0) + 1
            return admitted

    def starvation_telemetry(self):
        """Snapshot anti-starvation counters and wait timings for this supply."""
        with self._slot_lock:
            starvation_ns = int(self.readiness["starvation_wait_ns"])
            return {
                "starvation_wait_ns": starvation_ns,
                "starvation_wait_ms": starvation_ns / 1_000_000.0,
                "ready_hits": int(self.readiness["ready_hits"]),
                "refill_count": int(self.readiness["refill_count"]),
                "discarded_on_parent_change": int(self.readiness["discarded_on_parent_change"]),
                "requests": int(self.readiness["requests"]),
                "queue_empty_requests": int(self.readiness["queue_empty_requests"]),
                "prefetch_claim_wait_ns": int(self.readiness["prefetch_claim_wait_ns"]),
            }

    def checkpoint(self, current_scores):
        """Retain the undispatched draws only while their parent is current."""
        pool = None if self.scores is not current_scores or self.receipt is None else {
            "parent": self.parent, "receipt": self.receipt,
            "selector_contexts": self.selector_contexts, "next_draw": self.next_draw,
            "input_files": self.input_files,
            "parent_identity": self.parent_identity,
        }
        if self.prefetch is None:
            return {**(pool or {}), "buffer_capacity": self.buffer_capacity, "slot_records": self.slot_records,
                    "readiness": self.readiness}
        serializable_requests = (
            tuple(asdict(request) for request in self.cpu_requests)
            if all(isinstance(request, FrozenCpuProposal) for request in self.cpu_requests)
            else ()
        )
        return {"pool": pool, "draw_generation": self.draw_window.generation,
                "cpu_requests": serializable_requests,
                "pending": self.prefetch.checkpoint(), "slot_records": self.slot_records,
                "readiness": self.readiness}

    def restore_checkpoint(self, state, current_scores, *, final=False):
        if state is not None and state.get("buffer_capacity") != self.buffer_capacity:
            raise ContractConflict("Trajectory supply buffer_capacity changed on resume")
        if self.draw_window is not None:
            self.draw_window.invalidate("restore")
            self.draw_window.generation = (state or {}).get("draw_generation", 0)
        self._clear_pool()
        if state is not None:
            self.slot_records = {
                slot_id: slot for slot_id, slot in state.get("slot_records", {}).items()
                if slot.get("state") not in {"consumed", "stale", "proposal_rejected", "failed"}
            }
            restored_readiness = state.get("readiness", {})
            self.readiness = {
                **self.readiness,
                **restored_readiness,
                **{name: list(restored_readiness.get(name, ()))[:_READINESS_EVENT_LIMIT]
                   for name in ("evaluator_windows", "handoffs", "preparation_failures", "invalidations")},
                **{f"{name}_omitted": max(0, int(restored_readiness.get(f"{name}_omitted", 0)))
                   for name in ("evaluator_windows", "handoffs", "preparation_failures", "invalidations")},
            }
        if self.prefetch is not None and state is not None:
            if state["pending"] is not None:
                self.prefetch.restore(
                    state["pending"], scores=current_scores,
                    client=self.daemons.client("mcmc_proposal", _CPU_FACTORY),
                    dispatch=_dispatch_cpu_proposal, final=final,
                )
            cpu_requests = state["cpu_requests"]
            self.cpu_requests = tuple(FrozenCpuProposal(**request) for request in cpu_requests)
        if state is None:
            return
        pool = state.get("pool") if self.prefetch is not None else state
        if pool is not None and "parent" not in pool:
            pool = None
        if pool is None:
            return
        self.parent = pool["parent"]
        if self.buffer_capacity is not None and len(pool["receipt"]["draw_attempts"]) > self.buffer_capacity:
            raise ContractConflict("Checkpoint retains more draw slots than the trajectory buffer permits")
        self.receipt = pool["receipt"]
        self.selector_contexts = pool["selector_contexts"]
        self.next_draw = pool["next_draw"]
        self.input_files = pool.get("input_files", ())
        self.parent_identity = pool.get("parent_identity")
        if not 0 <= self.next_draw <= len(self.receipt["draw_attempts"]):
            raise ValueError("Invalid trajectory proposal draw cursor")
        self.scores = current_scores

    def invalidate(self, reason="run_failed"):
        had_suffix = self.ready_draws > 0
        self._record_unused_suffix(reason)
        if self.draw_window is not None:
            self.draw_window.invalidate(reason)
        self._stale_unconsumed_slots(reason)
        self._clear_pool()
        if self.prefetch is not None:
            self.prefetch.discard(reason)
        if had_suffix:
            self._write_readiness()

    def _record_unused_suffix(self, reason):
        if self.ready_draws <= 0:
            return
        with self._slot_lock:
            if reason not in {"run_ended", "run_failed"}:
                self.readiness["discarded_on_parent_change"] += self.ready_draws
            self._record_readiness_event("invalidations", {
                "reason": reason, "parent_identity": self.parent_identity,
                "supply_step": self.receipt["step"], "first_unused_draw": self.next_draw,
                "unused_draws": self.ready_draws, "prepared_slots": len(self.evaluations),
            })

    def _stale_unconsumed_slots(self, reason):
        for record in tuple(self.slot_records.values()):
            if record.get("state") in {"proposal_staged", "ready", "evaluated"}:
                self._transition_slot(record["slot_id"], "stale", reason=reason)
        self.evaluations.clear()

    def _pool_invalidation_reason(self, parent, scores):
        if not self.inputs_current() or (self.parent is not None and self.parent[8] != parent[8]):
            return "input_changed"
        if self.parent is not None and self.parent[1] != parent[1]:
            return "stage_changed"
        if self.parent is not None and self.parent[0] != parent[0]:
            return "parent_changed"
        if self.scores is not scores:
            return "evidence_changed"
        return "proposal_context_changed"

    def shutdown(self, reason="run_ended"):
        if self.draw_window is not None:
            self.draw_window.invalidate(reason)
        if self.prefetch is not None:
            self.prefetch.close(reason)

    @contextmanager
    def running(self):
        """Settle late errors before run provenance and native-client shutdown."""
        try:
            yield
        except BaseException as error:
            try:
                self.invalidate("run_failed")
                self.shutdown("run_failed")
            except BaseException as late_error:
                error.add_note(f"Speculative proposal also failed during drain: {late_error!r}")
                for note in getattr(late_error, "__notes__", ()):
                    error.add_note(note)
            raise
        else:
            self.invalidate("run_ended")
            self.shutdown()

    @staticmethod
    def _publish(path, payload):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with atomic_text_writer(path) as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")

    def _publish_prefetch(self, path, payload):
        self._publish(path, payload)
        if payload.get("status") in {"ready", "discarded", "unknown", "failed"}:
            self._record_prefetch_metrics(payload)

    @staticmethod
    def _identity(value):
        payload = json.dumps(value, separators=(",", ":"), sort_keys=True,
                             default=str, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _record_slot(self, slot):
        """Update live dispatch state; the trajectory checkpoint persists it."""
        with self._slot_lock:
            if slot["state"] in {"consumed", "stale", "proposal_rejected", "failed"}:
                self.slot_records.pop(slot["slot_id"], None)
            else:
                self.slot_records[slot["slot_id"]] = slot

    def _transition_slot(self, slot_id, state, *, reason=None, **details):
        with self._slot_lock:
            slot = self.slot_records.get(slot_id)
            if slot is None:
                return
            previous = slot["state"]
            if previous in {"consumed", "stale", "proposal_rejected", "failed"}:
                return
            slot = {**slot, **details, "state": state}
            if reason is not None:
                slot["reason"] = reason
            slot.setdefault("transitions", []).append({
                "state": state, "reason": reason, "time_ns": time.monotonic_ns(),
            })
            self._record_slot(slot)

    def _record_readiness_event(self, name, event):
        events = self.readiness.setdefault(name, [])
        if len(events) < _READINESS_EVENT_LIMIT:
            events.append(event)
        else:
            omitted = f"{name}_omitted"
            self.readiness[omitted] = self.readiness.get(omitted, 0) + 1

    def record_evaluation(self, slot_id, *, status, input_identity=None,
                          invocation_id=None, error=None):
        with self._slot_lock:
            slot = self.slot_records.get(slot_id)
            if slot is None:
                return False
            if status == "failed":
                details = {}
                if input_identity is not None:
                    details["observed_evaluator_input_identity"] = input_identity
                if invocation_id is not None:
                    details["evaluation_invocation_ids"] = [
                        *slot.get("evaluation_invocation_ids", ()), invocation_id,
                    ]
                if error is not None:
                    details["evaluation_error"] = {"type": type(error).__name__, "message": str(error)}
                self._transition_slot(slot_id, "failed", **details)
                return False
            remaining = list(slot.get("remaining_evaluator_input_identities", ()))
            if input_identity not in remaining:
                self._transition_slot(
                    slot_id, "failed", reason="evaluator_input_mismatch",
                    observed_evaluator_input_identity=input_identity,
                )
                return False
            remaining.remove(input_identity)
            invocation_ids = list(slot.get("evaluation_invocation_ids", ()))
            if invocation_id is not None:
                invocation_ids.append(invocation_id)
            state = "evaluated" if not remaining else "ready"
            self._transition_slot(
                slot_id, state,
                remaining_evaluator_input_identities=remaining,
                observed_evaluator_input_identity=input_identity,
                evaluation_invocation_ids=invocation_ids,
            )
            return state == "evaluated"

    def bind_evaluator_input(self, slot_id, *, input_identity, input_identities,
                             stage, evaluator, step):
        with self._slot_lock:
            slot = self.slot_records.get(slot_id)
            if slot is None or slot["state"] not in {"proposal_staged", "ready", "evaluated"}:
                raise RuntimeError(f"Evaluator request has no ready proposal slot: {slot_id}")
            if (slot["evaluation_step"] != step or slot["stage"] != stage
                    or slot["evaluator"] != evaluator):
                raise RuntimeError(f"Evaluator request does not match proposal slot {slot_id}")
            previous = slot.get("evaluator_input_identity")
            if previous is not None and previous != input_identity:
                self._transition_slot(slot_id, "failed", reason="evaluator_input_changed",
                                      evaluator_input_identity=input_identity)
                raise RuntimeError(f"Evaluator input changed for proposal slot {slot_id}")
            remaining = list(slot.get("remaining_evaluator_input_identities", input_identities))
            if not remaining and slot.get("state") != "evaluated":
                remaining = list(input_identities)
            self._transition_slot(
                slot_id, "ready", evaluator_input_identity=input_identity,
                expected_evaluator_input_identities=list(input_identities),
                remaining_evaluator_input_identities=remaining,
                evaluator_ready=True,
            )

    def verify_evaluator_input(self, slot_id, input_identity):
        with self._slot_lock:
            slot = self.slot_records.get(slot_id)
            remaining = () if slot is None else slot.get("remaining_evaluator_input_identities", ())
            if input_identity not in remaining:
                raise RuntimeError(f"Evaluator input does not match proposal slot {slot_id}")

    def consume_current(self, slot_id, *, step, accepted, assessment_id=None):
        if slot_id is not None:
            self._transition_slot(slot_id, "consumed", decision_step=step,
                                  accepted=bool(accepted), assessment_id=assessment_id)

    def record_evaluator_window(self, step, started_ns, finished_ns, preparation_intervals=()):
        if self.prefetch is not None:
            self.prefetch.record_evaluator_window(step, started_ns, finished_ns)
        clipped_intervals = sorted(
            (max(started_ns, prep_start), min(finished_ns, prep_end))
            for prep_start, prep_end in preparation_intervals
            if prep_start < finished_ns and prep_end > started_ns
        )
        overlap_ns = 0
        union_end = started_ns
        for prep_start, prep_end in clipped_intervals:
            if prep_end > union_end:
                overlap_ns += prep_end - max(prep_start, union_end)
                union_end = prep_end
        with self._slot_lock:
            self.readiness["preparation_overlap_ns"] += overlap_ns
            self._record_readiness_event("evaluator_windows", {
                "step": int(step), "started_ns": int(started_ns),
                "finished_ns": int(finished_ns), "preparation_overlap_ns": overlap_ns,
            })
            self._write_readiness()

    def record_preparation_barrier_wait(self, wait_ns):
        with self._slot_lock:
            self.readiness["preparation_barrier_wait_ns"] += max(0, int(wait_ns))
            self._write_readiness()

    def record_evaluator_handoff(self, step, *, ready_slots, dispatch_capacity, configured_dispatch_count):
        with self._slot_lock:
            self.readiness["evaluator_handoffs"] += 1
            self.readiness["ready_handoffs"] += int(ready_slots >= dispatch_capacity)
            self.readiness["ready_slot_total"] += ready_slots
            self.readiness["dispatch_capacity_total"] += dispatch_capacity
            self._record_readiness_event("handoffs", {
                "step": int(step), "ready_slots": int(ready_slots),
                "dispatch_capacity": int(dispatch_capacity),
                "configured_dispatch_count": int(configured_dispatch_count),
                "supply_slot_id": self.active_slot_id,
            })
            self._write_readiness()

    def record_preparation_failure(self, *, step, slot_id, error):
        with self._slot_lock:
            self._record_readiness_event("preparation_failures", {
                "step": int(step), "slot_id": slot_id,
                "error_type": type(error).__name__, "error": str(error),
                "time_ns": time.monotonic_ns(),
            })
            self._write_readiness()

    def _write_readiness(self):
        with self._slot_lock:
            if self.receipt_dir is None:
                return
            requests = self.readiness["requests"]
            handoffs = self.readiness["evaluator_handoffs"]
            capacity = self.readiness["dispatch_capacity_total"]
            producer_duration = self.readiness["producer_duration_ns"]
            metric = {
                "queue_empty_ratio": self.readiness["queue_empty_requests"] / requests if requests else 0.0,
                "evaluator_request_slots": requests,
                "queue_empty_slots": self.readiness["queue_empty_requests"],
                "proposal_request_latency_total_ns": self.readiness["proposal_request_latency_ns"],
                "starvation_wait_ns": self.readiness["starvation_wait_ns"],
                "ready_hits": self.readiness["ready_hits"],
                "refill_count": self.readiness["refill_count"],
                "discarded_on_parent_change": self.readiness["discarded_on_parent_change"],
                "preparation_barrier_wait_ns": self.readiness["preparation_barrier_wait_ns"],
                "prefetch_claim_wait_ns": self.readiness["prefetch_claim_wait_ns"],
                "producer_overlap_sample_ns": self.readiness["producer_overlap_sample_ns"],
                "producer_duration_ns": producer_duration,
                "producer_window_samples": self.readiness["producer_window_samples"],
                "producer_windows_omitted": self.readiness["producer_windows_omitted"],
                "preparation_overlap_ns": self.readiness["preparation_overlap_ns"],
                "producer_overlap_sample_ratio": (
                    self.readiness["producer_overlap_sample_ns"] / producer_duration
                    if producer_duration else 0.0
                ),
                "evaluator_handoffs": handoffs,
                "fully_ready_handoffs": self.readiness["ready_handoffs"],
                "evaluator_ready_slot_ratio": (
                    self.readiness["ready_slot_total"] / capacity if capacity else 0.0
                ),
                "fully_ready_handoff_ratio": (
                    self.readiness["ready_handoffs"] / handoffs if handoffs else 0.0
                ),
                "mean_ready_slots": self.readiness["ready_slot_total"] / handoffs if handoffs else 0.0,
                "mean_dispatch_capacity": capacity / handoffs if handoffs else 0.0,
                "diagnostic_event_limit": _READINESS_EVENT_LIMIT,
                "omitted_diagnostic_events": {
                    name: self.readiness.get(f"{name}_omitted", 0)
                    for name in ("evaluator_windows", "handoffs", "preparation_failures", "invalidations")
                },
            }
            if self.buffer_capacity is not None:
                metric["supply_slots"] = {
                    "capacity": self.buffer_capacity,
                    "high_water_including_in_flight": self.readiness.get("slot_high_water", 0),
                    "peak": self.readiness.get("slot_peak"),
                    "siblings_prepared": self.readiness.get("siblings_prepared", 0),
                    "high_water_retained": self.readiness.get("retained_high_water", 0),
                    "preparation_deferrals": self.readiness.get("preparation_deferrals", 0),
                }
            payload = {
                "metric": metric,
                "evaluator_windows": self.readiness.get("evaluator_windows", ()),
                "handoffs": self.readiness.get("handoffs", ()),
                "invalidations": self.readiness.get("invalidations", ()),
                "preparation_failures": self.readiness.get("preparation_failures", ()),
            }
            self._publish(self.receipt_dir / "readiness.json", payload)

    def _new_slot(self, *, candidate, attempt, draw, step, source):
        with self._slot_lock:
            candidate_identity = self._identity({
                "sequences": None if candidate is None else candidate["sequences"],
                "edits": attempt.get("edits"),
                "native_samples": attempt.get("native_samples"),
                "generated": None if candidate is None else candidate.get("generated"),
            })
            slot_id = self._identity((self.parent_identity, self.stage_identity,
                                      self.receipt["step"], draw, candidate_identity))[:24]
            state = "proposal_rejected" if candidate is None else "proposal_staged"
            existing = self.slot_records.get(slot_id)
            slot = {
                **(existing or {}),
                "slot_id": slot_id,
                "parent_identity": self.parent_identity,
                "parent_revision": self.parent_revision,
                "stage": self.stage_identity,
                "evaluator": self.evaluator_identity,
                "batch_step": self.receipt["step"],
                "evaluation_step": step,
                "draw": draw,
                "candidate_identity": candidate_identity,
                "source": source if existing is None else "reused",
                "state": state if existing is None else existing["state"],
                "evaluator_ready": bool(existing and existing.get("evaluator_ready")),
            }
            slot.setdefault("transitions", []).append({
                "state": slot["state"], "event": "supply_reused" if existing else "supply_created",
                "time_ns": time.monotonic_ns(),
            })
            self._record_slot(slot)
            return slot

    def _record_prefetch_metrics(self, receipt):
        timing = receipt.get("timing", {})
        with self._slot_lock:
            self.readiness["producer_duration_ns"] += timing.get("producer_duration_ns", 0)
            self.readiness["producer_overlap_sample_ns"] += timing.get("evaluator_overlap_sample_ns", 0)
            self.readiness["producer_windows_omitted"] += timing.get("evaluator_windows_omitted", 0)
            self.readiness["producer_window_samples"] += len(timing.get("evaluator_windows", ()))
            self.readiness["prefetch_claim_wait_ns"] += timing.get("claim_wait_ns", 0)
            self._write_readiness()

    def inputs_current(self):
        return all(file_stamp(stamp[0]) == stamp for stamp in self.input_files)

    def pool_readiness(self):
        """Nonblocking readiness of the ordered native draw lane, if configured."""
        return None if self.draw_window is None else self.draw_window.readiness()

    def warm_accepted(self, args, stages, scores, runtime, *, step, accepted_revision):
        # In durable mode the first scan must stay inside native_proposal_refill's
        # journal. A resumed suffix starts from its recorded immutable bank.
        if self.draw_window is None or getattr(args, "recovery", None) or step >= args.steps:
            return
        settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
        if settings.mode in ("stack", "sequential"):
            self.stage_next(args, stages, scores, runtime, step=step,
                            accepted_revision=accepted_revision, warm_only=True)

    def stage_next(self, args, stage_manager, scores, runtime, *, step, accepted_revision,
                   draw_limit=None, warm_only=False):
        self.last_refilled = False
        request_started_ns = time.monotonic_ns()
        ctx = resolve_runtime_context()
        manager = ctx.design_state.segment_manager
        current = _Base(ctx.design_state.protomers, manager)
        settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
        if draw_limit is not None and (type(draw_limit) is not int or draw_limit < 1):
            raise ValueError("proposal draw_limit must be a positive integer")
        mutators = stage_manager.current_mutators
        if self.prefetch is not None and not all(_prefetch_compatible(mutator) for mutator in mutators):
            incompatible = [
                getattr(mutator, "alias", type(mutator).__name__)
                for mutator in mutators if not _prefetch_compatible(mutator)
            ]
            raise ValueError(
                "mutator.proposal_batch.prefetch: mutator(s) are uncertified or unsafe for "
                f"speculative prefetch: {', '.join(incompatible)}"
            )
        if self.prefetch is not None:
            self.prefetch.require_verified()
        cpu_prefetch = (
            self.prefetch is not None
            and all(_cpu_prefetch_compatible(mutator) for mutator in mutators)
        )
        frozen_prefetch = self.prefetch is not None and (
            cpu_prefetch
            or any(
                _cpu_prefetch_compatible(mutator)
                or callable(getattr(mutator, "prepare_frozen_prefetch", None))
                for mutator in mutators
            )
        )
        windowed = self.draw_window is not None and settings.mode in ("stack", "sequential")
        if windowed and (len(mutators) != 1 or mutators[0].proposal_kind != "vdm_ligand"
                         or not mutators[0].multi_site or settings.dispatch_count != 1):
            raise ValueError("Ordered prefetch requires one multi-site ligand-vdM producer")
        blockers = _parent_batch_blockers(mutators) if settings.count > 1 else []
        reusable = not blockers
        record_pore_draw = (settings.count > 1 and reusable and len(mutators) == 1
                            and isinstance(mutators[0], PoreBlockingSubstitutionMutator))
        conditions = build_mutator_runtime_config(step=step, former_config=dict(runtime))
        parent_receipt = {
            "parent_revision": accepted_revision,
            "stage": stage_manager.current_stage,
            "parent_evaluation_invocation_ids": list(_evaluation_invocation_ids(scores)),
        }
        parent_files = _proposal_parent_files(mutators, scores) if reusable and (windowed or settings.count > 1) else ()
        parent = (
            accepted_revision, stage_manager.current_stage, stage_manager.execution_setting.evaluator,
            tuple(stage_manager.current_oligo), tuple(stage_manager.current_mutator_weights.items()),
            tuple(mutator.alias for mutator in mutators),
            tuple(conditions.get("ignored_complexes") or ()),
            tuple(conditions.get("negative_design_complexes") or ()),
            parent_files,
            current_mutation_count(runtime=ctx), tuple(current.sequences.items()), tuple(current.segment_sequences.items()),
            tuple(parent_receipt["parent_evaluation_invocation_ids"]), tuple(sorted(current.protected)),
        )
        parent_identity = self._identity(parent)
        parent_receipt["parent_identity"] = parent_identity
        if self.prefetch is not None:
            parent_receipt["parent_digest"] = parent_identity
            parent = (*parent, parent_receipt["parent_digest"])
        draw_binding = None
        if windowed:
            alias = mutators[0].alias
            draw_binding = DrawBinding(self.draw_window, parent_identity, step, args.steps, settings.count,
                                       lambda future_step: _proposal_seed(args.seed, future_step, alias))
        if warm_only:
            # Parent-bound, exclusive producer; the live claim re-resolves
            # the allocation and mask. A mismatch fences this entire suffix.
            budget = min(parent[9], len(current.before.keys() - current.protected))
            if budget > 0:
                with proposal_allocation(alias, budget):
                    mutators[0].warm_parent_draws(current.mutable_protomers, scores,
                                                  {**conditions, "parent_draw_binding": draw_binding})
            return
        out = Path(args.out_dir) / "proposal_steps"
        if self.supply_id is not None:
            out = out / self.supply_id
        self.receipt_dir = out
        self.parent_revision = accepted_revision
        self.stage_identity = stage_manager.current_stage
        self.evaluator_identity = stage_manager.execution_setting.evaluator
        same_pool = (
            reusable and self.parent == parent and self.scores is scores and self.receipt is not None
            and self.inputs_current() and self.ready_draws > 0
        )
        queue_empty = not same_pool
        refilled = False
        prefetch_claimed = False
        if not same_pool:
            refilled = True
            if self.receipt is not None and self.ready_draws:
                reason = self._pool_invalidation_reason(parent, scores)
                self._record_unused_suffix(reason)
                self._stale_unconsumed_slots(reason)
            self._clear_pool()
            contexts = []
            live_refill = False
            refill_started_ns = time.monotonic_ns()

            def claim_cpu_refill(requests):
                nonlocal prefetch_claimed
                prefetch_claimed = self.prefetch.pending is not None
                results = self.prefetch.claim(step=step, parent=parent, scores=scores, requests=requests)
                self.cpu_requests = requests
                return results

            proposal_runtime = {**runtime, "record_mutator_selector_scores": True, "proposal_trial": True}
            if windowed:
                proposal_runtime["parent_draw_binding"] = draw_binding
            if record_pore_draw:
                proposal_runtime["defer_pore_proposal_activation"] = True
            if any(getattr(mutator, "samples_pair_bank", False) for mutator in mutators):
                proposal_runtime["vdm_sample_parent"] = {
                    **parent_receipt, "evaluator": stage_manager.execution_setting.evaluator,
                }
            def refill():
                nonlocal live_refill
                live_refill = True
                receipt = run_proposal_batch(
                    args, stage_manager, scores, proposal_runtime,
                    step=step, pool=self.daemons, selector_contexts=contexts,
                    draw_limit=1 if windowed else (
                        min(settings.count, draw_limit)
                        if reusable and draw_limit is not None
                        else None if reusable else 1
                    ),
                    claim_cpu_refill=claim_cpu_refill if frozen_prefetch else None,
                )
                result = receipt, tuple(contexts)
                if self.prefetch is not None:
                    serializable = (
                        tuple(asdict(request) for request in self.cpu_requests)
                        if all(isinstance(request, FrozenCpuProposal) for request in self.cpu_requests)
                        else ()
                    )
                    return (*result, serializable)
                return result

            from astrolabe.design.native_flow import native_proposal_refill

            with self._reserve_slots(settings.count):
                with observe_proposal_input_files() as input_files:
                    result = native_proposal_refill(
                        refill, parent=parent, scores=scores, step=step
                    )
                refill_wait_ns = time.monotonic_ns() - refill_started_ns
                with self._slot_lock:
                    self.readiness["refill_count"] += 1
                    if windowed:
                        claim = self.draw_window.last_claim
                        # Journal replay has no local draw or producer wait.
                        queue_empty = bool(live_refill and claim and claim["step"] == step and not claim["ready"])
                        if live_refill and claim and claim["step"] == step:
                            self.readiness["starvation_wait_ns"] += claim["wait_ns"]
                            self.readiness["ready_hits"] += int(claim["ready"])
                    else:
                        self.readiness["starvation_wait_ns"] += refill_wait_ns
                self.input_files = (*parent_files, *input_files.values())
                if not self.inputs_current():
                    raise RuntimeError("An external proposal input changed while preparing the batch")
                self.receipt, self.selector_contexts = result[:2]
                if self.buffer_capacity is not None and len(self.receipt["draw_attempts"]) > settings.count:
                    raise ContractConflict("Refill returned more draws than its declared batch")
            self.last_refilled = True
            if self.prefetch is not None:
                if not live_refill:
                    self.cpu_requests = tuple(FrozenCpuProposal(**request) for request in result[2])
                    prefetch_claimed = self.prefetch.pending is not None
                    self.prefetch.claim(step=step, parent=parent, scores=scores, requests=self.cpu_requests)
                elif cpu_prefetch:
                    self.cpu_requests = tuple(FrozenCpuProposal(**request) for request in result[2])
            self.parent = parent
            self.parent_identity = parent_identity
            self.scores = scores
            input_digests = ({"input_digests": {request.alias: request.input_digest for request in self.cpu_requests}}
                             if self.prefetch is not None and self.cpu_requests else {})
            self._publish(out / f"supply-{step:06d}.json", {
                **parent_receipt, **self.receipt, **input_digests, "parent_batch_blockers": blockers,
                "buffer_capacity": self.buffer_capacity, "draw_capacity": settings.count, "retained_draws": len(self.receipt["draw_attempts"]),
                "dispatch_count": settings.dispatch_count,
                **({"external_input_paths": list(input_files)} if input_files else {}),
            })
        else:
            with self._slot_lock:
                self.readiness["ready_hits"] += 1
        draw = self.next_draw
        self.next_draw += 1
        source = ("prefetch" if prefetch_claimed or (windowed and live_refill and not queue_empty) else
                  "batch_refill" if refilled else "batch_reuse")
        rejection, candidate, slot = self._stage_draw(
            current, stage_manager, runtime, step, draw, source=source,
        )
        if record_pore_draw and self.receipt["proposal_calls"]:
            mutators[0].record_proposal_activation(step)
        if rejection is not None:
            runtime.pop("proposal_supply_slot", None)
            return rejection
        request_latency_ns = time.monotonic_ns() - request_started_ns
        with self._slot_lock:
            self.readiness["requests"] += 1
            self.readiness["queue_empty_requests"] += int(queue_empty)
            self.readiness["proposal_request_latency_ns"] += request_latency_ns
        self.active_slot_id = slot["slot_id"]
        for branch in candidate.get("steps", ()):
            if "proposal_call" not in branch:
                continue
            call = self.receipt["proposal_calls"][branch["proposal_call"]]
            if not call["requests"] or call["requests"][-1].get("backend") != "vdm_designer":
                continue
            mutator = next(item for item in mutators if item.alias == call["alias"])
            if mutator.multi_site:
                mutator.record_dispatched_combination(branch["sequences"][call["requests"][-1]["receptor"]])
        self._publish(out / f"step-{step:06d}.json", {
            **parent_receipt,
            "supply_step": self.receipt["step"], "draw": draw, "candidate": candidate,
            "proposal_slot_id": slot["slot_id"], "proposal_slot_source": slot["source"],
            **({"draw_window": self.draw_window.telemetry()} if windowed else {}),
            "queue_empty_on_request": queue_empty,
            "proposal_request_latency_ns": request_latency_ns,
            **({"pore_activation": mutators[0].last_mutation_telemetry["metrics"]}
               if (len(mutators) == 1 and isinstance(mutators[0], PoreBlockingSubstitutionMutator)
                   and self.receipt["proposal_calls"]) else {}),
        })
        next_step = step + 1
        if (self.prefetch is not None and self.cpu_requests and next_step < args.steps
                and self.next_draw == len(self.receipt["draw_attempts"])):
            # Stable adapters already prepared this payload on the accepted
            # graph. Advance only its seed for the next refill.
            requests = tuple(
                request.with_seed(_proposal_seed(args.seed, next_step, request.alias))
                for request in self.cpu_requests
            )
            has_cpu = any(isinstance(request, FrozenCpuProposal) for request in requests)
            self.prefetch.start(
                path=out / f"prefetch-{next_step:06d}.json", parent=parent, scores=scores,
                parent_receipt=parent_receipt, step=next_step, requests=requests,
                client=(self.daemons.client("mcmc_proposal", _CPU_FACTORY) if has_cpu else None),
                dispatch=(_dispatch_cpu_proposal if has_cpu else None),
                dispatch_count=settings.dispatch_count,
            )
        self._write_readiness()
        return None

    def _prepare_draw(self, stage_manager, runtime, step, draw, *, source="batch_reuse"):
        attempt = self.receipt["draw_attempts"][draw]
        if attempt["candidate_index"] is None:
            slot = self._new_slot(candidate=None, attempt=attempt, draw=draw, step=step, source=source)
            return ProposalInfeasible(attempt["reason"], "unified mutator produced no viable joint proposal"), None, slot
        candidate = {
            **self.receipt["candidates"][attempt["candidate_index"]],
            "edits": attempt["edits"],
            "native_samples": attempt["native_samples"],
            # A deduplicated sequence can have a different producing draw.
            "alias_plans": attempt.get("alias_plans", []),
        }
        for field in ("steps", "ranked_selection", "pool_eligibility"):
            if field in attempt:
                candidate[field] = attempt[field]
        if (getattr(stage_manager.current_evaluator, "preserves_generated_coordinates", False)
                and set(stage_manager.current_oligo) - candidate["generated"].keys()):
            slot = self._new_slot(candidate=None, attempt=attempt, draw=draw, step=step, source=source)
            return ProposalInfeasible("joint_proposal_conflict", "no generated geometry for this candidate"), None, slot
        slot = self._new_slot(candidate=candidate, attempt=attempt, draw=draw, step=step, source=source)
        runtime.pop("proposal_supply_slot", None)
        runtime["proposal_supply_slot"] = {
            key: slot[key] for key in (
                "slot_id", "parent_identity", "parent_revision", "stage", "evaluator",
                "batch_step", "evaluation_step", "draw", "candidate_identity", "source",
            )
        }
        runtime["mutator_selector_score_contexts"] = list(self.selector_contexts[draw])
        runtime["generated_structure_records"] = {}
        if candidate["generated"]:
            runtime["generated_structure_records"] = {
                assembly: {**record, "step": step, "origin_step": record["step"]}
                for assembly, record in candidate["generated"].items()
            }
        return None, candidate, slot

    def _stage_draw(self, current, stage_manager, runtime, step, draw, *, source="batch_reuse"):
        rejection, candidate, slot = self._prepare_draw(
            stage_manager, runtime, step, draw, source=source,
        )
        if rejection is not None:
            runtime.pop("proposal_supply_slot", None)
            return rejection, None, slot
        edits = {
            (edit["segment"], edit["position"] - 1): edit["to"] for edit in candidate["edits"]
        }
        reconstruction = {name: item["to"] for name, item in candidate["reconstruction"].items()}
        if (current.apply(edits, reconstruction) != candidate["sequences"] or any(
            current.before[edit["segment"], edit["position"] - 1] != edit["from"]
            for edit in candidate["edits"]
        ) or any(current.segment_sequences[name] != item["from"]
                 for name, item in candidate["reconstruction"].items())):
            raise RuntimeError("proposal no longer matches its working sequence")
        _queue_draw(resolve_runtime_context().design_state.segment_manager, current, Draw(edits=edits, reconstruction=reconstruction))
        return None, candidate, slot

    @contextmanager
    def preview(self, stage_manager, runtime, *, step, draw):
        """Temporarily stage a sibling without consuming its draw or activation."""
        ctx = resolve_runtime_context()
        manager = ctx.design_state.segment_manager
        previous_step = ctx.current_run_state.step
        with _stack_workspace(manager):
            try:
                ctx.current_run_state.step = step
                manager.clear_mutations()
                current = _Base(ctx.design_state.protomers, manager)
                rejection, _, _ = self._stage_draw(current, stage_manager, runtime, step, draw)
                yield rejection
            finally:
                ctx.current_run_state.step = previous_step
