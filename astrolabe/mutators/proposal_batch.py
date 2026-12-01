"""Bounded, opt-in Mutator proposals on one immutable evaluated base."""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import random
import uuid

import numpy as np

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import MutableTypes, ProtomerTypes, Segment, get_aa_order
from astrolabe.model_execution import NativeModelClient, kernel_handler
from astrolabe.mutation_budget import current_mutation_count
from astrolabe.mutator_config import ProposalBatchConfig, structure_source_alias
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.native_daemons import NativeSequenceRunner, proposal_daemon_receipt
from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator
from astrolabe.mutators.random_substitution import RandomSubstitutionMutator, generate_aa_freqs
from astrolabe.mutators.utils import (
    aggregate_per_proto_scores,
    build_mutator_runtime_config,
    collect_proto_probabilities,
    probabilities_to_numpy,
    prepare_exclude_sites,
    sort_probabilities_by_aaorder,
)
from astrolabe.utils.mmcif_ids import int_id_to_str_id


_CPU_FACTORY = "astrolabe.mutators.proposal_batch:mcmc_daemon_factory"
_PROTOCOL = "astrolabe-mutator-proposal/1"
Site = tuple[str, int]


@dataclass(frozen=True)
class AliasProposal:
    alias: str
    budget: int
    # The dictionaries in samples contain independently editable point changes.
    # Do not translate a coupled proposal into this type.
    samples: tuple[dict[Site, str], ...]
    distributions: dict[Site, np.ndarray]
    requests: tuple[dict, ...]
    structures: dict
    entropy_cutoff: float | None = None
    committed: dict[Site, str] = field(default_factory=dict)


def mcmc_daemon_factory(settings):
    """Sample with the existing Segment algorithm; consume no coordinator state."""
    def load(_):
        def propose(request):
            if request["protocol"] != _PROTOCOL:
                raise ValueError("unsupported MCMC proposal protocol")
            segments = {}
            for name, kind, sequence, probabilities, scores in request["segments"]:
                segment = Segment(sequence, {}, False, kind)
                segment.add_probs(probabilities)
                if scores:
                    for values in scores:
                        segment.add_scores(values)
                segments[name] = segment
            rng = np.random.default_rng(request["seed"])
            samples = []
            for _ in range(request["count"]):
                mutations = [
                    (name, mutation)
                    for name, segment in segments.items()
                    for mutation in segment.sample_mutations(rng=rng)
                ]
                mutations.sort(key=lambda entry: (entry[1][-1], entry[0], entry[1][0]))
                samples.append({
                    (name, int(position)): str(after)
                    for name, (position, _, after, _, _) in mutations[:request["budget"]]
                })
            return {"request_id": request["request_id"], "alias": request["alias"], "samples": samples}

        return propose, {"device": "cpu", "proposal_protocol": _PROTOCOL}

    return kernel_handler(
        settings, load, torch_device="cpu",
        lifecycle={"backend": "mcmc_proposal", "resource": "cpu", "weights_loaded": False},
    )


class _Base:
    """Map an occurrence to a shared Segment, without staging any mutation."""

    def __init__(self, protomers, manager):
        self.protomers = protomers
        self.mutable_protomers = {name: proto for name, proto in protomers.items() if proto.type in MutableTypes}
        self.segments = {manager.primary_names[key]: value for key, value in manager.unique_segments.items()}
        self.sequences = {name: str(proto.sequence) for name, proto in protomers.items()}
        self.sites = {}
        self.site_kind = {}
        self.before = {}
        self.protected = set()
        for name, proto in protomers.items():
            sites = []
            mutable = name in self.mutable_protomers
            mask = proto.mutable_mask if mutable else None
            modified = proto.ptm_dict if mutable else {}
            for component, span in zip(proto.components, proto.components_slices, strict=True):
                segment = manager.segments[component]
                canonical = manager.primary_names[id(segment)]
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

    def apply(self, edits):
        if self.protected.intersection(edits) or any(site not in self.before for site in edits):
            raise ValueError("proposal edited an unknown or protected Segment site")
        return {
            name: ("".join(edits.get(site, residue) for site, residue in zip(self.sites[name], sequence, strict=True))
                   if name in self.mutable_protomers else sequence)
            for name, sequence in self.sequences.items()
        }


def _rng_seed(seed, purpose):
    return random.Random(f"{seed}:{purpose}").getrandbits(64)


def _mcmc_proposal(mutator, base, scores, runtime, budget, count, seed, client):
    from astrolabe.mutators.random_substitution import PoreBlockingSubstitutionMutator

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
    request_id = uuid.uuid4().hex
    response = client.request({
        "protocol": _PROTOCOL, "request_id": request_id, "alias": mutator.alias,
        "segments": frozen, "budget": budget, "count": count, "seed": seed,
    })
    if response["request_id"] != request_id or response["alias"] != mutator.alias:
        raise RuntimeError("MCMC daemon response does not match the proposal request")
    samples = tuple(response["samples"])
    if len(samples) != count:
        raise RuntimeError("MCMC daemon did not return the requested number of draws")
    return AliasProposal(mutator.alias, budget, samples, {}, (proposal_daemon_receipt(client),), {})


def _structure_scores(scores, reference):
    if reference is None:
        return scores
    alias = structure_source_alias(reference)
    selected = {}
    for assembly in scores.names:
        records = [
            record for record in scores.evaluation_records or ()
            if record.backend_alias == alias and record.input.oligomer == assembly
            and record.original_complex_path is not None
        ]
        if len(records) != 1:
            raise ValueError(f"{reference} requires exactly one evaluated structure for {assembly!r}; got {len(records)}")
        selected[assembly] = records[0].original_complex_path
    result = copy.copy(scores)
    result.complex_paths = selected
    # A cached pose belongs to the old coordinate selection.
    result.complex_poses = None
    return result


def _mpnn_proposal(mutator, base, scores, runtime, budget, reference, commit_probability):
    runner = mutator.runner
    if not isinstance(runner, NativeSequenceRunner) or not getattr(runner.client.owner, "socket_path", None):
        raise ValueError(f"{mutator.alias!r} does not use a daemon MPNN runner")
    if mutator.enforce_mutation_num:
        raise ValueError(f"{mutator.alias!r} requests unsupported exact-count MPNN sampling")
    scores = _structure_scores(scores, reference)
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
    with runner.capture_proposal_requests() as requests:
        outputs = mutator.compute_mutation(prepared)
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
        if not isinstance(mutator, MultistateProteinMPNNMutator):
            if tuple(output.get("chain_letters", ())) != expected:
                raise ValueError(f"{mutator.alias!r} returned a different chain row order for {assembly!r}")
    probabilities = collect_proto_probabilities(scores, outputs)
    probabilities = {
        name: sort_probabilities_by_aaorder(values, mutator.aa_order)
        for name, values in probabilities.items()
    }
    structures = {
        name: {
            "source": str(scores.complex_paths[name]),
            "prepared": str(features.get("pdb_path", "")),
        }
        for name, features in prepared.items()
    }
    rows = base.map_rows(probabilities, exclusions)
    # Commit high-confidence non-WT identities deterministically, leaving all
    # other eligible sites as probabilities. Committed sites still compete with
    # other aliases in unordered mode; this is not a global hard constraint.
    high_confidence = []
    for site, row in rows.items():
        index = int(np.argmax(row))
        residue = str(get_aa_order(base.site_kind[site])[index])
        if (commit_probability is not None and row[index] >= commit_probability
                and residue != base.before[site]
                and (mutator.entropy_cutoff is None or _entropy(row) <= mutator.entropy_cutoff)):
            high_confidence.append((-float(row[index]), site, residue))
    committed = {
        site: residue for _, site, residue in sorted(high_confidence)[:budget]
    }
    return AliasProposal(
        mutator.alias, budget, (), {site: row for site, row in rows.items() if site not in committed},
        tuple(requests), structures, mutator.entropy_cutoff, committed,
    )


def _entropy(row):
    supported = row[row > 0]
    return float(-np.sum(supported * np.log2(supported)))


def _draw(results, base, rng):
    # Give each alias one row per site, regardless of its native sample count.
    pools = defaultdict(dict)
    for result in results:
        sampled = dict(result.committed)
        if result.samples:
            sampled.update(result.samples[int(rng.integers(len(result.samples)))])
        for site, residue in sorted(sampled.items()):
            alphabet = get_aa_order(base.site_kind[site])
            pools[site][result.alias] = (alphabet == residue).astype(float)
        available = []
        for site, row in sorted(result.distributions.items()):
            if site in sampled:
                continue
            alphabet = get_aa_order(base.site_kind[site])
            if not row[alphabet != base.before[site]].any():
                continue
            entropy = _entropy(row)
            if result.entropy_cutoff is None or entropy <= result.entropy_cutoff:
                available.append((entropy, float(rng.random()), site, row))
        available.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, site, row in available[:max(0, result.budget - len(sampled))]:
            pools[site][result.alias] = row

    edits = {}
    sources = {}
    for site, by_alias in sorted(pools.items()):
        probabilities = np.mean(tuple(by_alias.values()), axis=0)
        probabilities /= probabilities.sum()
        index = int(rng.choice(len(probabilities), p=probabilities))
        residue = str(get_aa_order(base.site_kind[site])[index])
        if residue != base.before[site]:
            edits[site] = residue
            sources[site] = [alias for alias, row in by_alias.items() if row[index] > 0]
    return edits, sources


def _edits_payload(edits, base, sources):
    return [
        {"segment": site[0], "position": site[1] + 1, "from": base.before[site],
         "to": residue, "sources": sources[site]}
        for site, residue in sorted(edits.items())
    ]


def _result_payload(result, base):
    return {
        "requests": result.requests, "structures": result.structures,
        "concrete_samples": len(result.samples),
        "sampled_edits": [
            _edits_payload(sample, base, {site: [result.alias] for site in sample})
            for sample in result.samples
        ],
        "high_confidence_edits": _edits_payload(
            result.committed, base, {site: [result.alias] for site in result.committed},
        ),
        "distribution_sites": len(result.distributions),
        "distribution": [
            {
                "segment": site[0], "position": site[1] + 1, "from": base.before[site],
                "alphabet": get_aa_order(base.site_kind[site]).tolist(),
                "sampling_probs": row.tolist(),
            }
            for site, row in sorted(result.distributions.items())
        ],
    }


def _candidate_payload(base, edits, sources, total):
    if len(edits) > total:
        raise RuntimeError("composed proposal exceeds the stage mutation budget")
    return {"sequences": base.apply(edits), "edits": _edits_payload(edits, base, sources)}


def run_proposal_batch(args, stage_manager, scores, runtime_config):
    """Return bounded proposals; do not evaluate or accept them."""
    settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
    manager = global_config.segment_manager
    base = _Base(global_config.protomers, manager)
    global_config.set_variable("step", 1)
    runtime = build_mutator_runtime_config(step=1, former_config=dict(runtime_config))
    total = current_mutation_count()
    client = None
    results = {}
    budgets = {}

    def obtain(mutator, current):
        nonlocal client
        budget = current_mutation_count(
            alias=mutator.alias, maximum=getattr(mutator, "max_mutations", None),
            unordered=(settings.mode == "unordered"),
        )
        if isinstance(mutator, RandomSubstitutionMutator):
            if client is None:
                client = NativeModelClient("mcmc_proposal", _CPU_FACTORY, {}, poolable=False)
                global_config.get_const("resource_owner").add(client, "mutator.proposal_batch.mcmc")
            result = _mcmc_proposal(
                mutator, current, scores, runtime, budget, settings.count,
                _rng_seed(args.seed, mutator.alias), client,
            )
        elif isinstance(mutator, LigandMPNNMutator):
            result = _mpnn_proposal(
                mutator, current, scores, runtime, budget,
                settings.structure_refs.get(mutator.alias), settings.commit_probability,
            )
        else:
            raise ValueError(f"{mutator.alias!r}: no unified proposal adapter")
        budgets[result.alias] = result.budget
        results[result.alias] = _result_payload(result, current)
        return result

    rng = np.random.default_rng(_rng_seed(args.seed, f"{settings.mode}-composition"))
    mutators = stage_manager.current_mutators
    duplicates = 0
    if settings.mode == "stack":
        steps = []
        last_source = {}
        manager.begin_pre_update_step()
        try:
            for mutator in mutators:
                current = _Base(global_config.protomers, manager)
                result = obtain(mutator, current)
                edits, sources = _draw((result,), current, rng)
                step = _candidate_payload(current, edits, sources, result.budget)
                steps.append({"alias": result.alias, "before_sequences": current.sequences, **step})
                last_source.update(sources)
                manager.add_mutations(
                    [(name, (position, current.before[name, position], residue, 0., 0.))
                     for (name, position), residue in edits.items()],
                    len(edits),
                )
                manager.preapply_pending_mutations()
            final = _Base(global_config.protomers, manager)
            net_edits = {site: residue for site, residue in final.before.items() if residue != base.before[site]}
            candidates = [{**_candidate_payload(base, net_edits, last_source, total), "steps": steps, "draws": 1}]
        finally:
            manager.finish_pre_update_step(accepted=False)
            manager.refresh_protomers()
    else:
        proposals = [obtain(mutator, base) for mutator in sorted(mutators, key=lambda item: item.alias)]
        candidates = []
        seen = {}
        for _ in range(settings.count):
            edits, sources = _draw(proposals, base, rng)
            identity = tuple(sorted(edits.items()))
            if identity in seen:
                duplicates += 1
                seen[identity]["draws"] += 1
                continue
            candidate = {**_candidate_payload(base, edits, sources, total), "draws": 1}
            seen[identity] = candidate
            candidates.append(candidate)
    return {
        "protocol": _PROTOCOL, "status": "proposed", "mode": settings.mode,
        "seed": args.seed, "before_sequences": base.sequences,
        "requested_candidates": settings.count, "returned_candidates": len(candidates),
        "duplicate_draws": duplicates, "global_mutation_budget": total,
        "stage_budgets": budgets,
        "mutators": results,
        "candidates": candidates,
    }
