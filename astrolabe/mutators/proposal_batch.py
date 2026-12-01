"""Bounded, opt-in Mutator proposals on one immutable evaluated base."""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
import shutil
import uuid

import numpy as np

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import MutableTypes, ProtomerTypes, Segment, get_aa_order
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.evaluators.utils import StandardScores
from astrolabe.model_execution import NativeModelClient, kernel_handler
from astrolabe.mutation_budget import (
    current_mutation_count, exceeded_stack_reference_budget, stack_reference_constraints,
)
from astrolabe.mutator_config import ProposalBatchConfig, structure_source_alias
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.native_daemons import NativeSequenceRunner, proposal_daemon_receipt
from astrolabe.mutators.random_substitution import RandomSubstitutionMutator, generate_aa_freqs
from astrolabe.mutators.vdm import VDM_PAIR_DAEMON_FACTORY, VdmPairMutator, _structure_sequences
from astrolabe.mutators.x_mix import XMixMutator
from astrolabe.mutators.utils import (
    aggregate_per_proto_scores,
    build_mutator_runtime_config,
    collect_proto_probabilities,
    probabilities_to_numpy,
    prepare_exclude_sites,
    sort_probabilities_by_aaorder,
)
from astrolabe.utils.mmcif_ids import int_id_to_str_id
from astrolabe.runtime_support import atomic_text_writer
from astrolabe.structure_processors.base import proposal_condition_scores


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
    native_sampling: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StructureProposal:
    producer: str
    assembly: str
    path: Path
    sequences: dict[str, str]
    request_id: str

    def matches(self, sequences):
        return all(sequences[name] == sequence for name, sequence in self.sequences.items())

    def payload(self):
        return {
            "producer": self.producer, "assembly": self.assembly,
            "path": str(self.path), "sequences": self.sequences,
            "request_id": self.request_id, "kind": "proposal_geometry",
        }


def mcmc_daemon_factory(settings):
    """Sample with the existing Segment algorithm; consume no coordinator state."""
    def load(_):
        def propose(request):
            if request["protocol"] != _PROTOCOL:
                raise ValueError("unsupported MCMC proposal protocol")
            if request.get("policy") == "xmix":
                samples = _sample_xmix(request)
                return {"request_id": request["request_id"], "alias": request["alias"], "samples": samples}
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

        return propose, {"device": "cpu", "proposal_protocol": _PROTOCOL, "explicit_seed_only": True}

    return kernel_handler(
        settings, load, torch_device="cpu",
        lifecycle={"backend": "mcmc_proposal", "resource": "cpu", "weights_loaded": False},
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
    return _cpu_samples(mutator, client, budget, count, seed, {"segments": frozen})


def _xmix_proposal(mutator, base, scores, runtime, budget, count, seed, client):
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
    return _cpu_samples(mutator, client, budget, count, seed, {
        "policy": "xmix", "sites": [(site, base.before[site]) for site in sorted(eligible)],
        "x_fraction": mutator.x_fraction, "residue_set": tuple(mutator.residue_set),
    })


def _cpu_samples(mutator, client, budget, count, seed, payload):
    request_id = uuid.uuid4().hex
    response = client.request({
        "protocol": _PROTOCOL, "request_id": request_id, "alias": mutator.alias,
        "budget": budget, "count": count, "seed": seed, **payload,
    })
    if response["request_id"] != request_id or response["alias"] != mutator.alias:
        raise RuntimeError("CPU mutator daemon response does not match the proposal request")
    samples = tuple(response["samples"])
    if len(samples) != count:
        raise RuntimeError("CPU mutator daemon did not return the requested number of draws")
    receipt = {**proposal_daemon_receipt(client), "seed": seed}
    return AliasProposal(mutator.alias, budget, samples, {}, (receipt,), {})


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


def _project_structure(scores, state, reference, structures):
    alias = structure_source_alias(reference) if reference is not None else None
    bound = structures.get(alias) if alias is not None else (
        next(reversed(structures.values())) if structures else None
    )
    if bound is None:
        return _structure_scores(scores, reference)
    if not bound.matches(state.sequences):
        raise ValueError(f"{bound.producer}.structure is stale for its downstream working sequence")
    if tuple(scores.names) != (bound.assembly,):
        raise ValueError(f"{bound.producer}.structure does not cover the requested assemblies")
    # This is a geometry view, not new Evaluator confidence or observations.
    return StandardScores(names=[bound.assembly], plddt={}, complex_paths={bound.assembly: bound.path})


def _vdm_proposal(mutator, base, scores, runtime, budget, pool):
    prepared = mutator.prepare_proposal(base.mutable_protomers, scores, runtime)
    client = pool.client("vdm_pair_proposal", VDM_PAIR_DAEMON_FACTORY)
    previous_receipt = client.last_runtime_receipt
    try:
        outputs = mutator.compute_proposal(prepared, client=client)
    except ProposalInfeasible as error:
        if client.last_runtime_receipt is not previous_receipt:
            error.proposal_request = proposal_daemon_receipt(client)
        raise
    receipt = proposal_daemon_receipt(client)
    mutator.prepare_mutation_output(outputs, base.mutable_protomers, scores, prepared.runtime)
    manager = global_config.segment_manager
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
    directory = Path(global_config.out_dir) / "proposal_structures"
    directory.mkdir(exist_ok=True)
    published = directory / f"{receipt['request_id']}{path.suffix}"
    shutil.copyfile(path, published)
    bound = StructureProposal(
        mutator.alias, assembly, published, {name: sequences[name] for name in dict.fromkeys(assembly)},
        receipt["request_id"],
    )
    manager.clear_mutations()
    result = AliasProposal(mutator.alias, budget, (edits,), {}, (receipt,), {assembly: bound.payload()})
    return result, bound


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


def _mpnn_proposal(mutator, base, scores, runtime, budget, reference, commit_probability):
    from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator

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
        mutator.alias, budget, (), {site: row for site, row in rows.items() if site not in committed},
        tuple(requests), structures, mutator.entropy_cutoff, committed, native_sampling,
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
            pools[site][result.alias] = residue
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
        alphabet = list(get_aa_order(base.site_kind[site]))
        values = tuple(by_alias.values())
        if "X" in [value for value in values if isinstance(value, str)] and "X" not in alphabet:
            alphabet.append("X")
        rows = []
        for value in values:
            if isinstance(value, str):
                if value not in alphabet:
                    raise ValueError(f"unexpected sampled identity {value!r} at {site!r}")
                rows.append(np.equal(alphabet, value).astype(float))
            else:
                rows.append(np.pad(value, (0, len(alphabet) - len(value))))
        probabilities = np.mean(rows, axis=0)
        probabilities /= probabilities.sum()
        index = int(rng.choice(len(probabilities), p=probabilities))
        residue = str(alphabet[index])
        if residue != base.before[site]:
            edits[site] = residue
            sources[site] = [alias for alias, row in zip(by_alias, rows, strict=True) if row[index] > 0]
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
        "native_sampling": result.native_sampling,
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


class ProposalDaemonPool:
    """Lazy owners for one trajectory, not one owner per alias/step/candidate."""

    def __init__(self):
        self.clients = {}

    def client(self, backend, factory):
        if (backend, factory) not in self.clients:
            client = NativeModelClient(
                backend, factory, {}, poolable=False, explicit_seed_only=(factory == _CPU_FACTORY),
            )
            global_config.get_const("resource_owner").add(client, f"mutator.proposal_batch.{backend}")
            self.clients[backend, factory] = client
        return self.clients[backend, factory]


def run_proposal_batch(args, stage_manager, scores, runtime_config, *, step=1, pool=None):
    """Return bounded proposals; do not evaluate or accept them."""
    settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
    manager = global_config.segment_manager
    base = _Base(global_config.protomers, manager)
    global_config.set_variable("step", step)
    runtime = build_mutator_runtime_config(step=step, former_config=dict(runtime_config))
    runtime["proposal_selector_protomers"] = base.protomers
    total = current_mutation_count()
    pool = pool if pool is not None else ProposalDaemonPool()
    def seeded(purpose):
        # Keep the published proposal-only step-1 seed mapping.
        return _rng_seed(args.seed, purpose if step == 1 else f"{step}:{purpose}")
    results = {}
    budgets = {}
    structures = {}

    def obtain(mutator, current):
        budget = current_mutation_count(
            alias=mutator.alias, maximum=getattr(mutator, "max_mutations", None),
            unordered=(settings.mode == "unordered"),
        )
        reference = settings.structure_refs.get(mutator.alias)
        if isinstance(mutator, (RandomSubstitutionMutator, XMixMutator)):
            input_scores = _project_structure(scores, current, None, structures) if structures else scores
            propose_cpu = _xmix_proposal if isinstance(mutator, XMixMutator) else _mcmc_proposal
            result = propose_cpu(
                mutator, current, input_scores, runtime, budget, settings.count,
                seeded(mutator.alias), pool.client("mcmc_proposal", _CPU_FACTORY),
            )
        elif isinstance(mutator, LigandMPNNMutator):
            input_scores = _project_structure(scores, current, reference, structures)
            with proposal_condition_scores(scores):
                result = _mpnn_proposal(
                    mutator, current, input_scores, runtime, budget, None, settings.commit_probability,
                )
        elif isinstance(mutator, VdmPairMutator) and settings.mode == "stack":
            input_scores = _project_structure(scores, current, reference, structures)
            result, bound = _vdm_proposal(mutator, current, input_scores, runtime, budget, pool)
            structures[result.alias] = bound
        else:
            raise ValueError(f"{mutator.alias!r}: no unified proposal adapter")
        budgets[result.alias] = result.budget
        results[result.alias] = _result_payload(result, current)
        return result

    rng = np.random.default_rng(seeded(f"{settings.mode}-composition"))
    mutators = stage_manager.current_mutators
    duplicates = 0
    draw_order = []
    draw_sources = []
    rejection = None
    if settings.mode == "stack":
        steps = []
        last_source = {}
        sequence_constraints = []
        manager.begin_pre_update_step()
        try:
            for mutator in mutators:
                current = _Base(global_config.protomers, manager)
                result = obtain(mutator, current)
                edits, sources = _draw((result,), current, rng)
                step_payload = _candidate_payload(current, edits, sources, result.budget)
                sequence_constraints.extend(stack_reference_constraints(mutator))
                exceeded = exceeded_stack_reference_budget(sequence_constraints, step_payload["sequences"].__getitem__)
                if exceeded is not None:
                    binder, limit = exceeded
                    error = ProposalInfeasible(
                        "vdm_stack_reference_budget_exceeded",
                        f"{result.alias} exceeds the original-parent reference budget of {limit} for {binder}",
                    )
                    if result.requests:
                        error.proposal_request = result.requests[-1]
                    raise error
                steps.append({
                    "alias": result.alias, "before_sequences": current.sequences,
                    "structures": result.structures, **step_payload,
                })
                last_source.update(sources)
                manager.add_mutations(
                    [(name, (position, current.before[name, position], residue, 0., 0.))
                     for (name, position), residue in edits.items()],
                    len(edits),
                )
                manager.preapply_pending_mutations()
            final = _Base(global_config.protomers, manager)
            net_edits = {site: residue for site, residue in final.before.items() if residue != base.before[site]}
            candidates = [{
                **_candidate_payload(base, net_edits, last_source, total),
                "steps": steps, "draws": 1,
                "structures": {
                    alias: bound.payload() for alias, bound in structures.items() if bound.matches(final.sequences)
                },
            }]
            draw_order.append(0)
            draw_sources.append(_edits_payload(net_edits, base, last_source))
        except ProposalInfeasible as exc:
            rejection = exc
            candidates = []
        finally:
            manager.finish_pre_update_step(accepted=False)
            manager.refresh_protomers()
    else:
        proposals = [obtain(mutator, base) for mutator in sorted(mutators, key=lambda item: item.alias)]
        candidates = []
        seen = {}
        for _ in range(settings.count):
            edits, sources = _draw(proposals, base, rng)
            draw_sources.append(_edits_payload(edits, base, sources))
            identity = tuple(sorted(edits.items()))
            if identity in seen:
                duplicates += 1
                index = seen[identity]
                candidates[index]["draws"] += 1
                draw_order.append(index)
                continue
            candidate = {**_candidate_payload(base, edits, sources, total), "draws": 1}
            seen[identity] = len(candidates)
            draw_order.append(len(candidates))
            candidates.append(candidate)
    return {
        "protocol": _PROTOCOL, "status": "proposed" if rejection is None else "infeasible",
        "reason": rejection.reason if rejection is not None else None, "mode": settings.mode,
        "rejection_request": getattr(rejection, "proposal_request", None),
        "outcome": "infeasible" if rejection is not None else "zero_budget" if total == 0 else (
            "edits" if any(candidate["edits"] for candidate in candidates) else "no_edit"
        ),
        "seed": args.seed, "step": step, "before_sequences": base.sequences,
        "requested_candidates": settings.count, "returned_candidates": len(candidates),
        "duplicate_draws": duplicates, "global_mutation_budget": total,
        "stage_budgets": budgets,
        "mutators": results,
        "draw_order": draw_order,
        "draw_sources": draw_sources,
        "candidates": candidates,
    }


def _stable_sequence_selector(spec):
    """Only proven sequence-only leaves can be reused across attempted steps."""
    from astrolabe.selectors.utils import selector_backends

    return all(
        name in {"positions", "segment", "sequence"}
        for name, _ in selector_backends(spec, default_identity="chain", mutation=True)
    )


class TrajectoryProposalSupply:
    """Supply exactly one draw per native Trial; do not change its decision."""

    def __init__(self):
        self.daemons = ProposalDaemonPool()
        self.parent = None
        self.scores = None
        self.receipt = None
        self.selector_contexts = ()
        self.next_draw = 0

    def invalidate(self):
        self.parent = self.scores = self.receipt = None
        self.next_draw = 0
        self.selector_contexts = ()

    @staticmethod
    def _publish(path, payload):
        with atomic_text_writer(path) as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")

    def stage_next(self, args, stage_manager, scores, runtime, *, step, accepted_revision):
        manager = global_config.segment_manager
        current = _Base(global_config.protomers, manager)
        settings = ProposalBatchConfig.parse(args.mutator.proposal_batch)
        mutators = stage_manager.current_mutators
        # Stateful selectors and coordinate-dependent models are evaluated on
        # every attempted step until their full invalidation contract is known.
        reusable = settings.mode == "unordered" and all(
            type(mutator) is RandomSubstitutionMutator
            and _stable_sequence_selector(mutator.position_selector)
            for mutator in mutators
        )
        parent = (
            accepted_revision, stage_manager.current_stage, stage_manager.execution_setting.evaluator,
            tuple(stage_manager.current_oligo), tuple(stage_manager.current_mutator_weights.items()),
            current_mutation_count(), tuple(current.sequences.items()), frozenset(current.protected),
        )
        parent_receipt = {
            "parent_revision": accepted_revision,
            "stage": stage_manager.current_stage,
            "parent_evaluation_invocation_ids": list(dict.fromkeys(
                record.invocation_id
                for record in (getattr(scores, "evaluation_records", None) or ())
            )),
        }
        out = Path(args.out_dir) / "proposal_steps"
        out.mkdir(exist_ok=True)
        if (not reusable or self.parent != parent or self.scores is not scores or self.receipt is None
                or self.next_draw >= len(self.receipt["draw_order"])):
            self.invalidate()
            contexts = []
            self.receipt = run_proposal_batch(
                args, stage_manager, scores,
                {**runtime, "record_mutator_selector_scores": True, "mutator_selector_score_contexts": contexts},
                step=step, pool=self.daemons,
            )
            self.selector_contexts = tuple(contexts)
            self.parent = parent
            self.scores = scores
            self._publish(out / f"supply-{step:06d}.json", {
                **parent_receipt, **self.receipt,
            })
        if self.receipt["status"] == "infeasible":
            return ProposalInfeasible(self.receipt["reason"], "unified mutator produced no viable joint proposal")
        runtime["mutator_selector_score_contexts"] = list(self.selector_contexts)
        draw = self.next_draw
        candidate = {
            **self.receipt["candidates"][self.receipt["draw_order"][draw]],
            "edits": self.receipt["draw_sources"][draw],
        }
        edits = {
            (edit["segment"], edit["position"] - 1): edit["to"] for edit in candidate["edits"]
        }
        if current.apply(edits) != candidate["sequences"] or any(
            current.before[edit["segment"], edit["position"] - 1] != edit["from"]
            for edit in candidate["edits"]
        ):
            raise RuntimeError("proposal no longer matches its working sequence")
        self._publish(out / f"step-{step:06d}.json", {
            **parent_receipt,
            "supply_step": self.receipt["step"], "draw": draw, "candidate": candidate,
        })
        manager.add_mutations(
            [(name, (position, current.before[name, position], residue, 0., 0.))
             for (name, position), residue in edits.items()],
            len(edits),
        )
        self.next_draw += 1
        return None
