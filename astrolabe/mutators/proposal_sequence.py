"""Bind native sequence-model proposals to the working Segment identities."""

from collections import defaultdict
from contextlib import ExitStack, nullcontext
from dataclasses import replace

import numpy as np

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.protomer_config_parser import ProtomerTypes, get_aa_order
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.mutators.native_daemons import proposal_daemon_receipt
from astrolabe.mutators.utils import prepare_exclude_sites
from astrolabe.structure_processors.base import run_nested_predocker_on_scores
from astrolabe.utils.mmcif_ids import int_id_to_str_id


def _axes(request, exclusions):
    """Keep physical chain occurrence, protomer offset and Segment site distinct."""
    base = request.base
    run_state = resolve_runtime_context().current_run_state
    ignored = set(run_state.ignored_complexes or ()) | set(run_state.negative_design_complexes or ())
    axes, eligible = {}, {}
    for assembly in sorted(set(request.scores.names) - ignored):
        offset = 0
        spans = []
        eligible_rows = {}
        for chain_index, name in enumerate(assembly, start=1):
            if base.protomers[name].type != ProtomerTypes.PROTEIN:
                continue
            length = len(base.sequences[name])
            if length != len(base.sites[name]):
                raise ValueError(f"{assembly!r}/{name}: proposal parent and Segment rows differ")
            spans.append((name, int_id_to_str_id(chain_index), offset, offset + length))
            if name in base.mutable_protomers:
                excluded = exclusions.get(name, ())
                for index, site in enumerate(base.sites[name]):
                    if site in base.before and site not in base.protected and index not in excluded:
                        eligible_rows[offset + index] = site
            offset += length
        if eligible_rows:
            axes[assembly], eligible[assembly] = spans, eligible_rows
    return axes, eligible


def _bounded_sites(sites, budget, rng):
    candidates = sorted(set(sites))
    if len(candidates) <= budget:
        return set(candidates)
    return {candidates[index] for index in rng.choice(len(candidates), budget, replace=False)}


def _inputs(request, axes, eligible, rng):
    name = request.mutator.name
    sequences = request.base.sequences
    prompts, selected = {}, {}
    # ESM3 historically masks per protomer, independently of its assembly.
    esm3_sites = set()
    if name == "ESM3":
        per_proto = defaultdict(set)
        for assembly, spans in axes.items():
            for proto, _, start, end in spans:
                per_proto[proto].update(site for row, site in eligible[assembly].items() if start <= row < end)
        for proto in sorted(per_proto):
            esm3_sites.update(_bounded_sites(per_proto[proto], request.budget, rng))
    for assembly, spans in axes.items():
        rows = eligible[assembly]
        sites = set(rows.values())
        if name == "ESM2":
            sites = _bounded_sites(sites, request.budget, rng)
        elif name == "ESM3":
            sites &= esm3_sites
        selected[assembly] = {row for row, site in rows.items() if site in sites}
        prompt = list("".join(sequences[proto] for proto, _, _, _ in spans))
        if name != "CarbonDesign":
            mask = "_" if name == "ESM3" else "<mask>"
            for row in selected[assembly]:
                prompt[row] = mask
        prompts[assembly] = prompt
    return prompts, selected


def _distribution_rows(request, axes, selected, outputs, coordinate_axes):
    base, mutator = request.base, request.mutator
    alphabet = list(get_aa_order(ProtomerTypes.PROTEIN))
    output_alphabet = list(mutator.aa_order)
    if len(output_alphabet) != len(alphabet) or set(output_alphabet) != set(alphabet):
        raise ValueError(f"{mutator.alias}: native alphabet is not the 20 canonical protein residues")
    reorder = [output_alphabet.index(aa) for aa in alphabet]
    per_proto = defaultdict(list)
    metadata = {}
    if set(outputs) != set(axes):
        raise ValueError(f"{mutator.alias}: native output assemblies do not match the proposed inputs")
    for assembly, spans in axes.items():
        output = outputs[assembly]
        values = np.asarray(output["sampling_probs"], dtype=float)
        length = spans[-1][-1]
        if values.ndim != 3 or values.shape[0] == 0 or values.shape[1:] != (length, len(reorder)):
            raise ValueError(f"{mutator.alias}: native probability shape {values.shape} does not match {assembly!r}")
        mask = np.asarray(output.get("native_row_mask", np.ones(length)), dtype=bool)
        coordinate_axis = coordinate_axes.get(assembly, {})
        ids = output.get("native_residue_ids", coordinate_axis.get("native_residue_ids"))
        source = output.get("structure_source", coordinate_axis.get("structure_source"))
        if mask.shape != (length,) or (ids is not None and len(ids) != length):
            raise ValueError(f"{mutator.alias}: native row metadata does not match {assembly!r}")
        one_plane = values.mean(axis=0)[:, reorder]
        chains = []
        for proto, chain, start, end in spans:
            rows = [row for row in range(start, end) if row in selected[assembly] and mask[row]]
            if rows:
                local_rows = np.asarray(rows) - start
                per_proto[proto].append((local_rows, one_plane[rows]))
            chains.append({
                "protomer": proto, "chain": chain, "length": end - start,
                "reported_positions": [row - start + 1 for row in rows],
                **({"native_residue_ids": ids[start:end]} if ids is not None else {}),
            })
        metadata[assembly] = {
            "probability_planes": int(values.shape[0]), "chains": chains,
            **({"structure_source": source} if source is not None else {}),
        }

    # One contribution per design protomer before the shared-Segment reduction.
    # Absent or masked-out occurrences must not dilute a usable row with zeros.
    probabilities = {}
    for proto, contributions in per_proto.items():
        totals = np.zeros((len(base.sites[proto]), len(alphabet)), dtype=float)
        counts = np.zeros((totals.shape[0], 1), dtype=int)
        for rows, values in contributions:
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{mutator.alias}: invalid native probability row for {proto!r}")
            totals[rows] += values
            counts[rows] += 1
        probabilities[proto] = np.divide(totals, counts, out=totals, where=counts > 0)
    return base.map_rows(probabilities, {}), {
        "native_alphabet": list(getattr(mutator, "backend_aa_order", output_alphabet)),
        "assemblies": metadata,
    }


def _probability_proposal(request, axes, eligible, rng, proposal_type):
    mutator = request.mutator
    client = getattr(mutator.runner, "client", None)
    if client is None:
        raise ValueError(f"{mutator.alias}: unified proposals require a resident native daemon")
    prompts, selected = _inputs(request, axes, eligible, rng)
    coordinate_axes = {}
    seeds = {}
    capture = (mutator.runner.capture_proposal_requests()
               if mutator.name == "CarbonDesign" else nullcontext())
    with ExitStack() as cleanup, capture as receipts:
        if mutator.name == "CarbonDesign":
            features = mutator.prepare_mutation_input(
                request.base.protomers, request.scores, request.runtime,
                proposal_names=axes, proposal_cleanup=cleanup, predocked=True,
            )
        elif mutator.name == "ESMIF":
            seeds = {assembly: int(rng.integers(2**63)) for assembly in axes}
            features, coordinate_axes = mutator.prepare_proposal_features(
                prompts, axes, request.scores, seeds, predocked=True,
            )
        else:
            features = mutator.prepare_proposal_features(prompts)
        if set(features) != set(axes):
            raise ValueError(f"{mutator.alias}: some proposed inputs have no native features")
        outputs = mutator.compute_mutation(features)
        rows, metadata = _distribution_rows(request, axes, selected, outputs, coordinate_axes)
        if receipts is None:
            receipts = [proposal_daemon_receipt(client)]
    if seeds:
        metadata["autoregressive_prefix_seeds"] = seeds
    return proposal_type(
        mutator.alias, request.budget, distributions=rows, requests=tuple(receipts),
        native_sampling={"step": request.step, **metadata},
    )


def _dplm_proposal(request, axes, eligible, rng, proposal_type, atomic_type):
    mutator, base = request.mutator, request.base
    # One native bank is joint within its chosen assembly. Ordinal i in two
    # independently requested assemblies would not establish a joint sample.
    assembly = tuple(axes)[int(rng.integers(len(axes)))]
    spans = axes[assembly]
    original = "".join(base.sequences[proto] for proto, _, _, _ in spans)
    sites = _bounded_sites(eligible[assembly].values(), request.budget, rng)
    mask_rows = {row: site for row, site in eligible[assembly].items() if site in sites}
    # Include every occurrence of a selected site; otherwise a tied copy of
    # the parent is visible while the model proposes its supposed replacement.
    for proto, _, start, _ in spans:
        for index, site in enumerate(base.sites[proto]):
            if site in sites:
                mask_rows[start + index] = site
    native_seed = int(rng.integers(2**32))  # NumPy legacy seed in the DPLM worker.
    samples, receipts, stats = mutator.compute_proposal_bank(
        assembly=assembly, sequence=original, mask_positions=sorted(mask_rows), seed=native_seed,
    )

    alphabet = set(get_aa_order(ProtomerTypes.PROTEIN))
    packets = []
    for native_index, candidate in samples:
        if len(candidate) != len(original):
            continue
        identities = {}
        for row, (before, after) in enumerate(zip(original, candidate, strict=True)):
            site = mask_rows.get(row)
            if site is None:
                if before != after:
                    break
                continue
            if after not in alphabet or after != identities.setdefault(site, after):
                break
        else:
            replacements = {}
            for (segment, position), after in identities.items():
                if after != base.before[segment, position]:
                    sequence = replacements.setdefault(segment, list(base.segments[segment].sequence))
                    sequence[position] = after
            packets.append(atomic_type(
                segment_sequences={segment: "".join(residues) for segment, residues in replacements.items()},
                native_metadata={"assembly": assembly, "native_sample_index": native_index,
                                 "request_id": receipts[0]["request_id"], "step": request.step},
            ))

    if not packets:
        error = ProposalInfeasible(
            "native_sample_outside_budget",
            f"{mutator.alias}: no complete DPLM draw satisfies the mask and shared Segment identities for {assembly!r}",
        )
        error.proposal_request = receipts[0]
        raise error
    return proposal_type(
        mutator.alias, request.budget, requests=receipts, atomic_samples=tuple(packets[:request.count]),
        native_sampling={
            "step": request.step, "assembly": assembly, "masked_rows": [row + 1 for row in sorted(mask_rows)],
            "unique_masked_sites": len(sites), "admissible_sample_count": len(packets),
            "published_sample_count": min(len(packets), request.count), **stats,
        },
    )


def propose_sequence(request):
    """Return native distributions, or whole diffusion draws, without staging edits."""
    from astrolabe.mutators.proposal_contract import AliasProposal, AtomicSample

    mutator, base = request.mutator, request.base
    if request.budget == 0:
        return AliasProposal(mutator.alias, request.budget)
    original = request.scores
    predocker = getattr(mutator, "predocker", None)
    if predocker is not None:
        request = replace(request, scores=run_nested_predocker_on_scores(predocker, original))
    excluded = prepare_exclude_sites(
        mutator.position_selector, request.scores, base.mutable_protomers,
        runtime_config=request.runtime, mutator_alias=mutator.alias,
    )
    axes, eligible = _axes(request, {name: set(rows) for name, rows in excluded.items()})
    if not axes:
        return AliasProposal(mutator.alias, request.budget)
    rng = np.random.default_rng(request.seed)
    if mutator.name == "DPLM":
        return _dplm_proposal(request, axes, eligible, rng, AliasProposal, AtomicSample)
    result = _probability_proposal(request, axes, eligible, rng, AliasProposal)
    if predocker is not None or mutator.capabilities.needs_structure:
        structures = {
            name: {
                "source": str(original.complex_paths[name]),
                "prepared": str(request.scores.complex_paths[name]),
            }
            for name in axes
            if name in (original.complex_paths or {}) and name in (request.scores.complex_paths or {})
        }
        result = replace(result, structures=structures)
    return result
