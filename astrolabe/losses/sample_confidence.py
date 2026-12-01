"""Crop native confidence observations before taking the equal-sample mean."""

from dataclasses import replace
from numbers import Integral
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from astrolabe.loss_config import confidence_selector_options
from astrolabe.selectors.selection import SelectionContext, Site
from astrolabe.selectors.utils import select


_NATIVE_METRICS = {
    "plddt": {"plddt", "residue_plddt"},
    "pae": {"pae", "full_pae"},
    "pde": {"pde", "full_pde"},
}
_POLYMER_TYPES = {"ProteinChain": "p", "RnaChain": "r", "DnaChain": "d"}


def confidence_selectors(metric, *, selector_mode, selector, left=None, right=None):
    config = {"selector_mode": selector_mode, "selector": selector, "left": left, "right": right}
    fields = confidence_selector_options(metric, config)
    if selector_mode == "sample" and fields == ("selector",) and metric != "plddt":
        return selector, selector
    return tuple(config[field] for field in fields)


def _sample_context(state, path, observation, protomers):
    # Do not expose the canonical result, poses or other states to this Selector.
    # A sample index or seed is not a relationship between separate predictions.
    view = SimpleNamespace(names=[state], complex_paths={state: path})
    context = SelectionContext.from_evaluation(view, protomers)
    dispatched = {chain: (kind, sequence) for chain, kind, sequence in observation.chains}
    if len(dispatched) != len(observation.chains) or set(dispatched) != {chain.name for chain in context.chains}:
        raise ValueError("selector chains do not match the dispatched physical chain IDs")
    chains = []
    for chain in context.chains:
        kind, sequence = dispatched[chain.name]
        if ((chain.sequence is None) != (sequence is None)
                or (sequence is not None and _POLYMER_TYPES.get(kind) != chain.polymer_type)
                or (sequence is None and kind != "Ligand")):
            raise ValueError(f"selector chain {chain.name!r} has a different type from the dispatched input")
        # The active protomer may still store the last accepted sequence. Use
        # exactly the sequence observed at this dispatch, including pending edits.
        chains.append(replace(chain, sequence=sequence))
    context = replace(context, chains=tuple(chains))
    if {chain.name for chain in context.model(state)} != set(dispatched):
        raise ValueError("sample coordinate chains do not match the dispatched physical chain IDs")
    return context


def _polymer_sites_by_label(context):
    labels = {}
    for chain in context.chains:
        if chain.sequence is None:
            continue
        for site, (chain_id, residue_number, insertion_code, _) in (
            context.coordinates.atoms(chain).residue_labels.items()
        ):
            # The current Core confidence producers do not declare how to
            # remap shifted author numbering or insertion codes to positions.
            if site.position != residue_number or insertion_code:
                raise ValueError(f"no verified position-to-coordinate label for {site}")
            labels[chain_id, residue_number] = site
    return labels


def _axis_indices(axis, size, context, polymer_labels, selected):
    if axis.kind not in {"residue", "token"} or axis.labels is None or len(axis.labels) != size:
        raise ValueError(f"requires a verified residue/token axis, got {axis.kind!r}")
    state = context.chains[0].complex
    indices = {}
    for index, label in enumerate(axis.labels):
        chain = context.by_chain.get((state, label.chain_id))
        if chain is None or not isinstance(label.residue_index, Integral):
            raise ValueError(f"unmapped {axis.kind} axis label {label}")
        if chain.sequence is None:
            continue
        site = polymer_labels.get((label.chain_id, label.residue_index))
        if site is None or label.atom_name is not None:
            raise ValueError(f"unmapped polymer {axis.kind} axis label {label}")
        if site in indices:
            raise ValueError(f"ambiguous {axis.kind} axis: multiple entries for {site}")
        indices[site] = index
    missing = selected - indices.keys()
    if missing:
        example = min(missing, key=lambda site: (site.chain, str(site.position)))
        raise ValueError(f"{len(missing)} selected site(s) missing from {axis.kind} axis, including {example}")
    return np.asarray(sorted(indices[site] for site in selected), dtype=int)


def _sample_mean(sample, metric, selectors, context):
    rank = len(selectors)
    observations = [
        value for value in sample.metrics if value.name in _NATIVE_METRICS[metric] and len(value.axes) == rank
    ]
    if len(observations) != 1:
        raise ValueError(f"expected one rank-{rank} native {metric}, found {len(observations)}")
    observation = observations[0]
    scales = {"percent": 0.01, "fraction": 1} if metric == "plddt" else {"angstrom": 1}
    if observation.unit not in scales:
        raise ValueError(f"unsupported native unit {observation.unit!r}")
    values = np.asarray(observation.values)
    if values.ndim != rank:
        raise ValueError(f"native {metric} no longer has rank {rank}")
    polymer_labels = _polymer_sites_by_label(context)
    indices = []
    for dimension, (axis, spec) in enumerate(zip(observation.axes, selectors, strict=True)):
        selected = select(spec, context).sites
        side = ("left", "right")[dimension] if rank == 2 else "selector"
        if not selected:
            raise ValueError(f"{side} selected no sites")
        if any(not isinstance(site.position, int) for site in selected):
            raise ValueError(f"{side} selects ligand atoms without a supported explicit axis mapping")
        try:
            indices.append(_axis_indices(axis, values.shape[dimension], context, polymer_labels, selected))
        except ValueError as exc:
            raise ValueError(f"{side}: {exc}") from exc
    subset = values[indices[0]] if rank == 1 else values[np.ix_(*indices)]
    if not np.isfinite(subset).all():
        raise ValueError("selected confidence includes non-finite values")
    return float(np.mean(subset)) * scales[observation.unit]


def selected_sample_confidence(eval_result, metric, selectors, *, protomers):
    states = getattr(eval_result, "sample_loss_evidence", {})
    result = {}
    for state in eval_result.names:
        evidence = states.get(state)
        if evidence is None or not evidence.prediction.samples:
            raise ValueError(f"{metric} sample selector requires Core sample evidence for {state!r}")
        if evidence.input.oligomer != state or evidence.prediction.state != state:
            raise ValueError(f"{metric} sample selector received evidence for the wrong state: {state!r}")
        means = []
        for sample in evidence.prediction.samples:
            try:
                if sample.structure is None or not Path(sample.structure).is_file():
                    raise ValueError("missing original sample coordinates")
                context = _sample_context(state, sample.structure, evidence.input, protomers)
                means.append(_sample_mean(sample, metric, selectors, context))
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{metric} {state!r} {sample.key} (request {evidence.request_id}): {exc}") from exc
        result[state] = float(np.mean(means))
    return result
