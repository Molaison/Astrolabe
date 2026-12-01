"""Crop native confidence observations before taking the equal-sample mean."""

from dataclasses import replace
from math import fsum
from numbers import Integral
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from astrolabe.loss_config import confidence_selector_options
from astrolabe.selectors.selection import AtomName, SelectionContext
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


def _sample_context(state, path, observation, protomers, ligand_atom_ids):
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
    context = replace(
        context, chains=tuple(chains), ligand_atom_ids=ligand_atom_ids, require_ligand_atom_ids=True,
    )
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


def _ligand_sites_by_label(context, selected):
    labels = {}
    for chain_key in {(site.complex, site.chain) for site in selected}:
        for site in context.coordinates.atoms(context.by_chain[chain_key]).sites:
            atom = site.position
            labels.setdefault((site.chain, atom.residue_number, atom.name), set()).add(site)
    return labels


def _axis_indices(axis, size, context, polymer_labels, selected):
    ligand_sites = {site for site in selected if isinstance(site.position, AtomName)}
    polymer_selected = len(ligand_sites) != len(selected)
    if ligand_sites and axis.kind not in {"atom", "token"}:
        raise ValueError("ligand sites require a verified atom axis or atom-labelled token axis")
    if polymer_selected and axis.kind not in {"residue", "token"}:
        raise ValueError("polymer sites require a residue/token axis; atom weights are not inferred")
    if axis.labels is None or len(axis.labels) != size:
        domain = "atom/token" if ligand_sites else "residue/token"
        raise ValueError(f"requires a verified {domain} axis, got {axis.kind!r}")

    state = context.chains[0].complex
    ligand_labels = _ligand_sites_by_label(context, ligand_sites)
    ligand_chains = {site.chain for site in ligand_sites}
    indices = {}
    for index, label in enumerate(axis.labels):
        chain = context.by_chain.get((state, label.chain_id))
        if chain is None or not isinstance(label.residue_index, Integral):
            raise ValueError(f"unmapped {axis.kind} axis label {label}")
        if chain.sequence is None:
            if chain.name not in ligand_chains:
                continue
            local_sites = ligand_labels.get((label.chain_id, label.residue_index, label.atom_name), ())
            if not local_sites:
                raise ValueError(f"unmapped ligand {axis.kind} axis label {label}; explicit atom label required")
            if len(local_sites) != 1:
                raise ValueError(f"ambiguous ligand {axis.kind} axis label {label} in sample coordinates")
            (site,) = local_sites
        else:
            if not polymer_selected:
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

    def physical_order(site):
        if isinstance(site.position, AtomName):
            return site.chain, 1, context.ligand_atom_ids[site]
        return site.chain, 0, site.position

    # Keep the native array unchanged. Gather each axis in physical label
    # order so different native layouts (or a renamed ligand atom) don't
    # change the order in which the same selected objects are reduced.
    return np.asarray([indices[site] for site in sorted(selected, key=physical_order)], dtype=int)


def _sample_mean(sample, metric, selectors, context):
    rank = len(selectors)
    selected_axes = []
    for dimension, spec in enumerate(selectors):
        side = ("left", "right")[dimension] if rank == 2 else "selector"
        try:
            selected = select(spec, context).sites
        except ValueError as exc:
            raise ValueError(f"{side}: {exc}") from exc
        if not selected:
            raise ValueError(f"{side} selected no sites")
        if any(isinstance(site.position, AtomName) and site not in context.ligand_atom_ids for site in selected):
            raise ValueError(f"{side}: selected ligand atom lacks explicit canonical identity")
        selected_axes.append((side, selected))

    native_names = _NATIVE_METRICS[metric]
    if metric == "plddt":
        selected = selected_axes[0][1]
        num_ligand_atoms = sum(isinstance(site.position, AtomName) for site in selected)
        if num_ligand_atoms:
            if num_ligand_atoms != len(selected):
                raise ValueError("pLDDT cannot mix ligand atoms and polymer residues in one selector")
            native_names = {"plddt", "atom_plddt"}
    observations = [
        value for value in sample.metrics if value.name in native_names and len(value.axes) == rank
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
    polymer_labels = (
        _polymer_sites_by_label(context)
        if any(isinstance(site.position, int) for _, sites in selected_axes for site in sites)
        else {}
    )
    indices = []
    for dimension, (axis, (side, selected)) in enumerate(zip(observation.axes, selected_axes, strict=True)):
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
                context = _sample_context(
                    state, sample.structure, evidence.input, protomers,
                    evidence.ligand_atom_ids.get(sample.key, {}),
                )
                means.append(_sample_mean(sample, metric, selectors, context))
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{metric} {state!r} {sample.key} (request {evidence.request_id}): {exc}") from exc
        result[state] = fsum(means) / len(means)
    return result
