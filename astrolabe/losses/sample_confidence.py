"""Crop native confidence observations before taking the equal-sample mean."""

from dataclasses import replace
from contextlib import contextmanager
from contextvars import ContextVar
from math import fsum
from numbers import Integral
from pathlib import Path

import numpy as np

from astrolabe.selectors.frozen_reference import (
    frozen_references_active, paired_sample_sites, sample_selection_context as _sample_context,
)
from astrolabe.selectors.selection import AtomName
from astrolabe.selectors.spec import resolve_selector_spec
from astrolabe.selectors.utils import select
from astrolabe.evaluators.async_io import parallel_map_ordered, wait_for_path
from astrolabe.evaluators.scores import Confidence, confidence_scale


_NATIVE_METRICS = {name: aliases - {"atom_plddt"} for name, aliases in Confidence.native_names.items()}
_FROZEN_PDE = ContextVar("configured_frozen_pde", default=None)


@contextmanager
def frozen_pde_score_context(read):
    token = _FROZEN_PDE.set(read)
    try:
        yield
    finally:
        _FROZEN_PDE.reset(token)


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

    def identity(site):
        return site if isinstance(site.position, AtomName) else context.residue_identity(site)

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
        resolved = identity(site)
        if resolved in indices:
            raise ValueError(f"ambiguous {axis.kind} axis: multiple entries for {site}")
        indices[resolved] = index
    missing = {site for site in selected if identity(site) not in indices}
    if missing:
        example = min(missing, key=lambda site: (site.chain, str(site.position)))
        raise ValueError(f"{len(missing)} selected site(s) missing from {axis.kind} axis, including {example}")

    def physical_order(site):
        if isinstance(site.position, AtomName):
            atom = site.position
            canonical = context.ligand_atom_ids.get(site)
            identity = ((0, canonical) if canonical is not None else
                        (1, atom.residue_number, atom.insertion_code, atom.component, atom.name))
            return site.chain, 1, identity
        return site.chain, 0, site.position

    # Keep the native array unchanged. Gather each axis in physical label
    # order so different native layouts (or a renamed ligand atom) don't
    # change the order in which the same selected objects are reduced.
    return np.asarray([indices[identity(site)] for site in sorted(selected, key=physical_order)], dtype=int)


def _select_sample_sites(spec, context, side):
    try:
        selected = select(spec, context).sites
    except ValueError as exc:
        raise ValueError(f"{side}: {exc}") from exc
    if not selected:
        raise ValueError(f"{side} selected no sites")
    if resolve_selector_spec(spec).identity != "complex" and any(
        isinstance(site.position, AtomName) and site not in context.ligand_atom_ids for site in selected
    ):
        raise ValueError(f"{side}: selected ligand atom lacks explicit canonical identity")
    return selected


def _measurement_sites(spec, sample, context, side, evidence):
    if evidence is not None:
        try:
            sites = paired_sample_sites(spec, sample, context, evidence)
        except ValueError as exc:
            raise ValueError(f"{side}: {exc}") from exc
        if sites is not None:
            return sites
    return _select_sample_sites(spec, context, side)


def _native_confidence_metric(sample, metric, rank, *, atom_plddt=False):
    native_names = {"plddt", "atom_plddt"} if atom_plddt else _NATIVE_METRICS[metric]
    observations = [
        value for value in sample.metrics if value.name in native_names and len(value.axes) == rank
    ]
    if metric == "plddt" and not atom_plddt and rank == 1 and len(observations) == 2:
        by_scope = {(value.name, value.axes[0].kind): value for value in observations}
        if set(by_scope) == {("plddt", "token"), ("residue_plddt", "residue")}:
            observations = [by_scope["residue_plddt", "residue"]]
    if len(observations) != 1:
        raise ValueError(f"expected one rank-{rank} native {metric}, found {len(observations)}")
    observation = observations[0]
    scale = confidence_scale(metric, observation.unit)
    values = np.asarray(observation.values)
    if values.ndim != rank:
        raise ValueError(f"native {metric} no longer has rank {rank}")
    return observation, scale


def _native_confidence(sample, metric, rank, *, atom_plddt=False):
    observation, scale = _native_confidence_metric(sample, metric, rank, atom_plddt=atom_plddt)
    return observation.axes, np.asarray(observation.values), scale


def measure_sample_confidence(sample, metric, selectors, context, *, evidence=None):
    """Return the native crop's mean and the physical labels used on each axis."""
    rank = len(selectors)
    sides = ("left", "right") if rank == 2 else ("selector",)
    selected_axes = [(side, _measurement_sites(spec, sample, context, side, evidence))
                     for side, spec in zip(sides, selectors, strict=True)]
    atom_plddt = False
    if metric == "plddt":
        selected = selected_axes[0][1]
        num_ligand_atoms = sum(isinstance(site.position, AtomName) for site in selected)
        if 0 < num_ligand_atoms < len(selected):
            raise ValueError("pLDDT cannot mix ligand atoms and polymer residues in one selector")
        atom_plddt = num_ligand_atoms > 0
    observation, scale = _native_confidence_metric(sample, metric, rank, atom_plddt=atom_plddt)
    axes, values = observation.axes, np.asarray(observation.values)
    polymer_labels = (
        _polymer_sites_by_label(context)
        if any(isinstance(site.position, int) for _, sites in selected_axes for site in sites)
        else {}
    )
    indices = []
    for dimension, (axis, (side, selected)) in enumerate(zip(axes, selected_axes, strict=True)):
        try:
            indices.append(_axis_indices(axis, values.shape[dimension], context, polymer_labels, selected))
        except ValueError as exc:
            raise ValueError(f"{side}: {exc}") from exc
    subset = values[indices[0]] if rank == 1 else values[np.ix_(*indices)]
    if not np.isfinite(subset).all():
        raise ValueError("selected confidence includes non-finite values")
    selected_axes = tuple(replace(axis, labels=tuple(axis.labels[index] for index in selected))
                          for axis, selected in zip(axes, indices, strict=True))
    return float(np.mean(subset)) * scale, selected_axes


def retain_polymer_confidence(sample, metric, rank, context):
    """Return an unchanged observation whose labelled polymer domain can be resolved."""
    observation, _ = _native_confidence_metric(sample, metric, rank)
    polymer_labels = _polymer_sites_by_label(context)
    for axis, size in zip(observation.axes, np.shape(observation.values), strict=True):
        selected = {polymer_labels[(label.chain_id, label.residue_index)]
                    for label in axis.labels or ()
                    if (label.chain_id, label.residue_index) in polymer_labels}
        if not selected:
            raise ValueError(f"requires a verified polymer {metric} axis")
        _axis_indices(axis, size, context, polymer_labels, selected)
    return observation


def mean_sample_scores(eval_result, metric, *, protomers, measure):
    """Measure every bound sample independently, then give each sample equal weight."""
    states = getattr(eval_result, "sample_loss_evidence", {})
    result = {}
    for state in eval_result.names:
        evidence = states.get(state)
        if evidence is None or not evidence.prediction.samples:
            raise ValueError(f"{metric} sample selector requires Core sample evidence for {state!r}")
        if evidence.input.oligomer != state or evidence.prediction.state != state:
            raise ValueError(f"{metric} sample selector received evidence for the wrong state: {state!r}")
        records_by_sample = {}
        for owner in eval_result.scopes.values():
            for record in owner.native:
                if record.subject == state and record.request_id == evidence.request_id:
                    records_by_sample.setdefault(record.sample, []).append(record)

        def _score_sample(sample):
            try:
                if sample.structure is not None:
                    wait_for_path(sample.structure)
                if sample.structure is None or not Path(sample.structure).is_file():
                    raise ValueError("missing original sample coordinates")
                context = _sample_context(
                    state, sample.structure, evidence.input, protomers,
                    evidence.ligand_atom_ids.get(sample.key, {}),
                )
                records = tuple(records_by_sample.get(sample.key, ()))
                if len({(record.producer, record.candidate_id, record.proposal_id)
                        for record in records}) > 1:
                    raise ValueError("ambiguous sample producer or candidate")
                sample_path = Path(sample.structure).resolve()
                for record in records:
                    artifact = record.artifact
                    if (artifact is None or artifact.assembly != state or artifact.sample != sample.key
                            or artifact.path.resolve() != sample_path):
                        raise ValueError("score confidence is not bound to these original sample coordinates")
                # The raw Metric has no availability field. Never let a
                # finite partial array masquerade as a complete observation.
                metrics = tuple(record.metric for record in records if record.status == "present")
                # The score contract is the numerical owner. Sample evidence
                # supplies coordinates/mapping, not another metric fallback.
                return measure(replace(sample, metrics=metrics), context, evidence)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{metric} {state!r} {sample.key} (request {evidence.request_id}): {exc}") from exc

        means = parallel_map_ordered(
            _score_sample,
            evidence.prediction.samples,
            preserve_context=True,
        )
        result[state] = fsum(means) / len(means)
    return result


def selected_sample_confidence(eval_result, metric, selectors, *, protomers):
    if metric == "pde" and not frozen_references_active() and (read := _FROZEN_PDE.get()) is not None:
        return {state: read(state, selectors) for state in eval_result.names}
    return mean_sample_scores(
        eval_result, metric, protomers=protomers,
        measure=lambda sample, context, evidence: measure_sample_confidence(
            sample, metric, selectors, context, evidence=evidence,
        )[0],
    )
