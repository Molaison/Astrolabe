"""Interchain PAE on two residue selections in one verified native sample."""

from functools import partial
from itertools import product
import logging

import numpy as np

from astrolabe.config.loss_config import resolve_sample_loss_selectors
from astrolabe.losses.base import loss_registry, resolve_loss_runtime_context
from astrolabe.losses.sample_confidence import (
    _axis_indices, _measurement_sites, _native_confidence, _polymer_sites_by_label,
    mean_sample_scores,
)
from astrolabe.selectors.frozen_reference import frozen_references_active
from astrolabe.utils.log_events import log_event


logger = logging.getLogger(__name__)
_FORWARD = "left_to_right"
_REVERSE = "right_to_left"
_COMBINE = {"min": np.minimum, "max": np.maximum, "mean": lambda a, b: a / 2 + b / 2}


def _direction_indices(values, axes, context, labels, left, right, direction):
    """Index each requested direction using its own row and column labels."""
    pairs = {_FORWARD: (left, right), _REVERSE: (right, left)}
    indices = {}
    for name in pairs if direction == "both" else (direction,):
        try:
            indices[name] = tuple(
                _axis_indices(axis, size, context, labels, sites)
                for axis, size, sites in zip(axes, values.shape, pairs[name], strict=True)
            )
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return indices


def _reduce(values, reduction):
    if not np.isfinite(values).all():
        raise ValueError("selected PAE includes non-finite values")
    return float(np.mean(values, dtype=np.float64) if reduction == "mean" else np.min(values))


def _block_score(values, indices, reduction, report):
    directional = {
        name: _reduce(values[np.ix_(rows, columns)], reduction)
        for name, (rows, columns) in indices.items()
    }
    # Bidirectional blocks cover the same residue pairs in opposite directions.
    # With equal block sizes, the pooled mean is the mean of the two means.
    score = _reduce(tuple(directional.values()), reduction)
    report(result="block", cell_count=sum(len(rows) * len(columns) for rows, columns in indices.values()),
           value=score, **directional)
    return score


def _contact_coordinates(context, sites, method):
    from astrolabe.utils.chemicals import aa2long, aa2num

    rows = {site: index for index, site in enumerate(sites)}
    xyz = np.zeros((len(sites), 14, 3), dtype=float)
    mask = np.zeros(xyz.shape[:2], dtype=bool)
    for key in sorted({(site.complex, site.chain) for site in sites}):
        chain = context.by_chain[key]
        if chain.polymer_type != "p":
            raise ValueError("SC/CA contacts require two protein residue selections")
        atoms = context.coordinates.atoms(chain)
        for site, name, residue, point in zip(atoms.sites, atoms.names, atoms.residue_names, atoms.xyz, strict=True):
            if site not in rows:
                continue
            if method == "ca":
                if name != "CA":
                    continue
                column = 1
            else:
                residue_type = aa2num.get(residue)
                if residue_type is None:
                    raise ValueError(f"no SC atom inventory for {site} ({residue})")
                # The legacy SC kernel uses the standard backbone and
                # side-chain heavy atoms in the first 14 slots.
                atom_names = [atom.strip() if atom else "" for atom in aa2long[residue_type][:14]]
                if name not in atom_names:
                    continue
                column = atom_names.index(name)
            row = rows[site]
            xyz[row, column] = point
            mask[row, column] = True
    for site, available in zip(sites, mask.any(axis=1), strict=True):
        if not available:
            raise ValueError(f"missing {method} contact coordinates for {site}")
    return {"pdb_idx": [(site.chain, site.position) for site in sites], "xyz": xyz, "mask": mask}


def _contact_groups(context, left, right, method, cutoff):
    from astrolabe.losses.interaction import _ca_contact_pairs, _sc_contact_pairs

    def order(site):
        return site.chain, site.position

    # The sample axis indices use this same physical order for polymer sites.
    left_order, right_order = sorted(left, key=order), sorted(right, key=order)
    sites = left_order + right_order
    parsed = _contact_coordinates(context, sites, method)
    left_chains = sorted({site.chain for site in left})
    right_chains = sorted({site.chain for site in right})
    contacts = _sc_contact_pairs if method == "sc" else _ca_contact_pairs
    for chain_a, chain_b in product(left_chains, right_chains):
        # Packing the left sites first also makes the SC kernel's unordered
        # pairs point left to right.
        positions = contacts(parsed, chain_a, chain_b, cutoff=cutoff)
        if not positions:
            raise ValueError(f"no {method} contacts within the selected sites of chain pair {chain_a!r}–{chain_b!r}")
        pair_left, pair_right = np.asarray(positions, dtype=int).T
        yield chain_a, chain_b, pair_left, pair_right - len(left_order)


def _contact_score(values, indices, groups, reduction, direction_reduction, report):
    pair_scores = []
    for chain_a, chain_b, left, right in groups:
        directional = {
            name: np.asarray(
                values[rows[left], columns[right]] if name == _FORWARD else values[rows[right], columns[left]],
                dtype=np.float64,
            )
            for name, (rows, columns) in indices.items()
        }
        summary = {name: _reduce(cells, reduction) for name, cells in directional.items()}
        score = (next(iter(summary.values())) if len(directional) == 1 else
                 _reduce(_COMBINE[direction_reduction](directional[_FORWARD], directional[_REVERSE]), reduction))
        pair_scores.append(score)
        report(result="chain_pair", left_chain=chain_a, right_chain=chain_b,
               contact_count=len(left), value=score, **summary)
    score = float(np.mean(pair_scores))
    report(result="sample", chain_pair_count=len(pair_scores), value=score)
    return score


def _selected_pair_pae(eval_result, kind, options, *, protomers, alias):
    _, specs = resolve_sample_loss_selectors(kind, options)
    direction, reduction = options["direction"], options["reduction"]
    method = options.get("contact_method")
    cutoff = options.get("cutoff")
    if method is not None and cutoff is None:
        cutoff = 5.0 if method == "sc" else 8.0
    direction_reduction = options.get("direction_reduction")

    def measure(sample, context, evidence):
        left, right = (_measurement_sites(specs[side], sample, context, side, evidence) for side in ("left", "right"))
        if any(not isinstance(site.position, int) for site in left | right):
            raise ValueError(f"{kind} requires polymer residue selections")
        left_chains = {site.chain for site in left}
        right_chains = {site.chain for site in right}
        if left_chains & right_chains:
            raise ValueError(f"{kind} requires disjoint physical chain groups")
        axes, values, _ = _native_confidence(sample, "pae", 2)
        labels = _polymer_sites_by_label(context)
        indices = _direction_indices(values, axes, context, labels, left, right, direction)
        report = partial(
            log_event, logger=logger, event="sample_pae", component="loss", alias=alias or kind,
            method=kind, request_id=evidence.request_id, oligo=context.chains[0].complex,
            sample_id=sample.key.native_id, seed=sample.key.seed, unit="angstrom",
            direction=direction, reduction=reduction, direction_reduction=direction_reduction,
            left_chains=sorted(left_chains), right_chains=sorted(right_chains),
            left_sites=len(left), right_sites=len(right), contact_method=method, cutoff=cutoff,
        )
        if kind == "interchain_pae":
            return _block_score(values, indices, reduction, report)
        groups = _contact_groups(context, left, right, method, cutoff)
        return _contact_score(values, indices, groups, reduction, direction_reduction, report)

    return mean_sample_scores(eval_result, kind, protomers=protomers, measure=measure)


@loss_registry.register(
    description="PAE on selected SC/CA contacts, reduced per chain pair before the equal chain-pair mean",
    required_params=["left", "right", "direction", "reduction"],
    optional_params=["direction_reduction", "contact_method", "cutoff"],
    supports_oligomer_specific=True,
    result_scope="object",
    unit="angstrom",
)
def contact_pae(
    eval_result, *, left, right, direction, reduction, direction_reduction=None,
    contact_method="sc", cutoff=None, selector_protomers=None, loss_alias=None,
):
    """Combine directions per contact, reduce contacts per chain pair, and average pairs and samples."""
    from .frozen_af3 import frozen_contact_scores

    options = dict(
        left=left, right=right, direction=direction, reduction=reduction,
        direction_reduction=direction_reduction, contact_method=contact_method, cutoff=cutoff,
    )
    if not frozen_references_active():
        frozen = frozen_contact_scores(eval_result.names, loss_alias, options)
        if frozen is not None:
            return frozen
    return _selected_pair_pae(
        eval_result, "contact_pae", options,
        protomers=resolve_loss_runtime_context().protomers if selector_protomers is None else selector_protomers,
        alias=loss_alias,
    )


@loss_registry.register(
    description="Mean or minimum PAE over the selected interchain block in one or both directions",
    required_params=["left", "right", "direction", "reduction"],
    supports_oligomer_specific=True,
    result_scope="object",
    unit="angstrom",
)
def interchain_pae(
    eval_result, *, left, right, direction, reduction, selector_protomers=None, loss_alias=None,
):
    """Reduce all selected cells in the requested blocks, then average samples."""
    return _selected_pair_pae(
        eval_result, "interchain_pae",
        dict(left=left, right=right, direction=direction, reduction=reduction),
        protomers=resolve_loss_runtime_context().protomers if selector_protomers is None else selector_protomers,
        alias=loss_alias,
    )
