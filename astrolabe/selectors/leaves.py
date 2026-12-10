"""Built-in selector primitives. Each returns sites before identity projection."""

from __future__ import annotations

from math import isfinite
import re
import warnings

from astrolabe.selectors.backends import (
    BIOTITE, ROSETTA, bfactor_backend, buried_unsat_backend, cdr_backend,
    interface_backend, interface_energy_backend, membrane_provider, surface_backend,
)
from astrolabe.selectors.coordinate_modes import interface_mode


def _tokens(value):
    return (value,) if isinstance(value, str) else tuple(value)


def _chains(evaluator, *, protomer=None, chain=None, complex=None):
    return [
        entry for entry in evaluator.context.chains
        if (protomer is None or entry.protomer in _tokens(protomer))
        and (chain is None or entry.name in _tokens(chain))
        and (complex is None or entry.complex in _tokens(complex))
    ]


def _positions(indices, length):
    if indices is None:
        return range(1, length + 1)
    if isinstance(indices, str):
        def expand():
            for item in indices.split(","):
                match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
                if not match:
                    raise ValueError(f"Invalid selector range {item!r}")
                start, stop = int(match[1]), int(match[2] or match[1])
                if not 1 <= start <= stop <= length:
                    raise ValueError(f"Selector range {item!r} is outside [1, {length}]")
                yield from range(start, stop + 1)
        return tuple(expand())
    values = (indices,) if type(indices) is int else tuple(indices)
    if any(type(pos) is not int or not 1 <= pos <= length for pos in values):
        raise ValueError(f"Selector positions {values!r} are outside [1, {length}]")
    return values


def positions(evaluator, indices=None, *, protomer=None, chain=None, complex=None):
    return {
        entry.site(pos)
        for entry in _chains(evaluator, protomer=protomer, chain=chain, complex=complex)
        if entry.sequence is not None
        for pos in _positions(indices, len(entry.sequence))
    }


def ligand_atoms(evaluator, *, ids=None, names=None, protomer=None, chain=None, complex=None):
    context = evaluator.context
    if ids is not None and names is not None:
        raise ValueError("Use either canonical ligand ids or coordinate-local atom names")
    chains = [
        entry for entry in _chains(evaluator, protomer=protomer, chain=chain, complex=complex)
        if entry.sequence is None
    ]
    sites = {
        site
        for entry in chains
        for site in context.coordinates.atoms(entry).sites
        if (ids is None or context.ligand_atom_ids.get(site) in _tokens(ids))
        and (names is None or site.position.name in _tokens(names))
    }
    if ids is not None and context.require_ligand_atom_ids:
        canonical = _tokens(ids)
        if not canonical or not all(isinstance(atom_id, str) and atom_id for atom_id in canonical):
            raise ValueError("ligand_atoms(ids=...) requires nonempty canonical atom IDs")
        missing = set(canonical) - {context.ligand_atom_ids[site] for site in sites}
        if missing:
            raise ValueError(f"Unknown explicitly mapped ligand atom IDs in this sample: {sorted(missing)}")
        ids_by_template = {}
        for site in sites:
            entry = context.by_chain[site.complex, site.chain]
            ids_by_template.setdefault(entry.protomer, set()).add(context.ligand_atom_ids[site])
        # Only shared identities expand beyond the explicitly selected copies.
        # Atom IDs remain scoped to their ligand template in either case.
        copies = context.chains if evaluator.identity in {"chain", "segment"} else chains
        mapped = {}
        for site, atom_id in context.ligand_atom_ids.items():
            mapped.setdefault((site.complex, site.chain), set()).add(atom_id)
        for entry in copies:
            missing = ids_by_template.get(entry.protomer, set()) - mapped.get(entry.key, set())
            if missing:
                raise ValueError(f"Missing explicit ligand atom IDs on {entry.key}: {sorted(missing)}")
    return sites


def segment(evaluator, name, indices=None, *, complex=None, chain=None, protomer=None):
    return {
        entry.site(span.start - 1 + pos)
        for entry in _chains(evaluator, complex=complex, chain=chain, protomer=protomer)
        for span in entry.segments if span.identity == name
        for pos in _positions(indices, span.stop - span.start + 1)
    }


def sequence(evaluator, motif, *, protomer=None, chain=None, complex=None):
    """Select every occurrence of a literal sequence motif, including overlaps."""
    if not isinstance(motif, str) or not re.fullmatch(r"[A-Za-z]+", motif):
        raise ValueError("sequence() requires a non-empty literal polymer motif")
    motif = motif.upper()
    return {
        entry.site(pos)
        for entry in _chains(evaluator, protomer=protomer, chain=chain, complex=complex)
        if entry.sequence is not None
        for start in range(len(entry.sequence) - len(motif) + 1)
        if entry.sequence.upper().startswith(motif, start)
        for pos in range(start + 1, start + len(motif) + 1)
    }


def hotspot(evaluator, alias):
    import numpy as np
    from astrolabe.selectors.utils import bind_selector_runtime_context

    sites = set()
    masks = {}
    with bind_selector_runtime_context(getattr(evaluator.context, "runtime_context", None)):
        for chain in evaluator.context.chains:
            if chain.sequence is None:
                continue
            if chain.protomer not in masks:
                protomer = evaluator.context.protomers.get(chain.protomer)
                if protomer is None:
                    raise ValueError("hotspot() requires Astrolabe segment aliases; use positions() for direct inputs")
                mask = np.asarray(protomer.select_residues_by_alias(alias))
                if mask.shape != (len(chain.sequence),):
                    raise ValueError(f"hotspot() mask does not match {chain.key}")
                masks[chain.protomer] = mask
            sites.update(chain.site(int(index) + 1) for index in np.flatnonzero(masks[chain.protomer] > 0))
    return sites


def _target_matches(chain, target):
    if target.startswith("chain:"):
        return chain.name == target.removeprefix("chain:")
    if target.startswith("protomer:"):
        return chain.protomer == target.removeprefix("protomer:")
    if target == "ligand":
        return chain.sequence is None
    if target == "polymer":
        return chain.sequence is not None
    raise ValueError(f"Invalid interface group {target!r}; use chain:<ID>, protomer:<ID>, ligand, or polymer")


def _group(chains, values):
    return chains if values is None else [
        chain for chain in chains
        if any(_target_matches(chain, target) for target in _tokens(values))
    ]


def interface(
    evaluator, interface_distance=8.0, mode="heavy_atom", buried_sasa_cutoff=10.0,
    sasa_cutoff=0.1, sasa_sidechain_only=True, *, source=None, partner=None,
    side="both", distance_min=0.0, backend=None,
):
    mode = interface_mode(mode)
    provider = interface_backend(mode, backend)
    if provider == ROSETTA:
        if source is not None or partner is not None or side != "both" or distance_min != 0:
            raise ValueError("Legacy Rosetta interface does not support group or distance_min overrides")
        return evaluator.local_sites(
            "legacy_interface", interface_distance=interface_distance, mode=mode,
            buried_sasa_cutoff=buried_sasa_cutoff, sasa_cutoff=sasa_cutoff,
            sasa_sidechain_only=sasa_sidechain_only,
        )
    if side not in {"source", "partner", "both"}:
        raise ValueError("interface side must be source, partner, or both")
    if not isfinite(interface_distance) or not 0 <= distance_min <= interface_distance or interface_distance == 0:
        raise ValueError("interface requires 0 <= distance_min <= interface_distance and a positive cutoff")
    if not evaluator.context.structures:
        raise ValueError("interface requires evaluated complex coordinates")
    chains = evaluator.context.observed_chains()
    adjustable_chains = chains if source is not None or partner is not None else [
        entry for entry in chains if entry.polymer_type == "p"
    ]
    left, right = _group(adjustable_chains, source), _group(adjustable_chains, partner)
    analysis = evaluator.context.coordinates
    if provider == BIOTITE:
        if distance_min != 0 or not isfinite(buried_sasa_cutoff) or buried_sasa_cutoff < 0:
            raise ValueError("buried_sasa interface requires a nonnegative area cutoff, not a distance shell")
        if backend is None:
            warnings.warn("interface(mode='buried_sasa') now uses Biotite; set backend='rosetta' for the historical definition", stacklevel=2)
        return analysis.buried_interface(left, right, side=side, cutoff=buried_sasa_cutoff)
    return analysis.interface(left, right, mode=mode, side=side, lower=distance_min, upper=interface_distance)


def ligand_contact(
    evaluator, ligand_targets=None, distance_min=0.0, distance_max=5.0,
    protein_elements=("C", "N", "O", "S", "P"),
    ligand_elements=("C", "N", "O", "S", "P", "F", "Cl", "Br", "I"),
):
    """Compatibility spelling for source-side ligand interface contacts."""
    if not evaluator.context.structures:
        raise ValueError("ligand_contact requires evaluated complex coordinates")
    chains = evaluator.context.observed_chains()
    if not isfinite(distance_max) or not 0 <= distance_min <= distance_max or distance_max == 0:
        raise ValueError("ligand_contact requires a nonnegative distance shell and a positive upper bound")
    targets = () if ligand_targets is None else _tokens(ligand_targets)
    protomers = {chain.protomer for chain in evaluator.context.chains}
    partners = ([chain for chain in chains if chain.sequence is None] if ligand_targets is None else
                _group(chains, [
                    ("protomer:" if target in protomers else "chain:") + target
                    for target in targets
                ]))
    return evaluator.context.coordinates.interface(
        [chain for chain in chains if chain.polymer_type == "p"], partners,
        mode="heavy_atom", side="source", lower=distance_min, upper=distance_max,
        element_filter=(tuple(sorted(protein_elements)), tuple(sorted(ligand_elements))),
    )


def interface_energy(evaluator, *, term, source, partner, min_energy, side="source", backend="tmol"):
    interface_energy_backend(backend)
    if side not in {"source", "partner", "both"} or not isfinite(min_energy):
        raise ValueError("interface_energy requires a valid side and a finite min_energy")
    context = evaluator.context
    left, right = _group(context.chains, source), _group(context.chains, partner)
    if not left or not right:
        raise ValueError("interface_energy requires matching source and partner chains")
    values = context.coordinates.interface_energy(left, right, term=term, side=side)
    if not values:
        raise ValueError("interface_energy requires source/partner chains in the same complex")
    return {site for site, value in values.items() if value > min_energy}


def bfactor(evaluator, lower_bound=0.0, upper_bound=100.0, *, backend="native", sequence_flank=None):
    from astrolabe.selectors.structure import require_bfactor_measurement

    provider = bfactor_backend(backend, sequence_flank)
    for assembly, path in evaluator.context.structures.items():
        require_bfactor_measurement(
            path, evaluation=evaluator.context.evaluation_result, assembly=assembly,
            coordinate_source=evaluator.context._coordinate_source(assembly),
        )
    if provider == ROSETTA:
        return evaluator.local_sites("legacy_bfactor", lower_bound, upper_bound)
    lower_bound = 0.0 if lower_bound is None else lower_bound
    upper_bound = 100.0 if upper_bound is None else upper_bound
    if not isfinite(lower_bound) or not isfinite(upper_bound) or lower_bound > upper_bound:
        raise ValueError("bfactor bounds must be finite and ordered")
    sites = set()
    if not evaluator.context.structures:
        raise ValueError("bfactor requires evaluated complex coordinates")
    for chain in evaluator.context.observed_chains():
        if chain.sequence is None:
            continue
        atoms = evaluator.context.coordinates.atoms(chain)
        representative = "CA" if chain.polymer_type == "p" else "C4'"
        for site, name, value in zip(atoms.sites, atoms.names, atoms.b_factors):
            if name == representative and lower_bound <= value <= upper_bound:
                sites.add(site)
                if sequence_flank == 1:
                    if site.position > 1:
                        sites.add(chain.site(site.position - 1))
                    if site.position < len(chain.sequence):
                        sites.add(chain.site(site.position + 1))
    return sites


def membrane(evaluator, *, region="outer", backend=None, **options):
    """Select the exterior membrane-facing surface or the pore wall."""
    provider = membrane_provider(region, backend)
    if provider == "hole_surface":
        from astrolabe.selectors.hole import hole_surface

        return hole_surface(evaluator, **options)
    if "merge" in options:
        # Keep explicitly requested legacy protomer aggregation chain-only.
        return evaluator.local_sites(provider, **options)

    from astrolabe.selectors.ligand import MembraneOuterSurfacePositionSelector

    return MembraneOuterSurfacePositionSelector(None, **options).occurrence_sites(evaluator.context)


def validate_surface_region(region):
    if region != "solvent":
        raise ValueError("surface() only selects solvent exposure; use membrane() or membrane(region='pore')")


def surface(
    evaluator, *, region="solvent", backend=None, min_sasa=None,
    protomer=None, chain=None, complex=None, **options,
):
    validate_surface_region(region)
    if options:
        raise ValueError(f"Unsupported solvent surface options: {sorted(options)}")
    if surface_backend(backend) == ROSETTA:
        if any(value is not None for value in (min_sasa, protomer, chain, complex)):
            raise ValueError("Legacy Rosetta surface does not support native area/region options")
        return evaluator.local_sites("legacy_surface")
    if min_sasa is None:
        warnings.warn("surface() now uses Biotite isolated-chain SASA >= 20 Å²; set backend='rosetta' for the historical definition", stacklevel=2)
    min_sasa = 20.0 if min_sasa is None else min_sasa
    if not isfinite(min_sasa) or min_sasa < 0:
        raise ValueError("surface requires a nonnegative min_sasa in Å²")
    if not evaluator.context.structures:
        raise ValueError("surface requires evaluated complex coordinates")
    analysis = evaluator.context.coordinates
    return {
        site
        for entry in _chains(evaluator, protomer=protomer, chain=chain, complex=complex)
        if entry.sequence is not None and entry.key not in evaluator.context.unobserved_chains
        for site, value in analysis.sasa((entry,)).items()
        if value >= min_sasa
    }


def buried_unsat(evaluator, *, backend=None, target="polymer", **kwargs):
    buried_unsat_backend(backend)
    if target == "polymer":
        return evaluator.local_sites("legacy_buried_unsat", **kwargs)
    if target == "ligand_neighbors":
        # This legacy mask is not a measurement of the ligand atom's burial.
        return evaluator.local_sites("ligand_unsat", **kwargs)
    raise ValueError("buried_unsat target must be polymer or ligand_neighbors")


def cdr(evaluator, cdr_proto_name, *, scheme=None, loops=(1, 2, 3), backend="anarcii"):
    from astrolabe.selectors.antibody import cdr_positions

    if cdr_backend(backend) == ROSETTA:
        if scheme is not None or tuple(loops) != (1, 2, 3):
            raise ValueError("Legacy Rosetta CDR does not support scheme or loop overrides")
        return evaluator.local_sites("legacy_cdr", cdr_proto_name)
    loops = (loops,) if type(loops) is int else tuple(loops)
    if not loops or not set(loops) <= {1, 2, 3}:
        raise ValueError("cdr loops must be a subset of (1, 2, 3)")
    if not isinstance(scheme, str) or scheme not in {"imgt", "chothia", "kabat", "north"}:
        raise ValueError("cdr requires an explicit CDR scheme (imgt, chothia, kabat, north)")
    chains = _chains(evaluator, protomer=cdr_proto_name)
    if not chains or any(entry.polymer_type != "p" or not entry.sequence for entry in chains):
        raise ValueError("cdr requires an antibody protein sequence with the requested protomer ID")
    return {
        entry.site(pos)
        for entry in chains
        for loop, pos in cdr_positions(entry.sequence.upper(), scheme, backend)
        if loop in loops
    }
