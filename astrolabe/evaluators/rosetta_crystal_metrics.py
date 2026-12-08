"""Scalar publication contract for Rosetta crystal reference states."""

from collections.abc import Mapping

from astrolabe.evaluators.evaluation_metric_reference import EvaluatorMetricReference
from astrolabe.evaluators.evidence import ScopedScalar


DEFAULT_REPLICATES = 3
REPLICATE_UNITS = {
    "protein_ca_rmsd": "angstrom",
    "ligand_heavy_rmsd": "angstrom",
    "ligand_heavy_atoms": "count",
    "total_score": "REU",
    "interaction_energy": "REU",
}
SELECTED_UNITS = {
    "interface_dg": "REU",
    "interface_dsasa": "angstrom^2",
    "shape_complementarity": "dimensionless",
    "contact_molecular_surface": "angstrom^2",
    "interface_hbonds": "count",
    "buried_unsat_hbonds": "count",
    "packstat": "dimensionless",
}
REPLICATE_REDUCTIONS = {
    "median": ("interaction_energy_median", "median"),
    "std": ("interaction_energy_std", "population_std"),
}
PAIRED_METRICS = ("paired_interaction_dde", "paired_total_de")
# Existing oligomer-level metrics, in their original report order.
STATE_AGGREGATES = {
    "robust_interaction_dde": ("paired_interaction_dde", max, "REU"),
    "robust_total_de": ("paired_total_de", max, "REU"),
    "robust_interface_dg": ("interface_dg", max, "REU"),
    "min_shape_complementarity": ("shape_complementarity", min, "dimensionless"),
    "min_contact_molecular_surface": ("contact_molecular_surface", min, "angstrom^2"),
    "min_interface_hbonds": ("interface_hbonds", min, "count"),
    "max_buried_unsat_hbonds": ("buried_unsat_hbonds", max, "count"),
    "min_packstat": ("packstat", min, "dimensionless"),
    "min_interface_dsasa": ("interface_dsasa", min, "angstrom^2"),
    "max_ligand_heavy_rmsd": ("ligand_heavy_rmsd", max, "angstrom"),
    "max_protein_ca_rmsd": ("protein_ca_rmsd", max, "angstrom"),
    "max_interaction_energy_std": ("interaction_energy_std", max, "REU"),
}


def aggregate_states(state_metrics):
    return {
        name: float(reducer(row[source] for row in state_metrics.values()))
        for name, (source, reducer, _) in STATE_AGGREGATES.items()
    }


def publish_scalars(states, aggregates):
    """Publish only the observations and statistics produced by the invocation."""
    published = [
        ScopedScalar(
            name, aggregates[name], unit, f"{reducer.__name__}_over_reference_states",
            reference_states=tuple(states),
        )
        for name, (_, reducer, unit) in STATE_AGGREGATES.items()
    ]
    for state, result in states.items():
        replicates = result.get("replicates", ())
        if not replicates:
            continue
        selected = result["metrics"]
        for row in replicates:
            replicate, seed = int(row["replicate"]), int(row["seed"])
            chosen = replicate == int(selected["chosen_replicate"])
            denominators = {
                "protein_ca_rmsd": (("ca_pairs", result["protein_ca_pairs"]),),
                "ligand_heavy_rmsd": (("heavy_atom_pairs", int(row["ligand_heavy_atoms"])),),
            }
            published.extend(
                ScopedScalar(name, row[name], unit, "sample", reference_state=state,
                             replicate=replicate, reduction="selected" if chosen else None,
                             seed=seed, denominators=denominators.get(name, ()))
                for name, unit in REPLICATE_UNITS.items()
            )
            if chosen:
                published.extend(
                    ScopedScalar(name, selected[name], unit, "chosen_by_interaction_energy_rank",
                                 reference_state=state, replicate=replicate, reduction="selected", seed=seed)
                    for name, unit in SELECTED_UNITS.items()
                )
        candidate_basis = (("candidate_replicates", len(replicates)),)
        published.extend(
            ScopedScalar("interaction_energy", selected[source], "REU", statistic,
                         reference_state=state, reduction=reduction, denominators=candidate_basis)
            for reduction, (source, statistic) in REPLICATE_REDUCTIONS.items()
        )
        paired_basis = (*candidate_basis, ("reference_replicates", result["reference_replicates"]))
        published.extend(
            ScopedScalar(name, selected[name], "REU", "difference_of_medians",
                         reference_state=state, denominators=paired_basis)
            for name in PAIRED_METRICS
        )
    return tuple(published)


def reference_error(reference: EvaluatorMetricReference, options: Mapping) -> str | None:
    """Check static scope against the metrics and states this provider declares."""
    name = reference.metric
    state, replicate, reduction = reference.scope
    if name in STATE_AGGREGATES:
        return None if reference.scope == (None, None, None) else "assembly statistic takes no qualifiers"
    if name == "per_residue_interface_dg":
        return "per_residue_interface_dg has a residue axis and cannot be used as a scalar"
    if name not in REPLICATE_UNITS and name not in SELECTED_UNITS and name not in PAIRED_METRICS:
        return "unsupported Rosetta scalar metric"
    if state is None:
        return "reference_state is required"
    states = options.get("states")
    if isinstance(states, dict) and state not in {str(key) for key in states}:
        return f"unknown reference state {state!r}"
    if replicate is not None:
        if name in PAIRED_METRICS:
            return "paired statistic spans candidate and reference replicates"
        try:
            count = int(options.get("replicates", DEFAULT_REPLICATES))
        except (TypeError, ValueError, OverflowError):
            return None  # The effective count may not be available during preview.
        if replicate >= count:
            return f"replicate {replicate} is outside the configured count {count}"
        return None
    if name in PAIRED_METRICS and reduction is None:
        return None
    if name not in PAIRED_METRICS and reduction == "selected":
        return None
    if name == "interaction_energy" and reduction in REPLICATE_REDUCTIONS:
        return None
    return "specify a supported replicate or reduction for this metric"
