"""Accepted RFD4 physical interface scores, separate from general losses."""
import math

from astrolabe.losses.base import loss_registry
from astrolabe.selectors.measurement import CoordinateSelection, whole_chain_selector


def _scope_observations(feedback, scopes):
    """Translate physical coordinate labels to the analyzer's native residue references."""
    by_label = {}
    for residue in feedback.residues:
        label = (residue.author_number, residue.insertion_code, residue.residue_name)
        by_label.setdefault((residue.residue.chain, label), []).append(residue.residue)
    groups = []
    for scope, chains in zip(scopes, (feedback.binder_chains, feedback.target_chains), strict=True):
        native_chains = scope.native_chain_labels()
        if not set(native_chains.values()) <= set(chains):
            raise ValueError("Interface Selectors must stay within their binder and target groups")
        selected = {}
        for chain, labels in scope.residue_labels().items():
            for label in labels:
                matches = by_label.get((native_chains[chain, label], label), ())
                if len(matches) != 1:
                    raise ValueError(f"No unique native interface residue for {chain}:{label}")
                selected[matches[0]] = (
                    None if label in scope.residues.get(chain, ()) else
                    {atom.name for atom in scope.atoms[chain]
                     if (atom.residue_number, atom.insertion_code, atom.component) == label}
                )
        groups.append(selected)
    return groups


def _selected_atom(group, atom):
    from astrolabe.mutators.rfd4_types import ResidueRef

    residue = ResidueRef(atom.chain, atom.position)
    return residue in group and (group[residue] is None or atom.atom in group[residue])


def _interface_feedback_scores(
    eval_result, binder_chains, target_chains, metric, *, empty_interface_score=None, left=None, right=None, **options,
):
    from astrolabe.mutators.rfd4_feedback import analyze_interface, analyze_pose_interface

    sources = eval_result.artifacts.structures
    if (left is None) != (right is None):
        raise ValueError("Interface energy requires both left and right Selectors")
    if left is not None and not sources:
        raise ValueError("Interface energy Selectors require published evaluation coordinates")
    if sources:
        # Match next-step feedback's source normalization, including H placement.
        analyzer = analyze_interface
    else:
        from astrolabe.losses.interaction import validate_load_poses

        complex_poses = eval_result.artifacts.poses
        sources = validate_load_poses(getattr(complex_poses, "poses", None), None)
        analyzer = analyze_pose_interface
    scores = {}
    for name, source in sources.items():
        case_options = options.copy()
        scopes = None
        if left is not None:
            if metric == "shape_complementarity":
                for scope in (left, right):
                    whole_chain_selector(scope)
            scopes = tuple(
                CoordinateSelection.from_evaluation(eval_result, name, scope) for scope in (left, right)
            )
            if metric == "short_range_interface_pair_energy":
                groups = []
                for scope in scopes:
                    scope.residue_labels(whole_ligand_residues=True)
                    group = {}
                    for (_, label), chain in scope.native_chain_labels().items():
                        group.setdefault(chain, set()).add(label)
                    groups.append(group)
                case_options["pair_residues"] = groups
        feedback = analyzer(source, binder_chains, target_chains, **case_options)
        value = getattr(feedback, metric)
        if scopes is not None and metric != "short_range_interface_pair_energy":
            selected_left, selected_right = _scope_observations(feedback, scopes)
            if metric == "shape_complementarity":
                if (set(scopes[0].native_chain_labels().values()) != set(feedback.binder_chains)
                        or set(scopes[1].native_chain_labels().values()) != set(feedback.target_chains)):
                    raise ValueError("RFD4 shape complementarity needs both complete native groups")
            elif metric == "interfacial_hbond_count":
                value = sum(
                    (_selected_atom(selected_left, bond.donor) and _selected_atom(selected_right, bond.acceptor))
                    or (_selected_atom(selected_right, bond.donor) and _selected_atom(selected_left, bond.acceptor))
                    for bond in feedback.interfacial_hbonds
                )
            elif metric == "interface_polar_satisfaction":
                selected = selected_left | selected_right
                polar = [atom for atom in feedback.polar_atoms if atom.interface and _selected_atom(selected, atom.atom)]
                value = sum(atom.satisfied for atom in polar) / len(polar) if polar else None
        if value is None:
            if empty_interface_score is None:
                raise ValueError(f"{metric} is undefined for {name!r}: empty interface polar denominator")
            value = float(empty_interface_score)
            if not math.isfinite(value):
                raise ValueError("empty_interface_score must be finite or None for an error")
        scores[name] = value
    return scores


@loss_registry.register(
    name="interface_shape_complementarity",
    required_params=["binder_chains", "target_chains"],
    optional_params=["hbond_energy_cutoff", "interface_distance", "buried_sasa_cutoff", "sasa_probe_radius", "left", "right"],
    description="Rosetta whole-group shape complementarity scalar; measured empty interface is zero",
    supports_oligomer_specific=True,
    result_scope="object",
)
def interface_shape_complementarity(eval_result, binder_chains, target_chains, **options):
    return _interface_feedback_scores(
        eval_result, binder_chains, target_chains, "shape_complementarity", **options,
    )


@loss_registry.register(
    name="interface_hbond_count",
    required_params=["binder_chains", "target_chains"],
    optional_params=["hbond_energy_cutoff", "interface_distance", "buried_sasa_cutoff", "sasa_probe_radius", "left", "right"],
    description="Count qualifying Rosetta HBondSet donor-H/acceptor observations across binder/target groups once each; no per-residue double counting",
    supports_oligomer_specific=True,
    result_scope="object", unit="count",
)
def interface_hbond_count(eval_result, binder_chains, target_chains, **options):
    return _interface_feedback_scores(
        eval_result, binder_chains, target_chains, "interfacial_hbond_count", **options,
    )


@loss_registry.register(
    name="interface_polar_satisfaction",
    required_params=["binder_chains", "target_chains"],
    optional_params=["hbond_energy_cutoff", "interface_distance", "buried_sasa_cutoff", "sasa_probe_radius", "empty_interface_score", "left", "right"],
    description="Interface polar heavy-atom fraction with any actual qualifying HB, including same-chain; not valence-complete saturation; empty denominator maps to configurable objective-only score, default 0",
    supports_oligomer_specific=True,
    result_scope="object", unit="dimensionless",
)
def interface_polar_satisfaction(eval_result, binder_chains, target_chains, empty_interface_score=0.0, **options):
    """Map an undefined raw fraction only for the objective. None requests an error."""
    return _interface_feedback_scores(
        eval_result, binder_chains, target_chains, "interface_polar_satisfaction",
        empty_interface_score=empty_interface_score, **options,
    )


@loss_registry.register(
    name="short_range_interface_pair_energy",
    required_params=["binder_chains", "target_chains"],
    optional_params=["hbond_energy_cutoff", "interface_distance", "buried_sasa_cutoff", "sasa_probe_radius", "left", "right"],
    description="Signed ref2015 crossgroup EnergyGraph pair-energy sum; excludes long-range/nonpair terms; not binding ddG",
    supports_oligomer_specific=True,
    result_scope="object",
)
def short_range_interface_pair_energy(eval_result, binder_chains, target_chains, left=None, right=None, **options):
    return _interface_feedback_scores(
        eval_result, binder_chains, target_chains, "short_range_interface_pair_energy", left=left, right=right, **options,
    )


