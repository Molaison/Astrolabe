"""Project native AF3 sample observations without reducing across seeds."""

from collections import Counter
from pathlib import Path

import numpy as np

from astrolabe.evaluators.contract import (
    Axis,
    CoordinateLabel,
    Metric,
    SampleKey,
    SamplePrediction,
    StatePrediction,
)


def _native_token_labels(metadata, atom_labels, *, shifted_token_indices):
    token_chains = metadata.get("token_chain_ids")
    if token_chains is None:
        return None
    if shifted_token_indices:
        # Query index jumps change the native residue index, not the CIF residue ID.
        return tuple(CoordinateLabel(str(chain)) for chain in token_chains)
    token_residues = metadata.get("token_res_ids")
    if token_residues is None or len(token_chains) != len(token_residues):
        return None
    labels = [
        CoordinateLabel(str(chain), int(residue))
        for chain, residue in zip(token_chains, token_residues, strict=True)
    ]
    native_atoms = metadata.get("astrolabe_single_atom_tokens", ())
    if not native_atoms:
        return tuple(labels)

    observed_atoms = set(atom_labels)
    counts = Counter(labels)
    verified = {}
    for index, chain, residue, atom_name, nonpolymer in native_atoms:
        residue_label = CoordinateLabel(chain, residue)
        atom_label = CoordinateLabel(chain, residue, atom_name)
        if (0 <= index < len(labels) and labels[index] == residue_label
                and atom_label in observed_atoms and (nonpolymer or counts[residue_label] > 1)):
            verified[index] = atom_label
    atom_counts = Counter(verified.values())
    verified = {index: label for index, label in verified.items() if atom_counts[label] == 1}
    verified_counts = Counter(labels[index] for index in verified)
    for index, atom_label in verified.items():
        residue_label = labels[index]
        if verified_counts[residue_label] == counts[residue_label]:
            labels[index] = atom_label
    return tuple(labels)


def _sample_metrics(result, *, shifted_token_indices):
    metadata = result.metadata
    structure = result.predicted_structure
    atom_labels = tuple(
        CoordinateLabel(str(chain), int(residue), str(atom))
        for chain, residue, atom in zip(
            structure.chain_id, structure.res_id, structure.atom_name, strict=True
        )
    )
    atom_plddt = structure.atom_b_factor
    metrics = [Metric("atom_plddt", atom_plddt, "percent", (Axis("atom", atom_labels),))]
    # Mean of atoms explicitly mapped to the same native structure residue.
    # Keep the structure order; never use token IDs for this reduction.
    per_residue = {}
    for atom, confidence in zip(atom_labels, atom_plddt, strict=True):
        label = (atom.chain_id, atom.residue_index)
        per_residue.setdefault(label, []).append(confidence)
    if per_residue:
        metrics.append(Metric(
            "residue_plddt",
            np.asarray([np.mean(values) for values in per_residue.values()]),
            "percent",
            (Axis("residue", tuple(CoordinateLabel(*label) for label in per_residue)),),
        ))
    token_labels = _native_token_labels(metadata, atom_labels, shifted_token_indices=shifted_token_indices)
    # Native chain metrics iterate sorted numeric asym IDs. Extraction maps
    # asym ID n to structure.chains[n-1], not to sorted chain ID strings.
    token_chains = metadata.get("token_chain_ids")
    chain_labels = None
    if token_chains is not None and set(token_chains) == set(structure.chains):
        chain_labels = tuple(CoordinateLabel(str(chain)) for chain in structure.chains)

    for name, unit in (
        ("ptm", "fraction"),
        ("iptm", "fraction"),
        ("ranking_score", "score"),
        ("fraction_disordered", "fraction"),
        ("has_clash", "boolean"),
        ("predicted_distance_error", "angstrom"),
        ("ptm_iptm_average", "fraction"),
        ("ranking_confidence", "score"),
        ("ranking_confidence_pae", "score"),
    ):
        if name in metadata:
            metrics.append(Metric(name, metadata[name], unit))
    for name, unit in (
        ("full_pae", "angstrom"),
        ("full_pde", "angstrom"),
        ("contact_probs", "fraction"),
    ):
        if name in result.numerical_data:
            values = result.numerical_data[name]
            metrics.append(_axis_metric(name, values, unit, "token", token_labels, rank=2))
    reference_frames = metadata.get("astrolabe_reference_frame_mask")
    if (
        reference_frames is not None
        and token_labels is not None
        and not shifted_token_indices
        and len(token_labels) == len(set(token_labels))
    ):
        frame_values = np.asarray(reference_frames)
        token_count = len(token_labels)
        if (
            frame_values.dtype == np.bool_
            and frame_values.shape == (token_count,)
            and np.shape(result.numerical_data.get("full_pae")) == (token_count, token_count)
        ):
            metrics.append(
                Metric("reference_frame_mask", frame_values, "boolean", (Axis("token", token_labels),))
            )
    for name, unit, rank in (
        ("chain_pair_iptm", "fraction", 2),
        ("chain_pair_pae_min", "angstrom", 2),
        ("chain_pair_pde_mean", "angstrom", 2),
        ("chain_pair_pde_min", "angstrom", 2),
        ("iptm_ichain", "fraction", 1),
        ("iptm_xchain", "fraction", 1),
        ("pae_ichain", "angstrom", 1),
        ("pae_xchain", "angstrom", 1),
        ("intra_chain_single_pde", "angstrom", 1),
        ("cross_chain_single_pde", "angstrom", 1),
    ):
        if name in metadata:
            metrics.append(_axis_metric(name, metadata[name], unit, "chain", chain_labels, rank))
    return tuple(metrics)


def _axis_metric(name, values, unit, kind, labels, rank):
    axes = tuple(
        Axis(kind, labels if labels is not None and len(labels) == size else None)
        for size in np.shape(values)
    )
    if len(axes) != rank:
        raise ValueError(f"AF3 {name}: expected rank {rank}, got {len(axes)}")
    return Metric(name, values, unit, axes)


def af3_state_prediction(
    state, results, selected, paths, *, shifted_token_indices=False, coordinate_root=None,
):
    samples = []
    selected_key = None
    for seed_result in results:
        seed = int(seed_result.seed)
        for sample_index, result in enumerate(seed_result.inference_results):
            key = SampleKey(f"sample-{sample_index}", seed=seed)
            if (seed, sample_index) == selected:
                selected_key = key
            path: Path | None = paths.get((seed, sample_index))
            if coordinate_root is not None:
                # Loss owns this scratch directory. Only coordinates are written
                # here; the existing archive policy still controls PAE and CIFs.
                path = coordinate_root / f"seed-{seed}_sample-{sample_index}.cif"
                contents = result.predicted_structure.to_mmcif()
                try:
                    with path.open("x", encoding="utf-8") as handle:
                        handle.write(contents)
                except FileExistsError:
                    # A reentered publication may reuse the same immutable
                    # sample, but must never overwrite coordinates referenced
                    # by an earlier score snapshot or native observation.
                    if path.read_text(encoding="utf-8") != contents:
                        raise ValueError(
                            f"AF3 sample coordinates conflict with an existing publication: {path}"
                        ) from None
            samples.append(SamplePrediction(
                key,
                structure=path if path is not None and path.is_file() else None,
                metrics=_sample_metrics(result, shifted_token_indices=shifted_token_indices),
            ))
    return StatePrediction(state, tuple(samples), selected=selected_key)
