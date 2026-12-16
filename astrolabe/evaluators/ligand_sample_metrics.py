"""The original RF3 four-term ligand objective, bound to native sample axes.

Formula and valid-sample reduction originate in 911290ce. Native axes use the
current SamplePrediction contract; missing observations never become zero.
"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from astrolabe.evaluators.contract import Metric
from astrolabe.runtime.runtime_support import atomic_text_writer
from astrolabe.losses.confidence import _ipsae_directional
from astrolabe.losses.interaction import (
    _alignment_chain_pairs, _kabsch_transform,
    _protein_alignment_arrays_from_structure_file, _structure_model_from_file,
)


DEFINITION = "rf3_ligand_four_term_911290ce"
_NON_DEFAULT_DEFINITION_PREFIX = f"{DEFINITION}:covalent_bond_distance_range="
WEIGHTED_METRIC = "ligand_sample_weighted_score"
VALID_METRIC = "ligand_sample_valid"
GEOMETRY_PASS_METRIC = "ligand_sample_geometry_pass"
DEFAULT_COVALENT_BOND_DISTANCE_RANGE = (1.5, 2.5)


def covalent_bond_distance_range(config):
    """Validated inclusive [min, max] angstrom bounds for declared covalent bonds."""
    raw = config.get("covalent_bond_distance_range")
    if raw is None:
        return DEFAULT_COVALENT_BOND_DISTANCE_RANGE
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(
            "RF3 sample_scoring.covalent_bond_distance_range must be a [min, max] pair of positive finite numbers"
        )
    bounds = []
    for bound in raw:
        if isinstance(bound, bool) or not isinstance(bound, (int, float)):
            raise ValueError(
                "RF3 sample_scoring.covalent_bond_distance_range bounds must be positive finite numbers"
            )
        try:
            value = float(bound)
        except OverflowError as exc:
            raise ValueError(
                "RF3 sample_scoring.covalent_bond_distance_range bounds must be positive finite numbers"
            ) from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                "RF3 sample_scoring.covalent_bond_distance_range bounds must be positive finite numbers"
            )
        bounds.append(value)
    low, high = bounds
    if low >= high:
        raise ValueError("RF3 sample_scoring.covalent_bond_distance_range requires min < max")
    return (low, high)


def metric_definition(bond_range=DEFAULT_COVALENT_BOND_DISTANCE_RANGE):
    """Canonical definition string; preserves DEFINITION for the historical default."""
    low, high = covalent_bond_distance_range({"covalent_bond_distance_range": list(bond_range)})
    if (low, high) == DEFAULT_COVALENT_BOND_DISTANCE_RANGE:
        return DEFINITION
    return f"{_NON_DEFAULT_DEFINITION_PREFIX}[{low!r},{high!r}]"


def is_valid_metric_definition(definition):
    """Return True iff definition matches the default or canonical non-default bond policy."""
    if definition == DEFINITION:
        return True
    if not isinstance(definition, str) or not definition.startswith(_NON_DEFAULT_DEFINITION_PREFIX):
        return False
    raw = definition[len(_NON_DEFAULT_DEFINITION_PREFIX):]
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return False
        bond_range = covalent_bond_distance_range({"covalent_bond_distance_range": parsed})
    except (json.JSONDecodeError, ValueError):
        return False
    return bond_range != DEFAULT_COVALENT_BOND_DISTANCE_RANGE and definition == metric_definition(bond_range)


def measure_covalent_bond_distances(model, bonded_atom_pairs, *, out=None):
    """Measure finite Euclidean distances for declared covalent bond pairs."""
    distances = [] if out is None else out
    for first, second in bonded_atom_pairs:
        endpoints = []
        for chain, pos, atom in (first, second):
            if chain not in model:
                raise ValueError(
                    f"Missing covalent bond endpoint chain {chain!r} (residue {pos}, atom {atom!r})"
                )
            matching_residues = [res for res in model[chain] if res.id[1] == pos]
            if not matching_residues:
                raise ValueError(
                    f"Missing covalent bond endpoint residue {chain}:{pos} (atom {atom!r})"
                )
            atom_obj = next((res[atom] for res in matching_residues if atom in res), None)
            if atom_obj is None:
                raise ValueError(
                    f"Missing covalent bond endpoint atom {chain}:{pos}:{atom}"
                )
            endpoints.append(atom_obj)
        distance = float(np.linalg.norm(endpoints[0].coord - endpoints[1].coord))
        if not np.isfinite(distance):
            raise ValueError(
                f"Predicted covalent bond distance for {first}--{second} is not finite"
            )
        distances.append(distance)
    return distances


def validate_covalent_bond_distances(distances, bond_range):
    """Check that every measured covalent bond distance falls within inclusive bounds."""
    bond_min, bond_max = bond_range
    for distance in distances:
        if not bond_min <= distance <= bond_max:
            raise ValueError(
                f"Predicted covalent bond distance {distance:.3f} angstrom "
                f"is outside {bond_min:g}-{bond_max:g} angstrom"
            )


def geometry_thresholds(config):
    """Validated per-sample geometry limits; each value is the maximum allowed."""
    raw = config.get("geometry_thresholds")
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError("RF3 sample_scoring.geometry_thresholds must be a nonempty mapping")
    limits = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError("RF3 sample_scoring.geometry_thresholds needs metric names")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"RF3 sample_scoring.geometry_thresholds.{name} must be a positive finite number")
        limits[name] = float(value)
    return limits


def geometry_metric_unit(name):
    if name == "pocket_contact_retention":
        return "fraction"
    if name.endswith("_rmsd"):
        return "angstrom"
    return None


def _metric(sample, name, rank, unit):
    rows = [metric for metric in sample.metrics if metric.name == name]
    if len(rows) != 1 or len(rows[0].axes) != rank or rows[0].unit != unit:
        raise ValueError(f"{sample.key}: requires one native {name} with {rank} mapped axes and unit {unit}")
    return rows[0]


_SAMPLE_ID_RE = re.compile(r"seed-([0-9]+)_sample-([0-9]+)")


def scoring_target_identity(config):
    """Canonical fingerprint of the reference target, chains, mappings, and regions."""
    ref_path = Path(config["reference_structure_path"]).expanduser().resolve(strict=True)
    regions = {
        str(label): [int(pos) for pos in positions]
        for label, positions in sorted((config.get("reference_regions") or {}).items())
    }
    mappings = [
        {str(k): str(v) for k, v in sorted(mapping.items())}
        for mapping in config["atom_mappings"]
    ]
    ligand_ccd = config.get("ligand_ccd")
    normalized_ccd = str(ligand_ccd).strip().lstrip("+") if ligand_ccd is not None else None
    assemblies = config.get("assemblies")
    if assemblies is None:
        normalized_assemblies = None
    elif isinstance(assemblies, str):
        normalized_assemblies = [assemblies.strip()]
    else:
        normalized_assemblies = sorted({str(item).strip() for item in assemblies})
    return {
        "protein_chain": str(config.get("protein_chain", "A")),
        "ligand_chain": str(config.get("ligand_chain", "B")),
        "reference_protein_chain": str(config.get("reference_protein_chain", "A")),
        "reference_ligand_chain": str(config.get("reference_ligand_chain", "B")),
        "ligand_ccd": normalized_ccd,
        "assemblies": normalized_assemblies,
        "covalent_bond_distance_range": list(covalent_bond_distance_range(config)),
        "reference_structure_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        "atom_mappings": mappings,
        "reference_regions": regions,
    }


def ligand_sample_geometry_metrics(structure_path, *, config):
    """Compute reference-aligned backbone and ligand pose RMSDs for one sample structure."""
    protein = str(config.get("protein_chain", "A"))
    ligand = str(config.get("ligand_chain", "B"))
    reference_protein = str(config.get("reference_protein_chain", "A"))
    reference_ligand = str(config.get("reference_ligand_chain", "B"))
    reference_model = _structure_model_from_file(config["reference_structure_path"])
    current_model = _structure_model_from_file(structure_path)
    fitted, reference = _protein_alignment_arrays_from_structure_file(
        reference_model=reference_model, current_model=current_model,
        chain_pairs=_alignment_chain_pairs(reference_protein, protein),
        min_ca_atoms=20, allow_length_mismatch=False,
    )
    for coords in (fitted, reference):
        if not np.isfinite(coords).all() or np.linalg.matrix_rank(coords - coords.mean(axis=0)) < 2:
            raise ValueError("Ligand pose RMSD requires a finite, non-collinear C-alpha fit")
    rotation, translation = _kabsch_transform(fitted, reference)
    deviations = fitted @ rotation + translation - reference
    backbone_rmsd = float(np.sqrt(np.mean(np.sum(deviations**2, axis=1))))

    def heavy_atoms(model, chain):
        result = {}
        for atom in model[chain].get_atoms():
            element = str(atom.element).strip().upper()
            if element in {"H", "D"}:
                continue
            if atom.name in result:
                raise ValueError(f"Ligand {chain} repeats heavy atom {atom.name}")
            result[atom.name] = (element, atom.coord)
        if not result:
            raise ValueError(f"Ligand {chain} has no heavy atoms")
        return result

    current_atoms = heavy_atoms(current_model, ligand)
    reference_atoms = heavy_atoms(reference_model, reference_ligand)
    rmsds = []
    for mapping in config["atom_mappings"]:
        if (set(mapping) != set(current_atoms) or set(mapping.values()) != set(reference_atoms)
                or len(mapping) != len(reference_atoms)):
            raise ValueError("Ligand heavy-atom mapping must cover both complete structures")
        if any(current_atoms[name][0] != reference_atoms[target][0] for name, target in mapping.items()):
            raise ValueError("Ligand heavy-atom mapping changes elements")
        current = np.asarray([current_atoms[name][1] for name in mapping], dtype=float)
        target = np.asarray([reference_atoms[name][1] for name in mapping.values()], dtype=float)
        if not np.isfinite(current).all() or not np.isfinite(target).all():
            raise ValueError("Ligand heavy-atom mapping contains non-finite coordinates")
        delta = current @ rotation + translation - target
        rmsds.append(float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))))
    if not rmsds:
        raise ValueError("Ligand pose RMSD requires an explicit equivalent atom mapping")
    ligand_rmsd = min(rmsds)
    scores = {
        "ligand_pose_rmsd": ligand_rmsd,
        "protein_backbone_rmsd": backbone_rmsd,
    }
    for label, positions in (config.get("reference_regions") or {}).items():
        indices = np.asarray(positions, dtype=int) - 1
        if not indices.size or indices.min() < 0 or indices.max() >= len(deviations):
            raise ValueError(f"Invalid reference region {label!r}")
        region_key = f"{label}_backbone_rmsd"
        region_rmsd = float(np.sqrt(np.mean(np.sum(deviations[indices]**2, axis=1))))
        if region_key not in scores:
            scores[region_key] = region_rmsd

    def contact_positions(model, protein_chain, ligand_chain):
        ligand_coords = np.asarray([atom.coord for atom in model[ligand_chain].get_atoms()
                                    if atom.element not in {"H", "D"}])
        return {residue.id[1] for residue in model[protein_chain] if residue.id[0] == " "
                if any(np.min(np.linalg.norm(ligand_coords - atom.coord, axis=1)) <= 8.
                       for atom in residue if atom.element not in {"H", "D"})}

    reference_contacts = contact_positions(reference_model, reference_protein, reference_ligand)
    current_contacts = contact_positions(current_model, protein, ligand)
    if reference_contacts:
        scores["pocket_contact_retention"] = len(reference_contacts & current_contacts) / len(reference_contacts)
    return scores


def ligand_sample_metrics(sample, *, config):
    """Score one actual sample without changing the historical objective."""
    protein = str(config.get("protein_chain", "A"))
    ligand = str(config.get("ligand_chain", "B"))
    plddt = _metric(sample, "atom_plddt", 1, "fraction")
    pae = _metric(sample, "pae", 2, "angstrom")
    frames = _metric(sample, "reference_frame_mask", 1, "boolean")
    atom_labels = plddt.axes[0].labels
    token_labels = pae.axes[0].labels
    if (not atom_labels or not token_labels or pae.axes[1] != pae.axes[0]
            or frames.axes[0] != pae.axes[0]):
        raise ValueError("RF3 ligand scoring needs matching native atom/token identities and frame axes")
    atom_values = np.asarray(plddt.values, dtype=float)
    matrix = np.asarray(pae.values, dtype=float)
    frame_mask = np.asarray(frames.values)
    if (atom_values.shape != (len(atom_labels),) or not np.isfinite(atom_values).all()
            or np.any((atom_values < 0) | (atom_values > 1))
            or matrix.shape != (len(token_labels), len(token_labels)) or not np.isfinite(matrix).all()
            or frame_mask.dtype.kind != "b" or frame_mask.shape != (len(token_labels),)):
        raise ValueError("RF3 ligand scoring requires finite native confidence with valid units and shapes")
    ligand_indices = [i for i, label in enumerate(atom_labels) if label.chain_id == ligand]
    a = np.asarray([i for i, label in enumerate(token_labels) if label.chain_id == protein], dtype=int)
    b = np.asarray([i for i, label in enumerate(token_labels) if label.chain_id == ligand], dtype=int)
    a_rows, b_rows = a[frame_mask[a]], b[frame_mask[b]]
    if not ligand_indices or not a_rows.size or not b_rows.size:
        raise ValueError("Each selected RF3 chain needs native tokens and a valid alignment frame")
    interface = min(
        _ipsae_directional(matrix, chain_a_idx=a_rows, chain_b_idx=b, pae_cutoff=10.),
        _ipsae_directional(matrix, chain_a_idx=b_rows, chain_b_idx=a, pae_cutoff=10.),
    )
    geometry = ligand_sample_geometry_metrics(sample.structure, config=config)
    ligand_rmsd = geometry["ligand_pose_rmsd"]
    backbone_rmsd = geometry["protein_backbone_rmsd"]
    ligand_plddt = float((100. * atom_values[ligand_indices]).mean())
    weighted = (ligand_plddt / 100 + interface
                + 1 / (1 + (ligand_rmsd / 5) ** 2)
                + 1 / (1 + (backbone_rmsd / 2) ** 2)) / 4
    limits = geometry_thresholds(config)
    if limits:
        failed = []
        for name, limit in sorted(limits.items()):
            if name not in geometry:
                raise ValueError(
                    f"RF3 sample_scoring.geometry_thresholds names an unmeasured geometry metric {name!r}"
                )
            if float(geometry[name]) > limit:
                failed.append(f"{name}={float(geometry[name]):.3f}>{limit:g}")
        geometry[GEOMETRY_PASS_METRIC] = not failed
    scores = {
        "ligand_plddt": ligand_plddt,
        "ligand_ipsae_min": interface,
        **geometry,
        "weighted_score": weighted,
    }
    return scores


def score_metrics(values, *, valid, definition=DEFINITION):
    result = [Metric(VALID_METRIC, bool(valid), "boolean", definition=definition)]
    for name, value in values.items():
        unit = geometry_metric_unit(name)
        if unit is None:
            continue
        result.append(Metric(name, float(value), unit, definition=definition))
    if GEOMETRY_PASS_METRIC in values:
        result.append(Metric(GEOMETRY_PASS_METRIC, bool(values[GEOMETRY_PASS_METRIC]), "boolean",
                             definition=definition))
    if valid:
        result.append(Metric(WEIGHTED_METRIC, values["weighted_score"], "fraction", definition=definition))
    return tuple(result)


def _validate_sample_identities(samples, *, sample_count, expected_seed):
    if len(samples) != sample_count:
        raise ValueError(f"RF3 ligand scoring expected {sample_count} native samples, got {len(samples)}")
    seen_pairs = set()
    seeds = set()
    indices = set()
    for sample in samples:
        match = _SAMPLE_ID_RE.fullmatch(sample.key.native_id)
        if match is None:
            raise ValueError(
                f"RF3 ligand scoring requires canonical seed-N_sample-I identity, got {sample.key!r}"
            )
        seed, index = int(match[1]), int(match[2])
        if sample.key.seed != seed or sample.key.native_id != f"seed-{seed}_sample-{index}":
            raise ValueError(
                f"RF3 ligand scoring requires canonical seed-N_sample-I identity, got {sample.key!r}"
            )
        if (seed, index) in seen_pairs:
            raise ValueError(f"RF3 ligand scoring received duplicate native sample {sample.key.native_id!r}")
        seen_pairs.add((seed, index))
        seeds.add(seed)
        indices.add(index)
    if len(seeds) != 1:
        raise ValueError(f"RF3 ligand scoring expected one executed seed, got {sorted(seeds)}")
    observed_seed = next(iter(seeds))
    if expected_seed is not None and observed_seed != int(expected_seed):
        raise ValueError(
            f"RF3 ligand scoring expected seed {int(expected_seed)}, got {observed_seed}"
        )
    if indices != set(range(sample_count)):
        raise ValueError(
            f"RF3 ligand scoring expected sample indices 0..{sample_count - 1}, got {sorted(indices)}"
        )


def score_prediction(prediction, summaries, fold, config, directory, *, expected_seed=None):
    """Keep every native sample in the receipt; average only qualified samples."""
    raw_count = config.get("sample_count")
    if raw_count is None:
        raw_count = 5
    if isinstance(raw_count, (bool, float)) or int(raw_count) < 1:
        raise ValueError("RF3 sample_scoring.sample_count must be a positive integer")
    sample_count = int(raw_count)
    bond_range = covalent_bond_distance_range(config)
    bond_min, bond_max = bond_range
    definition = metric_definition(bond_range)
    target_seed = (
        int(expected_seed)
        if expected_seed is not None
        else (int(fold.rng_seeds[0]) if getattr(fold, "rng_seeds", None) else None)
    )
    _validate_sample_identities(prediction.samples, sample_count=sample_count, expected_seed=target_seed)
    samples, records = [], []
    for sample in prediction.samples:
        record = {"sample_id": sample.key.native_id, "valid": False, "metrics": {},
                  "structure_path": str(sample.structure.resolve()) if sample.structure is not None else None}
        try:
            if sample.structure is None:
                raise ValueError("native_sample_artifact_missing")
            record["metrics"] = ligand_sample_metrics(sample, config=config)
            if summaries[sample.key].get("has_clash") is not False:
                raise ValueError("clash_present_or_unreported")
            if fold.bonded_atom_pairs:
                model = _structure_model_from_file(sample.structure)
                bond_distances = []
                try:
                    measure_covalent_bond_distances(model, fold.bonded_atom_pairs, out=bond_distances)
                finally:
                    if bond_distances:
                        record["covalent_bond_distances"] = bond_distances
                validate_covalent_bond_distances(bond_distances, bond_range)
            record["valid"] = True
        except (OSError, ValueError, KeyError, TypeError) as error:
            record["reason"] = f"{type(error).__name__}: {error}"
        records.append(record)
        samples.append(replace(
            sample,
            metrics=sample.metrics + score_metrics(record["metrics"], valid=record["valid"], definition=definition),
        ))
    receipt = {
        "oligo": prediction.state,
        "protein_sequences": {chain.id: chain.sequence for chain in fold.protein_chains},
        "samples": records,
        "definition": definition,
        "covalent_bond_distance_range": [bond_min, bond_max],
        "scoring_target": scoring_target_identity(config),
    }
    path = directory / "ligand_sample_scores.json"
    with atomic_text_writer(path) as stream:
        stream.write(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
    if not any(record["valid"] for record in records):
        raise ValueError(f"RF3 ligand scoring has no valid native sample; see {path}")
    return replace(prediction, samples=tuple(samples))
