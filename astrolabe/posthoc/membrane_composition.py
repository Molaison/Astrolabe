"""Score retained MembraneMPNN samples and size a whole-window bias update."""

from __future__ import annotations

import json
import math
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

from astrolabe.design.membrane_composition import (
    composition_count_penalty,
    fit_inverse_bias,
    projected_count_range,
    sampling_entropy,
)


# Native LigandMPNN's sampling_probs omit the final X column of log_probs.
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _read_json(path):
    return json.loads(Path(path).read_text())


def _reference_membrane_depths(structure_path, reference_path, *, chain, reference_chain):
    """Fit full chains in the declared residue order and return aligned Cα z."""
    import numpy as np

    from astrolabe.core.repeat_symmetry import (
        apply_transform, kabsch_transform, load_structure, protein_residues,
    )

    current = protein_residues(load_structure(structure_path), chain)
    reference = protein_residues(load_structure(reference_path), reference_chain)
    if len(current) != len(reference) or len(current) < 3:
        raise ValueError("Membrane reference fitting requires full-length corresponding chains.")
    source = np.asarray([residue["CA"].coord for residue in current], dtype=float)
    target = np.asarray([residue["CA"].coord for residue in reference], dtype=float)
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("Membrane reference fitting requires finite coordinates.")
    if any(np.linalg.matrix_rank(coords - coords.mean(axis=0)) < 2 for coords in (source, target)):
        raise ValueError("Membrane reference fitting requires non-collinear Cα coordinates.")
    rotation, translation = kabsch_transform(source, target)
    return apply_transform(source, rotation, translation)[:, 2]


def audit(input_path, stats_path, proposal_path, structure_path, config_path, indices, targets=None,
          *, bias_update="capped", include_replay_inputs=False, surface_only=False, selected_structures=None,
          project_fixed_targets=False, require_presence=()):
    import torch
    import yaml
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.SeqUtils import seq1

    torch.set_num_threads(1)
    if project_fixed_targets and (not surface_only or targets is None):
        raise ValueError("Projecting composition targets requires complete surface windows and a reference.")
    if require_presence and not project_fixed_targets:
        raise ValueError("Presence requirements need composition targets projected onto adjustable sites.")
    native = _read_json(input_path)
    features = native["features"]
    proposal = _read_json(proposal_path)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="TypedStorage is deprecated", category=UserWarning)
        stats = torch.load(stats_path, map_location="cpu", weights_only=True)
    command = native["command"]
    temperature = float(stats["temperature"])
    if (stats["seed"] != proposal["seed"] or stats["seed"] != native["seed"]
            or not math.isfinite(temperature) or temperature <= 0
            or temperature != float(command[command.index("--temperature") + 1])):
        raise ValueError("Proposal, native input and statistics must share their seed and temperature.")

    structure = PDBParser(QUIET=True).get_structure("template", structure_path)
    residues = [res for res in structure[0]["A"] if res.id[0] == " " and "CA" in res]
    residue_ids = [f"A{res.id[1]}{res.id[2].strip()}" for res in residues]
    parent = "".join(seq1(res.resname) for res in residues)
    samples = sorted(proposal["proposals"], key=lambda item: item["index"])
    if [item["index"] for item in samples] != list(range(1, len(samples) + 1)):
        raise ValueError("Statistics require the complete proposal manifest in native sample order.")
    sequences = ["".join(ALPHABET[index] for index in sequence) for sequence in stats["generated_sequences"].tolist()]
    fixed = set(features["fixed_residues"].split())
    mutable = torch.tensor([residue_id not in fixed for residue_id in residue_ids])
    if (
        len(residue_ids) != len(set(residue_ids)) or not fixed <= set(residue_ids)
        or parent != native["before_sequence"] or parent != proposal["before_sequences"]["A"]
        or parent != "".join(ALPHABET[index] for index in stats["native_sequence"].tolist())
        or sequences != [item["sequences"]["A"] for item in samples]
        or not torch.equal(mutable, (stats["mask"] * stats["chain_mask"]).bool())
        or int(mutable.sum()) != native["mutable_count"]
    ):
        raise ValueError("Template, mutable positions or generated sequences differ across inputs.")

    full_bias = torch.zeros((len(residues), len(ALPHABET)), dtype=torch.float64)
    for residue_id, bias in features["bias_AA_per_residue"].items():
        site = residue_ids.index(residue_id)
        if not mutable[site]:
            raise ValueError(f"Bias is present at fixed position {residue_id}.")
        for amino_acid, value in bias.items():
            full_bias[site, ALPHABET.index(amino_acid)] = value
    logits = stats["log_probs"][..., :len(ALPHABET)].double()
    sampling = stats["sampling_probs"].double()
    if not torch.isfinite(logits[:, mutable]).all() or not torch.isfinite(sampling[:, mutable]).all():
        raise ValueError("Mutable positions contain non-finite statistics.")
    rebuilt = ((logits + full_bias) / temperature).softmax(-1)
    if not torch.allclose(rebuilt[:, mutable], sampling[:, mutable], atol=2e-6, rtol=2e-5):
        raise ValueError("Native statistics do not match the retained additive bias and temperature.")

    config = yaml.safe_load(Path(config_path).read_text())
    membrane, = [
        term["reference_membrane_bias"]
        for term in config["mutator"]["mutator_terms"].values()
        if term.get("reference_membrane_bias")
    ]
    membrane_rules = membrane["rules"]
    rules = {rule.get("id", rule["amino_acids"]): rule for rule in membrane_rules}
    if len(rules) != len(membrane_rules) or any(rule["amino_acids"] not in tuple(ALPHABET) for rule in rules.values()):
        raise ValueError("Composition feedback requires unique IDs and one amino acid per window.")
    window_ids = sorted(rules)
    columns = {key: ALPHABET.index(rule["amino_acids"]) for key, rule in rules.items()}
    retained_profiles = features.get("_reference_membrane_bias_profiles")
    if retained_profiles is not None and set(retained_profiles) != set(rules):
        raise ValueError("Retained bias profiles and configured window IDs differ.")
    if retained_profiles is None and len(set(columns.values())) != len(rules):
        raise ValueError("Multiple windows for one amino acid require retained per-window profiles.")
    masks = {}
    profiles = {}
    reconstructed_bias = torch.zeros_like(full_bias)
    for key in window_ids:
        rule = rules[key]
        weight = float(rule["weight"])
        if retained_profiles is not None:
            profile = retained_profiles[key]
        else:
            aa = rule["amino_acids"]
            profile = {site: 1.0 for site, bias in features["bias_AA_per_residue"].items() if aa in bias}
            if rule.get("quadratic_taper"):
                if weight == 0:
                    raise ValueError(f"Cannot recover a legacy tapered profile with zero bias for {key}.")
                profile = {site: features["bias_AA_per_residue"][site][aa] / weight for site in profile}
        if not set(profile) <= set(residue_ids) - fixed:
            raise ValueError(f"Bias profile {key} includes unknown or fixed sites.")
        mask = masks[key] = torch.tensor([site in profile for site in residue_ids])
        scales = profiles[key] = torch.tensor([profile[site] for site in residue_ids if site in profile],
                                               dtype=full_bias.dtype)
        if not torch.isfinite(scales).all() or ((scales < 0) | (scales > 1 + 1e-12)).any():
            raise ValueError(f"Invalid retained bias profile scale for {key}.")
        reconstructed_bias[mask, columns[key]] += weight * scales
    if not torch.allclose(reconstructed_bias, full_bias, atol=1e-12, rtol=1e-12):
        raise ValueError("Retained bias profiles and configured weights disagree with the native input.")
    composition_masks = masks
    if surface_only:
        from astrolabe.selectors.surface import protein_chain_surface

        expected = "protein_surface(core_cutoff=4.0, surface_cutoff=2.0, use_sc_neighbors=True)"
        if membrane["surface_selector"] != expected or any(
            not rule.get("surface_only", True) for rule in membrane_rules
        ):
            raise ValueError(f"Surface composition requires the same {expected} as the OPM reference.")
        def surface_geometry(path, model):
            surface = torch.as_tensor(protein_chain_surface(
                model, "A", core_cutoff=4.0, surface_cutoff=2.0, use_sc_neighbors=True,
            ))
            depths = torch.as_tensor(_reference_membrane_depths(
                path, membrane["reference_path"], chain="A", reference_chain=membrane.get("reference_chain", "A"),
            ))
            if surface.shape != mutable.shape or depths.shape != mutable.shape:
                raise ValueError(f"Cannot map surface and membrane depths to native sequence positions in {path}.")
            return surface, depths

        def surface_windows(surface, depths):
            windows = {}
            for key, rule in rules.items():
                depth = depths.abs() if rule.get("absolute") else depths
                lower, upper = rule["min_depth"], rule["max_depth"]
                window = (lower < depth) & (depth <= upper) if rule.get("left_open") else (
                    (lower <= depth) & (depth < upper)
                )
                windows[key] = surface & window
            return windows

        surface, depths = surface_geometry(structure_path, structure[0])
        composition_masks = surface_windows(surface, depths)
        for key in rules:
            if not composition_masks[key].any() or not torch.equal(composition_masks[key] & mutable, masks[key]):
                raise ValueError(f"Surface composition and retained bias positions disagree for {key}.")
    interface = set(features["transmembrane_interface"].split())
    interface_mask = mutable & torch.tensor([site in interface for site in residue_ids])
    selected = [index - 1 for index in indices]
    if len(selected) < 2 or any(index < 0 or index >= len(samples) for index in selected):
        raise ValueError("At least two valid selected proposal indices are required.")
    if len({sequences[index] for index in selected}) != len(selected):
        raise ValueError("The selected cohort must contain different sequences.")
    generated = stats["generated_sequences"].long()
    if surface_only and not torch.equal(generated[:, ~mutable], stats["native_sequence"][~mutable].expand(
        len(samples), -1,
    )):
        raise ValueError("Retained samples changed fixed residues.")

    def summarize(batch, mask, amino_acid=None):
        probabilities = sampling[batch][:, mask]
        if probabilities.numel() == 0:
            raise ValueError("A reporting window has no mutable positions.")
        choices = generated[batch][:, mask]
        sampled_prob = probabilities.gather(-1, choices.unsqueeze(-1)).squeeze(-1)
        model_log_prob = logits[batch][:, mask].log_softmax(-1)
        sampled_model_lp = model_log_prob.gather(-1, choices.unsqueeze(-1)).squeeze(-1)
        result = {
            "positions_per_sequence": int(mask.sum()),
            "observations": choices.numel(),
            **sampling_entropy(probabilities),
            "sampling_sequence_perplexity": math.exp(float(-sampled_prob.clamp_min(1e-300).log().mean())),
            "unbiased_model_sequence_perplexity": math.exp(float(-sampled_model_lp.mean())),
        }
        if amino_acid is not None:
            aa = ALPHABET.index(amino_acid)
            result["observed_count"] = int((choices == aa).sum())
            result["soft_fraction"] = float(probabilities[..., aa].mean())
        return result

    all_samples = list(range(len(samples)))
    results = {
        "native_input": str(input_path),
        "stats": str(stats_path),
        "proposal": str(proposal_path),
        "config": str(config_path),
        "temperature": temperature,
        "seed": native["seed"],
        "selected_indices": indices,
        "all_mutable": {label: summarize(batch, mutable) for label, batch in
                        (("all", all_samples), ("selected", selected))},
        "interface": {label: {aa: summarize(batch, interface_mask, aa) for aa in "WY"}
                      for label, batch in (("all", all_samples), ("selected", selected))},
        "windows": {},
    }
    if include_replay_inputs:
        replay_mask = torch.stack(list(masks.values())).any(dim=0)
        replay_sites = torch.where(replay_mask)[0].tolist()
        site_offsets = {site: index for index, site in enumerate(replay_sites)}
        results["selected_replay_inputs"] = {
            "biased_scaled_logits": ((logits[selected][:, replay_mask] + full_bias[replay_mask])
                                     / temperature).tolist(),
            "window_profiles": {
                key: {
                    "aa_column": columns[key],
                    "sites": [site_offsets[site] for site in torch.where(mask)[0].tolist()],
                    "scales": profiles[key].tolist(),
                }
                for key, mask in masks.items()
            },
        }
    amplitude_cap = temperature * math.log(2.0)
    for window_id, mask in masks.items():
        column = columns[window_id]
        aa = rules[window_id]["amino_acids"]
        if surface_only and not mask.any():
            results["windows"][window_id] = {
                "amino_acid": aa, "bias_weight": float(rules[window_id]["weight"]),
            }
            continue
        rows = {label: summarize(batch, mask, aa) for label, batch in
                (("all", all_samples), ("selected", selected))}
        rows["amino_acid"] = aa
        rows["bias_weight"] = float(rules[window_id]["weight"])
        shifted_logits = (logits + full_bias) / temperature
        for direction, key in ((-1, "minus"), (1, "plus")):
            shifted = shifted_logits[:, mask].clone()
            shifted[..., column] += direction * amplitude_cap * profiles[window_id] / temperature
            rows[f"soft_all_{key}_trust_step"] = float(shifted.softmax(-1)[..., column].mean())
        results["windows"][window_id] = rows

    def window_fraction(key, probabilities):
        """Combine design probabilities with the known identities of fixed sites."""
        if not surface_only:
            return probabilities[..., columns[key]].mean()
        mask = composition_masks[key]
        return (probabilities[..., columns[key]].sum(-1).mean() + fixed_counts[key]) / int(mask.sum())

    fixed_counts = {
        key: int((generated[0, mask & ~mutable] == columns[key]).sum())
        for key, mask in composition_masks.items()
    }
    if surface_only:
        results["position_scope"] = "surface"
        results["mutable_outside_surface"] = [
            residue_id for residue_id, outside in zip(residue_ids, mutable & ~surface) if outside
        ]
        results["surface_windows"] = {}
        for key, mask in composition_masks.items():
            aa = columns[key]
            row = {}
            for side, side_mask in (
                ("both", mask), ("cytoplasmic", mask & (depths >= 0)), ("extracellular", mask & (depths < 0)),
            ):
                if not side_mask.any():
                    continue
                changeable = side_mask & mutable
                fixed_count = int((generated[0, side_mask & ~mutable] == aa).sum())
                row[side] = {
                    "positions_per_sequence": int(side_mask.sum()),
                    "mutable_positions_per_sequence": int(changeable.sum()),
                    "fixed_aa_count_per_sequence": fixed_count,
                    "selected_count": int((generated[selected][:, side_mask] == aa).sum()),
                    "selected_expected_count": float(
                        sampling[selected][:, changeable, aa].sum()
                    ) + len(selected) * fixed_count,
                    "selected_aa_sites": [
                        [site for site, present in zip(residue_ids, side_mask & (generated[index] == aa)) if present]
                        for index in selected
                    ],
                }
            results["surface_windows"][key] = row

    if selected_structures:
        if not surface_only or len(selected_structures) != len(selected):
            raise ValueError("Structure diagnostics require surface scoring and one structure per selected index.")
        results["selected_structure_surface"] = []
        for index, path in zip(selected, selected_structures):
            parser = MMCIFParser(QUIET=True) if path.suffix.lower() in (".cif", ".mmcif") else PDBParser(QUIET=True)
            model = parser.get_structure("prediction", path)[0]
            sites = [res for res in model["A"] if res.id[0] == " " and "CA" in res]
            ids = [f"A{res.id[1]}{res.id[2].strip()}" for res in sites]
            if ids != residue_ids or "".join(seq1(res.resname) for res in sites) != sequences[index]:
                raise ValueError(f"Structure {path} does not match selected proposal {index + 1}.")
            exposed, z = surface_geometry(path, model)
            windows = surface_windows(exposed, z)
            rows = {}
            diagnostics = [(key, mask, columns[key]) for key, mask in windows.items()]
            diagnostics.append(("R_near_membrane", exposed & (z.abs() < 24), ALPHABET.index("R")))
            diagnostics.append(("R_all_surface", exposed, ALPHABET.index("R")))
            for key, mask, column in diagnostics:
                present = generated[index] == column
                rows[key] = {
                    side: {
                        "positions": int((mask & direction).sum()),
                        "aa_sites": [site for site, hit in zip(ids, mask & direction & present) if hit],
                    }
                    for side, direction in (("cytoplasmic", z >= 0), ("extracellular", z < 0))
                    if (mask & direction).any()
                }
            results["selected_structure_surface"].append({
                "index": index + 1, "structure": str(path), "windows": rows,
            })

    if targets is not None:
        from scipy.optimize import least_squares

        fractions = targets["fractions"]
        if set(fractions) != set(window_ids) or any(
            isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value <= 1
            for value in fractions.values()
        ):
            raise ValueError("Target fractions must specify a fraction in [0, 1] for every bias rule.")
        if not set(require_presence) <= set(window_ids):
            raise ValueError("Presence requirements must identify configured bias windows.")
        totals = {key: len(selected) * int(mask.sum()) for key, mask in composition_masks.items()}
        counts = {
            key: int((generated[selected][:, mask] == columns[key]).sum())
            for key, mask in composition_masks.items()
        }
        observed = {key: counts[key] / totals[key] for key in window_ids}
        tolerance_fraction = float(targets.get("tolerance_fraction", 0.05))
        if not math.isfinite(tolerance_fraction) or not 0 < tolerance_fraction <= 1:
            raise ValueError("The composition tolerance must be a fraction in (0, 1].")
        target_counts = {key: math.floor(fractions[key] * totals[key] + 0.5) for key in window_ids}
        count_tolerance = {key: max(1, math.floor(tolerance_fraction * totals[key])) for key in window_ids}
        tolerance = {key: count_tolerance[key] / totals[key] for key in window_ids}
        nominal_counts = target_counts.copy()
        attainable_counts = {}
        allowed_counts = {}
        fixed_limited_windows = []
        soft_targets = dict(fractions)
        for key in window_ids:
            total = totals[key]
            minimum = int(key in require_presence)
            center = max(minimum, nominal_counts[key])
            lower = max(minimum, nominal_counts[key] - count_tolerance[key])
            upper = min(total, max(center, nominal_counts[key] + count_tolerance[key]))
            fixed = len(selected) * fixed_counts[key]
            adjustable = len(selected) * int(masks[key].sum())
            attainable_counts[key] = (fixed, fixed + adjustable)
            if project_fixed_targets:
                _, target_counts[key], (lower, upper), soft_targets[key], limited = projected_count_range(
                    fractions[key], total, fixed, adjustable, minimum, count_tolerance[key],
                )
                if limited:
                    fixed_limited_windows.append(key)
            allowed_counts[key] = (lower, upper)

        errors = {key: fractions[key] - observed[key] for key in window_ids}
        count_errors = {key: target_counts[key] - counts[key] for key in window_ids}
        worst = max(abs(count_errors[key]) / count_tolerance[key] for key in window_ids)
        active = [key for key in window_ids if abs(count_errors[key]) > count_tolerance[key]]
        unreachable = []
        if project_fixed_targets:
            active = [key for key in window_ids if not allowed_counts[key][0] <= counts[key] <= allowed_counts[key][1]]
            errors = {key: count_errors[key] / totals[key] for key in window_ids}
            worst = max(composition_count_penalty(counts[key], target_counts[key], allowed_counts[key])
                        for key in window_ids)
        elif surface_only:
            for key in active:
                fixed_min = len(selected) * fixed_counts[key]
                fixed_max = fixed_min + len(selected) * int(masks[key].sum())
                if fixed_min > target_counts[key] + count_tolerance[key] or (
                    fixed_max < target_counts[key] - count_tolerance[key]
                ):
                    unreachable.append(key)
            active = [key for key in active if key not in unreachable]
        # Apply one shared amplitude shift per window. The softmax still
        # handles competition between amino acids on overlapping positions.
        response_cohort = "selected" if bias_update == "inverse" else "all"
        response_batch = selected if response_cohort == "selected" else all_samples
        soft_before = {
            key: float(window_fraction(key, sampling[response_batch][:, mask]))
            for key, mask in masks.items()
        }

        def replay(shifts, cohort=response_cohort):
            shifted_bias = full_bias.clone()
            for key, step in shifts.items():
                shifted_bias[masks[key], columns[key]] += step * profiles[key]
            context = logits[selected] if cohort == "selected" else logits
            probabilities = ((context + shifted_bias) / temperature).softmax(-1)
            return {key: float(window_fraction(key, probabilities[:, masks[key]])) for key in window_ids}

        delta = dict.fromkeys(window_ids, 0.0)
        if bias_update == "inverse":
            delta, goal, natural_shifts = fit_inverse_bias(
                (logits[selected] + full_bias) / temperature, temperature, masks, columns,
                profiles, fractions, soft_before, soft_targets, errors, observed, totals,
                tolerance, active, replay, fixed_counts=fixed_counts,
                composition_sizes={key: int(mask.sum()) for key, mask in composition_masks.items()},
                report_natural_shifts=True,
            )
            results["native_probability_inverse"] = {
                "cohort": response_cohort,
                "natural_delta_if_shifted_alone": natural_shifts,
                "projected_all": replay(delta, "all"),
            }
        else:
            goal = {
                key: min(1.0, max(0.0, soft_before[key] + (0.5 * errors[key] if key in active else 0)))
                for key in window_ids
            }

            def residual(steps):
                projected = replay(dict(zip(active, steps * temperature)))
                mismatches = [(projected[key] - goal[key]) / tolerance[key] for key in window_ids]
                return [*mismatches, *(0.1 * steps)]

            if active:
                half_step = math.log(2.0)
                lower = [0.0 if errors[key] > 0 else -half_step for key in active]
                upper = [half_step if errors[key] > 0 else 0.0 for key in active]
                fit = least_squares(
                    residual, x0=[(lo + hi) / 2 for lo, hi in zip(lower, upper)],
                    bounds=(lower, upper), diff_step=1e-4,
                )
                if not fit.success:
                    raise ValueError(f"Bias response fit did not finish: {fit.message}")
                delta.update({key: float(step * temperature) for key, step in zip(active, fit.x)})

        results["composition"] = {
            "reference": str(targets["source"]),
            "observed_fraction": observed,
            "target_fraction": fractions,
            "target_count": target_counts,
            "tolerance_count": count_tolerance,
            "tolerance_fraction": tolerance,
            "score": 100 / (1 + worst),
            "stop_sampling": not active and not unreachable,
            "bias_update": bias_update,
            "soft_response_cohort": response_cohort,
            "soft_response_goal": goal,
            "soft_response_projection": replay(delta),
            "delta_bias_weight": delta,
            "next_bias_weight": {key: results["windows"][key]["bias_weight"] + delta[key] for key in window_ids},
        }
        if surface_only:
            results["composition"]["unreachable_windows"] = unreachable
        if project_fixed_targets:
            results["composition"].update(
                project_fixed_targets=True,
                require_presence=list(require_presence),
                nominal_target_count=nominal_counts,
                attainable_count=attainable_counts,
                allowed_count=allowed_counts,
                fixed_limited_windows=fixed_limited_windows,
                outside_allowed_windows=active,
            )
    return results


def add_arguments(parser):
    parser.add_argument("--native-input", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--proposal", required=True, type=Path)
    parser.add_argument("--structure", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--selected", metavar="INDEX", required=True, type=int, nargs="+")
    parser.add_argument("--targets", type=Path, help="JSON reference source and per-residue fractions.")
    parser.add_argument("--bias-update", choices=("capped", "inverse"), default="capped")
    parser.add_argument("--include-replay-inputs", action="store_true",
                        help="Export selected-site logits and window profiles for offline softmax replay.")
    parser.add_argument("--surface-only", action="store_true",
                        help="Score all exposed template positions in each window, including fixed sites.")
    parser.add_argument("--selected-structures", type=Path, nargs="+",
                        help="Also report surface windows from the selected predictions in --selected order.")
    parser.add_argument("--project-fixed-targets", action="store_true",
                        help="Project reference count ranges onto counts attainable with the fixed residues.")
    parser.add_argument("--require-presence", nargs="+", default=(),
                        help="Require at least one occurrence in each listed cohort window when attainable.")


def run_cli(args):
    with redirect_stdout(sys.stderr):
        report = audit(
            args.native_input, args.stats, args.proposal, args.structure, args.config, args.selected,
            _read_json(args.targets) if args.targets else None, bias_update=args.bias_update,
            include_replay_inputs=args.include_replay_inputs, surface_only=args.surface_only,
            selected_structures=args.selected_structures,
            project_fixed_targets=args.project_fixed_targets, require_presence=args.require_presence,
        )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0
