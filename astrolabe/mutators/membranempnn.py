"""Guided intact proposals using native per-residue-label MembraneMPNN."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.core.repeat_symmetry import load_structure, protein_residues
from astrolabe.design.membrane_composition import (
    assign_layer_counts,
    composition_count_penalty,
    fit_layer_bias,
    project_layer_counts,
    projected_count_range,
    sampling_entropy,
)
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.mutators.capabilities import PROTEIN_ONLY, MutatorCapabilities
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.utils import prepare_exclude_sites
from astrolabe.selectors.membrane import reference_membrane_depths
from astrolabe.utils.mmcif_ids import int_id_to_str_id


REFERENCE_COHORT_SIZE = 2
LAYER_TOLERANCE_RESIDUES = 1
LAYER_GUIDE_PROBABILITY = 0.975
# Family-weighted OPM reference for the same surface selector and depth windows.
# Signed coordinates increase from the extracellular side toward the cytoplasm.
# ID, residue, signed depth bounds (Å), initial logit bias, natural frequency.
WINDOWS = (
    ("W", "W", 9, 15, 0.90, 0.052079335990496696),
    ("W_outer", "W", -15, -9, 0.90, 0.04710713773684729),
    ("Y", "Y", 11, 17, 0.70, 0.04232311697973783),
    ("Y_outer", "Y", -17, -11, 0.70, 0.060336406635296255),
    ("R", "R", 15, 22, 0.20, 0.12418913605818611),
    ("K", "K", 17, 24, 0.15, 0.12089467560654132),
    ("D", "D", 17, 23, -0.05, 0.03772928103381744),
    ("E", "E", 17, 23, -0.05, 0.05147858084591356),
    ("R_outer", "R", -22, -15, -0.20, 0.0389768005367632),
    ("K_outer", "K", -24, -17, -0.15, 0.06244337246258449),
)


class MembraneMPNNMutator(LigandMPNNMutator):
    name = "MembraneMPNN"
    declared_covalent_projection = "protein_backbone_locked_endpoints"
    requires_exclusive_mutation = True
    capabilities = MutatorCapabilities(supported_types=PROTEIN_ONLY, needs_structure=True)
    sampling_probability_atol = 2e-6

    def __init__(
        self, sequence_model_runner, *, membrane_reference, membrane_reference_chain="A",
        membrane_rounds=12, position_selector=None,
    ):
        super().__init__(
            sequence_model_runner, position_selector=position_selector,
            fallback_to_all_mutable_if_selector_empty=False,
        )
        self.membrane_reference = Path(membrane_reference).expanduser().resolve(strict=True)
        self.membrane_reference_chain = membrane_reference_chain
        self.membrane_rounds = membrane_rounds
        self.layer_reference = json.loads(
            Path(__file__).with_name("membrane_surface_reference.json").read_text()
        )

    def prepare_mutation_input(self, protomers, evaluation_scores, runtime_config):
        from Bio.SeqUtils import seq1
        from astrolabe.selectors.surface import protein_chain_surface

        self.last_mutation_telemetry = {"rounds": [], "composition_mode": "guided"}
        runtime = runtime_config if runtime_config is not None else {}
        active = self.structure_input_assemblies(evaluation_scores, runtime)
        if len(active) != 1:
            raise ValueError("MembraneMPNN requires exactly one active backbone assembly.")
        assembly = active[0]
        scores = evaluation_scores.filter_by_oligomer(active)
        proteins = [
            (int_id_to_str_id(index), name)
            for index, name in enumerate(assembly, 1)
            if global_config.design_state.protomers[name].type == ProtomerTypes.PROTEIN
        ]
        if len(proteins) != 1 or proteins[0][1] not in protomers:
            raise ValueError("MembraneMPNN requires one designable protein chain.")
        chain, name = proteins[0]
        protein = protomers[name]
        parent = str(protein.sequence)
        source = scores.complex_paths.get(assembly)
        if not source:
            raise ValueError(f"MembraneMPNN requires a parent coordinate for {assembly!r}.")
        source = str(source)
        model = load_structure(source)
        residues = protein_residues(model, chain)
        ids = self._pdb_residue_ids_by_chain(source)[chain]
        if (len(ids) != protein.length or len(set(ids)) != len(ids)
                or ''.join(seq1(residue.resname) for residue in residues) != parent):
            raise ValueError("MembraneMPNN parent sequence does not bind the coordinate residues.")
        surface = protein_chain_surface(
            model, chain, core_cutoff=4.0, surface_cutoff=2.0, use_sc_neighbors=True,
        )
        depths = reference_membrane_depths(
            source, self.membrane_reference, chain=chain, reference_chain=self.membrane_reference_chain,
        )
        if surface.shape != (protein.length,) or depths.shape != surface.shape:
            raise ValueError("MembraneMPNN cannot map surface and depth to parent positions.")

        selector_runtime = {**runtime, "proposal_selector_protomers": global_config.design_state.protomers}
        if runtime.get("record_mutator_selector_scores"):
            selector_runtime["mutator_selector_score_contexts"] = runtime.setdefault(
                "mutator_selector_score_contexts", [],
            )
        excluded = prepare_exclude_sites(
            self.position_selector, scores, {name: protein}, runtime_config=selector_runtime,
            mutator_alias=self.alias, fallback_to_all_mutable_if_selector_empty=False,
        )
        depth_magnitude = np.abs(depths)
        designable = surface & (depth_magnitude < 24)
        protected = set(excluded[name]) | set(protein.ptm_dict)
        protected.update(runtime.get("proposal_protected_positions", {}).get(name, ()))
        designable[np.asarray(sorted(protected), dtype=int)] = False
        from astrolabe.structure_chemistry import declared_endpoint_positions

        endpoints = declared_endpoint_positions(scores, assembly, chain)
        if any(designable[index] for index in endpoints):
            raise ValueError("Guided protein projection requires every declared covalent endpoint to be locked")
        if endpoints:
            self.last_mutation_telemetry["declared_topology"] = {
                "projection": self.declared_covalent_projection,
                "model_consumes_bond_graph": False,
                "locked_protein_positions": [index + 1 for index in sorted(endpoints)],
                "sources": [source.chemistry.summary() for source in scores.artifacts.sources
                            if source.chemistry is not None],
            }
        mutable = np.flatnonzero(designable)
        budget = self.n_mutations(maximum=len(mutable))
        self.last_mutation_telemetry.update(
            designable_sites=len(mutable), stage_allocation=budget,
            mutable_residues=[ids[index] for index in mutable],
            membrane_reference=str(self.membrane_reference),
            membrane_reference_chain=self.membrane_reference_chain,
            reference_cohort_size=REFERENCE_COHORT_SIZE,
        )
        if not len(mutable) or budget < len(mutable):
            raise ProposalInfeasible(
                "membrane_composition_budget_insufficient",
                f"MembraneMPNN requires a nonempty design mask and a stage allocation covering it; "
                f"{len(mutable)} designable sites, allocation {budget}.",
            )
        uses = Counter(
            id(global_config.design_state.segments[component])
            for protomer in global_config.design_state.protomers.values() for component in protomer.components
        )
        if any(designable[list(indices)].any() for indices in protein.tied_positions if len(indices) > 1):
            raise ValueError("MembraneMPNN does not edit tied positions.")
        for component, region in zip(protein.components, protein.components_slices, strict=True):
            if uses[id(global_config.design_state.segments[component])] > 1 and designable[region].any():
                raise ValueError("MembraneMPNN does not edit shared Segment positions.")
        if "proposal_site_exclusions" in runtime:
            runtime["proposal_site_exclusions"][name] = np.flatnonzero(~designable).tolist()

        def sites(mask):
            return [ids[index] for index in np.flatnonzero(mask)]

        buried = sites(surface & (depth_magnitude < 9))
        interface = sites(surface & (9 <= depth_magnitude) & (depth_magnitude < 17))
        if not buried or not interface:
            raise ProposalInfeasible(
                "membrane_composition_empty_label",
                "Both native membrane labels need at least one surface position.",
            )
        bias = {}
        windows = {}
        for key, aa, low, high, weight, _ in WINDOWS:
            depth_mask = (low < depths) & (depths <= high) if high < 0 else (low <= depths) & (depths < high)
            window = surface & depth_mask
            windows[key] = sites(window)
            for index in np.flatnonzero(window & designable):
                scale = ((high - depths[index]) / (high - low)) ** 2 if aa in "DE" else 1.0
                row = bias.setdefault(ids[index], {})
                row[aa] = float(row.get(aa, 0.0) + weight * scale)
        for layer in self.layer_reference["layers"]:
            depth = depth_magnitude if layer["absolute"] else depths
            low, high = layer["min_depth"], layer["max_depth"]
            layer_mask = (low < depth) & (depth <= high) if layer["left_open"] else (low <= depth) & (depth < high)
            windows[f"surface_{layer['name']}"] = sites(surface & layer_mask)
            # The archive includes a zero A entry in all layer positions.
            for index in np.flatnonzero(surface & layer_mask & designable):
                bias.setdefault(ids[index], {}).setdefault("A", 0.0)
        self.last_mutation_telemetry.update(
            transmembrane_buried=buried, transmembrane_interface=interface,
        )
        return {
            "pdb_path": source, "chains_to_design": chain,
            "fixed_residues": " ".join(sites(~designable)), "redesigned_residues": "",
            "symmetry_residues": "", "symmetry_weights": "",
            "transmembrane_buried": " ".join(buried), "transmembrane_interface": " ".join(interface),
            "bias_AA_per_residue": bias, "proposal_all_samples": True,
            "_binding": (name, parent, ids, budget), "_windows": windows,
            "_covalent_endpoints": tuple(sorted(endpoints)),
        }

    def compute_mutation_continuation(self, mutation_input_features, *, _cooperative=True):
        inputs = dict(mutation_input_features)
        endpoints = inputs.pop("_covalent_endpoints", ())
        binding = inputs.pop("_binding")
        _, parent, ids, _ = binding
        fixed_sites = set(inputs["fixed_residues"].split())
        mutable = torch.tensor([site not in fixed_sites for site in ids])
        if endpoints and mutable[list(endpoints)].any():
            raise ValueError("Prepared guided request unlocked a declared covalent endpoint")
        parent_indices = torch.tensor([self.aa_order.index(aa) for aa in parent])
        surface_sites = inputs.pop("_windows")
        window_sites = {key: surface_sites[key] for key, *_ in WINDOWS}
        masks = {key: torch.tensor([site in window_sites[key] for site in ids]) for key in window_sites}
        empty = [key for key, mask in masks.items() if not mask.any()]
        if empty:
            self.last_mutation_telemetry["empty_windows"] = empty
            raise ProposalInfeasible(
                "membrane_composition_empty_window",
                f"Composition windows have no surface positions: {', '.join(empty)}.",
            )

        columns = {key: self.aa_order.index(aa) for key, aa, *_ in WINDOWS}
        sizes = {key: int(mask.sum()) for key, mask in masks.items()}
        fixed = {key: int((parent_indices[mask & ~mutable] == columns[key]).sum())
                 for key, mask in masks.items()}
        bias_masks = {key: mask & mutable for key, mask in masks.items()}
        fractions = {key: fraction for key, *_, fraction in WINDOWS}
        bounds = {}
        targets = {}
        window_report = {}
        for key, aa, *_ in WINDOWS:
            size = sizes[key]
            cohort = REFERENCE_COHORT_SIZE
            total = cohort * size
            tolerance = max(1, math.floor(0.05 * total))
            adjustable = int(bias_masks[key].sum())
            nominal, _, cohort_bounds, _, limited = projected_count_range(
                fractions[key], total, cohort * fixed[key], cohort * adjustable, int(aa in "WY"), tolerance,
            )
            # Preserve the accepted cohort's fraction range on the per-sequence
            # count grid. If the interval falls between attainable integer
            # counts, use the nearest count, rounding a tie upwards.
            lower = math.ceil(cohort_bounds[0] / cohort)
            upper = math.floor(cohort_bounds[1] / cohort)
            upper = max(lower, upper)
            single_nominal = math.floor(fractions[key] * size + 0.5)
            targets[key] = min(upper, max(lower, single_nominal))
            bounds[key] = (lower, upper)
            window_report[key] = {
                "positions": window_sites[key], "fixed_aa_count": fixed[key],
                "mutable_positions": adjustable, "natural_fraction": fractions[key],
                "nominal_target_count": single_nominal, "target_count": targets[key],
                "reference_cohort_nominal_count": nominal,
                "reference_cohort_allowed_count": cohort_bounds,
                "allowed_count": bounds[key], "fixed_limited": limited,
            }
        self.last_mutation_telemetry["windows"] = window_report
        layers = self.layer_reference["layers"]
        layer_sites = {layer["name"]: surface_sites[f"surface_{layer['name']}"] for layer in layers}
        self.last_mutation_telemetry["empty_layers"] = [name for name, sites in layer_sites.items() if not sites]
        layers = [layer for layer in layers if layer_sites[layer["name"]]]
        layer_masks = torch.tensor([[site in layer_sites[layer["name"]] for site in ids] for layer in layers])
        if not layers or not torch.all(layer_masks.sum(0)[mutable] == 1):
            raise ValueError("Each design site must belong to exactly one natural membrane layer.")
        alphabet_size = len(self.aa_order)
        eye = np.eye(alphabet_size)
        layer_features = (layer_masks[:, None, mutable, None].numpy() * eye[None, :, None, :])
        window_features = np.stack([
            bias_masks[key][mutable].numpy()[:, None] * eye[columns[key]] for key in masks
        ])
        features = np.concatenate((layer_features.reshape(-1, int(mutable.sum()), alphabet_size), window_features))
        basis = features.reshape(len(features), -1)
        layer_shape = (len(layers), alphabet_size)
        layer_size = layer_masks.sum(1).numpy()
        layer_width = layer_masks[:, mutable].sum(1).numpy()
        layer_fixed = layer_masks[:, ~mutable].numpy().astype(int) @ eye[parent_indices[~mutable].numpy()].astype(int)
        fixed_counts = np.r_[layer_fixed.ravel(), list(fixed.values())]
        natural = np.array([[layer["fractions"][aa] for aa in self.aa_order] for layer in layers])
        if not np.allclose(natural.sum(1), 1) or np.any(natural < 0) or not np.isfinite(natural).all():
            raise ValueError("Natural membrane layer frequencies must be valid multinomial distributions.")
        natural_counts = layer_size[:, None] * natural
        n_layer_counts = natural.size
        window_bounds = np.array(list(bounds.values()))
        window_mutable_bounds = window_bounds - fixed_counts[n_layer_counts:, None]
        self.last_mutation_telemetry["layer_reference"] = {
            key: self.layer_reference[key] for key in ("source", "representative_families")
        }
        design_sites = [site for site, designable in zip(ids, mutable, strict=True) if designable]
        initial_bias = np.asarray([
            [inputs["bias_AA_per_residue"].get(site, {}).get(aa, 0.0) for aa in self.aa_order]
            for site in design_sites
        ])
        guidance = np.zeros_like(initial_bias)

        def layer_rows(array):
            return {layer["name"]: dict(zip(self.aa_order, row.tolist(), strict=True))
                    for layer, row in zip(layers, array, strict=True)}

        for number in range(1, self.membrane_rounds + 1):
            output = yield from self._design_continuation(inputs, _cooperative)
            stats = output
            generated = torch.as_tensor(stats["generated_sequences"], dtype=torch.long)
            probabilities = torch.as_tensor(stats["sampling_probs"], dtype=torch.float64)
            native = torch.as_tensor(stats["native_sequence"], dtype=torch.long)
            native_mutable = torch.as_tensor(stats["mask"]).bool() & torch.as_tensor(stats["chain_mask"]).bool()
            temperature = float(stats["temperature"])
            if (not math.isfinite(temperature) or temperature <= 0
                    or generated.ndim != 2 or generated.shape != (stats["native_sample_count"], len(ids))
                    or generated.shape[0] == 0
                    or list(stats["native_residue_ids"]) != ids or not torch.equal(native, parent_indices)
                    or not torch.equal(mutable, native_mutable)
                    or not torch.equal(generated[:, ~mutable], native[~mutable].expand(len(generated), -1))
                    or ((generated < 0) | (generated >= len(self.aa_order))).any()):
                raise ValueError(f"{self.name} sampling output disagrees with the parent or design mask.")
            logits = torch.as_tensor(stats["log_probs"], dtype=torch.float64)[..., :alphabet_size]
            bias = torch.as_tensor(stats["effective_bias"], dtype=torch.float64)[:, :alphabet_size]
            context = (logits + bias) / temperature
            if not torch.allclose(context[:, mutable].softmax(-1), probabilities[:, mutable],
                                  atol=self.sampling_probability_atol, rtol=2e-5):
                raise ValueError(f"{self.name} sampling probabilities disagree with its logits and bias.")
            if number == 1:
                # The native runner encodes global and per-position omissions
                # by subtracting 1e8 from the additive logits.
                allowed = (bias[mutable] > -1e7).numpy()
                projected = project_layer_counts(
                    features, allowed, natural_counts - layer_fixed, layer_size, window_mutable_bounds,
                )
                if projected is None:
                    raise ProposalInfeasible(
                        "membrane_composition_incompatible",
                        "The fixed residues and allowed amino acids cannot meet the joint window constraints.",
                    )
                projected_layer = (projected[:n_layer_counts] + fixed_counts[:n_layer_counts]).reshape(layer_shape)
                projected_tv = np.abs(projected_layer - natural_counts).sum(1) / (2 * layer_size)
                tv_limit = np.minimum(1, projected_tv + LAYER_TOLERANCE_RESIDUES / layer_size)
                self.last_mutation_telemetry["layers"] = {
                    layer["name"]: {
                        "positions": layer_sites[layer["name"]], "mutable_positions": int(layer_width[i]),
                        "natural_fraction": layer["fractions"], "reference_coverage": layer["coverage"],
                        "fixed_count": dict(zip(self.aa_order, layer_fixed[i].tolist(), strict=True)),
                        "projected_count": dict(zip(self.aa_order, projected_layer[i].tolist(), strict=True)),
                        "projected_tv": float(projected_tv[i]), "allowed_tv": float(tv_limit[i]),
                    }
                    for i, layer in enumerate(layers)
                }
                self.last_mutation_telemetry["projected_window_count"] = dict(zip(
                    masks, (projected[n_layer_counts:] + fixed_counts[n_layer_counts:]).tolist(), strict=True,
                ))

            draws = eye[generated[:, mutable].numpy()].reshape(len(generated), -1) @ basis.T + fixed_counts
            layer_counts = draws[:, :n_layer_counts].astype(int).reshape(-1, *layer_shape)
            window_counts = draws[:, n_layer_counts:].astype(int)
            layer_tv = np.abs(layer_counts - natural_counts).sum(2) / (2 * layer_size)
            layer_pass = layer_tv <= tv_limit + 1e-12
            window_pass = (window_counts >= window_bounds[:, 0]) & (window_counts <= window_bounds[:, 1])
            window_excess = np.maximum(window_bounds[:, 0] - window_counts, window_counts - window_bounds[:, 1])
            layer_excess = ((layer_tv - tv_limit) * layer_size).round(10)
            excess = np.maximum(0, np.concatenate((layer_excess, window_excess), axis=1))
            index = min(range(len(generated)), key=lambda i: (excess[i].max(), excess[i].sum(), layer_tv[i].mean()))
            count = dict(zip(masks, window_counts[index].tolist(), strict=True))
            outside = [key for key, passed in zip(masks, window_pass[index], strict=True) if not passed]
            outside_layers = [layer["name"] for layer, passed in zip(layers, layer_pass[index], strict=True) if not passed]
            score = 100 / (1 + max(composition_count_penalty(count[key], targets[key], bounds[key]) for key in masks))
            chosen_probs = probabilities[index:index + 1]

            def fractions_for(batch):
                return {
                    key: (float(batch[:, mask, columns[key]].sum(-1).mean()) + fixed[key]) / sizes[key]
                    for key, mask in bias_masks.items()
                }

            raw_probability = probabilities[:, mutable].numpy()
            expected = basis @ raw_probability.mean(axis=0).ravel() + fixed_counts
            entry = {
                "round": number, "selected_sample": index + 1, "samples": len(generated),
                "seed": int(stats["seed"]), "temperature": temperature,
                "composition_score": score, "outside_allowed_windows": outside,
                "outside_allowed_layers": outside_layers,
                "joint_passing_samples": int((layer_pass.all(axis=1) & window_pass.all(axis=1)).sum()),
                "count": count,
                "expected_fraction": fractions_for(chosen_probs),
                "batch_expected_fraction": fractions_for(probabilities),
                "batch_mean_count": dict(zip(masks, window_counts.mean(0).tolist(), strict=True)),
                "batch_pass_fraction": dict(zip(masks, window_pass.mean(0).tolist(), strict=True)),
                "layer_count": layer_rows(layer_counts[index]),
                "layer_batch_mean_count": layer_rows(layer_counts.mean(0)),
                "layer_batch_expected_count": layer_rows(expected[:n_layer_counts].reshape(layer_shape)),
                "layer_tv": dict(zip((layer["name"] for layer in layers), layer_tv[index].tolist(), strict=True)),
                "layer_pass_fraction": dict(zip(
                    (layer["name"] for layer in layers), layer_pass.mean(0).tolist(), strict=True,
                )),
                "all_mutable": sampling_entropy(probabilities[:, mutable]),
                "selected_mutable": sampling_entropy(chosen_probs[:, mutable]),
                "layer_sampling": {
                    layer["name"]: sampling_entropy(chosen_probs[:, mask & mutable])
                    for layer, mask in zip(layers, layer_masks, strict=True) if (mask & mutable).any()
                },
                "window_sampling": {
                    key: sampling_entropy(chosen_probs[:, mask])
                    for key, mask in bias_masks.items() if mask.any()
                },
            }
            self.last_mutation_telemetry["rounds"].append(entry)
            logging.info(
                "%s round %d score %.2f entropy %.3f nats perplexity %.3f, out-of-range windows %s, layers %s",
                self.name, number, score, entry["all_mutable"]["entropy_mean_nats"],
                entry["all_mutable"]["predictive_perplexity"], outside, outside_layers,
            )
            logging.debug("%s sampling statistics %s", self.name, entry)
            if not outside and not outside_layers:
                sample = generated[index].tolist()
                sequence = "".join(self.aa_order[aa] for aa in sample)
                entropy = -torch.special.xlogy(chosen_probs[0], chosen_probs[0]).sum(-1)
                confidence = chosen_probs[0].gather(-1, generated[index, :, None]).squeeze(-1)
                return binding, sequence, entropy.tolist(), confidence.tolist()
            if number == self.membrane_rounds:
                break

            # Counts determine the guide jointly. The model chooses where the
            # target residues fit, and retains a finite probability for alternatives.
            base_context = context[:, mutable].numpy() - guidance / temperature
            if number == 1:
                guide = assign_layer_counts(base_context, features, allowed, projected)
                self.last_mutation_telemetry["guide_probability"] = LAYER_GUIDE_PROBABILITY
                self.last_mutation_telemetry["guide_residues"] = {
                    site: self.aa_order[column] for site, column in zip(design_sites, guide, strict=True)
                }
            guidance, replayed = fit_layer_bias(base_context, guide, temperature, LAYER_GUIDE_PROBABILITY)
            entry["next_guide_bias"] = dict(zip(design_sites, guidance[np.arange(len(guide)), guide].tolist(), strict=True))
            entry["layer_replayed_count"] = layer_rows(
                ((basis @ replayed.ravel())[:n_layer_counts] + fixed_counts[:n_layer_counts]).reshape(layer_shape),
            )
            inputs["bias_AA_per_residue"] = {
                site: dict(zip(self.aa_order, bias_row.tolist(), strict=True))
                for site, bias_row in zip(design_sites, initial_bias + guidance, strict=True)
            }

        raise ProposalInfeasible(
            "membrane_composition_round_limit",
            f"No {self.name} sequence met all membrane layers and composition windows in {self.membrane_rounds} rounds.",
        )

    def prepare_mutation_output(self, output, protomers, _scores, _runtime, *, mutation_manager=None):
        (name, parent, _ids, budget), sequence, entropy, confidence = output
        from astrolabe.structure_chemistry import declared_endpoint_positions, verify_declared_source_consumer

        verify_declared_source_consumer(_scores, self, global_config.design_state.protomers)
        from astrolabe.core.chain_resolution import chain_to_protomer

        for assembly in _scores.names:
            for chain, proto_name in chain_to_protomer(assembly).items():
                if proto_name == name and any(sequence[index] != parent[index]
                        for index in declared_endpoint_positions(_scores, assembly, chain)):
                    raise ValueError("Native guided sample changed a locked declared covalent endpoint")
        protomer = protomers[name]
        if str(protomer.sequence) != parent:
            raise ValueError("MembraneMPNN proposal does not bind the current working sequence.")
        manager = global_config.design_state.segment_manager
        queue = mutation_manager if mutation_manager is not None else manager.sampling_copy(include_pending=True)
        edits = []
        for component, region in zip(protomer.components, protomer.components_slices, strict=True):
            for index in range(region.start, region.stop):
                if parent[index] != sequence[index]:
                    edits.append((component, (
                        index - region.start, parent[index], sequence[index], entropy[index], confidence[index],
                    )))
        if len(edits) > budget:
            raise ValueError("MembraneMPNN sample exceeds the bound stage allocation.")
        queue.add_mutations(edits, budget)
        if "".join(queue.segments[component].mutated_sequence for component in protomer.components) != sequence:
            raise ValueError("Queued Segment edits would split or change the native MembraneMPNN sample.")
        if mutation_manager is None:
            manager.apply_proposal_queue(queue)
        self.last_mutation_telemetry["realized_edits"] = len(edits)
