"""Separate-state MPNN logits on the same working parent.

This is leave-one-design-site-out scoring, not synchronized autoregressive
generation. Each structure's forward request holds out all physical copies of
the queried Segment/site. Only the proposal consumer samples identities,
after fusion and application of the amino-acid controls.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.design.continuation import complete
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.utils import probabilities_to_numpy, state_conflict_diagnostics_enabled
from astrolabe.utils.mmcif_ids import int_id_to_str_id


@dataclass(frozen=True)
class _Evidence:
    logits: np.ndarray
    bias: np.ndarray
    omit: np.ndarray


def _merge_evidence(weighted_rows):
    weights, rows = zip(*weighted_rows, strict=True)
    return _Evidence(
        np.average([row.logits for row in rows], axis=0, weights=weights),
        np.average([row.bias for row in rows], axis=0, weights=weights),
        np.any([row.omit for row in rows], axis=0),
    )


class LogitMPNNMutator(LigandMPNNMutator):
    multistate = "logits"

    def prepare_mutation_input(self, protomers, evaluation_scores, runtime_config):
        if state_conflict_diagnostics_enabled(runtime_config):
            raise ValueError("State conflict diagnostics need per-state probabilities, not fused MPNN logits.")
        exclusions = {}
        runtime = {**(runtime_config or {}), "proposal_site_exclusions": exclusions}
        # Preserve selector-score reporting to the outer mutation runtime.
        if runtime.get("record_mutator_selector_scores"):
            runtime["mutator_selector_score_contexts"] = runtime_config.setdefault(
                "mutator_selector_score_contexts", [],
            )
        prepared = super().prepare_mutation_input(protomers, evaluation_scores, runtime)

        # Resolve from the live Segment graph here, not from PDB residue names
        # or equality of letters. Protect a site even if only a different
        # protomer alias of the same Segment has a lock or a PTM.
        manager = global_config.design_state.segment_manager
        prototypes = global_config.design_state.protomers
        site_lists = {}
        protected = set()
        for name, proto in prototypes.items():
            if proto.type != ProtomerTypes.PROTEIN:
                continue
            sites = tuple(
                (manager.primary_names[id(manager.segments[component])], offset)
                for component, span in zip(proto.components, proto.components_slices, strict=True)
                for offset in range(span.stop - span.start)
            )
            if len(sites) != proto.length:
                raise ValueError(f"MPNN logits: incompatible Segment layout for {name!r}.")
            site_lists[name] = sites
            protected.update(
                site for i, site in enumerate(sites)
                if not proto.mutable_mask[i] or i in proto.ptm_dict
            )

        if runtime_config is not None and "proposal_site_exclusions" in runtime_config:
            runtime_config["proposal_site_exclusions"].update(exclusions)

        for assembly, features in prepared.items():
            chains = []
            for i, name in enumerate(assembly, start=1):
                if name not in site_lists:
                    continue
                proto = prototypes[name]
                sites = site_lists[name]
                excluded = set(exclusions.get(name, ()))
                targets = tuple(
                    name in protomers and position not in excluded and site not in protected
                    for position, site in enumerate(sites)
                )
                chains.append((int_id_to_str_id(i), name, str(proto.sequence), sites, targets))
            if not chains:
                raise ValueError(f"MPNN logits: no protein chains in assembly {assembly!r}.")
            features["_conditional_chains"] = tuple(chains)
        return prepared

    def compute_proposal(self, prepared, *, working_sequences):
        return complete(self.compute_mutation_continuation(
            prepared, working_sequences=working_sequences, _cooperative=False,
        ))

    def compute_mutation_continuation(
        self, mutation_input_features, *, working_sequences=None, _cooperative=True,
    ):
        contexts = {}
        parent_by_site = {}
        for assembly, features in mutation_input_features.items():
            chains = features["_conditional_chains"]
            state_sites = sorted({site for _, _, _, sites, _ in chains for site in sites})
            site_ids = {site: i for i, site in enumerate(state_sites)}
            context = {}
            for chain, name, prepared_sequence, sites, targets in chains:
                sequence = prepared_sequence if working_sequences is None else working_sequences.get(name)
                if not isinstance(sequence, str) or len(sequence) != len(sites):
                    raise ValueError(f"MPNN logits: invalid working sequence length for {name!r}.")
                for site, residue in zip(sites, sequence, strict=True):
                    if parent_by_site.setdefault(site, residue) != residue:
                        raise ValueError(f"MPNN logits: inconsistent working residues for Segment site {site!r}.")
                context[chain] = {
                    "sequence": sequence,
                    "site_ids": [site_ids[site] for site in sites],
                    "target_mask": targets,
                }
            contexts[assembly] = context, tuple(site for _, _, _, sites, _ in chains for site in sites)

        evidence_by_site = defaultdict(dict)
        primary_results = {}
        temperature = None
        for assembly, features in mutation_input_features.items():
            context, sites = contexts[assembly]
            primary = {
                key: value for key, value in features.items()
                if key not in {"_conditional_chains", "supplemental_inputs"}
            }
            observations = [(1.0, primary)]
            if self.supplemental_structure_weight:
                observations.extend(
                    (self.supplemental_structure_weight, entry["features"])
                    for entry in features.get("supplemental_inputs", ())
                )
            state_evidence = defaultdict(list)
            for index, (weight, observation) in enumerate(observations):
                state_features = {
                    **observation, "conditional_context": context,
                    "symmetry_residues": "", "symmetry_weights": "",
                }
                result = yield from self._design_continuation(state_features, _cooperative)
                observed_temperature = float(result["temperature"])
                if temperature is None:
                    temperature = observed_temperature
                if observed_temperature != temperature or not np.isfinite(temperature) or temperature <= 0:
                    raise ValueError("MPNN logits requires the same finite positive temperature in all states.")
                rows, eligible = self._state_rows(assembly, result, context, sites)
                # Physical copies never grant a state extra weight. Resolve
                # supplemental structures within their state before state fusion.
                for site, evidence in rows.items():
                    state_evidence[site].append((weight, evidence))
                if index == 0:
                    primary_results[assembly] = (result, primary, eligible)
            for site, weighted_rows in state_evidence.items():
                evidence_by_site[site][assembly] = _merge_evidence(weighted_rows)

        fused = {}
        for site, observations in evidence_by_site.items():
            evidence = _merge_evidence([(1.0, observations[state]) for state in sorted(observations)])
            allowed = ~evidence.omit
            if not np.any(allowed):
                raise ValueError(f"MPNN logits omits every amino acid at Segment site {site!r}.")
            # Add the fused bias once. A global bias has identical values in
            # every observation; averaging it leaves its strength unchanged.
            adjusted = evidence.logits[allowed] + evidence.bias[allowed]
            with np.errstate(over="ignore"):
                weights = np.exp((adjusted - np.max(adjusted)) / temperature)
            probabilities = np.zeros(len(self.aa_order))
            probabilities[allowed] = weights / weights.sum()
            fused[site] = probabilities

        output = {}
        for assembly, (result, features, eligible) in primary_results.items():
            _, sites = contexts[assembly]
            probabilities = np.zeros((1, len(sites), len(self.aa_order)))
            for i, (site, is_eligible) in enumerate(zip(sites, eligible, strict=True)):
                if is_eligible:
                    probabilities[0, i] = fused[site]
            output[assembly] = {
                **{key: result[key] for key in (
                    "chain_letters", "chain_mask", "mask", "native_residue_ids",
                    "native_input_sequence", "native_sample_count", "temperature",
                )},
                "name": assembly,
                "feature_dict": features,
                "sampling_probs": probabilities,
                "logit_fusion": {"conditioning": "same_parent_leave_one_design_site_out"},
            }
        return output

    def _state_rows(self, assembly, result, context, sites):
        expected_letters = tuple(
            chain for chain, values in context.items() for _ in values["sequence"]
        )
        if tuple(result["chain_letters"]) != expected_letters:
            raise ValueError(f"MPNN logits returned misaligned chain rows for {assembly!r}.")
        logits = np.asarray(probabilities_to_numpy(result["conditional_logits"]), dtype=float)
        bias = np.asarray(probabilities_to_numpy(result["conditional_bias"]), dtype=float)
        omit = np.asarray(probabilities_to_numpy(result["conditional_omit"]), dtype=bool)
        eligible = np.asarray(probabilities_to_numpy(result["conditional_eligible"]), dtype=bool)
        expected_shape = (len(sites), len(self.aa_order))
        if (logits.shape != expected_shape or bias.shape != expected_shape
                or omit.shape != expected_shape or eligible.shape != (len(sites),)):
            raise ValueError(f"MPNN logits returned incompatible arrays for {assembly!r}.")
        if not np.isfinite(logits[eligible]).all() or not np.isfinite(bias[eligible]).all():
            raise ValueError(f"MPNN logits returned nonfinite values for {assembly!r}.")
        requested = [target for values in context.values() for target in values["target_mask"]]
        if np.any(eligible & ~np.asarray(requested, dtype=bool)):
            raise ValueError(f"MPNN logits scored protected positions for {assembly!r}.")

        observations = defaultdict(list)
        for i in np.flatnonzero(eligible):
            observations[sites[i]].append((1.0, _Evidence(logits[i], bias[i], omit[i])))
        return {site: _merge_evidence(rows) for site, rows in observations.items()}, eligible
