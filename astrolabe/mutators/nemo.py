"""An intact native NeMO sequence proposal on one selected protein chain."""
from __future__ import annotations

from collections import Counter

import numpy as np

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.capabilities import PROTEIN_ONLY, MutatorCapabilities
from astrolabe.mutators.utils import prepare_exclude_sites
from astrolabe.nemo_assets import ALPHABET
from astrolabe.utils.mmcif_ids import int_id_to_str_id


class NeMOMutator(Mutator):
    name = "NeMO"
    capabilities = MutatorCapabilities(supported_types=PROTEIN_ONLY, needs_structure=True)
    requires_exclusive_mutation = True

    def __init__(self, runner, *, position_selector=None):
        self.runner = runner
        self.position_selector = position_selector

    def shutdown(self):
        self.runner.close()

    def prepare_mutation_input(self, protomers, evaluation_scores, runtime_config):
        self.last_mutation_telemetry = {}
        runtime_config = runtime_config if runtime_config is not None else {}
        ignored = set(runtime_config.get("ignored_complexes") or [])
        ignored.update(runtime_config.get("negative_design_complexes") or [])
        names = [name for name in evaluation_scores.names if name not in ignored]
        if len(names) != 1:
            raise ValueError("NeMO requires exactly one active backbone assembly")
        assembly = names[0]
        chains = [
            (int_id_to_str_id(index), name)
            for index, name in enumerate(assembly, 1)
            if global_config.design_state.protomers[name].type == ProtomerTypes.PROTEIN
        ]
        if len(chains) != 1 or chains[0][1] not in protomers:
            raise ValueError("NeMO needs one designable protein chain in the active assembly")
        chain, name = chains[0]
        protomer = protomers[name]
        scores = evaluation_scores.filter_by_oligomer(names) if ignored else evaluation_scores
        selector_runtime = {**runtime_config, "proposal_selector_protomers": global_config.design_state.protomers}
        # Preserve the caller's shared selector score ledger when using a richer context.
        if runtime_config.get("record_mutator_selector_scores"):
            selector_runtime["mutator_selector_score_contexts"] = runtime_config.setdefault(
                "mutator_selector_score_contexts", [],
            )
        excluded = prepare_exclude_sites(
            self.position_selector, scores, {name: protomer}, runtime_config=selector_runtime,
            mutator_alias=self.alias, fallback_to_all_mutable_if_selector_empty=False,
        )
        fixed = set(excluded[name]) | set(protomer.ptm_dict)
        editable = set(range(protomer.length)) - fixed
        budget = self.n_mutations(maximum=len(editable))
        if budget == 0:
            self.last_mutation_telemetry = {
                "status": "skipped", "reason": "empty_mask" if not editable else "zero_budget",
                "designable_sites": len(editable), "stage_allocation": budget,
            }
            return None
        if len(editable) > budget:
            self.last_mutation_telemetry = {
                "status": "infeasible", "designable_sites": len(editable), "stage_allocation": budget,
            }
            raise ProposalInfeasible(
                "native_design_mask_exceeds_budget",
                f"NeMO selected {len(editable)} editable sites with a stage allocation of {budget}; "
                "narrow position_selector or allocate the full mask",
            )
        segment_uses = Counter(
            id(global_config.design_state.segments[component])
            for protein in global_config.design_state.protomers.values() for component in protein.components
        )
        for component, region in zip(protomer.components, protomer.components_slices, strict=True):
            if segment_uses[id(global_config.design_state.segments[component])] != 1 and editable.intersection(
                range(region.start, region.stop)
            ):
                raise ValueError("NeMO does not edit tied or shared Segment positions")
        source = scores.complex_paths.get(assembly)
        if not source:
            raise ValueError(f"NeMO requires a parent coordinate for {assembly!r}")
        return {
            "source": str(source), "chain": chain, "protomer": name,
            "parent": str(protomer.sequence), "editable": sorted(editable), "budget": budget,
        }

    def compute_mutation(self, features):
        if features is None:
            return None
        samples, probabilities, receipt = self.runner.design_sequences(features)
        # Trial consumes one intact native sample in upstream temperature/batch order.
        # Other draws remain in the native artifact; they are not best-of-N retries.
        indices = samples[0]
        sequence = "".join(ALPHABET[index] for index in indices)
        rows = probabilities[0]
        entropy = -(rows * np.log(np.where(rows > 0, rows, 1))).sum(axis=1)
        confidence = rows[np.arange(len(indices)), indices]
        return features, sequence, entropy, confidence, receipt

    def prepare_mutation_output(self, output, protomers, _scores, _runtime, *, mutation_manager=None):
        if output is None:
            return
        features, sequence, entropy, confidence, receipt = output
        protomer = protomers[features["protomer"]]
        parent = features["parent"]
        if str(protomer.sequence) != parent:
            raise ValueError("NeMO proposal does not bind the current working sequence")
        manager = global_config.design_state.segment_manager
        queue = mutation_manager if mutation_manager is not None else manager.sampling_copy(include_pending=True)
        edits = []
        for component, region in zip(protomer.components, protomer.components_slices, strict=True):
            for index in range(region.start, region.stop):
                if sequence[index] != parent[index]:
                    edits.append((component, (
                        index - region.start, parent[index], sequence[index],
                        float(entropy[index]), float(confidence[index]),
                    )))
        if len(edits) > features["budget"]:
            raise ValueError("NeMO native sample exceeds its bound stage allocation")
        queue.add_mutations(edits, features["budget"])
        if "".join(queue.segments[name].mutated_sequence for name in protomer.components) != sequence:
            raise ValueError("Queued Segment edits would split or change the native NeMO sample")
        if mutation_manager is None:
            manager.apply_proposal_queue(queue)
        self.last_mutation_telemetry = {
            **receipt, "selected_native_sample": 1, "realized_edits": len(edits),
            "designable_sites": len(features["editable"]), "stage_allocation": features["budget"],
        }
