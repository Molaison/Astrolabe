from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict

from astrolabe.mutators.base import Mutator
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.mpnn_common import (
    primary_features,
    split_residue_tokens,
    strip_private_features,
    write_group_json,
)


class _NoSequenceRunner:
    def design_sequences(self, **_kwargs):
        raise RuntimeError("This helper only prepares GH structure features; it is not a sequence model.")


class DynamicMPNNMutator(Mutator):
    """Mutator for the real Alex-Abrudan/DynamicMPNN backend.

    This class does not subclass or run LigandMPNN.  It reuses GH's existing
    structure-selection/fixed-position plumbing through a helper object, then sends
    alias-grouped conformations to a real DynamicMPNN runner that must return one
    joint `sampling_probs` tensor for the conformational group.
    """

    name = "DynamicMPNN"
    _internal_init_params = frozenset({"grouped"})
    capabilities = replace(
        LigandMPNNMutator.capabilities,
        supports_initialization_from_structure=False,
    )

    def __init__(self, sequence_model_runner, **kwargs):
        grouped = kwargs.pop("grouped", False)
        if bool(grouped):
            raise ValueError(f"{type(self).__name__} does not support grouped execution")
        self.runner = sequence_model_runner
        self._feature_helper = LigandMPNNMutator(
            sequence_model_runner=_NoSequenceRunner(), **kwargs
        )
        self.aa_order = self._feature_helper.aa_order
        self.entropy_cutoff = getattr(self._feature_helper, "entropy_cutoff", None)

    def shutdown(self) -> None:
        self.runner.shutdown()

    @property
    def proposal_input_owner(self):
        return self._feature_helper

    def prepare_mutation_input(
        self,
        protomer,
        evaluation_scores,
        runtime_config: Dict[str, Any],
    ):
        return self.proposal_input_owner.prepare_mutation_input(
            protomer, evaluation_scores, runtime_config
        )

    def prepare_mutation_output(
        self, mutation_output, protomers, evaluation_scores, runtime_config, *, mutation_manager=None,
    ):
        self._feature_helper.mutation_weight = getattr(self, "mutation_weight", 1.0)
        self._feature_helper.alias = getattr(self, "alias", None)
        sampled = self._feature_helper._sample_mutation_output(
            mutation_output, evaluation_scores, runtime_config, sampling_manager=mutation_manager,
        )
        if mutation_manager is not None:
            edits, budget = sampled
            mutation_manager.add_mutations(edits, budget)
            return budget

    def compute_mutation(self, mutation_input_features):
        primary_map = {
            oligo_name: primary_features(input_feat)
            for oligo_name, input_feat in mutation_input_features.items()
        }
        outputs = {}
        for group in self._feature_helper._group_shared_protomer_features(primary_map):
            if len(group) == 1:
                raise ValueError(
                    "DynamicMPNN requires at least two synchronized conformations. "
                    f"Ungrouped oligo {group[0][0]!r} has no shared @alias partner."
                )
            outputs.update(self._run_multi_state_group(group))
        for oligo_name, output in outputs.items():
            output.update(
                {
                    "name": oligo_name,
                    "feature_dict": primary_map[oligo_name],
                }
            )
        return outputs

    def compute_grouped_proposals(self, prepared, axes, *, seed_for, targets_for):
        """Ask one resident factory invocation per synchronized conformer group."""
        builtin = self.runner.builtin_multichain
        if builtin:
            prepared = dict(sorted(prepared.items()))
        for group in self._feature_helper._group_shared_protomer_features(prepared):
            names = tuple(name for name, _ in group)
            if len(group) < 2:
                raise ValueError(f"DynamicMPNN state {names[0]!r} has no synchronized conformer")
            targets = targets_for(names) if builtin else {}
            if targets is None:
                continue
            proposal = {
                "seed": seed_for(names),
                "states": {
                    name: {
                        "pdb_path": features["pdb_path"],
                        "residue_ids": [row[3] for row in axes[name]],
                        "input_sequence": "".join(row[4] for row in axes[name]),
                        **targets.get(name, {}),
                    }
                    for name, features in group
                },
            }
            yield names, self._run_multi_state_group(group, proposal=proposal)

    def _run_multi_state_group(
        self,
        group: list[tuple[str, dict[str, object]]],
        *, proposal=None,
    ) -> dict[str, dict[str, object]]:
        pdb_paths = [str(features["pdb_path"]) for _, features in group]
        fixed_residues = {
            path: split_residue_tokens(features.get("fixed_residues", ""))
            for path, (_, features) in zip(pdb_paths, group)
        }
        redesigned_residues = {
            path: split_residue_tokens(features.get("redesigned_residues", ""))
            for path, (_, features) in zip(pdb_paths, group)
        }

        multi_features = strip_private_features(group[0][1])
        for key in (
            "pdb_path",
            "pdb_path_multi",
            "fixed_residues",
            "fixed_residues_multi",
            "redesigned_residues",
            "redesigned_residues_multi",
            "symmetry_residues",
            "symmetry_weights",
            "transmembrane_interface",
            "transmembrane_interface_multi",
            "transmembrane_buried",
            "transmembrane_buried_multi",
        ):
            multi_features.pop(key, None)
        if proposal is not None and self.runner.builtin_multichain:
            multi_features["pdb_path_multi"] = pdb_paths
            multi_features["fixed_residues_multi"] = fixed_residues
            if any(redesigned_residues.values()):
                multi_features["redesigned_residues_multi"] = redesigned_residues
        else:
            payload_dir = self._feature_helper._multi_state_payload_dir(name=self.name)
            group_name = self._feature_helper._safe_group_name("_".join(oligo for oligo, _ in group))
            multi_features["pdb_path_multi"] = str(write_group_json(
                payload_dir, group_name, "pdb_paths", pdb_paths
            ))
            multi_features["fixed_residues_multi"] = str(write_group_json(
                payload_dir, group_name, "fixed_residues", fixed_residues
            ))
            if any(redesigned_residues.values()):
                multi_features["redesigned_residues_multi"] = str(write_group_json(
                    payload_dir, group_name, "redesigned_residues", redesigned_residues
                ))
        if proposal is not None:
            multi_features["proposal"] = proposal
        output = self.runner.design_sequences(**multi_features)
        if not isinstance(output, dict) or "sampling_probs" not in output:
            raise RuntimeError(
                "DynamicMPNN backend must return a dict containing unified sampling_probs."
            )
        if proposal is not None:
            return output
        return {oligo_name: dict(output) for oligo_name, _features in group}
