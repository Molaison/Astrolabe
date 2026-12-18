from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import torch

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.protomer_config_parser import ProtomerTypes, get_aa_order
from astrolabe.evaluators.scores import Scores
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.capabilities import PROTEIN_RNA_DNA, MutatorCapabilities
from astrolabe.mutators.mpnn_common import preserve_selector_score_ledger
from astrolabe.mutators.utils import (
    aggregate_per_proto_scores,
    collect_blended_proto_probabilities,
    prepare_exclude_sites,
)
from astrolabe.structure_processors.base import run_nested_predocker_on_scores

logger = logging.getLogger(__name__)


class NAMPNNMutator(Mutator):
    """Mixed protein/RNA/DNA mutator backed by baker-laboratory/NA-MPNN."""

    name = "NAMPNN"
    capabilities = MutatorCapabilities(
        supported_types=PROTEIN_RNA_DNA,
        needs_structure=True,
        outputs_probabilities=True,
        outputs_scores=False,
        supports_transition_blending=True,
        supports_shared_selection_policy=True,
    )
    supported_types = (
        ProtomerTypes.PROTEIN,
        ProtomerTypes.RNA,
        ProtomerTypes.DNA,
    )
    _protein_order = (
        "A",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "I",
        "K",
        "L",
        "M",
        "N",
        "P",
        "Q",
        "R",
        "S",
        "T",
        "V",
        "W",
        "Y",
    )
    _rna_order = ("A", "C", "G", "U")
    _dna_order = ("A", "C", "G", "T")
    _protein_tokens = {
        "A": "A",
        "R": "R",
        "N": "N",
        "D": "D",
        "C": "C",
        "Q": "Q",
        "E": "E",
        "G": "G",
        "H": "H",
        "I": "I",
        "L": "L",
        "K": "K",
        "M": "M",
        "F": "F",
        "P": "P",
        "S": "S",
        "T": "T",
        "W": "W",
        "Y": "Y",
        "V": "V",
        "X": "X",
    }
    _rna_tokens = {
        "b": "A",
        "d": "C",
        "h": "G",
        "u": "U",
        "a": "A",
        "c": "C",
        "g": "G",
        "t": "U",
        "x": "N",
        "y": "N",
    }
    _dna_tokens = {
        "a": "A",
        "c": "C",
        "g": "G",
        "t": "T",
        "b": "A",
        "d": "C",
        "h": "G",
        "u": "T",
        "x": "N",
        "y": "N",
    }

    def __init__(
        self,
        sequence_model_runner,
        position_selector=None,
        max_mutations_per_proto=None,
        predocker=None,
    ) -> None:
        self.runner = sequence_model_runner
        self.position_selector = position_selector
        self.max_mutations_per_proto = max_mutations_per_proto
        self.predocker = predocker

    def shutdown(self) -> None:
        self.runner.shutdown()

    def prepare_mutation_input(
        self,
        protomers,
        evaluation_scores: Scores,
        runtime_config,
    ) -> Dict[str, Dict[str, object]]:
        from astrolabe.mutators.proposal_specialized import coordinate_chains

        if self.predocker is not None:
            evaluation_scores = run_nested_predocker_on_scores(
                self.predocker,
                evaluation_scores,
            )

        runtime_ctx = resolve_runtime_context()
        all_protomers = runtime_ctx.protomers
        excluded_positions = prepare_exclude_sites(
            self.position_selector,
            evaluation_scores,
            protomers,
            runtime_config=preserve_selector_score_ledger(
                runtime_config,
                extra={"proposal_selector_protomers": all_protomers},
            ),
            mutator_alias=getattr(self, "alias", self.name),
        )
        current_run_state = runtime_ctx.current_run_state
        ignored = set(current_run_state.ignored_complexes or [])
        ignored.update(current_run_state.negative_design_complexes or [])
        mutation_input_features: Dict[str, Dict[str, object]] = {}

        for oligo_name in evaluation_scores.names:
            if oligo_name in ignored:
                continue
            complex_path = evaluation_scores.complex_paths.get(oligo_name)
            if complex_path is None:
                raise ValueError(f"NAMPNN requires structure_path for oligomer {oligo_name!r}.")

            participants = {name: all_protomers[name] for name in oligo_name}
            if any(proto.type not in self.supported_types for proto in participants.values()):
                raise ValueError("NAMPNN only supports protein/RNA/DNA protomers.")
            if len(participants) != len(oligo_name):
                raise ValueError("NAMPNN requires distinct protomers for its physical chain axes.")
            axis = coordinate_chains(
                oligo_name, complex_path, self.supported_types, alias=getattr(self, "alias", self.name),
                protomers=participants, sequences={name: proto.sequence for name, proto in participants.items()},
            )
            fixed_residues: list[str] = []
            excluded_by_proto: dict[str, set[int]] = {}
            mutable_by_proto = {name: self._mutable_mask(proto) for name, proto in participants.items()}
            design_na_only = getattr(self.runner, "design_na_only", False)
            chains, design_chains = {}, {}
            for chain, proto, position, residue, _ in axis:
                chains[chain] = proto
                if proto not in excluded_by_proto:
                    excluded_by_proto[proto] = set(excluded_positions.get(proto, ()))
                excluded = excluded_by_proto[proto]
                if (proto in protomers and mutable_by_proto[proto][position] and position not in excluded
                        and not (design_na_only and participants[proto].type == ProtomerTypes.PROTEIN)):
                    design_chains[chain] = proto
                else:
                    fixed_residues.append(residue)
                    excluded.add(position)
            designable_proto_list = list(design_chains.values())
            if not designable_proto_list:
                continue

            designed_types = {protomers[proto].type for proto in designable_proto_list}
            if (
                getattr(self.runner, "na_shared_tokens", 0)
                and ProtomerTypes.RNA in designed_types
                and ProtomerTypes.DNA in designed_types
            ):
                raise ValueError(
                    "NAMPNN cannot design RNA and DNA in the same call when `na_shared_tokens=1`. "
                    "Set `mutator.NAMPNN.na_shared_tokens=0`."
                )

            mutation_input_features[oligo_name] = {
                "structure_path": complex_path,
                "protos": list(chains.values()),
                "designed_protos": designable_proto_list,
                "chains": chains,
                "chains_to_design": ",".join(design_chains),
                "fixed_residues": fixed_residues,
                "parse_these_chains_only": "".join(chains),
                "excluded": excluded_by_proto,
            }
            if runtime_config is not None and "proposal_seed" in runtime_config:
                mutation_input_features[oligo_name]["seed_override"] = runtime_config["proposal_seed"]

        return mutation_input_features

    def prepare_proposal_jobs(self, request, bind_coordinates):
        """Bind designed polymers, native author numbering and the working parent."""
        scores, base = request.scores, request.base
        options = self.runner.proposal_options()
        if self.max_mutations_per_proto is not None:
            raise ValueError(
                "NA-MPNN unified row proposals do not support per-protomer count caps; "
                "use the stage budget and position selector."
            )
        if self.predocker is not None:
            scores = run_nested_predocker_on_scores(self.predocker, scores)
        active = scores.filter_by_oligomer(
            self.structure_input_assemblies(scores, request.runtime)
        )
        protomers = base.mutable_protomers
        selected_exclusions = prepare_exclude_sites(
            self.position_selector, active, protomers, runtime_config=request.runtime,
            mutator_alias=self.alias,
        )
        parse_types = set(self.supported_types)
        if options.parse_na_only:
            parse_types.discard(ProtomerTypes.PROTEIN)
        jobs = {}
        for assembly in active.names:
            if any(base.protomers[name].type not in self.supported_types for name in assembly):
                raise ValueError(f"{self.alias!r}: NA-MPNN only parses protein, RNA and DNA")
            path = active.complex_paths.get(assembly)
            if path is None:
                raise ValueError(f"{self.alias!r}: no structure available for {assembly!r}")
            axis = bind_coordinates(assembly, path, parse_types)
            exclusions = {name: set(selected_exclusions.get(name, ())) for name in assembly}
            design_chains, design_types, fixed = set(), set(), []
            for chain, name, position, author_id, _ in axis:
                kind = base.protomers[name].type
                site = base.sites[name][position]
                if ((options.design_na_only and kind == ProtomerTypes.PROTEIN)
                        or site not in base.before or site in base.protected
                        or position in exclusions[name]):
                    fixed.append(author_id)
                    exclusions[name].add(position)
                else:
                    design_chains.add(chain)
                    design_types.add(kind)
            if not design_chains:
                continue
            if (options.na_shared_tokens
                    and {ProtomerTypes.RNA, ProtomerTypes.DNA} <= design_types):
                raise ValueError("NA-MPNN cannot jointly design RNA and DNA with na_shared_tokens=1")
            jobs[assembly] = {
                "structure_path": path, "axis": axis, "excluded": exclusions,
                "chains_to_design": ",".join(sorted(design_chains)),
                "fixed_residues": fixed,
                "parse_these_chains_only": "".join(dict.fromkeys(row[0] for row in axis)),
            }
        return jobs

    def proposal_probability_rows(self, bundle, axis, base):
        """Verify NA-MPNN's specificity archive before projecting its typed axes."""
        ids = list(bundle["encoded_residues"])
        expected = {row[3] for row in axis}
        if len(ids) != len(expected) or set(ids) != expected:
            raise ValueError(f"{self.alias!r}: NA-MPNN returned different native residue IDs")
        native_index = {name: index for index, name in enumerate(ids)}
        row_order = [native_index[row[3]] for row in axis]
        ppm = np.asarray(bundle["predicted_ppm"])
        if (ppm.ndim != 2 or ppm.shape[0] != len(ids)
                or not np.isfinite(ppm).all() or (ppm < 0).any()):
            raise ValueError(f"{self.alias!r}: invalid NA-MPNN specificity matrix")
        vocabulary = bundle["restype_to_int"]
        native_sequence = np.asarray(bundle["true_sequence"])
        mask = np.asarray(bundle["mask"])
        if native_sequence.shape != (len(ids),) or mask.shape != (len(ids),) or not np.all(mask == 1):
            raise ValueError(f"{self.alias!r}: NA-MPNN did not encode all working-parent residues")
        matrices = []
        for kind, mask_key in zip(self.supported_types, ("protein_mask", "rna_mask", "dna_mask"), strict=True):
            indices = [i for i, row in enumerate(axis) if base.protomers[row[1]].type == kind]
            if not indices:
                continue
            columns = dict(zip(self._alphabet_for_type(kind), self._probability_columns_for_type(kind), strict=True))
            native_rows = [row_order[i] for i in indices]
            # The native shared-token setting can encode fixed RNA rows through
            # DNA tokens, but maintains RNA/DNA structural masks separately.
            native_kind = np.asarray(bundle[mask_key])
            if native_kind.shape != (len(ids),) or not np.all(native_kind[native_rows] == 1):
                raise ValueError(f"{self.alias!r}: NA-MPNN returned the wrong polymer mask")
            column_indices = [vocabulary[columns[aa]] for aa in get_aa_order(kind)]
            if not all(native_sequence[row_order[i]] == vocabulary[columns[axis[i][4]]] for i in indices):
                raise ValueError(f"{self.alias!r}: NA-MPNN native tokens do not encode the working parent")
            matrices.append((kind, indices, ppm[np.ix_(native_rows, column_indices)]))
        return matrices, ids

    def compute_mutation(
        self, mutation_input_features: Dict[str, Dict[str, object]]
    ) -> Dict[str, Dict[str, Dict[str, object]]]:
        mutation_output: Dict[str, Dict[str, Dict[str, object]]] = {}

        for oligo_name, job in mutation_input_features.items():
            configured_job_name = getattr(self.runner, "job_name", None)
            if not configured_job_name:
                raise ValueError(
                    "NAMPNN requires externally configured `mutator.NAMPNN.job_name`."
                )
            design_result = self.runner.design_sequences(
                structure_path=job["structure_path"],
                job_name=configured_job_name,
                chains_to_design=job["chains_to_design"],
                fixed_residues=job["fixed_residues"],
                parse_these_chains_only=job["parse_these_chains_only"],
                seed_override=job.get("seed_override"),
            )

            probability_map = self._extract_probability_map(
                design_result.get("probabilities"),
                job["protos"],
                chain_to_proto=job["chains"],
            )
            designed_protos = job["designed_protos"]
            designed_protos = [proto for proto in job["protos"] if proto in designed_protos]
            if not designed_protos:
                designed_protos = list(job["protos"])
            output_protos = [
                proto
                for proto in designed_protos
                if probability_map.get(proto) is not None and probability_map[proto].shape[1] > 0
            ]
            if not output_protos:
                output_protos = designed_protos

            sequence_map = self._resolve_sequence_map(
                str(design_result["sequence"]),
                all_protos=job["protos"],
                output_protos=output_protos,
            )

            proto_sequences: Dict[str, Dict[str, object]] = {}
            for proto in output_protos:
                proto_entry: Dict[str, object] = {
                    "sequence": sequence_map[proto],
                    "excluded": set(job["excluded"].get(proto, set())),
                }
                probs = probability_map.get(proto)
                if probs is not None:
                    proto_entry["sampling_probs"] = probs
                proto_sequences[proto] = proto_entry

            if proto_sequences:
                mutation_output[oligo_name] = {"proto_sequences": proto_sequences}

        return mutation_output

    def prepare_mutation_output(
        self,
        mutation_output,
        protomers,
        evaluation_scores,
        runtime_config,
        *,
        mutation_manager=None,
    ):
        if not mutation_output:
            return None

        manager = resolve_runtime_context().design_state.segment_manager if mutation_manager is None else mutation_manager
        proto_names = self._collect_proto_names(mutation_output)
        budgets = self._compute_mutation_budgets(proto_names)
        queued_from_probs = self._schedule_probabilistic_mutations(
            mutation_output,
            evaluation_scores,
            budgets,
            runtime_config,
            manager=manager,
        )
        queued_total = sum(queued_from_probs.values())
        queued_total += self._backfill_sequence_mutations(
            mutation_output,
            budgets,
            queued_from_probs,
            manager=manager,
        )
        logger.info("Queued %d NAMPNN-driven mutations.", queued_total)
        return None

    def _collect_proto_names(self, mutation_output) -> set[str]:
        names: set[str] = set()
        for oligo_output in mutation_output.values():
            proto_map = oligo_output.get("proto_sequences", {})
            if isinstance(proto_map, dict):
                names.update(proto_map.keys())
        return names

    def _schedule_probabilistic_mutations(
        self,
        mutation_output,
        evaluation_scores: Scores,
        budgets: dict[str, int],
        runtime_config,
        *,
        manager,
    ) -> dict[str, int]:
        all_protomers = resolve_runtime_context().protomers
        for proto, scores in aggregate_per_proto_scores(
            evaluation_scores,
            runtime_config=runtime_config,
        ).items():
            protomer = all_protomers.get(proto)
            if protomer is None or protomer.type not in self.supported_types:
                continue
            scores_array = np.asarray(scores)
            if scores_array.ndim == 0:
                continue
            if scores_array.shape[-1] != protomer.length:
                logger.debug(
                    "Skipping score propagation for %s: got length %s, expected %s",
                    proto,
                    scores_array.shape[-1],
                    protomer.length,
                )
                continue
            protomer.propagating_scores(scores_array, segments=manager.segments)
        excluded_by_proto: dict[str, set[int]] = defaultdict(set)
        for proto, data in self._iter_proto_entries(mutation_output):
            excluded_by_proto[proto].update(set(data.get("excluded", set())))

        proto_probabilities = collect_blended_proto_probabilities(
            evaluation_scores,
            mutation_output,
            protomer_type=self.supported_types,
            runtime_config=runtime_config,
        )
        for proto, probs in proto_probabilities.items():
            tensor = self._ensure_probability_tensor(
                proto,
                probs,
                expected_length=all_protomers[proto].length,
            )
            tensor = self._apply_exclusion_masks(
                proto,
                tensor,
                excluded_positions=excluded_by_proto.get(proto, set()),
            )
            if tensor.shape[1] == 0:
                continue
            all_protomers[proto].propagating_probs(
                tensor.cpu().numpy(), segments=manager.segments,
            )

        candidate_mutations = manager.collect_mutations()
        if not candidate_mutations:
            return {}
        candidate_mutations = self._sort_and_shuffle_mutations(candidate_mutations)
        candidate_mutations = self._apply_budget_limits(candidate_mutations, budgets)
        if not candidate_mutations:
            return {}

        n_mutations = max(min(self.n_mutations(), len(candidate_mutations)), 0)
        manager.add_mutations(candidate_mutations, n_mutations)
        return self._count_queued_by_proto(manager)

    def _backfill_sequence_mutations(
        self,
        mutation_output,
        budgets: dict[str, int],
        queued_from_probs: dict[str, int],
        *,
        manager,
    ) -> int:
        total = 0
        for proto, data in self._iter_proto_entries(mutation_output):
            budget = budgets.get(proto, 0)
            if budget <= 0:
                continue
            if queued_from_probs.get(proto, 0) > 0:
                continue
            total += self._queue_proto_sequence_mutations(
                proto,
                designed_sequence=str(data.get("sequence", "")),
                excluded_positions=set(data.get("excluded", set())),
                budget=budget,
                manager=manager,
            )
        return total

    def _queue_proto_sequence_mutations(
        self,
        proto: str,
        designed_sequence: str,
        excluded_positions: Set[int],
        budget: Optional[int],
        *,
        manager,
    ) -> int:
        protomer = resolve_runtime_context().protomers.get(proto)
        if protomer is None or protomer.type not in self.supported_types:
            return 0
        reference_sequence = protomer.sequence
        if len(reference_sequence) != len(designed_sequence):
            raise ValueError(
                f"NAMPNN output length mismatch for proto {proto!r}: "
                f"expected {len(reference_sequence)}, got {len(designed_sequence)}."
            )
        allowed = self._combine_budget_limits(proto, budget)
        if allowed == 0:
            return 0

        candidates: list[tuple[str, tuple[int, str, str, float, float]]] = []
        allowed_residues = set(self._alphabet_for_type(protomer.type))
        for idx, (ref_res, new_res) in enumerate(zip(reference_sequence, designed_sequence)):
            if idx in excluded_positions or new_res == ref_res:
                continue
            if new_res not in allowed_residues:
                continue
            segment_name, local_index = self._resolve_segment_position(protomer, idx)
            if segment_name is None:
                continue
            candidates.append(
                (segment_name, (local_index, ref_res, new_res, 0.0, 0.0))
            )
            if allowed is not None and len(candidates) >= allowed:
                break
        if not candidates:
            return 0
        manager.add_mutations(candidates, len(candidates))
        return len(candidates)

    def _iter_proto_entries(self, mutation_output):
        for oligo_output in mutation_output.values():
            proto_map = oligo_output.get("proto_sequences", {})
            if not isinstance(proto_map, dict):
                continue
            for proto, data in proto_map.items():
                if isinstance(data, dict):
                    yield proto, data

    def _count_queued_by_proto(self, manager) -> dict[str, int]:
        counts: dict[str, int] = {}
        for proto_name, protomer in resolve_runtime_context().protomers.items():
            total = 0
            for segment_name in protomer.components:
                segment = manager.segments[segment_name]
                total += len(segment.mutations or [])
            if total:
                counts[proto_name] = total
        return counts

    def _sort_and_shuffle_mutations(self, mutations):
        sorted_mutations = sorted(mutations, key=lambda item: item[1][-2])
        to_shuffle = []
        not_shuffle = []
        for mutation in sorted_mutations:
            if mutation[1][-2] < 1.5:
                to_shuffle.append(mutation)
            else:
                not_shuffle.append(mutation)
        np.random.shuffle(to_shuffle)
        return to_shuffle + not_shuffle

    def _apply_budget_limits(self, mutations, budgets: dict[str, int]):
        segment_to_proto = {}
        for proto_name, proto in resolve_runtime_context().protomers.items():
            for segment_name in proto.components:
                segment_to_proto[segment_name] = proto_name

        proto_usage = defaultdict(int)
        budgeted = []
        for segment_name, mutation in mutations:
            proto_name = segment_to_proto.get(segment_name)
            if proto_name is None:
                continue
            limit = self._combine_budget_limits(proto_name, budgets.get(proto_name))
            if limit is not None and proto_usage[proto_name] >= limit:
                continue
            budgeted.append((segment_name, mutation))
            proto_usage[proto_name] += 1
        return budgeted

    def _ensure_probability_tensor(
        self,
        proto: str,
        probs,
        *,
        expected_length: int,
    ) -> torch.Tensor:
        if isinstance(probs, torch.Tensor):
            tensor = probs.detach().clone().to(dtype=torch.float32)
        else:
            tensor = torch.as_tensor(probs, dtype=torch.float32)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 3:
            raise ValueError(
                f"NAMPNN probabilities for proto {proto!r} must have rank 2 or 3, got shape {tuple(tensor.shape)}."
            )
        if tensor.shape[1] == 0:
            return tensor.cpu()
        if tensor.shape[1] != expected_length:
            raise ValueError(
                f"NAMPNN probabilities for proto {proto!r} have length {tensor.shape[1]}, expected {expected_length}."
            )
        tensor = torch.nan_to_num(tensor, nan=0.0)
        row_sums = tensor.sum(dim=-1, keepdim=True)
        tensor = torch.where(row_sums > 0, tensor / row_sums, torch.zeros_like(tensor))
        return tensor.cpu()

    def _apply_exclusion_masks(
        self,
        proto: str,
        probs: torch.Tensor,
        *,
        excluded_positions: Set[int],
    ) -> torch.Tensor:
        if probs.shape[1] == 0 or not excluded_positions:
            return probs
        protomer = resolve_runtime_context().protomers[proto]
        alphabet = self._alphabet_for_type(protomer.type)
        alpha_index = {aa: idx for idx, aa in enumerate(alphabet)}
        for pos in excluded_positions:
            if pos < 0 or pos >= probs.shape[1]:
                continue
            residue = self._normalize_residue_for_type(protomer.sequence[pos], protomer.type)
            idx = alpha_index.get(residue)
            if idx is None:
                continue
            probs[:, pos, :] = 0.0
            probs[:, pos, idx] = 1.0
        return probs

    def _compute_mutation_budgets(self, proto_names: Iterable[str]) -> dict[str, int]:
        total_budget = max(self.n_mutations(), 0)
        all_protomers = resolve_runtime_context().protomers
        protos = {
            proto
            for proto in proto_names
            if (proto_obj := all_protomers.get(proto)) is not None
            and proto_obj.type in self.supported_types
            and proto_obj.mutable_length > 0
        }
        if not protos:
            return {}
        if total_budget == 0:
            return {proto: 0 for proto in protos}
        if len(protos) == 1:
            proto = next(iter(protos))
            return {proto: self._combine_budget_limits(proto, total_budget) or 0}

        lengths = {proto: max(all_protomers[proto].mutable_length, 0) for proto in protos}
        total_length = sum(lengths.values())
        if total_length <= 0:
            return {proto: self._combine_budget_limits(proto, 0) or 0 for proto in protos}

        ordered = sorted(protos)
        shares = {proto: total_budget * lengths[proto] / total_length for proto in ordered}
        budgets = {proto: int(shares[proto]) for proto in ordered}
        allocated = sum(budgets.values())
        remaining = total_budget - allocated
        fractional_order = sorted(
            ordered,
            key=lambda proto: (shares[proto] - int(shares[proto]), lengths[proto]),
            reverse=True,
        )
        eligible = [
            proto
            for proto in fractional_order
            if self._combine_budget_limits(proto, budgets[proto] + 1) != budgets[proto]
        ]
        idx = 0
        while remaining > 0 and eligible:
            proto = eligible[idx % len(eligible)]
            budgets[proto] += 1
            remaining -= 1
            if self._combine_budget_limits(proto, budgets[proto] + 1) == budgets[proto]:
                eligible = [name for name in eligible if name != proto]
            idx += 1
        return {
            proto: max(self._combine_budget_limits(proto, value) or 0, 0)
            for proto, value in budgets.items()
        }

    def _convert_sequence_map(self, raw_sequence: str, protos: Sequence[str]) -> dict[str, str]:
        raw_sequence = (raw_sequence or "").strip()
        if not raw_sequence:
            raise ValueError("NAMPNN returned an empty sequence string.")

        if "/" in raw_sequence:
            chains = raw_sequence.split("/")
            if len(chains) != len(protos):
                raise ValueError(
                    "NAMPNN output chain count does not match protomer count: "
                    f"got {len(chains)} chains, expected {len(protos)}."
                )
            split_sequences = chains
        else:
            split_sequences = self._split_by_length(raw_sequence, protos)

        all_protomers = resolve_runtime_context().protomers
        converted = {}
        for proto, seq in zip(protos, split_sequences):
            proto_type = all_protomers[proto].type
            converted[proto] = self._translate_sequence(seq, proto_type)
        return converted

    def _resolve_sequence_map(
        self,
        raw_sequence: str,
        *,
        all_protos: Sequence[str],
        output_protos: Sequence[str],
    ) -> dict[str, str]:
        last_error: ValueError | None = None
        candidates: list[tuple[Sequence[str], bool]] = []
        if output_protos:
            candidates.append((output_protos, False))
        if list(all_protos) != list(output_protos):
            candidates.append((all_protos, True))

        for candidate_protos, subset_to_output in candidates:
            try:
                sequence_map = self._convert_sequence_map(raw_sequence, candidate_protos)
            except ValueError as exc:
                last_error = exc
                continue
            if subset_to_output:
                return {proto: sequence_map[proto] for proto in output_protos}
            return sequence_map

        assert last_error is not None
        raise last_error

    def _split_by_length(self, seq: str, protos: Sequence[str]) -> list[str]:
        all_protomers = resolve_runtime_context().protomers
        total_needed = sum(all_protomers[proto].length for proto in protos)
        if len(seq) != total_needed:
            raise ValueError(
                f"NAMPNN output length {len(seq)} does not match expected {total_needed}."
            )
        parts: list[str] = []
        offset = 0
        for proto in protos:
            length = all_protomers[proto].length
            parts.append(seq[offset : offset + length])
            offset += length
        return parts

    def _translate_sequence(self, seq: str, proto_type: ProtomerTypes) -> str:
        if proto_type == ProtomerTypes.PROTEIN:
            mapping = self._protein_tokens
        elif proto_type == ProtomerTypes.RNA:
            mapping = self._rna_tokens
        elif proto_type == ProtomerTypes.DNA:
            mapping = self._dna_tokens
        else:
            raise ValueError(f"Unsupported NAMPNN protomer type: {proto_type}")
        translated = []
        for char in seq:
            translated.append(mapping.get(char, mapping.get(char.lower(), char.upper())))
        return "".join(translated)

    def _extract_probability_map(
        self,
        probability_bundle,
        protos: Sequence[str],
        *,
        chain_to_proto=None,
    ) -> dict[str, torch.Tensor]:
        if probability_bundle is None:
            return {}
        all_protomers = resolve_runtime_context().protomers
        if isinstance(probability_bundle, torch.Tensor):
            if len(protos) != 1:
                raise ValueError("Legacy tensor NAMPNN probabilities only support single-proto outputs.")
            return {protos[0]: self._ensure_probability_tensor(protos[0], probability_bundle, expected_length=all_protomers[protos[0]].length)}
        if not isinstance(probability_bundle, dict):
            raise TypeError(
                f"NAMPNN probability bundle must be a dict or tensor, got {type(probability_bundle).__name__}."
            )

        predicted_ppm = np.asarray(probability_bundle.get("predicted_ppm"), dtype=np.float32)
        restype_to_int = probability_bundle.get("restype_to_int")
        if hasattr(restype_to_int, "item"):
            restype_to_int = restype_to_int.item()
        if not isinstance(restype_to_int, dict):
            raise ValueError("NAMPNN specificity bundle missing `restype_to_int` mapping.")

        encoded_residues = probability_bundle.get("encoded_residues")
        if encoded_residues is None:
            encoded_residues = []
        if hasattr(encoded_residues, "tolist"):
            encoded_residues = encoded_residues.tolist()
        encoded_residues = [str(item) for item in encoded_residues]

        row_indices_by_proto = defaultdict(list)
        for row_idx, encoded in enumerate(encoded_residues):
            if not encoded:
                continue
            proto = encoded[0] if chain_to_proto is None else chain_to_proto.get(encoded[0])
            if proto is not None:
                row_indices_by_proto[proto].append(row_idx)

        if not row_indices_by_proto and predicted_ppm.ndim == 2:
            offset = 0
            for proto in protos:
                length = all_protomers[proto].length
                row_indices_by_proto[proto] = list(range(offset, offset + length))
                offset += length

        probability_map: dict[str, torch.Tensor] = {}
        for proto in protos:
            proto_type = all_protomers[proto].type
            column_names = self._probability_columns_for_type(proto_type)
            rows = row_indices_by_proto.get(proto, [])
            if not rows:
                probability_map[proto] = torch.zeros(
                    (1, 0, len(column_names)), dtype=torch.float32
                )
                continue
            missing = [name for name in column_names if name not in restype_to_int]
            if missing:
                raise ValueError(
                    f"NAMPNN specificity bundle missing columns for proto {proto!r}: {missing}"
                )
            cols = [restype_to_int[name] for name in column_names]
            proto_probs = predicted_ppm[np.asarray(rows, dtype=np.int64)][:, cols]
            probability_map[proto] = torch.from_numpy(proto_probs).unsqueeze(0).to(dtype=torch.float32)
        return probability_map

    def _normalize_proto_list(self, protos: Sequence[str] | str | None) -> list[str]:
        if protos is None:
            return []
        if isinstance(protos, str):
            items = protos.split(",")
        else:
            items = protos
        return [str(item).strip() for item in items if str(item).strip()]

    def _mutable_mask(self, protomer) -> np.ndarray:
        return np.asarray(protomer.mutable_mask, dtype=bool)

    def _max_mutations_for_proto(self, proto: str) -> Optional[int]:
        if self.max_mutations_per_proto is None:
            return None
        if isinstance(self.max_mutations_per_proto, dict):
            value = self.max_mutations_per_proto.get(proto)
        else:
            value = self.max_mutations_per_proto
        if value is None:
            return None
        return max(int(value), 0)

    def _combine_budget_limits(
        self,
        proto: str,
        runtime_budget: Optional[int],
    ) -> Optional[int]:
        configured = self._max_mutations_for_proto(proto)
        if runtime_budget is None:
            return configured
        if configured is None:
            return max(runtime_budget, 0)
        return max(min(runtime_budget, configured), 0)

    def _resolve_segment_position(self, protomer, absolute_index: int):
        segments = resolve_runtime_context().segments
        offset = 0
        for segment_name in protomer.components:
            segment = segments[segment_name]
            seg_len = len(segment.sequence)
            if absolute_index < offset + seg_len:
                return segment_name, absolute_index - offset
            offset += seg_len
        return None, None

    def _alphabet_for_type(self, proto_type: ProtomerTypes) -> tuple[str, ...]:
        if proto_type == ProtomerTypes.PROTEIN:
            return self._protein_order
        if proto_type == ProtomerTypes.RNA:
            return self._rna_order
        if proto_type == ProtomerTypes.DNA:
            return self._dna_order
        raise ValueError(f"Unsupported NAMPNN protomer type: {proto_type}")

    def _probability_columns_for_type(self, proto_type: ProtomerTypes) -> tuple[str, ...]:
        if proto_type == ProtomerTypes.PROTEIN:
            return (
                "ALA",
                "CYS",
                "ASP",
                "GLU",
                "PHE",
                "GLY",
                "HIS",
                "ILE",
                "LYS",
                "LEU",
                "MET",
                "ASN",
                "PRO",
                "GLN",
                "ARG",
                "SER",
                "THR",
                "VAL",
                "TRP",
                "TYR",
            )
        if proto_type == ProtomerTypes.RNA:
            return ("A", "C", "G", "U")
        if proto_type == ProtomerTypes.DNA:
            return ("DA", "DC", "DG", "DT")
        raise ValueError(f"Unsupported NAMPNN protomer type: {proto_type}")

    def _normalize_residue_for_type(self, residue: str, proto_type: ProtomerTypes) -> str:
        residue = str(residue or "").strip().upper()
        if proto_type == ProtomerTypes.RNA and residue == "T":
            return "U"
        return residue
