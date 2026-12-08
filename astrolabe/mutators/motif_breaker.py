import logging
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.protomer_config_parser import MutableTypes
from astrolabe.evaluators.scores import Scores
from astrolabe.config.mutator_config import MOTIFBREAKER_SELECTOR_DEFAULTS
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.capabilities import PROTEIN_ONLY, MutatorCapabilities
from astrolabe.mutators.utils import EmptyMutationSelection, prepare_exclude_sites
from astrolabe.selectors.utils import construct_position_selector, validate_selector
from astrolabe.selectors.sse import _proto_secstruct_map


@dataclass
class MotifTarget:
    proto: str
    start: int
    length: int
    motif: str
    context: str  # "helix" or "loop"


class MotifBreakerMutator(Mutator):
    """Force-inserts helix/loop breaking motifs to disrupt long secondary structure stretches."""

    name = "MotifBreaker"
    capabilities = MutatorCapabilities(
        supported_types=PROTEIN_ONLY,
        needs_structure=True,
        outputs_probabilities=False,
        outputs_scores=False,
        supports_transition_blending=False,
        supports_shared_selection_policy=False,
    )

    def __init__(
        self,
        helix_selector: str = MOTIFBREAKER_SELECTOR_DEFAULTS["helix_selector"],
        loop_selector: str = MOTIFBREAKER_SELECTOR_DEFAULTS["loop_selector"],
        helix_min_run: int = 17,
        loop_min_run: int = 10,
        proline_loop_fraction: float = 0.45,
        helix_break_motif: str = "GP",
        loop_break_motif: str = "GS",
        max_targets_per_proto: int = 2,
        max_mutations: int | None = None,
        position_selector=None,
    ) -> None:
        self.position_selector = position_selector
        self.helix_selector = helix_selector
        self.loop_selector = loop_selector
        self.helix_min_run = max(1, int(helix_min_run))
        self.loop_min_run = max(1, int(loop_min_run))
        self.proline_loop_fraction = np.clip(proline_loop_fraction, 0.0, 1.0)
        self.helix_break_motif = helix_break_motif.upper()
        self.loop_break_motif = loop_break_motif.upper()
        self.max_targets_per_proto = max(1, int(max_targets_per_proto))
        self.max_mutations = (
            int(max_mutations)
            if (max_mutations is not None and int(max_mutations) > 0)
            else None
        )

    def compute_mutation(self, mutation_input_features):
        # Deterministic mutator; computation already performed in prepare_mutation_input.
        return mutation_input_features

    def prepare_mutation_input(
        self,
        protomers,
        evaluation_scores: Scores,
        runtime_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        selector_protomers = (runtime_config or {}).get("proposal_selector_protomers")
        if selector_protomers is None:
            selector_protomers = resolve_runtime_context().design_state.protomers
        for spec in (self.helix_selector, self.loop_selector):
            if spec not in (None, "None"):
                validate_selector(spec, default_identity="chain", mutation=True)
        masks = {
            context: construct_position_selector(spec, evaluation_scores, selector_protomers)
            for context, spec in (("helix", self.helix_selector), ("loop", self.loop_selector))
            if spec not in (None, "None")
        }
        for context, mask in masks.items():
            for name, proto in protomers.items():
                if name not in mask or np.asarray(mask[name]).shape != (proto.length,):
                    raise ValueError(f"MotifBreaker {context} Selector does not map to protomer {name!r}")
        excluded = prepare_exclude_sites(
            self.position_selector, evaluation_scores, protomers, runtime_config=runtime_config,
            mutator_alias=getattr(self, "alias", self.name),
        )
        if not any(
            np.any(mask[name] & proto.mutable_mask)
            for mask in masks.values() for name, proto in protomers.items()
            if proto.type in MutableTypes
        ):
            self._skip_empty(runtime_config, "helix/loop Selectors have no editable positions")
        if not getattr(evaluation_scores.complex_poses, "poses", None):
            raise ValueError(
                "MotifBreaker requires coordinate-backed poses for secondary structure; "
                "cannot infer empty targets"
            )
        secstruct_map = _proto_secstruct_map(evaluation_scores.complex_poses)
        targets: Dict[str, List[MotifTarget]] = {p: [] for p in protomers.keys()}
        if "helix" in masks:
            helix_context_masks = self._context_masks_from_ss(
                protomers,
                secstruct_map,
                target_ss="H",
                selector_masks=masks["helix"],
            )
            self._collect_targets(
                targets,
                protomers,
                masks["helix"],
                helix_context_masks,
                min_run=self.helix_min_run,
                motif=self.helix_break_motif,
                context="helix",
            )
        if "loop" in masks:
            self._collect_targets(
                targets,
                protomers,
                masks["loop"],
                self._context_masks_from_ss(
                    protomers,
                    secstruct_map,
                    target_ss="L",
                    selector_masks=masks["loop"],
                ),
                min_run=self.loop_min_run,
                motif=self.loop_break_motif,
                context="loop",
                require_proline=True,
            )

        editable = False
        for name, found in targets.items():
            for target in found[: self.max_targets_per_proto]:
                for position, residue in enumerate(target.motif, target.start):
                    if protomers[name].sequence[position] == residue:
                        continue
                    if position in excluded[name]:
                        raise ValueError(
                            f"MotifBreaker {getattr(self, 'alias', self.name)!r}: centered {target.context} "
                            f"motif edits {name}:{position + 1} outside Position Selector; "
                            "cannot move or trim the motif without changing its definition"
                        )
                    editable = True
        if not editable:
            self._skip_empty(runtime_config, "no editable motif targets satisfy the helix/loop criteria")
        return {"motif_targets": targets}

    def _skip_empty(self, runtime, reason):
        ctx = resolve_runtime_context()
        stage = getattr(ctx.components.stage_manager, "current_stage", None)
        message = (
            f"Skipping Mutator {getattr(self, 'alias', self.name)!r} in stage {stage!r}, "
            f"step {(runtime or {}).get('step', ctx.current_run_state.step)}: {reason}; "
            "continuing with subsequent Mutators."
        )
        logging.warning(message)
        raise EmptyMutationSelection(message)

    def prepare_mutation_output(
        self,
        mutation_output,
        protomers,
        evaluation_scores,
        runtime_config,
        *,
        mutation_manager=None,
    ):
        targets: Dict[str, List[MotifTarget]] = mutation_output.get("motif_targets", {})
        planned_mutations: List[tuple[str, tuple[int, str, str, float, float]]] = []
        total_mutations_allowed = (
            None if self.max_mutations is None else int(self.max_mutations)
        )
        if mutation_manager is not None:
            total_mutations_allowed = self.n_mutations(maximum=total_mutations_allowed)
        reserved = set()
        for proto_name, proto_targets in targets.items():
            protomer = protomers.get(proto_name)
            if protomer is None or protomer.type not in MutableTypes:
                continue
            for target in proto_targets[: self.max_targets_per_proto]:
                if total_mutations_allowed is not None and len(planned_mutations) >= total_mutations_allowed:
                    break
                new_mutations = self._build_segment_mutations(protomer, target)
                if not new_mutations:
                    continue
                if total_mutations_allowed is not None:
                    remaining_budget = total_mutations_allowed - len(planned_mutations)
                    if remaining_budget <= 0:
                        break
                    if len(new_mutations) > remaining_budget:
                        if mutation_manager is not None:
                            continue
                        new_mutations = new_mutations[:remaining_budget]
                if mutation_manager is not None:
                    sites = set()
                    for segment_name, edit in new_mutations:
                        segment = mutation_manager.segments[segment_name]
                        site = (id(segment), edit[0])
                        if (segment.is_fixed or edit[0] in (segment.ptm_dict or {})
                                or any(current[0] == edit[0] for current in segment.mutations or ())):
                            break
                        sites.add(site)
                    if len(sites) != len(new_mutations) or sites & reserved:
                        continue
                    reserved.update(sites)
                planned_mutations.extend(new_mutations)
                if total_mutations_allowed is not None and len(planned_mutations) >= total_mutations_allowed:
                    break
        if planned_mutations:
            limit = (
                len(planned_mutations)
                if total_mutations_allowed is None
                else min(len(planned_mutations), total_mutations_allowed)
            )
            manager = resolve_runtime_context().design_state.segment_manager if mutation_manager is None else mutation_manager
            manager.add_mutations(
                planned_mutations,
                limit,
            )
        return mutation_output if mutation_manager is None else total_mutations_allowed

    def _collect_targets(
        self,
        targets: Dict[str, List[MotifTarget]],
        protomers,
        selector_masks,
        context_masks,
        min_run: int,
        motif: str,
        context: str,
        require_proline: bool = False,
    ) -> None:
        motif_len = len(motif)
        if motif_len == 0:
            return
        for proto_name, mask in selector_masks.items():
            protomer = protomers.get(proto_name)
            if protomer is None or protomer.type not in MutableTypes:
                continue
            mutable_mask = protomer.mutable_mask
            context_mask = context_masks.get(
                proto_name, np.zeros_like(mask, dtype=bool)
            )
            if context_mask.shape != (protomer.length,):
                raise ValueError(f"MotifBreaker secondary-structure mask does not map to {proto_name!r}")
            runs = self._find_runs(
                np.logical_and(context_mask, mutable_mask),
                min_run,
            )
            for start, end in runs:
                if (end - start) < motif_len:
                    continue
                if not mask[start:end].any():
                    continue
                if require_proline and not self._passes_proline_threshold(
                    protomer.sequence[start:end],
                    self.proline_loop_fraction,
                ):
                    continue
                center_start = start + (end - start - motif_len) // 2
                target = MotifTarget(
                    proto=proto_name,
                    start=center_start,
                    length=motif_len,
                    motif=motif,
                    context=context,
                )
                targets[proto_name].append(target)

    @staticmethod
    def _find_runs(mask: np.ndarray, min_run: int) -> List[tuple[int, int]]:
        runs = []
        start = None
        for idx, flag in enumerate(mask):
            if flag and start is None:
                start = idx
            elif not flag and start is not None:
                if idx - start >= min_run:
                    runs.append((start, idx))
                start = None
        if start is not None and len(mask) - start >= min_run:
            runs.append((start, len(mask)))
        return runs

    @staticmethod
    def _passes_proline_threshold(segment: str, threshold: float) -> bool:
        if not segment:
            return False
        prolines = segment.count("P")
        return prolines / len(segment) >= threshold

    def _build_segment_mutations(self, protomer, target: MotifTarget):
        mutations = []
        remaining = target.length
        motif_chars = list(target.motif)
        for offset in range(target.length):
            global_pos = target.start + offset
            seg_name, seg_idx = self._map_global_to_segment(protomer, global_pos)
            if seg_name is None:
                continue
            segment = resolve_runtime_context().design_state.segments[seg_name]
            current_res = segment.sequence[seg_idx]
            new_res = motif_chars[offset % len(motif_chars)]
            if current_res == new_res:
                continue
            priority = 2.5 if target.context == "helix" else 2.0
            mutations.append(
                (
                    seg_name,
                    (seg_idx, current_res, new_res, priority, 0.0),
                )
            )
        return mutations

    @staticmethod
    def _map_global_to_segment(protomer, global_pos: int):
        for name, seg_slice in zip(protomer.components, protomer.components_slices):
            if seg_slice.start <= global_pos < seg_slice.stop:
                return name, global_pos - seg_slice.start
        return None, None

    def _context_masks_from_ss(
        self, protomers, proto2ss, target_ss: str, *, selector_masks=None
    ) -> Dict[str, np.ndarray]:
        masks = {}
        for proto_name, protomer in protomers.items():
            length = protomer.length
            ss_strings = proto2ss.get(proto_name, [])
            if not ss_strings:
                if selector_masks is not None and np.any(selector_masks[proto_name] & protomer.mutable_mask):
                    raise ValueError(
                        f"MotifBreaker has no secondary-structure mapping for selected protomer {proto_name!r}"
                    )
                masks[proto_name] = np.zeros(length, dtype=bool)
                continue
            per_chain = []
            for ss in ss_strings:
                if len(ss) != length:
                    raise ValueError(
                        f"MotifBreaker secondary structure does not map to {proto_name!r}: {len(ss)} vs {length}"
                    )
                arr = np.zeros(length, dtype=bool)
                for idx, char in enumerate(ss[:length]):
                    if char == target_ss:
                        arr[idx] = True
                per_chain.append(arr)
            masks[proto_name] = np.any(per_chain, axis=0)
        return masks
