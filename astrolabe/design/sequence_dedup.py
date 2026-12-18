"""Pre-evaluation duplicate handling for one ordinary sequential trajectory."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, replace
import logging
from typing import TYPE_CHECKING

from astrolabe.config.mutator_config import LIGANDMPNN_RUNNER_TYPES, SequenceDedupPolicy
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.design.decision_maker import Decisions, pending_sequences
from astrolabe.mutators.proposal_supply_buffer import derive_proposal_seed

if TYPE_CHECKING:
    from .native_mutation import MutationStepRequest, MutationStepResult


SequenceSignature = tuple[tuple[str, str], ...]


@contextmanager
def _retry_sampling(request: MutationStepRequest, seed: int, boost: float):
    from astrolabe.runtime.model_execution import (
        capture_random_state, restore_random_state, seeded_random_state,
    )

    # The evaluator and Metropolis draws continue from the first proposal.
    with ExitStack() as stack:
        stack.callback(restore_random_state, capture_random_state())
        restore_random_state(seeded_random_state(seed))
        request.runtime_config.update(seed=seed, proposal_seed=seed)
        for mutator in request.mutators:
            if getattr(mutator, "proposal_kind", None) not in LIGANDMPNN_RUNNER_TYPES:
                continue
            runner = mutator.runner
            if hasattr(runner, "seed"):
                stack.callback(setattr, runner, "seed", runner.seed)
                runner.seed = seed
            if boost:
                stack.callback(setattr, runner, "temperature", runner.temperature)
                runner.temperature = float(runner.temperature) + boost
        yield


@dataclass
class SequenceDeduplication:
    seen_sequences: set[SequenceSignature]
    duplicate_resamples: int = 0
    saved_evaluations: int = 0
    duplicate_exhausted: int = 0

    @classmethod
    def from_decisions(cls, decisions: Decisions, **totals) -> SequenceDeduplication:
        # Unscored infeasible attempts are not observations. Assessments retain
        # individual observations even when a stage reassesses the same step.
        seen = {tuple(sorted(decisions.sequences[step].items())) for step in decisions.scores}
        seen.update(tuple(sorted(row.sequences.items())) for row in decisions.assessments
                    if row.weighted_score is not None)
        return cls(seen, **totals)

    def totals(self) -> dict[str, int]:
        return dict(duplicate_resamples=self.duplicate_resamples,
                    saved_evaluations=self.saved_evaluations,
                    duplicate_exhausted=self.duplicate_exhausted)

    def propose(self, request: MutationStepRequest, policy: SequenceDedupPolicy,
                run_seed: int) -> MutationStepResult | None:
        """Return the ordinary result or None when every draw was a duplicate."""
        from .native_mutation import execute_mutation, finalize_mutation_stack

        parent = (request.step, request.accepted_revision, tuple(sorted(pending_sequences().items())))
        runtime = request.runtime_config
        retries = saved = 0
        action = "error"
        try:
            while True:
                # Each stack owns its transient bindings and selector ledgers.
                # Keep the shared Segment and Scores objects, not a deep copy.
                attempt = replace(request, runtime_config=runtime.copy())
                if retries:
                    # Zero requests an unseeded draw from NA-MPNN.
                    seed = derive_proposal_seed(run_seed, parent, retries, salt="sequence_dedup") % 2**32 or 1
                    with _retry_sampling(attempt, seed, retries * policy.temperature_boost_step):
                        result = execute_mutation(attempt)
                else:
                    result = execute_mutation(attempt)
                if result.rejection is not None or tuple(sorted(pending_sequences().items())) not in self.seen_sequences:
                    # Publish only the final attempt's outputs. Visibility and
                    # seed overrides are inputs, not defaults for the next step.
                    outputs = attempt.runtime_config
                    for key in ("mutator_stack_pre_update", "seed", "proposal_seed"):
                        if key in runtime:
                            outputs[key] = runtime[key]
                        else:
                            outputs.pop(key, None)
                    runtime.clear()
                    runtime.update(outputs)
                    action = "continue"
                    return result
                saved += 1
                finalize_mutation_stack(attempt.runtime_config, accepted=False)
                resolve_runtime_context().design_state.segment_manager.clear_mutations()
                if retries == policy.max_resample_attempts:
                    runtime["step"] = request.step
                    action = policy.on_exhausted
                    return None
                retries += 1
        finally:
            self._audit(request.step, retries, saved, action)

    def _audit(self, step: int, retries: int, saved: int, action: str) -> None:
        exhausted = int(action in ("skip", "stop"))
        self.duplicate_resamples += retries
        self.saved_evaluations += saved
        self.duplicate_exhausted += exhausted
        logging.log(
            logging.WARNING if exhausted else logging.INFO,
            "step=%s event=%s action=%s duplicate_resamples=%d saved_evaluations=%d "
            "duplicate_exhausted=%d total_duplicate_resamples=%d total_saved_evaluations=%d "
            "total_duplicate_exhausted=%d",
            step, "duplicate_exhausted" if exhausted else "sequence_dedup",
            action, retries, saved, exhausted,
            self.duplicate_resamples, self.saved_evaluations, self.duplicate_exhausted,
        )
