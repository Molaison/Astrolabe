"""One Trial's bounded, step-seeded FIFO of detached native draws.

The controller alone binds/invalidates generations and applies draws. A worker
may inspect frozen parent geometry but never the Trial, Evaluator or Segment
manager. Speculative suffixes are reproducible; only dispatched sequences and
the immutable geometry bank belong to the scientific checkpoint.
"""
from contextlib import ExitStack
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.mutators.proposal_supply_buffer import AsyncProposalPrefetcher


@dataclass(frozen=True)
class DrawBinding:
    window: "ParentDrawWindow"
    parent: str
    step: int
    stop: int
    depth: int
    seed_for: Callable[[int], int]


class ParentDrawWindow:
    def __init__(self, publish):
        self.publish = publish
        self.buffer = None
        self.key = None
        self.path = None
        self.generation = 0
        self.next_step = None
        self.metadata = {}
        self.resources = ExitStack()
        self.last_claim = None
        self.failure = None
        self.stop = None

    def _status(self, state, **extra):
        self.publish(self.path, {**self.metadata, "state": state, **extra})

    def invalidate(self, reason):
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None
            self.resources.close()
            self._status("invalidated", reason=reason,
                         **({"producer_error": str(self.failure)} if self.failure is not None else {}))
            if self.failure is not None:
                raise self.failure
        self.key = None

    def warm(self, binding, *, key, factory, directory):
        if self.key == (binding.parent, key) and self.next_step == binding.step:
            return
        self.invalidate("parent_or_draw_context_changed")
        self.generation += 1
        self.key = (binding.parent, key)
        self.path = Path(directory) / "pool-readiness.json"
        self.stop = binding.stop
        self.next_step = binding.step
        self.metadata = {"generation": self.generation, "parent_identity": binding.parent,
                         "first_step": binding.step, "capacity": binding.depth, "workers": 1}
        self._status("rebuild" if self.generation > 1 else "generating")
        draw = None

        def produce(_key, step):
            nonlocal draw
            try:
                if draw is None:
                    self._status("generating")
                    draw = factory(self.resources)
                result = draw(binding.seed_for(step))
            except ProposalInfeasible as rejected:
                # An attempt limit is not a proof of pool exhaustion.
                state = ("sampling_limit" if rejected.reason == "vdm_ligand_sampling_limit"
                         else "exhausted")
                self._status(state, step=step, reason=rejected.reason)
                result = (rejected.reason, str(rejected))
                return (False, result), step + 1
            except BaseException as error:
                self.failure = error
                self._status("failed", step=step, error=str(error))
                raise
            self._status("ready", step=step)
            return (True, result), step + 1

        self.buffer = AsyncProposalPrefetcher(
            rng_stepper=produce, initial_rng_state=lambda *_: binding.step,
            batch_size=1, max_buffer_size=binding.depth, draw_limit=binding.stop - binding.step,
        )
        self.buffer.warm(binding.parent)

    def claim(self, binding, **kwargs):
        self.warm(binding, **kwargs)
        before = self.buffer.telemetry()
        try:
            ok, payload = self.buffer.next_proposal(binding.parent)
        except BaseException:
            self.failure = None  # the claim itself delivers this failure
            raise
        after = self.buffer.telemetry()
        self.last_claim = {"step": binding.step, "ready": after.buffer_hits > before.buffer_hits,
                           "wait_ns": after.starvation_wait_ns - before.starvation_wait_ns}
        self.next_step += 1
        if not ok:
            raise ProposalInfeasible(*payload)
        return payload

    def readiness(self):
        """Scheduler view of the actual next FIFO draw, not the newest completion."""
        buffer = self.buffer
        if buffer is None:
            return {"state": "unbound", "ready_depth": 0, "claimable": False}
        head, error, depth, in_flight = buffer.front()
        if head is not None:
            ok, payload = head
            state = ("ready" if ok else "sampling_limit" if payload[0] == "vdm_ligand_sampling_limit"
                     else "exhausted")
        elif error is not None:
            state = "failed"
        else:
            state = "budget_complete" if self.next_step == self.stop else "generating"
        return {**self.metadata, "state": state, "step": self.next_step,
                "claimable": state == "ready", "ready_depth": depth, "in_flight": in_flight}

    def telemetry(self):
        return None if self.buffer is None else {
            **self.metadata, **self.buffer.telemetry().to_dict(),
        }
