"""ProposalPrefetch's typed adapter to the ordinary Runtime journal."""

from dataclasses import dataclass
from contextvars import ContextVar

from astrolabe.design.operations import operation
from astrolabe.design.store import design_codec
from astrolabe.design.types import key_for

from .proposal_contract import AliasProposal


@dataclass(frozen=True)
class PrefetchCall:
    parent_digest: str
    alias: str
    budget: int
    count: int
    seed: int
    input_digest: str
    proposal_request_id: str


class PrefetchJournal:
    """The CPU worker owns transport; Runtime alone records attempt transitions."""

    def __init__(self, identity):
        self.operation = operation(
            "native_proposal_prefetch", PrefetchCall, dict, self._produce,
            version="ordinary-prefetch/v1", model_identity=identity,
            paid_boundary="native_proposal_prefetch", result_codec=design_codec,
        )
        self.runtime = None
        self._producer = ContextVar("trajectory_prefetch_producer")

    @staticmethod
    def plan(step, parent_digest, requests):
        work = f"proposal-prefetch/{step:06d}/{parent_digest}"
        return work, tuple(key_for((work, index, request.input_digest)).digest[:32]
                           for index, request in enumerate(requests))

    def _produce(self, request):
        result = self._producer.get()()
        if (result.alias, result.budget) != (request.alias, request.budget) or not result.requests:
            raise ValueError("CPU proposal response differs from its frozen prefetch request")
        return {
            "receipts": list(result.requests),
            "samples": [[[name, position, residue] for (name, position), residue in sample.items()]
                        for sample in result.samples],
        }

    def execute(self, work, index, request, client, dispatch, proposal_id, *, send=True):
        token = self._producer.set(lambda: request.dispatch(client, dispatch, proposal_id))
        try:
            result = self.runtime.call_detached(
                f"alias/{index}", self.operation, PrefetchCall(work.rsplit("/", 1)[-1],
                                                              **request.receipt(proposal_id)),
                work_id=work, seed=request.seed, dispatch=send,
            )
        finally:
            self._producer.reset(token)
        if result is None:
            return None
        samples = tuple({(name, position): residue for name, position, residue in sample}
                        for sample in result["samples"])
        return AliasProposal(request.alias, request.budget, samples, requests=tuple(result["receipts"]))
