"""Static model ownership rules for configured native refinement."""
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluatorIsolation:
    model_sharing: tuple[str, ...]
    daemon_owner: str

    def describe(self) -> str:
        modes = ", ".join(self.model_sharing)
        return f"isolated model_sharing supports {modes}, with a {self.daemon_owner} daemon owner"


_EVALUATOR_ISOLATION = {
    # Daemon requests can attach to the existing resident registry. Host
    # preparation is bounded; DirectKernel still serializes device execution.
    "bioemu2": EvaluatorIsolation(("replicated", "shared"), "private or registry-attached"),
}


def evaluator_isolation(kind: str) -> EvaluatorIsolation | None:
    return _EVALUATOR_ISOLATION.get(kind)


def refinement_model_sharing(execution: Mapping) -> tuple[str, str, int]:
    if not isinstance(execution, Mapping):
        raise ValueError("search.execution must be a mapping")
    mode = str(execution.get("mode", "serial"))
    if mode not in {"serial", "isolated"}:
        raise ValueError("search.execution.mode must be 'serial' or 'isolated'")
    sharing = str(execution.get("model_sharing", "shared" if mode == "isolated" else "replicated"))
    if sharing not in {"replicated", "shared"}:
        raise ValueError("search.execution.model_sharing must be replicated or shared")
    if mode == "serial" and sharing != "replicated":
        raise ValueError("search.execution.model_sharing='shared' requires search.execution.mode='isolated'")
    score_queue_size = execution.get("score_queue_size", 0)
    if type(score_queue_size) is not int or score_queue_size < 0:
        raise ValueError("search.execution.score_queue_size must be a nonnegative integer")
    return mode, sharing, score_queue_size


def validate_evaluator_isolation(
    execution: Mapping, *, alias: str, kind: str, options: Mapping | None = None,
) -> str | None:
    capability = evaluator_isolation(kind)
    if capability is None:
        return None
    mode, sharing, score_queue_size = refinement_model_sharing(execution)
    if mode != "isolated":
        return None
    description = f"evaluator.evaluator_terms.{alias} ({kind}) {capability.describe()}"
    if score_queue_size and "shared" not in capability.model_sharing:
        raise ValueError(
            f"search.execution.score_queue_size requires shared models. {description}. "
            "Set search.execution.score_queue_size=0 and use "
            "search.execution.model_sharing='replicated'."
        )
    if sharing not in capability.model_sharing:
        raise ValueError(
            f"search.execution.model_sharing={sharing!r} is unsupported. {description}. "
            "Set search.execution.model_sharing='replicated'."
        )
    if kind == "bioemu2" and sharing == "shared":
        settings = options or {}
        model_mode = settings.get("execution") or settings.get("execution_mode") or "daemon"
        if model_mode != "daemon":
            raise ValueError(
                f"evaluator.evaluator_terms.{alias}: shared BioEmu2 models require "
                "execution_mode='daemon'; subprocess requests cannot attach to the resident owner"
            )
    return description
