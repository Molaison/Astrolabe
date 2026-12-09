from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable
from copy import deepcopy
import inspect
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from astrolabe.core.folding_input import CoreInput, snapshot_folding_inputs
from astrolabe.evaluators.contract import (
    ConditionReceipt,
    CoreEvaluation,
    EvaluationDispatchContext,
    CoreProjectionRejected,
    EvaluationRequest,
    EvaluatorContract,
    StatePrediction,
    UnsupportedCondition,
    populated_input_fields,
    reset_evaluation_dispatch,
    set_evaluation_dispatch,
    validate_condition_scope,
)
from astrolabe.evaluators.async_io import (
    get_default_writer,
    parallel_map_ordered,
    wait_for_path,
)
from astrolabe.evaluators.worker_pool import resolve_workers_per_gpu
from astrolabe.profiling import span, stage_span


class Evaluator:
    core_contract: EvaluatorContract | None = None
    # Opt in only for evaluators that can read a staged sibling without
    # changing RNG or model state needed by the live trajectory.
    supports_candidate_input_preparation = False

    def __init__(self, *args, **kwargs):
        pass

    def evaluate_core(self, request: EvaluationRequest, *, sample_directory: Path | None = None) -> CoreEvaluation:
        """Project all states before dispatch. Never silently discard a condition."""
        return self._evaluate_core(request, sample_directory=sample_directory)

    def evaluate_for_sample_loss(self, request: EvaluationRequest):
        """Evaluate once and carry same-sample evidence to the live LossEngine."""
        from astrolabe.evaluators.evidence import bind_sample_loss_evidence, observe_evaluation_inputs

        observations = observe_evaluation_inputs(request.inputs)
        coordinates = TemporaryDirectory(prefix="astrolabe-sample-loss-")
        try:
            core = self._evaluate_core(request, sample_directory=Path(coordinates.name))
            return bind_sample_loss_evidence(core, observations, coordinates=coordinates)
        except BaseException:
            coordinates.cleanup()
            raise

    def _evaluate_core(
        self, request: EvaluationRequest, *, sample_directory: Path | None = None,
        evaluate_projected=None,
    ) -> CoreEvaluation:
        if (not isinstance(request, EvaluationRequest)
                or not isinstance(request.request_id, str) or not request.request_id):
            raise ValueError("Expected an EvaluationRequest with a request ID")
        contract = self.core_contract
        if contract is None:
            raise NotImplementedError(f"{type(self).__name__} has no unified evaluator contract")
        source = snapshot_folding_inputs(request.inputs)
        inputs = {}
        receipts = []
        for state, fold in source.items():
            if not isinstance(state, str) or not isinstance(fold, CoreInput):
                raise TypeError("Evaluation inputs must map state names to CoreInput")
            if not state or state in {".", ".."} or any(char in state for char in ("/", "\\", "\x00")):
                raise ValueError(f"Evaluation state name is not one path component: {state!r}")
            if contract.inputs is not None:
                unsupported = populated_input_fields(fold) - contract.inputs
                if unsupported:
                    names = ", ".join(sorted(field.value for field in unsupported))
                    raise UnsupportedCondition(f"{type(self).__name__} {state}: unsupported input fields: {names}")
            projected = replace(fold, conditions=())
            for index, condition in enumerate(fold.conditions):
                try:
                    if condition.feature not in contract.conditions:
                        raise UnsupportedCondition("not declared by the evaluator")
                    try:
                        validate_condition_scope(fold, condition.value)
                    except ValueError as error:
                        raise ValueError(
                            f"{type(self).__name__} {state} condition {index} ({condition.feature.value}): {error}"
                        ) from error
                    projected = self._project_core_condition(state, projected, condition.value)
                    if not isinstance(projected, CoreInput):
                        raise TypeError("A projected condition must return CoreInput")
                except UnsupportedCondition as error:
                    message = f"{type(self).__name__} {state} condition {index} ({condition.feature.value}): {error}"
                    if condition.required:
                        raise CoreProjectionRejected(message) from error
                    receipts.append(ConditionReceipt(state, index, condition.feature, "skipped", str(error)))
                else:
                    receipts.append(ConditionReceipt(state, index, condition.feature, "projected"))
            inputs[state] = projected
        dispatch = EvaluationDispatchContext(request, source)
        token = set_evaluation_dispatch(dispatch)
        try:
            with span("evaluator.core_request", backend=type(self).__name__, request_id=request.request_id):
                runtime_config = deepcopy(dict(request.runtime_config))
                if evaluate_projected is not None:
                    scores, predictions = evaluate_projected(inputs, runtime_config)
                elif sample_directory is None:
                    scores, predictions = self._evaluate_core_projected(inputs, runtime_config)
                else:
                    scores, predictions = self._evaluate_core_projected_for_sample_loss(
                        inputs, runtime_config, sample_directory,
                        conditioned=any(fold.conditions for fold in source.values()),
                    )
        finally:
            reset_evaluation_dispatch(token)
        from astrolabe.evaluators.scores import Scores

        if not isinstance(scores, Scores) or set(scores.names) != set(inputs):
            raise ValueError("Evaluator did not return Scores for the requested states")
        predictions = tuple(predictions)
        if (
            not all(isinstance(prediction, StatePrediction) for prediction in predictions)
            or len({prediction.state for prediction in predictions}) != len(predictions)
            or any(prediction.state not in inputs for prediction in predictions)
        ):
            raise ValueError("Evaluator returned unexpected or duplicate prediction states")
        producer = str(getattr(self, "alias", None) or type(self).__name__)
        scores.bind_producer(producer, request.request_id)
        scores.bind_predictions(predictions, producer=producer, request_id=request.request_id)
        return CoreEvaluation(
            request.request_id, scores, predictions, tuple(receipts), dispatch.receipts,
        )

    def _project_core_condition(self, state, fold, value):
        """Translate one condition without dispatching the model."""
        raise UnsupportedCondition("no projection is implemented")

    def _evaluate_core_projected(self, inputs, runtime_config, *, observe_output=None):
        """Adapters provide sample evidence only when native identity is known."""
        method = self.evaluate
        if observe_output is not None and "observe_output" in inspect.signature(method).parameters:
            output = method(inputs, runtime_config, observe_output=observe_output)
        else:
            output = method(inputs, runtime_config)
        return output, ()

    def _evaluate_core_projected_for_sample_loss(self, inputs, runtime_config, sample_directory, *, conditioned):
        """Use published Core coordinates unless the adapter can retain more."""
        return self._evaluate_core_projected(inputs, runtime_config)

    def evaluate(self, inputs=None, runtime_config=None, *, observe_output=None):
        # Legacy/native call sites still enter through evaluate(). Ensure Core
        # conditions use the same validate-project-dispatch boundary everywhere.
        if isinstance(inputs, dict) and any(
            isinstance(fold, CoreInput) and fold.conditions for fold in inputs.values()
        ):
            from astrolabe.evaluators.contract import EvaluationRequest

            def evaluate_projected(projected, config):
                method = self._evaluate_core_projected
                if "observe_output" in inspect.signature(method).parameters:
                    return method(projected, config, observe_output=observe_output)
                return method(projected, config)

            return self._evaluate_core(
                EvaluationRequest(inputs, runtime_config or {}),
                evaluate_projected=evaluate_projected,
            ).scores
        # Facade work can include RPC, features and output conversion. Keep it
        # distinct from the native evaluator's prepare/infer/finalize stages.
        backend = type(self).__name__
        with self._stage_span("prepare"):
            input_feat = self.prepare_input(inputs, runtime_config)
        with self._stage_span("infer"):
            output = self.run_function(input_feat)
        with self._stage_span("postprocess"):
            std_output = self.prepare_output(output, inputs, runtime_config)
        from astrolabe.evaluators.scores import Scores

        if isinstance(std_output, Scores):
            std_output.bind_producer(str(getattr(self, "alias", None) or backend))
        if observe_output is not None:
            observe_output(self, output, inputs, std_output)
        return std_output

    def _stage_span(self, stage: str, **attrs):
        """Return a shallow/deep profiling span for one framework stage.

        ``stage_span`` records low-overhead shallow telemetry whenever a
        ``StageRecorder`` is active and automatically attaches deep hotspot
        capture when ``ASTROLABE_PROFILE_DEEP`` selects this stage. Stages use
        the canonical ``evaluator.<stage>`` names shared by every backend.
        """
        return stage_span(
            "evaluator",
            stage,
            alias=getattr(self, "alias", None),
            backend=type(self).__name__,
            **attrs,
        )

    @staticmethod
    def _artifact_writer():
        """Return the process-default async artifact writer."""
        return get_default_writer()

    @staticmethod
    def _wait_for_artifact(path: str | Path) -> None:
        """Block until a pending async write/copy targeting ``path`` completes."""
        wait_for_path(path)

    @staticmethod
    def _parallel_map(fn: Callable[[object], object], items: Iterable[object], *, max_workers: int | None = None):
        """Deterministic concurrent map for independent per-sample post-processing."""
        return parallel_map_ordered(fn, items, max_workers=max_workers)

    @staticmethod
    def _resolve_workers(workers_per_gpu: int | None = None) -> int:
        """Resolve the opt-in single-GPU multi-slot worker count (default 1)."""
        return resolve_workers_per_gpu(workers_per_gpu)

    def _map_concurrent(
        self,
        fn: Callable[[object], object],
        items: Iterable[object],
        *,
        workers_per_gpu: int | None = None,
        device: str = "cuda:0",
    ) -> list[object]:
        """Run independent units across ``workers_per_gpu`` isolated GPU slots.

        With ``workers_per_gpu=1`` this is a plain ordered loop. The base class
        has no model-isolation contract, so callers cannot multiply one bound
        function across slots that share its model and RNG state.
        """
        seq = list(items)
        workers = self._resolve_workers(workers_per_gpu)
        if workers <= 1 or len(seq) <= 1:
            return [fn(item) for item in seq]
        raise ValueError(
            f"{type(self).__name__} has no isolated slot-worker contract for workers_per_gpu={workers}"
        )

    def debug_cache_identity(self):
        """Return complete stateless-call configuration, or decline debug reuse.

        An override promises no hidden native state or external effects need
        advancing when the raw result is reused. RNG-consuming calls are also
        excluded by the cache owner. This does not grant durable recovery.
        """
        return None

    def shutdown(self):
        from astrolabe.evaluators.utils import shutdown_model_handles

        shutdown_model_handles(
            getattr(self, "model_runner", None),
            getattr(self, "model_runners", None),
            getattr(self, "runner", None),
            getattr(self, "_model", None),
        )

    @abstractmethod
    def run_function(self, input_feat):
        pass

    @abstractmethod
    def prepare_input(self, inputs, runtime_config): ...

    @abstractmethod
    def prepare_output(self, output, inputs, runtime_config): ...
