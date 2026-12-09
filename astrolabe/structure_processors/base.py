import importlib
import logging
import os
import tempfile
import random
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Optional
from omegaconf import OmegaConf

from astrolabe.core.runtime_context import (
    bind_runtime_context,
    resolve_runtime_context,
)
from astrolabe.runtime.runtime_support import ResourceOwner
from astrolabe.design.operations import OperationOwner
from astrolabe.utils.log_events import event_span, log_event
from astrolabe.config.predocker_config import (
    merge_predocker_config, predocker_implementation, validate_predocker_options,
)
from astrolabe.mutators.state_protocol import (
    ScientificState, digest, fields, natural, file_reference, validate_reference,
)
from astrolabe.structure_processors.delivery import (
    PredockerInvocation, PredockerResult, StructureDelivery, verify_score_structure_inputs,
)

_PROPOSAL_SCORE_CONTEXT = ContextVar("predocker_proposal_score_context", default=None)


@contextmanager
def proposal_condition_scores(scores):
    """Bind the accepted/base observation without fabricating a Decision."""
    token = _PROPOSAL_SCORE_CONTEXT.set(scores)
    try:
        yield
    finally:
        _PROPOSAL_SCORE_CONTEXT.reset(token)


logger = logging.getLogger(__name__)


class StructureProcessorRegistry(OperationOwner):
    """
    Registry for coordinate-processing implementations.
    Stable configuration identifiers select docking, alignment or rescue classes.
    """

    _registry: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, predocker_class: type):
        """Register a structure processor under a stable configuration key."""
        if not issubclass(predocker_class, StructureProcessor):
            raise ValueError(
                f"Class {predocker_class.__name__} must inherit from StructureProcessor"
            )
        cls._registry[name] = predocker_class
        logging.info(f"Registered predocker: {name} -> {predocker_class.__name__}")

    @classmethod
    def get(cls, name: str, *, options: Mapping | None = None) -> type:
        """Resolve a structure processor by its configuration key."""
        name = predocker_implementation(name, options or {})
        if name not in cls._registry:
            # Lazy-import predocker modules on demand to keep CLI startup fast.
            module = _PREDOCKER_TYPE_TO_MODULE.get(name)
            if module is not None:
                importlib.import_module(module)

        if name not in cls._registry:
            raise KeyError(f"Predocker '{name}' not found in registry")
        return cls._registry[name]

    @classmethod
    def list_available(cls) -> list:
        """List registered structure-processor configuration keys."""
        return list(cls._registry.keys())


def initialize_predockers(
    predocker_args,
    *,
    resource_owner: ResourceOwner | None = None,
    runtime_context: Any = None,
):
    owner = resource_owner if resource_owner is not None else ResourceOwner()
    with bind_runtime_context(runtime_context) as ctx:
        components = ctx.components
        components.predockers = {}
        try:
            predocker_terms = predocker_args.get("predocker_terms") or {}
            enabled = predocker_args.get("enabled_aliases")
            if enabled is None:
                enabled = list(predocker_terms)
            planned = []
            for alias in enabled:
                config = predocker_terms.get(alias)
                if config is None:
                    raise ValueError(f"Predocker alias {alias!r} is undefined or disabled")
                merged = merge_predocker_config(predocker_args, config)
                kwargs = OmegaConf.to_container(merged, resolve=True)
                kind = str(kwargs.get("_type", "")).strip()
                implementation = predocker_implementation(kind, kwargs)
                validate_predocker_options(implementation, kwargs)
                predocker_class = StructureProcessorRegistry.get(kind, options=kwargs)
                planned.append((alias, predocker_class, kwargs))
            for alias, predocker_class, kwargs in planned:
                predocker = predocker_class(**kwargs)
                if getattr(predocker, "_runtime_context", None) is None:
                    predocker._runtime_context = ctx
                owner.add(predocker, f"predockers.{alias}")
                setattr(predocker, "alias", str(alias))
                components.predockers[alias] = predocker
        except BaseException:
            components.predockers.clear()
            while True:
                try:
                    owner.close()
                    break
                except BaseException:
                    logging.exception("Failed to clean up resources after construction error")
            raise


def run_nested_predocker_on_structures(
    predocker_names,
    structures: Mapping[str, str | Path],
    *,
    runtime_context: Any = None,
) -> dict[str, Path]:
    """Apply configured processors in order; both input and output are structures."""
    return _transform_structure_chain(
        predocker_names,
        structures,
        runtime_context=runtime_context,
    )[0]


def run_nested_predocker_on_structures_result(
    predocker_names,
    structures: Mapping[str, str | Path],
    *,
    runtime_context: Any = None,
) -> PredockerResult:
    """Return each assembly's ordered deliveries from the public structure chain."""
    return _transform_structure_chain(
        predocker_names,
        structures,
        runtime_context=runtime_context,
    )[1]


def _transform_structure_chain(predocker_names, structures, *, runtime_context: Any = None):
    paths = {assembly: Path(path) for assembly, path in structures.items()}
    if isinstance(predocker_names, str):
        predocker_names = [predocker_names]
    with bind_runtime_context(runtime_context) as ctx:
        predockers = ctx.components.predockers
        records = []
        for alias in predocker_names:
            try:
                result = predockers[alias].transform_result(paths)
            except Exception as error:
                error.predocker_records = (*records, *getattr(error, "predocker_records", ()))
                raise
            paths = result.verified_paths(input_role="structures")
            records.extend(result.records)
        return paths, PredockerResult(tuple(records))


def _current_stage_name(runtime_context: Any = None) -> str | None:
    try:
        stage_manager = resolve_runtime_context(runtime_context).components.stage_manager
    except RuntimeError:
        return None
    if stage_manager is None:
        return None
    return getattr(stage_manager, "current_stage", None)


def _current_step(runtime_context: Any = None) -> int | None:
    try:
        return resolve_runtime_context(runtime_context).current_run_state.step
    except RuntimeError:
        return None


def run_nested_predocker_on_scores(
    predocker_names,
    evaluation_scores,
    *,
    input_role="primary",
    runtime_context: Any = None,
):
    """Compatibility projection; normal processors do not receive score arrays."""
    from astrolabe.mutators.structure_inputs import prepared_predocker_input

    with bind_runtime_context(runtime_context) as ctx:
        prepared = prepared_predocker_input(predocker_names, evaluation_scores, input_role)
        if prepared is not None:
            return prepared
        scores = evaluation_scores
        verify_score_structure_inputs(scores, input_role=input_role)
        if isinstance(predocker_names, str):
            predocker_names = [predocker_names]
        predockers = ctx.components.predockers
        for alias in predocker_names:
            predocker = predockers[alias]
            try:
                from astrolabe.design.native_flow import native_predocker

                scores = native_predocker(predocker, scores, input_role=input_role)
            except Exception as error:
                if prior := scores.derived_structures:
                    error.predocker_records = (
                        *(record for records in prior.values() for record in records),
                        *getattr(error, "predocker_records", ()),
                    )
                raise
        return scores


class BaseProcessor(ABC):
    """
    Base class for processors that support method chaining.
    Allows multiple processors to be chained together for sequential processing.
    """

    def __init__(self, debug: bool = False, out_dir: Optional[str] = None):
        """
        Initialize the processor.

        Args:
            debug: If True, save outputs to debug directory
            out_dir: Output directory for debug mode
        """
        self.debug = debug
        self.out_dir = out_dir or os.getcwd()
        self._next_processor: Optional["BaseProcessor"] = None

    def chain(self, next_processor: "BaseProcessor") -> "BaseProcessor":
        """
        Chain this processor with another processor.

        Args:
            next_processor: The next processor in the chain

        Returns:
            The next processor for further chaining
        """
        self._next_processor = next_processor
        return next_processor

    @abstractmethod
    def process(self, input_data: Any) -> Any:
        """
        Process the input data.

        Args:
            input_data: Input data to process

        Returns:
            Processed data
        """
        pass

    def run_chain(self, input_data: Any) -> Any:
        """
        Run the complete processing chain.

        Args:
            input_data: Initial input data

        Returns:
            Final processed data
        """
        result = self.process(input_data)

        if self._next_processor:
            return self._next_processor.run_chain(result)

        return result


class StructureProcessor(ABC):
    """
    Base class for all predockers. Predockers are used to prepare structure input for sequence design models.
    Supports caching mechanism to avoid repeated expensive computations.
    """

    # Opt in only when calls on one parent cannot consume a changing candidate
    # bank or depend on the Trial step.
    supports_parent_batch_reuse = False
    _runtime_context: Any = None

    def __init__(self, cache_enabled: bool = True, **kwargs):
        """
        Initialize the predocker with given arguments.

        Args:
            debug: If True, save outputs to debug directory instead of temp files
            out_dir: Output directory for debug mode
            cache_enabled: Whether to enable caching mechanism
        """
        self._runtime_context = resolve_runtime_context(kwargs.get("runtime_context", None))
        runtime_resources = self._runtime_context.runtime_resources
        self.debug = runtime_resources.is_debug
        self.out_dir = runtime_resources.out_dir
        self.cache_enabled = cache_enabled
        self._operation_dir: Path | None = None
        self._cache: Dict[str, Any] = {}
        self._cache_candidate_bank: Dict[str, list[Any]] = {}
        self._cache_rng = random.Random()
        self._cache_consumptions = {}
        self._cache_outcomes = {}
        self._last_operation = None
        self._published_outputs = {}
        self._scientific_unknown = None
        self._known_scientific_failure = None
        self._condition = kwargs.get("_condition", None)
        self._condition_missing_defaults = dict(
            kwargs.get("_condition_missing_defaults", {}) or {}
        )

        # Create debug output directory if needed
        self.debug_dir = Path(self.out_dir) / "predocker"
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Debug mode enabled. Outputs will be saved to: {self.debug_dir}")

    def shutdown(self) -> None:
        runner = getattr(self, "runner", None)
        shutdown = getattr(runner, "shutdown", None)
        if callable(shutdown):
            shutdown()

    def _generate_cache_key(self, input_file) -> str:
        # A mutable path is an address, not a coordinate revision. Keep the
        # path as well because processors may derive metadata from its name.
        return digest({
            "input": file_reference(input_file),
            "dependencies": self._cache_dependencies(input_file),
        })

    def _cache_dependencies(self, input_file):
        """Extra request inputs beyond the primary structure and instance config."""
        return None

    def eval_condition(self) -> bool:
        components = resolve_runtime_context(self._runtime_context).components
        eval_result = _PROPOSAL_SCORE_CONTEXT.get()
        if eval_result is None:
            decisions = components.decisions
            eval_result = decisions.evaluation_results[decisions.last_accepted]
        loss_computer = components.loss_computer
        score_context = getattr(loss_computer, "score_context", None)
        if callable(score_context):
            total_env = score_context(eval_result)
        else:
            per_oligo_scores, per_terms_score = loss_computer._extract_scores_with_registry(
                eval_result
            )
            total_env = {**per_oligo_scores, **per_terms_score}
        if self._condition_missing_defaults:
            # Preserve LossEngine's bound evaluator evidence when adding
            # defaults for missing legacy score symbols.
            total_env = total_env.copy()
            for key, value in self._condition_missing_defaults.items():
                total_env.setdefault(key, value)
        return loss_computer.eval_condition(total_env, self._condition)

    def _get_output_path(self, filename: str) -> str:
        """
        Get output file path based on debug mode.

        Args:
            filename: Base filename

        Returns:
            Full output path
        """
        return str((self._operation_dir or self.debug_dir) / filename)

    def transform(self, structures: Mapping[str, str | Path]) -> dict[str, Path]:
        """Process each assembly independently, unless the operation needs the set."""
        result = self._publish_transform(structures, "structures", self._transform_results)
        return result.verified_paths(input_role="structures")

    def transform_result(self, structures, *, input_role="structures") -> PredockerResult:
        return self._publish_transform(structures, input_role, self._transform_paths)

    def transform_scores(self, scores, *, input_role="primary"):
        verify_score_structure_inputs(scores, input_role=input_role)
        updated = scores

        def transform(invocation):
            nonlocal updated
            run_on_scores = getattr(self, "run_on_scores", None)
            if (type(self)._transform_results is StructureProcessor._transform_results
                    and callable(run_on_scores) and getattr(self, "requires_legacy_scores", True)):
                updated = run_on_scores(scores)
                self._project_paths(invocation, updated.complex_paths)
            else:
                self._transform_paths(invocation, scores=scores)

        result = self._publish_transform(scores.complex_paths, input_role, transform)
        updated = updated.clone()
        updated.complex_paths = result.verified_paths(input_role=input_role)
        if any(record.input_coordinate != record.output_coordinate for record in result.records):
            # clone() shares Evaluator poses. Keep that evidence on the source
            # and let structure selectors load this view's delivered coordinates.
            updated.complex_poses = None
        derived = {assembly: list(records) for assembly, records in (updated.derived_structures or {}).items()}
        for record in result.records:
            derived.setdefault(record.assembly, []).append(record)
        updated.derived_structures = derived or None
        return updated

    def _publish_transform(self, structures, input_role, transform):
        with bind_runtime_context(self._runtime_context):
            invocation = PredockerInvocation(
                structures, alias=self._event_alias(), input_role=input_role,
                output_dir=self.debug_dir,
            )
            try:
                transform(invocation)
            except Exception as error:
                error.predocker_records = invocation.publish(error).records
                raise
            return invocation.publish()

    @staticmethod
    def _project_paths(invocation, paths):
        # Compatibility with third-party path- or score-only processors.
        if set(paths) != set(invocation.paths):
            raise ValueError("Predocker result changed the input assembly keys")
        for assembly, path in paths.items():
            invocation.apply(assembly, lambda: StructureDelivery(Path(path)))

    def _transform_paths(self, invocation, *, scores=None):
        if type(self).transform is not StructureProcessor.transform:
            self._project_paths(invocation, self.transform(invocation.paths))
        else:
            self._transform_results(invocation, scores=scores)

    def _transform_results(self, invocation, *, scores=None):
        for assembly, path in invocation.paths.items():
            processor = self
            runtime_clone = getattr(self, "runtime_clone", None)
            if callable(runtime_clone):
                processor = runtime_clone(oligo=assembly)
            record = invocation.apply(
                assembly, lambda: processor._transform_one(
                    assembly, path,
                    on_dispatch=lambda: invocation.bind_references(
                        processor._structure_references(invocation),
                    ),
                ),
                published=processor._published_outputs,
            )
            if processor.cache_enabled and record.output_coordinate.path != record.input_coordinate.path:
                processor._published_outputs[record.output_coordinate.path] = record.output_coordinate

    def _structure_references(self, invocation):
        return ()

    def _transform_one(self, assembly, path, *, on_dispatch):
        return self._describe_delivery(Path(self.run(str(path), _on_dispatch=on_dispatch)))

    def _describe_delivery(self, output):
        outcome = self._last_operation or {}
        if outcome.get("status") == "skipped":
            return StructureDelivery(output, "skipped", "condition_false")
        if failure := outcome.get("failure"):
            return StructureDelivery(output, "fallback", failure["reason"])
        return StructureDelivery(output)

    def _event_alias(self) -> str:
        return str(getattr(self, "alias", None) or self.__class__.__name__)

    def run(self, input_file, *, _on_dispatch=None) -> Any:
        """
        Run the predocker with caching support.
        This method should be cached since it is expensive to run and maybe called multiple times with the same input.

        Returns:
            Processing results
        """
        # Even a ready cache must not bypass the transport owner's P0 fence.
        runner = getattr(self, "runner", None)
        unknown = getattr(runner, "_unknown", None)
        if self._scientific_unknown is not None:
            raise self._scientific_unknown
        if unknown is not None:
            raise unknown
        span = event_span(
            logger=logger,
            component="predocker",
            alias=self._event_alias(),
            stage=_current_stage_name(self._runtime_context),
            step=_current_step(self._runtime_context),
            input=input_file,
        )
        with span:
            if self._condition is not None:
                condition_met = self.eval_condition()
                log_event(
                    logger=logger,
                    level=logging.DEBUG,
                    event="predocker_condition",
                    component="predocker",
                    alias=self._event_alias(),
                    stage=_current_stage_name(self._runtime_context),
                    step=_current_step(self._runtime_context),
                    status="pass" if condition_met else "skip",
                    detail_level="debug",
                    detail=self._condition,
                    input=input_file,
                )
                if not condition_met:
                    self._last_operation = {"status": "skipped", "input": str(input_file)}
                    span.skip(artifact=input_file, detail="condition_false")
                    return input_file
            if _on_dispatch is not None:
                _on_dispatch()
            input_file = self.preprocess(input_file)
            log_event(
                logger=logger,
                level=logging.DEBUG,
                event="predocker_preprocess",
                component="predocker",
                alias=self._event_alias(),
                stage=_current_stage_name(self._runtime_context),
                step=_current_step(self._runtime_context),
                status="success",
                detail_level="debug",
                artifact=input_file,
            )
            if not self.cache_enabled:
                result = self._execute_scientific(input_file)
                span.finish(artifact=result)
                return result

            # Generate cache key
            cache_key = self._generate_cache_key(input_file)

            # Check cache
            if cache_key in self._cache:
                result = self.take_cache(cache_key)
                outcome = self._cache_outcomes[cache_key]
                self._after_cache_hit(input_file, outcome)
                self._last_operation = {
                    **outcome, "bank": cache_key, "consume": self._cache_consumptions[cache_key],
                }
                log_event(
                    logger=logger,
                    level=logging.DEBUG,
                    event="predocker_cache",
                    component="predocker",
                    alias=self._event_alias(),
                    stage=_current_stage_name(self._runtime_context),
                    step=_current_step(self._runtime_context),
                    status="cache_hit",
                    detail_level="debug",
                    detail=cache_key[:8],
                    artifact=result,
                )
                span.finish(status="cache_hit", artifact=result, detail=cache_key[:8])
                return result

            log_event(
                logger=logger,
                level=logging.DEBUG,
                event="predocker_cache",
                component="predocker",
                alias=self._event_alias(),
                stage=_current_stage_name(self._runtime_context),
                step=_current_step(self._runtime_context),
                status="cache_miss",
                detail_level="debug",
                detail=cache_key[:8],
            )

            # Run implementation and cache result
            result = self._execute_scientific(input_file)
            cached_result = str(result)

            self._after_cache_store(cache_key, input_file, cached_result)
            self._cache[cache_key] = cached_result
            self._cache_outcomes[cache_key] = self._last_operation
            log_event(
                logger=logger,
                level=logging.DEBUG,
                event="predocker_cache",
                component="predocker",
                alias=self._event_alias(),
                stage=_current_stage_name(self._runtime_context),
                step=_current_step(self._runtime_context),
                status="cache_store",
                detail_level="debug",
                detail=cache_key[:8],
                artifact=cached_result,
            )
            result = self.take_cache(cache_key)
            span.finish(artifact=result)
            return result

    def _execute_scientific(self, input_file):
        self._known_scientific_failure = None
        try:
            # The caller may retain a delivered path even without caching.
            # A later operation (possibly from another alias) must not reuse it.
            self._operation_dir = Path(tempfile.mkdtemp(prefix="operation-", dir=self.debug_dir))
            result = self._run_impl(input_file)
        except Exception as error:
            from astrolabe.design.runtime import outcome_is_unknown
            if outcome_is_unknown(error):
                self._scientific_unknown = error
                self._last_operation = {"status": "outcome_unknown", "input": str(input_file)}
            raise
        finally:
            self._operation_dir = None
        self._last_operation = {
            "status": "known_scientific_failure" if self._known_scientific_failure else "bank",
            "input": str(input_file), "failure": self._known_scientific_failure}
        return result

    def _set_cache_candidates(self, cache_key, candidates):
        bank = [candidate for candidate in candidates if candidate is not None]
        if bank:
            self._cache_candidate_bank[cache_key] = bank

    def take_cache(self, cache_key):
        result = self._take_cache(cache_key)
        self._cache_consumptions[cache_key] = self._cache_consumptions.get(cache_key, 0) + 1
        return result

    def _take_cache(self, cache_key):
        bank = self._cache_candidate_bank.get(cache_key)
        if bank:
            if len(bank) == 1:
                return bank[0]
            choice = self._cache_rng.choice(bank)
            logging.info(
                "Cache candidate sampling for %s returned %s",
                cache_key[:8],
                os.path.basename(str(choice)),
            )
            return choice
        return self._cache[cache_key]

    def _bank_state_identity(self, binding):
        return {
            "binding": binding,
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "cache_enabled": self.cache_enabled,
            "bank_format": 2,
        }

    def snapshot_trajectory_state(self, *, binding):
        return {"bank": self.snapshot_bank_state(binding=binding).to_dict(),
                "native": self._snapshot_trajectory_native(),
                "published": [{"path": str(path), "sha256": coordinate.sha256}
                              for path, coordinate in self._published_outputs.items()]}

    def restore_trajectory_state(self, state, *, binding):
        if "bank" not in state:
            # Ordinary trajectory journals before native processor state.
            self.restore_bank_state(state, binding=binding)
            return
        from astrolabe.evaluators.evidence import StructureCoordinate

        paths = {Path(validate_reference(item)): item["sha256"] for item in state.get("published", ())}
        self._restore_trajectory_native(state["native"])
        self.restore_bank_state(state["bank"], binding=binding)
        self._published_outputs = {path: StructureCoordinate(path, digest)
                                   for path, digest in paths.items()}

    def seed_trajectory_bank(self, seed):
        """Initialize the private bank choice stream from the configured run seed."""
        self._cache_rng.seed(f"trajectory:{seed}:{self._event_alias()}")

    def _snapshot_trajectory_native(self):
        return None

    def _restore_trajectory_native(self, native):
        if native is not None:
            raise ValueError(f"{self._event_alias()}: no native Predocker state codec")

    def snapshot_bank_state(self, *, binding):
        """Project only this cache owner, NOT subclass/native/dynamic-site state.

        The caller must separately support the processor's other scientific
        state or reject the mode. Selection RNG is local and included here.
        """
        runner = getattr(self, "runner", None)
        if self._scientific_unknown is not None:
            raise self._scientific_unknown
        if getattr(runner, "_unknown", None) is not None:
            raise runner._unknown
        return ScientificState.create("predocker-bank", self._bank_state_identity(binding), {
                "cache": {key: file_reference(path) for key, path in self._cache.items()},
                "banks": {key: [file_reference(path) for path in bank]
                          for key, bank in self._cache_candidate_bank.items()},
                "consumptions": self._cache_consumptions,
                "outcomes": self._cache_outcomes, "last_operation": self._last_operation,
                "rng": self._cache_rng.getstate()})

    def restore_bank_state(self, state, *, binding):
        runner = getattr(self, "runner", None)
        if self._scientific_unknown is not None:
            raise self._scientific_unknown
        if getattr(runner, "_unknown", None) is not None:
            raise runner._unknown
        payload = ScientificState.validate(state, "predocker-bank", self._bank_state_identity(binding))
        fields(payload, ("cache", "banks", "consumptions", "rng", "outcomes", "last_operation"))
        if not all(isinstance(payload[k], dict) for k in ("cache", "banks", "consumptions")):
            raise ValueError("Invalid predocker bank maps")
        cache = {key: validate_reference(ref) for key, ref in payload["cache"].items()}
        banks = {}
        for key, refs in payload["banks"].items():
            if key not in cache or not isinstance(refs, list) or not refs:
                raise ValueError("Invalid predocker bank binding")
            banks[key] = [validate_reference(ref) for ref in refs]
        consumptions = {key: natural(value) for key, value in payload["consumptions"].items()}
        if set(consumptions) - set(cache):
            raise ValueError("Invalid predocker consumption identity")
        outcomes = payload["outcomes"]
        if not isinstance(outcomes, dict) or set(outcomes) != set(cache):
            raise ValueError("Invalid predocker bank outcome identities")
        for outcome in outcomes.values():
            fields(outcome, ("status", "input", "failure"))
            status, failure = outcome["status"], outcome["failure"]
            if (not isinstance(outcome["input"], str)
                    or not ((status == "bank" and failure is None)
                            or (status == "known_scientific_failure" and isinstance(failure, dict)))):
                raise ValueError("Invalid predocker bank outcome")
        last_operation = payload["last_operation"]
        if (last_operation is not None and (not isinstance(last_operation, dict)
                or last_operation.get("status") not in ("skipped", "bank", "known_scientific_failure"))):
            raise ValueError("Invalid predocker scientific outcome")
        rng = random.Random()
        version, values, gaussian = payload["rng"]
        rng.setstate((version, tuple(values), gaussian))
        self._cache, self._cache_candidate_bank = cache, banks
        self._cache_consumptions, self._cache_rng = consumptions, rng
        self._cache_outcomes, self._last_operation = outcomes, last_operation

    def _after_cache_store(self, cache_key, input_file, result):
        """Hook for subclasses to capture metadata after caching a result."""
        # Default implementation is a no-op.
        return None

    def _after_cache_hit(self, input_file, outcome):
        """Republish any step-local metadata owned by this operation."""
        return None

    def preprocess(self, input_file) -> Any:
        """
        Preprocess input data before running the predocker.
        This method can be overridden by subclasses to perform any necessary preprocessing.

        Args:
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Preprocessed data
        """
        return input_file

    @abstractmethod
    def _run_impl(self, input_file) -> Any:
        """
        Actual implementation of the predocker logic.
        Subclasses should implement this method instead of run().

        Returns:
            Processing results
        """
        pass

    def clear_cache(self):
        """Clear the cache."""
        self._cache.clear()
        self._cache_candidate_bank.clear()
        self._cache_consumptions.clear()
        self._cache_outcomes.clear()
        self._published_outputs.clear()
        logging.info(f"Cache cleared for {self.__class__.__name__}")

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        return {
            "cache_enabled": self.cache_enabled,
            "cache_size": len(self._cache),
            "cache_keys": list(self._cache.keys()),
            "candidate_bank_sizes": {
                key: len(value) for key, value in self._cache_candidate_bank.items()
            },
        }


# Minimal mapping for lazy imports (avoid importing heavy predockers unless requested).
_PREDOCKER_TYPE_TO_MODULE: dict[str, str] = {
    "all_alanine": "astrolabe.structure_processors.all_alanine",
    "autodock_gpu": "astrolabe.structure_processors.autodock",
    "autodock_vina": "astrolabe.structure_processors.autodock",
    "ligand_fpocket_alignment": "astrolabe.structure_processors.autodock",
    "ligand_centroid_alignment": "astrolabe.structure_processors.autodock",
    "dimer_interface_placer": "astrolabe.structure_processors.ligand_interface_placer",
    "chemnet_placer": "astrolabe.structure_processors.ligand_interface_placer",
    "symmetry_canonicalizer": "astrolabe.structure_processors.symmetry",
    "hotspot_reference_align": "astrolabe.structure_processors.hotspot_reference",
    "align": "astrolabe.structure_processors.alignment",
    "haddock3": "astrolabe.structure_processors.haddock3",
}


# Decorator for registering predockers
def register_structure_processor(name: str):
    """
    Decorator to register a predocker class.

    Args:
        name: Name to register the predocker under
    """

    def decorator(cls):
        StructureProcessorRegistry.register(name, cls)
        return cls

    return decorator
