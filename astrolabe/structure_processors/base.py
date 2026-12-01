import importlib
import logging
import os
import tempfile
import random
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Optional
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.runtime_support import ResourceOwner
from astrolabe.design.operations import OperationOwner
from astrolabe.utils.log_events import event_span, log_event
from astrolabe.predocker_config import (
    merge_predocker_config, predocker_implementation, validate_predocker_options,
)
from astrolabe.mutators.state_protocol import (
    ScientificState, digest, fields, natural, file_reference, validate_reference,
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


def initialize_predockers(predocker_args, *, resource_owner: ResourceOwner | None = None):
    owner = resource_owner if resource_owner is not None else ResourceOwner()
    global_config.init_const("predockers", {})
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
            owner.add(predocker, f"predockers.{alias}")
            setattr(predocker, "alias", str(alias))
            global_config.predockers[alias] = predocker
    except BaseException:
        global_config.predockers.clear()
        while True:
            try:
                owner.close()
                break
            except BaseException:
                logging.exception("Failed to clean up resources after construction error")
        raise


def assign_predocker_to_mutators(mutators, predocker_args):
    aliases = predocker_args["predocker_terms"]
    for mutator in mutators:
        if mutator.name in predocker_args:
            mutator.predocker = predocker_args[mutator.name]
            if not all(name in aliases for name in predocker_args[mutator.name]):
                raise ValueError(
                    f"Predocker names for mutator {mutator.name} must be in {aliases}"
                )


def run_nested_predocker(predocker_names, input_file, *, runtime_oligo: str | None = None):
    for alias in predocker_names:
        predocker = global_config.predockers[alias]
        setattr(predocker, "alias", str(alias))
        if runtime_oligo is not None and hasattr(predocker, "runtime_clone"):
            predocker = predocker.runtime_clone(oligo=runtime_oligo)
            setattr(predocker, "alias", str(alias))
        input_file = predocker.run(input_file)
    return input_file


def run_nested_predocker_on_structures(
    predocker_names, structures: Mapping[str, str | Path],
) -> dict[str, Path]:
    """Apply configured processors in order; both input and output are structures."""
    paths = {assembly: Path(path) for assembly, path in structures.items()}
    if isinstance(predocker_names, str):
        predocker_names = [predocker_names]
    for alias in predocker_names:
        paths = global_config.predockers[alias].transform(paths)
    return paths


def _current_stage_name() -> str | None:
    try:
        stage_manager = global_config.stage_manager
    except RuntimeError:
        return None
    if stage_manager is None:
        return None
    return getattr(stage_manager, "current_stage", None)


def _current_step() -> int | None:
    try:
        return global_config.step
    except RuntimeError:
        return None


def run_nested_predocker_on_scores(predocker_names, evaluation_scores):
    """Compatibility projection; normal processors do not receive score arrays."""
    scores = evaluation_scores
    if isinstance(predocker_names, str):
        predocker_names = [predocker_names]
    for alias in predocker_names:
        predocker = global_config.predockers[alias]
        # Keep the historical hotspot workflow and external score-aware adapters.
        run_on_scores = getattr(predocker, "run_on_scores", None)
        if callable(run_on_scores) and getattr(predocker, "requires_legacy_scores", True):
            scores = run_on_scores(scores)
            continue

        updated_paths = predocker.transform(scores.complex_paths)
        scores = scores.clone()
        scores.complex_paths = updated_paths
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

    def __init__(self, cache_enabled: bool = True, **kwargs):
        """
        Initialize the predocker with given arguments.

        Args:
            debug: If True, save outputs to debug directory instead of temp files
            out_dir: Output directory for debug mode
            cache_enabled: Whether to enable caching mechanism
        """
        self.debug = global_config.is_debug
        self.out_dir = global_config.out_dir
        self.cache_enabled = cache_enabled
        self._operation_dir: Path | None = None
        self._cache: Dict[str, Any] = {}
        self._cache_candidate_bank: Dict[str, list[Any]] = {}
        self._cache_rng = random.Random()
        self._cache_consumptions = {}
        self._cache_outcomes = {}
        self._last_operation = None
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
        eval_result = _PROPOSAL_SCORE_CONTEXT.get()
        if eval_result is None:
            decisions = global_config.decisions
            eval_result = decisions.evaluation_results[decisions.last_accepted]
        loss_computer = global_config.loss_computer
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
        results = {}
        for assembly, path in structures.items():
            processor = self
            runtime_clone = getattr(self, "runtime_clone", None)
            if callable(runtime_clone):
                processor = runtime_clone(oligo=assembly)
            results[assembly] = Path(processor.run(str(path)))
        return results

    def _event_alias(self) -> str:
        return str(getattr(self, "alias", None) or self.__class__.__name__)

    def run(self, input_file) -> Any:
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
            stage=_current_stage_name(),
            step=_current_step(),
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
                    stage=_current_stage_name(),
                    step=_current_step(),
                    status="pass" if condition_met else "skip",
                    detail_level="debug",
                    detail=self._condition,
                    input=input_file,
                )
                if not condition_met:
                    self._last_operation = {"status": "skipped", "input": str(input_file)}
                    span.skip(artifact=input_file, detail="condition_false")
                    return input_file
            input_file = self.preprocess(input_file)
            log_event(
                logger=logger,
                level=logging.DEBUG,
                event="predocker_preprocess",
                component="predocker",
                alias=self._event_alias(),
                stage=_current_stage_name(),
                step=_current_step(),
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
                    stage=_current_stage_name(),
                    step=_current_step(),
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
                stage=_current_stage_name(),
                step=_current_step(),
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
                stage=_current_stage_name(),
                step=_current_step(),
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
