import copy
import logging
import re
import math
from dataclasses import dataclass, field, replace
from typing import Any, List, Optional

from omegaconf import OmegaConf

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.config.stage_config import STAGE_EXPRESSIONS, expression_text, resolve_mutation_num
from astrolabe.losses.base import LossEngine
from astrolabe.design.stage_transition import (
    TransitionConsistencyGateAssessment,
    TransitionConsistencyGateConfig,
    TransitionConsistencyGateContext,
    TransitionConsistencyGateResult,
    build_transition_gate_artifact_root,
    compute_reference_consistency,
    snapshot_standard_scores,
    write_transition_gate_manifest,
)
from astrolabe.utils.log_events import build_stage_enter_message

def _extract_missing_var_names(exc: Exception) -> set[str]:
    missing: set[str] = set()
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()

    while pending:
        current = pending.pop()
        if current is None:
            continue
        marker = id(current)
        if marker in seen:
            continue
        seen.add(marker)

        text = str(current)
        match = re.search(
            r"Variables in weighted_score_expression not found: (\{.*\})", text
        )
        if match:
            missing.update(re.findall(r"'([^']+)'", match.group(1)))
        missing.update(re.findall(r"name '([^']+)' is not defined", text))

        pending.append(getattr(current, "__cause__", None))
        pending.append(getattr(current, "__context__", None))

    return missing


@dataclass
class StageUnit:
    oligo: List[str] | None = None
    weighted_score_expression: str | None = None
    acceptance_gate: str | None = None
    acceptance_threshold: str | None = None
    early_stopping: str | None = None
    prefix_early_stopping: str | None = None
    ignored_complexes: List[str] | None = field(default_factory=list)
    negative_design_complexes: List[str] | None = field(default_factory=list)
    evaluator: str | tuple[str, ...] | None = None
    optional_evaluators: List[str] | None = None
    active_loss_terms: List[str] | None = None
    mutators: List[str] | None = None
    mutator_weights: list[float] | None = None
    transition_consistency_gate: TransitionConsistencyGateConfig | dict[str, Any] | None = None
    mutation_num: int | float | str | None = None
    _entrance: str | None = None  # Condition to enter this stage
    _has_weighted_score_expression: bool = field(init=False, default=False)
    _has_acceptance_gate: bool = field(init=False, default=False)
    _has_acceptance_threshold: bool = field(init=False, default=False)
    _has_early_stopping: bool = field(init=False, default=False)
    _has_prefix_early_stopping: bool = field(init=False, default=False)

    def __post_init__(self):
        if self.evaluator is not None:
            from astrolabe.evaluators.aggregation import evaluator_aliases

            aliases = evaluator_aliases(self.evaluator)
            self.evaluator = aliases[0] if len(aliases) == 1 else aliases
        for name in STAGE_EXPRESSIONS:
            setattr(self, name, expression_text(getattr(self, name)))
        if self.oligo is not None:
            self.negative_design_complexes = [
                oligo[1:] for oligo in self.oligo if oligo.startswith("-")
            ]
            self.ignored_complexes = [
                oligo[1:] for oligo in self.oligo if oligo.startswith("~")
            ]
            self.oligo = [
                oligo[1:] if oligo.startswith(("-", "~")) else oligo
                for oligo in self.oligo
            ]

    def set_field_flags(self, source_dict):
        self._has_weighted_score_expression = "weighted_score_expression" in source_dict
        self._has_acceptance_gate = "acceptance_gate" in source_dict
        self._has_acceptance_threshold = "acceptance_threshold" in source_dict
        self._has_early_stopping = "early_stopping" in source_dict
        self._has_prefix_early_stopping = "prefix_early_stopping" in source_dict


@dataclass(frozen=True)
class StageState:
    """Resolved immutable view of the committed and executing stage.

    During a consistency gate, ``stage_name`` remains the committed source while
    ``execution_stage_name`` identifies the target whose evaluator and objective
    are active. This keeps stage commits separate from gate execution.
    """

    stage_name: str
    execution_stage_name: str
    entrance_condition: str | None
    evaluator_alias: str | tuple[str, ...]
    oligos: tuple[str, ...]
    ignored_complexes: tuple[str, ...]
    negative_design_complexes: tuple[str, ...]
    mutators: tuple[str, ...]
    mutator_weights: tuple[float, ...] | None
    weighted_score_expression: str
    acceptance_gate: str | None
    acceptance_threshold: str | None
    early_stopping: str | None
    prefix_early_stopping: str | None
    active_loss_terms: tuple[str, ...] | None
    mutation_num: int | float | str | None
    transition_consistency_gate: TransitionConsistencyGateConfig | None
    transition_consistency_gate_assessment: TransitionConsistencyGateAssessment | None = None


class StageManager:
    def __init__(self, stage_args, *, loss_computer: "LossEngine", runtime_context=None):
        # Allow disabling stages via overlays by setting them to `null`.
        self._evaluator_groups = {}
        self.loss_computer = loss_computer
        self.runtime_context = resolve_runtime_context(runtime_context)
        stage_args = {k: v for k, v in stage_args.items() if v is not None}
        if "default" not in stage_args:
            raise ValueError("Stage arguments must contain a 'default' stage.")
        self.stage_names = list(stage_args.keys())
        self.nondefault_names = [name for name in self.stage_names if name != "default"]
        self.stage_args = stage_args
        for stage_name, args in stage_args.items():
            if "_entrance" not in args and stage_name != "default":
                raise ValueError(
                    f"Stage '{stage_name}' must contain '_entrance' key in its arguments to decide when to enter the stage."
                )
            try:
                if OmegaConf.is_config(args):
                    stage_unit_args = OmegaConf.to_container(args, resolve=True)
                else:
                    stage_unit_args = dict(args)
                # stage_unit_args.pop("_entrance", None)  # Remove entrance condition
                unit = StageUnit(**stage_unit_args)
                if unit.transition_consistency_gate is not None:
                    unit.transition_consistency_gate = TransitionConsistencyGateConfig.from_raw(
                        unit.transition_consistency_gate,
                        stage_name=stage_name,
                    )
                unit.set_field_flags(stage_unit_args)
                self.stage_args[stage_name] = unit
            except TypeError as e:
                raise ValueError(
                    f"Invalid arguments for stage '{stage_name}': {e}"
                ) from e
            raw_oligos = list(stage_unit_args.get("oligo") or [])
            if any(
                re.fullmatch(r"[-~]?[A-Za-z+]+", str(oligo)) is None
                for oligo in raw_oligos
            ):
                raise ValueError(
                    f"Invalid oligomer {raw_oligos!r}: expected an optional '-' "
                    "(negative design) or '~' (ignored) prefix followed by A-Z/a-z/+"
                )
            sorted_oligo = [
                "".join(
                    sorted(
                        oligo[1:] if oligo.startswith(("-", "~")) else oligo
                    )
                )
                for oligo in raw_oligos
            ]
            if len(sorted_oligo) != len(set(sorted_oligo)):
                raise ValueError(
                    "Oligomers must be unique, but found duplicates in the provided oligomers."
                )
        self.default_setting = self.stage_args["default"]
        if self.default_setting.transition_consistency_gate is not None:
            raise ValueError("Default stage cannot define 'transition_consistency_gate'.")
        self.transition_consistency_gate_context: TransitionConsistencyGateContext | None = None
        self._transition_consistency_gate_result: TransitionConsistencyGateResult | None = None
        self.current_transition_input_scores = None
        self.transition_consistency_gate_attempts = 0
        self.stage_entry_reference_scores = {}
        self.last_stage = None
        if self.default_setting.evaluator is None:
            raise ValueError(
                "Default stage must define 'evaluator' since there is no global fallback."
            )
        if self.default_setting.weighted_score_expression is None:
            raise ValueError(
                "Default stage must define 'weighted_score_expression' since there is no global fallback."
            )
        if not self.default_setting.mutators:
            raise ValueError(
                "Default stage must define 'mutators' since there is no global fallback."
            )
        if self.default_setting.mutation_num is None:
            raise ValueError(
                "Default stage must define 'mutation_num' since no global fallback is provided."
            )
        # Resolve configuration once into the typed owner. StageUnit and the
        # current_setting/stage_args attributes remain compatibility views for
        # callers that have not migrated yet; runtime decisions use these states.
        self._stage_states = {
            stage_name: self._resolve_stage_state(stage_name)
            for stage_name in self.stage_names
        }
        self.set_stage("default")

    def _resolve_stage_state(
        self, stage_name: str, *, execution_stage_name: str | None = None
    ) -> StageState:
        if stage_name not in self.stage_args:
            raise ValueError(f"Stage '{stage_name}' does not exist.")
        execution_name = execution_stage_name or stage_name
        if execution_name not in self.stage_args:
            raise ValueError(f"Stage '{execution_name}' does not exist.")
        setting = self.stage_args[execution_name]
        default = self.default_setting
        oligos = setting.oligo if setting.oligo is not None else default.oligo
        ignored = (
            setting.ignored_complexes
            if setting.ignored_complexes is not None
            else default.ignored_complexes
        )
        negative = (
            setting.negative_design_complexes
            if setting.negative_design_complexes is not None
            else default.negative_design_complexes
        )
        mutators = setting.mutators if setting.mutators is not None else default.mutators
        weights = setting.mutator_weights
        if setting.mutators is None and weights is None:
            weights = default.mutator_weights
        if execution_name == "default":
            acceptance_gate = default.acceptance_gate
            acceptance_threshold = default.acceptance_threshold
        else:
            acceptance_gate = (
                setting.acceptance_gate if setting._has_acceptance_gate else None
            )
            acceptance_threshold = (
                setting.acceptance_threshold
                if setting._has_acceptance_threshold
                else None
            )
        return StageState(
            stage_name=stage_name,
            execution_stage_name=execution_name,
            entrance_condition=setting._entrance,
            evaluator_alias=default.evaluator if setting.evaluator is None else setting.evaluator,
            oligos=tuple(oligos or ()),
            ignored_complexes=tuple(ignored or ()),
            negative_design_complexes=tuple(negative or ()),
            mutators=tuple(mutators or ()),
            mutator_weights=None if weights is None else tuple(weights),
            weighted_score_expression=(
                setting.weighted_score_expression
                if setting._has_weighted_score_expression
                else default.weighted_score_expression
            ),
            acceptance_gate=acceptance_gate,
            acceptance_threshold=acceptance_threshold,
            early_stopping=(
                setting.early_stopping
                if setting._has_early_stopping
                else default.early_stopping
            ),
            prefix_early_stopping=(
                setting.prefix_early_stopping
                if setting._has_prefix_early_stopping
                else default.prefix_early_stopping
            ),
            active_loss_terms=(
                None
                if setting.active_loss_terms is None
                else tuple(setting.active_loss_terms)
            ),
            mutation_num=(
                setting.mutation_num
                if setting.mutation_num is not None
                else default.mutation_num
            ),
            transition_consistency_gate=setting.transition_consistency_gate,
        )

    @property
    def stage_state(self) -> StageState:
        execution_name = (
            self.transition_consistency_gate_context.target_stage
            if self.transition_consistency_gate_context is not None
            else self._current_stage
        )
        state = replace(
            self._stage_states[execution_name],
            stage_name=self._current_stage,
            execution_stage_name=execution_name,
        )
        context = self.transition_consistency_gate_context
        result = self._transition_consistency_gate_result
        if context is None or result is None:
            return state
        return replace(
            state,
            transition_consistency_gate_assessment=TransitionConsistencyGateAssessment(
                result=result,
                source_stage=context.source_stage or "",
                target_stage=context.target_stage,
                attempt=self.transition_consistency_gate_attempts + 1,
            ),
        )

    def state_for_stage(self, stage_name: str) -> StageState:
        """Resolve a target stage without mutating the active stage."""
        try:
            return self._stage_states[stage_name]
        except KeyError as exc:
            raise ValueError(f"Stage '{stage_name}' does not exist.") from exc

    def legacy_stage_unit(self, stage_name: str) -> StageUnit:
        """Return the legacy StageUnit adapter for an unchanged caller."""
        if stage_name not in self._stage_states:
            raise ValueError(f"Stage '{stage_name}' does not exist.")
        return self.stage_args[stage_name]

    def _configure_loss_for_state(self, state: StageState) -> None:
        self.loss_computer.setup(
            state.weighted_score_expression,
            state.early_stopping,
            state.acceptance_threshold,
            state.acceptance_gate,
            prefix_early_stopping=state.prefix_early_stopping,
            active_loss_terms=(
                None if state.active_loss_terms is None else list(state.active_loss_terms)
            ),
            stage_state=state,
        )

    def set_stage(self, stage_name: str) -> None:
        """Set the current stage to a new stage."""
        if stage_name not in self.stage_names:
            raise ValueError(f"Stage '{stage_name}' does not exist.")
        self.last_stage = getattr(self, "_current_stage", None)
        self._current_stage = stage_name
        self.last_setting = (
            self.current_setting
            if hasattr(self, "current_setting")
            else self.default_setting
        )
        self.current_setting = self.stage_args[stage_name]
        self.clear_transition_consistency_gate()
        self._sync_design_complexes()
        self._configure_loss_for_state(self.stage_state)
        self._apply_mutation_num()
        state = self.stage_state
        mutator_aliases = list(state.mutators)
        evaluator_alias = state.evaluator_alias
        logging.info(
            build_stage_enter_message(
                stage_name=self.stage_state.stage_name,
                evaluator=evaluator_alias,
                oligo=self.current_oligo,
                mutators=mutator_aliases,
                mutation_num=self.runtime_context.current_run_state.mutation_num,
            )
        )

    def snapshot_transition_gate(self, snapshot_scores):
        """Capture the live gate and the separate execution cursor at a Trial boundary."""
        gate = self.transition_consistency_gate_context
        if gate is None:
            return None
        return {
            "version": 1, "source_stage": gate.source_stage, "target_stage": gate.target_stage,
            "evaluator": self.resolve_transition_consistency_gate_evaluator(gate.target_stage),
            "activation_step": gate.activation_step, "artifact_root": gate.artifact_root,
            "reference": snapshot_scores(gate.reference_scores),
            "rollback": snapshot_scores(gate.rollback_scores),
            "seed": None if gate.seed_scores is None else snapshot_scores(gate.seed_scores),
            "input": snapshot_scores(self.current_transition_input_scores),
            "attempts": self.transition_consistency_gate_attempts,
        }

    def restore_trajectory_stage(self, stage_name, last_stage, reference_scores, *,
                                 transition_gate=None, restore_scores=None):
        """Restore stage and, for an active gate, re-enter its existing target execution settings."""
        previous = self.stage_args[last_stage or "default"]
        if set(reference_scores) - self.stage_args.keys():
            raise ValueError("Checkpoint contains a reference for an unknown stage")
        restored_gate = None
        if transition_gate is not None:
            state = transition_gate
            target = state["target_stage"]
            gate = self.get_transition_consistency_gate(target)
            attempts, step = state["attempts"], state["activation_step"]
            if (state["version"] != 1 or state["source_stage"] != stage_name or gate is None
                    or target == stage_name
                    or state["evaluator"] != self.resolve_transition_consistency_gate_evaluator(target)
                    or type(attempts) is not int or not 0 <= attempts < gate.max_attempts
                    or type(step) is not int or not 0 < step <= self.runtime_context.current_run_state.step):
                raise ValueError("Checkpoint contains an inconsistent transition gate")
            artifact_root = state["artifact_root"]
            if artifact_root != build_transition_gate_artifact_root(
                out_dir=self.runtime_context.runtime_resources.out_dir, step=step,
                source_stage=stage_name, target_stage=target,
            ):
                raise ValueError("Checkpoint transition gate artifact root differs from its activation")
            restored_gate = TransitionConsistencyGateContext(
                gate.weight, gate.consistency_threshold, gate.max_attempts, gate.evaluator,
                stage_name, target, restore_scores(state["reference"]), restore_scores(state["rollback"]),
                artifact_root, step, None if state["seed"] is None else restore_scores(state["seed"]),
            )
            gate_input = restore_scores(state["input"])
        self.set_stage(stage_name)
        self.last_stage = last_stage
        self.last_setting = previous
        self.stage_entry_reference_scores = reference_scores
        if restored_gate is not None:
            self._set_transition_gate_execution(restored_gate, gate_input, attempts=attempts)

    def get_current_stage(self) -> str:
        """Get the name of the current stage."""
        return self.stage_state.stage_name

    @property
    def current_stage(self) -> str:
        """Compatibility projection of the committed typed stage state."""
        return self.stage_state.stage_name

    @property
    def current_oligo(self) -> List[str]:
        """Get the current oligo for the current stage."""
        return list(self.stage_state.oligos)

    @property
    def all_oligos(self) -> List[str]:
        """Get all oligos from all stages."""
        ordered: list[str] = []
        seen: set[str] = set()
        for stage_name in self.stage_names:
            for oligo in self.state_for_stage(stage_name).oligos:
                if oligo not in seen:
                    ordered.append(oligo)
                    seen.add(oligo)
        return ordered

    @property
    def current_ignored_complexes(self) -> List[str]:
        """Get the current ignored complexes for the current stage."""
        return list(self.stage_state.ignored_complexes)

    @property
    def current_negative_design_complexes(self) -> List[str]:
        """Get the negative-design complexes for the current stage."""
        return list(self.stage_state.negative_design_complexes)

    def _sync_design_complexes(self) -> None:
        self.runtime_context.current_run_state.ignored_complexes = self.current_ignored_complexes
        self.runtime_context.current_run_state.negative_design_complexes = self.current_negative_design_complexes

    @property
    def current_weighted_score_expression(self) -> str:
        """Get the current weighted score expression for the current stage."""
        return self.stage_state.weighted_score_expression

    @property
    def current_active_loss_terms(self) -> List[str] | None:
        terms = self.stage_state.active_loss_terms
        return None if terms is None else list(terms)

    @property
    def execution_setting(self) -> StageUnit:
        if self.transition_consistency_gate_context is not None:
            return self.stage_args[self.transition_consistency_gate_context.target_stage]
        return self.current_setting

    def get_transition_consistency_gate(
        self, stage_name: str
    ) -> TransitionConsistencyGateConfig | None:
        return self.state_for_stage(stage_name).transition_consistency_gate

    @property
    def current_transition_consistency_gate(self) -> TransitionConsistencyGateConfig | None:
        if self.transition_consistency_gate_context is not None:
            return self.get_transition_consistency_gate(
                self.transition_consistency_gate_context.target_stage
            )
        return self.get_transition_consistency_gate(self.current_stage)

    def resolve_stage_evaluator(self, stage_unit: StageUnit | None) -> str | None:
        stage_name = next(
            (name for name, candidate in self.stage_args.items() if candidate is stage_unit),
            "default" if stage_unit is None else None,
        )
        if stage_name is None:
            raise ValueError("StageUnit is not owned by this StageManager.")
        return self.state_for_stage(stage_name).evaluator_alias

    def resolve_state_evaluator_instance(self, state: StageState):
        """Consume the immutable plan, without rediscovering a legacy unit by identity."""
        if not isinstance(state, StageState) or state != self.state_for_stage(state.stage_name):
            raise ValueError("StageState does not match this StageManager's resolved plan")
        return self._resolve_evaluator_selection(state.evaluator_alias, stage=state.stage_name)

    def resolve_stage_evaluator_instance(self, stage_unit: StageUnit | None):
        alias = self.resolve_stage_evaluator(stage_unit)
        stage = next((name for name, unit in self.stage_args.items() if unit is stage_unit), "default")
        return self._resolve_evaluator_selection(alias, stage=stage)

    def _group_dependencies(self, stage, optional):
        """Fail closed unless the stage consumes only surviving publications."""
        from astrolabe.evaluators.evaluation_metric_reference import parse_score_expression

        if len(self.stage_args) > 1:
            return dict.fromkeys(optional, "stage transition evidence")
        # For supported group Losses every whole-object scalar uses the fixed
        # membership. Even a non-objective active Loss is a declared consumer.
        if self.loss_computer.loss_specs:
            return dict.fromkeys(optional, f"active Loss {sorted(self.loss_computer.loss_specs)}")
        state = self.state_for_stage(stage)
        expressions = [getattr(state, field) for field in STAGE_EXPRESSIONS if field != "_entrance"]
        terms = self.loss_computer.expression_terms
        visited = set()
        dependencies = {}
        while expressions:
            expression = expressions.pop()
            if expression is None:
                continue
            parsed = parse_score_expression(expression)
            for ref in parsed.references:
                if ref.alias in optional:
                    dependencies[ref.alias] = str(ref)
            for name in parsed.names - visited:
                visited.add(name)
                if name in terms:
                    expressions.append(terms[name])
                elif name not in {"step"}:
                    # No qualified source for this dependency.
                    dependencies.update(dict.fromkeys(optional, str(expression)))
        return dependencies

    def _resolve_evaluator_selection(self, selection, *, stage):
        from astrolabe.evaluators.aggregation import (
            EvaluatorGroup, evaluator_aliases,
        )

        aliases = evaluator_aliases(selection)
        if not aliases:
            return None
        evaluators = self.runtime_context.components.evaluators
        if len(aliases) > 1:
            key = (stage, aliases)
            group = self._evaluator_groups.get(key)
            if group is not None and group.evaluators is evaluators:
                return group
            select = getattr(evaluators, "select_evaluators", None)
            if select is not None:
                group = select(aliases, stage=stage)
            else:
                group = EvaluatorGroup.from_instances(evaluators, aliases, stage=stage)
            from astrolabe.evaluators.aggregation import optional_members

            group.optional = optional_members(self.stage_args[stage].optional_evaluators, aliases, stage=stage)
            if group.optional:
                group.dependencies = self._group_dependencies(stage, group.optional)
            self._evaluator_groups[key] = group
            return group
        alias = aliases[0]
        try:
            return evaluators[alias]
        except KeyError as exc:
            missing = str(exc.args[0]) if exc.args else "<unknown>"
            available = sorted((self.runtime_context.components.evaluators or {}).keys())
            raise ValueError(
                "Stage references an unknown/disabled evaluator alias "
                f"{missing!r}. Available evaluators: {available}. "
                "Fix by defining it under `evaluator.evaluator_terms` (stages reference those aliases)."
            ) from exc

    def resolve_transition_consistency_gate_evaluator(self, stage_name: str) -> str | None:
        target_state = self.state_for_stage(stage_name)
        transition_gate = target_state.transition_consistency_gate
        if transition_gate is not None and transition_gate.evaluator:
            return transition_gate.evaluator
        return target_state.evaluator_alias

    def resolve_transition_consistency_gate_evaluator_instance(self, stage_name: str):
        alias = self.resolve_transition_consistency_gate_evaluator(stage_name)
        if isinstance(alias, tuple):
            raise ValueError("Multi-Evaluator transition consistency gate correspondence is unverified; refusing before model construction")
        try:
            return self.runtime_context.components.evaluators[alias]
        except KeyError as exc:
            missing = str(exc.args[0]) if exc.args else "<unknown>"
            available = sorted((self.runtime_context.components.evaluators or {}).keys())
            raise ValueError(
                "Transition consistency gate references an unknown/disabled evaluator alias "
                f"{missing!r}. Available evaluators: {available}. "
                "Fix by defining it under `evaluator.evaluator_terms`."
            ) from exc

    def resolve_stage_oligo(self, stage_unit: StageUnit | None) -> List[str]:
        stage_name = next(
            (name for name, candidate in self.stage_args.items() if candidate is stage_unit),
            "default" if stage_unit is None else None,
        )
        if stage_name is None:
            raise ValueError("StageUnit is not owned by this StageManager.")
        return list(self.state_for_stage(stage_name).oligos)

    def clear_transition_consistency_gate(self) -> None:
        self.transition_consistency_gate_context = None
        self._transition_consistency_gate_result = None
        self.current_transition_input_scores = None
        self.transition_consistency_gate_attempts = 0

    def clear_transition_consistency_gate_result(self) -> None:
        """Clear the current attempt while preserving an active retry context."""
        self._transition_consistency_gate_result = None

    def record_transition_consistency_gate_result(
        self, result: TransitionConsistencyGateResult
    ) -> TransitionConsistencyGateAssessment:
        if self.transition_consistency_gate_context is None:
            raise RuntimeError("Cannot record a transition result without an active gate.")
        if not isinstance(result, TransitionConsistencyGateResult):
            raise TypeError("Transition-gate decisions require typed gate results.")
        self._transition_consistency_gate_result = result
        assessment = self.stage_state.transition_consistency_gate_assessment
        if assessment is None:
            raise RuntimeError("Active transition gate did not publish its typed assessment.")
        return assessment

    def register_stage_entry_reference(
        self,
        *,
        target_stage: str,
        previous_stage_result: "Scores",
        previous_stage_oligo: list[str] | None,
    ) -> None:
        from astrolabe.evaluators.scores import Scores

        if not isinstance(previous_stage_result, Scores):
            raise TypeError("Stage-entry references require typed Scores.")
        if previous_stage_result is None:
            raise ValueError(
                f"Stage '{target_stage}' requested a stage-entry reference, but no previous stage result is available."
            )
        if previous_stage_oligo is None:
            raise ValueError(
                f"Stage '{target_stage}' requested a stage-entry reference, but previous stage oligomers are unknown."
            )
        reference_scores = previous_stage_result.filter_by_oligomer(previous_stage_oligo)
        if not reference_scores.names:
            raise ValueError(
                f"Stage '{target_stage}' requested a stage-entry reference, but the previous stage result contains no structures for oligomers {previous_stage_oligo!r}."
            )
        self.stage_entry_reference_scores[str(target_stage)] = reference_scores

    def get_stage_entry_reference_scores(self, stage_name: str | None = None):
        stage_key = str(stage_name or self.current_stage)
        try:
            return self.stage_entry_reference_scores[stage_key]
        except KeyError as exc:
            raise ValueError(
                f"Stage '{stage_key}' has no stage-entry reference. This source is only available after entering a non-default stage from a previous stage."
            ) from exc

    def activate_transition_consistency_gate(
        self,
        *,
        target_stage: str,
        previous_stage_result: "Scores",
        previous_stage_oligo: list[str] | None,
        gate_seed_scores: "Scores",
        artifact_root=None,
        activation_step: int | None = None,
    ) -> None:
        from astrolabe.evaluators.scores import Scores

        if not isinstance(previous_stage_result, Scores) or not isinstance(gate_seed_scores, Scores):
            raise TypeError("Transition-gate inputs require typed Scores.")
        transition_gate = self.get_transition_consistency_gate(target_stage)
        if transition_gate is None:
            self.clear_transition_consistency_gate()
            return
        if previous_stage_result is None:
            raise ValueError(
                f"Stage '{target_stage}' requested transition_consistency_gate, but no previous stage result is available."
            )
        if previous_stage_oligo is None:
            raise ValueError(
                f"Stage '{target_stage}' requested transition_consistency_gate, but previous stage oligomers are unknown."
            )
        reference_scores = previous_stage_result.filter_by_oligomer(previous_stage_oligo)
        if not reference_scores.names:
            raise ValueError(
                f"Stage '{target_stage}' requested transition_consistency_gate, but the previous stage result contains no structures for oligomers {previous_stage_oligo!r}."
            )
        seed_scores = None
        if artifact_root is not None:
            seed_scores = snapshot_standard_scores(
                gate_seed_scores,
                output_dir=artifact_root / "seed",
            )
        context = TransitionConsistencyGateContext(
            weight=float(transition_gate.weight),
            consistency_threshold=float(transition_gate.consistency_threshold),
            max_attempts=int(transition_gate.max_attempts),
            evaluator=transition_gate.evaluator,
            source_stage=self.current_stage,
            target_stage=target_stage,
            reference_scores=reference_scores,
            rollback_scores=previous_stage_result,
            artifact_root=artifact_root,
            activation_step=activation_step,
            seed_scores=seed_scores,
        )
        self._set_transition_gate_execution(context, gate_seed_scores, attempts=0)

    def _set_transition_gate_execution(self, context, input_scores, *, attempts):
        self.transition_consistency_gate_context = context
        self.current_transition_input_scores = input_scores
        self.transition_consistency_gate_attempts = attempts
        self._sync_design_complexes()
        self._configure_loss_for_state(self.stage_state)
        self._apply_mutation_num()

    def record_transition_consistency_gate_failure(self) -> bool:
        if self.transition_consistency_gate_context is None:
            return False
        self.transition_consistency_gate_attempts += 1
        return self.transition_consistency_gate_attempts >= int(
            self.transition_consistency_gate_context.max_attempts
        )

    def complete_transition_consistency_gate(self) -> str:
        if self.transition_consistency_gate_context is None:
            raise RuntimeError(
                "Cannot complete transition-consistency gate without context."
            )
        target_stage = self.transition_consistency_gate_context.target_stage
        self.set_stage(target_stage)
        return target_stage

    def abort_transition_consistency_gate(self):
        if self.transition_consistency_gate_context is None:
            raise RuntimeError(
                "Cannot abort transition-consistency gate without context."
            )
        rollback_scores = self.transition_consistency_gate_context.rollback_scores
        source_stage = self.transition_consistency_gate_context.source_stage
        if source_stage is None:
            raise RuntimeError(
                "Cannot abort transition-consistency gate without source stage."
            )
        self.clear_transition_consistency_gate()
        self._sync_design_complexes()
        self._configure_loss_for_state(self.stage_state)
        self._apply_mutation_num()
        return rollback_scores

    def evaluate_transition_consistency(
        self,
        eval_result: "Scores",
    ) -> TransitionConsistencyGateResult:
        from astrolabe.evaluators.scores import Scores

        if not isinstance(eval_result, Scores):
            raise TypeError("Transition consistency requires typed Scores.")
        if self.transition_consistency_gate_context is None:
            raise RuntimeError(
                "Transition consistency requested without an active transition-consistency gate."
            )
        context = self.transition_consistency_gate_context
        step = int(self.runtime_context.current_run_state.step or 0)
        label = "seed"
        current_scores = eval_result
        use_seed_snapshot = (
            context.seed_scores is not None
            and context.activation_step is not None
            and step == int(context.activation_step)
        )
        if use_seed_snapshot:
            current_scores = context.seed_scores
        elif context.artifact_root is not None:
            label = f"attempt_{self.transition_consistency_gate_attempts + 1:02d}"
            current_scores = snapshot_standard_scores(
                eval_result,
                output_dir=context.artifact_root / label,
            )
        result = compute_reference_consistency(
            current_scores=current_scores,
            reference_scores=context.reference_scores,
            threshold=context.consistency_threshold,
        )
        self._transition_consistency_gate_result = result
        if context.artifact_root is not None:
            write_transition_gate_manifest(
                artifact_root=context.artifact_root,
                source_stage=context.source_stage,
                target_stage=context.target_stage,
                threshold=context.consistency_threshold,
                max_attempts=context.max_attempts,
                activation_step=context.activation_step,
                label=label,
                step=step,
                reference_scores=context.reference_scores,
                current_scores=current_scores,
                result=result,
            )
        return result

    @property
    def current_evaluator(self):
        if self.transition_consistency_gate_context is not None:
            return self.resolve_transition_consistency_gate_evaluator_instance(
                self.transition_consistency_gate_context.target_stage
            )
        return self._resolve_evaluator_selection(
            self.stage_state.evaluator_alias, stage=self.stage_state.execution_stage_name,
        )

    def _mutator_aliases_and_weights(self):
        state = self.stage_state
        return list(state.mutators), state.mutator_weights

    @property
    def has_explicit_mutator_weights(self):
        return self._mutator_aliases_and_weights()[1] is not None

    @property
    def current_mutator_weights(self):
        mutator_names, weights = self._mutator_aliases_and_weights()
        if len(set(mutator_names)) != len(mutator_names):
            raise ValueError("Stage mutators must use distinct aliases. Define a second alias to run a type twice.")
        if weights is None:
            return dict.fromkeys(mutator_names, 1.0)
        if len(weights) != len(mutator_names):
            raise ValueError("Stage mutator_weights must match the number of effective mutator aliases.")
        numeric = [float(weight) for weight in weights]
        total = sum(numeric)
        if any(weight < 0 or not math.isfinite(weight) for weight in numeric) or not math.isfinite(total) or total <= 0:
            raise ValueError("Stage mutator_weights must be finite, non-negative, and have a positive finite sum.")
        return dict(zip(mutator_names, numeric))

    @property
    def current_mutators(self):
        weights = self.current_mutator_weights
        try:
            mutators = [self.runtime_context.components.mutators[alias] for alias in weights]
        except KeyError as exc:
            missing = str(exc.args[0]) if exc.args else "<unknown>"
            available = sorted((self.runtime_context.components.mutators or {}).keys())
            raise ValueError(
                "Stage references an unknown/disabled mutator alias "
                f"{missing!r}. Available mutators: {available}. "
                "Fix by defining it under `mutator.mutator_terms` (stages reference those aliases)."
            ) from exc
        if not mutators:
            raise ValueError("No mutators configured for the current stage or default stage.")

        total = sum(weights.values())
        for mutator, weight in zip(mutators, weights.values()):
            mutator.mutation_weight = weight / total

        return mutators

    @property
    def current_acceptance_threshold(self) -> str | None:
        """Get the current acceptance threshold for the current stage."""
        return self.stage_state.acceptance_threshold

    @property
    def current_acceptance_gate(self) -> str | None:
        """Get the hard acceptance gate for the current stage."""
        return self.stage_state.acceptance_gate

    @property
    def current_early_stopping(self) -> str:
        """Get the current early stopping condition for the current stage."""
        return self.stage_state.early_stopping

    @property
    def current_prefix_early_stopping(self) -> str | None:
        """Get the prefix-history early stopping condition for the current stage."""
        return self.stage_state.prefix_early_stopping

    def _resolve_stage_mutation_value(self):
        return self.stage_state.mutation_num

    def _apply_mutation_num(self):
        raw_value = self._resolve_stage_mutation_value()
        if raw_value is None:
            return
        protomer_pool = (
            self.runtime_context.design_state.mutable_protomers
            if self.runtime_context.design_state.mutable_protomers
            else self.runtime_context.design_state.protomers
        )
        resolved = resolve_mutation_num(
            raw_value,
            protomer_pool=protomer_pool,
            segments=self.runtime_context.design_state.segments,
        )
        self.runtime_context.current_run_state.mutation_num = resolved

    def find_entrance_stage(self, eval_result: "Scores", loss_computer: "LossEngine"):
        from astrolabe.evaluators.scores import Scores

        if not isinstance(eval_result, Scores):
            raise TypeError("Stage-entry decisions require typed Scores.")
        current_index = self.stage_names.index(self.stage_state.stage_name)
        for stage_name in self.stage_names[current_index + 1 :]:
            if stage_name == "default":
                continue
            target_state = self.state_for_stage(stage_name)
            entrance_condition = target_state.entrance_condition
            try:
                total_env = loss_computer.score_context_for_expressions(
                    eval_result, [entrance_condition]
                )
                is_entrance = loss_computer.eval_condition(
                    total_env, entrance_condition
                )
            except Exception as e:
                missing_vars = _extract_missing_var_names(e)
                stage_oligos = set(target_state.oligos)
                if missing_vars and stage_oligos and missing_vars.issubset(stage_oligos):
                    logging.debug(
                        "Skip stage entrance for %s; missing vars %s are expected before stage oligos %s exist.",
                        stage_name,
                        sorted(missing_vars),
                        sorted(stage_oligos),
                    )
                    continue
                raise RuntimeError(
                    f"Failed to evaluate stage entrance condition for stage {stage_name!r}: {entrance_condition!r}"
                ) from e
            if is_entrance:
                return stage_name
        return None

    def decide_entrance(self, eval_result: "Scores", loss_computer: "LossEngine"):
        stage_name = self.find_entrance_stage(eval_result, loss_computer)
        if stage_name is None:
            return None
        if self.state_for_stage(stage_name).transition_consistency_gate is None:
            self.set_stage(stage_name)
        return stage_name
