"""Read-only execution descriptions from effective configuration and its owners.

No candidate is initialized, model factory called or output directory allocated.
Runtime-dependent selections remain explicitly unresolved.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from astrolabe.config.component_config import merge_component_config
from astrolabe.core.component_contracts import INFERENCE_FIELDS
from astrolabe.config.configuration import (
    SearchAlgorithm, proposal_mutator_cycle, selects_proposal_only, validate_execution_selection,
)
from astrolabe.config.mutator_config import (
    MUTATOR_DEFAULTS, ProposalBatchConfig, effective_mutator_fields,
    mutator_implementation,
)


@dataclass(frozen=True)
class PlanFact:
    source: str
    text: str


@dataclass(frozen=True)
class ExecutionPlan:
    facts: tuple[PlanFact, ...]

    def render(self) -> str:
        return "Execution plan (configuration preview; no models run).\n" + "\n".join(
            f"- {fact.text} [{fact.source}]" for fact in self.facts
        )


def _preview_value(value):
    if OmegaConf.is_config(value):
        raw = OmegaConf.to_container(value, resolve=False)
        items = raw.items() if isinstance(raw, dict) else enumerate(raw)
        resolved = {}
        for key, original in items:
            try:
                resolved[key] = _preview_value(value[key])
            except OmegaConfBaseException:
                resolved[key] = f"unavailable (unresolved configuration reference: {original})"
        return resolved if isinstance(raw, dict) else list(resolved.values())
    if isinstance(value, Mapping):
        return {key: _preview_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_preview_value(item) for item in value]
    return value


def _value(value):
    return json.dumps(_preview_value(value), ensure_ascii=False, sort_keys=True)


def _component(cfg, family, alias):
    if family == "evaluator" and (isinstance(alias, (list, tuple)) or OmegaConf.is_list(alias)):
        if not alias:
            return "no structure prediction (explicit evaluator: [])"
        return "; ".join(_component(cfg, family, member) for member in alias)
    section = cfg[family]
    term = section[f"{family}_terms"][alias]
    kind = str(term["_type"])
    if family == "mutator":
        implementation = mutator_implementation(term)
        override = OmegaConf.merge(term, effective_mutator_fields(term))
        defaults = MUTATOR_DEFAULTS.get(implementation, ())
    else:
        defaults = ({"mol-1": "mol1"}.get(kind.lower(), kind.lower()),)
        override = term
    effective = merge_component_config(section, defaults, override, resolve=False, family=family)
    paths = ["backend", "model_type", "position_selector", "num_sequences", "batch_size",
             "number_of_batches", "num_batches", "num_samples", "samples", "samples_per_sequence",
             "num_diffusion_samples", "num_recycles", "recycles", "sampling_temp"]
    if family == "evaluator":
        normalized_kind = {"mol-1": "mol1"}.get(kind.lower(), kind.lower())
        paths.extend(INFERENCE_FIELDS.get(normalized_kind, {}).values())
        paths.append("num_seeds")
    fields = []
    absent = object()
    for field in dict.fromkeys(paths):
        try:
            selected = OmegaConf.select(effective, field, default=absent,
                                        throw_on_missing=True, throw_on_resolution_failure=True)
            if selected is absent:
                continue
            value = _value(selected)
        except OmegaConfBaseException:
            value = "unavailable until its configuration reference is resolved"
        fields.append(f"{field}={value}")
    return f"{alias} ({kind})" + (f" with {', '.join(fields)}" if fields else "")


def _search_facts(cfg, algorithm, repeat):
    facts = []
    def add(source, text):
        facts.append(PlanFact(source, text))

    if algorithm in {
        SearchAlgorithm.BEAM,
        SearchAlgorithm.FEYNMAN_KAC,
        SearchAlgorithm.MCTS,
    }:
        from astrolabe.design.configured_refinement import _search_settings, _UNSUPPORTED_STAGE_FIELDS

        settings = _search_settings(cfg)
        stages = {name: stage for name, stage in cfg.stages.items() if stage is not None}
        if set(stages) != {"default"}:
            raise ValueError("Plan unavailable: beam requires exactly one static stages.default; use sequential for stage transitions.")
        for field in _UNSUPPORTED_STAGE_FIELDS:
            if stages["default"].get(field) not in (None, "", [], {}):
                raise ValueError(f"Plan unavailable: beam cannot consume stages.default.{field}; use sequential or remove it.")
        if algorithm == SearchAlgorithm.BEAM:
            selection = (
                f"Beam retains up to {settings.width} eligible candidates, ranked by descending weighted score then ascending member id; "
                "expansion uses round-robin parents."
            )
        elif algorithm == SearchAlgorithm.FEYNMAN_KAC:
            selection = (
                f"Feynman-Kac maintains {settings.width} equal-mass particles, "
                f"weights parent-child score increments with inverse_temperature={settings.inverse_temperature}, "
                f"then uses {settings.resampling} resampling."
            )
        else:
            selection = (
                f"MCTS performs serial root-to-leaf UCT selection with c={settings.exploration_constant}, "
                "records actual tree visits/value backpropagation, and recommends evaluated leaves."
            )
        add("configured_refinement._search_settings / BranchingPolicy",
            selection + f" Proposal quota is {settings.proposals_per_parent} per particle/node.")
        add("search / configured_refinement._search_settings",
            f"The evaluation budget is {settings.max_evaluations}, including the root; the proposal draw cap is {settings.proposal_cap}, "
            f"including duplicate attempts; proposal_batch_size={settings.proposal_batch_size}.")
        add("search.execution / configured_refinement._search_settings",
            f"Execution uses mode={settings.execution_mode}, workers={settings.workers}, in_flight={settings.evaluation_width}, "
            f"model_sharing={settings.model_sharing}, score_queue_size={settings.score_queue_size}, resume={_value(settings.resume)}; these are configured limits, not measured concurrency.")
        add("search / BranchingPolicy",
            f"Stop on evaluation budget exhaustion, proposal_cap exhaustion, no expandable parents or "
            f"max_generations={_value(settings.max_generations)} (null disables that limit).")
        if algorithm == SearchAlgorithm.FEYNMAN_KAC:
            add("search / Feynman-Kac particle state",
                "The journaled state reports the normalized weighted pool, equal-mass resampled particles, and parent-particle ancestry.")
        elif algorithm == SearchAlgorithm.MCTS:
            add("search / MCTS tree state",
                "Each successful evaluation adds an explicit parent-child edge; UCT uses accumulated native scores and backpropagated visit counts.")
    elif algorithm == SearchAlgorithm.PROTEIN_BEAM:
        from astrolabe.design.beam.protein_beam import execution_plan_settings

        settings = execution_plan_settings(cfg)
        add("protein_beam.execution_plan_settings / select_beam / pareto_select",
            f"Protein beam uses width={settings['width']}, proposals_per_parent={settings['proposals_per_parent']}, "
            f"max_evaluations={settings['max_evaluations']} including the root, proposal_batch_size={settings['proposal_batch_size']}; "
            f"selection={settings['selection']}, holes_ranking={settings['holes_ranking']}.")
        ranking = ("Rank nondominated metric fronts, then descending range-normalized crowding distance, ascending total mutations and id; deduplicate sequences by earliest id."
                   if settings['selection'] == 'pareto' else
                   "Rank descending objective then ascending id; deduplicate sequences by best score then earliest id.")
        add("protein_beam.select_beam / protein_beam_policy.pareto_select", ranking)
        add("search.execution / protein_beam._configured_branching_execution",
            f"Execution uses workers={settings['workers']}, in_flight={settings['in_flight']}, resume={_value(settings['resume'])}, "
            f"retry_interrupted={_value(settings['retry_interrupted'])}; one AF3 service owns prediction.")
        add("protein_beam / BranchingPolicy",
            f"Stop at the evaluation budget, proposal cap={settings['proposal_cap']}, parent exhaustion, "
            f"max_generations={_value(cfg.protein_beam.get('max_generations'))} or "
            f"af3_call_budget={_value(cfg.protein_beam.get('af3_call_budget'))}; null disables the corresponding limit.")
        add("protein_beam / candidate_rejections / sequence_rejections",
            f"Eligibility uses gates={_value(cfg.protein_beam.get('gates'))} and "
            f"max_total_mutations={_value(cfg.protein_beam.get('max_total_mutations'))}.")
    elif algorithm == SearchAlgorithm.RNA_BEAM:
        from astrolabe.design.beam.rna_beam import execution_plan_settings

        settings = execution_plan_settings(cfg, repeat=repeat)
        add("rna_beam.execution_plan_settings / BranchingPolicy",
            f"RNA beam uses width={settings['width']}, proposals_per_parent={settings['proposals_per_parent']}, "
            f"max_evaluations={settings['max_evaluations']} including the root, proposal_batch_size={settings['proposal_batch_size']}, "
            f"workers={settings['evaluation_width']}, in_flight={settings['evaluation_width']}; "
            f"initialization={settings['initialization']}, measurement={settings['measurement']}.")
        add("rna_beam._measure_native_scores / BranchingPolicy",
            "Keep eligible members by descending measured objective then ascending id; the delivered structure uses AF3 ranking_score.")
        add("rna_beam._execution_selection / _run_rna_scientific_composition",
            f"The native RNA stage selects Mutator {_component(cfg, 'mutator', settings['mutator'])}, "
            f"Evaluator {_component(cfg, 'evaluator', settings['evaluator'])} and complex {_value(settings['oligo'])}. "
            "Its mutation budget is the sum of current protomer mutable lengths, unavailable until initialization; trajectory stage controls do not select this native objective.")
        measurement = ("The Loss objective is mean pLDDT across all diffusion samples and residues."
                       if settings['measurement'] == 'confidence' else
                       f"The Loss objective uses the ranking-selected sample contact/PAE terms with weights={_value(settings['objective_weights'])}.")
        add("search.measurement / rna_beam._measure_native_scores", measurement)
        add("search.max_proposal_requests / rna_beam / BranchingPolicy",
            f"Stop at evaluation budget exhaustion, parent exhaustion, proposal cap={settings['proposal_cap']} or "
            f"max_proposal_requests={_value(settings['proposal_request_budget'])} (null disables the request limit).")
    else:
        add("steps / native_flow.AcceptedSuccessorPolicy",
            f"Sequential search evaluates the initial candidate, then runs up to max(0, steps - 1) mutation/evaluation rounds with steps={_value(cfg.get('steps'))}.")
        add("use_metropolis_acceptance / Decisions",
            f"Selection compares each candidate with the last accepted candidate using the higher-is-better stage objective and hard gates; "
            f"use_metropolis_acceptance={_value(cfg.get('use_metropolis_acceptance'))}.")
        add("run._run_pipeline / mutator.proposal_batch",
            "One trajectory owns stage commits; beam retention is not selected. Evaluator worker/in_flight counts are unavailable for this route; proposal dispatch limits are listed separately.")
        add("steps / native_flow / StageManager",
            "Stop when the round budget is exhausted or the active stage early_stopping or prefix_early_stopping expression succeeds.")
    return facts


def build_execution_plan(cfg, *, repeats=None, gpus=None) -> ExecutionPlan:
    from astrolabe.design.repeats import materialize_repeat, plan_repeat_runs

    effective_repeats = repeats if repeats is not None else plan_repeat_runs(cfg)
    facts = [PlanFact("design.repeats", f"Plan {len(effective_repeats)} repeats.")]
    for repeat in effective_repeats:
        gpu = gpus[repeat.index % len(gpus)] if gpus is not None else None
        facts.append(PlanFact("design.repeats / materialize_repeat",
                              f"Repeat {repeat.number}/{repeat.total} uses seed={repeat.seed}, "
                              f"output base={_value(str(repeat.output) if repeat.output else None)}, GPU={_value(gpu)}, "
                              f"start={_value(repeat.start)}, initial_sequence={_value(repeat.initial_sequence)}."))
        facts.extend(_repeat_facts(materialize_repeat(cfg, repeat), repeat))
    return ExecutionPlan(tuple(facts))


def _repeat_facts(cfg, repeat):
    """Read the stage owner's selection properties without activating a stage."""
    from astrolabe.config.configuration import selects_repeat_design
    if selects_repeat_design(cfg):
        from astrolabe.design.configured_repeat_design import _search

        trial = cfg.stages.default.trial
        policy, evaluations, _ = _search(cfg, rounds_per_work=trial.rounds, seed=repeat.seed)
        return [
            PlanFact("DesignRun / RepeatDesignTrial", f"Read {cfg.system.coordinates}; "
                     f"{trial.rounds} complete coordinate rounds per Work, mutation_num=0."),
            PlanFact("DesignRun / shared policy", f"{policy.kind}, evaluation budget={evaluations}, "
                     f"max Work including the root={policy.max_work}."),
        ]

    from astrolabe.core.runtime_context import RuntimeContext
    from astrolabe.core.runtime_owners import RuntimeState
    from astrolabe.design.stage_manager import StageManager

    class StagePlanView(StageManager):
        # StageManager owns parsing, inheritance and weights. A preview only
        # changes the viewed stage; it cannot configure Loss or resolve a
        # mutation budget against a candidate that does not yet exist.
        def set_stage(self, stage_name):
            if stage_name not in self.stage_names:
                raise ValueError(f"Stage '{stage_name}' does not exist.")
            self.last_stage = getattr(self, "_current_stage", None)
            self._current_stage = stage_name
            self.current_setting = self.stage_args[stage_name]

    algorithm = validate_execution_selection(cfg)
    proposal_only = selects_proposal_only(cfg)
    if proposal_only:
        facts = [PlanFact("proposal_only / selects_proposal_only / run._run_pipeline",
                          "Select the proposal-only route using stages.default.")]
    else:
        facts = [PlanFact("search.algorithm / validate_execution_selection",
                          f"Search selects {(algorithm or SearchAlgorithm.SEQUENTIAL).value}.")]
        facts.extend(_search_facts(cfg, algorithm, repeat))
    if algorithm != SearchAlgorithm.RNA_BEAM:
        initializer = cfg.get("initializer")
        if not initializer or not initializer.get("kind"):
            raise ValueError("Plan unavailable: initializer.kind is required; select sequence_sampling, from_mutator or generator.")
        facts.append(PlanFact("initializer / normalize_construction_config",
                              f"Initialize using {_value(initializer)}."))
        if initializer.get("kind") == "from_mutator":
            facts.append(PlanFact("initializer.mutator / mutator.mutator_terms",
                                  f"The initialization Mutator is {_component(cfg, 'mutator', initializer['mutator'])}."))
    if not proposal_only and cfg.get("root_prediction_receipt") is not None:
        facts.append(PlanFact("root_prediction_receipt / configured_refinement._prepare_root_prediction_import",
                              f"The configured root prediction receipt is {_value(cfg.root_prediction_receipt)}; the execution owner validates it before importing the root."))
    facts.append(PlanFact("seqs / types",
                          f"Input sequence statements are {_value(cfg.get('seqs'))}; molecular types are {_value(cfg.get('types'))}."))
    from astrolabe.config.mutator_config import trajectory_buffer_capacity

    batch = (cfg.get("mutator") or {}).get("proposal_batch")
    settings = ProposalBatchConfig.parse(batch) if batch is not None else None

    capacity = trajectory_buffer_capacity(cfg, settings)
    if capacity is not None:
        facts.append(PlanFact("ASTROLABE_PROPOSAL_BUFFER_SIZE / TrajectoryProposalSupply",
                              f"Limit retained and in-flight supply slots to {capacity}; "
                              "reserve the intact batch before preparing optional sibling inputs."))

    manager = None
    if algorithm != SearchAlgorithm.RNA_BEAM:
        context = RuntimeContext(RuntimeState())
        stages = cfg.get("stages")
        if not stages or "default" not in stages:
            raise ValueError("Plan unavailable: stages.default is required; configure its mutators, evaluator, mutation_num and weighted_score_expression.")
        manager = StagePlanView(OmegaConf.to_container(stages, resolve=True, throw_on_missing=True),
                                loss_computer=None, runtime_context=context)
    stage_names = (["default"] if proposal_only else manager.stage_names) if manager is not None else ()
    for name in stage_names:
        manager.set_stage(name)
        prefix = f"Stage {name}"
        aliases = list(manager.current_mutator_weights)
        independent = settings is not None and settings.mode in {"pool", "unordered"}
        if independent:
            aliases.sort()
        mutators = (", " if independent else " -> ").join(
            _component(cfg, "mutator", alias) for alias in aliases)
        composition = (f"prepares independent same-parent proposals from Mutators {mutators} in canonical alias order"
                       if independent else f"selects Mutators in order {mutators}")
        if settings is not None and settings.mode in {"stack", "sequential"}:
            composition += "; each later Mutator consumes the preceding edits"
        cycle = proposal_mutator_cycle(cfg)
        if cycle:
            composition = (f"cycles independent single-Mutator proposals in order {', '.join(cycle)}, "
                           "starting at slot 0 for each parent; each slot uses the full stage mutation budget")
        else:
            composition += f"; weights={_value(manager.current_mutator_weights)}"
        facts.append(PlanFact(f"stages.{name} / StageManager",
                              f"{prefix} {composition}. "
                              f"The mutation_num policy is {_value(manager._resolve_stage_mutation_value())}; "
                              "the eligible selected sites and realized sequence differences are unavailable until each proposal."))
        evaluator = manager.resolve_stage_evaluator(manager.execution_setting)
        evaluation_subject = f"Initial evaluation in stage {name}" if proposal_only else prefix
        facts.append(PlanFact(f"stages.{name} / evaluator.evaluator_terms",
                              f"{evaluation_subject} evaluates complexes {_value(manager.current_oligo)} with {_component(cfg, 'evaluator', evaluator)}."))
        facts.append(PlanFact(f"stages.{name}.weighted_score_expression / loss / StageManager",
                              f"{evaluation_subject} computes Loss expression {_value(manager.current_weighted_score_expression)}; "
                              f"active_loss_terms={_value(manager.current_active_loss_terms)}. "
                              f"Configured Loss definitions and expression aliases are {_value(_loss_configuration(cfg, manager.current_active_loss_terms))}."))
        if proposal_only:
            continue
        facts.append(PlanFact(f"stages.{name} / StageManager",
                              f"{prefix} enters when _entrance={_value(manager.execution_setting._entrance)}; "
                              f"acceptance_gate={_value(manager.current_acceptance_gate)}, acceptance_threshold={_value(manager.current_acceptance_threshold)}, "
                              f"early_stopping={_value(manager.current_early_stopping)}, prefix_early_stopping={_value(manager.current_prefix_early_stopping)}; "
                              "null means no expression at that boundary."))
        gate = manager.get_transition_consistency_gate(name)
        if gate is not None:
            facts.append(PlanFact(f"stages.{name}.transition_consistency_gate / StageManager",
                                  f"{prefix} applies transition consistency gate {_value(asdict(gate))}."))

    if proposal_only:
        facts.append(PlanFact("run._propose_from_initial / load_or_evaluate_initial",
                              "Load the initial evaluation once, reusing an eligible validated debug cache or performing one initial evaluation."))
    if settings is not None:
        draw_scope = "in one bounded batch" if proposal_only else "per refill"
        facts.append(PlanFact("mutator.proposal_batch / ProposalBatchConfig.parse",
                              f"Draw up to {settings.count} composed proposals {draw_scope} with mode={settings.mode}, selection={settings.selection}, "
                              f"dispatch_count={settings.dispatch_count}, "
                              f"prefetch={_value(settings.prefetch)}; draws and native sample counts are separate budgets."))
        if proposal_only:
            facts.append(PlanFact("proposal_batch.run_proposal_batch",
                                  "Duplicate or infeasible draws can reduce the returned candidate count."))
        if settings.selection == "realized":
            facts.append(PlanFact("proposal_batch.run_proposal_batch / proposal_composition.realized_pool_draw",
                                  "Each Mutator supplies realized proposals; overlapping edits are resolved randomly "
                                  "under the stage-wide mutation budget. Indivisible samples stay whole. "
                                  "Mutators' probabilities are not averaged or ranked across models."))
        if settings.selection == "auto":
            facts.append(PlanFact("proposal_batch.run_proposal_batch",
                                  "Automatic pool selection is unavailable until live Mutator capabilities and stage weights are known; the runtime owner resolves it before drawing."))
    elif proposal_only:
        facts.append(PlanFact("run._propose_from_initial",
                              "Attempt one proposal with the ordered Mutator stack; this route requires the generated_structure evaluator."))
    else:
        facts.append(PlanFact("mutator.proposal_batch / run._run_pipeline",
                              "No proposal_batch pool is configured; proposal supply follows the selected search and Mutator owners. Native samples are not extra search evaluations."))
    if proposal_only:
        receipt = "proposals.json" if settings is not None else "proposal.json"
        facts.append(PlanFact("run._propose_from_initial / run._run_pipeline",
                              f"Write the {receipt} receipt in the run directory, then return without optimization rounds, proposal evaluation or candidate acceptance."))
    facts.append(PlanFact("out_dir / task_name / argparser.create_run_directory",
                          f"The configured output destination is {_value(cfg.get('out_dir'))}, task_name={_value(cfg.get('task_name'))}; "
                          "the final allocated run directory is unavailable before execution unless fixed by the repeat plan."))
    return facts


def _loss_configuration(cfg, active):
    loss = cfg.get("loss") or {}
    return {
        "loss_terms": {alias: term for alias, term in (loss.get("loss_terms") or {}).items()
                       if term is not None and (active is None or alias in active)},
        "expression_terms": loss.get("expression_terms") or {},
    }
