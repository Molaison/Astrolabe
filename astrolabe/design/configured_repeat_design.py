"""Lower the public repeat_design recipe into the existing typed run."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, fields
import json
from pathlib import Path

from omegaconf import OmegaConf

from .composition import DesignRun
from .io import atomic_json
from .operations import Components
from .repeat_design import RepeatDesignOperations, RepeatDesignTrial
from .runtime import Runtime
from .search import BeamSearchPolicy, TrajectorySearchPolicy
from .store import DataStore, JSONCodec
from .types import Conditioning, Sample, SamplingPolicy, key_for


OWNER = "repeat_design"


def _plain(value):
    return OmegaConf.to_container(value, resolve=True, throw_on_missing=True) if OmegaConf.is_config(value) else value


def _mapping(value, label, *, required=(), optional=()):
    value = _plain(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{label}: missing {sorted(missing)}, unknown {sorted(extra)}")
    return dict(value)


def _nonempty(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _integer(value, label, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def uses_rosetta_transform(cfg):
    from astrolabe.post_eval_hooks.typed_rosetta import ROSETTA_MINIMIZE

    try:
        alias = cfg["stages"]["default"]["trial"]["components"]["transform"]
        definition = cfg["components"][alias]
    except (IndexError, KeyError, TypeError):
        return False
    return definition.get("family") == "processor" and definition.get("type", "").lower() == ROSETTA_MINIMIZE


def _owners():
    # These modules register with the scientific family that owns each adapter.
    from astrolabe.conditioning.coordinate_frame import ConditioningRegistry
    from astrolabe.design.coordinate_scoring import MeasurementOperationRegistry, ObjectiveRegistry
    from astrolabe.evaluators.typed_archive import EvaluatorRegistry
    from astrolabe.initializers.typed_archive import InitializerRegistry
    from astrolabe.mutators.typed_packing import MutatorRegistry, PackingRegistry
    from astrolabe.post_eval_hooks import typed_rosetta  # noqa: F401 - owning registration
    from astrolabe.selectors.typed_archive import SelectorRegistry
    from astrolabe.structure_processors.typed_transform import ArtifactSelectionRegistry, StructureProcessorRegistry

    return {"initializer": InitializerRegistry, "evaluator": EvaluatorRegistry,
            "processor": StructureProcessorRegistry, "artifact_selection": ArtifactSelectionRegistry,
            "selector": SelectorRegistry, "packing": PackingRegistry, "mutator": MutatorRegistry,
            "conditioning": ConditioningRegistry, "measurement": MeasurementOperationRegistry,
            "objective": ObjectiveRegistry}


def _resume(cfg):
    search = cfg.get("search")
    recovery = cfg.get("recovery")
    if recovery is not None:
        if search.get("algorithm") != "sequential":
            raise ValueError("repeat_design beam recovery uses search.resume")
        recovery = _mapping(recovery, "recovery", required=("mode",), optional=("resume",))
        if recovery["mode"] != "durable":
            raise ValueError("repeat_design requires recovery.mode='durable'")
    resume = (recovery if recovery is not None else search).get("resume", False)
    if type(resume) is not bool:
        raise ValueError("repeat_design resume must be boolean")
    return resume


def _search(cfg, *, rounds_per_work, seed):
    search = _plain(cfg.get("search"))
    algorithm = search["algorithm"]
    if algorithm == "sequential":
        rounds = _integer(cfg.get("steps"), "steps") - 1
        budget = 1 + rounds * rounds_per_work
        policy = TrajectorySearchPolicy(
            rounds=rounds, offspring=1, max_work=rounds + 1, seed=seed, directions=("max",),
        )
    else:
        search = _mapping(
            search, "search", required=("algorithm", "max_generations", "max_evaluations"),
            optional=("width", "proposals_per_parent", "proposal_cap", "resume", "summary_format"),
        )
        rounds = _integer(search["max_generations"], "search.max_generations", minimum=0)
        budget = _integer(search["max_evaluations"], "search.max_evaluations")
        complete_work = (budget - 1) // rounds_per_work
        if rounds and not complete_work:
            raise ValueError("search.max_evaluations cannot fit the root and one complete repeat_design Work")
        cap = _integer(search.get("proposal_cap", max(1, complete_work)), "search.proposal_cap")
        policy = BeamSearchPolicy(
            rounds=rounds, width=_integer(search.get("width", 1), "search.width"),
            offspring=_integer(search.get("proposals_per_parent", 1), "search.proposals_per_parent"),
            max_work=1 + min(complete_work, cap), seed=seed, directions=("max",),
        )
    if search.get("summary_format") not in (None, "json"):
        raise ValueError("repeat_design summary_format must be null or json")
    return policy, budget, search


def lower_configured_repeat_design(cfg, *, data, seed, inspect_coordinates=True):
    """Resolve only components used by the stage, without creating a run or model."""
    from astrolabe.conditioning.coordinate_frame import CoordinateFrameRequest, FRAME
    from astrolabe.initializers.typed_archive import archive_context
    from astrolabe.design.repeats import configured_repeat_count

    if configured_repeat_count(cfg) != 1 or cfg.get("repeat_index", 0) != 0:
        raise ValueError("repeat_design requires exactly one outer repeat; set expansion and Trial rounds separately")
    from astrolabe.config.configuration import validate_execution_selection

    validate_execution_selection(cfg)
    resume = _resume(cfg)
    for key in ("explicit_core", "root_prediction_receipt", "structure_start",
                "pre_eval_hooks", "post_eval_hooks", "use_metropolis_acceptance"):
        if cfg.get(key):
            raise ValueError(f"repeat_design cannot consume {key}")
    raw_system = _mapping(cfg.get("system"), "system", required=("assembly", "coordinates", "chain_variables"))
    assembly = _nonempty(raw_system["assembly"], "system.assembly")
    path = Path(_nonempty(raw_system["coordinates"], "system.coordinates")).expanduser().resolve()
    variables = raw_system["chain_variables"]
    if not isinstance(variables, Mapping) or not variables:
        raise ValueError("system.chain_variables must name the physical chains and their variables")
    for chain, variable in variables.items():
        _nonempty(chain, "system.chain_variables chain")
        _nonempty(variable, "system.chain_variables variable")

    stages = _plain(cfg.get("stages"))
    stage_path = "stages.default"
    stage = _mapping(stages["default"], stage_path, required=("trial", "mutation_num"))
    if _integer(stage["mutation_num"], f"{stage_path}.mutation_num", minimum=0) != 0:
        raise ValueError("Archive coordinate proposals require stages.default.mutation_num=0")
    trial_options = _mapping(stage["trial"], f"{stage_path}.trial", required=("type", "rounds", "components", "artifact_index"),
                             optional=("conditioning_enforcement",))
    roles = tuple(item.name for item in fields(RepeatDesignOperations) if item.name != "condition")
    aliases = _mapping(trial_options["components"], f"{stage_path}.trial.components", required=roles, optional=("condition",))
    for role, alias in aliases.items():
        _nonempty(alias, f"{stage_path}.trial.components.{role}")
    if "conditioning_enforcement" in trial_options and "condition" not in aliases:
        raise ValueError("conditioning_enforcement requires a condition component")
    names = RepeatDesignOperations(**aliases)
    raw_components = cfg.get("components")
    if not isinstance(raw_components, Mapping):
        raise TypeError("components must name selected scientific adapters")
    selected = {}
    for alias in dict.fromkeys(aliases.values()):
        definition = _mapping(raw_components.get(alias), f"components.{alias}", required=("family", "type"), optional=("options",))
        _nonempty(definition["type"], f"components.{alias}.type")
        _nonempty(definition["family"], f"components.{alias}.family")
        if not isinstance(definition.get("options", {}), Mapping):
            raise TypeError(f"components.{alias}.options must be a mapping")
        selected[alias] = definition

    rounds_per_work = _integer(trial_options["rounds"], f"{stage_path}.trial.rounds")
    policy, budget, search = _search(cfg, rounds_per_work=rounds_per_work, seed=seed)
    root_sample = Sample(key_for("repeat-design/root/v1"), "root", seed, "0")
    if not inspect_coordinates:
        from importlib.util import find_spec

        if find_spec("gemmi") is None:
            # The setup planner can select Gemmi in an environment that does
            # not have it yet. Run and public dry-run both verify coordinates
            # and the full adapter capabilities with the selected environment.
            return None
    context = archive_context(data, path, assembly, variables)
    sampling = SamplingPolicy(key_for("archive-coordinate-proposal/v1"), data.put({}, JSONCodec()))
    parts = Components.from_config({"components": selected}, owners=_owners(), context=context,
                                   sampling={"coordinate": sampling})
    if resume and any(getattr(part, "resume_assets_verified", True) is False for part in parts):
        raise ValueError("Selected repeat_design operation does not provide portable native assets and state for resume")
    conditioner = None if names.condition is None else (
        parts.operation(names.condition, CoordinateFrameRequest, Conditioning), FRAME)
    trial = RepeatDesignTrial(system=context.system, parts=parts, operations=names, assemblies=(assembly,),
        rounds=trial_options["rounds"], artifact_index=trial_options["artifact_index"],
        ties=data.put([], JSONCodec()), state_weights=(1.0,), root_sample=root_sample, sampling="coordinate",
        conditioner=conditioner, enforcement=trial_options.get("conditioning_enforcement", "required"))
    selected_options = parts.selected_options()
    metric = selected_options[names.measure].get("metric")
    quantity = selected_options[names.assess].get("quantity")
    if metric is not None and quantity is not None and metric != quantity:
        raise ValueError(f"Objective selects {quantity!r}, but measurement publishes {metric!r}")
    artifact_count = getattr(trial.transform, "artifact_count", None)
    if artifact_count is not None and trial.artifact_index >= artifact_count:
        raise ValueError("Configured artifact index is outside the transform bank")
    effective = {"system": dict(raw_system, coordinates=str(path)),
                 "components": {alias: dict(definition, options=selected_options[alias])
                                for alias, definition in selected.items()},
                 "stages": stages, "search": search, "seed": seed, "steps": cfg.get("steps"),
                 "recovery": _plain(cfg.get("recovery")),
                 "task_name": cfg.get("task_name"), "out_dir": str(cfg.get("out_dir"))}
    return context, parts, trial, policy, budget, effective


def _check_native_dependencies(parts):
    for part in parts:
        check = getattr(part, "startup_check", None)
        if check is not None:
            check()


def validate_configured_repeat_design(cfg, *, preview_messages=None, inspect_coordinates=True, require_inputs=False):
    from .repeats import plan_repeat_runs

    repeat, = plan_repeat_runs(cfg)
    if repeat.output is None or repeat.start is not None or repeat.initial_sequence is not None:
        raise ValueError("repeat_design requires out_dir and starts from system.coordinates")
    if repeat.index != 0:
        raise ValueError("repeat_design supports exactly one outer repeat")
    lowered = lower_configured_repeat_design(cfg, data=DataStore(), seed=repeat.seed,
                                            inspect_coordinates=inspect_coordinates)
    if lowered is not None:
        _, parts, _, _, _, _ = lowered
        if require_inputs:
            _check_native_dependencies(parts)
        if preview_messages is not None:
            for part in parts:
                descriptor = part.descriptor
                schema = descriptor.options_schema
                details = {
                    "owner": schema.owner,
                    "version": schema.version,
                    "json_schema": json.loads(schema.json_schema),
                    "effective_options": json.loads(schema.effective_options_json),
                    "capabilities": [asdict(capability) for capability in descriptor.capabilities],
                }
                preview_messages.append(f"SELECTED {descriptor.alias} {json.dumps(details, sort_keys=True)}")


def run_configured_repeat_design(cfg, repeat):
    from astrolabe.config import run_config_lifecycle
    from astrolabe.runtime.runtime_support import atomic_text_writer

    if repeat.total != 1 or repeat.output is None or repeat.start is not None or repeat.initial_sequence is not None:
        raise ValueError("repeat_design requires one output and the configured archive start")
    output = repeat.output.resolve()
    # The existing Runtime lock protects the journal. Only a fresh owned output
    # or an explicit continuation of that exact journal may publish reports.
    resume = _resume(cfg)
    journal = output / "journal.sqlite"
    effective_path = output / "config.yaml"
    if resume and not (journal.is_file() and effective_path.is_file()):
        raise ValueError("repeat_design resume requires the original journal.sqlite and config.yaml")
    data = DataStore(output / "data")
    context, parts, trial, policy, budget, effective = lower_configured_repeat_design(cfg, data=data, seed=repeat.seed)
    _check_native_dependencies(parts)
    if not resume:
        try:
            output.mkdir(parents=True)
        except FileExistsError as exc:
            raise ValueError("repeat_design needs a new output directory or an explicit resume of its journal") from exc
    with Runtime(parts, root=output, data=data, budgets={"evaluation": budget},
                 require_existing=resume) as runtime:
        if not resume:
            effective.update(out_dir=str(output), repeat_index=repeat.index, repeats=repeat.total)
            with atomic_text_writer(effective_path) as stream:
                OmegaConf.save(OmegaConf.create(effective), stream)
        provenance_path = output / "provenance.json"
        provenance_args = OmegaConf.merge(OmegaConf.load(effective_path), {
            "named_files": {"coordinate_archive": effective["system"]["coordinates"]},
        })
        terminal = resume and (run_config_lifecycle._load_provenance(provenance_path) or {}).get("state") == "completed"
        if not resume:
            run_config_lifecycle.start_run_provenance(provenance_args)
        try:
            result = DesignRun(context.system, context.initial, trial, policy, runtime).run()
            attempts = runtime.attempts()
            summary = {"owner": OWNER, "selected": str(result.manifest.selected_summary),
                       "journal": str(result.manifest.journal), "config": str(effective_path),
                       "provenance": str(provenance_path),
                       "completed_work": sum(record.status == "completed" for record in runtime.history.records),
                       "attempts": len(attempts),
                       "evaluations": sum(item.status == "completed" and item.key.named_round.endswith("/predict")
                                          for item in attempts)}
            atomic_json(output / "repeat_design.json", summary)
        except BaseException as error:
            if not terminal:
                state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                run_config_lifecycle.finish_run_provenance(provenance_args, state, error=error)
            raise
        if not terminal:
            run_config_lifecycle.finish_run_provenance(provenance_args, "completed")
        return summary
