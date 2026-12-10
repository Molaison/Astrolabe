from __future__ import annotations

import logging
import os
import pathlib
import sys
import typing
from dataclasses import dataclass
from omegaconf import OmegaConf

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.runtime.runtime_support import ResourceOwner
from astrolabe.evaluators.registry import EvaluatorRegistry, register_evaluator_factory
from astrolabe.utils.mmcif_fallback import (
    ensure_centered_pdb_fallback,
    load_pose_with_optional_mmcif_pdb_fallback,
)


def _execution_controls(conf) -> tuple[typing.Any, dict[str, typing.Any]]:
    from astrolabe.runtime.model_execution import execution_mode

    if conf is None:
        return execution_mode(), {}
    canonical = conf.pop("execution_mode", None) if "execution_mode" in conf else None
    legacy = conf.pop("execution", None) if "execution" in conf else None
    if (
        canonical is not None
        and legacy is not None
        and execution_mode(canonical) is not execution_mode(legacy)
    ):
        raise ValueError(
            "execution_mode and its legacy execution alias disagree; specify one value."
        )
    value = canonical if canonical is not None else legacy
    options: dict[str, typing.Any] = {}
    for config_key, option_key in (
        ("execution_python_bin", "python_bin"),
        ("execution_cwd", "cwd"),
        ("execution_env", "env"),
        ("execution_request_timeout", "request_timeout"),
        ("execution_max_frame_bytes", "max_frame_bytes"),
    ):
        if config_key in conf:
            options[option_key] = conf.pop(config_key)
    if options.get("env") is not None:
        options["env"] = {
            str(key): str(value) for key, value in dict(options["env"]).items()
        }
    return execution_mode(value), options


def shutdown_model_handles(*values: typing.Any) -> None:
    seen: set[int] = set()

    def shutdown(value: typing.Any) -> None:
        if value is None or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            for item in value.values():
                shutdown(item)
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                shutdown(item)
            return
        close = getattr(value, "shutdown", None)
        if callable(close):
            close()

    for value in values:
        shutdown(value)


def _resolve_alphafold2_import_root(data_dir: str | pathlib.Path | None) -> pathlib.Path | None:
    vendor_root = pathlib.Path(__file__).resolve().parents[2] / "vendor" / "alphafold2"
    if not data_dir:
        if (vendor_root / "alphafold" / "common" / "protein.py").exists():
            return vendor_root
        return None
    data_path = pathlib.Path(str(data_dir)).expanduser().resolve()
    candidates = [data_path, data_path.parent]
    for candidate in candidates:
        if (candidate / "alphafold" / "common" / "protein.py").exists():
            if (
                not _alphafold2_supports_initial_prev_pos(candidate)
                and _alphafold2_supports_initial_prev_pos(vendor_root)
            ):
                return vendor_root
            return candidate
    # Installed environments commonly keep only params/ in data_dir.
    # Prefer the pinned, patched source over an unrelated site-package fallback.
    if (vendor_root / "alphafold" / "common" / "protein.py").exists():
        return vendor_root
    return None


def _alphafold2_supports_initial_prev_pos(import_root: pathlib.Path) -> bool:
    modules_path = import_root / "alphafold" / "model" / "modules.py"
    if not modules_path.exists():
        return (import_root / "alphafold" / "common" / "protein.py").exists()
    return "initial_prev_pos" in modules_path.read_text(encoding="utf-8")


def _ensure_alphafold2_import_path(data_dir: str | pathlib.Path | None) -> None:
    import_root = _resolve_alphafold2_import_root(data_dir)
    if import_root is None:
        return
    import_root_str = str(import_root)
    if import_root_str not in sys.path:
        sys.path.insert(0, import_root_str)


def _merge_conf_with_defaults(
    evaluator_conf,
    evaluator_name: str,
    override_conf,
    *,
    alias: str,
):
    from astrolabe.config.component_config import merge_component_config

    try:
        evaluator_name = {"mol-1": "mol1"}.get(evaluator_name, evaluator_name)
        merged = merge_component_config(evaluator_conf, evaluator_name, override_conf, family="evaluator")
        merged.pop("_type", None)
        return merged
    except Exception as exc:
        raise ValueError(f"Invalid evaluator config for alias {alias!r}: {exc}") from exc


def construct_evaluators(
    evaluator_conf,
    raw_model_results_dir,
    oligo_names=None,
    *,
    enabled_aliases: list[str] | None = None,
    resource_owner: ResourceOwner | None = None,
):
    owner = resource_owner if resource_owner is not None else ResourceOwner()
    try:
        from astrolabe.config.evaluator_startup import initialization_options, initialize_plan

        if isinstance(evaluator_conf, list) or OmegaConf.is_list(evaluator_conf):
            raise ValueError("evaluator must be a mapping; select multiple aliases with stages.<stage>.evaluator: [alias1, alias2]")
        workers, seed = initialization_options(evaluator_conf)
        selected_aliases = (
            {str(a) for a in enabled_aliases} if enabled_aliases is not None else None
        )

        plan = []
        terms = evaluator_conf.evaluator_terms
        if selected_aliases is not None:
            missing = sorted(alias for alias in selected_aliases if terms.get(alias) is None)
            if missing:
                raise ValueError(f"Selected evaluator aliases are undefined or disabled: {missing}")
        for alias, conf in terms.items():
            # Allow turning off evaluators via config overlays by setting them to null.
            if conf is None:
                continue
            if selected_aliases is not None and str(alias) not in selected_aliases:
                continue
            name = conf.get("_type") if hasattr(conf, "get") else None
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"evaluator.evaluator_terms.{alias}._type: expected a non-empty evaluator type")
            name = name.strip().lower()

            try:
                factory = EvaluatorRegistry.get(name)
            except KeyError as exc:
                available = ", ".join(EvaluatorRegistry.list_available()) or "<none>"
                raise ValueError(
                    f"Unknown evaluator name {name!r} for alias {alias!r}. Available evaluator types: {available}"
                ) from exc

            try:
                term_conf = _merge_conf_with_defaults(evaluator_conf, name, conf, alias=alias)
                from astrolabe.config.backend_startup import validate_backend_settings

                validation_conf = term_conf
                if name == "protenix" and _protenix_constraint_checkpoint_required(term_conf):
                    validation_conf = _protenix_constraint_config(evaluator_conf, term_conf)
                errors = validate_backend_settings(
                    "evaluator", name, OmegaConf.to_container(validation_conf),
                    path=f"evaluator.evaluator_terms.{alias}", check_paths=True,
                )
                if errors:
                    raise ValueError("; ".join(errors))
                if name not in {"esmfold2", "bioemu2"}:
                    _execution_controls(OmegaConf.create(OmegaConf.to_container(term_conf)))
            except Exception as exc:
                raise ValueError(f"Invalid evaluator config for alias {alias!r} ({name}): {exc}") from exc
            plan.append((alias, name, factory, term_conf))

        def build(entry):
            alias, _name, factory, term_conf = entry
            from urllib.parse import quote

            evaluator = factory(
                term_conf,
                alias=alias,
                raw_model_results_dir=pathlib.Path(raw_model_results_dir) / "evaluators" / ("alias-" + quote(str(alias), safe="")),
                oligo_names=oligo_names,
                evaluator_conf=evaluator_conf,
            )
            owner.add(evaluator, f"evaluators.{alias}")
            setattr(evaluator, "alias", str(alias))
            return evaluator

        evaluators = initialize_plan(
            # initialize_plan drains all constructors before propagating failure.
            # This owner then closes every returned object, including one whose
            # alias assignment failed, once across all component families.
            plan, build, lambda value: None, workers=workers, seed=seed
        )
        return evaluators
    except BaseException:
        while True:
            try:
                owner.close()
                break
            except BaseException:
                logging.exception("Failed to clean up resources after construction error")
        raise


@register_evaluator_factory("bioemu2", _existing=True)
def _build_bioemu2_evaluator(term_conf, *, alias, raw_model_results_dir, oligo_names, evaluator_conf):
    from astrolabe.evaluators.bioemu2 import BioEmu2Evaluator

    conf = _merge_conf_with_defaults(evaluator_conf, "bioemu2", term_conf, alias=alias)
    options = OmegaConf.to_container(conf, resolve=True) if conf is not None else {}
    mode = options.pop("execution_mode", None)
    legacy = options.pop("execution", None)
    if mode is not None and legacy is not None and mode != legacy:
        raise ValueError("BioEmu2 execution_mode and execution disagree")
    return BioEmu2Evaluator(
        output_dir=raw_model_results_dir / "bioemu2" / str(alias),
        execution_mode=mode or legacy or "daemon", **options,
    )


@register_evaluator_factory("alphafold3", _existing=True)
def _build_alphafold3_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.core.component_contracts import af3_service_socket
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator
    from astrolabe.evaluators.wrappers.alphafold3 import alphafold3_setup
    from astrolabe.evaluators.af3_featurisation_settings import featurisation_environment

    af3_conf = _merge_conf_with_defaults(
        evaluator_conf, "alphafold3", term_conf, alias=alias
    )
    if af3_conf is None:
        raise ValueError("AlphaFold3 configuration is missing.")
    mode, execution_options = _execution_controls(af3_conf)
    service_socket = af3_service_socket(getattr(af3_conf, "service_socket", None))
    image_python = os.environ.get("ASTROLABE_AF3_PYTHON")
    if image_python:
        from astrolabe.evaluators.af3_lifecycle import af3_runtime_python

        af3_runtime_python(execution_options.get("python_bin"), image_python)
        if (pathlib.Path(sys.executable).parent != pathlib.Path(image_python).parent
                and mode.value != "daemon" and not service_socket):
            raise ValueError(
                "This image isolates AF3 Triton in its model-owner process; "
                "select execution_mode=daemon or attach an AF3 service."
            )
    if service_socket:
        with featurisation_environment(af3_conf):
            model_runner = alphafold3_setup(af3_conf)
    elif mode.value == "daemon":
        from astrolabe.evaluators.native_daemons import NativeAF3Runner

        model_runner = NativeAF3Runner(af3_conf, **execution_options)
    else:
        with featurisation_environment(af3_conf):
            model_runner = alphafold3_setup(af3_conf)
    evaluator = AlphaFold3Evaluator(model_runner, raw_model_results_dir / "alphafold3", af3_conf)
    evaluator.pre_eval_hooks_config = getattr(evaluator_conf, "pre_eval_hooks", None)
    return evaluator


@register_evaluator_factory("rf3", _existing=True)
def _build_rf3_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator
    from astrolabe.evaluators.wrappers.rf3 import rf3_setup

    rf3_conf = _merge_conf_with_defaults(evaluator_conf, "rf3", term_conf, alias=alias)
    if rf3_conf is None:
        raise ValueError("RF3 configuration is missing.")
    mode, _ = _execution_controls(rf3_conf)
    if mode.value == "daemon" and not rf3_conf.get("python_bin"):
        rf3_conf.python_bin = sys.executable
    # Input assembly policy is consumed by the adapter, not the model service.
    runner_conf = rf3_conf
    if "require_untemplated_sequence" in rf3_conf:
        runner_conf = OmegaConf.masked_copy(rf3_conf, [k for k in rf3_conf if k != "require_untemplated_sequence"])
    model_runner = rf3_setup(runner_conf)
    return RoseTTAFold3Evaluator(model_runner, raw_model_results_dir / "rf3", rf3_conf)


@register_evaluator_factory("alphafold2", _existing=True)
def _build_alphafold2_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    if oligo_names is None:
        raise ValueError("AlphaFold2 evaluator requires the list of oligomers.")

    af2_conf = _merge_conf_with_defaults(
        evaluator_conf, "alphafold2", term_conf, alias=alias
    )
    mode, execution_options = _execution_controls(af2_conf)
    af2_kwargs = {}
    if af2_conf is not None:
        af2_kwargs = OmegaConf.to_container(af2_conf, resolve=True)
    _ensure_alphafold2_import_path(af2_kwargs.get("data_dir"))

    from astrolabe.evaluators.alphafold2 import AlphaFold2Evaluator

    if mode.value == "daemon":
        from astrolabe.evaluators.native_daemons import build_af2_daemon_runners

        model_runner = build_af2_daemon_runners(
            list(oligo_names),
            af2_kwargs,
            **execution_options,
        )
    else:
        from astrolabe.evaluators.wrappers.alphafold import alphafold_setup

        model_runner = alphafold_setup(
            oligo_names=oligo_names,
            **af2_kwargs,
        )
    return AlphaFold2Evaluator(model_runner, raw_model_results_dir / "alphafold2")


def _esmfold_kwargs_from_config(config) -> dict[str, typing.Any]:
    kwargs: dict[str, typing.Any] = {}
    if config is None:
        return kwargs
    if isinstance(config, dict):
        container: typing.Any = dict(config)
    else:
        container = OmegaConf.to_container(config, resolve=True)
    if isinstance(container, dict):
        model_name = container.get("model_name")
        device = container.get("device")
        if model_name is not None:
            kwargs["model_name"] = str(model_name)
        if device is not None:
            kwargs["device"] = str(device)
    return kwargs


def _esmfold2_kwargs_from_config(config) -> dict[str, typing.Any]:
    from astrolabe.core.component_contracts import esmfold2_arguments

    if config is None:
        return {}
    return esmfold2_arguments(dict(config))


@register_evaluator_factory("esmfold", _existing=True)
def _build_esmfold_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.esmfold import ESMFoldEvaluator

    esmfold_conf = _merge_conf_with_defaults(
        evaluator_conf, "esmfold", term_conf, alias=alias
    )
    mode, execution_options = _execution_controls(esmfold_conf)
    kwargs = _esmfold_kwargs_from_config(esmfold_conf)
    if mode.value == "daemon":
        from astrolabe.evaluators.native_daemons import NativeESMFoldModel

        kwargs["model"] = NativeESMFoldModel(**kwargs, **execution_options)
    return ESMFoldEvaluator(**kwargs)


@register_evaluator_factory("esmfold2", _existing=True)
def _build_esmfold2_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator

    esmfold2_conf = _merge_conf_with_defaults(
        evaluator_conf, "esmfold2", term_conf, alias=alias
    )
    return ESMFold2Evaluator(
        raw_model_results_dir=raw_model_results_dir / "esmfold2",
        **_esmfold2_kwargs_from_config(esmfold2_conf),
    )


@register_evaluator_factory("chai1", _existing=True)
def _build_chai1_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.chai1 import Chai1Evaluator

    chai_conf = _merge_conf_with_defaults(evaluator_conf, "chai1", term_conf, alias=alias)
    if chai_conf is None:
        raise ValueError("Chai1 configuration is missing.")
    mode, execution_options = _execution_controls(chai_conf)
    model_runner = None
    if mode.value == "daemon":
        from astrolabe.evaluators.native_daemons import NativeChai1Runner

        model_runner = NativeChai1Runner(chai_conf, **execution_options)
    return Chai1Evaluator(
        chai_conf,
        raw_model_results_dir / "chai1",
        model_runner=model_runner,
    )


@register_evaluator_factory("boltz", _existing=True)
def _build_boltz_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.boltz import BoltzEvaluator
    from astrolabe.evaluators.wrappers.boltz import Boltz1Runner

    boltz_conf = _merge_conf_with_defaults(evaluator_conf, "boltz", term_conf, alias=alias)
    if boltz_conf is None:
        raise ValueError("Boltz configuration is missing.")
    mode, execution_options = _execution_controls(boltz_conf)
    if mode.value == "daemon":
        from astrolabe.evaluators.native_daemons import NativeBoltz1Runner

        model_runner = NativeBoltz1Runner(boltz_conf, **execution_options)
    else:
        model_runner = Boltz1Runner(boltz_conf)
    return BoltzEvaluator(model_runner, raw_model_results_dir / "boltz")


@register_evaluator_factory("mol1", _existing=True)
@register_evaluator_factory("mol-1", _existing=True)
def _build_mol1_evaluator(
    term_conf, *, alias, raw_model_results_dir, oligo_names, evaluator_conf,
):
    from astrolabe.evaluators.mol1 import Mol1Evaluator
    from astrolabe.evaluators.wrappers.mol1 import Mol1Runner
    from astrolabe.core.binding_site import has_binding_site_config

    config = _merge_conf_with_defaults(evaluator_conf, "mol1", term_conf, alias=alias)
    try:
        input_factory = resolve_runtime_context().input_factory
        static_binding_site = input_factory.binding_site
        dynamic_enabled = bool(input_factory.dynamic_binding_site_enabled)
    except RuntimeError:
        static_binding_site, dynamic_enabled = None, False
    # A dynamic site may arrive after initialization, just as with Protenix.
    # Static guidance is only an initial hint; each merged job is checked again.
    if dynamic_enabled:
        config.dynamic_binding_site = True
    runner = Mol1Runner.from_config(config, constraint_hint=has_binding_site_config(static_binding_site))
    return Mol1Evaluator(runner, raw_model_results_dir / "mol1")


@register_evaluator_factory("opendde", _existing=True)
def _build_opendde_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.opendde import OpenDDEEvaluator
    from astrolabe.evaluators.wrappers.opendde import OpenDDERunner

    opendde_conf = _merge_conf_with_defaults(
        evaluator_conf, "opendde", term_conf, alias=alias
    )
    if opendde_conf is None:
        raise ValueError("OpenDDE configuration is missing.")
    model_runner = OpenDDERunner.from_config(opendde_conf)
    return OpenDDEEvaluator(model_runner, raw_model_results_dir / "opendde")


@register_evaluator_factory("protenix", _existing=True)
def _build_protenix_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.protenix import ProtenixEvaluator
    from astrolabe.evaluators.wrappers.protenix import ProtenixRunner

    protenix_conf = _merge_conf_with_defaults(
        evaluator_conf, "protenix", term_conf, alias=alias
    )
    if protenix_conf is None:
        raise ValueError("Protenix configuration is missing.")
    mode, execution_options = _execution_controls(protenix_conf)
    use_constraints = protenix_conf.get("use_constraints", True)
    if not isinstance(use_constraints, bool):
        raise ValueError(
            f"Protenix evaluator alias {alias!r} use_constraints must be boolean."
        )
    constraint_checkpoint = _protenix_constraint_checkpoint_required(protenix_conf)
    if "use_constraints" in protenix_conf:
        del protenix_conf["use_constraints"]
    if "dynamic_binding_site" in protenix_conf:
        del protenix_conf["dynamic_binding_site"]
    if constraint_checkpoint:
        # The native checkpoint preset owns its constraint embedder architecture.
        protenix_conf = _protenix_constraint_config(evaluator_conf, protenix_conf)
        ckpt_path = protenix_conf.load_checkpoint_path
        import os as _os

        if not _os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"constraint guidance is set but Protenix constraint checkpoint is missing: {ckpt_path}"
            )

    protenix_conf.dump_dir = raw_model_results_dir / "protenix"
    if mode.value == "daemon":
        from astrolabe.evaluators.native_daemons import NativeProtenixRunner

        model_runner = NativeProtenixRunner(protenix_conf, **execution_options)
    else:
        model_runner = ProtenixRunner(protenix_conf)
    return ProtenixEvaluator(model_runner, use_constraints=use_constraints)


def _protenix_constraint_checkpoint_required(options):
    from astrolabe.core.component_contracts import protenix_uses_constraint_checkpoint

    input_factory = resolve_runtime_context().input_factory
    return protenix_uses_constraint_checkpoint(
        options,
        binding_site=input_factory.binding_site,
        constraint=input_factory.backend_constraint_ir,
        dynamic_binding_site_enabled=input_factory.dynamic_binding_site_enabled,
    )


def _protenix_constraint_config(evaluator_conf, options):
    from astrolabe.config.component_config import merge_component_config
    from astrolabe.core.component_contracts import PROTENIX_CONSTRAINT_CHECKPOINT_REFERENCE

    selected = OmegaConf.to_container(options, resolve=False)
    selected.update(model_name="protenix_base_constraint_v0.5.0",
                    load_checkpoint_path=PROTENIX_CONSTRAINT_CHECKPOINT_REFERENCE)
    try:
        config = merge_component_config(evaluator_conf, (), selected)
    except Exception as exc:
        raise ValueError(
            "constraint guidance is set but failed to resolve `weight_path.protenix_constraint` "
            f"for Protenix: {exc}"
        ) from exc
    path = config.load_checkpoint_path
    if not isinstance(path, str) or not path.strip() or path == "???":
        raise ValueError("constraint guidance requires `weight_path.protenix_constraint`")
    return config


@register_evaluator_factory("rhofold", _existing=True)
def _build_rhofold_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.rhofold import RhoFoldEvaluator

    rhofold_conf = _merge_conf_with_defaults(
        evaluator_conf, "rhofold", term_conf, alias=alias
    )
    if rhofold_conf is None:
        raise ValueError("RhoFold configuration is missing.")

    ckpt = getattr(rhofold_conf, "checkpoint", None)
    if not ckpt:
        raise ValueError("RhoFold checkpoint is missing (`evaluator.rhofold.checkpoint`).")

    mode, execution_options = _execution_controls(rhofold_conf)
    if mode.value == "daemon":
        from astrolabe.evaluators.native_daemons import NativeRhoFoldRunner

        model_runner = NativeRhoFoldRunner(rhofold_conf, **execution_options)
    else:
        import torch
        from rhofold.config import rhofold_config
        from rhofold.rhofold import RhoFold

        model_runner = RhoFold(rhofold_config)
        state = torch.load(str(ckpt), map_location=torch.device("cpu"))
        model_runner.load_state_dict(state["model"])
        model_runner.eval()

    return RhoFoldEvaluator(
        model_runner,
        raw_model_results_dir / "rhofold",
        rhofold_conf,
    )


@register_evaluator_factory("dummy", _existing=True)
def _build_dummy_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.dummy import DummyEvaluator

    kwargs: dict[str, typing.Any] = {}
    if term_conf is not None:
        try:
            container = OmegaConf.to_container(term_conf, resolve=True)
        except Exception as exc:
            raise ValueError(
                f"Failed to resolve dummy evaluator config for alias {alias!r}: {exc}"
            ) from exc
        if isinstance(container, dict):
            kwargs.update(container)
    if kwargs.get("write_structure") and kwargs.get("structure_dir") is None:
        kwargs["structure_dir"] = raw_model_results_dir / "dummy"
    return DummyEvaluator(**kwargs)


@register_evaluator_factory("sequence", _existing=True)
def _build_sequence_evaluator(
    term_conf, *, alias, raw_model_results_dir, oligo_names, evaluator_conf,
):
    raise ValueError(
        "Evaluator _type: sequence is retired; remove this evaluator term and set "
        "stages.<stage>.evaluator: [] for sequence-only Loss without structure prediction."
    )


def _rna_evaluator_factory(backend):
    def build(
        term_conf, *, alias, raw_model_results_dir, oligo_names, evaluator_conf,
    ):
        from astrolabe.evaluators.rna import RnaEvaluator

        conf = _merge_conf_with_defaults(
            evaluator_conf, backend, term_conf, alias=alias,
        )
        settings = OmegaConf.to_container(conf, resolve=True) if conf is not None else {}
        return RnaEvaluator(backend, raw_model_results_dir / backend, settings)

    return build


from astrolabe.evaluators.rna import RNA_BACKENDS

for _rna_backend in RNA_BACKENDS:
    EvaluatorRegistry.register(_rna_backend, _rna_evaluator_factory(_rna_backend), _existing=True)


@register_evaluator_factory("generated_structure", _existing=True)
def _build_generated_structure_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.generated_structure import GeneratedStructureEvaluator

    conf = _merge_conf_with_defaults(
        evaluator_conf, "generated_structure", term_conf, alias=alias
    )
    if conf is None:
        raise ValueError("generated_structure.initial_structures is required")
    return GeneratedStructureEvaluator(**OmegaConf.to_container(conf, resolve=True))


@register_evaluator_factory("rosetta_crystal", _existing=True)
def _build_rosetta_crystal_evaluator(
    term_conf,
    *,
    alias,
    raw_model_results_dir,
    oligo_names,
    evaluator_conf,
):
    from astrolabe.evaluators.rosetta_crystal import RosettaCrystalEvaluator

    try:
        kwargs = OmegaConf.to_container(term_conf, resolve=True)
    except Exception as exc:
        raise ValueError(
            f"Failed to resolve rosetta_crystal evaluator config for alias {alias!r}: {exc}"
        ) from exc
    if not isinstance(kwargs, dict):
        raise ValueError("rosetta_crystal evaluator configuration must be a mapping")
    return RosettaCrystalEvaluator(
        **kwargs,
        raw_model_results_dir=raw_model_results_dir / "rosetta_crystal",
    )


# noinspection PyUnresolvedReferences
@dataclass
class ComplexPoses:
    poses: dict[str, "pyrosetta.Pose"]

    @classmethod
    def construct_complex_poses(cls, eval_result):
        import pyrosetta

        poses = {}
        runtime_resources = resolve_runtime_context().runtime_resources
        try:
            extra_residue_params = sorted(
                pathlib.Path(runtime_resources.out_dir).glob("raw_model_results/*.params")
            )
        except RuntimeError:
            extra_residue_params = []
        try:
            allow_mmcif_pdb_fallback = bool(runtime_resources.allow_mmcif_pdb_fallback)
        except RuntimeError:
            allow_mmcif_pdb_fallback = False
        artifacts = getattr(eval_result, "artifacts", None)
        if artifacts is not None:
            structures = artifacts.structures
        elif hasattr(eval_result, "complex_paths"):
            structures = eval_result.complex_paths
        else:
            raise AttributeError("evaluation result has no structure view")
        for oligo_name, complex_path in structures.items():
            complex_path_str = str(complex_path)
            pose = load_pose_with_optional_mmcif_pdb_fallback(
                pyrosetta,
                complex_path_str,
                allow_mmcif_pdb_fallback=allow_mmcif_pdb_fallback,
                fallback_builder=ensure_centered_pdb_fallback,
                extra_residue_params=extra_residue_params,
            )
            poses[oligo_name] = pose
        return cls(poses)
