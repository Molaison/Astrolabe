"""Prepare single-file RF3 inputs in-process and apply REPLACE conformers."""
from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np


def _invoke_with_signature(func: Any, candidate_kwargs: dict[str, Any]) -> tuple[bool, Any]:
    """Call ``func`` using only parameters declared in its signature.

    Returns ``(False, None)`` if ``func`` requires a parameter not present in
    ``candidate_kwargs`` or cannot be inspected safely.
    """
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False, None

    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    for name, param in signature.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in candidate_kwargs:
            value = candidate_kwargs[name]
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_args.append(value)
            else:
                kw_args[name] = value
        elif param.default is inspect.Parameter.empty:
            return False, None

    return True, func(*pos_args, **kw_args)


def _is_parsed_inference_input(value: Any) -> bool:
    return (
        value is not None
        and not isinstance(value, (str, bytes, os.PathLike, list, tuple))
        and hasattr(value, "atom_array")
    )


def _normalize_loaded_inputs(result: Any) -> list[Any]:
    if result is None:
        return []
    if _is_parsed_inference_input(result):
        return [result]
    return list(result)


def load_inference_inputs_in_process(
    run_kwargs: dict[str, Any],
    *,
    fallback_to_pool: bool = True,
) -> list[Any] | None:
    """Parse a single RF3 input file in-process without ProcessPoolExecutor fork.

    When ``run_kwargs["inputs"]`` is a single file (not a directory), invokes
    ``rf3.utils.inference._process_single_path`` directly after inspecting its
    signature. Falls back to ``prepare_inference_inputs_from_paths`` only when
    ``_process_single_path`` is unavailable/incompatible or ``inputs`` is not a
    single file (and ``fallback_to_pool`` is True).
    """
    from rf3.utils import inference as rf3_inference

    raw_inputs = run_kwargs.get("inputs")
    if isinstance(raw_inputs, (str, os.PathLike)):
        input_path = Path(raw_inputs)
        if input_path.is_file():
            process_single = getattr(rf3_inference, "_process_single_path", None)
            if callable(process_single):
                candidate_kwargs = {
                    "path": input_path,
                    "existing_outputs_dir": run_kwargs.get("existing_outputs_dir"),
                    "sharding_pattern": run_kwargs.get("sharding_pattern"),
                    "template_selection": run_kwargs.get("template_selection"),
                    "ground_truth_conformer_selection": run_kwargs.get(
                        "ground_truth_conformer_selection"
                    ),
                    "add_missing_atoms": run_kwargs.get("add_missing_atoms", True),
                }
                matched, result = _invoke_with_signature(process_single, candidate_kwargs)
                if matched:
                    return _normalize_loaded_inputs(result)

    if not fallback_to_pool:
        return None

    prepare_fn = rf3_inference.prepare_inference_inputs_from_paths
    fallback_kwargs = {
        "inputs": raw_inputs,
        "existing_outputs_dir": run_kwargs.get("existing_outputs_dir"),
        "sharding_pattern": run_kwargs.get("sharding_pattern"),
        "template_selection": run_kwargs.get("template_selection"),
        "ground_truth_conformer_selection": run_kwargs.get(
            "ground_truth_conformer_selection"
        ),
        "add_missing_atoms": run_kwargs.get("add_missing_atoms", True),
    }
    matched, result = _invoke_with_signature(prepare_fn, fallback_kwargs)
    if matched:
        return _normalize_loaded_inputs(result)
    return _normalize_loaded_inputs(
        prepare_fn(
            raw_inputs,
            template_selection=run_kwargs.get("template_selection"),
            ground_truth_conformer_selection=run_kwargs.get(
                "ground_truth_conformer_selection"
            ),
            add_missing_atoms=run_kwargs.get("add_missing_atoms", True),
        )
    )


def prepare_single_input_in_process(run_kwargs: dict[str, Any]) -> bool:
    """Convert a single path-backed RF3 input into InferenceInput in-process.

    Leaves ``run_kwargs["inputs"]`` untouched and returns ``False`` when
    ``inputs`` is not a single existing file or ``rf3.utils.inference`` is
    unavailable (for example, in minimal mock-engine environments).
    """
    raw_inputs = run_kwargs.get("inputs")
    if not isinstance(raw_inputs, (str, os.PathLike)):
        return False
    input_path = Path(raw_inputs)
    if not input_path.is_file():
        return False

    try:
        loaded = load_inference_inputs_in_process(run_kwargs, fallback_to_pool=False)
    except ImportError:
        return False

    if not loaded:
        return False
    run_kwargs["inputs"] = loaded[0] if len(loaded) == 1 else loaded
    return True


def prepare_replaced_conformers(run_kwargs, selections):
    from atomworks.enums import GroundTruthConformerPolicy
    from rf3.utils.inference import apply_atom_selection_mask

    raw_inputs = run_kwargs.get("inputs")
    if _is_parsed_inference_input(raw_inputs):
        native_input = raw_inputs
    else:
        loaded = load_inference_inputs_in_process(run_kwargs, fallback_to_pool=True)
        native_input, = loaded

    atoms = native_input.atom_array
    template_mask = apply_atom_selection_mask(atoms, native_input.template_selection or [])
    add_mask = apply_atom_selection_mask(atoms, native_input.ground_truth_conformer_selection or [])
    annotation = "ground_truth_conformer_policy"
    if annotation not in atoms.get_annotation_categories():
        atoms.set_annotation(annotation, np.full(len(atoms), GroundTruthConformerPolicy.IGNORE, dtype=np.int8))
    policy = atoms.get_annotation(annotation)
    for selection in selections:
        selected = apply_atom_selection_mask(atoms, [selection])
        # AtomWorks may fill absent hydrogens with NaNs and then remove them
        # before computing reference features. The policy covers the residue.
        heavy = selected & (atoms.element != "H")
        if not heavy.any() or not np.isfinite(atoms.coord[heavy]).all():
            raise ValueError(f"RF3 REPLACE requires finite native ligand heavy atoms for {selection!r}")
        if (selected & (template_mask | add_mask)).any():
            raise ValueError(f"RF3 REPLACE conflicts with a template or ADD selection for {selection!r}")
        if "is_input_file_templated" in atoms.get_annotation_categories() and atoms.is_input_file_templated[selected].any():
            raise ValueError(f"RF3 REPLACE conflicts with native templating for {selection!r}")
        policy[selected] = GroundTruthConformerPolicy.REPLACE
    atoms.set_annotation(annotation, policy)
    # Foundry consumes typed InferenceInput directly and retains its REPLACE
    # annotation through the ordinary selection and reference feature pipeline.
    run_kwargs["inputs"] = native_input
