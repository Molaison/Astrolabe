"""The borrowed NeMO 2025.02.24 membrane-tag model and its task controls."""
from __future__ import annotations

import math
from pathlib import Path


ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
SOURCE_FILES = ("nemo.py", "nemo_run.py", "protein_mpnn_utils.py")
OPTIONS = frozenset({
    "_type", "backend", "runtime_dir", "python_bin", "checkpoint", "device", "seed",
    "position_selector", "membrane_protein", "omit_AAs", "temperature", "number_of_batches",
    "startup_timeout", "request_timeout", "supplemental_structures",
})


def runtime_layout(root):
    """Accept the original code directory or the archived source/deps layout."""
    root = Path(root).expanduser().resolve()
    candidates = [path for path in (root, root / "source") if (path / "nemo_run.py").is_file()]
    if len(candidates) != 1:
        raise ValueError(f"expected one NeMO source directory with nemo_run.py under {root}")
    source = candidates[0]
    missing = [name for name in SOURCE_FILES if not (source / name).is_file()]
    if missing:
        raise ValueError(f"{source} lacks {', '.join(missing)}")
    return source, tuple(path for path in (root / "deps", root / "deps/python") if path.is_dir())


def sampling_temperatures(value):
    temperatures = value if isinstance(value, (list, tuple)) else [value]
    if not temperatures or any(
        type(item) not in (float, int) or not math.isfinite(item) or item <= 0 for item in temperatures
    ):
        raise ValueError("expected a finite positive number or a nonempty ordered list of them")
    return tuple(float(item) for item in temperatures)


def option_errors(options, *, allow_unresolved=False):
    errors = []

    def deferred(item):
        return allow_unresolved and isinstance(item, str) and "${" in item

    for field in sorted(options.keys() - OPTIONS):
        if field in {"membrane_label_selectors", "membrane_selector", "membrane_labels"}:
            detail = "NeMO only consumes a global membrane_protein tag; position_selector limits the editable sites"
        elif field in {"composition_mode", "membrane_reference", "membrane_reference_chain", "membrane_rounds"}:
            detail = "archived BL1 composition control is not part of native NeMO; use position_selector for edit scope"
        else:
            detail = "unsupported NeMO option"
        errors.append(f"{field}: {detail}")
    if str(options.get("backend", "nemo")).strip().lower() != "nemo":
        errors.append("backend: NeMO does not accept another backend")
    tag = options.get("membrane_protein", 1)
    if not deferred(tag) and (type(tag) is not int or tag not in (0, 1)):
        errors.append("membrane_protein: expected integer 0 (soluble) or 1 (membrane)")
    omit = options.get("omit_AAs", "CX")
    if not deferred(omit) and (
        not isinstance(omit, str) or "X" not in omit or set(omit) - set(ALPHABET)
        or len(set(omit)) != len(omit) or set(omit) == set(ALPHABET)
    ):
        errors.append("omit_AAs: expected distinct amino-acid letters including X, with at least one canonical residue allowed")
    temperature = options.get("temperature", 0.1)
    if not deferred(temperature) and not (
        isinstance(temperature, (list, tuple)) and any(deferred(item) for item in temperature)
    ):
        try:
            sampling_temperatures(temperature)
        except (ValueError, OverflowError) as error:
            errors.append(f"temperature: {error}")
    count = options.get("number_of_batches", 1)
    if not deferred(count) and (type(count) is not int or count < 1):
        errors.append("number_of_batches: expected positive integer samples per temperature")
    seed = options.get("seed")
    if seed is not None and not deferred(seed) and (type(seed) is not int or not 1 <= seed < 2**32):
        errors.append("seed: expected a positive uint32 seed")
    device = options.get("device", "cuda")
    if not deferred(device) and device not in ("cpu", "cuda"):
        errors.append("device: expected cpu or cuda (the first GPU in the run's allocation)")
    supplemental = options.get("supplemental_structures")
    if supplemental is not None and not deferred(supplemental):
        entries = [supplemental] if isinstance(supplemental, str) else supplemental
        if (not isinstance(entries, (list, tuple))
                or any(not isinstance(item, str) or not item.strip() for item in entries)):
            errors.append(
                "supplemental_structures: expected a structure-reference name or list of names"
            )
    return errors
