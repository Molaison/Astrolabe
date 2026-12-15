#!/usr/bin/env python3
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import copy
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass, replace as dataclass_replace
from functools import wraps
import inspect
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
from typing import Any

import numpy as np

# This entrypoint is also launched by absolute filename in a separate vendor
# interpreter. Its cwd alone does not make the Astrolabe package importable.
_ASTROLABE_ROOT = str(Path(__file__).resolve().parents[3])
if _ASTROLABE_ROOT not in sys.path:
    sys.path.insert(0, _ASTROLABE_ROOT)

from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    diff_same_length_sequences,
    file_stat_signature,
    preparation_reuse_enabled,
    sha256_file,
)
from astrolabe.runtime.stdio_daemon import serve_json_lines

logger = logging.getLogger(__name__)

_REQUEST_ONLY_META_KEYS = frozenset(
    {
        "template_selection",
        "ground_truth_conformer_selection",
        "fixed_ligands",
        "sample_scoring",
        "initial_sample",
        "add_missing_atoms",
        "workers_per_gpu",
    }
)

_VALID_TIMEOUT_STRATEGIES = frozenset({"signal", "subprocess"})
_ACTIVE_TIMEOUT_STRATEGY: str = "signal"
_ACTIVE_CONFORMER_CACHE: RF3ConformerCache | None = None
_ACTIVE_COMPONENT_PARSE_CACHE: ContextVar[RF3SameLengthInputParseCache | None] = ContextVar(
    "astrolabe_rf3_component_parse_cache",
    default=None,
)


def _execute_with_deep_profile(label: str, fn):
    """Run ``fn`` under an env-gated deep profile; return (value, payload|None)."""
    from astrolabe.profiling import deep_profile_scope

    profiler = deep_profile_scope(label)
    with profiler:
        value = fn()
    payload = (
        profiler.to_dict()
        if profiler.active and profiler.result is not None
        else None
    )
    return value, payload


def _config_cache_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, default=str)


def _load_rf3_inference_engine(repo_path: str | Path, *, patched_interpreter=False):
    if not patched_interpreter:
        sys.modules.pop("rf3", None)

    repo_root = Path(repo_path).expanduser().resolve()
    import_roots = (
        repo_root / "src",
        repo_root / "models" / "rf3" / "src",
    )
    for import_root in () if patched_interpreter else import_roots:
        import_root_str = str(import_root)
        if import_root.exists() and import_root_str not in sys.path:
            sys.path.insert(0, import_root_str)

    from rf3.inference_engines.rf3 import RF3InferenceEngine

    return RF3InferenceEngine


def _require_stock_repo(repo_path, request):
    required = request["model_identity"].rsplit("@", 1)[-1]
    source = Path(repo_path).expanduser().resolve()
    observed = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--show-toplevel", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    if observed != [str(source), required]:
        raise ValueError(
            f"RF3 exact requires Foundry {required}; configured repo_path {source} "
            f"resolved to {observed[-1] if observed else 'no Git revision'}"
        )
    if subprocess.run(
        ["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", "models/rf3", "src/foundry"],
        check=False,
    ).returncode != 0:
        raise ValueError(f"RF3 exact cannot replace a locally edited Foundry model at {source}")


def _require_patched_engine(kit, engine):
    site_packages = kit.status().get("site_packages")
    engine_file = Path(inspect.getfile(type(engine))).resolve()
    if not site_packages or not engine_file.is_relative_to(Path(site_packages).resolve() / "rf3"):
        raise ValueError(f"RF3 exact engine was not imported from the kit's patched interpreter: {engine_file}")


def _accepts_keyword(callable_obj: Any, keyword: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return keyword in signature.parameters


def _capture_rng_state():
    import torch

    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
    return {
        "python_state": random.getstate(),
        "numpy_state": np.random.get_state(),
        "torch_state": torch.get_rng_state().clone(),
        "cuda_states": cuda_states,
    }


def _restore_rng_state(snapshot: dict[str, Any]) -> None:
    import torch

    random.setstate(snapshot["python_state"])
    np.random.set_state(snapshot["numpy_state"])
    torch.set_rng_state(snapshot["torch_state"].clone())
    cuda_states = snapshot.get("cuda_states")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.clone() for state in cuda_states])


# ---------------------------------------------------------------------------
# RF3 zero-fork conformer generation & timeout_strategy configuration
# ---------------------------------------------------------------------------

def resolve_rf3_timeout_strategy(explicit: str | None = None) -> str:
    raw = explicit if explicit is not None else os.environ.get("ASTROLABE_RF3_TIMEOUT_STRATEGY")
    if raw is None or not str(raw).strip():
        return "signal"
    strategy = str(raw).strip().lower()
    if strategy not in _VALID_TIMEOUT_STRATEGIES:
        raise ValueError(
            f"Unsupported ASTROLABE_RF3_TIMEOUT_STRATEGY={raw!r}; "
            f"expected one of {sorted(_VALID_TIMEOUT_STRATEGIES)}"
        )
    return strategy


def _iter_pipeline_transforms(root: Any):
    """Yield every transform in a pipeline, descending Compose and route containers."""
    seen: set[int] = set()
    stack = [root]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        yield obj
        transforms = getattr(obj, "transforms", None)
        if isinstance(transforms, (list, tuple)):
            stack.extend(reversed(transforms))
        transform_map = getattr(obj, "transform_map", None)
        if isinstance(transform_map, dict):
            stack.extend(transform_map.values())


def _is_reference_molecule_transform(transform: Any) -> bool:
    return type(transform).__name__ == "GetAF3ReferenceMoleculeFeatures"


def _patch_af3_reference_module_timeout_strategy(target_strategy: str) -> bool:
    global _ACTIVE_TIMEOUT_STRATEGY
    _ACTIVE_TIMEOUT_STRATEGY = target_strategy
    try:
        from atomworks.ml.transforms import af3_reference_molecule as af3_ref
    except ImportError:
        return False

    current_fn = getattr(af3_ref, "get_af3_reference_molecule_features", None)
    if not callable(current_fn):
        return False

    orig_fn = getattr(current_fn, "_astrolabe_orig_ref_fn", current_fn)
    if not _accepts_keyword(orig_fn, "timeout_strategy"):
        return False

    if getattr(current_fn, "_astrolabe_timeout_strategy_wrapped", False):
        return True

    @wraps(orig_fn)
    def _wrapped_get_af3_reference_molecule_features(*args, **kwargs):
        desired = _ACTIVE_TIMEOUT_STRATEGY
        if desired == "signal" and threading.current_thread() is threading.main_thread():
            if "timeout_strategy" not in kwargs or kwargs["timeout_strategy"] == "subprocess":
                kwargs["timeout_strategy"] = "signal"
        return orig_fn(*args, **kwargs)

    _wrapped_get_af3_reference_molecule_features._astrolabe_timeout_strategy_wrapped = True
    _wrapped_get_af3_reference_molecule_features._astrolabe_orig_ref_fn = orig_fn
    af3_ref.get_af3_reference_molecule_features = _wrapped_get_af3_reference_molecule_features
    return True


def configure_rf3_timeout_strategy(
    engine_or_pipeline: Any,
    *,
    strategy: str | None = None,
) -> dict[str, Any]:
    """Switch RF3 conformer generation timeouts away from subprocess fork.

    Recursively inspects ``engine.pipeline`` (including nested ``Compose`` /
    ``ConditionalRoute`` / ``RandomRoute`` containers) for
    ``GetAF3ReferenceMoleculeFeatures`` or any transform exposing
    ``timeout_strategy`` / ``conformer_generation_timeout``, and updates
    ``atomworks.ml.transforms.af3_reference_molecule.get_af3_reference_molecule_features``
    when available. Opt-out via ``ASTROLABE_RF3_TIMEOUT_STRATEGY=subprocess``.
    """
    target_strategy = resolve_rf3_timeout_strategy(strategy)
    pipeline = getattr(engine_or_pipeline, "pipeline", engine_or_pipeline)
    patched_transforms = 0

    for transform in _iter_pipeline_transforms(pipeline):
        is_target = (
            _is_reference_molecule_transform(transform)
            or hasattr(transform, "timeout_strategy")
            or hasattr(transform, "conformer_generation_timeout")
        )
        if not is_target:
            continue
        modified = False
        if hasattr(transform, "timeout_strategy"):
            transform.timeout_strategy = target_strategy
            modified = True
        gen_kwargs = getattr(transform, "generate_conformers_kwargs", None)
        if isinstance(gen_kwargs, dict):
            gen_kwargs["timeout_strategy"] = target_strategy
            modified = True
        if modified:
            patched_transforms += 1

    patched_module_fn = _patch_af3_reference_module_timeout_strategy(target_strategy)
    return {
        "strategy": target_strategy,
        "patched_transforms": patched_transforms,
        "patched_module_fn": patched_module_fn,
    }


# ---------------------------------------------------------------------------
# In-process residue conformer cache & REPLACE bypass
# ---------------------------------------------------------------------------

def _mol_num_conformers(mol: Any) -> int:
    if mol is None:
        return 0
    getter = getattr(mol, "GetNumConformers", None)
    if callable(getter):
        try:
            return int(getter())
        except Exception:
            return 0
    return 0


def _copy_rf3_mol(mol: Any) -> Any:
    try:
        from rdkit import Chem
    except ImportError:
        return copy.deepcopy(mol)
    if isinstance(mol, Chem.Mol):
        cloned = Chem.Mol(mol)
        # AtomWorks attaches atom-level metadata (e.g. ``atom_name``, ``rdkit_atom_id``)
        # via a dynamic Python ``_annotations`` attribute that RDKit's C++ copy
        # constructor does not copy.
        extra_dict = getattr(mol, "__dict__", None)
        if extra_dict:
            for attr_name, attr_val in extra_dict.items():
                setattr(cloned, attr_name, copy.deepcopy(attr_val))
        return cloned
    # Test doubles and other Mol-like wrappers have no RDKit C++ copy constructor.
    return copy.deepcopy(mol)


def _residue_stoichiometry(atom_array: Any) -> dict[str, int]:
    """Count residue instances by ``res_name`` using AtomWorks starts when available."""
    try:
        from atomworks.io.utils.selection import get_residue_starts

        starts = get_residue_starts(atom_array, add_exclusive_stop=False)
        res_names = atom_array.res_name[starts]
    except Exception:
        n_atoms = len(atom_array)
        if n_atoms == 0:
            return {}
        chain_ids = getattr(atom_array, "chain_id", None)
        res_ids = getattr(atom_array, "res_id", None)
        names = atom_array.res_name
        starts_list = [0]
        for idx in range(1, n_atoms):
            same_name = names[idx] == names[idx - 1]
            same_chain = chain_ids is None or chain_ids[idx] == chain_ids[idx - 1]
            same_res_id = res_ids is None or res_ids[idx] == res_ids[idx - 1]
            if not (same_name and same_chain and same_res_id):
                starts_list.append(idx)
        res_names = [names[i] for i in starts_list]

    counts: dict[str, int] = {}
    for name in res_names:
        key = str(name)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _known_ccd_codes_or_none() -> frozenset[str] | None:
    try:
        from atomworks.ml.transforms.af3_reference_molecule import get_known_ccd_codes

        return get_known_ccd_codes()
    except Exception:
        return None


def _replace_residue_names(atom_array: Any) -> frozenset[str]:
    """Return residue names that contain any REPLACE-policy atoms in ``atom_array``."""
    get_cats = getattr(atom_array, "get_annotation_categories", None)
    if not callable(get_cats) or "ground_truth_conformer_policy" not in get_cats():
        return frozenset()
    try:
        from atomworks.enums import GroundTruthConformerPolicy

        replace_val = GroundTruthConformerPolicy.REPLACE
    except ImportError:
        return frozenset()
    policy = getattr(atom_array, "ground_truth_conformer_policy", None)
    if policy is None:
        return frozenset()
    mask = np.asarray(policy) == replace_val
    if not np.any(mask):
        return frozenset()
    return frozenset(str(name) for name in np.asarray(atom_array.res_name)[mask])


def _replace_residue_cache_key(atom_array: Any) -> tuple[Any, ...]:
    res_names = tuple(str(x) for x in atom_array.res_name)
    atom_names = tuple(str(x) for x in atom_array.atom_name)
    elements = tuple(str(x) for x in atom_array.element)
    charges = (
        np.ascontiguousarray(atom_array.charge).tobytes()
        if hasattr(atom_array, "charge") and atom_array.charge is not None
        else b""
    )
    bonds_obj = getattr(atom_array, "bonds", None)
    bonds_bytes = (
        np.ascontiguousarray(bonds_obj.as_array()).tobytes()
        if bonds_obj is not None and hasattr(bonds_obj, "as_array")
        else b""
    )
    coords_bytes = np.ascontiguousarray(np.asarray(atom_array.coord, dtype=np.float64)).tobytes()
    return (res_names, atom_names, elements, charges, bonds_bytes, coords_bytes)


class RF3ConformerCache:
    """In-process bounded cache for RF3 residue reference conformers and REPLACE mols."""

    def __init__(
        self,
        *,
        max_entries: int = 512,
        max_bytes: int = 128 * 1024 * 1024,
        enabled: bool | None = None,
    ) -> None:
        self._explicit_enabled = enabled
        self._lock = threading.RLock()
        self._residues = PreparationCache(max_entries=max_entries, max_bytes=max_bytes)
        self._replace_mols = PreparationCache(
            max_entries=128,
            max_bytes=32 * 1024 * 1024,
        )
        self._hits = 0
        self._misses = 0
        self._replace_bypass_hits = 0

    @property
    def enabled(self) -> bool:
        if not preparation_reuse_enabled():
            return False
        if self._explicit_enabled is not None:
            return bool(self._explicit_enabled)
        # Stochastic conformer generation must stay byte-for-byte identical to a
        # cold start unless the caller explicitly opts in.
        return preparation_reuse_enabled("ASTROLABE_RF3_CONFORMER_CACHE", default=False)

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def replace_bypass_hits(self) -> int:
        with self._lock:
            return self._replace_bypass_hits

    def lookup_residue_mol(self, res_name: str, needed_conformers: int) -> Any | None:
        with self._lock:
            entry = self._residues.get(res_name)
            if entry is not None and entry["n_conformers"] >= needed_conformers:
                self._hits += 1
                return _copy_rf3_mol(entry["mol"])
            self._misses += 1
            return None

    def remember_residue_mol(self, res_name: str, mol: Any) -> bool:
        n_conf = _mol_num_conformers(mol)
        if n_conf <= 0:
            return False
        with self._lock:
            existing = self._residues.get(res_name)
            if existing is not None and existing["n_conformers"] >= n_conf:
                return False
            return self._residues.put(
                res_name, {"mol": _copy_rf3_mol(mol), "n_conformers": n_conf}
            )

    def get_or_build_replace_mol(self, key: tuple[Any, ...], build_fn) -> Any:
        mol = self._replace_mols.get_or_compute(
            key, lambda: _copy_rf3_mol(build_fn())
        )
        return _copy_rf3_mol(mol)

    def record_replace_bypass(self) -> None:
        with self._lock:
            self._replace_bypass_hits += 1

    def clear(self, *, reset_stats: bool = False) -> None:
        with self._lock:
            self._residues.clear(reset_stats=reset_stats)
            self._replace_mols.clear(reset_stats=reset_stats)
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._replace_bypass_hits = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            res_stats = self._residues.stats()
            rep_stats = self._replace_mols.stats()
            return {
                "enabled": self.enabled,
                "hits": self._hits,
                "misses": self._misses,
                "entries": res_stats["entries"],
                "bytes_used": res_stats["bytes_used"],
                "evictions": res_stats["evictions"],
                "replace_bypass_hits": self._replace_bypass_hits,
                "replace_mol_cache_hits": rep_stats["hits"],
                "replace_mol_cache_misses": rep_stats["misses"],
            }


class _CachedReferenceMoleculeForward:
    """Wrap ``GetAF3ReferenceMoleculeFeatures.forward`` with in-process conformer reuse."""

    def __init__(self, transform: Any, cache: RF3ConformerCache) -> None:
        self.transform = transform
        self.cache = cache
        self._orig_forward = transform.forward

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.cache.enabled or not getattr(self.transform, "use_cached_conformers", True):
            return self._orig_forward(data)

        atom_array = data.get("atom_array")
        if atom_array is None or len(atom_array) == 0:
            return self._orig_forward(data)

        stoichiometry = _residue_stoichiometry(atom_array)
        max_conf = getattr(self.transform, "max_conformers_per_residue", None)
        known_codes = _known_ccd_codes_or_none()
        replace_res_names = _replace_residue_names(atom_array)

        had_cached_key = "cached_residue_level_data" in data
        orig_cached = data.get("cached_residue_level_data")
        disk_residues = (
            dict(orig_cached.get("residues") or {})
            if isinstance(orig_cached, dict)
            else {}
        )
        merged_residues = dict(disk_residues)

        for res_name, count in stoichiometry.items():
            if res_name == "UNL" or res_name in replace_res_names:
                continue
            if known_codes is not None and res_name not in known_codes:
                continue
            needed = min(count, max_conf) if max_conf is not None else count
            disk_entry = disk_residues.get(res_name)
            if isinstance(disk_entry, dict) and _mol_num_conformers(disk_entry.get("mol")) >= needed:
                continue
            cached_mol = self.cache.lookup_residue_mol(res_name, needed)
            if cached_mol is not None:
                merged_residues[res_name] = {"mol": _copy_rf3_mol(cached_mol)}

        orig_save_rdkit = getattr(self.transform, "save_rdkit_mols", True)
        had_rdkit_key = "rdkit" in data
        temp_enabled_save = False
        if not orig_save_rdkit and hasattr(self.transform, "save_rdkit_mols"):
            self.transform.save_rdkit_mols = True
            temp_enabled_save = True

        injected_container = dict(orig_cached) if isinstance(orig_cached, dict) else {}
        injected_container["residues"] = merged_residues
        data["cached_residue_level_data"] = injected_container
        try:
            result = self._orig_forward(data)
        finally:
            if had_cached_key:
                data["cached_residue_level_data"] = orig_cached
            else:
                data.pop("cached_residue_level_data", None)
            if temp_enabled_save:
                self.transform.save_rdkit_mols = orig_save_rdkit

        rdkit_mols = result.get("rdkit") if isinstance(result, dict) else None
        if isinstance(rdkit_mols, dict):
            for res_name, mol in rdkit_mols.items():
                res_key = str(res_name)
                if res_key == "UNL" or res_key in replace_res_names or mol is None:
                    continue
                if known_codes is not None and res_key not in known_codes:
                    continue
                self.cache.remember_residue_mol(res_key, _copy_rf3_mol(mol))
        if temp_enabled_save and not had_rdkit_key and isinstance(result, dict):
            result.pop("rdkit", None)

        return result


def install_rf3_replace_conformer_bypass(cache: RF3ConformerCache) -> dict[str, Any]:
    """Bypass wasted RDKit conformer sampling for all-REPLACE finite residues.

    AtomWorks' ``get_af3_reference_molecule_features`` still invokes
    ``sample_rdkit_conformer_for_atom_array`` on unknown-CCD residues even when
    every atom is marked ``GroundTruthConformerPolicy.REPLACE``, only to
    immediately discard the sampled coordinates and substitute the centered
    ground-truth coordinates. This hook builds (and caches) the RDKit Mol
    directly from the finite ground-truth coordinates via ``atom_array_to_rdkit``
    (preserving conformer 0 for downstream ``GetRDKitChiralCenters``) without
    running RDKit ETKDG or altering ``ref_pos``/``ref_charge``/``ref_element``/``ref_mask``.
    """
    global _ACTIVE_CONFORMER_CACHE
    _ACTIVE_CONFORMER_CACHE = cache

    try:
        from atomworks.enums import GroundTruthConformerPolicy
        from atomworks.io.tools.rdkit import atom_array_to_rdkit
        from atomworks.ml.transforms import af3_reference_molecule as af3_ref
        from atomworks.ml.transforms import rdkit_utils
    except ImportError:
        return {"installed": False, "reason": "atomworks_unavailable"}

    target_fn = getattr(af3_ref, "sample_rdkit_conformer_for_atom_array", None)
    if not callable(target_fn):
        return {"installed": False, "reason": "sample_fn_missing"}

    if getattr(target_fn, "_astrolabe_replace_bypass_wrapped", False):
        return {"installed": True, "reason": "already_installed"}

    orig_fn = target_fn
    supports_hydrogen_policy = _accepts_keyword(atom_array_to_rdkit, "hydrogen_policy")

    return_mol_pos_idx: int | None = 4
    try:
        params = list(inspect.signature(orig_fn).parameters.values())
        positional_names = [
            p.name
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        # Subtract 1 because atom_array is bound separately as the first argument.
        if "return_mol" in positional_names:
            return_mol_pos_idx = positional_names.index("return_mol") - 1
        elif any(p.name == "return_mol" for p in params):
            return_mol_pos_idx = None
    except (TypeError, ValueError):
        pass

    def _is_finite_replace_residue(atom_array: Any) -> bool:
        if atom_array is None or len(atom_array) == 0:
            return False
        get_cats = getattr(atom_array, "get_annotation_categories", None)
        if not callable(get_cats) or "ground_truth_conformer_policy" not in get_cats():
            return False
        policy = atom_array.ground_truth_conformer_policy
        if not np.all(policy == GroundTruthConformerPolicy.REPLACE):
            return False
        coords = np.asarray(atom_array.coord)
        return coords.size > 0 and bool(np.isfinite(coords).all())

    def _build_replace_mol(atom_array: Any) -> Any:
        if supports_hydrogen_policy:
            return atom_array_to_rdkit(atom_array, hydrogen_policy="remove")
        return atom_array_to_rdkit(atom_array)

    @wraps(orig_fn)
    def _wrapped_sample_rdkit_conformer(atom_array, *args, **kwargs):
        active = _ACTIVE_CONFORMER_CACHE
        if active is not None and active.enabled and _is_finite_replace_residue(atom_array):
            return_mol = bool(kwargs.get("return_mol", False))
            if (
                not return_mol
                and return_mol_pos_idx is not None
                and return_mol_pos_idx >= 0
                and len(args) > return_mol_pos_idx
            ):
                return_mol = bool(args[return_mol_pos_idx])
            key = _replace_residue_cache_key(atom_array)
            try:
                mol = active.get_or_build_replace_mol(
                    key,
                    lambda: _build_replace_mol(atom_array),
                )
            except Exception:
                mol = None
            if _mol_num_conformers(mol) > 0:
                active.record_replace_bypass()
                cloned = atom_array.copy()
                return (cloned, mol) if return_mol else cloned
        return orig_fn(atom_array, *args, **kwargs)

    _wrapped_sample_rdkit_conformer._astrolabe_replace_bypass_wrapped = True
    _wrapped_sample_rdkit_conformer._astrolabe_orig_sample_fn = orig_fn
    af3_ref.sample_rdkit_conformer_for_atom_array = _wrapped_sample_rdkit_conformer
    rdkit_utils.sample_rdkit_conformer_for_atom_array = _wrapped_sample_rdkit_conformer
    return {"installed": True, "reason": "installed"}


def attach_rf3_conformer_cache(
    engine_or_pipeline: Any,
    cache: RF3ConformerCache | None = None,
) -> dict[str, Any]:
    """Attach the in-process conformer cache and REPLACE bypass to an RF3 pipeline."""
    conformer_cache = cache if cache is not None else RF3ConformerCache()
    pipeline = getattr(engine_or_pipeline, "pipeline", engine_or_pipeline)
    attached_transforms = 0

    for transform in _iter_pipeline_transforms(pipeline):
        if not _is_reference_molecule_transform(transform):
            continue
        if isinstance(transform.forward, _CachedReferenceMoleculeForward):
            transform.forward.cache = conformer_cache
        else:
            transform.forward = _CachedReferenceMoleculeForward(transform, conformer_cache)
        attached_transforms += 1

    replace_hook = install_rf3_replace_conformer_bypass(conformer_cache)
    return {
        "cache": conformer_cache,
        "enabled": conformer_cache.enabled,
        "attached_transforms": attached_transforms,
        "replace_hook": replace_hook,
    }


# ---------------------------------------------------------------------------
# Same-length template/ligand parse reuse in the daemon
# ---------------------------------------------------------------------------

def _component_parse_signature(
    component: dict[str, Any],
    *,
    hash_fn=None,
) -> tuple[Any, ...] | None:
    if "path" in component:
        file_path = Path(str(component["path"]))
        if hash_fn is not None:
            digest = hash_fn(file_path)
        else:
            digest = sha256_file(file_path) if file_path.is_file() else None
        if digest is None:
            return None
        # Only ignore explicit chain-keyed msa_paths (which are patched onto
        # chain_info on reuse); preserve singular msa_path in the signature.
        extra = {
            k: v
            for k, v in component.items()
            if k not in ("path", "msa_paths")
        }
        return (
            "path",
            tuple(s.lower() for s in file_path.suffixes),
            digest,
            json.dumps(extra, sort_keys=True, default=str),
        )
    if "seq" in component:
        ignored = ("seq", "msa_path", "msa_paths") if component.get("chain_id") else ("seq", "msa_paths")
        extra = {k: v for k, v in component.items() if k not in ignored}
        return ("seq", json.dumps(extra, sort_keys=True, default=str))
    return ("other", json.dumps(component, sort_keys=True, default=str))


def _extract_json_parse_descriptor(
    json_path: Path,
    *,
    template_selection: Any,
    ground_truth_conformer_selection: Any,
    add_missing_atoms: bool,
    hash_fn=None,
) -> dict[str, Any] | None:
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(raw, list):
        if len(raw) != 1 or not isinstance(raw[0], dict):
            return None
        item = raw[0]
    elif isinstance(raw, dict):
        item = raw
    else:
        return None

    components = item.get("components")
    if not isinstance(components, list):
        return None

    seq_map: dict[str, str] = {}
    component_sigs: list[tuple[Any, ...]] = []
    msa_paths: dict[str, str] = {}
    msa_paths_explicit = True

    for idx, comp in enumerate(components):
        if not isinstance(comp, dict):
            return None
        if comp.get("annotations") and not comp.get("chain_id"):
            msa_paths_explicit = False
        if "seq" in comp:
            explicit_cid = comp.get("chain_id")
            if explicit_cid:
                chain_id = str(explicit_cid)
                if comp.get("msa_path"):
                    msa_paths[chain_id] = str(comp["msa_path"])
            else:
                chain_id = f"__seq_{idx}"
                msa_paths_explicit = False
            seq_map[chain_id] = str(comp["seq"])
        elif comp.get("msa_path"):
            msa_paths_explicit = False
        if isinstance(comp.get("msa_paths"), dict):
            for cid, mpath in comp["msa_paths"].items():
                if mpath:
                    msa_paths[str(cid)] = str(mpath)
        sig = _component_parse_signature(comp, hash_fn=hash_fn)
        if sig is None:
            return None
        component_sigs.append(sig)

    # Foundry applies top-level chain mappings after component-local MSA fields.
    if isinstance(item.get("msa_paths"), dict):
        for cid, mpath in item["msa_paths"].items():
            if mpath:
                msa_paths[str(cid)] = str(mpath)

    extra_item_fields = {
        k: v
        for k, v in item.items()
        if k
        not in (
            "name",
            "components",
            "bonds",
            "template_selection",
            "ground_truth_conformer_selection",
            "msa_paths",
        )
    }
    static_signature = (
        tuple(component_sigs),
        json.dumps(item.get("bonds"), sort_keys=True, default=str),
        json.dumps(template_selection, sort_keys=True, default=str),
        json.dumps(item.get("template_selection"), sort_keys=True, default=str),
        json.dumps(ground_truth_conformer_selection, sort_keys=True, default=str),
        json.dumps(item.get("ground_truth_conformer_selection"), sort_keys=True, default=str),
        bool(add_missing_atoms),
        json.dumps(extra_item_fields, sort_keys=True, default=str),
        "" if msa_paths_explicit else json.dumps(msa_paths, sort_keys=True, default=str),
    )
    return {
        "example_id": str(item.get("name") or json_path.stem),
        "seq_map": seq_map,
        "static_signature": static_signature,
        "msa_paths": msa_paths,
        "msa_paths_explicit": msa_paths_explicit,
    }


def _clone_inference_input(
    cached_input: Any,
    *,
    example_id: str,
    msa_paths: dict[str, str],
    msa_paths_explicit: bool = True,
) -> Any:
    atom_array = cached_input.atom_array.copy()
    chain_info = copy.deepcopy(getattr(cached_input, "chain_info", {}))
    if msa_paths_explicit and isinstance(chain_info, dict):
        for cid, info in chain_info.items():
            if isinstance(info, dict):
                if cid in msa_paths:
                    info["msa_path"] = msa_paths[cid]
                else:
                    info.pop("msa_path", None)
            elif hasattr(info, "msa_path"):
                setattr(info, "msa_path", msa_paths.get(cid))

    if hasattr(cached_input, "model_copy"):
        updates: dict[str, Any] = {
            "atom_array": atom_array,
            "chain_info": chain_info,
            "example_id": example_id,
        }
        for field_name in ("template_selection", "ground_truth_conformer_selection", "cyclic_chains"):
            if hasattr(cached_input, field_name):
                updates[field_name] = copy.deepcopy(getattr(cached_input, field_name))
        return cached_input.model_copy(update=updates)

    if is_dataclass(cached_input):
        init_fields = {f.name for f in dataclass_fields(cached_input) if f.init}
        updates = {
            k: v
            for k, v in (
                ("atom_array", atom_array),
                ("chain_info", chain_info),
                ("example_id", example_id),
            )
            if k in init_fields
        }
        for field_name in ("template_selection", "ground_truth_conformer_selection", "cyclic_chains"):
            if field_name in init_fields and hasattr(cached_input, field_name):
                updates[field_name] = copy.deepcopy(getattr(cached_input, field_name))
        return dataclass_replace(cached_input, **updates)

    cls = type(cached_input)
    kwargs: dict[str, Any] = {
        "atom_array": atom_array,
        "chain_info": chain_info,
        "example_id": example_id,
        "template_selection": copy.deepcopy(getattr(cached_input, "template_selection", None)),
        "ground_truth_conformer_selection": copy.deepcopy(
            getattr(cached_input, "ground_truth_conformer_selection", None)
        ),
    }
    if hasattr(cached_input, "cyclic_chains"):
        kwargs["cyclic_chains"] = copy.deepcopy(getattr(cached_input, "cyclic_chains", None))
    return cls(**kwargs)


@dataclass(slots=True)
class _TrajectoryParseSnapshot:
    seq_map: dict[str, str]
    static_signature: tuple[Any, ...]
    inference_input: Any


class RF3SameLengthInputParseCache:
    """Reuse parsed static template/ligand components and identical inputs safely.

    - Layer 1: Content-hashed ``CIFOrPDBFileComponent`` AtomArray cache avoids
      re-parsing unchanged template PDBs and fixed-ligand CIFs across same-length
      mutation steps.
    - Layer 2: Exact trajectory ``InferenceInput`` reuse when sequences, lengths,
      templates, ligands, bonds, and selections are identical (only request name
      or MSA path changed). Strictly invalidates whenever chain lengths, topology,
      ligands, templates, bonds, or selections change.
    """

    def __init__(
        self,
        *,
        max_component_entries: int = 128,
        max_component_bytes: int = 64 * 1024 * 1024,
        enabled: bool | None = None,
    ) -> None:
        self._explicit_enabled = enabled
        self._lock = threading.RLock()
        self._components = PreparationCache(
            max_entries=max_component_entries,
            max_bytes=max_component_bytes,
        )
        self._file_digest_cache = PreparationCache(
            max_entries=256,
            max_bytes=4 * 1024 * 1024,
            size_fn=lambda _: 128,
        )
        self._snapshot: _TrajectoryParseSnapshot | None = None
        self._input_hits = 0
        self._input_misses = 0
        self._invalidations = 0
        self._same_length_mutations = 0

    @property
    def enabled(self) -> bool:
        if not preparation_reuse_enabled():
            return False
        if self._explicit_enabled is not None:
            return bool(self._explicit_enabled)
        return True

    def _cached_sha256(self, path: Path) -> str | None:
        sig = file_stat_signature(path)
        if sig is None:
            return None
        # Key by (st_dev, st_ino, st_size, st_mtime_ns) so hardlinked step files
        # share the same digest entry without redundant disk reads.
        return self._file_digest_cache.get_or_compute(sig, lambda: sha256_file(path))

    @staticmethod
    def _clone_component_attr(attr: str, value: Any) -> Any:
        if attr == "atom_array" and hasattr(value, "copy"):
            return value.copy()
        return copy.deepcopy(value)

    def lookup_or_parse_component(self, component_obj: Any, orig_post_init) -> None:
        path_val = getattr(component_obj, "path", None)
        if not self.enabled or not isinstance(path_val, (str, os.PathLike)):
            orig_post_init(component_obj)
            return
        file_path = Path(path_val)
        digest = self._cached_sha256(file_path)
        if digest is None:
            orig_post_init(component_obj)
            return
        pre_snapshot = dict(vars(component_obj))
        init_options = {
            k: v
            for k, v in pre_snapshot.items()
            if k not in ("path", "msa_path", "msa_paths", "atom_array", "chain_ids")
        }
        key = (
            tuple(s.lower() for s in file_path.suffixes),
            digest,
            json.dumps(init_options, sort_keys=True, default=str),
        )
        cached = self._components.get(key)
        if cached is not None:
            for attr, val in cached.items():
                setattr(component_obj, attr, self._clone_component_attr(attr, val))
            return
        orig_post_init(component_obj)
        delta: dict[str, Any] = {}
        for attr, val in vars(component_obj).items():
            if attr not in pre_snapshot or pre_snapshot[attr] is not val:
                delta[attr] = self._clone_component_attr(attr, val)
        msa_touched = any(k in delta for k in ("msa_path", "msa_paths", "chain_info"))
        if delta.get("atom_array") is not None and not msa_touched:
            self._components.put(key, delta)

    @contextmanager
    def component_parse_scope(self):
        """Temporarily enable content-addressed CIF/PDB component parse reuse."""
        if not self.enabled:
            yield
            return
        try:
            from atomworks.io.tools import inference as aw_inf

            comp_cls = getattr(aw_inf, "CIFOrPDBFileComponent", None)
        except ImportError:
            comp_cls = None

        if comp_cls is not None and not getattr(
            comp_cls.__post_init__, "_astrolabe_component_parse_cached", False
        ):
            orig_post_init = comp_cls.__post_init__

            @wraps(orig_post_init)
            def _cached_post_init(component_self):
                active = _ACTIVE_COMPONENT_PARSE_CACHE.get()
                if active is None:
                    return orig_post_init(component_self)
                return active.lookup_or_parse_component(component_self, orig_post_init)

            _cached_post_init._astrolabe_component_parse_cached = True
            _cached_post_init._astrolabe_orig_post_init = orig_post_init
            comp_cls.__post_init__ = _cached_post_init

        token = _ACTIVE_COMPONENT_PARSE_CACHE.set(self)
        try:
            yield
        finally:
            _ACTIVE_COMPONENT_PARSE_CACHE.reset(token)

    def prepare_run_inputs(self, run_kwargs: dict[str, Any]) -> bool:
        """Parse single-file RF3 input in-process with safe same-length reuse."""
        from astrolabe.evaluators.wrappers.rf3_conformer import (
            prepare_single_input_in_process,
        )

        raw_inputs = run_kwargs.get("inputs")
        if not isinstance(raw_inputs, (str, os.PathLike)):
            return False
        input_path = Path(raw_inputs)
        if not input_path.is_file():
            return False

        if not self.enabled or input_path.suffix.lower() != ".json":
            return prepare_single_input_in_process(run_kwargs)

        descriptor = _extract_json_parse_descriptor(
            input_path,
            template_selection=run_kwargs.get("template_selection"),
            ground_truth_conformer_selection=run_kwargs.get(
                "ground_truth_conformer_selection"
            ),
            add_missing_atoms=bool(run_kwargs.get("add_missing_atoms", True)),
            hash_fn=self._cached_sha256,
        )
        if descriptor is None:
            with self.component_parse_scope():
                return prepare_single_input_in_process(run_kwargs)
        if not descriptor["msa_paths_explicit"]:
            with self.component_parse_scope():
                return prepare_single_input_in_process(run_kwargs)

        with self._lock:
            snap = self._snapshot
            if snap is not None:
                seq_diff = diff_same_length_sequences(snap.seq_map, descriptor["seq_map"])
                if seq_diff is None or snap.static_signature != descriptor["static_signature"]:
                    self._snapshot = None
                    self._invalidations += 1
                elif seq_diff.is_identical:
                    cloned = _clone_inference_input(
                        snap.inference_input,
                        example_id=descriptor["example_id"],
                        msa_paths=descriptor["msa_paths"],
                        msa_paths_explicit=descriptor["msa_paths_explicit"],
                    )
                    run_kwargs["inputs"] = cloned
                    self._input_hits += 1
                    return True
                else:
                    self._same_length_mutations += 1

        with self.component_parse_scope():
            parsed = prepare_single_input_in_process(run_kwargs)
        if not parsed:
            return False

        parsed_input = run_kwargs.get("inputs")
        if hasattr(parsed_input, "atom_array"):
            with self._lock:
                self._input_misses += 1
                clean_copy = _clone_inference_input(
                    parsed_input,
                    example_id=descriptor["example_id"],
                    msa_paths=descriptor["msa_paths"],
                    msa_paths_explicit=descriptor["msa_paths_explicit"],
                )
                self._snapshot = _TrajectoryParseSnapshot(
                    seq_map=dict(descriptor["seq_map"]),
                    static_signature=descriptor["static_signature"],
                    inference_input=clean_copy,
                )
        return True

    def clear(self, *, reset_stats: bool = False) -> None:
        with self._lock:
            self._components.clear(reset_stats=reset_stats)
            self._file_digest_cache.clear(reset_stats=reset_stats)
            self._snapshot = None
            if reset_stats:
                self._input_hits = 0
                self._input_misses = 0
                self._invalidations = 0
                self._same_length_mutations = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            comp_stats = self._components.stats()
            return {
                "enabled": self.enabled,
                "input_hits": self._input_hits,
                "input_misses": self._input_misses,
                "invalidations": self._invalidations,
                "same_length_mutations": self._same_length_mutations,
                "component_hits": comp_stats["hits"],
                "component_misses": comp_stats["misses"],
                "component_entries": comp_stats["entries"],
                "component_evictions": comp_stats["evictions"],
            }


# ---------------------------------------------------------------------------
# RF3 fast C-path JSON dumping (eliminates pure-Python indent=2 + regex loop)
# ---------------------------------------------------------------------------

def _is_fast_json_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("ASTROLABE_RF3_FAST_JSON")
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def fast_dump_json_compact_arrays(obj: Any, f: Any) -> None:
    """Write AF3-style compact-array JSON using CPython's C encoder fast path.

    Replaces Foundry RF3's ``json.dumps(obj, indent=2)`` + multi-pass regex
    loop (which drops out of CPython's C ``_json`` encoder into pure Python
    and rescans multi-MB PAE arrays repeatedly) with direct C-path encoding.
    """
    if isinstance(obj, dict) and obj and all(isinstance(k, str) for k in obj):
        f.write("{\n")
        items = list(obj.items())
        last_idx = len(items) - 1
        for idx, (key, value) in enumerate(items):
            f.write("  ")
            f.write(json.dumps(key))
            f.write(": ")
            f.write(json.dumps(value, separators=(",", ":")))
            f.write(",\n" if idx < last_idx else "\n")
        f.write("}")
        return
    f.write(json.dumps(obj, separators=(",", ":")))


def configure_rf3_fast_json_dump(
    engine: Any = None,
    *,
    enabled: bool | None = None,
    module: Any = None,
) -> dict[str, Any]:
    """Patch ``rf3.inference_engines.rf3.dump_json_compact_arrays`` in-process."""
    active = _is_fast_json_enabled(enabled)
    target_module = module
    if target_module is None and engine is not None:
        mod_name = getattr(type(engine), "__module__", None)
        if mod_name:
            target_module = sys.modules.get(mod_name)
    if target_module is None:
        target_module = sys.modules.get("rf3.inference_engines.rf3")
    if target_module is None:
        try:
            import importlib

            target_module = importlib.import_module("rf3.inference_engines.rf3")
        except ImportError:
            return {"enabled": active, "patched": False}

    current_fn = getattr(target_module, "dump_json_compact_arrays", None)
    if not callable(current_fn):
        return {"enabled": active, "patched": False}

    orig_fn = getattr(current_fn, "_astrolabe_orig_dump_json", current_fn)
    if not active:
        if getattr(current_fn, "_astrolabe_fast_json_patched", False):
            target_module.dump_json_compact_arrays = orig_fn
        return {"enabled": False, "patched": False}

    if getattr(current_fn, "_astrolabe_fast_json_patched", False):
        return {"enabled": True, "patched": True}

    @wraps(orig_fn)
    def _wrapped_dump_json_compact_arrays(obj: Any, f: Any) -> None:
        fast_dump_json_compact_arrays(obj, f)

    _wrapped_dump_json_compact_arrays._astrolabe_fast_json_patched = True
    _wrapped_dump_json_compact_arrays._astrolabe_orig_dump_json = orig_fn
    target_module.dump_json_compact_arrays = _wrapped_dump_json_compact_arrays
    return {"enabled": True, "patched": True}


def _configure_rf3_engine_optimizations(
    engine: Any,
    *,
    conformer_cache: RF3ConformerCache,
) -> dict[str, Any]:
    timeout_info = configure_rf3_timeout_strategy(engine)
    conformer_info = attach_rf3_conformer_cache(engine, cache=conformer_cache)
    fast_json_info = configure_rf3_fast_json_dump(engine)
    return {
        "timeout": timeout_info,
        "conformer_cache": {
            "enabled": conformer_info["enabled"],
            "attached_transforms": conformer_info["attached_transforms"],
            "replace_hook": conformer_info["replace_hook"],
        },
        "fast_json": fast_json_info,
    }


def main() -> int:
    # The provider probes rf3 before the engine import. The wrapper's rf3.py
    # would shadow the installed Foundry package in that probe.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != script_dir]
    engine_cache: dict[str, dict[str, Any]] = {}
    conformer_cache = RF3ConformerCache()
    parse_cache = RF3SameLengthInputParseCache()
    bound_request, provider_report = None, None

    def dispatch(message):
        nonlocal bound_request, provider_report
        msg_type = message.get("type")
        if msg_type != "infer":
            return {"type": "error", "message": f"unknown type: {msg_type}"}

        config = dict(message.get("config") or {})
        config.pop("python_bin", None)
        for key in _REQUEST_ONLY_META_KEYS:
            config.pop(key, None)
        if config.get("fallback_conformer_to_input_coords") is None:
            config.pop("fallback_conformer_to_input_coords", None)
        repo_path = config.pop("repo_path", None)
        if not repo_path:
            return {
                "type": "result",
                "status": "failed",
                "error": "ValueError: RF3 config requires `repo_path`.",
            }

        try:
            provider_request = message.get("execution_provider")
            if engine_cache and provider_request != bound_request:
                raise ValueError("RF3 provider changed after the first model initialization")
            cache_key = _config_cache_key({"repo_path": str(repo_path), **config})
            cached = engine_cache.get(cache_key)
            if cached is None:
                from astrolabe.evaluators.runtime_stages import resident_engine_kernel

                if provider_request is None:
                    build_engine = _load_rf3_inference_engine(repo_path)
                else:
                    _require_stock_repo(repo_path, provider_request)

                    def build_engine(**settings):
                        import rosettafold3_opt

                        engine_cls = _load_rf3_inference_engine(repo_path, patched_interpreter=True)
                        engine = engine_cls(**settings)
                        _require_patched_engine(rosettafold3_opt, engine)
                        return engine

                activation_request = provider_request if provider_report is None else None
                engine, kernel = resident_engine_kernel(
                    build_engine, config, provider_request=activation_request,
                )
                if activation_request is not None:
                    provider_report = kernel.metadata["execution_provider"]
                    bound_request = provider_request
                _configure_rf3_engine_optimizations(engine, conformer_cache=conformer_cache)
                cached = {
                    "engine": engine,
                    "kernel": kernel,
                    "post_init_rng_state": _capture_rng_state(),
                    "pipeline_id": id(getattr(engine, "pipeline", None)),
                }
                engine_cache[cache_key] = cached

            current_pipeline_id = id(getattr(cached["engine"], "pipeline", None))
            if current_pipeline_id != cached["pipeline_id"]:
                _configure_rf3_engine_optimizations(
                    cached["engine"], conformer_cache=conformer_cache
                )
                cached["pipeline_id"] = current_pipeline_id

            _restore_rng_state(cached["post_init_rng_state"])
            run_kwargs = {
                "inputs": Path(str(message["prepared_input_path"])),
                "out_dir": Path(str(message["output_dir"])),
                "annotate_b_factor_with_plddt": True,
                "template_selection": list(message.get("template_selection") or []),
                "ground_truth_conformer_selection": list(
                    message.get("ground_truth_conformer_selection") or []
                ),
            }
            if _accepts_keyword(cached["engine"].run, "add_missing_atoms"):
                run_kwargs["add_missing_atoms"] = bool(
                    message.get("add_missing_atoms", True)
                )
            # Zero-fork in-process parsing for all single-file requests (even
            # without REPLACE conformers), with safe same-length reuse.
            parse_cache.prepare_run_inputs(run_kwargs)
            replace_selections = message.get("ground_truth_conformer_replace")
            if replace_selections:
                from astrolabe.evaluators.wrappers.rf3_conformer import prepare_replaced_conformers

                prepare_replaced_conformers(run_kwargs, replace_selections)
            from astrolabe.evaluators.rf3_samples import capture_rf3_confidence

            with capture_rf3_confidence(cached["engine"].run, message.get("capture_confidence", False)):
                _, deep_profile = _execute_with_deep_profile(
                    "rf3.infer", lambda: cached["kernel"](run_kwargs),
                )
            evidence = {}
            if os.environ.get("ASTROLABE_MODEL_REQUEST_TRACE_PATH"):
                evidence["runtime_lifecycle"] = cached["kernel"].metadata["runtime_lifecycle"]
            return {
                "type": "result", "status": "success",
                **({"execution_provider": provider_report} if provider_report is not None else {}),
                **({"deep_profile": deep_profile} if deep_profile is not None else {}),
                **evidence,
            }
        except Exception as exc:
            return {
                "type": "result",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }

    return serve_json_lines(dispatch, legacy_controls=True, normalize_id=lambda value: str(value or ""))


if __name__ == "__main__":
    raise SystemExit(main())
