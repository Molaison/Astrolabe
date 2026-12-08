"""Merge a selected component without resolving an overridden default."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from omegaconf import DictConfig, OmegaConf, open_dict, read_write
from astrolabe.config.config_merge import merge_configs


@lru_cache(maxsize=4)
def _declared_backend_defaults(family):
    """Read the same backend inventory Hydra composes, without loading models."""
    directory = Path(__file__).resolve().parents[2] / "config" / "components"
    manifest = OmegaConf.load(directory / f"{family}.yaml")
    prefix = f"{family}/"
    return {
        entry.removeprefix(prefix): directory / f"{entry}.yaml"
        for entry in manifest.defaults
        if isinstance(entry, str) and entry.startswith(prefix)
    }


def merge_component_config(section, default_keys, override, *, resolve=True, family=None) -> DictConfig:
    """Return an independent config, resolving only after defaults and alias merge.

    A temporary child of a copy of the original root retains absolute OmegaConf
    interpolations such as ``${paths.model}`` during the final resolution.
    """
    if not OmegaConf.is_config(section) and not isinstance(section, Mapping):
        section = {
            name: getattr(section, name) for name in dir(section)
            if not name.startswith("_") and not callable(getattr(section, name))
        }
    keys = (default_keys,) if isinstance(default_keys, str) else tuple(default_keys)
    if family is None and OmegaConf.is_config(section):
        family = section._key()
    if family is None:
        family = next((name for name in ("evaluator", "mutator", "predocker")
                       if f"{name}_terms" in section), None)
    declared = (
        _declared_backend_defaults(family)
        if family in {"evaluator", "mutator", "predocker"} else {}
    )
    kind = keys[-1] if keys else ""
    layers = []
    def disposable_layer(value):
        raw = OmegaConf.to_container(value, resolve=False) if OmegaConf.is_config(value) else value
        if family == "evaluator" and isinstance(raw, Mapping):
            from astrolabe.core.component_contracts import normalize_evaluator_options

            raw = normalize_evaluator_options(kind, raw, path=f"evaluator.{kind}")
        return OmegaConf.create(raw)
    for key in keys:
        if key in declared:
            if not declared[key].is_file():
                raise ValueError(f"Missing backend defaults file: {declared[key]}")
            if key not in section or section[key] is None:
                raise ValueError(
                    f"{family}.{key}: missing backend defaults; compose components/{family} "
                    f"or components/{family}/{key} before selecting this backend"
                )
            if not isinstance(section[key], Mapping):
                raise ValueError(f"{family}.{key}: backend defaults must be a mapping")
        if key in section and section[key] is not None:
            layers.append(disposable_layer(section[key]))
    if override is not None:
        layers.append(disposable_layer(override))
    component_path = override._get_full_key(None) if OmegaConf.is_config(override) else ""
    merged = merge_configs(*layers, path=component_path) if layers else OmegaConf.create({})
    if not OmegaConf.is_dict(merged):
        raise ValueError("component configuration must be a mapping")
    parent = section if OmegaConf.is_config(section) else OmegaConf.create(section)
    chain = []
    while parent._get_parent() is not None:
        chain.append(parent._key())
        parent = parent._get_parent()
    root = copy.deepcopy(parent)
    target = root
    for key in reversed(chain):
        target = target[key]
    selected_key = "__selected_component_config__"
    selected_parent = target
    if OmegaConf.is_config(override) and override._get_parent() is not None:
        original_parent = override._get_parent()
        if original_parent._get_parent() is section:
            selected_parent = target[original_parent._key()]
            selected_key = override._key()
    # The root is disposable; relax inherited flags only there. Never alter the
    # caller's read-only/struct flags or source nodes.
    with read_write(root), open_dict(root), read_write(selected_parent), open_dict(selected_parent):
        selected_parent[selected_key] = merged
        selected = selected_parent[selected_key]
        if not resolve:
            return selected
        value = OmegaConf.to_container(selected, resolve=True, throw_on_missing=True)
    return OmegaConf.create(value)
