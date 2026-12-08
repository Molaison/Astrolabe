"""Asset selection and startup checks for the direct HOLE losses."""

import os
from pathlib import Path
import shutil

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException


DIRECT_HOLE_LOSSES = frozenset({
    "channel_hole", "best_channel_effective_path_len", "best_channel_min_radius",
    "channel_softplus_radius",
})


def _configured_value(options, key):
    try:
        return options.get(key)
    except OmegaConfBaseException:
        return OmegaConf.to_container(options, resolve=False).get(key)


def hole_asset_options(loss_options, site):
    assets = {}
    for field, site_key, fallback, default in (
        ("hole_executable", "hole_path", "PATH", "hole"),
        ("hole_radius_file", "hole_radius_file", "GH_HOLE_RADIUS_FILE", None),
    ):
        value = _configured_value(loss_options, field)
        if value:
            assets[field] = {"value": str(value), "source": f"Loss option {field}"}
            continue
        value = _configured_value(site, site_key)
        assets[field] = (
            {"value": str(value), "source": site_key} if value
            else {"value": default, "source": fallback}
        )
    return assets


def direct_hole_requirements(cfg, loss_terms, implicit_losses):
    """Record each selected consumer and the configured source of each asset."""
    declared = {
        alias: options["_type"] for alias, options in loss_terms.items()
        if options.get("_type") in DIRECT_HOLE_LOSSES
    }
    implicit = DIRECT_HOLE_LOSSES.intersection(implicit_losses)
    if not declared and not implicit:
        return []
    if not OmegaConf.is_config(cfg):
        cfg = OmegaConf.create(cfg)
    if (cfg.get("proposal_only", False)
            and cfg.get("search") is None and cfg.get("recovery") is None):
        return []
    requirements = []
    for alias, kind in declared.items():
        options = cfg["loss"]["loss_terms"][alias]
        requirements.append({
            "consumer": f"loss.loss_terms.{alias}", "loss": kind,
            "assets": hole_asset_options(options, cfg),
        })
    for kind in sorted(implicit):
        requirements.append({
            "consumer": f"loss.{kind}", "loss": kind,
            "assets": hole_asset_options({}, cfg),
        })
    return requirements


def inspect_hole_asset(field, asset):
    """Check the same path the scan will use, without launching HOLE."""
    source = asset["source"]
    value = asset["value"]
    if source == "GH_HOLE_RADIUS_FILE":
        value = os.environ.get(source, "").strip()
    if not value:
        return value or None, False, f"{source} is unset"
    if value == "???" or "${" in value:
        return value, None, f"unresolved {source}"
    candidate = os.path.expanduser(value)
    if field == "hole_executable":
        executable = shutil.which(candidate)
        if executable is None:
            return candidate, False, f"not executable ({source})"
        return str(Path(executable).absolute()), True, f"executable ({source})"
    path = Path(candidate).absolute()
    if not path.is_file() or not os.access(path, os.R_OK):
        return str(path), False, f"not a readable file ({source})"
    return str(path), True, f"readable file ({source})"


def require_hole_assets(consumer, assets):
    paths = {}
    errors = []
    for field, asset in assets.items():
        path, available, detail = inspect_hole_asset(field, asset)
        if available:
            paths[field] = path
        else:
            errors.append(f"{consumer}.{field}: {path or '<unset>'} ({detail})")
    if errors:
        from astrolabe.config.startup_dependencies import StartupDependencyError

        raise StartupDependencyError("Required HOLE assets:\n- " + "\n- ".join(errors))
    return paths
