"""Shared Predocker dispatch and default precedence for startup and runtime."""
from collections.abc import Mapping
import os
from pathlib import Path
import shutil

SMALL_MOLECULE_METHODS = {
    "autodock_vina": "autodock_vina",
    "autodock_gpu": "autodock_gpu",
    "fpocket": "ligand_fpocket_alignment",
    "centroid": "ligand_centroid_alignment",
    "chemnet": "chemnet_placer",
    "dimer_interface": "dimer_interface_placer",
}
AUTODOCK_METHODS = {"autodock_vina", "autodock_gpu"}
HADDOCK_TYPES = {"haddock3", "haddock3_nucleic", "HADDOCK3_nucleic", "haddock3-nucleic"}


def public_predocker_types(native_types):
    legacy = set(SMALL_MOLECULE_METHODS.values()) | {"all_alanine", "hotspot_reference_align"}
    return sorted((set(native_types) - legacy) | {"small_molecule"})


def predocker_implementation(kind, options):
    """Return the native implementation key, without importing the backend."""
    if kind.lower() == "rapidock":
        raise ValueError("RAPiDock is temporarily disabled as a predocker; no substitute is selected")
    if kind in HADDOCK_TYPES:
        return "haddock3"
    if kind != "small_molecule":
        return kind
    method = options.get("method")
    if not isinstance(method, str) or method not in SMALL_MOLECULE_METHODS:
        raise ValueError(f"small_molecule.method must be one of {', '.join(SMALL_MOLECULE_METHODS)}")
    return SMALL_MOLECULE_METHODS[method]


def merge_predocker_config(section, term, *, resolve=True):
    from astrolabe.config.component_config import merge_component_config

    kind = str(term.get("_type", "")).strip()
    implementation = predocker_implementation(kind, term)
    if kind == "small_molecule":
        keys = ("small_molecule", implementation)
    elif kind in HADDOCK_TYPES:
        # Keep the precedence of historical overrides; only canonical defaults ship.
        keys = tuple(dict.fromkeys(("haddock3", "haddock3_nucleic", kind))) if kind != "haddock3" else (kind,)
    else:
        keys = (kind,)
    return merge_component_config(section, keys, term, resolve=resolve)


def vina_trajectory_assets(options):
    """Resolve the files a supported ordinary Vina trajectory will consume."""
    assets = {}
    for field in ("vina_path", "obabel_path"):
        command = str(options.get(field) or "")
        executable = shutil.which(command)
        if executable is None:
            raise ValueError(f"ordinary Vina recovery requires an executable {field}: {command!r}")
        assets[field] = Path(executable).resolve(strict=True)
    reference = options.get("reference_structure_path")
    if not reference or not Path(reference).is_file():
        raise ValueError("ordinary Vina recovery requires the readable aligned reference structure")
    assets["reference_structure_path"] = Path(reference).resolve(strict=True)
    if plugins := os.environ.get("BABEL_LIBDIR"):
        directory = Path(plugins).resolve(strict=True)
        modules = sorted(directory.glob("*.so"))
        if not modules:
            raise ValueError(f"ordinary Vina recovery cannot find Open Babel plugins in {directory}")
        assets.update({f"obabel_plugin/{path.name}": path.resolve(strict=True) for path in modules})
    return assets


def fpocket_command(options):
    command = options.get("fpocket_path", "fpocket")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("fpocket_path must name an executable")
    if "${" not in command and (os.sep in command or command.startswith("~")):
        return os.path.abspath(os.path.expandvars(os.path.expanduser(command)))
    return command


def referenced_predockers(chains):
    """Return the stable union of operation aliases from selected mutators."""
    ordered = {}
    for chain in chains:
        if chain is None:
            continue
        aliases = [chain] if isinstance(chain, str) else chain
        for alias in aliases:
            ordered.setdefault(alias, None)
    return list(ordered)


def selected_mutator_predockers(cfg, aliases):
    """Resolve only predocker references, not paths/weights in these mutators."""
    from astrolabe.config.component_config import merge_component_config
    from astrolabe.config.mutator_config import MUTATOR_DEFAULTS

    chains = []
    for alias in aliases:
        term = cfg.mutator.mutator_terms[alias]
        kind = str(term["_type"]).strip().lower()
        merged = merge_component_config(
            cfg.mutator, MUTATOR_DEFAULTS.get(kind, ()), term, resolve=False,
        )
        chains.append(merged.get("predocker"))
    return referenced_predockers(chains)


def alanine_preprocessing(value):
    """Normalize the AutoDock all_alanine parameter to (enabled, chain selection)."""
    if isinstance(value, bool):
        return value, None
    if isinstance(value, Mapping) and set(value) <= {"included_chains"}:
        chains = value.get("included_chains")
        if chains is None:
            return True, None
        if isinstance(chains, (list, tuple)) and chains and all(
            isinstance(chain, str) and chain.strip() for chain in chains
        ):
            return True, [chain.strip() for chain in chains]
    raise ValueError("all_alanine must be a Boolean or a mapping with included_chains (a nonempty list)")


def docking_failure_policy(implementation, options):
    policy = options.get("docking_failure_policy")
    if policy is None:
        return None
    if implementation != "autodock_vina":
        raise ValueError("docking_failure_policy is only supported for autodock_vina")
    if policy not in ("reject", "fallback_to_input"):
        raise ValueError("docking_failure_policy must be 'reject' or 'fallback_to_input'")
    if options.get("fail_on_error"):
        raise ValueError("docking_failure_policy conflicts with fail_on_error=true")
    return policy


def validate_predocker_options(implementation, options):
    docking_failure_policy(implementation, options)
    if implementation == "ligand_fpocket_alignment":
        fpocket_command(options)
    if "all_alanine" in options:
        if implementation not in AUTODOCK_METHODS:
            raise ValueError("all_alanine is only supported for autodock_vina and autodock_gpu")
        alanine_preprocessing(options["all_alanine"])
