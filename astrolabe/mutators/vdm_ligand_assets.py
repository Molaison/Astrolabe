"""Resolve the same VDMLigand installation for native startup, sampling and recovery."""
import os
from pathlib import Path

from vdm_design.assets import CATALOG_OPTIONS, eligible_installation, installation_files, source_digest
from vdm_design.assets import installed_index as _installed_index


def asset_directory():
    return Path(os.environ.get("VDM_DESIGN_ASSET_ROOT", Path(__file__).resolve().parents[1] / "assets" / "vdm_ligand"))


def installed_index(database, atom_map, designer):
    return _installed_index(database, atom_map, designer, asset_directory(),
                            required=bool(os.environ.get("VDM_DESIGN_ASSET_ROOT")))


def configured_index(term):
    if not eligible_installation(term.get("multi_site", True), **{key: term.get(key) for key in CATALOG_OPTIONS}):
        return None, None
    return installed_index(*(Path(term[key]).expanduser().resolve(strict=True)
                             for key in ("database_path", "cg_atommap", "repo_path")))
