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
    return installed_index(
        Path(term["database_path"]).expanduser().resolve(strict=True),
        Path(term["cg_atommap"]).expanduser().resolve(strict=True),
        Path(term["repo_path"]).expanduser().resolve(strict=False),
    )


_TERM_CATALOG_RECEIPTS = {
    "unified_catalog": "manifest.json",
    "compiled_catalog": "catalog.json",
    "compiled_pl_catalog": "catalog.json",
    "pl_catalog": "build.json",
    "pl_query_groups": None,
    "goal_context": None,
}


def configured_catalog_files(term):
    """Return immutable catalog receipt paths for an installed index or direct term options."""
    index, reference = configured_index(term)
    if index is not None:
        return installation_files(index, reference), index["backend"]
    files = {}
    for key, receipt in _TERM_CATALOG_RECEIPTS.items():
        raw = term.get(key)
        if raw is None or raw == "":
            continue
        target = Path(raw).expanduser().resolve(strict=True)
        files[key] = target / receipt if receipt is not None else target
    return files, None
