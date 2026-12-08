"""Environment-bound runtime resources, owned by execution setup."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RuntimeResources:
    out_dir: Path | None = None
    raw_model_results_dir: Path | None = None
    is_debug: bool = False
    enable_pyrosetta: bool = False
    skip_complex_poses: bool = False
    allow_mmcif_pdb_fallback: bool = False
    obabel_path: str | None = None
    molfile_to_params: str | None = None
    dssp_path: str | None = None
    usalign_path: str | None = None
    ananas_path: str | None = None
    hole_path: str | None = None
    hole_radius_file: str | None = None
