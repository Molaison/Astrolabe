from pathlib import Path
from typing import Any

import biotite.structure as structure
import biotite.structure.io as structure_io
import numpy as np

from astrolabe.structure_processors import StructureProcessor, register_structure_processor


ALANINE_ATOMS = {"N", "CA", "C", "O", "CB"}
ALANINE_RESIDUE = "ALA"


def write_alanine_structure(input_path, output_path, included_chains=None) -> str:
    """Rewrite the selected amino-acid atoms without touching other atoms."""
    atoms = structure_io.load_structure(input_path)
    selected = structure.filter_amino_acids(atoms)
    if hasattr(atoms, "hetero"):
        selected &= ~atoms.hetero
    if included_chains is not None:
        selected &= np.isin(atoms.chain_id, included_chains)
    alanine = atoms[selected]
    keep = (alanine.res_name == ALANINE_RESIDUE) | np.isin(alanine.atom_name, list(ALANINE_ATOMS))
    alanine = alanine[keep]
    alanine.res_name[:] = ALANINE_RESIDUE
    structure_io.save_structure(output_path, structure.concatenate([alanine, atoms[~selected]]))
    return str(output_path)


@register_structure_processor("all_alanine")
class AllAlanineStructureProcessor(StructureProcessor):
    """Compatibility for configurations that use this independently of AutoDock."""

    @property
    def supports_parent_batch_reuse(self):
        return self._condition is None

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        included_chains = kwargs.get("included_chains")
        if isinstance(included_chains, str):
            included_chains = [chain.strip() for chain in included_chains.split(",")]
        self.included_chains = included_chains

    def _run_impl(self, input_file_path: str) -> str:
        output_path = self._get_output_path(f"allala_{Path(input_file_path).stem}.pdb")
        return write_alanine_structure(input_file_path, output_path, self.included_chains)
