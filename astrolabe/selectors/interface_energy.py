"""Optional TMol adapter for a named residue-pair score term."""

import numpy as np


def _residue_labels(array):
    from biotite.structure import get_residue_starts

    starts = get_residue_starts(array)
    insertions = getattr(array, "ins_code", np.full(len(array), ""))
    return tuple(
        (str(array.chain_id[i]), int(array.res_id[i]), str(insertions[i]).strip(), str(array.res_name[i]))
        for i in starts
    )


def tmol_pose(path, chain_ids, sites_by_label):
    import torch
    from tmol import atom_array_from_file, atom_array_from_pose_stack, pose_stack_from_atom_array

    # Use TMol's native file reader for chemical annotations and connectivity.
    array = atom_array_from_file(path)
    array = array[np.isin(array.chain_id, tuple(chain_ids)) & ~array.hetero]
    if array.hetero.any() or not set(array.res_name) <= {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    }:
        raise ValueError("The selector TMol adapter currently requires standard protein residues")
    before = _residue_labels(array)
    if len(before) != len(sites_by_label) or set(before) != sites_by_label.keys():
        raise ValueError("TMol input residues do not match the declared coordinate labels")
    with torch.inference_mode():
        pose = pose_stack_from_atom_array(array, torch.device("cpu"), no_optH=True, packer_seed=0)
        prepared = atom_array_from_pose_stack(pose)
    if before != _residue_labels(prepared):
        raise ValueError("TMol changed the residue axis; no interface term can be attributed to positions")
    return pose, tuple(sites_by_label[label] for label in before)


def tmol_term(pose, name):
    import torch
    from tmol.database import ParameterDatabase
    from tmol.score import ScoreFunction, ScoreType

    # One score-type lane at unit weight; don't compute unrelated term families.
    if name not in {"fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec", "hbond"}:
        raise ValueError("TMol interface term must be fa_ljatr, fa_ljrep, fa_lk, fa_elec, or hbond")
    score = ScoreFunction(ParameterDatabase.get_default(), pose.coords.device)
    score.set_weight(ScoreType[name], 1.0)
    with torch.inference_mode():
        scorer = score.render_block_pair_scoring_module(pose, interaction_only=True)
        values = scorer(pose.coords).cpu().numpy()[0]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"TMol returned nonfinite {name} pair energies")
    # Account for both directed matrix entries; consume only interchain blocks.
    return values + values.T
