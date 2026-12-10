"""Keep native inverse-folding target marginals except at selected ligand tokens."""
from contextlib import contextmanager
from copy import copy


def _mobile_tokens(batch, atoms):
    import torch
    from atomworks.ml.conditions import C_CRD

    mask = torch.zeros_like(batch["padding_mask"])
    for i, arr in enumerate(batch["atom_array_batch"]):
        selected = [j for j, key in enumerate(zip(arr.chain_id, arr.res_id, arr.atom_name)) if key in atoms]
        tokens = {int(arr.token_id[j]) for j in selected}
        if len(tokens) != len(atoms) or len(selected) != len(tokens) or C_CRD.mask(arr)[selected].any():
            raise ValueError("Movable ligand selection must map to distinct, coordinate-free atom tokens")
        mask[i, sorted(tokens)] = True
    if (mask & (~batch["padding_mask"] | batch["is_in_context_conditioning"] | batch["supports_local_latent"])).any():
        raise ValueError("Selected ligand atoms must be generated atomized tokens")
    return mask[..., None]


@contextmanager
def mobile_ligand_sampling(matcher, atoms, conformer=False):
    """Scope the per-token projection to one request on this resident model."""
    import torch
    from rfproteina.flow_matching.product_space_flow_matcher import sample_noised_target_backbone

    def simulate(*, batch, target_backbone, resample_target_backbone, **kwargs):
        if not resample_target_backbone or target_backbone is None:
            raise ValueError("Movable ligand coordinates require native inverse-folding target marginals")
        mobile = _mobile_tokens(batch, atoms)
        if conformer:
            verify_internal_groups(batch, mobile)
        times = kwargs["ts"]["bb_ca"]
        step = 0
        # The native partial solver projects its initial state and each updated state exactly once.
        # Mix its normal flow update at mobile tokens with the official forward marginal elsewhere.
        def project(x, batch):
            nonlocal step
            if step == kwargs["nsteps"]:
                target = target_backbone
            else:
                t = times[step].to(target_backbone.device).expand(target_backbone.shape[0])
                target = sample_noised_target_backbone(matcher, batch, target_backbone, t)
            step += 1
            return matcher.apply_flow_emit_masks({**x, "bb_ca": torch.where(mobile, x["bb_ca"], target)}, batch)

        solver = copy(matcher)
        solver.apply_flow_emit_masks = project
        result = type(matcher).partial_simulation(solver, batch=batch, resample_target_backbone=False, **kwargs)
        if step != kwargs["nsteps"] + 1:
            raise ValueError("Unexpected native inverse-folding projection schedule")
        return result

    # Lightning owns this model, and the resident worker serves one request at a time.
    # Restore the original instance/class lookup on every exit, including native exceptions.
    previous = vars(matcher).get("partial_simulation")
    matcher.partial_simulation = simulate
    try:
        yield
    finally:
        if previous is None:
            del matcher.partial_simulation
        else:
            matcher.partial_simulation = previous


def condition_on_ccd(arr, sites, atoms, custom_ccd):
    """Supply group-local ideal coordinates; leave observed pocket and ligand coordinates intact."""
    from collections import defaultdict
    from io import StringIO
    import numpy as np
    from atomworks.io.utils.ccd import _get_ccd_block
    from biotite.structure.io import pdbx
    from rfproteina.conditions import C_INTCRD
    from rfproteina.transforms.utils.conditioning_utils import convert_to_internal_coords

    custom = pdbx.CIFFile.read(StringIO(custom_ccd)) if custom_ccd else {}
    tables = {}
    for block in custom.values():
        table = block.get("chem_comp_atom")
        if table is not None:
            for code in np.unique(table["comp_id"].as_array(str)):
                tables[code] = table
    members = defaultdict(list)
    for index, (site, name) in enumerate(zip(sites, arr.atom_name, strict=True)):
        if (*site, str(name)) in atoms:
            members[site].append(index)
    payload = C_INTCRD.default_annotation(arr)
    for site, indices in members.items():
        code, = set(arr.res_name[indices])
        table = tables[code] if code in tables else _get_ccd_block(code)["chem_comp_atom"]
        names = table["atom_id"].as_array(str)
        rows = np.flatnonzero(table["comp_id"].as_array(str) == code)
        by_name = {names[i]: i for i in rows}
        if len(by_name) != len(rows) or set(arr.atom_name[indices]) - by_name.keys():
            raise ValueError(f"Missing or ambiguous CCD ideal atom mapping for {code} at {site}")
        selected = [by_name[name] for name in arr.atom_name[indices]]
        xyz = np.column_stack([table[f"pdbx_model_Cartn_{axis}_ideal"].as_array(float)[selected] for axis in "xyz"])
        if not np.isfinite(xyz).all():
            raise ValueError(f"Nonfinite ideal coordinates for {code} at {site}")
        mask = np.zeros(len(arr), dtype=bool)
        mask[indices] = True
        convert_to_internal_coords(arr, mask)
        payload[indices] = xyz - xyz.mean(axis=0)
    C_INTCRD.set_annotation(arr, payload)


def verify_internal_groups(batch, mobile):
    """Verify that the featurizer delivered the selected atoms as internal coordinate targets."""
    import torch
    from rfproteina.conditions import C_CRDGRP, C_INTCRD

    groups = batch[C_CRDGRP.full_name][:, :, 1]
    targets = batch[C_INTCRD.full_name][:, :, 1]
    selected = mobile.squeeze(-1)
    if not torch.equal(groups > 0, selected) or not torch.isfinite(targets[selected]).all():
        raise ValueError("RFD4 batch lost the selected CCD internal coordinate targets")
