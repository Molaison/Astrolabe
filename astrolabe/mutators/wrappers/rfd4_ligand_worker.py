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
def mobile_ligand_sampling(matcher, atoms):
    """Scope the per-token projection to one request on this resident model."""
    import torch
    from rfproteina.flow_matching.product_space_flow_matcher import sample_noised_target_backbone

    def simulate(*, batch, target_backbone, resample_target_backbone, **kwargs):
        if not resample_target_backbone or target_backbone is None:
            raise ValueError("Movable ligand coordinates require native inverse-folding target marginals")
        mobile = _mobile_tokens(batch, atoms)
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
