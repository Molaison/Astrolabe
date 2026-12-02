"""Prepare explicitly replaced conformers at the Foundry input boundary."""

import numpy as np


def prepare_replaced_conformers(run_kwargs, selections):
    from atomworks.enums import GroundTruthConformerPolicy
    from rf3.utils.inference import apply_atom_selection_mask, prepare_inference_inputs_from_paths

    native_input, = prepare_inference_inputs_from_paths(
        run_kwargs["inputs"],
        template_selection=run_kwargs["template_selection"],
        ground_truth_conformer_selection=run_kwargs["ground_truth_conformer_selection"],
        add_missing_atoms=run_kwargs.get("add_missing_atoms", True),
    )
    atoms = native_input.atom_array
    template_mask = apply_atom_selection_mask(atoms, native_input.template_selection or [])
    add_mask = apply_atom_selection_mask(atoms, native_input.ground_truth_conformer_selection or [])
    annotation = "ground_truth_conformer_policy"
    if annotation not in atoms.get_annotation_categories():
        atoms.set_annotation(annotation, np.full(len(atoms), GroundTruthConformerPolicy.IGNORE, dtype=np.int8))
    policy = atoms.get_annotation(annotation)
    for selection in selections:
        selected = apply_atom_selection_mask(atoms, [selection])
        # AtomWorks may fill absent hydrogens with NaNs and then remove them
        # before computing reference features. The policy covers the residue.
        heavy = selected & (atoms.element != "H")
        if not heavy.any() or not np.isfinite(atoms.coord[heavy]).all():
            raise ValueError(f"RF3 REPLACE requires finite native ligand heavy atoms for {selection!r}")
        if (selected & (template_mask | add_mask)).any():
            raise ValueError(f"RF3 REPLACE conflicts with a template or ADD selection for {selection!r}")
        if "is_input_file_templated" in atoms.get_annotation_categories() and atoms.is_input_file_templated[selected].any():
            raise ValueError(f"RF3 REPLACE conflicts with native templating for {selection!r}")
        policy[selected] = GroundTruthConformerPolicy.REPLACE
    atoms.set_annotation(annotation, policy)
    # Foundry consumes typed InferenceInput directly and retains its REPLACE
    # annotation through the ordinary selection and reference feature pipeline.
    run_kwargs["inputs"] = native_input
