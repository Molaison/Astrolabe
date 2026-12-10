"""Typed, local proposal infeasibility."""

CANDIDATES_EXHAUSTED = "vdm_candidates_exhausted"

PROPOSAL_INFEASIBILITY_REASONS = frozenset({
    CANDIDATES_EXHAUSTED,
    "vdm_ligand_no_eligible_placements",
    "vdm_ligand_sampling_limit",
    "vdm_ligand_no_eligible_repairs",
    "vdm_ligand_repair_space_exhausted",
    "proton_no_placed_centers",
    "vdm_pair_no_match",
    "vdm_site_map_endpoint_not_mutable",
    "vdm_site_map_no_match",
    "vdm_pair_budget_insufficient",
    "vdm_pair_set_insufficient_pairs",
    "vdm_proton_budget_insufficient",
    "vdm_stack_reference_budget_exceeded",
    "native_design_mask_exceeds_budget",
    "native_sample_outside_budget",
    "membrane_composition_budget_insufficient",
    "membrane_composition_empty_label",
    "membrane_composition_empty_window",
    "membrane_composition_incompatible",
    "membrane_composition_round_limit",
    "joint_proposal_conflict",
    "predocker_docking_failed",
    "predocker_receipt_invalid",
})


class ProposalInfeasible(ValueError):
    """A known local condition makes this proposal inadmissible."""

    def __init__(self, reason: str, message: str):
        if reason not in PROPOSAL_INFEASIBILITY_REASONS:
            raise ValueError("Unregistered proposal infeasibility reason")
        self.reason = reason
        super().__init__(message)
