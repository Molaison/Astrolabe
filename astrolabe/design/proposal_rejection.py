"""Typed, local proposal infeasibility."""

VDM_INFEASIBILITY_REASONS = frozenset({
    "vdm_pair_no_match",
    "vdm_site_map_endpoint_not_mutable",
    "vdm_site_map_no_match",
    "vdm_pair_budget_insufficient",
    "vdm_pair_set_insufficient_pairs",
    "vdm_proton_budget_insufficient",
    "vdm_stack_reference_budget_exceeded",
    "native_sample_outside_budget",
    "joint_proposal_conflict",
})

PREDOCKER_INFEASIBILITY_REASONS = frozenset({
    "predocker_docking_failed",
    "predocker_receipt_invalid",
})


class ProposalInfeasible(ValueError):
    """A known local condition makes this proposal inadmissible."""

    def __init__(self, reason: str, message: str):
        if reason not in (VDM_INFEASIBILITY_REASONS | PREDOCKER_INFEASIBILITY_REASONS):
            raise ValueError("Unregistered proposal infeasibility reason")
        self.reason = reason
        super().__init__(message)
