"""Dependency ownership shared by RNA secondary losses and setup."""

RNA_SECONDARY_LOSSES = frozenset({
    "rna_ensemble_defect", "nupack_ensemble_defect",
    "rna_structure_probability", "rna_ensemble_free_energy",
})
RNA_SECONDARY_MODULES = {"nupack": "nupack", "viennarna": "RNA"}


def rna_secondary_backend(value):
    backend = str(value).strip().lower()
    if backend not in RNA_SECONDARY_MODULES:
        raise ValueError(f"Unknown RNA secondary backend {backend!r}; choose 'nupack' or 'viennarna'.")
    return backend


def selected_rna_secondary_backends(terms):
    for alias, term in terms.items():
        if term and term.get("_type") in RNA_SECONDARY_LOSSES:
            value = (
                "nupack" if term["_type"] == "nupack_ensemble_defect" else term.get("backend", "nupack")
            )
            if isinstance(value, str) and "${" in value:
                # Saved-config pruning also inspects raw settings. The setup
                # planner resolves the selected provider before calling this.
                continue
            try:
                yield alias, rna_secondary_backend(value)
            except ValueError as exc:
                raise ValueError(f"loss.loss_terms.{alias}.backend: {exc}") from exc
