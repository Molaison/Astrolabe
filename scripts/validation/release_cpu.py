#!/usr/bin/env python3
"""Run the release or execution CPU suite; forward remaining pytest arguments."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = _DEFAULT_REPO_ROOT
RATCHET_SCRIPT = Path("scripts/validation/architecture_ratchet.py")
RELEASE_CPU_TESTS = (
    'tests/test_distribution.py',
    'tests/test_release_cli.py',
    'tests/test_release_validation.py',
    'tests/test_cli_completion.py',
    'tests/test_cli_lightweight_paths.py',
    'tests/test_env_local_defaults.py',
    'tests/test_apptainer_build.py',
    'tests/test_install.py',
    'tests/test_cpu_release_example.py',
    'tests/test_run_provenance.py',
    'tests/test_evaluator_stages.py',
    'tests/test_evaluator_runtime_stages.py',
    'tests/test_resource_admission.py',
    'tests/test_argparser_enabled_aliases.py',
    'tests/test_paper_cli.py',
    'tests/test_paper_scores.py',
    'tests/test_paper_statistics.py',
    'tests/test_paper_agreement.py',
    'tests/test_paper_baselines.py',
    'tests/test_paper_twostate.py',
    'tests/test_paper_geometry.py',
    'tests/test_paper_cyclic.py',
    'tests/test_rna_beam.py',
    'tests/test_posthoc_collect_required_metrics.py',
    'tests/test_posthoc_filtering.py',
    'tests/test_posthoc_report.py',
    'tests/test_posthoc_target_chain_metrics.py',
    'tests/test_standard_scores_normalization.py',
    'tests/test_design_data.py',
    'tests/test_design_runtime.py',
    'tests/test_collection_identity.py',
    'tests/test_candidate_batch_runner.py',
    'tests/test_candidate_recovery.py',
    'tests/test_backend_startup.py',
    'tests/test_startup_validation.py',
    'tests/test_runtime_context.py',
    'tests/test_runtime_support.py',
    'tests/test_cleanup_protocol.py',
    'tests/test_p0_protocols.py',
    'tests/test_scientific_state_protocols.py',
    'tests/test_residual_cache_failures.py',
    'tests/test_initialization_protocols.py',
    'tests/test_mutator_state_protocols.py',
    'tests/test_posthoc_state_protocols.py',
    'tests/test_remaining_state_protocols.py',
    'tests/test_dplm_lifecycle.py',
    'tests/test_rapidock_runner.py',
    'tests/test_native_refinement_recovery.py',
    'tests/test_refinement_worker.py',
    'tests/test_model_execution.py',
    'tests/test_model_daemon.py',
    'tests/test_confidence_optional_torch.py',
    'tests/test_decision_assessments.py',
    'tests/test_evidence_boundaries.py',
    'tests/test_factory_lifecycle.py',
    'tests/test_run_execution_evidence.py',
    'tests/test_stage_evidence_regressions.py',
    'tests/test_design_native_scores.py',
    'tests/test_design_legacy.py',
    'tests/test_design_variable_length.py',
    'tests/test_native_flow_parity.py',
    'tests/test_portable_decision_assessments.py',
    'tests/test_portable_native_flow.py',
    'tests/test_design_native_registry.py',
    'tests/test_cli_proton_states.py',
    'tests/test_ph_core_losses.py',
    'tests/test_ph_sensitive_losses.py',
    'tests/test_posthoc_network_scores.py',
    'tests/test_proton_native_parity_contract.py',
    'tests/test_proton_network_fallback.py',
    'tests/test_proton_network_only.py',
    'tests/test_proton_network_roles.py',
    'tests/test_proton_pottsmpnn_mutator.py',
    'tests/test_proton_state_patterns.py',
    'tests/test_proton_state_scoring.py',
    'tests/test_interface_motif_rmsd.py',
    'tests/test_retention_and_storage.py',
    'tests/test_native_scores_retention.py',
    'tests/test_design_history_scaling.py',
    'tests/test_systemic_ratchet_and_guards.py',
)


EXECUTION_CPU_TESTS = RELEASE_CPU_TESTS + (
    'tests/test_configured_refinement.py',
    'tests/test_inference_pipeline.py',
    'tests/test_af3_pipeline.py',
    'tests/test_af3_execution_boundary.py',
    'tests/test_parallel_refinement.py',
    'tests/test_design_branch_owner.py',
    'tests/test_design_branching.py',
    'tests/test_local_model_pool.py',
    'tests/test_model_daemon_concurrency.py',
    'tests/test_telemetry_readiness_recovery.py',
    'tests/test_evaluator_startup.py',
    'tests/test_af3_lifecycle.py',
    'tests/test_af3_pool.py',
    'tests/test_auxiliary_resource_admission.py',
    'tests/test_runtime_review_regressions.py',
    'tests/test_design_native_prediction.py',
    'tests/test_protein_beam.py',
    'tests/test_protein_beam_routing.py',
    'tests/test_rfd4_feedback.py',
    'tests/test_rfd4_mutator.py',
)


def _run_architecture_ratchet() -> int:
    ratchet_path = REPO_ROOT / RATCHET_SCRIPT
    if not ratchet_path.is_file():
        if REPO_ROOT == _DEFAULT_REPO_ROOT:
            print(
                f"ERROR: missing architecture ratchet script: {ratchet_path}",
                file=sys.stderr,
            )
            return 2
        return 0
    return subprocess.run(
        [sys.executable, str(ratchet_path)],
        cwd=REPO_ROOT,
        check=False,
    ).returncode


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--suite", choices=("release", "execution"), default="release")
    options, arguments = parser.parse_known_args(arguments)
    ratchet_rc = _run_architecture_ratchet()
    if ratchet_rc != 0:
        return ratchet_rc
    selected = EXECUTION_CPU_TESTS if options.suite == "execution" else RELEASE_CPU_TESTS
    return subprocess.run(
        [sys.executable, "-m", "pytest", *selected, *arguments],
        cwd=REPO_ROOT,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
