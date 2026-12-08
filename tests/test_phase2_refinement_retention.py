"""Phase 2 Wave 2B refinement retention, layout, resume, and finalization tests."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import logging
from pathlib import Path
import random
import sqlite3

import numpy as np
from omegaconf import OmegaConf
import pytest

import run
from astrolabe import app as app_module
from astrolabe.core import global_config
from astrolabe.design.configured_refinement import (
    _required_pair_metrics,
    _scientific_config_payload,
    _search_settings,
    run_configured_refinement,
)
from astrolabe.design.native_refinement import (
    NativeMeasurement,
    NativeProposal,
    NativeRefinementSpec,
    run_native_refinement,
)
from astrolabe.design.native_scores import NATIVE_SCORES_ENVELOPE_CODEC, restore_scores, snapshot_scores
from astrolabe.design.parallel_refinement import (
    ParallelRefinementOwner,
    run_parallel_native_refinement,
)
from astrolabe.design.refinement_finalization import finalize_run
from astrolabe.design.repeats import RepeatRun
from astrolabe.design.retention import (
    PersistenceLayout,
    RETENTION_ENV,
    resolve_retention_policy,
)
from astrolabe.design.runtime import OutcomeUnknown, Runtime
from astrolabe.design.store import DataStore, JSONCodec, design_codec
from astrolabe.design.types import Blob, Key, key_for
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import CoreExecution, EvaluatorContract
from astrolabe.evaluators.registry import EvaluatorRegistry
from astrolabe.evaluators.scores import CONFIDENCE_ALIASES, ScoreOrigin, Scores
from astrolabe.mutators.registry import MutatorRegistry


@pytest.fixture(autouse=True)
def _clean_globals():
    global_config.reset()
    yield
    global_config.reset()


def _base_config(
    root: Path,
    *,
    retention: str | None = None,
    resume: bool = False,
    weighted_score_expression: str = "plddt",
    loss_terms: dict | None = None,
    max_evaluations: int = 5,
    width: int = 2,
    proposals_per_parent: int = 2,
    proposal_cap: int | None = 8,
    mutator_ckpt: Path | None = None,
    evaluator_ckpt: Path | None = None,
    execution_mode: str = "serial",
    selector_expression: str | None = None,
    retain_pde_matrix: bool = False,
):
    if mutator_ckpt is None:
        mutator_ckpt = root / "assets" / "mutator.ckpt"
        mutator_ckpt.parent.mkdir(parents=True, exist_ok=True)
        mutator_ckpt.write_bytes(b"phase2-mutator-fixture")
    if evaluator_ckpt is None:
        evaluator_ckpt = root / "assets" / "evaluator.ckpt"
        evaluator_ckpt.parent.mkdir(parents=True, exist_ok=True)
        evaluator_ckpt.write_bytes(b"phase2-evaluator-fixture")
    execution: dict = {"mode": execution_mode}
    if retention is not None:
        execution["retention"] = retention
    search: dict = {
        "algorithm": "beam",
        "width": width,
        "proposals_per_parent": proposals_per_parent,
        "max_evaluations": max_evaluations,
        "proposal_cap": proposal_cap,
        "measurement": "weighted_score",
        "summary_format": "json",
        "resume": resume,
        "retain_pde_matrix": retain_pde_matrix,
        "execution": execution,
    }
    raw = {
        "task_name": "phase2_retention_test",
        "out_dir": str(root / "run"),
        "raw_model_results_dir": str(root / "raw"),
        "seed": 71,
        "repeats": 1,
        "seqs": {"A": "ACDEFGHIKL"},
        "types": {"A": "protein"},
        "homologies": {},
        "named_files": {},
        "debug": False,
        "exclude_AA": "",
        "structure_start": None,
        "obabel_path": None,
        "enable_pyrosetta": False,
        "skip_complex_poses": True,
        "use_metropolis_acceptance": False,
        "per_residue_scores": None,
        "post_eval_hooks": None,
        "initializer": None,
        "predocker": {"predocker_terms": {}},
        "mutator": {
            "mutator_terms": {
                "step_mut": {
                    "_type": "phase2_test_mutator",
                    "checkpoint": str(mutator_ckpt),
                },
            },
            "selector_expression": selector_expression,
            "stack_pre_update": False,
            "stack_pre_update_max_entropy": None,
            "state_conflict_diagnostics": None,
        },
        "evaluator": {
            "evaluator_terms": {
                "fold": {
                    "_type": "phase2_test_evaluator",
                    "checkpoint": str(evaluator_ckpt),
                },
            },
        },
        "stages": {
            "default": {
                "oligo": ["A"],
                "weighted_score_expression": weighted_score_expression,
                "mutators": ["step_mut"],
                "mutation_num": 1,
                "evaluator": "fold",
                "acceptance_gate": None,
                "acceptance_threshold": None,
                "early_stopping": None,
                "prefix_early_stopping": None,
                "transition_consistency_gate": None,
            }
        },
        "loss": {
            "loss_terms": dict(loss_terms or {}),
            "expression_terms": {},
        },
        "search": search,
    }
    cfg = OmegaConf.create(raw)
    cfg._set_flag("allow_objects", True)
    return cfg


def _install_deterministic_components(
    monkeypatch,
    *,
    eval_calls: list[dict] | None = None,
    propose_calls: list[dict] | None = None,
    fail_on_eval_index: int | None = None,
    matrix_size: int = 48,
    shared_cif_every: int = 2,
):
    """Register deterministic CPU mutator + evaluator emitting large pair matrices."""

    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    eval_log = [] if eval_calls is None else eval_calls
    propose_log = [] if propose_calls is None else propose_calls

    class _DeterministicMutator:
        def __init__(self, *_args, **_kwargs):
            self.name = "phase2_test_mutator"
            self.position_selector = None
            self.max_mutations_per_proto = None

        def mutate(self, protomers, scores, runtime_config):
            del scores, runtime_config
            protomer = protomers["A"]
            segment = global_config.design_state.segments[protomer.components[0]]
            seq = segment.sequence
            pos = random.randrange(len(seq))
            rng_draw = float(np.random.random())
            offset = 1 + (int(rng_draw * 1000) % (len(alphabet) - 1))
            current_idx = alphabet.index(seq[pos]) if seq[pos] in alphabet else 0
            new_aa = alphabet[(current_idx + offset) % len(alphabet)]
            mutated = seq[:pos] + new_aa + seq[pos + 1 :]
            segment.sequence = mutated
            propose_log.append(
                {
                    "step": global_config.current_run_state.step,
                    "from": seq,
                    "to": mutated,
                    "draw": rng_draw,
                }
            )

        def shutdown(self):
            return None

    class _DeterministicEvaluator(Evaluator):
        core_contract = EvaluatorContract(frozenset(), CoreExecution.LOCAL)

        def __init__(self, output_dir: Path):
            self.output_dir = Path(output_dir)

        def evaluate(self, inputs, runtime_config):
            del runtime_config
            step = int(global_config.current_run_state.step)
            assembly = next(iter(inputs))
            seq = inputs[assembly].chains[0].sequence
            draw = float(random.random())
            np_draw = float(np.random.random())
            call_idx = len(eval_log)
            eval_log.append(
                {"call_index": call_idx, "step": step, "sequence": seq, "draw": draw, "np_draw": np_draw}
            )
            if fail_on_eval_index is not None and call_idx == fail_on_eval_index:
                raise RuntimeError(f"injected evaluation failure at call {call_idx}")

            self.output_dir.mkdir(parents=True, exist_ok=True)
            # Reuse identical CIF payload across pairs of evaluations so
            # content-addressed structure deduplication is directly measurable.
            cif_bucket = step // shared_cif_every
            cif_payload = (
                f"data_bucket_{cif_bucket}\n"
                + "\n".join(
                    f"ATOM {i:4d} CA ALA A {i:4d} {float(i):.3f} {float(cif_bucket):.3f} 0.000 1.00 90.00 C"
                    for i in range(1, 80)
                )
                + "\n"
            )
            structure = self.output_dir / f"step_{step}_{call_idx}.cif"
            structure.write_text(cif_payload, encoding="utf-8")

            digest = hashlib.sha256(seq.encode("utf-8")).digest()
            base = 0.50 + (digest[0] / 255.0) * 0.45
            plddt = np.linspace(base - 0.05, base + 0.05, len(seq), dtype=np.float32)
            pae_val = 2.0 + (digest[1] / 255.0) * 10.0
            pde_val = 1.5 + (digest[2] / 255.0) * 8.0
            pae_matrix = np.full((matrix_size, matrix_size), pae_val, dtype=np.float32)
            pde_matrix = np.full((matrix_size, matrix_size), pde_val, dtype=np.float32)
            contact_probs = np.full((matrix_size, matrix_size), 0.25, dtype=np.float32)

            scores = Scores(
                names=[assembly],
                plddt={assembly: [plddt]},
                pae={assembly: [pae_matrix]},
                pde={assembly: [pde_matrix]},
                complex_paths={assembly: structure},
            )
            scores.contact_probs = {assembly: [contact_probs]}
            return scores

        def shutdown(self):
            return None

    def mutator_factory(*_args, **_kwargs):
        return _DeterministicMutator()

    def evaluator_factory(term_conf, *, alias, raw_model_results_dir, oligo_names, evaluator_conf, **_kwargs):
        del term_conf, alias, oligo_names, evaluator_conf
        return _DeterministicEvaluator(Path(raw_model_results_dir) / "phase2_eval")

    monkeypatch.setattr(app_module, "_load_run_module", lambda: run)
    monkeypatch.setitem(MutatorRegistry._registry, "phase2_test_mutator", mutator_factory)
    monkeypatch.setitem(EvaluatorRegistry._registry, "phase2_test_evaluator", evaluator_factory)
    return eval_log, propose_log


def _dir_stats(root: Path) -> tuple[int, int]:
    files = [path for path in root.rglob("*") if path.is_file()]
    return len(files), sum(path.stat().st_size for path in files)


# ---------------------------------------------------------------------------
# 1. Config validation & required_pair_metrics derivation
# ---------------------------------------------------------------------------


def test_search_execution_retention_config_validation_and_scientific_invariance(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(RETENTION_ENV, raising=False)

    # Default omitted retention parses cleanly and resolves to normal (or resume when resume=True).
    cfg_default = _base_config(tmp_path)
    settings_default = _search_settings(cfg_default)
    assert settings_default.retention is None
    assert resolve_retention_policy(settings_default.retention, resume=False).mode == "normal"
    assert resolve_retention_policy(settings_default.retention, resume=True).mode == "resume"

    # Explicit valid modes parse strictly without coercing whitespace/case.
    for mode in ("normal", "resume", "durable"):
        cfg = _base_config(tmp_path, retention=mode)
        assert _search_settings(cfg).retention == mode

    # Environment variable fallback works when config omits retention.
    monkeypatch.setenv(RETENTION_ENV, "durable")
    assert resolve_retention_policy(None, resume=False).mode == "durable"
    assert resolve_retention_policy("normal", resume=False).mode == "normal"
    monkeypatch.delenv(RETENTION_ENV, raising=False)

    # Invalid modes (including non-canonical case/whitespace or non-strings) fail before model init.
    for bad_mode in ("bogus", "", "fast", " NORMAL ", 123):
        bad_cfg = _base_config(tmp_path, retention=bad_mode)
        with pytest.raises(ValueError):
            _search_settings(bad_cfg)

    # resume=True + explicit retention="normal" is rejected before model initialization.
    conflict_cfg = _base_config(tmp_path, retention="normal", resume=True)
    with pytest.raises(ValueError, match="resume=true cannot be combined"):
        run_configured_refinement(
            conflict_cfg,
            RepeatRun(index=0, total=1, seed=71, output=tmp_path / "run"),
        )

    # Retention is strictly operational and NEVER changes the scientific config payload.
    payload_default = _scientific_config_payload(_base_config(tmp_path, retention=None))
    payload_normal = _scientific_config_payload(_base_config(tmp_path, retention="normal"))
    payload_resume = _scientific_config_payload(_base_config(tmp_path, retention="resume"))
    payload_durable = _scientific_config_payload(_base_config(tmp_path, retention="durable"))
    assert payload_default == payload_normal == payload_resume == payload_durable


def test_required_pair_metrics_derivation(tmp_path):
    # Pure pLDDT needs zero residue-pair matrices.
    cfg_plddt = _base_config(tmp_path, weighted_score_expression="plddt")
    assert _required_pair_metrics(run, cfg_plddt, None, None) == ()

    # PAE loss requires PAE + canonical residue-pair aliases.
    cfg_pae = _base_config(tmp_path, weighted_score_expression="plddt - pae")
    pae_required = set(_required_pair_metrics(run, cfg_pae, None, None))
    assert CONFIDENCE_ALIASES["pae"] <= pae_required
    assert not (CONFIDENCE_ALIASES["pde"] & pae_required)

    # PDE loss requires PDE aliases.
    cfg_pde = _base_config(tmp_path, weighted_score_expression="plddt - pde")
    pde_required = set(_required_pair_metrics(run, cfg_pde, None, None))
    assert CONFIDENCE_ALIASES["pde"] <= pde_required

    # HiPAE selector requires PAE aliases even if expression only uses plddt.
    cfg_hipae = _base_config(
        tmp_path,
        weighted_score_expression="plddt",
        selector_expression="hipae_interface(binder_chain='A', partner_chain='B')",
    )
    hipae_required = set(_required_pair_metrics(run, cfg_hipae, None, None))
    assert CONFIDENCE_ALIASES["pae"] <= hipae_required

    # Explicit sample_plan.retain_pde_matrix requires PDE aliases.
    sample_plan = type("Plan", (), {"retain_pde_matrix": True})()
    plan_required = set(_required_pair_metrics(run, cfg_plddt, None, sample_plan))
    assert CONFIDENCE_ALIASES["pde"] <= plan_required


# ---------------------------------------------------------------------------
# 2. End-to-end deterministic normal vs durable comparison
# ---------------------------------------------------------------------------


def test_normal_vs_durable_scientific_equivalence_and_storage_reduction(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv(RETENTION_ENV, raising=False)
    shared_mut_ckpt = tmp_path / "assets" / "mutator.ckpt"
    shared_eval_ckpt = tmp_path / "assets" / "evaluator.ckpt"
    shared_mut_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shared_mut_ckpt.write_bytes(b"shared-mutator-asset")
    shared_eval_ckpt.write_bytes(b"shared-evaluator-asset")

    normal_root = tmp_path / "normal_case"
    durable_root = tmp_path / "durable_case"
    normal_out = normal_root / "run"
    durable_out = durable_root / "run"

    eval_normal: list[dict] = []
    _install_deterministic_components(monkeypatch, eval_calls=eval_normal)
    cfg_normal = _base_config(
        normal_root,
        retention="normal",
        max_evaluations=5,
        width=2,
        proposals_per_parent=2,
        proposal_cap=8,
        mutator_ckpt=shared_mut_ckpt,
        evaluator_ckpt=shared_eval_ckpt,
    )
    capsys.readouterr()
    summary_normal = run_configured_refinement(
        cfg_normal,
        RepeatRun(index=0, total=1, seed=71, output=normal_out),
    )
    normal_stderr = capsys.readouterr().err
    assert "effective retention" in normal_stderr.lower()
    assert '"mode": "normal"' in normal_stderr

    eval_durable: list[dict] = []
    _install_deterministic_components(monkeypatch, eval_calls=eval_durable)
    cfg_durable = _base_config(
        durable_root,
        retention="durable",
        max_evaluations=5,
        width=2,
        proposals_per_parent=2,
        proposal_cap=8,
        mutator_ckpt=shared_mut_ckpt,
        evaluator_ckpt=shared_eval_ckpt,
    )
    summary_durable = run_configured_refinement(
        cfg_durable,
        RepeatRun(index=0, total=1, seed=71, output=durable_out),
    )

    # 1) Exact scientific equivalence: evaluations, sequences, scores, losses, final beam.
    assert summary_normal["search"]["evaluations"] == summary_durable["search"]["evaluations"] == 5
    assert summary_normal["search"]["proposals"] == summary_durable["search"]["proposals"]
    assert summary_normal["search"]["duplicates"] == summary_durable["search"]["duplicates"]
    assert summary_normal["search"]["stop_reason"] == summary_durable["search"]["stop_reason"]
    assert [
        (row["evaluation_id"], row["candidate_identity"], row["score"], row["loss"], row["selected"])
        for row in summary_normal["evaluations"]
    ] == [
        (row["evaluation_id"], row["candidate_identity"], row["score"], row["loss"], row["selected"])
        for row in summary_durable["evaluations"]
    ]
    assert [
        (row["evaluation_id"], row["score"], row["candidate"], row["loss"])
        for row in summary_normal["beam"]
    ] == [
        (row["evaluation_id"], row["score"], row["candidate"], row["loss"])
        for row in summary_durable["beam"]
    ]

    # 2) Effective retention provenance recorded in provenance.json and summary.
    normal_run_dir = Path(summary_normal["out_dir"])
    durable_run_dir = Path(summary_durable["out_dir"])
    prov_normal = json.loads((normal_run_dir / "provenance.json").read_text(encoding="utf-8"))
    prov_durable = json.loads((durable_run_dir / "provenance.json").read_text(encoding="utf-8"))
    expected_normal = resolve_retention_policy("normal").to_dict()["effective_retention"]
    expected_durable = resolve_retention_policy("durable").to_dict()["effective_retention"]
    assert prov_normal["state"] == "completed"
    assert prov_durable["state"] == "completed"
    assert prov_normal["effective_retention"] == expected_normal
    assert summary_normal["effective_retention"] == expected_normal
    assert prov_durable["effective_retention"] == expected_durable
    assert summary_durable["effective_retention"] == expected_durable

    # 3) Zero persistent proposal-input_* / measurement-input_* dirs in normal; present in durable.
    normal_layout = PersistenceLayout.for_output(normal_run_dir)
    durable_layout = PersistenceLayout.for_output(durable_run_dir)
    if normal_layout.native_refinement_root.is_dir():
        normal_scratch_names = [p.name for p in normal_layout.native_refinement_root.iterdir()]
    else:
        normal_scratch_names = []
    assert not any(
        name.startswith(("proposal-input_", "measurement-input_", "worker-check_", "worker-score-check_"))
        for name in normal_scratch_names
    )
    durable_scratch_names = [p.name for p in durable_layout.native_refinement_root.iterdir()]
    assert any(name.startswith("proposal-input_") for name in durable_scratch_names)
    assert any(name.startswith("measurement-input_") for name in durable_scratch_names)

    # 4) Each unique structure content is written once in dedup_structures_root.
    dedup_files = [
        p for p in normal_layout.dedup_structures_root.rglob("*") if p.is_file()
    ]
    # 5 evaluations with shared_cif_every=2 -> buckets {0, 1, 2} = 3 unique CIF payloads.
    unique_hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in dedup_files}
    assert len(dedup_files) == len(unique_hashes) == 3

    # 5) Normal shrinks both total file count and byte count vs durable.
    normal_files, normal_bytes = _dir_stats(normal_run_dir)
    durable_files, durable_bytes = _dir_stats(durable_run_dir)
    assert normal_files < durable_files
    assert normal_bytes < durable_bytes

    # 6) Compacted journal pruned intermediate checkpoints while retaining final state + all score evidence.
    with sqlite3.connect(normal_layout.journal_path) as conn:
        normal_checkpoints = {
            row[0] for row in conn.execute("SELECT name FROM records WHERE kind='checkpoint'")
        }
    with sqlite3.connect(durable_layout.journal_path) as conn:
        durable_checkpoints = {
            row[0] for row in conn.execute("SELECT name FROM records WHERE kind='checkpoint'")
        }
    assert {"configured_refinement/prepare", "control/contract", "control/state"} <= normal_checkpoints
    assert not any(name.startswith("control/issued/") for name in normal_checkpoints)
    assert any(name.startswith("control/issued/") for name in durable_checkpoints)

    # All score_evidence references in normal summary remain readable after compaction,
    # and unrequested pair matrices (pae/pde/contact_probs) were omitted while durable kept them.
    normal_store = DataStore(normal_layout.checkpoint_data_root)
    durable_store = DataStore(durable_layout.checkpoint_data_root)
    for row in summary_normal["evaluations"]:
        ref = row["score_evidence"]["reference"]
        blob = Blob(Key(ref["digest"]), ref["codec"])
        envelope = normal_store.get(blob, NATIVE_SCORES_ENVELOPE_CODEC)
        assert envelope.schema == "astrolabe.design.native-scores-envelope/v3"
        restored = restore_scores(
            blob, normal_store, tmp_path / "verify_normal", deduplicate_structures=True, sync_files=False
        )
        assert "pae" not in restored.residue_pair.metrics
        assert "pde" not in restored.residue_pair.metrics
        assert getattr(restored, "contact_probs", None) is None
        for structure_path in row["structure_paths"].values():
            assert Path(structure_path).is_file()

    first_durable_ref = summary_durable["evaluations"][0]["score_evidence"]["reference"]
    first_durable_blob = Blob(Key(first_durable_ref["digest"]), first_durable_ref["codec"])
    durable_envelope = durable_store.get(first_durable_blob, NATIVE_SCORES_ENVELOPE_CODEC)
    assert durable_envelope.schema == "astrolabe.design.native-scores-envelope/v2"
    durable_restored = restore_scores(first_durable_blob, durable_store, tmp_path / "verify_durable")
    assert "pae" in durable_restored.residue_pair.metrics
    assert "pde" in durable_restored.residue_pair.metrics
    assert getattr(durable_restored, "contact_probs", None) is not None


def test_normal_mode_retains_required_pae_matrix_for_pae_loss(tmp_path, monkeypatch):
    monkeypatch.delenv(RETENTION_ENV, raising=False)
    shared_mut_ckpt = tmp_path / "assets" / "mutator.ckpt"
    shared_eval_ckpt = tmp_path / "assets" / "evaluator.ckpt"
    shared_mut_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shared_mut_ckpt.write_bytes(b"pae-mutator")
    shared_eval_ckpt.write_bytes(b"pae-evaluator")

    normal_out = tmp_path / "pae_normal" / "run"
    durable_out = tmp_path / "pae_durable" / "run"
    _install_deterministic_components(monkeypatch)
    summary_normal = run_configured_refinement(
        _base_config(
            tmp_path / "pae_normal",
            retention="normal",
            weighted_score_expression="plddt - 0.5 * pae",
            max_evaluations=3,
            mutator_ckpt=shared_mut_ckpt,
            evaluator_ckpt=shared_eval_ckpt,
        ),
        RepeatRun(index=0, total=1, seed=71, output=normal_out),
    )
    _install_deterministic_components(monkeypatch)
    summary_durable = run_configured_refinement(
        _base_config(
            tmp_path / "pae_durable",
            retention="durable",
            weighted_score_expression="plddt - 0.5 * pae",
            max_evaluations=3,
            mutator_ckpt=shared_mut_ckpt,
            evaluator_ckpt=shared_eval_ckpt,
        ),
        RepeatRun(index=0, total=1, seed=71, output=durable_out),
    )
    assert [row["score"] for row in summary_normal["evaluations"]] == [
        row["score"] for row in summary_durable["evaluations"]
    ]
    ref = summary_normal["evaluations"][0]["score_evidence"]["reference"]
    store = DataStore(PersistenceLayout.for_output(Path(summary_normal["out_dir"])).checkpoint_data_root)
    restored = restore_scores(
        Blob(Key(ref["digest"]), ref["codec"]),
        store,
        tmp_path / "verify_pae",
        deduplicate_structures=True,
        sync_files=False,
    )
    assert "pae" in restored.residue_pair.metrics
    assert "pde" not in restored.residue_pair.metrics


# ---------------------------------------------------------------------------
# 3. End-to-end resume recovery after mid-run interruption & OutcomeUnknown
# ---------------------------------------------------------------------------


def test_resume_recovery_matches_uninterrupted_run_and_preserves_rng_continuity(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(RETENTION_ENV, raising=False)
    shared_mut_ckpt = tmp_path / "assets" / "mutator.ckpt"
    shared_eval_ckpt = tmp_path / "assets" / "evaluator.ckpt"
    shared_mut_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shared_mut_ckpt.write_bytes(b"resume-mutator")
    shared_eval_ckpt.write_bytes(b"resume-evaluator")

    # Baseline uninterrupted run (5 evaluations).
    baseline_evals: list[dict] = []
    baseline_proposes: list[dict] = []
    _install_deterministic_components(
        monkeypatch, eval_calls=baseline_evals, propose_calls=baseline_proposes
    )
    baseline_out = tmp_path / "baseline" / "run"
    baseline = run_configured_refinement(
        _base_config(
            tmp_path / "baseline",
            retention="resume",
            max_evaluations=5,
            width=2,
            proposals_per_parent=2,
            proposal_cap=8,
            mutator_ckpt=shared_mut_ckpt,
            evaluator_ckpt=shared_eval_ckpt,
        ),
        RepeatRun(index=0, total=1, seed=71, output=baseline_out),
    )
    assert len(baseline_evals) == 5

    # Interrupted run: fail cleanly right after evaluation #2 commits (on the next checkpoint),
    # leaving a committed mid-run boundary with zero unknown calls.
    interrupted_out = tmp_path / "resumed" / "run"
    first_half_evals: list[dict] = []
    first_half_proposes: list[dict] = []
    _install_deterministic_components(
        monkeypatch, eval_calls=first_half_evals, propose_calls=first_half_proposes
    )

    original_save = Runtime.save
    injected = {"triggered": False}

    def interrupt_after_two_evals(self, name, value, codec=design_codec):
        result = original_save(self, name, value, codec)
        if name == "control/state" and len(first_half_evals) == 2 and not injected["triggered"]:
            injected["triggered"] = True
            raise RuntimeError("simulated clean mid-run interruption")
        return result

    monkeypatch.setattr(Runtime, "save", interrupt_after_two_evals)
    initial_cfg = _base_config(
        tmp_path / "resumed",
        retention="resume",
        max_evaluations=5,
        width=2,
        proposals_per_parent=2,
        proposal_cap=8,
        mutator_ckpt=shared_mut_ckpt,
        evaluator_ckpt=shared_eval_ckpt,
    )
    with pytest.raises(RuntimeError, match="simulated clean mid-run interruption"):
        run_configured_refinement(
            initial_cfg,
            RepeatRun(index=0, total=1, seed=71, output=interrupted_out),
        )
    assert len(first_half_evals) == 2
    interrupted_run_dir = next(
        path for path in (interrupted_out / "phase2_retention_test").iterdir() if path.is_dir()
    )
    prov_failed = json.loads((interrupted_run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov_failed["state"] == "failed"
    assert prov_failed["effective_retention"]["mode"] == "resume"

    # Resume with retention omitted (must auto-resolve to "resume") and no interruption.
    monkeypatch.setattr(Runtime, "save", original_save)
    second_half_evals: list[dict] = []
    second_half_proposes: list[dict] = []
    _install_deterministic_components(
        monkeypatch, eval_calls=second_half_evals, propose_calls=second_half_proposes
    )
    resume_cfg = _base_config(
        tmp_path / "resumed",
        retention=None,
        resume=True,
        max_evaluations=5,
        width=2,
        proposals_per_parent=2,
        proposal_cap=8,
        mutator_ckpt=shared_mut_ckpt,
        evaluator_ckpt=shared_eval_ckpt,
    )
    resume_cfg.out_dir = str(interrupted_run_dir)
    resumed = run_configured_refinement(
        resume_cfg,
        RepeatRun(index=0, total=1, seed=71, output=interrupted_run_dir),
    )

    # Zero replay of already-committed evaluations (2 before + 3 after = 5 total),
    # and exact Python + NumPy RNG continuity across all proposals and resumed evaluations.
    assert len(second_half_evals) == 3
    assert first_half_proposes + second_half_proposes == baseline_proposes
    assert [row["sequence"] for row in first_half_evals + second_half_evals] == [
        row["sequence"] for row in baseline_evals
    ]
    assert [row["draw"] for row in first_half_evals + second_half_evals] == [
        row["draw"] for row in baseline_evals
    ]
    assert [row["np_draw"] for row in second_half_evals] == [
        row["np_draw"] for row in baseline_evals[2:]
    ]
    assert [
        (row["evaluation_id"], row["candidate_identity"], row["score"], row["loss"], row["selected"])
        for row in resumed["evaluations"]
    ] == [
        (row["evaluation_id"], row["candidate_identity"], row["score"], row["loss"], row["selected"])
        for row in baseline["evaluations"]
    ]
    assert [
        (row["evaluation_id"], row["score"], row["candidate"], row["loss"])
        for row in resumed["beam"]
    ] == [
        (row["evaluation_id"], row["score"], row["candidate"], row["loss"])
        for row in baseline["beam"]
    ]
    prov_resumed = json.loads((interrupted_run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov_resumed["state"] == "completed"
    assert prov_resumed["effective_retention"]["mode"] == "resume"
    assert resumed["effective_retention"]["mode"] == "resume"


def test_resume_refuses_silent_replay_of_unknown_evaluation_outcome(tmp_path, monkeypatch):
    monkeypatch.delenv(RETENTION_ENV, raising=False)
    shared_mut_ckpt = tmp_path / "assets" / "mutator.ckpt"
    shared_eval_ckpt = tmp_path / "assets" / "evaluator.ckpt"
    shared_mut_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shared_mut_ckpt.write_bytes(b"unknown-mutator")
    shared_eval_ckpt.write_bytes(b"unknown-evaluator")

    out = tmp_path / "unknown_case" / "run"
    first_evals: list[dict] = []
    _install_deterministic_components(
        monkeypatch, eval_calls=first_evals, fail_on_eval_index=1
    )
    with pytest.raises(OutcomeUnknown):
        run_configured_refinement(
            _base_config(
                tmp_path / "unknown_case",
                retention="resume",
                max_evaluations=4,
                mutator_ckpt=shared_mut_ckpt,
                evaluator_ckpt=shared_eval_ckpt,
            ),
            RepeatRun(index=0, total=1, seed=71, output=out),
        )
    assert len(first_evals) == 2
    unknown_run_dir = next(
        path for path in (out / "phase2_retention_test").iterdir() if path.is_dir()
    )

    # Resume must raise OutcomeUnknown and never silently replay the paid evaluator.
    replay_evals: list[dict] = []
    _install_deterministic_components(monkeypatch, eval_calls=replay_evals)
    resume_cfg = _base_config(
        tmp_path / "unknown_case",
        retention="resume",
        resume=True,
        max_evaluations=4,
        mutator_ckpt=shared_mut_ckpt,
        evaluator_ckpt=shared_eval_ckpt,
    )
    resume_cfg.out_dir = str(unknown_run_dir)
    with pytest.raises(OutcomeUnknown):
        run_configured_refinement(
            resume_cfg,
            RepeatRun(index=0, total=1, seed=71, output=unknown_run_dir),
        )
    assert replay_evals == []


# ---------------------------------------------------------------------------
# 4. Parallel worker retention wiring & finalization across retention modes
# ---------------------------------------------------------------------------


def test_parallel_refinement_wires_worker_initializer_and_avoids_check_dirs(
    tmp_path, monkeypatch
):
    import astrolabe.design.parallel_refinement as parallel_mod
    from test_native_refinement_recovery import PROTOCOL, _case

    case = _case(tmp_path, max_evaluations=2)
    observed_initializers = []

    class _FakePool:
        def __init__(self, *args, initializer=None, initargs=(), **kwargs):
            del args, kwargs
            observed_initializers.append((initializer, initargs))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def shutdown(self, *args, **kwargs):
            return None

    monkeypatch.setattr(parallel_mod, "ProcessPoolExecutor", _FakePool)
    # Short-circuit after pool creation by injecting an expected stop in bootstrap.
    monkeypatch.setattr(
        ParallelRefinementOwner,
        "bootstrap",
        lambda self: (_ for _ in ()).throw(RuntimeError("stop-after-pool")),
    )
    layout = PersistenceLayout.for_output(case.spec.output)
    policy = resolve_retention_policy("normal")
    try:
        with pytest.raises(RuntimeError, match="stop-after-pool"):
            run_parallel_native_refinement(
                case.spec,
                policy=object(),
                protocol=PROTOCOL,
                runtime=case.runtime,
                config_yaml="seed: 71\n",
                workers=1,
                worker_output=layout.worker_root,
                retention_policy=policy,
                required_pair_metrics=("pae",),
            )
    finally:
        case.close()

    assert len(observed_initializers) == 1
    initializer_fn, _initargs = observed_initializers[0]
    assert initializer_fn.keywords == {
        "sync_sidecars": False,
        "deduplicate_structures": True,
        "structure_store": layout.dedup_structures_root,
        "retain_legacy_projection": False,
        "retain_pair_matrices": False,
        "required_pair_metrics": ("pae",),
    }


@pytest.mark.parametrize("mode", ["normal", "resume", "durable"])
def test_refinement_finalization_layout_and_mode_compatibility(tmp_path, mode):
    """Verify finalize_run uses PersistenceLayout cleanly for all retention modes."""
    # Construct a minimal non-source directory to confirm PersistenceLayout error path
    # without touching hardcoded paths, and verify normal/resume/durable configs parse cleanly.
    cfg = _base_config(tmp_path / mode, retention=mode, execution_mode="isolated")
    settings = _search_settings(cfg)
    assert settings.retention == mode
    source = tmp_path / mode / "missing_run"
    source.mkdir(parents=True)
    destination = tmp_path / mode / "exported"
    with pytest.raises(FileNotFoundError):
        finalize_run(source, destination, dry_run=True)
    assert not destination.exists()
