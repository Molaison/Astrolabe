"""Systemic regression tests for Class 7 architecture ratchet and fail-closed guards.

Covers:
- AUD-P2-26: task_startup.py uses PersistenceLayout instead of hardcoded .framework paths.
- AUD-P2-27: architecture_ratchet.py pure-AST alias/spacing/path-component/SyntaxError enforcement.
- AUD-P2-28: release_cpu.py & .github/workflows/release-cpu.yml ratchet and storage/retention enrollment.
- EXT-P1-2: model_execution.py fails closed on resident registry + multi-worker (even with MULTI_ENDPOINT=1).
- EXT-P2-1: native_flow.py fails closed on unwired ASTROLABE_PROPOSAL_BUFFER_SIZE requests.
- EXT-P2-2: async_io.py routes cancelled queued archive writes through the flush()/close() error barrier.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
import importlib.util
import io
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from astrolabe.config.task_startup import validate_task_config
from astrolabe.design import native_flow
from astrolabe.design.retention import PersistenceLayout
from astrolabe.evaluators.async_io import AsyncArtifactWriter
from astrolabe.evaluators.scores import Scores
from astrolabe.runtime import model_execution


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# AUD-P2-26: task_startup.py PersistenceLayout migration
# ---------------------------------------------------------------------------


def test_task_startup_resume_uses_persistence_layout_and_validates_files(tmp_path):
    raw = {
        "out_dir": str(tmp_path),
        "repeats": 1,
        "search": {"algorithm": "beam", "resume": True},
        "dry_run": False,
    }
    cfg = OmegaConf.create(raw)

    with pytest.raises(ValueError, match="missing durable run files") as exc_info:
        validate_task_config(cfg, raw=raw, resolve_environment=True)
    message = str(exc_info.value)
    assert ".framework/journal.sqlite" in message
    assert ".framework/assets.json" in message

    layout = PersistenceLayout.for_output(tmp_path)
    layout.framework_root.mkdir(parents=True, exist_ok=True)
    layout.journal_path.write_bytes(b"")
    layout.assets_manifest_path.write_text("{}", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("search: {}\n", encoding="utf-8")
    (tmp_path / "provenance.json").write_text("{}", encoding="utf-8")
    (tmp_path / "01_evaluations.jsonl").write_text("", encoding="utf-8")

    # All durable files exist via PersistenceLayout: resume validation must pass.
    validate_task_config(cfg, raw=raw, resolve_environment=True)


def test_astrolabe_config_has_no_hidden_framework_literals():
    ratchet = _load_script("scripts/validation/architecture_ratchet.py", "architecture_ratchet_cfg")
    for path in sorted((REPO_ROOT / "astrolabe" / "config").glob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        info = ratchet.analyze_python_source(path.read_text(encoding="utf-8"), rel)
        assert info["hidden_runtime_roots"] == [], f"Unexpected hidden root literal in {rel}: {info['hidden_runtime_roots']}"


# ---------------------------------------------------------------------------
# AUD-P2-27: Pure-AST alias-aware ratchet enforcement
# ---------------------------------------------------------------------------


def test_ratchet_catches_scores_spacing_and_aliased_constructors():
    ratchet = _load_script("scripts/validation/architecture_ratchet.py", "architecture_ratchet_scores")

    cases = [
        ("Scores (plddt=1)\n", True),
        ("from astrolabe.evaluators.scores import Scores as S\nS(plddt=1)\n", True),
        ("from astrolabe.evaluators import scores as sc\nsc.Scores (iptm=0.5)\n", True),
        ("from astrolabe.evaluators.scores import Scores\nS = Scores\nS(ptm=0.8)\n", True),
        ("from astrolabe.evaluators.scores import Scores as S\nS(**payload)\n", True),
        ("from astrolabe.evaluators.scores import Scores as S\nS(overall={'plddt': 0.9})\n", False),
    ]
    for source, expected in cases:
        info = ratchet.analyze_python_source(source, "astrolabe/example.py")
        assert info["uses_flat_scores_ctor"] is expected, f"Failed for source:\n{source}"


def test_ratchet_catches_aliased_global_config_and_design_state_without_false_positives():
    ratchet = _load_script("scripts/validation/architecture_ratchet.py", "architecture_ratchet_gc")

    aliased_sources = [
        "import astrolabe.core.global_config as gc\nx = gc.design_state\n",
        "from astrolabe.core import global_config as gc\nx = gc.design_state.step\n",
        "from astrolabe.core.global_config import design_state as ds\nx = ds\n",
        "import astrolabe.core as core\nx = core.global_config.design_state\n",
    ]
    for source in aliased_sources:
        info = ratchet.analyze_python_source(source, "astrolabe/example.py")
        assert info["uses_global_config"] is True, source
        assert info["global_config_design_state_refs"] >= 1, source

    # Unrelated AlphaFold model_config.global_config attribute must not trigger.
    clean = "def f(model_config):\n    model_config.global_config.multimer_mode = True\n"
    clean_info = ratchet.analyze_python_source(clean, "astrolabe/example.py")
    assert clean_info["uses_global_config"] is False
    assert clean_info["global_config_design_state_refs"] == 0


def test_ratchet_catches_aliased_popen_legacy_standard_scores_and_normalize():
    ratchet = _load_script("scripts/validation/architecture_ratchet.py", "architecture_ratchet_aliases")

    popen_from = ratchet.analyze_python_source(
        "from subprocess import Popen as start\nstart(['echo', 'hi'])\n",
        "astrolabe/example.py",
    )
    assert popen_from["uses_subprocess_popen"] is True

    popen_mod = ratchet.analyze_python_source(
        "import subprocess as sp\nsp.Popen(['echo', 'hi'])\n",
        "astrolabe/example.py",
    )
    assert popen_mod["uses_subprocess_popen"] is True

    legacy_rel = ratchet.analyze_python_source(
        "from . import legacy as leg\n",
        "astrolabe/design/example.py",
    )
    assert legacy_rel["imports_legacy_module"] is True

    run_dyn = ratchet.analyze_python_source(
        "from importlib import import_module as im\nim('run')\n",
        "astrolabe/example.py",
    )
    assert run_dyn["run_module_reverse_import"] is True

    std_scores = ratchet.analyze_python_source(
        "from astrolabe.evaluators.utils import StandardScores as SS\nSS(overall={})\n",
        "astrolabe/example.py",
    )
    assert std_scores["uses_standard_scores"] is True

    norm_alias = ratchet.analyze_python_source(
        "from astrolabe.initializers.config import normalize_construction_config as norm\nnorm (cfg)\n",
        "astrolabe/example.py",
    )
    assert norm_alias["normalize_construction_config_calls"] == 1


def test_ratchet_catches_hidden_framework_path_components_but_skips_docstrings_and_owners():
    ratchet = _load_script("scripts/validation/architecture_ratchet.py", "architecture_ratchet_paths")

    bad_sources = [
        "p = '.framework/journal.sqlite'\n",
        "p = 'nested/.framework/assets.json'\n",
        "p = f'{root}/.framework/data.sqlite'\n",
        "p = '.trajectory/journal.sqlite'\n",
        "p = '.native_refinement/scratch'\n",
    ]
    for source in bad_sources:
        info = ratchet.analyze_python_source(source, "astrolabe/config/example.py")
        assert len(info["hidden_runtime_roots"]) >= 1, source

    docstring_only = '"""Documents `.framework/journal.sqlite` layout."""\nx = 1\n'
    doc_info = ratchet.analyze_python_source(docstring_only, "astrolabe/config/example.py")
    assert doc_info["hidden_runtime_roots"] == []

    owner_info = ratchet.analyze_python_source(
        "p = '.framework/journal.sqlite'\n",
        "astrolabe/design/retention.py",
    )
    assert owner_info["hidden_runtime_roots"] == []


def test_ratchet_syntax_error_fails_loudly_on_py310_plus_and_warns_in_fallback():
    ratchet = _load_script("scripts/validation/architecture_ratchet.py", "architecture_ratchet_syntax")

    # On Python >= 3.10 (default strict_syntax=None) or explicit strict_syntax=True,
    # unparseable code must raise SyntaxError instead of silently returning 0.
    with pytest.raises(SyntaxError):
        ratchet.analyze_python_source(
            "def broken(:\n    p = '.framework/journal.sqlite'\n",
            "astrolabe/broken.py",
            strict_syntax=True,
        )
    if sys.version_info >= (3, 10):
        with pytest.raises(SyntaxError):
            ratchet.analyze_python_source(
                "def broken(:\n    p = '.framework/journal.sqlite'\n",
                "astrolabe/broken.py",
            )

    # Simulated Python < 3.10 fallback emits a clear WARNING and still catches
    # hidden root path components instead of silently reporting 0.
    warn_buf = io.StringIO()
    info = ratchet.analyze_python_source(
        "class 123:\n    p = '.framework/journal.sqlite'\n",
        "astrolabe/broken.py",
        strict_syntax=False,
        warn_stream=warn_buf,
    )
    assert "WARNING:" in warn_buf.getvalue()
    assert "astrolabe/broken.py" in warn_buf.getvalue()
    assert info["parsed_with_ast"] is False
    assert len(info["hidden_runtime_roots"]) == 1


# ---------------------------------------------------------------------------
# AUD-P2-28: release_cpu.py & CI coverage enrollment
# ---------------------------------------------------------------------------


def test_release_cpu_and_workflow_enroll_ratchet_and_storage_suites(tmp_path, monkeypatch):
    release_cpu = _load_script("scripts/validation/release_cpu.py", "release_cpu_enrolled")

    required_suites = {
        "tests/test_retention_and_storage.py",
        "tests/test_native_scores_retention.py",
        "tests/test_design_history_scaling.py",
        "tests/test_systemic_ratchet_and_guards.py",
    }
    assert required_suites.issubset(set(release_cpu.RELEASE_CPU_TESTS))
    for test_rel in release_cpu.RELEASE_CPU_TESTS:
        assert (REPO_ROOT / test_rel).is_file(), f"Missing enrolled test: {test_rel}"

    workflow = (REPO_ROOT / ".github/workflows/release-cpu.yml").read_text(encoding="utf-8")
    assert "scripts/validation/architecture_ratchet.py" in workflow

    # Verify release_cpu.main executes architecture_ratchet.py before pytest and
    # propagates ratchet failure without running pytest.
    checkout = tmp_path / "checkout"
    ratchet_dir = checkout / "scripts/validation"
    ratchet_dir.mkdir(parents=True)
    ratchet_script = ratchet_dir / "architecture_ratchet.py"
    ratchet_script.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "Path('ratchet_ran').write_text('yes')\n"
        "raise SystemExit(7)\n",
        encoding="utf-8",
    )
    (checkout / "test_dummy.py").write_text(
        "from pathlib import Path\n"
        "def test_ok():\n"
        "    Path('pytest_ran').write_text('yes')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(release_cpu, "REPO_ROOT", checkout)
    monkeypatch.setattr(release_cpu, "RELEASE_CPU_TESTS", ("test_dummy.py",))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)

    assert release_cpu.main(["-q", "-p", "no:cacheprovider"]) == 7
    assert (checkout / "ratchet_ran").is_file()
    assert not (checkout / "pytest_ran").exists()

    # Once the ratchet passes, pytest runs and succeeds.
    ratchet_script.write_text("raise SystemExit(0)\n", encoding="utf-8")
    assert release_cpu.main(["-q", "-p", "no:cacheprovider"]) == 0
    assert (checkout / "pytest_ran").is_file()


# ---------------------------------------------------------------------------
# EXT-P1-2: resident registry + multi-worker fails closed even with MULTI_ENDPOINT=1
# ---------------------------------------------------------------------------


def test_multi_slot_rejects_resident_registry_even_when_multi_endpoint_env_set(monkeypatch):
    monkeypatch.setenv("ASTROLABE_RESIDENT_MODEL_REGISTRY", "/tmp/resident-registry.json")
    monkeypatch.setenv("ASTROLABE_RESIDENT_MODEL_MULTI_ENDPOINT", "1")

    spawned: list[tuple] = []
    real_cls = model_execution.NativeModelClient
    monkeypatch.setattr(
        model_execution,
        "NativeModelClient",
        lambda *args, **kwargs: spawned.append((args, kwargs)),
    )

    with pytest.raises(ValueError, match="ASTROLABE_RESIDENT_MODEL_REGISTRY") as exc_info:
        real_cls("fake", "astrolabe.fake:factory", {}, workers_per_gpu=2)
    assert "not implemented" in str(exc_info.value)
    assert spawned == []


def test_single_worker_with_registry_and_multi_worker_without_registry_still_work(monkeypatch):
    # Case 1: valid multi-worker WITHOUT resident registry spawns private children.
    monkeypatch.delenv("ASTROLABE_RESIDENT_MODEL_REGISTRY", raising=False)
    monkeypatch.delenv("ASTROLABE_RESIDENT_MODEL_MULTI_ENDPOINT", raising=False)
    created: list[object] = []

    class _FakeChild:
        def __init__(self, *args, **kwargs):
            self.metadata = {"device": "cpu", "runtime_lifecycle": {"request_local_rng": True, "model_id": "m1"}}
            self.owner = SimpleNamespace(pid=1234)
            self.max_pending = 4
            self.direct_payload = False
            self._transfer_rng = False
            self._resource_profile = None
            self.last_runtime_receipt = None
            created.append(self)

        def request(self, payload):
            return payload

        def shutdown(self):
            return None

    real_cls = model_execution.NativeModelClient
    monkeypatch.setattr(model_execution, "NativeModelClient", _FakeChild)
    pooled = real_cls("fake", "astrolabe.fake:factory", {}, workers_per_gpu=2)
    try:
        assert len(created) == 2
        assert pooled.workers_per_gpu == 2
    finally:
        pooled.shutdown()

    # Case 2: valid single-worker WITH resident registry bypasses _initialize_pooled.
    monkeypatch.setenv("ASTROLABE_RESIDENT_MODEL_REGISTRY", "/tmp/resident-registry.json")
    init_calls: list[dict] = []

    def _fake_initialize(self, *args, **kwargs):
        init_calls.append(kwargs)

    monkeypatch.setattr(real_cls, "_initialize", _fake_initialize)
    real_cls("fake", "astrolabe.fake:factory", {}, workers_per_gpu=1)
    assert len(init_calls) == 1


# ---------------------------------------------------------------------------
# EXT-P2-1: native_flow fails closed on unwired ASTROLABE_PROPOSAL_BUFFER_SIZE
# ---------------------------------------------------------------------------


def test_native_flow_rejects_unwired_proposal_buffer_size(monkeypatch):
    native_flow.shutdown_proposal_buffer()
    monkeypatch.setenv("ASTROLABE_PROPOSAL_BUFFER_SIZE", "8")

    # Direct validator rejects unwired buffer request.
    with pytest.raises(ValueError, match="ASTROLABE_PROPOSAL_BUFFER_SIZE"):
        native_flow._validate_proposal_buffer_request(
            buffer_state=None,
            batch_configured=False,
        )

    # Direct advance_optimization fails closed before touching execute_mutation.
    from astrolabe.design import native_mutation

    execute_called = {"called": False}

    def _forbidden_execute(*args, **kwargs):
        execute_called["called"] = True
        raise AssertionError("execute_mutation must not run on unwired buffer request")

    monkeypatch.setattr(native_mutation, "execute_mutation", _forbidden_execute)

    args = SimpleNamespace(steps=2, mutator=SimpleNamespace(proposal_batch=None))
    stage_manager = SimpleNamespace(
        current_stage="stage0",
        current_mutators=(),
        transition_consistency_gate_context=None,
    )
    context = native_flow.NativeScientificContext(
        args=args,
        loss=SimpleNamespace(),
        stages=stage_manager,
        runtime_config={},
        evaluate=lambda *a, **k: None,
        evaluate_proposal=lambda *a, **k: None,
        proposal_buffer=None,
    )
    decisions = SimpleNamespace(last_accepted=0)
    request = native_flow.NativeStepRequest(
        context=context,
        scores=Scores(names=()),
        decisions=decisions,
        step=1,
    )
    with pytest.raises(ValueError, match="ASTROLABE_PROPOSAL_BUFFER_SIZE"):
        native_flow.advance_optimization(request)
    assert execute_called["called"] is False


def test_native_flow_proposal_buffer_validation_accepts_wired_and_rejects_conflicts(monkeypatch):
    native_flow.shutdown_proposal_buffer()
    try:
        # Invalid integer / non-positive values fail closed.
        for bad in ("abc", "0", "-2"):
            monkeypatch.setenv("ASTROLABE_PROPOSAL_BUFFER_SIZE", bad)
            with pytest.raises(ValueError, match="positive integer"):
                native_flow._validate_proposal_buffer_request(
                    buffer_state=None,
                    batch_configured=False,
                )

        # Size 1 is serial (disabled) and allowed without a buffer.
        monkeypatch.setenv("ASTROLABE_PROPOSAL_BUFFER_SIZE", "1")
        native_flow._validate_proposal_buffer_request(
            buffer_state=None,
            batch_configured=False,
        )

        # Size > 1 succeeds when a proposal buffer owner IS configured.
        monkeypatch.setenv("ASTROLABE_PROPOSAL_BUFFER_SIZE", "8")
        native_flow.configure_proposal_buffer(
            lambda parent_key, seed: "proposal",
            lambda proposal, config: None,
            batch_size=2,
            base_seed=5,
        )
        state = native_flow._capture_proposal_buffer()
        assert state is not None
        try:
            native_flow._validate_proposal_buffer_request(
                buffer_state=state,
                batch_configured=False,
            )
            # Conflict with proposal_batch fails closed even when buffer is installed.
            with pytest.raises(ValueError, match="proposal_batch"):
                native_flow._validate_proposal_buffer_request(
                    buffer_state=state,
                    batch_configured=True,
                )
        finally:
            native_flow._release_proposal_buffer(state)
    finally:
        native_flow.shutdown_proposal_buffer()


# ---------------------------------------------------------------------------
# EXT-P2-2: async_io cancelled queued archive writes fail flush() and close()
# ---------------------------------------------------------------------------


def _submit_and_cancel_queued_write(writer: AsyncArtifactWriter, target: Path | None):
    gate = threading.Event()
    started = threading.Event()
    writer.submit(lambda: (started.set(), gate.wait(timeout=5.0)))
    assert started.wait(timeout=2.0)
    if target is not None:
        queued = writer.write_bytes(target, b"cancelled-payload")
    else:
        queued = writer.submit(lambda: b"never-ran")
    assert queued is not None
    assert queued.cancel() is True
    gate.set()
    return queued


def test_async_writer_cancelled_write_raises_on_flush(tmp_path):
    writer = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    try:
        cancelled_path = tmp_path / "cancelled_flush.bin"
        _submit_and_cancel_queued_write(writer, cancelled_path)

        # Never calling wait(cancelled_path): flush() MUST surface CancelledError.
        with pytest.raises(CancelledError):
            writer.flush()
        assert not cancelled_path.exists()
    finally:
        writer.close(raise_on_error=False)


def test_async_writer_cancelled_write_raises_on_close_and_context_exit(tmp_path):
    writer = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    cancelled_path = tmp_path / "cancelled_close.bin"
    _submit_and_cancel_queued_write(writer, cancelled_path)

    # Never calling wait() or flush(): close() MUST surface CancelledError.
    with pytest.raises(CancelledError):
        writer.close()
    assert not cancelled_path.exists()

    # Context manager exit without primary exception must also surface CancelledError.
    with pytest.raises(CancelledError):
        with AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True) as ctx_writer:
            _submit_and_cancel_queued_write(ctx_writer, tmp_path / "cancelled_ctx.bin")


def test_async_writer_cancelled_pathless_write_raises_on_flush_and_close():
    writer = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    try:
        _submit_and_cancel_queued_write(writer, None)
        with pytest.raises(CancelledError):
            writer.flush()
    finally:
        writer.close(raise_on_error=False)

    writer2 = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    _submit_and_cancel_queued_write(writer2, None)
    with pytest.raises(CancelledError):
        writer2.close()


def test_async_writer_wait_consumes_cancelled_error_before_flush(tmp_path):
    writer = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    try:
        cancelled_path = tmp_path / "cancelled_wait.bin"
        _submit_and_cancel_queued_write(writer, cancelled_path)

        with pytest.raises(CancelledError):
            writer.wait(cancelled_path)
        # Already surfaced via wait(); subsequent flush/close completes cleanly.
        writer.flush()
    finally:
        writer.close()
