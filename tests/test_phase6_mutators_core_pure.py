"""Phase 6 boundary and live-context tests for the 15 core/proposal mutator modules."""
from __future__ import annotations

import ast
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import (
    ProtomerTypes,
    Segment,
    SegmentManager,
)
from astrolabe.core.runtime_context import (
    ActiveRuntimeContext,
    use_runtime_context,
)
from astrolabe.evaluators.scores import OverallScores, PerResidueScores, ScoreArtifacts, Scores
from astrolabe.mutators import proposal_batch
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.motif_breaker import MotifBreakerMutator, MotifTarget
from astrolabe.mutators.proposal_batch import (
    ProposalDaemonPool,
    _Base,
    _parent_batch_blockers,
    _stack_workspace,
)
from astrolabe.mutators.proposal_contract import (
    MutationSequenceProvenance,
    ProposalRequest,
    mutation_sequence_view,
)
from astrolabe.mutators.proposal_sequence import _axes
from astrolabe.mutators.random_substitution import (
    PoreBlockingSubstitutionMutator,
    RandomSubstitutionMutator,
    generate_aa_freqs,
)
from astrolabe.mutators.rfd4 import RFD4Mutator
from astrolabe.mutators.structure_inputs import prepare_structure_input_scores
from astrolabe.mutators.utils import (
    EmptyMutationSelection,
    aggregate_per_proto_scores,
    build_mutator_runtime_config,
    state_conflict_output_path,
)
from astrolabe.mutators.x_mix import XMixMutator
from astrolabe.utils.constant import restype_str_to_int


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_MUTATOR_FILES = (
    "astrolabe/mutators/base.py",
    "astrolabe/mutators/utils.py",
    "astrolabe/mutators/proposal_batch.py",
    "astrolabe/mutators/proposal_composition.py",
    "astrolabe/mutators/proposal_contract.py",
    "astrolabe/mutators/proposal_coupled.py",
    "astrolabe/mutators/proposal_sequence.py",
    "astrolabe/mutators/proposal_specialized.py",
    "astrolabe/mutators/structure_inputs.py",
    "astrolabe/mutators/structure_sync.py",
    "astrolabe/mutators/random_substitution.py",
    "astrolabe/mutators/motif_breaker.py",
    "astrolabe/mutators/rfd4.py",
    "astrolabe/mutators/rfd4_feedback.py",
    "astrolabe/mutators/x_mix.py",
)


@pytest.fixture(autouse=True)
def _isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _ctx(state: global_config.RuntimeState) -> ActiveRuntimeContext:
    return ActiveRuntimeContext.from_runtime_context(state)


def _forbid_global_config(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("global_config.build_runtime_context() must not be called")

    monkeypatch.setattr(global_config, "build_runtime_context", _boom)


class _ScopedProtomer:
    """Minimal Protomer view bound directly to a scoped SegmentManager (no global_config)."""

    def __init__(self, name: str, segment_name: str, manager: SegmentManager, *, ptype=ProtomerTypes.PROTEIN):
        self.name = name
        self.type = ptype
        self.components = [segment_name]
        self._manager = manager
        self._locked_positions: set[int] = set()
        self._homology: dict[int, str] = {}

    @property
    def sequence(self) -> str:
        return "".join(self._manager.segments[c].sequence for c in self.components)

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def components_slices(self) -> list[slice]:
        slices = []
        offset = 0
        for c in self.components:
            seg_len = len(self._manager.segments[c].sequence)
            slices.append(slice(offset, offset + seg_len))
            offset += seg_len
        return slices

    @property
    def segment_refs(self) -> tuple[int, ...]:
        return tuple(id(self._manager.segments[c]) for c in self.components)

    @property
    def ptm_dict(self) -> dict[int, str]:
        out: dict[int, str] = {}
        offset = 0
        for c in self.components:
            seg = self._manager.segments[c]
            for pos, ptm in (seg.ptm_dict or {}).items():
                out[offset + pos] = ptm
            offset += len(seg.sequence)
        return out

    @property
    def mutable_mask(self) -> np.ndarray:
        mask = np.ones(self.length, dtype=bool)
        for pos in self._locked_positions:
            if 0 <= pos < len(mask):
                mask[pos] = False
        return mask

    def aggregate_bool(self, mask: np.ndarray) -> np.ndarray:
        return np.asarray(mask, dtype=bool)

    def add_locked_positions(self, positions) -> None:
        self._locked_positions.update(positions)

    def propagating_probs(self, probs: np.ndarray, *, segments=None) -> None:
        target = self._manager.segments if segments is None else segments
        for c, sl in zip(self.components, self.components_slices):
            target[c].add_probs(probs[0, sl, :] if probs.ndim == 3 else probs[sl, :])


def _build_scoped_protomer_state(
    sequences: dict[str, str],
    *,
    mutable_names: tuple[str, ...] | None = None,
) -> tuple[global_config.RuntimeState, SegmentManager, dict[str, _ScopedProtomer]]:
    """Build a standalone RuntimeState with real SegmentManager/Segments and zero global_config coupling."""
    manager = SegmentManager()
    protomers: dict[str, _ScopedProtomer] = {}
    for name, seq in sequences.items():
        seg_name = f"{name}_1"
        manager.add_segment(seg_name, Segment(seq, {}, False, ProtomerTypes.PROTEIN))
        protomers[name] = _ScopedProtomer(name, seg_name, manager)

    state = global_config.RuntimeState()
    ds = state.get_owner("design_state")
    ds.segment_manager = manager
    ds.segments = manager.segments
    ds.protomers.update(protomers)
    names = tuple(sequences) if mutable_names is None else mutable_names
    ds.mutable_protomers.update({name: protomers[name] for name in names})
    return state, manager, protomers


def test_target_15_mutators_have_zero_global_config_refs_and_no_wrapper_classes():
    """AST and regex boundary check across all 15 core/proposal mutator modules."""
    token_re = re.compile(r"\bglobal_config\b")

    regex_offenders: list[str] = []
    ast_offenders: list[str] = []
    wrapper_offenders: list[str] = []

    for rel in TARGET_MUTATOR_FILES:
        path = REPO_ROOT / rel
        assert path.exists(), f"Expected target file to exist: {rel}"
        source = path.read_text(encoding="utf-8")
        if token_re.search(source):
            regex_offenders.append(rel)

        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "astrolabe.core.global_config" or alias.name.endswith(".global_config"):
                        ast_offenders.append(f"{rel}:{node.lineno}:import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.endswith("global_config") or any(alias.name == "global_config" for alias in node.names):
                    ast_offenders.append(f"{rel}:{node.lineno}:from {mod}")
            elif isinstance(node, ast.Name) and node.id == "global_config":
                ast_offenders.append(f"{rel}:{node.lineno}:name global_config")
            elif isinstance(node, ast.ClassDef) and node.name.endswith("RuntimeContext"):
                wrapper_offenders.append(f"{rel}:{node.lineno}:{node.name}")

    assert regex_offenders == [], f"Unexpected global_config token hits: {regex_offenders}"
    assert ast_offenders == [], f"Unexpected global_config AST hits: {ast_offenders}"
    assert wrapper_offenders == [], f"Unexpected local RuntimeContext wrapper classes: {wrapper_offenders}"


def test_mutator_base_n_mutations_and_finalize_use_scoped_runtime_context(monkeypatch):
    class _DummyMutator(Mutator):
        alias = "dummy"

        def prepare_mutation_input(self, protomer, evaluation_scores, runtime_config):
            return {}

        def compute_mutation(self, input_feat):
            return {}

        def prepare_mutation_output(self, mutation_output, protomer, evaluation_scores, runtime_config):
            return mutation_output

    scoped, manager, _ = _build_scoped_protomer_state({"A": "ACDEFG"})
    scoped.get_owner("current_run_state").mutation_num = 3
    global_config.current_run_state.mutation_num = 99

    seg_name = next(iter(manager.segments))
    manager.add_mutations([(seg_name, (0, "A", "G", 1.0, 0.0))], 1)
    assert manager.segments[seg_name].sequence == "ACDEFG"

    ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    mutator = _DummyMutator()
    with use_runtime_context(ctx):
        assert mutator.n_mutations() == 3
        assert mutator.n_mutations(maximum=2) == 2
        mutator.finalize_pending_mutations()

    assert manager.segments[seg_name].sequence == "GCDEFG"
    assert global_config.current_run_state.mutation_num == 99


def test_random_substitution_and_pore_blocker_use_scoped_runtime_context(monkeypatch):
    scoped, manager, protomers = _build_scoped_protomer_state({"A": "ACDE"})
    scoped.get_owner("mutation_policy").excluded_amino_acids = ["C", "W"]
    scoped.get_owner("current_run_state").mutation_num = 2
    scoped.get_owner("current_run_state").step = 7

    global_config.mutation_policy.excluded_amino_acids = ["A"]
    global_config.current_run_state.step = 999
    global_config.current_run_state.pore_bottleneck_activation_index = None

    ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        freqs = generate_aa_freqs(4, type=ProtomerTypes.PROTEIN)
        assert freqs[0, 0, restype_str_to_int["C"]] == 0.0
        assert freqs[0, 0, restype_str_to_int["W"]] == 0.0
        assert freqs[0, 0, restype_str_to_int["A"]] > 0.0

        mutator = RandomSubstitutionMutator(
            mutation_method="frequency_adjusted",
            select_positions="plddt",
        )
        features = mutator.prepare_mutation_input(protomers, Scores(names=["A"]), {})
        mutator._project_probabilities(features, segments=manager.segments)
        seg = next(iter(manager.segments.values()))
        assert seg.probs
        assert np.asarray(seg.probs[0]).shape == (4, 20)

        pore = PoreBlockingSubstitutionMutator(
            position_selector="A",
            active_steps=[7],
        )
        assert pore._current_step() == 7
        pore.record_proposal_activation(7)

    assert scoped.get_owner("current_run_state").pore_bottleneck_activation_index == 0
    assert global_config.current_run_state.pore_bottleneck_activation_index is None


def test_xmix_and_motif_breaker_use_scoped_runtime_context(monkeypatch):
    scoped, manager, protomers = _build_scoped_protomer_state({"A": "AAAAAA"})
    scoped.get_owner("mutation_policy").excluded_amino_acids = ["C", "M", "W"]
    scoped.get_owner("current_run_state").mutation_num = 2
    scoped.get_owner("current_run_state").step = 4
    scoped.get_owner("components").stage_manager = SimpleNamespace(
        current_stage="stage_scoped",
        _resolve_stage_mutation_value=lambda: 2,
        current_mutator_weights={},
    )

    global_config.mutation_policy.excluded_amino_acids = ["A"]
    global_config.current_run_state.step = 100

    ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        xmix = XMixMutator(x_fraction=0.5)
        assert "C" not in xmix.residue_set
        assert "M" not in xmix.residue_set
        assert "A" in xmix.residue_set
        features = xmix.prepare_mutation_input(protomers, Scores(names=["A"]), {})
        assert "A" in features
        assert len(features["A"]["sampled_positions"]) == 2
        output = xmix.compute_mutation(features)
        xmix.prepare_mutation_output(output, protomers, Scores(names=["A"]), {})

        breaker = MotifBreakerMutator(helix_min_run=4, helix_break_motif="GP")
        built = breaker._build_segment_mutations(
            protomers["A"],
            MotifTarget(proto="A", start=1, length=2, motif="GP", context="helix"),
        )
        assert [(edit[0], edit[1], edit[2]) for _, edit in built] == [(1, "A", "G"), (2, "A", "P")]
        with pytest.raises(EmptyMutationSelection, match="stage 'stage_scoped', step 4"):
            breaker._skip_empty({}, "no targets")


def test_mutator_utils_resolve_scoped_runtime_context(tmp_path, monkeypatch):
    scoped, _manager, _protomers = _build_scoped_protomer_state({"A": "ACDE"})
    scoped_out = tmp_path / "scoped_out"
    scoped.get_owner("runtime_resources").out_dir = scoped_out
    scoped.get_owner("current_run_state").step = 11
    scoped.get_owner("current_run_state").ignored_complexes = ["AB"]
    scoped.get_owner("current_run_state").negative_design_complexes = ["AC"]
    scoped.get_owner("components").stage_manager = SimpleNamespace(
        current_stage="scoped_stage",
        current_oligo=["A"],
        transition_consistency_gate_context=None,
    )

    global_config.runtime_resources.out_dir = tmp_path / "global_out"
    global_config.current_run_state.step = 999

    ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        conflict_path = state_conflict_output_path({"current_mutator_alias": "m1"})
        assert conflict_path == scoped_out / "mutator_state_conflicts" / "step_011_m1.csv"

        runtime_cfg = build_mutator_runtime_config(step=11)
        assert runtime_cfg["oligo"] == ["A"]
        assert runtime_cfg["ignored_complexes"] == ["AB"]
        assert runtime_cfg["negative_design_complexes"] == ["AC"]

        scores = Scores(
            names=["A"],
            overall=OverallScores(),
            per_residue=PerResidueScores(protomer_plddt={"A": [np.array([0.8, 0.7, 0.6, 0.5])]}),
        )
        aggregated = aggregate_per_proto_scores(scores, runtime_cfg)
        assert "A" in aggregated
        assert aggregated["A"].shape == (1, 4)


def test_proposal_batch_predockers_daemon_pool_and_stack_workspace_use_scoped_context(monkeypatch):
    scoped, manager, _protomers = _build_scoped_protomer_state({"A": "ACDE"})
    scoped.get_owner("current_run_state").mutation_num = 5
    scoped.get_owner("components").predockers = {
        "reusable_dock": SimpleNamespace(supports_parent_batch_reuse=True),
        "nonreusable_dock": SimpleNamespace(supports_parent_batch_reuse=False),
    }

    added_resources: list[tuple[object, str]] = []

    class _FakeOwner:
        def add(self, resource, label):
            added_resources.append((resource, label))

    scoped.get_owner("components").resource_owner = _FakeOwner()
    global_config.current_run_state.mutation_num = 42

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    ctx = _ctx(scoped)
    monkeypatch.setattr(proposal_batch, "NativeModelClient", _FakeClient)
    _forbid_global_config(monkeypatch)

    with use_runtime_context(ctx):
        reusable_mutator = SimpleNamespace(
            alias="m_ok",
            predocker="reusable_dock",
            position_selector=None,
            center_selector=None,
            feedback=None,
        )
        nonreusable_mutator = SimpleNamespace(
            alias="m_bad",
            predocker="nonreusable_dock",
            position_selector=None,
            center_selector=None,
            feedback=None,
        )
        assert _parent_batch_blockers([reusable_mutator]) == []
        assert _parent_batch_blockers([nonreusable_mutator]) == [
            "m_bad.predocker:nonreusable_dock.not_parent_batch_reusable"
        ]

        pool = ProposalDaemonPool()
        client = pool.client("backend_x", "factory_x", label="scoped.client")
        assert isinstance(client, _FakeClient)
        assert added_resources == [(client, "scoped.client")]

        with _stack_workspace(manager):
            scoped.get_owner("current_run_state").mutation_num = 1
        assert scoped.get_owner("current_run_state").mutation_num == 5

    assert global_config.current_run_state.mutation_num == 42


def test_proposal_contract_and_proposal_sequence_use_scoped_runtime_context(monkeypatch):
    scoped, manager, protomers = _build_scoped_protomer_state({"A": "ACDE", "B": "GGGG"})
    scoped.get_owner("current_run_state").ignored_complexes = ["AB"]
    scoped.get_owner("current_run_state").negative_design_complexes = []

    global_config.current_run_state.ignored_complexes = ["A"]

    ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        provenance = MutationSequenceProvenance(manager)
        assert provenance.parent_protomers == {"A": "ACDE", "B": "GGGG"}

        with mutation_sequence_view(manager, parent_sequences=provenance.parent_sequences):
            assert protomers["A"].sequence == "ACDE"

        base = _Base(protomers, manager)
        req = ProposalRequest(
            mutator=SimpleNamespace(alias="seq_m", name="ESM3"),
            base=base,
            scores=Scores(names=["A", "AB"], overall=OverallScores()),
            runtime={},
            budget=1,
            count=1,
            seed=1,
            pool=None,
            commit_probability=None,
            step=1,
            draw_index=0,
        )
        axes, eligible = _axes(req, {})
        assert set(axes) == {"A"}
        assert set(eligible) == {"A"}


def test_structure_inputs_and_rfd4_boundary_use_scoped_runtime_context(tmp_path, monkeypatch):
    scoped, _manager, _protomers = _build_scoped_protomer_state({"A": "ACDE"})

    ref_pdb = tmp_path / "scoped_ref.pdb"
    ref_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C\nEND\n", encoding="utf-8")
    primary_pdb = tmp_path / "primary.pdb"
    primary_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C\nEND\n", encoding="utf-8")

    ref_scores = Scores(
        names=["A"],
        overall=OverallScores(),
        artifacts=ScoreArtifacts(structures={"A": ref_pdb}),
    )

    class _FakeRefs:
        def resolve(self, source):
            if source != "scoped_ref":
                raise KeyError(source)
            return SimpleNamespace(oligo="A", scores=lambda: ref_scores)

    scoped.get_owner("initializer_state").structure_references = _FakeRefs()
    scoped.get_owner("input_factory").covalent_bonds = [("A", 1, "B", 1)]

    ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(ctx):
        primary = Scores(
            names=["A"],
            overall=OverallScores(),
            artifacts=ScoreArtifacts(structures={"A": primary_pdb}),
        )
        prepared = prepare_structure_input_scores(
            primary,
            supplemental_structures="scoped_ref",
            mutator_name="test_mut",
        )
        assert len(prepared.supplemental) == 1
        assert prepared.supplemental[0].source == "scoped_ref"

        with pytest.raises(ValueError, match="RFD4 does not support covalent_bonds"):
            RFD4Mutator._validate_boundary({})


def test_process_global_fallback_remains_compatible():
    """Without use_runtime_context(...), mutators still read live process-global state."""
    global_config.mutation_policy.excluded_amino_acids = ["W"]
    global_config.current_run_state.step = 12
    global_config.runtime_resources.out_dir = Path("/tmp/astrolabe_fallback_test")

    freqs = generate_aa_freqs(3, type=ProtomerTypes.PROTEIN)
    assert freqs[0, 0, restype_str_to_int["W"]] == 0.0
    assert state_conflict_output_path({"current_mutator_alias": "fb"}) == (
        Path("/tmp/astrolabe_fallback_test") / "mutator_state_conflicts" / "step_012_fb.csv"
    )
