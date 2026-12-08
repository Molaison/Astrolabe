"""Phase 6 boundary and live-context tests for the 15 MPNN/PLM/VDM mutator modules."""
from __future__ import annotations

import ast
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes, Segment, SegmentManager
from astrolabe.core.runtime_context import ActiveRuntimeContext, use_runtime_context
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.mutators.dplm import DPLMMutator
from astrolabe.mutators.esm2 import ESM2Mutator
from astrolabe.mutators.esm3 import ESM3Mutator
from astrolabe.mutators.esm_if1 import ESMIF1Mutator
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.membranempnn import MembraneMPNNMutator
from astrolabe.mutators.mpnn_logits import LogitMPNNMutator
from astrolabe.mutators.na_mpnn import NAMPNNMutator
from astrolabe.mutators.nemo import NeMOMutator
from astrolabe.mutators.nucleic_acid_design import NucleicAcidDesignMutator
from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator
from astrolabe.mutators.proton_pottsmpnn import ProtonPottsMPNNMutator
from astrolabe.mutators.vdm import VdmPairMutator, _literal_lineage
from astrolabe.mutators.vdm_ligand import VdmLigandMutator
from astrolabe.mutators.vdm_proton import VdmProtonMutator, _pair_queue


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_MUTATOR_FILES = (
    "astrolabe/mutators/dplm.py",
    "astrolabe/mutators/esm2.py",
    "astrolabe/mutators/esm3.py",
    "astrolabe/mutators/esm_if1.py",
    "astrolabe/mutators/ligandmpnn.py",
    "astrolabe/mutators/membranempnn.py",
    "astrolabe/mutators/mpnn_logits.py",
    "astrolabe/mutators/na_mpnn.py",
    "astrolabe/mutators/nemo.py",
    "astrolabe/mutators/nucleic_acid_design.py",
    "astrolabe/mutators/proteinmpnn.py",
    "astrolabe/mutators/proton_pottsmpnn.py",
    "astrolabe/mutators/vdm.py",
    "astrolabe/mutators/vdm_ligand.py",
    "astrolabe/mutators/vdm_proton.py",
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


def _make_protomer(
    name: str,
    sequence: str,
    *,
    ptype: ProtomerTypes = ProtomerTypes.PROTEIN,
    is_fixed: bool = False,
    ptm_dict: dict | None = None,
    config: str | None = None,
):
    seg = Segment(sequence, ptm_dict=dict(ptm_dict or {}))
    seg.is_fixed = is_fixed
    mutable_mask = np.zeros(len(sequence), dtype=bool) if is_fixed else np.ones(len(sequence), dtype=bool)
    proto = SimpleNamespace(
        name=name,
        type=ptype,
        components=[name],
        components_slices=[slice(0, len(sequence))],
        mutable_mask=mutable_mask,
        tied_positions=[],
        ptm_dict=dict(ptm_dict or {}),
        config=config if config is not None else (f"+{sequence}" if is_fixed else sequence),
        length=len(sequence),
        mutable_length=int(mutable_mask.sum()),
        sequence=sequence,
        mutated_sequence=sequence,
    )
    return proto, seg


def _bind_design_state(state: global_config.RuntimeState, proto_specs: dict[str, tuple[SimpleNamespace, Segment]]):
    manager = SegmentManager()
    protomers = {}
    segments = {}
    for name, (proto, seg) in proto_specs.items():
        protomers[name] = proto
        segments[name] = seg
        manager.add_segment(name, seg)
    design_state = state.get_owner("design_state")
    design_state.protomers = protomers
    design_state.segments = segments
    design_state.segment_manager = manager
    return design_state


def test_15_mutator_modules_have_zero_global_config_and_no_wrapper_classes():
    """AST and regex boundary check across all 15 MPNN/PLM/VDM mutator files."""
    token_re = re.compile(r"\bglobal_config\b")
    regex_offenders: list[str] = []
    ast_offenders: list[str] = []
    wrapper_offenders: list[str] = []
    missing_resolver: list[str] = []

    for rel in TARGET_MUTATOR_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing target file: {rel}"
        source = path.read_text(encoding="utf-8")
        if token_re.search(source):
            regex_offenders.append(rel)

        tree = ast.parse(source, filename=str(path))
        has_resolver_import = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "astrolabe.core.global_config" or alias.name.endswith(".global_config"):
                        ast_offenders.append(f"{rel}:{node.lineno}:import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.endswith("global_config") or any(alias.name == "global_config" for alias in node.names):
                    ast_offenders.append(f"{rel}:{node.lineno}:from {mod}")
                if mod == "astrolabe.core.runtime_context" and any(
                    alias.name == "resolve_runtime_context" for alias in node.names
                ):
                    has_resolver_import = True
            elif isinstance(node, ast.Name) and node.id == "global_config":
                ast_offenders.append(f"{rel}:{node.lineno}:name global_config")
            elif isinstance(node, ast.ClassDef) and node.name.endswith("RuntimeContext"):
                wrapper_offenders.append(f"{rel}:{node.lineno}:{node.name}")

        if not has_resolver_import:
            missing_resolver.append(rel)

    assert regex_offenders == [], f"Unexpected global_config token hits: {regex_offenders}"
    assert ast_offenders == [], f"Unexpected global_config AST hits: {ast_offenders}"
    assert wrapper_offenders == [], f"Unexpected local RuntimeContext wrapper classes: {wrapper_offenders}"
    assert missing_resolver == [], f"Files missing canonical resolve_runtime_context import: {missing_resolver}"


def test_ligandmpnn_and_proteinmpnn_helpers_use_live_scoped_runtime_context(tmp_path, monkeypatch):
    scoped = global_config.RuntimeState()
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "scoped_run"
    scoped.get_owner("runtime_resources").raw_model_results_dir = tmp_path / "scoped_raw"
    scoped.get_owner("current_run_state").step = 4
    _bind_design_state(scoped, {"A": _make_protomer("A", "ACDE"), "B": _make_protomer("B", "FGHI")})

    runner = SimpleNamespace(builtin_multichain=False, shutdown=lambda: None)
    ligand = LigandMPNNMutator(sequence_model_runner=runner)
    multistate = MultistateProteinMPNNMutator(sequence_model_runner=runner)

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(scoped_ctx):
        groups = ligand._group_shared_protomer_features({"AB": {"pdb_path": "ab.pdb"}, "A": {"pdb_path": "a.pdb"}})
        assert len(groups) == 1
        assert {oligo for oligo, _ in groups[0]} == {"AB", "A"}

        ligand_dir = ligand._multi_state_payload_dir()
        assert ligand_dir.is_relative_to(tmp_path / "scoped_raw")
        assert "step_004" in ligand._safe_group_name("AB")

        ms_dir = multistate._payload_dir(tmp_path / "fallback.pdb")
        assert ms_dir.is_relative_to(tmp_path / "scoped_raw")
        assert "step_004" in multistate._safe_group_name("AB")

        # Live step update is observed without re-instantiating either mutator.
        scoped.get_owner("current_run_state").step = 19
        assert "step_019" in ligand._safe_group_name("AB")
        assert "step_019" in multistate._safe_group_name("AB")


def test_mpnn_logits_prepare_reads_scoped_segment_graph(monkeypatch):
    scoped = global_config.RuntimeState()
    p_a, s_a = _make_protomer("A", "ACDE", ptm_dict={1: "SEP"})
    p_a.mutable_mask = np.array([True, True, False, True], dtype=bool)
    p_b, s_b = _make_protomer("B", "FG", is_fixed=True)
    design_state = _bind_design_state(scoped, {"A": (p_a, s_a), "B": (p_b, s_b)})

    runner = SimpleNamespace(builtin_multichain=False, shutdown=lambda: None)
    mutator = LogitMPNNMutator(sequence_model_runner=runner)

    def _fake_super_prepare(self, protomers, evaluation_scores, runtime_config):
        runtime_config["proposal_site_exclusions"]["A"] = [3]
        return {"AB": {"pdb_path": "ab.pdb"}}

    monkeypatch.setattr(LigandMPNNMutator, "prepare_mutation_input", _fake_super_prepare)
    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    scores = Scores(names=["AB"], overall=OverallScores(), artifacts=ScoreArtifacts(structures={"AB": "ab.pdb"}))
    with use_runtime_context(scoped_ctx):
        prepared = mutator.prepare_mutation_input({"A": design_state.protomers["A"]}, scores, {})

    chains = prepared["AB"]["_conditional_chains"]
    assert len(chains) == 2
    chain_a = chains[0]
    assert chain_a[1] == "A"
    # pos 0 editable, pos 1 PTM protected, pos 2 immutable, pos 3 selector excluded
    assert chain_a[4] == (True, False, False, False)
    assert chains[1][4] == (False, False)


def test_nemo_and_membranempnn_output_route_through_scoped_context(monkeypatch):
    scoped = global_config.RuntimeState()
    p_a, s_a = _make_protomer("A", "ACDE")
    design_state = _bind_design_state(scoped, {"A": (p_a, s_a)})

    nemo = NeMOMutator(runner=SimpleNamespace(close=lambda: None))
    features = {"protomer": "A", "parent": "ACDE", "editable": [0, 1], "budget": 2}
    output = (features, "WCDE", np.zeros(4), np.ones(4), {"backend": "nemo"})

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(scoped_ctx):
        nemo.prepare_mutation_output(output, {"A": p_a}, None, {})
        assert s_a.mutations == [(0, "A", "W", 0.0, 1.0)]
        assert global_config.design_state.segments == {}

        # Now test MembraneMPNNMutator.prepare_mutation_output in a clean scoped manager
        s_a.mutations = None
        mem = MembraneMPNNMutator.__new__(MembraneMPNNMutator)
        mem.name = "MembraneMPNN"
        mem.alias = "MembraneMPNN"
        mem.last_mutation_telemetry = {}
        scores = Scores(names=["A"], overall=OverallScores(), artifacts=ScoreArtifacts(structures={"A": "a.pdb"}))
        mem.prepare_mutation_output((("A", "ACDE", ["1", "2", "3", "4"], 2), "AYDE", [0.1] * 4, [0.9] * 4), {"A": p_a}, scores, {})
        assert s_a.mutations == [(1, "C", "Y", 0.1, 0.9)]
        assert design_state.segment_manager.segments["A"] is s_a


def test_na_mpnn_and_nucleic_acid_design_use_scoped_context(monkeypatch):
    scoped = global_config.RuntimeState()
    p_r, s_r = _make_protomer("R", "ACGU", ptype=ProtomerTypes.RNA)
    p_p, s_p = _make_protomer("P", "ACDE", ptype=ProtomerTypes.PROTEIN)
    design_state = _bind_design_state(scoped, {"R": (p_r, s_r), "P": (p_p, s_p)})

    na = NAMPNNMutator.__new__(NAMPNNMutator)
    na.max_mutations_per_proto = None
    na.supported_types = {ProtomerTypes.PROTEIN, ProtomerTypes.RNA, ProtomerTypes.DNA}
    na.n_mutations = lambda maximum=None: 2

    nad = NucleicAcidDesignMutator()
    nad.n_mutations = lambda maximum=None: 2

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(scoped_ctx):
        assert na._split_by_length("ACGUACDE", ["R", "P"]) == ["ACGU", "ACDE"]
        assert na._compute_mutation_budgets(["R", "P"]) == {"P": 1, "R": 1}
        assert na._resolve_segment_position(p_r, 2) == ("R", 2)

        queued_na = na._queue_proto_sequence_mutations(
            "R", "GCGU", excluded_positions=set(), budget=1, manager=design_state.segment_manager
        )
        assert queued_na == 1
        assert na._count_queued_by_proto(design_state.segment_manager) == {"R": 1}

        s_r.mutations = None
        assert nad._is_target_proto("R") is True
        assert nad._is_target_proto("P") is False
        assert nad._compute_mutation_budgets(["R", "P"]) == {"R": 2}
        assert nad._resolve_segment_position(p_r, 1) == ("R", 1)
        queued_nad = nad._queue_proto_mutations("R", "GGGU", excluded_positions=set(), budget=2)
        assert queued_nad == 2
        assert len(s_r.mutations) == 2
        assert global_config.design_state.segments == {}


def test_dplm_esm2_esm3_esm_if1_use_scoped_context(monkeypatch):
    scoped = global_config.RuntimeState()
    p_a, s_a = _make_protomer("A", "ACDE")
    _bind_design_state(scoped, {"A": (p_a, s_a)})
    scoped.get_owner("current_run_state").step = 7

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)

    scores = Scores(names=["A"], overall=OverallScores(), artifacts=ScoreArtifacts(structures={"A": "a.pdb"}))

    with use_runtime_context(scoped_ctx):
        # DPLM prepare_mutation_output queues into scoped segment_manager
        dplm = DPLMMutator.__new__(DPLMMutator)
        dplm.name = "DPLM"
        dplm.alias = "DPLM"
        dplm.n_mutations = lambda maximum=None: 2
        dplm._prefetch_save = False
        dplm.prepare_mutation_output(
            {
                "A": {
                    "samples": ["WCDE"],
                    "feature_dict": {
                        "combined_sequence": "ACDE",
                        "mask_positions": [0],
                        "mapping": [("A", i) for i in range(4)],
                    },
                }
            },
            {"A": p_a},
            scores,
            {},
        )
        assert len(s_a.mutations) == 1
        assert s_a.mutations[0][:3] == (0, "A", "W")
        assert global_config.design_state.segments == {}

        # ESM2 prepare_mutation_input reads scoped protomers
        esm2_mut = ESM2Mutator.__new__(ESM2Mutator)
        esm2_mut.name = "ESM2"
        esm2_mut.position_selector = None
        esm2_mut.n_mutations = lambda maximum=None: 1
        esm2_mut.alphabet = SimpleNamespace(
            get_batch_converter=lambda: (lambda items: (None, None, items))
        )
        monkeypatch.setattr("astrolabe.mutators.esm2.prepare_exclude_sites", lambda *a, **k: {"A": [1, 2, 3]})
        esm2_feats = esm2_mut.prepare_mutation_input({"A": p_a}, scores, {})
        assert esm2_feats["A"]["batch_tokens"] == [("A", "<mask>CDE")]

        # ESM3 prepare_mutation_input reads scoped protomers
        esm3_mut = ESM3Mutator.__new__(ESM3Mutator)
        esm3_mut.name = "ESM3"
        esm3_mut.position_selector = None
        esm3_mut._mutation_quota = lambda sequence_length: 1
        esm3_mut._mask_sequence = lambda seq, excl, quota: "_" + seq[1:]
        esm3_mut._build_protein_prompt = lambda seq: seq
        monkeypatch.setattr("astrolabe.mutators.esm3.prepare_exclude_sites", lambda *a, **k: {"A": [1, 2, 3]})
        esm3_feats = esm3_mut.prepare_mutation_input({"A": p_a}, scores, {})
        assert esm3_feats["A"]["protein_prompt"] == "_CDE"

        # ESM-IF1 prepare_mutation_input reads scoped protomers
        esm_if1_mut = ESMIF1Mutator.__new__(ESMIF1Mutator)
        esm_if1_mut.name = "ESM_IF1"
        esm_if1_mut.position_selector = None
        esm_if1_mut.predocker = None
        monkeypatch.setattr("astrolabe.mutators.esm_if1.prepare_exclude_sites", lambda *a, **k: {"A": [1, 2, 3]})
        monkeypatch.setattr("astrolabe.mutators.esm_if1.load_structure", lambda path, chains: "struct")
        monkeypatch.setattr(
            "astrolabe.mutators.esm_if1.get_atom_coords_residuewise",
            lambda atoms, structure: np.zeros((4, 3, 3), dtype=np.float32),
        )
        if1_feats = esm_if1_mut.prepare_mutation_input({"A": p_a}, scores, {})
        assert if1_feats["A"]["partial_seq"] == ["<mask>", "C", "D", "E"]


def test_proton_pottsmpnn_vdm_vdm_proton_and_vdm_ligand_use_scoped_context(tmp_path, monkeypatch):
    scoped = global_config.RuntimeState()
    p_a, s_a = _make_protomer("A", "ACDE", config="ACDE")
    design_state = _bind_design_state(scoped, {"A": (p_a, s_a)})
    scoped.get_owner("current_run_state").mutation_num = 3
    scoped.get_owner("current_run_state").step = 12
    scoped.get_owner("runtime_resources").out_dir = tmp_path / "vdm_out"

    scoped_ctx = _ctx(scoped)
    _forbid_global_config(monkeypatch)
    with use_runtime_context(scoped_ctx):
        # 1. ProtonPottsMPNNMutator._validate_segment_manager and compute_mutation
        proton = ProtonPottsMPNNMutator.__new__(ProtonPottsMPNNMutator)
        proton.runner = SimpleNamespace(
            design_sequences=lambda **kwargs: {"selected": {"canonical_sequence": "WCDE"}}
        )
        proton.n_mutations = lambda maximum=None: 2
        proton._mutation_budget = lambda: 2
        assert proton._validate_segment_manager({"A": p_a}) is design_state.segment_manager
        computed = proton.compute_mutation(
            {"A": {"binder_protomer": "A", "binder_sequence": "ACDE", "max_mutations": 2}}
        )
        assert computed["A"]["selected"]["canonical_sequence"] == "WCDE"

        # 2. vdm._literal_lineage reads scoped segments + segment_manager
        root, lineage = _literal_lineage(p_a)
        assert root == "ACDE"
        assert lineage["length"] == 4

        # 3. vdm_proton._pair_queue and _mutation_budget read live scoped state
        vp = VdmProtonMutator.__new__(VdmProtonMutator)
        assert vp._mutation_budget() == 3
        scoped.get_owner("current_run_state").mutation_num = 5
        assert vp._mutation_budget() == 5

        s_a.mutations = [(0, "A", "W", 0.0, 0.0)]
        snap = _pair_queue(p_a, "ACDE", "WCDE")
        assert snap == {"A": [(0, "A", "W", 0.0, 0.0)]}

        # 4. vdm_ligand.prepare_mutation_output queues into scoped manager & reads scoped step
        s_a.mutations = None
        vl = VdmLigandMutator.__new__(VdmLigandMutator)
        vl.multi_site = False
        vl.n_mutations = lambda maximum=None: 2
        features = {
            "receptor": "A",
            "receptor_chain": "A",
            "ligand_chain": "B",
            "ligand_ccd": "LIG",
            "sequence": "ACDE",
            "positions": {1: 0},
            "ranked": (0, set()),
            "structure": tmp_path / "complex.pdb",
        }
        placement = {"position": 0, "residue_number": 1, "from": "A", "to": "Y"}
        res = vl.prepare_mutation_output(
            (features, placement, 1, False, 0.05),
            {"A": p_a},
            None,
            {},
        )
        assert res["vdm_ligand"]["step"] == 12
        assert s_a.mutations == [(0, "A", "Y", 0.0, 0.0)]
        assert global_config.design_state.segments == {}
