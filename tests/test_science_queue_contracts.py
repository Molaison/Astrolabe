import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import run
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.evaluators.utils import StandardScores
from astrolabe.mutators import proton_pottsmpnn as proton
from astrolabe.mutators import vdm
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.rfd4 import RFD4Mutator
from astrolabe.mutators.vdm_proton import VdmProtonMutator


class SelectedRunner:
    def __init__(self, sequence):
        self.sequence = sequence
        self.calls = []

    def design_sequences(self, **features):
        self.calls.append(copy.deepcopy(features))
        tokens = {**proton.STANDARD_AA_TO_TOKEN, "H": "HIS-S"}
        return {"selected": {"canonical_sequence": self.sequence,
                             "extended_tokens": [tokens[a] for a in self.sequence]}}

    def close(self):
        pass


class QueueSource(Mutator):
    name = "injected_queue_source"

    def __init__(self, position=0, target="V", entropy=0.0):
        self.position, self.target, self.entropy = position, target, entropy
        self.calls = []

    def mutate(self, protomers, scores, runtime):
        proto = protomers["A"]
        self.calls.append(proto.sequence)
        global_config.segment_manager.add_mutations(
            [(proto.components[0], (self.position, proto.sequence[self.position],
                                    self.target, self.entropy, 0.0))], 1)


@pytest.fixture
def science(monkeypatch, tmp_path):
    global_config.reset()
    for name, value in (("segments", {}), ("protomers", {}), ("mutable_protomers", {}),
                        ("named_files", {}), ("segment_manager", SegmentManager()),
                        ("exclude_AA", [])):
        global_config.init_const(name, value)
    global_config.set_variable("mutation_num", 2)
    proto = Protomer("A", "AAAA", "p")
    global_config.protomers["A"] = proto
    global_config.mutable_protomers["A"] = proto
    calls = []

    def selector(*args, **kwargs):
        calls.append(args[1].names)
        return {}

    monkeypatch.setattr(proton, "prepare_exclude_sites", selector)
    monkeypatch.setattr(vdm, "prepare_exclude_sites", selector)
    scores = StandardScores(names=["A"], plddt={}, complex_paths={"A": tmp_path / "source.pdb"})
    yield SimpleNamespace(proto=proto, manager=global_config.segment_manager,
                          scores=scores, selectors=calls, root=tmp_path)
    global_config.reset()


def plain(sequence="AALA", **kwargs):
    runner = SelectedRunner(sequence)
    mutator = proton.ProtonPottsMPNNMutator(
        sequence_model_runner=runner,
        criteria={"method": "greedy_energy_block", "infill_scope": "chain", "center_count": 0},
        **kwargs)
    return mutator, runner


@pytest.mark.parametrize("runtime,names", [
    ({"ignored_complexes": ["A"]}, ["A"]),
    ({"negative_design_complexes": ["A"]}, ["A"]),
    ({"ignored_complexes": ["A"], "negative_design_complexes": ["AA"]}, ["A", "AA"]),
])
def test_all_contexts_excluded_never_selects_or_models(science, runtime, names):
    science.scores.names = names
    mutator, runner = plain()
    assert mutator._active_scores(science.scores, runtime).names == []
    with pytest.raises(ValueError, match="exactly one active complex"):
        mutator.mutate(global_config.protomers, science.scores, runtime)
    assert science.selectors == []
    assert runner.calls == []


@pytest.mark.parametrize("order", ["first", "last"])
@pytest.mark.parametrize("network_only", [False, True])
def test_plain_stacks_reject_both_orders_before_first_model(science, order, network_only, monkeypatch):
    from astrolabe.mutators import proton_network_geometry
    monkeypatch.setattr(proton_network_geometry, "build_network_pair_preferences", lambda *a, **k: ([], {}))
    mutator, runner = plain("AAAA", network_only=network_only)
    source = QueueSource()
    stack = [mutator, source] if order == "first" else [source, mutator]
    with pytest.raises(ValueError, match="pre.update"):
        run.execute_mutation_step(stack, science.scores, {}, 1)
    assert source.calls == []
    assert runner.calls == []
    assert science.selectors == []


@pytest.mark.parametrize("change", ["sequence", "queue", "pending_sequence", "mutation_budget"])
@pytest.mark.parametrize("boundary", ["model", "output"])
def test_plain_detects_input_change_after_preparation(science, change, boundary):
    mutator, runner = plain()
    features = mutator.prepare_mutation_input(global_config.protomers, science.scores, {})
    output = None if boundary == "model" else mutator.compute_mutation(features)
    segment = global_config.segments[science.proto.components[0]]
    if change == "sequence":
        segment.sequence = "VAAA"
    elif change == "queue":
        segment.add_mutations((0, "A", "V", 0.0, 0.0))
    elif change == "pending_sequence":
        segment.length_bounds = (4, 4)
        segment.stage_sequence("VAAA")
    else:
        global_config.set_variable("mutation_num", 3)
    before = copy.deepcopy((segment.sequence, segment.mutations, segment.pending_sequence))
    with pytest.raises(ValueError, match="changed|queue|pending|budget"):
        if boundary == "model":
            mutator.compute_mutation(features)
        else:
            mutator.prepare_mutation_output(output, global_config.protomers, science.scores, {})
    assert len(runner.calls) == (0 if boundary == "model" else 1)
    assert (segment.sequence, segment.mutations, segment.pending_sequence) == before


@pytest.mark.parametrize("failure", ["raise", "truncate", "wrong_site"])
def test_plain_enqueue_is_atomic_and_delivers_exact_genotype(science, failure, monkeypatch):
    mutator, runner = plain("VALA")
    original = science.manager.add_mutations

    def broken(records, count):
        original(records[:1], 1)
        if failure == "raise":
            raise OSError("partial write")
        if failure == "wrong_site":
            name = science.proto.components[0]
            original([(name, (1, "A", "L", 0.0, 0.0))], 1)

    monkeypatch.setattr(science.manager, "add_mutations", broken)
    segment = global_config.segments[science.proto.components[0]]
    before = copy.deepcopy(segment.mutations)
    with pytest.raises((ValueError, OSError)):
        mutator.mutate(global_config.protomers, science.scores, {})
    assert len(runner.calls) == 1
    assert segment.mutations == before
    assert science.proto.mutated_sequence == "AAAA"
    assert mutator.last_mutation_telemetry["oligos"] == {}


@pytest.mark.parametrize("downstream", [1, 2])
def test_reference_cap_survives_downstream_staged_edits(science, downstream):
    mutator, runner = plain(reference_sequence="AAAA", max_total_mutations=1)
    source = QueueSource()
    tail = QueueSource(3, "G")
    runtime = {"mutator_stack_pre_update": True}
    try:
        with pytest.raises(ValueError, match="original.parent|reference|max_total"):
            run.execute_mutation_step([mutator, source, tail][:downstream + 1], science.scores, runtime, 1)
        assert len(runner.calls) == 1
        assert len(source.calls) == 1
        assert tail.calls == []
    finally:
        run._finalize_mutator_stack_pre_update(runtime, False)
    assert science.proto.sequence == "AAAA"


@pytest.mark.parametrize("order", ["first", "last"])
@pytest.mark.parametrize("preupdate", [False, True])
def test_real_rfd4_remains_exclusive_before_any_model(science, order, preupdate, monkeypatch):
    from astrolabe.mutators import rfd4_backend
    calls = []
    monkeypatch.setattr(rfd4_backend, "RFD4Backend",
                        lambda **kwargs: SimpleNamespace(generate=lambda request: calls.append(request)))
    rfd = RFD4Mutator(assembly="AB", binder_chains=["A"], target_chains=["B"],
                      python_bin="unused", source_dir="unused", model_dir="unused", cache_dir="unused")
    source = QueueSource()
    stack = [rfd, source] if order == "first" else [source, rfd]
    with pytest.raises(ValueError, match="cannot run in a mutation stack"):
        run.execute_mutation_step(stack, science.scores, {"mutator_stack_pre_update": preupdate}, 1)
    assert source.calls == []
    assert calls == []


def structure(path, sequences):
    from Bio.PDB import Atom, Chain, Model, PDBIO, Residue, Structure
    from Bio.SeqUtils import seq3

    model = Model.Model(0)
    root = Structure.Structure("source")
    root.add(model)
    for chain_index, (chain_id, sequence) in enumerate(sequences.items()):
        chain = Chain.Chain(chain_id)
        model.add(chain)
        for position, aa in enumerate(sequence, 1):
            residue = Residue.Residue((" ", position, " "), seq3(aa).upper(), " ")
            chain.add(residue)
            for atom_index, atom in enumerate(("N", "CA", "C", "O")):
                residue.add(Atom.Atom(atom, np.array([position * 4.0, chain_index * 8.0, atom_index * 0.5]),
                                     0.0, 1.0, " ", f"{atom:>4}", position * 4 + atom_index,
                                     element=atom[0]))
    writer = PDBIO()
    writer.set_structure(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer.save(str(path))
    return path


def vdm_case(science, monkeypatch, unchanged=False):
    global_config.segments.clear()
    global_config.update_const("segment_manager", SegmentManager())
    science.manager = global_config.segment_manager
    binder = Protomer("A", "A +K AA" if unchanged else "AAAA", "p")
    target = Protomer("B", "+GG", "p")
    global_config.protomers.update(A=binder, B=target)
    global_config.mutable_protomers.update(A=binder, B=target)
    science.proto = binder
    global_config.set_variable("mutation_num", 4)
    path = structure(science.root / "p10_shard_134_rep33_1" / "parent.pdb",
                     {"A": binder.sequence, "B": target.sequence})
    science.scores = StandardScores(names=["AB"], plddt={}, complex_paths={"AB": path})
    producer = vdm.VdmPairMutator(library_path=science.root / "injected-library",
                                  site_1={"position": 1, "residue_type": "H"},
                                  site_2={"position": 2, "residue_type": "K",
                                          "sequence": "fixed" if unchanged else "mutable"})
    producer.preview_dir = science.root / "previews"
    producer.mutation_weight = 0.25 if unchanged else 0.5

    def proposal(**kwargs):
        current = kwargs["binder_sequence"]
        sites = []
        for index, (aa, spec) in enumerate(zip("HK", kwargs["sites"])):
            policy = spec["sequence"]
            sites.append(dict(site_index=index, chain="A", position_zero_based=index,
                              position_one_based=index + 1, residue_id=[" ", index + 1, " "],
                              original_residue_type=current[index], residue_type=aa,
                              library_role="his" if index == 0 else "partner", sequence=policy,
                              sidechain_policy=spec["sidechain"]))
        edits = [dict(position_zero_based=p, position_one_based=p + 1, **{"from": a, "to": b})
                 for p, (a, b) in enumerate(zip(current, "HKAA")) if a != b]
        metadata = dict(structure_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        binder_chain="A", original_binder_sequence=current,
                        effective_mutable_positions=kwargs["mutable_positions"],
                        target_sequences_before={"B": "GG"}, target_sequences_after={"B": "GG"},
                        sites=sites, edits=edits, library_roles=["his", "partner"],
                        source={"his": {"resname": "HIS"}, "partner": {"resname": "LYS"}},
                        placed_sidechains=[dict(site, coordinates={}) for site in sites])
        return dict(status="proposed", designed_sequence="HKAA", metadata=metadata)

    monkeypatch.setattr(vdm, "_load_proposer", lambda: proposal)
    runner = SelectedRunner("HKLA")
    consumer = VdmProtonMutator(sequence_model_runner=runner, microenvironment_mutations=1)
    consumer.mutation_weight = 0.75 if unchanged else 0.5
    return producer, consumer, runner


@pytest.mark.parametrize("corruption", ["partial", "unrelated", "pending_sequence"])
def test_vdm_real_handoff_rejects_dirty_queue_before_model(science, monkeypatch, corruption):
    producer, consumer, runner = vdm_case(science, monkeypatch)
    runtime = {}
    producer.mutate(global_config.mutable_protomers, science.scores, runtime)
    segment = global_config.segments[science.proto.components[0]]
    if corruption == "partial":
        segment.mutations.pop()
    elif corruption == "unrelated":
        segment.add_mutations((3, "A", "V", 0.0, 0.0))
    else:
        segment.clear_mutations()
        segment.length_bounds = (4, 4)
        segment.stage_sequence("HKAA")
    before = copy.deepcopy((segment.mutations, segment.pending_sequence))
    with pytest.raises(ValueError, match="pair|queue|pending"):
        consumer.mutate(global_config.mutable_protomers, science.scores, runtime)
    assert runner.calls == []
    assert (segment.mutations, segment.pending_sequence) == before


@pytest.mark.parametrize("failure", ["raise", "truncate"])
def test_vdm_consumer_atomic_rollback_retains_complete_producer_queue(science, monkeypatch, failure):
    producer, consumer, runner = vdm_case(science, monkeypatch)
    consumer.microenvironment_mutations = 2
    runner.sequence = "HKLV"
    runtime = {}
    producer.mutate(global_config.mutable_protomers, science.scores, runtime)
    before = {id(s): copy.deepcopy(s.mutations) for s in science.manager.unique_segments.values()}
    original = science.manager.add_mutations

    def broken(records, count):
        original(records[:1], 1)
        if failure == "raise":
            raise OSError("partial consumer write")

    monkeypatch.setattr(science.manager, "add_mutations", broken)
    with pytest.raises((ValueError, OSError)):
        consumer.mutate(global_config.mutable_protomers, science.scores, runtime)
    assert {id(s): s.mutations for s in science.manager.unique_segments.values()} == before
    assert science.proto.mutated_sequence == "HKAA"
    assert "network_pair_roles" not in runtime


@pytest.fixture
def source_science(science):
    target = Protomer("B", "+GG", "p")
    global_config.protomers["B"] = target
    global_config.mutable_protomers["B"] = target
    path = structure(science.root / "source.pdb", {"A": "AAAA", "B": "GG"})
    science.scores = StandardScores(names=["AB"], plddt={}, complex_paths={"AB": path})
    return science


def test_preupdate_freezes_source_before_exposing_working_sequence(source_science):
    science = source_science
    mutator, runner = plain("VALA")
    runtime = {"mutator_stack_pre_update": True}
    try:
        run.execute_mutation_step([QueueSource(), mutator], science.scores, runtime, 1)
        features = runner.calls[0]
        assert features["structure_chain_sequences"] == {"A": "AAAA", "B": "GG"}
        assert features["chain_sequences"] == {"A": "VAAA", "B": "GG"}
        assert features["binder_sequence"] == "VAAA"
        assert features["criteria"]["seed_source"] == "inverse"
    finally:
        run._finalize_mutator_stack_pre_update(runtime, False)
    assert science.proto.sequence == "AAAA"


@pytest.mark.parametrize("mode", ["native", "network_only", "gibbs", "mpnn_sample", "network_proposal"])
def test_preupdate_rejects_methods_without_external_seed_support(source_science, monkeypatch, mode):
    from astrolabe.mutators import proton_network_geometry
    science = source_science
    geometry_calls = []
    monkeypatch.setattr(proton_network_geometry, "build_network_pair_preferences",
                        lambda *args, **kwargs: (geometry_calls.append(args) or [], {}))
    kwargs = {"network_only": True} if mode == "network_only" else {}
    if mode == "network_proposal":
        kwargs.update(network_proposal={"enabled": True}, criteria={
            "method": "greedy_energy_block", "infill_scope": "chain", "center_count": 0,
            "network_pair_bias": 1.0})
    runner = SelectedRunner("VALA")
    criteria = kwargs.pop("criteria", {"method": "greedy_energy_block", "infill_scope": "chain", "center_count": 0})
    if mode == "native":
        criteria["seed_source"] = "native"
    elif mode in proton.WHOLE_CHAIN_METHODS:
        criteria = {"method": mode}
        global_config.set_variable("mutation_num", 4)
    mutator = proton.ProtonPottsMPNNMutator(sequence_model_runner=runner, criteria=criteria, **kwargs)
    before = copy.deepcopy(mutator.criteria)
    runtime = {"mutator_stack_pre_update": True}
    try:
        with pytest.raises(ValueError, match="source|structure|external seed"):
            run.execute_mutation_step([QueueSource(), mutator], science.scores, runtime, 1)
        assert runner.calls == []
        assert geometry_calls == []
        assert mutator.criteria == before
    finally:
        run._finalize_mutator_stack_pre_update(runtime, False)


@pytest.mark.parametrize("protection,source,position", [
    ("protect_gly_pro", "GAAA", 0),
    ("protect_gly_pro", "APAA", 1),
    ("preserve_disulfides", "CAAA", 0),
])
@pytest.mark.parametrize("touch_protected", [False, True])
def test_source_protection_mask_cannot_be_bypassed_by_staged_seed(
    science, monkeypatch, protection, source, position, touch_protected,
):
    from astrolabe.losses import ph_sensitive
    segment = global_config.segments[science.proto.components[0]]
    segment.sequence = source
    path = structure(science.scores.complex_paths["A"], {"A": source})
    pose_calls = []

    class Pose:
        def total_residue(self):
            return len(source)

        def pdb_info(self):
            return SimpleNamespace(chain=lambda index: "A")

        def residue(self, index):
            return SimpleNamespace(name1=lambda: source[index - 1],
                                   type=lambda: SimpleNamespace(is_disulfide_bonded=lambda: source[index - 1] == "C"))

    def load_pose(source_path):
        pose_calls.append(str(source_path))
        return Pose()

    monkeypatch.setattr(ph_sensitive, "_load_pose", load_pose)
    site = position if touch_protected else 3
    current = source[:site] + "V" + source[site + 1:]
    mutator, runner = plain(current, **{protection: True})
    runtime = {"mutator_stack_pre_update": True}
    try:
        if touch_protected:
            with pytest.raises(ValueError, match="protected"):
                run.execute_mutation_step([QueueSource(site), mutator], science.scores, runtime, 1)
            assert runner.calls == []
        else:
            run.execute_mutation_step([QueueSource(site), mutator], science.scores, runtime, 1)
            assert runner.calls[0]["fixed_positions"] == [position]
            assert runner.calls[0]["structure_chain_sequences"] == {"A": source}
            assert runner.calls[0]["binder_sequence"] == current
        assert pose_calls == [str(path)]
    finally:
        run._finalize_mutator_stack_pre_update(runtime, False)


@pytest.fixture
def native_source_runner(monkeypatch, tmp_path):
    pytest.importorskip("atomworks", reason="requires the isolated Proton parser environment")
    from astrolabe.mutators.wrappers import proton_pottsmpnn_daemon as daemon
    import sys

    root = Path(__file__).resolve().parents[1] / "vendor" / "proton_pottsmpnn" / "foundry"
    monkeypatch.syspath_prepend(str(root / "src"))
    monkeypatch.syspath_prepend(str(root / "models" / "mpnn" / "src"))
    from mpnn.inference_engines.potts_mpnn_ph import PHDesignCriteria
    assert Path(sys.modules[PHDesignCriteria.__module__].__file__).resolve().is_relative_to(root.resolve())

    class Runner(SelectedRunner):
        def __init__(self, sequence):
            super().__init__(sequence)
            self.engine_calls = []

        def run_ph_redesign(self, **kwargs):
            self.engine_calls.append(kwargs)
            selected = SelectedRunner.design_sequences(self, **{})["selected"]
            self.calls.pop()
            return [SimpleNamespace(canonical_sequence=selected["canonical_sequence"],
                                    extended_tokens=selected["extended_tokens"],
                                    energy_trajectory=None, to_metadata=lambda: {})]

        def design_sequences(self, **features):
            self.calls.append(copy.deepcopy(features))
            return daemon._infer((self, PHDesignCriteria), {"id": f"source-{len(self.calls)}", **features}, tmp_path)

    return Runner


@pytest.mark.parametrize("violation", ["no_source", "wrong_source", "target", "length", "native", "gibbs", "mpnn_sample"])
def test_real_daemon_rejects_unsupported_source_seed_handoffs(
    source_science, native_source_runner, violation,
):
    science = source_science
    mutator, _ = plain()
    features = mutator.prepare_mutation_input(global_config.protomers, science.scores, {})["AB"]
    features.update(binder_sequence="VAAA", chain_sequences={"A": "VAAA", "B": "GG"},
                    structure_chain_sequences={"A": "AAAA", "B": "GG"})
    if violation == "no_source":
        features.pop("structure_chain_sequences")
    elif violation == "wrong_source":
        features["structure_chain_sequences"]["A"] = "LAAA"
    elif violation == "target":
        features["chain_sequences"]["B"] = "VG"
    elif violation == "length":
        features["binder_sequence"] = features["chain_sequences"]["A"] = "VAA"
    elif violation == "native":
        features["criteria"]["seed_source"] = "native"
    else:
        features["criteria"]["method"] = violation
    runner = native_source_runner("VALA")
    with pytest.raises(ValueError, match="source|structure|target|length|external seed"):
        runner.design_sequences(**features)
    assert runner.engine_calls == []


def test_explicit_source_cannot_authorize_a_target_seed_change(source_science):
    science = source_science
    target = global_config.protomers["B"]
    global_config.segments[target.components[0]].sequence = "VG"
    mutator, runner = plain()
    runtime = {"mutator_stack_pre_update": True,
               "mutator_stack_source_sequences": {"A": "AAAA", "B": "GG"}}
    with pytest.raises(ValueError, match="target"):
        mutator.mutate(global_config.protomers, science.scores, runtime)
    assert runner.calls == []


def test_vdm_preview_does_not_inherit_accepted_source_sequences(science, monkeypatch):
    producer, consumer, runner = vdm_case(science, monkeypatch)
    runtime = {}
    producer.mutate(global_config.mutable_protomers, science.scores, runtime)
    runtime.update(mutator_stack_pre_update=True,
                   mutator_stack_source_sequences={"A": "AAAA", "B": "GG"})
    consumer.mutate(global_config.mutable_protomers, science.scores, runtime)
    assert runner.calls[0]["structure_chain_sequences"] == {"A": "HKAA", "B": "GG"}
    assert runner.calls[0]["chain_sequences"] == {"A": "HKAA", "B": "GG"}
    assert science.proto.mutated_sequence == "HKLA"
    assert runtime["network_pair_roles"] == {"A": {0: "H", 1: "K"}}
