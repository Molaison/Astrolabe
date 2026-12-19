from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.generated_structure import (
    GENERATED_STRUCTURE_CODEC,
    materialize_generated_structure,
    read_generated_structures,
)
from astrolabe.design.legacy import LegacyContext
from astrolabe.design.native_mutation import make_mutator_operation
from astrolabe.design.native_scores import snapshot_scores
from astrolabe.design.native_support import NativeBindings
from astrolabe.design.operations import INVOKE
from astrolabe.design.runtime import ContractConflict, Runtime
from astrolabe.design.store import DataStore, JSONCodec
from astrolabe.design.types import (
    Artifact,
    Evidence,
    EvidenceUse,
    History,
    ProposeRequest,
    Requirement,
    Sample,
    SamplingPolicy,
    key_for,
    manifest,
)
from astrolabe.evaluators.scores import ScoreArtifacts, Scores
from astrolabe.core.generation import NativeGenerator
from astrolabe.mutators.rfd4 import RFD4Mutator, structure_sequences
from astrolabe.mutators.rfd4_types import (
    AtomRef,
    ChainSpec,
    ConditionPlan,
    CovalentLink,
    GeneratedStructure,
    GenerationRequest,
    GenerationResult,
    ResidueRef,
)


def _structure(path, sequences, *, shift=0.0):
    from Bio.PDB import Atom, Chain, MMCIFIO, Model, Residue, Structure
    from Bio.SeqUtils import seq3

    structure = Structure.Structure("test")
    model = Model.Model(0)
    structure.add(model)
    for chain_index, (chain_id, sequence) in enumerate(sequences.items()):
        chain = Chain.Chain(chain_id)
        model.add(chain)
        for position, token in enumerate(sequence, 1):
            residue = Residue.Residue((" ", position, " "), seq3(token).upper(), " ")
            chain.add(residue)
            residue.add(Atom.Atom("CA", np.asarray([position * 3.8, chain_index * 6.0, shift]),
                                  0.0, 1.0, " ", " CA ", position, element="C"))
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(str(path))
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import astrolabe.mutators.rfd4_backend as backend_module

    global_config.reset()
    global_config.design_state.segment_manager = SegmentManager()
    global_config.mutation_policy.excluded_amino_acids = ["W"]
    global_config.current_run_state.mutation_num = 2
    a = Protomer("A", "ACDE", "p")
    b = Protomer("B", "+GG", "p")
    global_config.design_state.protomers.update(A=a, B=b)
    global_config.design_state.mutable_protomers.update(A=a)
    source = _structure(tmp_path / "accepted.cif", {"A": "ACDE", "B": "GG"})
    weights = tmp_path / "weights"
    weights.write_bytes(b"weights-v1")
    software = tmp_path / "backend.py"
    software.write_bytes(b"backend-v1")
    plans = []
    feedback_calls = []
    feedback_module = ModuleType("astrolabe.mutators.rfd4_feedback")

    def analyze_interface(*args, **kwargs):
        feedback_calls.append((args, kwargs))
        return "measured-feedback"

    def plan_conditions(chains, eligible, budget, **kwargs):
        plans.append((chains, eligible, budget, kwargs))
        sites = sorted(eligible, key=lambda site: -(kwargs.get("site_scores") or {}).get(site, 0))
        released = tuple(sites[:budget])
        fixed = tuple(ResidueRef(chain.chain, position)
                      for chain in chains if chain.chain == "B"
                      for position in range(1, len(chain.sequence) + 1))
        return ConditionPlan(released, fixed, excluded_amino_acids=kwargs["excluded_amino_acids"])

    feedback_module.analyze_interface = analyze_interface
    feedback_module.plan_conditions = plan_conditions
    monkeypatch.setitem(sys.modules, feedback_module.__name__, feedback_module)

    class FakeBackend(NativeGenerator[GenerationRequest, GeneratedStructure]):
        generation_backend = "rfd4"
        generation_request_type = GenerationRequest

        def __init__(self, **kwargs):
            self.calls = []
            self.override = None
            self.shift = 0.0

        cache_session = "test-rfd4-session"

        def execution_settings(self):
            return self.fingerprint()

        def fingerprint(self):
            return {"weights": hashlib.sha256(weights.read_bytes()).hexdigest(),
                    "software": hashlib.sha256(software.read_bytes()).hexdigest()}

        def _generate_native(self, request: GenerationRequest) -> GeneratedStructure:
            self.calls.append(request)
            sequences = {chain.chain: list(chain.sequence) for chain in request.chains}
            for site in request.plan.mutable_sites:
                original = sequences[site.chain][site.position - 1]
                sequences[site.chain][site.position - 1] = "T" if original != "T" else "A"
            sequences = {chain: "".join(sequence) for chain, sequence in sequences.items()}
            sequences.update(self.override or {})
            root = tmp_path / f"cache-{len(self.calls)}"
            root.mkdir()
            output = _structure(root / "generated.cif", sequences, shift=self.shift)
            annotated = root / "annotated.cif"
            annotated.write_bytes(Path(request.structure_path).read_bytes())
            metadata = root / "manifest.json"
            metadata.write_text(json.dumps({"request": asdict(request), "fingerprint": self.fingerprint()}))
            return GeneratedStructure(str(output), str(annotated), str(metadata), tuple(sequences.items()),
                                      key_for(asdict(request)).digest,
                                      hashlib.sha256(output.read_bytes()).hexdigest(), False)

        def shutdown(self):
            pass

    monkeypatch.setattr(backend_module, "RFD4Backend", FakeBackend)
    mutator = RFD4Mutator(assembly="AB", binder_chains=["A"], target_chains=["B"],
                          python_bin="unused", source_dir="unused", model_dir="unused", cache_dir="unused")
    mutator.alias = "rfd4"
    scores = Scores(names=["AB"], artifacts=ScoreArtifacts(structures={"AB": source}))
    yield SimpleNamespace(mutator=mutator, scores=scores, source=source, plans=plans,
                          feedback_calls=feedback_calls, weights=weights, software=software, root=tmp_path)
    global_config.reset()




@pytest.mark.parametrize("empty_selector", [False, True])
def test_rfd4_zero_budget_or_empty_selector_never_generates(setup, monkeypatch, empty_selector):
    if empty_selector:
        import astrolabe.mutators.rfd4 as module

        def exclude(*args, **kwargs):
            assert kwargs["fallback_to_all_mutable_if_selector_empty"] is False
            return {"A": list(range(4))}

        monkeypatch.setattr(module, "prepare_exclude_sites", exclude)
    else:
        global_config.current_run_state.mutation_num = 0
    assert setup.mutator.mutate(global_config.design_state.mutable_protomers, setup.scores, {}) is None
    assert not setup.mutator.backend.calls
    assert not setup.plans


@pytest.mark.parametrize("violation", ["source", "pending", "preupdate", "shared", "ptm", "bias", "probability"])
def test_rfd4_rejects_unrepresentable_sources_before_inference(setup, violation):
    config = {}
    if violation == "source":
        _structure(setup.source, {"A": "AAAA", "B": "GG"})
    elif violation == "pending":
        global_config.design_state.segments["A_1"].mutations = [(0, "A", "T", 0.0, 0.0)]
    elif violation == "preupdate":
        config["mutator_stack_pre_update"] = True
    elif violation == "shared":
        global_config.design_state.protomers["C"] = Protomer("C", "A_1", "p")
    elif violation == "ptm":
        global_config.design_state.protomers["A"]._ptm_dict = {0: "MSE"}
    elif violation == "bias":
        config["aa_bias"] = {"T": 1.0}
    else:
        config["transition_consistency_gate_context"] = object()
    with pytest.raises(ValueError):
        setup.mutator.mutate(global_config.design_state.mutable_protomers, setup.scores, config)
    assert not setup.mutator.backend.calls


@pytest.mark.parametrize("override", [{"A": "TTTT"}, {"B": "AG"}, {"A": "T"}, {"A": "WWDE"}])
def test_rfd4_rejects_changed_fixed_targets_or_nonreleased_sequences(setup, override):
    setup.mutator.backend.override = override
    with pytest.raises(ValueError):
        setup.mutator.mutate(global_config.design_state.mutable_protomers, setup.scores, {})
    assert not any(segment.mutations for segment in global_config.design_state.segments.values())


def test_generated_structure_runner_uses_durable_current_conformer_and_clears_noop(setup, monkeypatch):
    import run
    from astrolabe.evaluators.generated_structure import GeneratedStructureEvaluator
    from astrolabe.utils.base import construct_standard_input

    global_config.runtime_resources.out_dir = setup.root / "results"
    evaluator = GeneratedStructureEvaluator(initial_structures={"AB": setup.source})
    runtime = {}
    args = SimpleNamespace(seed=17, skip_complex_poses=True, per_residue_scores=None)
    monkeypatch.setattr(run, "_post_eval_hook_config", lambda *_: pytest.fail("must not repack generated coordinates"))
    paths, digests = [], []
    for step in (1, 2):
        global_config.design_state.segment_manager.clear_mutations()
        setup.mutator.backend.shift = float(step)
        run.execute_mutation_step([setup.mutator], setup.scores, runtime, step)
        record = runtime["generated_structure_records"]["AB"]
        assert record["step"] == step
        assert Path(record["index_path"]).is_relative_to(setup.root / "results" / "generated_structures")
        shutil.rmtree(setup.root / f"cache-{step}")
        # The real mutation -> evaluation work-item route retains the handoff.
        scores = run.perform_evaluation(args, evaluator, runtime, step, ["AB"])
        paths.append(scores.complex_paths["AB"])
        digests.append(hashlib.sha256(paths[-1].read_bytes()).hexdigest())
        assert structure_sequences(paths[-1]) == {"A": "TTDE", "B": "GG"}
        assert scores.plddt is None and scores.iptm is None
    assert paths[0] != paths[1] and digests[0] != digests[1]
    assert paths[0].exists()
    # Even a sequence-matching old record must not be accepted as a new step.
    with pytest.raises(ValueError, match="Stale"):
        evaluator.evaluate(construct_standard_input(["AB"], 17), {**runtime, "step": 3})
    global_config.design_state.segment_manager.clear_mutations()
    global_config.current_run_state.mutation_num = 0
    run.execute_mutation_step([setup.mutator], setup.scores, runtime, 3)
    assert runtime["generated_structure_records"] == {}
    with pytest.raises(ValueError, match="Missing current-step"):
        evaluator.evaluate(construct_standard_input(["AB"], 17), runtime)


@pytest.mark.parametrize("corruption", ["assembly", "attempt", "request_digest", "structure_digest", "sequences", "bytes", "coordinate_sequence", "missing"])
def test_generated_structure_rejects_invalid_current_handoff(setup, corruption):
    import run
    from astrolabe.evaluators.generated_structure import GeneratedStructureEvaluator
    from astrolabe.utils.base import construct_standard_input

    global_config.runtime_resources.out_dir = setup.root / "results"
    runtime = {}
    run.execute_mutation_step([setup.mutator], setup.scores, runtime, 1)
    record = runtime["generated_structure_records"]["AB"]
    index_path = Path(record["index_path"])
    index = json.loads(index_path.read_text())
    path = index_path.parent / "rfd4.generated.cif"
    if corruption == "bytes":
        path.write_bytes(path.read_bytes() + b"\n")
    elif corruption == "coordinate_sequence":
        _structure(path, {"A": "AAAA", "B": "GG"})
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        record["structure_digest"] = index["structure_digest"] = digest
        index["files"][path.name] = {"sha256": digest, "size": path.stat().st_size}
    elif corruption == "missing":
        path.unlink()
    elif corruption == "sequences":
        index["sequences"] = [["A", "AAAA"], ["B", "GG"]]
    else:
        index[corruption] = "wrong"
    index_path.write_text(json.dumps(index))
    evaluator = GeneratedStructureEvaluator(initial_structures={"AB": setup.source})
    with pytest.raises((ValueError, FileNotFoundError)):
        evaluator.evaluate(construct_standard_input(["AB"], 17), runtime)


def test_generated_structure_recovery_rejected_before_builder(setup, monkeypatch):
    import run

    # Rejection must precede model setup and any portable recovery construction.
    monkeypatch.setattr(run, "_shutdown_pipeline_resources", lambda: None)
    config = OmegaConf.create({"recovery": {"mode": "resume"}, "evaluator": {"evaluator_terms": {
        "generated": {"_type": "generated_structure", "initial_structures": {"AB": str(setup.source)}},
    }}})
    with pytest.raises(ValueError, match="generated_structure evaluator does not support recovery"):
        run._run_pipeline(config)


def _native(setup, data):
    context = LegacyContext()
    translation = context.capture_candidate(assemblies=("AB",), data=data)
    bindings = NativeBindings(context, translation, data, setup.root / "work")
    sample = Sample(key_for("protocol"), "0", 17, "0")
    sampling = SamplingPolicy(key_for("sampling"), data.put({}, JSONCodec()))
    content = snapshot_scores(setup.scores, data)
    inputs = manifest(())
    artifact = Artifact(key_for("scores"), translation.candidate.identity, translation.system.occurrences,
                        sample, content, (), inputs)
    evidence = Evidence(key_for("evidence"), translation.candidate.identity, (artifact,), (), inputs)
    request = ProposeRequest(translation.system, (translation.candidate,), translation.candidate,
                             (EvidenceUse(evidence, "current", translation.candidate.identity),),
                             (), None, sampling, sample)
    operation = make_mutator_operation(
        "joint", lambda: setup.mutator, bindings, sampling_policy=sampling,
        version="test-rfd4", model_identity=key_for("rfd4-model"), prepare_native=True,
    )
    ready = operation.initialization.invoke(operation.initialization.prepare(operation.initialization_request))
    operation.initialization.on_result(ready)
    return operation, request, translation


def test_rfd4_native_artifact_retains_structure_and_full_blob_closure_after_restart(setup):
    data = DataStore(setup.root / "data")
    operation, request, translation = _native(setup, data)
    runtime_root = setup.root / "runtime"
    requirements = (Requirement("joint", INVOKE, "required"),)
    with Runtime((operation,), root=runtime_root, data=data) as runtime:
        runtime.preflight(requirements)
        with runtime.bind("trial", History(key_for(()), ())):
            proposals = runtime.call("propose", operation, request)
    proposal = proposals.items[0]
    assert proposal.candidate != request.working
    assert len(proposal.artifacts) == 1
    assert proposal.artifacts[0].content.codec == GENERATED_STRUCTURE_CODEC.identity
    record, = read_generated_structures(proposal, data)
    assert record.validation == "generated_unrefolded"
    assert record.sample == request.sample
    assert len(proposal.artifacts[0].occurrences) == 2
    for root in setup.root.glob("cache-*"):
        shutil.rmtree(root)
    reopened = DataStore(setup.root / "data")
    cold_operation, cold_request, _ = _native(setup, reopened)
    with Runtime((cold_operation,), root=runtime_root, data=reopened) as runtime:
        runtime.preflight(requirements)
        with runtime.bind("trial", History(key_for(()), ())):
            restored = runtime.call("propose", cold_operation, cold_request).items[0]
    assert len(setup.mutator.backend.calls) == 1
    assert read_generated_structures(restored, reopened) == (record,)
    files = materialize_generated_structure(restored, reopened, setup.root / "inspection")
    assert len(files) == 4
    assert structure_sequences(files[0]) == {"A": "TTDE", "B": "GG"}
    assert json.loads(files[-1].read_text())["validation"] == "generated_unrefolded"
    with pytest.raises(ValueError, match="ownership"):
        read_generated_structures(replace(restored, base=key_for("wrong-base")), reopened)


@pytest.mark.parametrize("asset", ["weights", "software"])
def test_rfd4_outer_runtime_rejects_asset_changes_before_serving_a_cached_proposal(setup, asset):
    data = DataStore(setup.root / "data")
    operation, request, _ = _native(setup, data)
    with Runtime((operation,), root=setup.root / "runtime", data=data) as runtime:
        runtime.preflight((Requirement("joint", INVOKE, "required"),))
        with runtime.bind("trial", History(key_for(()), ())):
            first = runtime.call("propose", operation, request)
            assert runtime.call("propose", operation, request) == first
            assert len(setup.mutator.backend.calls) == 1
            operation.bindings = replace(operation.bindings, work_root=setup.root / "relocated-work")
            assert runtime.call("propose", operation, request) == first
            assert len(setup.mutator.backend.calls) == 1
            getattr(setup, asset).write_bytes(b"changed-in-place")
            with pytest.raises(ContractConflict):
                runtime.call("propose", operation, request)
            assert len(setup.mutator.backend.calls) == 1


_MINIMAL_ZBV_CCD = """\
data_ZBV
#
_chem_comp.id ZBV
_chem_comp.name ZBV
_chem_comp.type NON-POLYMER
_chem_comp.formula "C2 H1"
_chem_comp.formula_weight 25.03
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
ZBV CAB C 0 N 0.0 0.0 0.0
ZBV CBB C 0 N 1.5 0.0 0.0
ZBV HLNK H 0 Y -1.0 0.0 0.0
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
ZBV CAB CBB SING N N
ZBV CAB HLNK SING N N
#
"""


def _write_covalent_cif(
    path: Path,
    *,
    conn_type: str = "covale",
    value_order: str = "?",
    ptnr1_label_seq: str = "2",
    ptnr1_auth_seq: str | None = "2",
    ptnr2_label_seq: str = ".",
    ptnr2_auth_seq: str | None = "1",
    ptnr1_transformation_id: str | None = None,
    ptnr2_transformation_id: str | None = None,
    atom_cys_label_seq: str = "2",
    atom_zbv_label_seq: str = ".",
    atom_zbv_auth_seq: str = "1",
    include_chem_comp_bond: bool = False,
    zbv_bond_order: str = "SING",
    include_zbv_cbb: bool = True,
    include_leaving_h: bool = False,
):
    conn_lines = [
        f"_struct_conn.id covale1",
        f"_struct_conn.conn_type_id {conn_type}",
        f"_struct_conn.pdbx_value_order {value_order}",
        "_struct_conn.ptnr1_label_asym_id A",
        f"_struct_conn.ptnr1_label_seq_id {ptnr1_label_seq}",
        "_struct_conn.ptnr1_label_comp_id CYS",
        "_struct_conn.ptnr1_label_atom_id SG",
        "_struct_conn.ptnr1_auth_asym_id A",
        "_struct_conn.ptnr1_symmetry 1_555",
        "_struct_conn.pdbx_ptnr1_PDB_ins_code ?",
        "_struct_conn.pdbx_ptnr1_label_alt_id ?",
        "_struct_conn.ptnr2_label_asym_id B",
        f"_struct_conn.ptnr2_label_seq_id {ptnr2_label_seq}",
        "_struct_conn.ptnr2_label_comp_id ZBV",
        "_struct_conn.ptnr2_label_atom_id CAB",
        "_struct_conn.ptnr2_auth_asym_id B",
        "_struct_conn.ptnr2_symmetry 1_555",
        "_struct_conn.pdbx_ptnr2_PDB_ins_code ?",
        "_struct_conn.pdbx_ptnr2_label_alt_id ?",
    ]
    if ptnr1_auth_seq is not None:
        conn_lines.append(f"_struct_conn.ptnr1_auth_seq_id {ptnr1_auth_seq}")
    if ptnr2_auth_seq is not None:
        conn_lines.append(f"_struct_conn.ptnr2_auth_seq_id {ptnr2_auth_seq}")
    if ptnr1_transformation_id is not None:
        conn_lines.append(f"_struct_conn.ptnr1_transformation_id {ptnr1_transformation_id}")
    if ptnr2_transformation_id is not None:
        conn_lines.append(f"_struct_conn.ptnr2_transformation_id {ptnr2_transformation_id}")

    bond_section = ""
    if include_chem_comp_bond:
        bond_section = (
            "#\n"
            "loop_\n"
            "_chem_comp_bond.comp_id\n"
            "_chem_comp_bond.atom_id_1\n"
            "_chem_comp_bond.atom_id_2\n"
            "_chem_comp_bond.value_order\n"
            "_chem_comp_bond.pdbx_aromatic_flag\n"
            "_chem_comp_bond.pdbx_stereo_config\n"
            f"ZBV CAB CBB {zbv_bond_order} N N\n"
        )

    atoms = [
        ("ATOM", 1, "N", "N", ".", "ALA", "A", 1, "1", "?", 0.0, 0.0, 0.0, "1", "A"),
        ("ATOM", 2, "C", "CA", ".", "ALA", "A", 1, "1", "?", 1.46, 0.0, 0.0, "1", "A"),
        ("ATOM", 3, "C", "C", ".", "ALA", "A", 1, "1", "?", 2.0, 1.4, 0.0, "1", "A"),
        ("ATOM", 4, "O", "O", ".", "ALA", "A", 1, "1", "?", 1.3, 2.4, 0.0, "1", "A"),
        ("ATOM", 5, "C", "CB", ".", "ALA", "A", 1, "1", "?", 2.0, -0.8, 1.2, "1", "A"),
        ("ATOM", 6, "N", "N", ".", "CYS", "A", 1, atom_cys_label_seq, "?", 3.3, 1.5, 0.0, "2", "A"),
        ("ATOM", 7, "C", "CA", ".", "CYS", "A", 1, atom_cys_label_seq, "?", 4.0, 2.8, 0.0, "2", "A"),
        ("ATOM", 8, "C", "C", ".", "CYS", "A", 1, atom_cys_label_seq, "?", 5.5, 2.7, 0.0, "2", "A"),
        ("ATOM", 9, "O", "O", ".", "CYS", "A", 1, atom_cys_label_seq, "?", 6.1, 1.6, 0.0, "2", "A"),
        ("ATOM", 10, "C", "CB", ".", "CYS", "A", 1, atom_cys_label_seq, "?", 3.5, 3.6, 1.2, "2", "A"),
        ("ATOM", 11, "S", "SG", ".", "CYS", "A", 1, atom_cys_label_seq, "?", 4.3, 5.2, 1.5, "2", "A"),
        ("HETATM", 12, "C", "CAB", ".", "ZBV", "B", 2, atom_zbv_label_seq, "?", 4.3, 6.8, 1.5, atom_zbv_auth_seq, "B"),
    ]
    if include_zbv_cbb:
        atoms.append(("HETATM", 13, "C", "CBB", ".", "ZBV", "B", 2, atom_zbv_label_seq, "?", 5.8, 6.8, 1.5, atom_zbv_auth_seq, "B"))
    if include_leaving_h:
        atoms.append(("HETATM", 14, "H", "HLNK", ".", "ZBV", "B", 2, atom_zbv_label_seq, "?", 3.3, 6.8, 1.5, atom_zbv_auth_seq, "B"))

    atom_lines = [
        f"{g} {i} {el} {an} {alt} {comp} {asym} {ent} {lseq} {ins} {x:.3f} {y:.3f} {z:.3f} 1.00 80.00 {aseq} {aasym} 1"
        for g, i, el, an, alt, comp, asym, ent, lseq, ins, x, y, z, aseq, aasym in atoms
    ]
    text = (
        "data_test\n#\n"
        + "\n".join(conn_lines)
        + "\n"
        + bond_section
        + "#\nloop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        + "\n".join(atom_lines)
        + "\n#\n"
    )
    path.write_text(text)
    return path


def _af3_conn_columns(**overrides):
    columns = {
        "conn_type_id": ["covale"],
        "pdbx_value_order": ["?"],
        "ptnr1_label_asym_id": ["A"],
        "ptnr1_label_seq_id": ["2"],
        "ptnr1_label_comp_id": ["CYS"],
        "ptnr1_label_atom_id": ["SG"],
        "ptnr1_auth_seq_id": ["2"],
        "ptnr1_symmetry": ["1_555"],
        "pdbx_ptnr1_PDB_ins_code": ["?"],
        "pdbx_ptnr1_label_alt_id": ["?"],
        "ptnr2_label_asym_id": ["B"],
        "ptnr2_label_seq_id": ["."],
        "ptnr2_label_comp_id": ["ZBV"],
        "ptnr2_label_atom_id": ["CAB"],
        "ptnr2_auth_seq_id": ["1"],
        "ptnr2_symmetry": ["1_555"],
        "pdbx_ptnr2_PDB_ins_code": ["?"],
        "pdbx_ptnr2_label_alt_id": ["?"],
    }
    for key, value in overrides.items():
        if value is None:
            columns.pop(key, None)
        else:
            columns[key] = value
    return columns


def test_covalent_link_verify_conn_accepts_af3_and_rf3_forms():
    link = CovalentLink(AtomRef("A", 2, "SG"), AtomRef("B", 1, "CAB"), _MINIMAL_ZBV_CCD)
    # AF3 form: unspecified order '?' and non-polymer label_seq_id '.' with auth_seq_id '1'.
    link.verify_conn(_af3_conn_columns())
    # AF3 form with '.' order and '?' ligand label_seq_id.
    link.verify_conn(_af3_conn_columns(pdbx_value_order=["."], ptnr2_label_seq_id=["?"]))
    # RF3 / native RFD4 form: explicit 'sing', numeric label_seq_id, identity transformation_id.
    strict_cols = _af3_conn_columns(
        pdbx_value_order=["SING"],
        ptnr2_label_seq_id=["1"],
        ptnr1_auth_seq_id=None,
        ptnr2_auth_seq_id=None,
        ptnr1_transformation_id=["1"],
        ptnr2_transformation_id=["1"],
    )
    link.verify_conn(strict_cols)
    link.verify_conn(strict_cols, strict_covalent_cif=True)
    # Swapped partners (ptnr1 = ligand, ptnr2 = protein).
    link.verify_conn({
        "conn_type_id": ["covale"],
        "pdbx_value_order": ["?"],
        "ptnr1_label_asym_id": ["B"],
        "ptnr1_label_seq_id": ["."],
        "ptnr1_label_comp_id": ["ZBV"],
        "ptnr1_label_atom_id": ["CAB"],
        "ptnr1_auth_seq_id": ["1"],
        "ptnr1_transformation_id": ["."],
        "ptnr2_label_asym_id": ["A"],
        "ptnr2_label_seq_id": ["2"],
        "ptnr2_label_comp_id": ["CYS"],
        "ptnr2_label_atom_id": ["SG"],
        "ptnr2_transformation_id": ["?"],
    })


@pytest.mark.parametrize("overrides", [
    {"pdbx_value_order": ["doub"]},
    {"pdbx_value_order": ["trip"]},
    {"pdbx_value_order": ["quad"]},
    {"pdbx_value_order": ["arom"]},
    {"pdbx_value_order": None},
    {"conn_type_id": ["disulf"]},
    {"conn_type_id": ["covale", "covale"], "pdbx_value_order": ["?", "?"]},
    {"ptnr2_auth_seq_id": ["2"]},
    {"ptnr2_auth_seq_id": None},
    {"ptnr2_auth_seq_id": ["."]},
    {"ptnr2_auth_seq_id": ["?"]},
    {"ptnr1_label_seq_id": ["."], "ptnr1_auth_seq_id": ["2"]},
    {"ptnr1_symmetry": ["2_555"]},
    {"ptnr1_transformation_id": ["2"]},
    {"ptnr2_transformation_id": ["2"]},
    {"pdbx_ptnr1_PDB_ins_code": ["A"]},
    {"pdbx_ptnr2_label_alt_id": ["A"]},
    {"ptnr1_label_atom_id": ["CB"]},
])
def test_covalent_link_verify_conn_rejects_invalid_orders_and_endpoints(overrides):
    link = CovalentLink(AtomRef("A", 2, "SG"), AtomRef("B", 1, "CAB"), _MINIMAL_ZBV_CCD)
    with pytest.raises(ValueError):
        link.verify_conn(_af3_conn_columns(**overrides))


@pytest.mark.parametrize("overrides", [
    {"pdbx_value_order": ["?"]},
    {"pdbx_value_order": ["."]},
    {"pdbx_value_order": ["sing"], "ptnr2_label_seq_id": ["."], "ptnr2_auth_seq_id": ["1"]},
    {"pdbx_value_order": ["sing"], "ptnr2_label_seq_id": ["?"], "ptnr2_auth_seq_id": ["1"]},
    {"pdbx_value_order": ["sing"], "ptnr2_label_seq_id": ["1"], "ptnr1_transformation_id": ["2"]},
    {"pdbx_value_order": ["sing"], "ptnr2_label_seq_id": ["1"], "ptnr2_transformation_id": ["2"]},
])
def test_covalent_link_verify_conn_strict_rejects_af3_fallbacks(overrides):
    link = CovalentLink(AtomRef("A", 2, "SG"), AtomRef("B", 1, "CAB"), _MINIMAL_ZBV_CCD)
    with pytest.raises(ValueError):
        link.verify_conn(_af3_conn_columns(**overrides), strict_covalent_cif=True)


def test_covalent_link_verify_conn_rejects_missing_struct_conn():
    link = CovalentLink(AtomRef("A", 2, "SG"), AtomRef("B", 1, "CAB"), _MINIMAL_ZBV_CCD)
    with pytest.raises(ValueError):
        link.verify_conn({})


def test_structure_sequences_covalent_af3_accepts_and_rejects(tmp_path):
    link = CovalentLink(AtomRef("A", 2, "SG"), AtomRef("B", 1, "CAB"), _MINIMAL_ZBV_CCD)
    chains = (ChainSpec("A", "A", "AC"), ChainSpec("B", "B", "ZBV", kind="ligand"))

    valid = _write_covalent_cif(tmp_path / "af3_valid.cif")
    assert structure_sequences(valid, chains, topology=link) == {"A": "AC", "B": "ZBV"}

    for name, kwargs in (
        ("doub", {"value_order": "doub"}),
        ("trip", {"value_order": "trip"}),
        ("wrong_auth", {"ptnr2_auth_seq": "2", "atom_zbv_auth_seq": "2"}),
        ("atom_wrong_auth", {"atom_zbv_auth_seq": "2"}),
        ("missing_auth", {"ptnr2_auth_seq": None, "atom_zbv_auth_seq": "."}),
        ("polymer_dot_conn", {"ptnr1_label_seq": "."}),
        ("polymer_dot_atom", {"atom_cys_label_seq": "."}),
    ):
        bad = _write_covalent_cif(tmp_path / f"bad_{name}.cif", **kwargs)
        with pytest.raises(ValueError):
            structure_sequences(bad, chains, topology=link)


def test_rfd4_worker_promotes_only_verified_covalent_any_bond():
    biotite = pytest.importorskip("biotite")
    from biotite.structure import Atom, AtomArray, BondList, BondType
    from astrolabe.mutators.wrappers.rfd4_worker import _promote_covalent_any_bond

    def _make_array(covalent_order):
        arr = AtomArray(4)
        arr[0] = Atom([0, 0, 0], chain_id="A", res_id=2, res_name="CYS", atom_name="CB", element="C")
        arr[1] = Atom([1, 0, 0], chain_id="A", res_id=2, res_name="CYS", atom_name="SG", element="S")
        arr[2] = Atom([2, 0, 0], chain_id="B", res_id=1, res_name="ZBV", atom_name="CAB", element="C")
        arr[3] = Atom([3, 0, 0], chain_id="B", res_id=1, res_name="ZBV", atom_name="CBB", element="C")
        arr.set_annotation("label_asym_id", np.array(["A", "A", "B", "B"], dtype=str))
        arr.set_annotation("label_seq_id", np.array(["2", "2", ".", "."], dtype=str))
        arr.set_annotation("auth_seq_id", np.array(["2", "2", "1", "1"], dtype=str))
        bonds = BondList(4)
        bonds.add_bond(0, 1, BondType.ANY)
        bonds.add_bond(1, 2, covalent_order)
        bonds.add_bond(2, 3, BondType.SINGLE)
        arr.bonds = bonds
        return arr

    class _Col:
        def __init__(self, values):
            self._values = np.array(values, dtype=str)

        def as_array(self, _dtype=str):
            return self._values

    link = CovalentLink(AtomRef("A", 2, "SG"), AtomRef("B", 1, "CAB"), _MINIMAL_ZBV_CCD)
    arr = _make_array(BondType.ANY)
    _promote_covalent_any_bond(arr, {"pdbx_value_order": _Col(["?"])}, link)
    edges = {(int(a), int(b)): int(o) for a, b, o in arr.bonds.as_array()}
    assert edges[(1, 2)] == int(BondType.SINGLE)
    assert edges[(0, 1)] == int(BondType.ANY)

    # Explicit 'sing' order or non-ANY bond order must not be promoted.
    arr_sing = _make_array(BondType.ANY)
    _promote_covalent_any_bond(arr_sing, {"pdbx_value_order": _Col(["sing"])}, link)
    assert {(int(a), int(b)): int(o) for a, b, o in arr_sing.bonds.as_array()}[(1, 2)] == int(BondType.ANY)

    arr_doub = _make_array(BondType.DOUBLE)
    _promote_covalent_any_bond(arr_doub, {"pdbx_value_order": _Col(["?"])}, link)
    assert {(int(a), int(b)): int(o) for a, b, o in arr_doub.bonds.as_array()}[(1, 2)] == int(BondType.DOUBLE)


def test_rfd4_worker_parses_and_validates_af3_covalent_mmcif(tmp_path, monkeypatch):
    ccd = pytest.importorskip("atomworks.io.utils.ccd")
    if not hasattr(ccd, "_get_ccd_block") or not hasattr(ccd, "build_ccd_entries_from_cif_block"):
        pytest.skip("RFD4 worker requires Proteina atomworks.io.utils.ccd helpers")
    from biotite.structure import BondType
    from biotite.structure.io import pdbx
    from astrolabe.mutators.wrappers import rfd4_worker as worker

    link = CovalentLink(AtomRef("A", 2, "SG"), AtomRef("B", 1, "CAB"), _MINIMAL_ZBV_CCD)
    chains = (ChainSpec("A", "A", "AC"), ChainSpec("B", "B", "ZBV", kind="ligand"))
    specs = {c.chain: asdict(c) for c in chains}

    # Valid AF3 covalent CIF (order '?', ligand label_seq_id '.', auth_seq_id '1', no chem_comp_bond).
    valid = _write_covalent_cif(tmp_path / "af3_valid.cif")
    arr = worker._raw_structure(valid, ligand_codes={"ZBV"}, inverse=True, topology=link)
    blocks = worker._inventory(arr, specs, link)
    assert len(blocks) == 3
    cab_idx, = np.flatnonzero((arr.res_name == "ZBV") & (arr.atom_name == "CAB"))
    assert int(arr.charge[cab_idx]) == 0

    # Valid RF3 covalent CIF (order 'sing', numeric label_seq_id '1', explicit chem_comp_bond).
    rf3_valid = _write_covalent_cif(
        tmp_path / "rf3_valid.cif",
        value_order="sing",
        ptnr1_auth_seq=None,
        ptnr2_label_seq="1",
        ptnr2_auth_seq=None,
        atom_zbv_label_seq="1",
        include_chem_comp_bond=True,
    )
    rf3_arr = worker._raw_structure(rf3_valid, ligand_codes={"ZBV"}, inverse=True, topology=link)
    assert len(worker._inventory(rf3_arr, specs, link)) == 3

    # Also accept when Biotite imports the verified covale/? edge as BondType.ANY (0).
    orig_get_structure = pdbx.get_structure

    def _get_structure_with_any(*args, **kwargs):
        out = orig_get_structure(*args, **kwargs)
        if kwargs.get("include_bonds") and out.bonds is not None:
            sg, = np.flatnonzero((out.res_name == "CYS") & (out.atom_name == "SG"))
            cab, = np.flatnonzero((out.res_name == "ZBV") & (out.atom_name == "CAB"))
            out.bonds.add_bond(int(sg), int(cab), BondType.ANY)
        return out

    monkeypatch.setattr(pdbx, "get_structure", _get_structure_with_any)
    arr_promoted = worker._raw_structure(valid, ligand_codes={"ZBV"}, inverse=True, topology=link)
    worker._inventory(arr_promoted, specs, link)
    monkeypatch.setattr(pdbx, "get_structure", orig_get_structure)

    # Full prepare + validate round-trip on AF3 covalent source CIF paired with strict generated.cif.
    request = {
        "assembly": "AB",
        "source_file": valid.name,
        "mode": "inverse_folding",
        "output_kind": "sequence_only",
        "seed": 0,
        "chains": [asdict(c) for c in chains],
        "topology": asdict(link),
        "plan": {
            "released": [],
            "fixed_coordinates": [{"chain": "B", "position": 1}],
            "fixed_backbone": [{"chain": "A", "position": 1}, {"chain": "A", "position": 2}],
            "fixed_sidechain": [{"chain": "A", "position": 2}],
            "sequence_release": [{"chain": "A", "position": 1}],
            "hbonds": [],
            "excluded_amino_acids": [],
            "feedback_json": "{}",
            "reconstruction": None,
            "conditions": [],
            "movable_ligand_atoms": [],
            "conformer_ccd": None,
        },
    }
    payload = {"root": str(tmp_path), "request": request, "max_fixed_atom_rmsd": None}
    prep = worker.prepare(payload)
    assert prep["atom_count"] == 13
    shutil.copyfile(tmp_path / "annotated_input.cif", tmp_path / "generated.cif")
    val = worker.validate(payload)
    assert val["covalent_link"]["order"] == "single"
    assert val["covalent_link"]["ligand_product_charge"] == 0

    # Strict generated.cif written directly also passes when paired with AF3 source.
    _write_covalent_cif(
        tmp_path / "generated.cif",
        value_order="sing",
        ptnr2_label_seq="1",
        atom_zbv_label_seq="1",
        include_chem_comp_bond=True,
    )
    assert worker.validate(payload)["covalent_link"]["order"] == "single"

    # validate() must reject generated.cif using AF3 input fallbacks or non-identity transformation_id.
    for name, kwargs in (
        ("omitted_chem_comp_bond", {
            "value_order": "sing",
            "ptnr2_label_seq": "1",
            "atom_zbv_label_seq": "1",
            "include_chem_comp_bond": False,
        }),
        ("unspecified_order", {
            "value_order": "?",
            "ptnr2_label_seq": "1",
            "atom_zbv_label_seq": "1",
            "include_chem_comp_bond": True,
        }),
        ("dot_ligand_seq", {
            "value_order": "sing",
            "ptnr2_label_seq": ".",
            "ptnr2_auth_seq": "1",
            "atom_zbv_label_seq": "1",
            "include_chem_comp_bond": True,
        }),
        ("dot_atom_site_ligand_seq", {
            "value_order": "sing",
            "ptnr2_label_seq": "1",
            "atom_zbv_label_seq": ".",
            "atom_zbv_auth_seq": "1",
            "include_chem_comp_bond": True,
        }),
        ("non_identity_transform", {
            "value_order": "sing",
            "ptnr2_label_seq": "1",
            "atom_zbv_label_seq": "1",
            "ptnr1_transformation_id": "2",
            "include_chem_comp_bond": True,
        }),
    ):
        _write_covalent_cif(tmp_path / "generated.cif", **kwargs)
        with pytest.raises(ValueError):
            worker.validate(payload)

    # Restore strict generated.cif and verify strict mode never promotes BondType.ANY.
    shutil.copyfile(tmp_path / "annotated_input.cif", tmp_path / "generated.cif")
    monkeypatch.setattr(pdbx, "get_structure", _get_structure_with_any)
    with pytest.raises(ValueError):
        worker.validate(payload)
    monkeypatch.setattr(pdbx, "get_structure", orig_get_structure)

    # Reject explicit non-single orders, wrong/missing ligand auth_seq_id, polymer label_seq_id '.',
    # missing heavy ligand atom, leaving H present, and disagreeing chem_comp_bond when declared.
    for name, kwargs in (
        ("doub", {"value_order": "doub"}),
        ("trip", {"value_order": "trip"}),
        ("wrong_auth", {"ptnr2_auth_seq": "2", "atom_zbv_auth_seq": "2"}),
        ("missing_auth", {"ptnr2_auth_seq": None, "atom_zbv_auth_seq": "."}),
        ("non_identity_transform", {"ptnr2_transformation_id": "2"}),
        ("polymer_dot", {"atom_cys_label_seq": "."}),
        ("missing_cbb", {"include_zbv_cbb": False}),
        ("leaving_h", {"include_leaving_h": True}),
        ("bad_ccb_order", {"include_chem_comp_bond": True, "zbv_bond_order": "DOUB"}),
    ):
        bad = _write_covalent_cif(tmp_path / f"worker_bad_{name}.cif", **kwargs)
        with pytest.raises(ValueError):
            bad_arr = worker._raw_structure(bad, ligand_codes={"ZBV"}, inverse=True, topology=link)
            worker._inventory(bad_arr, specs, link)


def test_validate_generation_latent_sampling_accepts_valid_combinations():
    import math
    from astrolabe.mutators.rfd4_backend import validate_generation

    full = validate_generation({
        "mode": "inverse_folding",
        "output_kind": "sequence_only",
        "latent_sampling_mode": "vf_tsr",
        "latent_sc_scale_noise": 1.25,
        "latent_tsr_k": 1.5,
        "latent_tsr_sigma": 6.0,
    })
    assert full == {
        "mode": "inverse_folding",
        "output_kind": "sequence_only",
        "latent_sampling_mode": "vf_tsr",
        "latent_sc_scale_noise": 1.25,
        "latent_tsr_k": 1.5,
        "latent_tsr_sigma": 6.0,
    }

    tsr_only = validate_generation({
        "mode": "inverse_folding",
        "latent_tsr_k": 2,
        "latent_tsr_sigma": 8,
    })
    assert tsr_only == {"mode": "inverse_folding", "latent_tsr_k": 2.0, "latent_tsr_sigma": 8.0}
    assert isinstance(tsr_only["latent_tsr_k"], float)
    assert isinstance(tsr_only["latent_tsr_sigma"], float)
    assert "latent_sampling_mode" not in tsr_only

    vf_only = validate_generation({
        "mode": "inverse_folding",
        "latent_sampling_mode": "vf",
    })
    assert vf_only == {"mode": "inverse_folding", "latent_sampling_mode": "vf"}

    sc_zero = validate_generation({
        "mode": "inverse_folding",
        "latent_sampling_mode": "sc",
        "latent_sc_scale_noise": -0.0,
    })
    assert sc_zero == {"mode": "inverse_folding", "latent_sampling_mode": "sc", "latent_sc_scale_noise": 0.0}
    assert math.copysign(1.0, sc_zero["latent_sc_scale_noise"]) == 1.0

    sc_mode = validate_generation({
        "mode": "inverse_folding",
        "latent_sampling_mode": "sc",
        "latent_sc_scale_noise": 1,
    })
    assert sc_mode == {"mode": "inverse_folding", "latent_sampling_mode": "sc", "latent_sc_scale_noise": 1.0}

    inpaint = validate_generation({"mode": "inpaint", "latent_tsr_k": 1.5, "latent_sc_scale_noise": 0})
    assert inpaint == {"mode": "inpaint", "latent_tsr_k": 1.5, "latent_sc_scale_noise": 0.0}

    partial = validate_generation({
        "mode": "partial",
        "partial_t_latent": 0.5,
        "couple_partial_t": True,
        "latent_sampling_mode": "vf_tsr",
        "latent_tsr_k": 1.2,
        "latent_tsr_sigma": 4.0,
    })
    assert partial["latent_tsr_k"] == 1.2 and partial["latent_tsr_sigma"] == 4.0


@pytest.mark.parametrize("bad_generation", [
    {"mode": "inverse_folding", "latent_sampling_mode": None},
    {"mode": "inverse_folding", "latent_sampling_mode": True},
    {"mode": "inverse_folding", "latent_sampling_mode": 1},
    {"mode": "inverse_folding", "latent_sampling_mode": ""},
    {"mode": "inverse_folding", "latent_sampling_mode": "VF_TSR"},
    {"mode": "inverse_folding", "latent_sampling_mode": "ode"},
    {"mode": "inverse_folding", "latent_sampling_mode": ["vf"]},
    {"mode": "inverse_folding", "latent_sc_scale_noise": True},
    {"mode": "inverse_folding", "latent_sc_scale_noise": False},
    {"mode": "inverse_folding", "latent_sc_scale_noise": None},
    {"mode": "inverse_folding", "latent_sc_scale_noise": "1.0"},
    {"mode": "inverse_folding", "latent_sc_scale_noise": -0.001},
    {"mode": "inverse_folding", "latent_sc_scale_noise": float("nan")},
    {"mode": "inverse_folding", "latent_sc_scale_noise": float("inf")},
    {"mode": "inverse_folding", "latent_sc_scale_noise": float("-inf")},
    {"mode": "inverse_folding", "latent_tsr_k": True},
    {"mode": "inverse_folding", "latent_tsr_k": False},
    {"mode": "inverse_folding", "latent_tsr_k": None},
    {"mode": "inverse_folding", "latent_tsr_k": "1.5"},
    {"mode": "inverse_folding", "latent_tsr_k": 0},
    {"mode": "inverse_folding", "latent_tsr_k": 0.0},
    {"mode": "inverse_folding", "latent_tsr_k": -1.0},
    {"mode": "inverse_folding", "latent_tsr_k": float("nan")},
    {"mode": "inverse_folding", "latent_tsr_k": float("inf")},
    {"mode": "inverse_folding", "latent_tsr_k": float("-inf")},
    {"mode": "inverse_folding", "latent_tsr_sigma": True},
    {"mode": "inverse_folding", "latent_tsr_sigma": False},
    {"mode": "inverse_folding", "latent_tsr_sigma": None},
    {"mode": "inverse_folding", "latent_tsr_sigma": "6.0"},
    {"mode": "inverse_folding", "latent_tsr_sigma": 0},
    {"mode": "inverse_folding", "latent_tsr_sigma": 0.0},
    {"mode": "inverse_folding", "latent_tsr_sigma": -2.0},
    {"mode": "inverse_folding", "latent_tsr_sigma": float("nan")},
    {"mode": "inverse_folding", "latent_tsr_sigma": float("inf")},
    {"mode": "inverse_folding", "latent_tsr_sigma": float("-inf")},
    {"mode": "inverse_folding", "latent_tsr_sigma": 1.85e19},
    {"mode": "inverse_folding", "latent_tsr_sigma": 1e20},
    {"mode": "inverse_folding", "latent_tsr_sigma": 1e200},
    {"mode": "inverse_folding", "latent_tsr_sigma": 1e155},
    {"mode": "inverse_folding", "latent_tsr_sigma": 10**400},
    {"mode": "inverse_folding", "latent_sampling_mode": "vf", "latent_sc_scale_noise": 0.0},
    {"mode": "inverse_folding", "latent_sampling_mode": "vf", "latent_sc_scale_noise": 0.5},
    {"mode": "inverse_folding", "latent_sampling_mode": "vf", "latent_tsr_k": 1.5},
    {"mode": "inverse_folding", "latent_sampling_mode": "vf", "latent_tsr_sigma": 6.0},
    {"mode": "inverse_folding", "latent_sampling_mode": "sc", "latent_tsr_k": 1.5},
    {"mode": "inverse_folding", "latent_sampling_mode": "sc", "latent_tsr_sigma": 6.0},
])
def test_validate_generation_latent_sampling_rejects_invalid_values(bad_generation):
    from astrolabe.mutators.rfd4_backend import validate_generation

    with pytest.raises(ValueError):
        validate_generation(bad_generation)


def test_validate_generation_omitting_latent_sampling_preserves_output_and_digest():
    from astrolabe.mutators.rfd4_backend import record_digest, validate_generation

    assert validate_generation(None) == {"mode": "inpaint"}

    baseline = {
        "mode": "inverse_folding",
        "output_kind": "sequence_only",
        "nsteps": 60,
        "recycle_strategy": "thinking_medium",
        "precision": "bf16-mixed",
    }
    validated = validate_generation(baseline)
    assert validated == baseline
    assert set(validated) == set(baseline)

    request_record = {"mode": "inverse_folding", "seed": 7}
    baseline_identity = {"protocol": "astrolabe-rfd4-native-v2", "generation": baseline}
    validated_identity = {"protocol": "astrolabe-rfd4-native-v2", "generation": validated}
    baseline_digest = record_digest({"request": request_record, "backend_config": baseline_identity})
    assert record_digest({"request": request_record, "backend_config": validated_identity}) == baseline_digest

    with_tsr_int = validate_generation({**baseline, "latent_tsr_k": 2})
    with_tsr_float = validate_generation({**baseline, "latent_tsr_k": 2.0})
    digest_int = record_digest({"request": request_record, "backend_config": {**baseline_identity, "generation": with_tsr_int}})
    digest_float = record_digest({"request": request_record, "backend_config": {**baseline_identity, "generation": with_tsr_float}})
    assert digest_int == digest_float
    assert digest_int != baseline_digest


def test_rfd4_provenance_attestation_validates_latent_sampling(tmp_path):
    from astrolabe.mutators.rfd4_backend import RFD4Backend, _check_native_run, record_digest, validate_generation

    def _effective_config(*, mode="inverse_folding", seed=11, model_dir="/models/rfd4", latent_params=None, extra_args=None):
        params = {
            "sampling_mode": "vf_tsr",
            "sc_scale_noise": 1.0,
            "t_lim_ode": 0.95,
            "t_lim_ode_below": 0.02,
            "center_every_step": False,
            "tsr_k": 4.0,
            "tsr_sigma": 12.0,
        }
        if latent_params is not None:
            params.update(latent_params)
        args = {
            "inverse_folding": mode == "inverse_folding",
            "inverse_folding_method": "resampled_forward_marginal",
            "couple_partial_t": False,
            "partial_t_backbone": None,
            "partial_t_latent": None,
            "partial_trajectory_fraction_steps": None,
        }
        if extra_args is not None:
            args.update(extra_args)
        return {
            "seed": seed,
            "hf_ckpt_path": model_dir,
            "generation": {
                "args": args,
                "model": {"local_latents": {"simulation_step_params": params}},
            },
        }

    # Matching inverse_folding, partial, and inpaint runs pass attestation.
    for mode, extra, extra_args in (
        ("inverse_folding", {"output_kind": "sequence_only"}, {}),
        ("partial", {"partial_t_latent": 0.5, "couple_partial_t": True}, {"partial_t_latent": 0.5, "couple_partial_t": True}),
        ("inpaint", {}, {}),
    ):
        gen = validate_generation({
            "mode": mode,
            **extra,
            "latent_sampling_mode": "vf_tsr",
            "latent_sc_scale_noise": 1.25,
            "latent_tsr_k": 1.5,
            "latent_tsr_sigma": 6.0,
        })
        identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": gen}
        record = {"mode": mode, "output_kind": extra.get("output_kind", "structure"), "seed": 11, "model_assets": identity["model"]}
        native_run = {
            "mode": mode,
            "structure_status": "sequence_evidence_only" if extra.get("output_kind") == "sequence_only" else "generated_unrefolded",
            "effective_config": _effective_config(
                mode=mode,
                seed=11,
                latent_params={"sampling_mode": "vf_tsr", "sc_scale_noise": 1.25, "tsr_k": 1.5, "tsr_sigma": 6.0},
                extra_args=extra_args,
            ),
        }
        _check_native_run(record, identity, native_run)

    # Legacy runs without any latent sampling keys remain accepted under require_provenance=False,
    # while live runs (require_provenance=True) reject empty or missing effective_config.
    legacy_identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": {"mode": "inpaint"}}
    _check_native_run({"mode": "inpaint", "seed": 11}, legacy_identity, {})
    _check_native_run({"mode": "inpaint", "seed": 11}, legacy_identity, {"mode": "inpaint", "effective_config": {}})
    _check_native_run({"mode": "inpaint", "seed": 11}, legacy_identity, {"mode": "inpaint", "effective_config": {"seed": 11}})
    _check_native_run({"mode": "inpaint", "seed": 11}, legacy_identity, {"mode": "inpaint", "effective_config": {"seed": 11}}, require_provenance=True)
    for empty_run in ({}, {"mode": "inpaint"}, {"mode": "inpaint", "effective_config": {}}, {"mode": "inpaint", "effective_config": None}):
        with pytest.raises(ValueError, match="missing effective_config"):
            _check_native_run({"mode": "inpaint", "seed": 11}, legacy_identity, empty_run, require_provenance=True)

    # Mismatched mode or seed is rejected for partial and inpaint runs whenever effective_config is present.
    for mode, other_mode, extra, extra_args in (
        ("partial", "inpaint", {"partial_t_latent": 0.5, "couple_partial_t": True}, {"partial_t_latent": 0.5, "couple_partial_t": True}),
        ("inpaint", "partial", {}, {}),
    ):
        gen = validate_generation({"mode": mode, **extra})
        identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": gen}
        record = {"mode": mode, "output_kind": "structure", "seed": 11, "model_assets": identity["model"]}
        with pytest.raises(ValueError, match="mode or seed"):
            _check_native_run(
                record,
                identity,
                {"mode": other_mode, "effective_config": _effective_config(mode=mode, seed=11, extra_args=extra_args)},
            )
        with pytest.raises(ValueError, match="mode or seed"):
            _check_native_run(
                record,
                identity,
                {"mode": mode, "effective_config": _effective_config(mode=mode, seed=99, extra_args=extra_args)},
            )
        with pytest.raises(ValueError, match="mode or seed"):
            _check_native_run(
                {**record, "seed": 1},
                identity,
                {"mode": mode, "effective_config": _effective_config(mode=mode, seed=True, extra_args=extra_args)},
            )
        with pytest.raises(ValueError, match="mode"):
            _check_native_run(record, identity, {"mode": other_mode, "effective_config": {}})

    # Mismatches on any requested parameter or missing structure raise ValueError across all modes.
    for mode, extra in (
        ("inverse_folding", {"output_kind": "sequence_only"}),
        ("inpaint", {}),
    ):
        gen = validate_generation({
            "mode": mode,
            **extra,
            "latent_sampling_mode": "vf_tsr",
            "latent_sc_scale_noise": 1.25,
            "latent_tsr_k": 1.5,
            "latent_tsr_sigma": 6.0,
        })
        identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": gen}
        record = {"mode": mode, "output_kind": extra.get("output_kind", "structure"), "seed": 11, "model_assets": identity["model"]}
        base_status = "sequence_evidence_only" if extra.get("output_kind") == "sequence_only" else "generated_unrefolded"

        for bad_params in (
            {"sampling_mode": "vf", "sc_scale_noise": 1.25, "tsr_k": 1.5, "tsr_sigma": 6.0},
            {"sampling_mode": "vf_tsr", "sc_scale_noise": 1.0, "tsr_k": 1.5, "tsr_sigma": 6.0},
            {"sampling_mode": "vf_tsr", "sc_scale_noise": True, "tsr_k": 1.5, "tsr_sigma": 6.0},
            {"sampling_mode": "vf_tsr", "sc_scale_noise": 1.25, "tsr_k": 4.0, "tsr_sigma": 6.0},
            {"sampling_mode": "vf_tsr", "sc_scale_noise": 1.25, "tsr_k": 1.5, "tsr_sigma": 12.0},
            {"sampling_mode": "vf_tsr", "sc_scale_noise": 1.25, "tsr_k": float("nan"), "tsr_sigma": 6.0},
            {"sampling_mode": "vf_tsr", "sc_scale_noise": 1.25, "tsr_k": float("inf"), "tsr_sigma": 6.0},
        ):
            bad_run = {
                "mode": mode,
                "structure_status": base_status,
                "effective_config": _effective_config(mode=mode, seed=11, latent_params=bad_params),
            }
            with pytest.raises(ValueError):
                _check_native_run(record, identity, bad_run)

        for bad_effective in (
            {},
            {"seed": 11, "generation": {}},
            {"seed": 11, "generation": {"model": {"local_latents": {}}}},
            {"seed": 11, "generation": {"model": {"local_latents": {"simulation_step_params": None}}}},
            {"seed": 11, "generation": {"model": {"local_latents": {"simulation_step_params": {"sampling_mode": "vf_tsr"}}}}},
        ):
            with pytest.raises(ValueError):
                _check_native_run(record, identity, {"mode": mode, "structure_status": base_status, "effective_config": bad_effective})

    # Strict numeric tolerance: zero only matches zero (abs_tol=0.0) and bools are rejected.
    tiny_k_gen = validate_generation({"mode": "inpaint", "latent_tsr_k": 1e-13})
    tiny_k_identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": tiny_k_gen}
    _check_native_run(
        {"mode": "inpaint", "seed": 11},
        tiny_k_identity,
        {"mode": "inpaint", "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"tsr_k": 1e-13})},
    )
    for bad_k in (0, 0.0, 2e-13):
        with pytest.raises(ValueError, match="tsr_k mismatch"):
            _check_native_run(
                {"mode": "inpaint", "seed": 11},
                tiny_k_identity,
                {"mode": "inpaint", "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"tsr_k": bad_k})},
            )

    zero_noise_gen = validate_generation({"mode": "inpaint", "latent_sc_scale_noise": 0.0})
    zero_noise_identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": zero_noise_gen}
    _check_native_run(
        {"mode": "inpaint", "seed": 11},
        zero_noise_identity,
        {"mode": "inpaint", "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"sc_scale_noise": 0.0})},
    )
    for bad_noise in (5e-13, False):
        with pytest.raises(ValueError, match="sc_scale_noise mismatch"):
            _check_native_run(
                {"mode": "inpaint", "seed": 11},
                zero_noise_identity,
                {"mode": "inpaint", "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"sc_scale_noise": bad_noise})},
            )

    # If latent_tsr_k or latent_sc_scale_noise is requested with latent_sampling_mode omitted,
    # effective_config must still use a compatible sampling_mode.
    tsr_only_gen = validate_generation({"mode": "inpaint", "latent_tsr_k": 1.5})
    tsr_only_identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": tsr_only_gen}
    with pytest.raises(ValueError):
        _check_native_run(
            {"mode": "inpaint", "seed": 11},
            tsr_only_identity,
            {"mode": "inpaint", "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"sampling_mode": "vf", "tsr_k": 1.5})},
        )
    noise_only_gen = validate_generation({"mode": "inpaint", "latent_sc_scale_noise": 0.5})
    noise_only_identity = {"model": {"directory": "/models/rfd4"}, "model_dir": "/models/rfd4", "generation": noise_only_gen}
    for ok_mode in ("vf_tsr", "sc"):
        _check_native_run(
            {"mode": "inpaint", "seed": 11},
            noise_only_identity,
            {"mode": "inpaint", "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"sampling_mode": ok_mode, "sc_scale_noise": 0.5})},
        )
    for bad_mode in ("vf", None, "ode", 1):
        with pytest.raises(ValueError, match="vf_tsr or sc sampling_mode"):
            _check_native_run(
                {"mode": "inpaint", "seed": 11},
                noise_only_identity,
                {"mode": "inpaint", "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"sampling_mode": bad_mode, "sc_scale_noise": 0.5})},
            )
    missing_mode_cfg = _effective_config(mode="inpaint", seed=11, latent_params={"sc_scale_noise": 0.5})
    missing_mode_cfg["generation"]["model"]["local_latents"]["simulation_step_params"].pop("sampling_mode")
    with pytest.raises(ValueError, match="vf_tsr or sc sampling_mode"):
        _check_native_run(
            {"mode": "inpaint", "seed": 11},
            noise_only_identity,
            {"mode": "inpaint", "effective_config": missing_mode_cfg},
        )

    # Cache readback (_read) rejects a manifest with mismatched latent sampling effective_config.
    source_dir = tmp_path / "rfd4_src"
    (source_dir / "src/rfproteina").mkdir(parents=True)
    (source_dir / "configs").mkdir(parents=True)
    (source_dir / "src/rfproteina/generate.py").write_text("")
    (source_dir / "configs/inference.yaml").write_text("")
    model_dir = tmp_path / "rfd4_model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"")
    (model_dir / "config.json").write_text("{}")
    python_bin = tmp_path / "python"
    python_bin.write_text("")
    backend = RFD4Backend(
        python_bin=python_bin,
        source_dir=source_dir,
        model_dir=model_dir,
        cache_dir=tmp_path / "cache",
        generation={"mode": "inpaint", "latent_tsr_k": 1.5, "latent_tsr_sigma": 6.0},
    )
    identity = backend.execution_settings()
    record = {"mode": "inpaint", "seed": 11, "source_file": "source.cif", "source_sha256": "deadbeef"}
    digest = record_digest({"request": record, "backend_config": identity})
    entry = tmp_path / "cache" / digest
    entry.mkdir(parents=True)
    (entry / "manifest.json").write_text(json.dumps({
        "request_digest": digest,
        "request": record,
        "backend_config": identity,
        "structure_status": backend.structure_status,
        "native_run": {
            "mode": "inpaint",
            "effective_config": _effective_config(mode="inpaint", seed=11, latent_params={"tsr_k": 4.0, "tsr_sigma": 6.0}),
        },
        "checksums": {},
        "validation": {},
    }))
    with pytest.raises(RuntimeError, match="tsr_k mismatch"):
        backend._read(entry, record, identity, digest, cache_hit=True)

    # Live worker execution via generate_sibling() enforces require_provenance=True even without latent keys.
    live_backend = RFD4Backend(
        python_bin=python_bin,
        source_dir=source_dir,
        model_dir=model_dir,
        cache_dir=tmp_path / "live_cache",
        generation={"mode": "inpaint"},
    )
    source_cif = tmp_path / "live_source.cif"
    source_cif.write_text("data_test\n#\n")
    live_request = GenerationRequest(
        assembly="AB",
        structure_path=str(source_cif),
        chains=(ChainSpec("A", "A", "AC"), ChainSpec("B", "B", "GG")),
        plan=ConditionPlan(
            released=(ResidueRef("A", 1),),
            fixed_coordinates=(ResidueRef("B", 1), ResidueRef("B", 2)),
            excluded_amino_acids=(),
        ),
        seed=5,
        mode="inpaint",
    )

    class _EmptyProvenanceClient:
        def request(self, payload):
            root = Path(payload["root"])
            (root / "annotated_input.cif").write_bytes(source_cif.read_bytes())
            (root / "generated.cif").write_bytes(source_cif.read_bytes())
            return {"member_validations": [{"sequences": [["A", "AC"], ["B", "GG"]]}], "provenance": {}}

    live_backend._client = _EmptyProvenanceClient()
    live_backend._client_identity = record_digest(live_backend.execution_settings())
    with pytest.raises(ValueError, match="missing effective_config"):
        live_backend.generate_sibling((live_request,), 0)


def test_rfd4_worker_compose_detaches_interpolations_and_validates_before_load(tmp_path, monkeypatch):
    pytest.importorskip("hydra")
    from astrolabe.mutators.wrappers import rfd4_worker as worker

    def _install_fake_rfproteina(load_calls):
        pkg = ModuleType("rfproteina")
        utils_pkg = ModuleType("rfproteina.utils")
        env_mod = ModuleType("rfproteina.utils.env")
        env_mod.load_dotenv = lambda: None
        proteina_mod = ModuleType("rfproteina.proteina")
        gen_mod = ModuleType("rfproteina.generate")
        gen_mod.run_generation = lambda *args, **kwargs: None

        class _FakeProteina:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                load_calls.append((args, kwargs))
                raise AssertionError("from_pretrained must not be called when _compose validation fails")

        proteina_mod.Proteina = _FakeProteina
        pkg.utils = utils_pkg
        pkg.proteina = proteina_mod
        pkg.generate = gen_mod
        utils_pkg.env = env_mod
        for name, mod in (
            ("rfproteina", pkg),
            ("rfproteina.utils", utils_pkg),
            ("rfproteina.utils.env", env_mod),
            ("rfproteina.proteina", proteina_mod),
            ("rfproteina.generate", gen_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    def _write_config(name, yaml_text):
        src = tmp_path / name
        (src / "configs").mkdir(parents=True)
        (src / "configs/inference.yaml").write_text(yaml_text)
        return src

    load_calls = []
    _install_fake_rfproteina(load_calls)

    # 1. OmegaConf interpolation aliasing: local_latents.simulation_step_params -> bb_ca.simulation_step_params
    #    and whole-node local_latents -> bb_ca must NEVER mutate bb_ca.
    for variant, local_latents_block in (
        ("params_alias", "      simulation_step_params: ${generation.model.bb_ca.simulation_step_params}\n"),
        ("node_alias", "    local_latents: ${generation.model.bb_ca}\n"),
    ):
        if variant == "params_alias":
            local_yaml = "    local_latents:\n" + local_latents_block
        else:
            local_yaml = local_latents_block
        src = _write_config(
            variant,
            "inputs: null\n"
            "out_dir: null\n"
            "seed: 0\n"
            "hf_ckpt_path: null\n"
            "metrics: null\n"
            "metrics_tags: []\n"
            "generation:\n"
            "  n_recycle_schedule: null\n"
            "  args:\n"
            "    nsteps: 20\n"
            "    inverse_folding: false\n"
            "    inverse_folding_method: resampled_forward_marginal\n"
            "  model:\n"
            "    bb_ca:\n"
            "      simulation_step_params:\n"
            "        sampling_mode: vf_tsr\n"
            "        sc_scale_noise: 1.0\n"
            "        tsr_k: 16.0\n"
            "        tsr_sigma: 3.0\n"
            + local_yaml,
        )
        cfg = worker._compose(
            {
                "source_dir": str(src),
                "model_dir": "/models/rfd4",
                "generation": {
                    "mode": "inpaint",
                    "latent_sampling_mode": "vf_tsr",
                    "latent_sc_scale_noise": 0.25,
                    "latent_tsr_k": 1.5,
                    "latent_tsr_sigma": 6.0,
                },
            },
            seed=9,
        )
        resolved = OmegaConf.to_container(cfg, resolve=True)
        bb_params = resolved["generation"]["model"]["bb_ca"]["simulation_step_params"]
        latent_params = resolved["generation"]["model"]["local_latents"]["simulation_step_params"]
        assert bb_params == {"sampling_mode": "vf_tsr", "sc_scale_noise": 1.0, "tsr_k": 16.0, "tsr_sigma": 3.0}
        assert latent_params == {"sampling_mode": "vf_tsr", "sc_scale_noise": 0.25, "tsr_k": 1.5, "tsr_sigma": 6.0}

    # 2. Inherited sampling_mode='vf', null, missing, or unknown rejects latent_sc_scale_noise (and TSR)
    #    in _compose() and fails fast inside _load() before from_pretrained is ever called.
    for variant_name, mode_line in (
        ("inherited_vf", "        sampling_mode: vf\n"),
        ("inherited_null", "        sampling_mode: null\n"),
        ("inherited_missing", ""),
        ("inherited_unknown", "        sampling_mode: ode\n"),
    ):
        bad_mode_src = _write_config(
            variant_name,
            "inputs: null\n"
            "out_dir: null\n"
            "seed: 0\n"
            "hf_ckpt_path: null\n"
            "metrics: null\n"
            "metrics_tags: []\n"
            "generation:\n"
            "  n_recycle_schedule: null\n"
            "  args:\n"
            "    nsteps: 20\n"
            "    inverse_folding: false\n"
            "    inverse_folding_method: resampled_forward_marginal\n"
            "  model:\n"
            "    local_latents:\n"
            "      simulation_step_params:\n"
            + mode_line
            + "        sc_scale_noise: 1.0\n"
            "        tsr_k: 4.0\n"
            "        tsr_sigma: 12.0\n",
        )
        for bad_gen, match in (
            ({"mode": "inpaint", "latent_sc_scale_noise": 0.5}, "vf_tsr or sc sampling_mode"),
            ({"mode": "inpaint", "latent_tsr_k": 1.5}, "vf_tsr sampling_mode"),
        ):
            with pytest.raises(ValueError, match=match):
                worker._load({"source_dir": str(bad_mode_src), "model_dir": "/models/rfd4", "generation": bad_gen})
    with pytest.raises(ValueError, match="vf_tsr or sc sampling_mode"):
        worker._load({
            "source_dir": str(tmp_path / "inherited_vf"),
            "model_dir": "/models/rfd4",
            "generation": {"mode": "inpaint", "latent_sampling_mode": "vf", "latent_sc_scale_noise": 0.5},
        })
    assert load_calls == []

    # 3. Missing local_latents.simulation_step_params fails fast in _load() before loading weights.
    missing_src = _write_config(
        "missing_latents",
        "inputs: null\n"
        "out_dir: null\n"
        "seed: 0\n"
        "hf_ckpt_path: null\n"
        "metrics: null\n"
        "metrics_tags: []\n"
        "generation:\n"
        "  n_recycle_schedule: null\n"
        "  args:\n"
        "    nsteps: 20\n"
        "    inverse_folding: false\n"
        "    inverse_folding_method: resampled_forward_marginal\n"
        "  model: {}\n",
    )
    with pytest.raises(ValueError, match="simulation_step_params"):
        worker._load({"source_dir": str(missing_src), "model_dir": "/models/rfd4", "generation": {"mode": "inpaint", "latent_tsr_k": 1.5}})
    assert load_calls == []


def _verify_proteina_compose(proteina_src):
    import math
    from pathlib import Path
    from omegaconf import OmegaConf
    from astrolabe.mutators.rfd4_backend import _check_native_run, validate_generation
    from astrolabe.mutators.wrappers.rfd4_worker import _compose

    proteina_src = Path(proteina_src)
    model_dir = "/models/rfd4"

    # 1. inverse_folding with custom vf_tsr temperature/noise controls.
    gen_vf_tsr = validate_generation({
        "mode": "inverse_folding",
        "output_kind": "sequence_only",
        "latent_sampling_mode": "vf_tsr",
        "latent_sc_scale_noise": 1.25,
        "latent_tsr_k": 1.5,
        "latent_tsr_sigma": 6.0,
    })
    cfg_vf_tsr = _compose(
        {"source_dir": str(proteina_src), "model_dir": model_dir, "generation": gen_vf_tsr},
        seed=42,
    )
    resolved_vf_tsr = OmegaConf.to_container(cfg_vf_tsr, resolve=True)
    latent_params = resolved_vf_tsr["generation"]["model"]["local_latents"]["simulation_step_params"]
    bb_params = resolved_vf_tsr["generation"]["model"]["bb_ca"]["simulation_step_params"]
    assert latent_params["sampling_mode"] == "vf_tsr"
    assert math.isclose(latent_params["sc_scale_noise"], 1.25, rel_tol=1e-9, abs_tol=0.0)
    assert math.isclose(latent_params["tsr_k"], 1.5, rel_tol=1e-9, abs_tol=0.0)
    assert math.isclose(latent_params["tsr_sigma"], 6.0, rel_tol=1e-9, abs_tol=0.0)
    # Backbone sampling parameters remain untouched.
    assert math.isclose(bb_params["tsr_k"], 16.0, rel_tol=1e-9, abs_tol=0.0)
    assert math.isclose(bb_params["tsr_sigma"], 3.0, rel_tol=1e-9, abs_tol=0.0)
    identity_vf_tsr = {"model": {"directory": model_dir}, "model_dir": model_dir, "generation": gen_vf_tsr}
    _check_native_run(
        {"mode": "inverse_folding", "output_kind": "sequence_only", "seed": 42, "model_assets": identity_vf_tsr["model"]},
        identity_vf_tsr,
        {"mode": "inverse_folding", "structure_status": "sequence_evidence_only", "effective_config": resolved_vf_tsr},
    )

    # 2. inverse_folding with plain flow-matching mode ("vf") alone, and "sc" with latent_sc_scale_noise.
    gen_vf = validate_generation({
        "mode": "inverse_folding",
        "output_kind": "sequence_only",
        "latent_sampling_mode": "vf",
    })
    cfg_vf = _compose(
        {"source_dir": str(proteina_src), "model_dir": model_dir, "generation": gen_vf},
        seed=43,
    )
    resolved_vf = OmegaConf.to_container(cfg_vf, resolve=True)
    vf_params = resolved_vf["generation"]["model"]["local_latents"]["simulation_step_params"]
    assert vf_params["sampling_mode"] == "vf"
    identity_vf = {"model": {"directory": model_dir}, "model_dir": model_dir, "generation": gen_vf}
    _check_native_run(
        {"mode": "inverse_folding", "output_kind": "sequence_only", "seed": 43, "model_assets": identity_vf["model"]},
        identity_vf,
        {"mode": "inverse_folding", "structure_status": "sequence_evidence_only", "effective_config": resolved_vf},
    )

    gen_sc = validate_generation({
        "mode": "inverse_folding",
        "output_kind": "sequence_only",
        "latent_sampling_mode": "sc",
        "latent_sc_scale_noise": 0.5,
    })
    cfg_sc = _compose(
        {"source_dir": str(proteina_src), "model_dir": model_dir, "generation": gen_sc},
        seed=44,
    )
    resolved_sc = OmegaConf.to_container(cfg_sc, resolve=True)
    sc_params = resolved_sc["generation"]["model"]["local_latents"]["simulation_step_params"]
    assert sc_params["sampling_mode"] == "sc"
    assert math.isclose(sc_params["sc_scale_noise"], 0.5, rel_tol=1e-9, abs_tol=0.0)
    identity_sc = {"model": {"directory": model_dir}, "model_dir": model_dir, "generation": gen_sc}
    _check_native_run(
        {"mode": "inverse_folding", "output_kind": "sequence_only", "seed": 44, "model_assets": identity_sc["model"]},
        identity_sc,
        {"mode": "inverse_folding", "structure_status": "sequence_evidence_only", "effective_config": resolved_sc},
    )

    # 3. Default (inpaint) mode with custom latent controls and defaults when omitted.
    gen_inpaint = validate_generation({
        "mode": "inpaint",
        "latent_tsr_k": 1.5,
        "latent_tsr_sigma": 6.0,
        "latent_sc_scale_noise": 1.25,
    })
    cfg_inpaint = _compose({"source_dir": str(proteina_src), "model_dir": model_dir, "generation": gen_inpaint}, seed=7)
    resolved_inpaint = OmegaConf.to_container(cfg_inpaint, resolve=True)
    inpaint_params = resolved_inpaint["generation"]["model"]["local_latents"]["simulation_step_params"]
    assert inpaint_params["sampling_mode"] == "vf_tsr"
    assert math.isclose(inpaint_params["sc_scale_noise"], 1.25, rel_tol=1e-9, abs_tol=0.0)
    assert math.isclose(inpaint_params["tsr_k"], 1.5, rel_tol=1e-9, abs_tol=0.0)
    assert math.isclose(inpaint_params["tsr_sigma"], 6.0, rel_tol=1e-9, abs_tol=0.0)
    _check_native_run(
        {"mode": "inpaint", "seed": 7},
        {"model": {"directory": model_dir}, "model_dir": model_dir, "generation": gen_inpaint},
        {"mode": "inpaint", "effective_config": resolved_inpaint},
    )

    cfg_default = _compose({"source_dir": str(proteina_src), "model_dir": model_dir, "generation": {"mode": "inverse_folding"}}, seed=7)
    default_params = OmegaConf.to_container(cfg_default, resolve=True)["generation"]["model"]["local_latents"]["simulation_step_params"]
    assert default_params["sampling_mode"] == "vf_tsr"
    assert math.isclose(default_params["sc_scale_noise"], 1.0, rel_tol=1e-9, abs_tol=0.0)
    assert math.isclose(default_params["tsr_k"], 4.0, rel_tol=1e-9, abs_tol=0.0)
    assert math.isclose(default_params["tsr_sigma"], 12.0, rel_tol=1e-9, abs_tol=0.0)

    try:
        _compose(
            {
                "source_dir": str(proteina_src),
                "model_dir": model_dir,
                "generation": {"mode": "inverse_folding", "latent_sampling_mode": "vf", "latent_sc_scale_noise": 0.5},
            },
            seed=7,
        )
    except ValueError as error:
        assert "vf_tsr or sc sampling_mode" in str(error)
    else:
        raise AssertionError("Expected _compose to reject latent_sc_scale_noise under vf sampling_mode")


def test_rfd4_worker_compose_applies_latent_sampling_params():
    import importlib.util
    import inspect
    import os
    import subprocess

    proteina_src_env = os.environ.get("ASTROLABE_RFD4_SOURCE")
    proteina_src = Path(proteina_src_env).resolve() if proteina_src_env else None
    rfd4_python_env = os.environ.get("ASTROLABE_RFD4_PYTHON")
    rfd4_python = Path(rfd4_python_env).absolute() if rfd4_python_env else None

    current_python = Path(sys.executable).absolute()
    use_external_python = (
        rfd4_python is not None
        and not (
            rfd4_python.parent.resolve() == current_python.parent.resolve()
            and rfd4_python.resolve() == current_python.resolve()
        )
    )

    if not use_external_python:
        has_hydra = importlib.util.find_spec("hydra") is not None
        has_rfproteina = importlib.util.find_spec("rfproteina") is not None
        if has_rfproteina and proteina_src is None:
            import rfproteina
            for parent in Path(rfproteina.__file__).resolve().parents:
                if (parent / "configs/inference.yaml").is_file():
                    proteina_src = parent
                    break
        if has_hydra and has_rfproteina:
            if proteina_src is None or not (proteina_src / "configs/inference.yaml").is_file():
                pytest.skip("Proteina checkout unavailable (set ASTROLABE_RFD4_SOURCE)")
            _verify_proteina_compose(proteina_src)
            return

    if (rfd4_python is None or not rfd4_python.is_file() or not os.access(rfd4_python, os.X_OK)
            or proteina_src is None or not (proteina_src / "configs/inference.yaml").is_file()):
        pytest.skip("Proteina runtime unavailable (set ASTROLABE_RFD4_PYTHON and ASTROLABE_RFD4_SOURCE)")

    repo_root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(repo_root), str(proteina_src / "src"), str(proteina_src))),
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "CLUSTER": "local",
        "PROJECT_ROOT": str(proteina_src),
    }
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONUSERBASE", None)
    script = inspect.getsource(_verify_proteina_compose) + f"\n_verify_proteina_compose({str(proteina_src)!r})\n"
    proc = subprocess.run(
        [str(rfd4_python), "-c", script],
        cwd=str(proteina_src),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"RFD4 worker _compose check failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")


def test_rfd4_worker_compose_respects_explicit_astrolabe_rfd4_python(tmp_path, monkeypatch):
    import subprocess

    fake_src = tmp_path / "proteina"
    (fake_src / "configs").mkdir(parents=True)
    (fake_src / "configs/inference.yaml").write_text("")
    fake_py = tmp_path / "other_env" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\nexit 0\n")
    fake_py.chmod(0o755)

    monkeypatch.setenv("ASTROLABE_RFD4_PYTHON", str(fake_py))
    monkeypatch.setenv("ASTROLABE_RFD4_SOURCE", str(fake_src))
    monkeypatch.setattr(
        sys.modules[__name__],
        "_verify_proteina_compose",
        lambda *_a, **_kw: pytest.fail("Must not run in-process when ASTROLABE_RFD4_PYTHON specifies another interpreter"),
    )
    calls = []

    def _fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    test_rfd4_worker_compose_applies_latent_sampling_params()
    assert len(calls) == 1
    assert calls[0][0][0] == str(fake_py.absolute())


def _write_tetrapeptide_cif(path, *, stretch_c2=False):
    c2_coord = (5.050, 2.000, 0.000) if stretch_c2 else (5.470, 2.780, 0.000)
    atoms = [
        ("N", "N", 1, 0.000, 0.000, 0.000),
        ("C", "CA", 1, 1.458, 0.000, 0.000),
        ("C", "C", 1, 2.009, 1.420, 0.000),
        ("O", "O", 1, 1.251, 2.390, 0.000),
        ("C", "CB", 1, 1.960, -0.750, 1.230),
        ("N", "N", 2, 3.330, 1.540, 0.000),
        ("C", "CA", 2, 3.950, 2.860, 0.000),
        ("C", "C", 2, *c2_coord),
        ("O", "O", 2, 6.050, 1.700, 0.000),
        ("C", "CB", 2, 3.480, 3.620, -1.230),
        ("N", "N", 3, 6.100, 3.950, 0.000),
        ("C", "CA", 3, 7.540, 3.950, 0.220),
        ("C", "C", 3, 8.050, 5.200, 0.920),
        ("O", "O", 3, 7.300, 6.080, 1.340),
        ("C", "CB", 3, 8.100, 3.700, -1.170),
        ("N", "N", 4, 9.370, 5.280, 1.070),
        ("C", "CA", 4, 9.980, 6.450, 1.700),
        ("C", "C", 4, 11.400, 6.200, 2.180),
        ("O", "O", 4, 11.880, 5.080, 2.020),
        ("C", "CB", 4, 9.880, 7.680, 0.800),
    ]
    lines = [
        f"ATOM {idx} {el} {name} . ALA A 1 {res} ? {x:.3f} {y:.3f} {z:.3f} 1.00 80.00 {res} A 1"
        for idx, (el, name, res, x, y, z) in enumerate(atoms, 1)
    ]
    path.write_text(
        "data_test\n#\nloop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        + "\n".join(lines)
        + "\n#\n"
    )
    return path


def test_rfd4_worker_validate_reapplies_peptide_input_repair(tmp_path):
    pytest.importorskip("atomworks")
    pytest.importorskip("rfproteina.conditions")
    from atomworks.io.utils.io_utils import to_cif_file
    from astrolabe.mutators.state_protocol import file_reference
    from astrolabe.mutators.wrappers import rfd4_worker as worker

    ref_cif = _write_tetrapeptide_cif(tmp_path / "reference.cif", stretch_c2=False)
    ref_spec = file_reference(ref_cif)

    def _make_request(source_name, *, peptide_reference=ref_spec):
        request = {
            "assembly": "A",
            "source_file": source_name,
            "mode": "inverse_folding",
            "output_kind": "sequence_only",
            "seed": 0,
            "chains": [asdict(ChainSpec("A", "A", "AAAA"))],
            "plan": {
                "released": [],
                "fixed_coordinates": [],
                "fixed_backbone": [{"chain": "A", "position": 1}, {"chain": "A", "position": 4}],
                "fixed_sidechain": [],
                "sequence_release": [{"chain": "A", "position": 2}, {"chain": "A", "position": 3}],
                "hbonds": [],
                "excluded_amino_acids": [],
                "feedback_json": "{}",
                "reconstruction": None,
                "conditions": [],
                "movable_ligand_atoms": [],
                "conformer_ccd": None,
            },
        }
        if peptide_reference is not None:
            request["peptide_reference"] = peptide_reference
        return request

    # 1. Stretched peptide bond (>2.0 A) repaired by prepare() must pass validate(),
    # snapshot the verified reference, and preserve fixed-atom coordinates exactly.
    repaired_dir = tmp_path / "repaired"
    repaired_dir.mkdir()
    _write_tetrapeptide_cif(repaired_dir / "source.cif", stretch_c2=True)
    request = _make_request("source.cif")
    payload = {"root": str(repaired_dir), "request": request, "max_fixed_atom_rmsd": None}

    raw_arr, _ = worker._normalize(repaired_dir, request)
    _, _, fixed_mask = worker._masks(raw_arr, request)
    fixed_coords_before = raw_arr.coord[fixed_mask].copy()
    assert fixed_coords_before.shape == (8, 3)

    prepared_arr, _, _ = worker._prepare_input_array(repaired_dir, request, record_repairs=False)
    assert np.allclose(prepared_arr.coord[fixed_mask], fixed_coords_before, atol=0.0, rtol=0.0)
    assert not np.allclose(prepared_arr.coord[7], raw_arr.coord[7], atol=0.05, rtol=0.0)

    prep = worker.prepare(payload)
    assert prep["atom_count"] == 20
    assert prep["peptide_reference_snapshot"] == "peptide_reference.cif"
    repairs_path = repaired_dir / "peptide_input_repairs.json"
    snapshot_path = repaired_dir / "peptide_reference.cif"
    assert repairs_path.is_file()
    assert snapshot_path.is_file()
    assert file_reference(snapshot_path)["sha256"] == ref_spec["sha256"]
    repairs = json.loads(repairs_path.read_text())
    assert len(repairs) == 1
    assert repairs[0]["chain"] == "A"
    assert repairs[0]["left"] == 2
    assert repairs[0]["right"] == 3
    assert repairs[0]["before"] > 2.0
    assert 1.2 <= repairs[0]["after"] <= 1.5

    repaired_annotated = worker._annotated(repaired_dir / "annotated_input.cif")
    assert np.allclose(repaired_annotated.coord[fixed_mask], fixed_coords_before, atol=0.001, rtol=0.0)

    shutil.copyfile(repaired_dir / "annotated_input.cif", repaired_dir / "generated.cif")
    validated = worker.validate(payload)
    assert validated["sequences"] == [["A", "AAAA"]]
    assert validated["fixed_heavy_atom_count"] == 8

    # Cache replay works read-only when optional peptide_input_repairs.json is absent.
    repairs_path.unlink()
    revalidated = worker.validate(payload)
    assert revalidated == validated
    assert not repairs_path.exists()

    # Tampering the local peptide_reference snapshot must be rejected rather than falling back.
    snapshot_bytes = snapshot_path.read_bytes()
    snapshot_path.write_bytes(snapshot_bytes + b"# tampered\n")
    with pytest.raises(ValueError, match="Scientific structure reference changed"):
        worker.validate(payload)

    # Replacing the local snapshot with a symlink must be rejected in both direct and manifest-bound modes.
    snapshot_path.unlink()
    snapshot_path.symlink_to(ref_cif)
    with pytest.raises(ValueError, match="symlink"):
        worker.validate(payload)
    with pytest.raises(ValueError, match="symlink"):
        worker.validate({**payload, "peptide_reference_snapshot": "peptide_reference.cif"})
    snapshot_path.unlink()
    snapshot_path.write_bytes(snapshot_bytes)

    # Manifest-bound validate() must refuse repair when no snapshot is declared in the manifest.
    with pytest.raises(ValueError, match="manifest-declared"):
        worker.validate({**payload, "peptide_reference_snapshot": None})

    # 2. Tampering with annotated_input.cif beyond deterministic repair must still be rejected.
    # 2a. Arbitrary perturbation on the repaired atom.
    tampered = repaired_annotated.copy()
    tampered.coord[7, 0] += 0.1
    to_cif_file(tampered, repaired_dir / "annotated_input.cif", save_standard_annotations=True,
                chain_disambiguation="chain_iid")
    with pytest.raises(ValueError, match="Annotated CIF changed input coordinates"):
        worker.validate(payload)

    # 2b. Reverting annotated_input.cif back to the unrepaired source coordinate must also fail.
    unrepaired = repaired_annotated.copy()
    unrepaired.coord[7] = [5.050, 2.000, 0.000]
    to_cif_file(unrepaired, repaired_dir / "annotated_input.cif", save_standard_annotations=True,
                chain_disambiguation="chain_iid")
    with pytest.raises(ValueError, match="Annotated CIF changed input coordinates"):
        worker.validate(payload)

    # Restore valid annotated_input.cif for external-reference removal check below.
    to_cif_file(repaired_annotated, repaired_dir / "annotated_input.cif", save_standard_annotations=True,
                chain_disambiguation="chain_iid")

    # 3. Clean input with peptide_reference set produces no repairs or snapshot and passes prepare() + validate().
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    _write_tetrapeptide_cif(clean_dir / "source.cif", stretch_c2=False)
    clean_payload = {"root": str(clean_dir), "request": _make_request("source.cif"), "max_fixed_atom_rmsd": None}
    clean_prep = worker.prepare(clean_payload)
    assert "peptide_reference_snapshot" not in clean_prep
    assert not (clean_dir / "peptide_input_repairs.json").exists()
    assert not (clean_dir / "peptide_reference.cif").exists()
    shutil.copyfile(clean_dir / "annotated_input.cif", clean_dir / "generated.cif")
    assert worker.validate(clean_payload)["sequences"] == [["A", "AAAA"]]

    # 4. Empty dict peptide_reference={} and malformed non-hex sha256 must fail prepare() and validate().
    bad_digest_ref = {"path": str(ref_cif), "sha256": "not-a-digest"}
    for target_dir in (repaired_dir, clean_dir):
        for bad_ref, pattern in (({}, "Invalid scientific state fields"),
                                 (bad_digest_ref, "Scientific structure reference changed")):
            bad_payload = {
                "root": str(target_dir),
                "request": _make_request("source.cif", peptide_reference=bad_ref),
                "max_fixed_atom_rmsd": None,
            }
            with pytest.raises(ValueError, match=pattern):
                worker.prepare(bad_payload)
            with pytest.raises(ValueError, match=pattern):
                worker.validate(bad_payload)

    # 5. Removing external peptide_reference still allows read-only validate() on both repaired and clean entries.
    ref_cif.unlink()
    assert worker.validate(payload) == validated
    assert worker.validate({**payload, "peptide_reference_snapshot": "peptide_reference.cif"}) == validated
    assert worker.validate(clean_payload)["sequences"] == [["A", "AAAA"]]
    assert worker.validate({**clean_payload, "peptide_reference_snapshot": None})["sequences"] == [["A", "AAAA"]]


def test_rfd4_backend_cache_replay_survives_external_peptide_reference_removal(tmp_path):
    pytest.importorskip("atomworks")
    pytest.importorskip("rfproteina.conditions")
    from astrolabe.mutators.rfd4_backend import RFD4Backend, record_digest
    from astrolabe.mutators.state_protocol import file_reference
    from astrolabe.mutators.wrappers import rfd4_worker as worker

    source_dir = tmp_path / "rfd4_src"
    (source_dir / "src/rfproteina").mkdir(parents=True)
    (source_dir / "configs").mkdir(parents=True)
    (source_dir / "src/rfproteina/generate.py").write_text("")
    (source_dir / "configs/inference.yaml").write_text("")
    model_dir = tmp_path / "rfd4_model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"")
    (model_dir / "config.json").write_text("{}")

    ref_cif = _write_tetrapeptide_cif(tmp_path / "reference.cif", stretch_c2=False)
    ref_spec = file_reference(ref_cif)

    # Empty dict peptide_reference={} and non-hex sha256 are rejected at backend construction.
    for bad_ref, pattern in (({}, "Invalid scientific state fields"),
                             ({"path": str(ref_cif), "sha256": "not-a-digest"},
                              "Scientific structure reference changed")):
        with pytest.raises(ValueError, match=pattern):
            RFD4Backend(
                python_bin=sys.executable,
                source_dir=source_dir,
                model_dir=model_dir,
                cache_dir=tmp_path / "bad_cache",
                generation={"mode": "inverse_folding", "output_kind": "sequence_only"},
                max_fixed_atom_rmsd=None,
                peptide_reference=bad_ref,
            )

    backend = RFD4Backend(
        python_bin=sys.executable,
        source_dir=source_dir,
        model_dir=model_dir,
        cache_dir=tmp_path / "cache",
        generation={"mode": "inverse_folding", "output_kind": "sequence_only"},
        max_fixed_atom_rmsd=None,
        peptide_reference=ref_spec,
    )

    class _NativePrepareValidateClient:
        def request(self, payload):
            root = Path(payload["root"])
            prep = worker.prepare(payload)
            shutil.copyfile(root / "annotated_input.cif", root / "generated.cif")
            validation = worker.validate({
                **payload,
                "peptide_reference_snapshot": prep.get("peptide_reference_snapshot"),
            })
            return {
                "member_validations": [validation],
                "provenance": {
                    "mode": "inverse_folding",
                    "structure_status": "sequence_evidence_only",
                    "effective_config": {
                        "seed": payload["request"]["seed"],
                        "hf_ckpt_path": str(model_dir),
                        "generation": {
                            "args": {
                                "inverse_folding": True,
                                "inverse_folding_method": "resampled_forward_marginal",
                            },
                        },
                    },
                },
            }

    backend._client = _NativePrepareValidateClient()
    backend._client_identity = record_digest(backend.execution_settings())

    def _make_gen_request(cif_path, *, seed):
        return GenerationRequest(
            assembly="A",
            structure_path=str(cif_path),
            chains=(ChainSpec("A", "A", "AAAA"),),
            plan=ConditionPlan(
                released=(),
                fixed_coordinates=(),
                fixed_backbone=(ResidueRef("A", 1), ResidueRef("A", 4)),
                sequence_release=(ResidueRef("A", 2), ResidueRef("A", 3)),
            ),
            seed=seed,
            mode="inverse_folding",
            output_kind="sequence_only",
        )

    stretched_src = _write_tetrapeptide_cif(tmp_path / "stretched_source.cif", stretch_c2=True)
    clean_src = _write_tetrapeptide_cif(tmp_path / "clean_source.cif", stretch_c2=False)
    stretched_req = _make_gen_request(stretched_src, seed=1)
    clean_req = _make_gen_request(clean_src, seed=2)

    repaired_out = backend.generate_sibling((stretched_req,), 0)
    clean_out = backend.generate_sibling((clean_req,), 0)
    assert not repaired_out.cache_hit
    assert not clean_out.cache_hit

    repaired_entry = Path(repaired_out.manifest_path).parent
    clean_entry = Path(clean_out.manifest_path).parent
    repaired_manifest = json.loads(Path(repaired_out.manifest_path).read_text())
    clean_manifest = json.loads(Path(clean_out.manifest_path).read_text())

    # Repaired entry snapshots peptide_reference into the cache and checksums it.
    assert (repaired_entry / "peptide_reference.cif").is_file()
    assert repaired_manifest["checksums"]["peptide_reference.cif"] == ref_spec["sha256"]
    assert set(repaired_manifest["checksums"]) == {
        "source.cif", "request.json", "annotated_input.cif", "generated.cif", "peptide_reference.cif",
    }

    # Clean entry keeps the exact 4-file legacy cache inventory with no snapshot file.
    assert not (clean_entry / "peptide_reference.cif").exists()
    assert set(clean_manifest["checksums"]) == {
        "source.cif", "request.json", "annotated_input.cif", "generated.cif",
    }

    # Replace client with a failing sentinel so replay must go exclusively through _read().
    class _MustNotInferClient:
        def request(self, payload):
            raise AssertionError("Cache replay must not invoke inference")

    backend._client = _MustNotInferClient()

    # Delete external peptide_reference: real RFD4Backend._read() must replay both entries cleanly,
    # including from a freshly constructed backend instance via read_sequence_evidence().
    ref_cif.unlink()
    repaired_hit = backend.generate_sibling((stretched_req,), 0)
    clean_hit = backend.generate_sibling((clean_req,), 0)
    assert repaired_hit.cache_hit and repaired_hit.sequences == (("A", "AAAA"),)
    assert repaired_hit.request_digest == repaired_out.request_digest
    assert clean_hit.cache_hit and clean_hit.sequences == (("A", "AAAA"),)
    assert clean_hit.request_digest == clean_out.request_digest

    fresh_backend = RFD4Backend(
        python_bin=sys.executable,
        source_dir=source_dir,
        model_dir=model_dir,
        cache_dir=tmp_path / "cache",
        generation={"mode": "inverse_folding", "output_kind": "sequence_only"},
        max_fixed_atom_rmsd=None,
        peptide_reference=ref_spec,
    )
    replayed_repaired = fresh_backend.read_sequence_evidence(
        stretched_req,
        repaired_manifest["backend_config"],
        repaired_out.request_digest,
        cache_hit=True,
        cache_session=repaired_manifest["request"]["cache_session"],
    )
    replayed_clean = fresh_backend.read_sequence_evidence(
        clean_req,
        clean_manifest["backend_config"],
        clean_out.request_digest,
        cache_hit=True,
        cache_session=clean_manifest["request"]["cache_session"],
    )
    assert replayed_repaired.sequences == (("A", "AAAA"),)
    assert replayed_clean.sequences == (("A", "AAAA"),)

    # Overwriting external peptide_reference with different content must also not break replay.
    ref_cif.write_text("data_modified\n#\n")
    assert backend.generate_sibling((stretched_req,), 0).cache_hit
    assert backend.generate_sibling((clean_req,), 0).cache_hit

    # Tampering the cached peptide_reference snapshot must be rejected by _read().
    snapshot_path = repaired_entry / "peptide_reference.cif"
    snapshot_bytes = snapshot_path.read_bytes()
    snapshot_path.write_bytes(snapshot_bytes + b"# corrupt\n")
    with pytest.raises(RuntimeError, match="Cache checksum mismatch: peptide_reference.cif"):
        backend.generate_sibling((stretched_req,), 0)

    # Forging manifest checksums for the tampered snapshot must still fail content identity binding.
    forged_manifest = dict(repaired_manifest)
    forged_manifest["checksums"] = dict(repaired_manifest["checksums"])
    forged_manifest["checksums"]["peptide_reference.cif"] = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    (repaired_entry / "manifest.json").write_text(json.dumps(forged_manifest))
    with pytest.raises(RuntimeError, match="Cache peptide reference content identity mismatch"):
        backend.generate_sibling((stretched_req,), 0)

    # Restore valid external peptide_reference and valid local snapshot bytes.
    _write_tetrapeptide_cif(ref_cif, stretch_c2=False)
    assert file_reference(ref_cif) == ref_spec
    snapshot_path.write_bytes(snapshot_bytes)

    # Removing the snapshot entry from manifest["checksums"] on a repaired cache entry must fail _read(),
    # both when the unlisted snapshot file still exists on disk and when it is deleted while external ref exists.
    manifest_without_snapshot = dict(repaired_manifest)
    manifest_without_snapshot["checksums"] = {
        k: v for k, v in repaired_manifest["checksums"].items() if k != "peptide_reference.cif"
    }
    (repaired_entry / "manifest.json").write_text(json.dumps(manifest_without_snapshot))
    assert snapshot_path.is_file()
    with pytest.raises(RuntimeError, match="manifest-declared"):
        backend.generate_sibling((stretched_req,), 0)
    snapshot_path.unlink()
    assert ref_cif.is_file()
    with pytest.raises(RuntimeError, match="manifest-declared"):
        backend.generate_sibling((stretched_req,), 0)

    # Replacing the cached snapshot with a symlink to the valid external reference must fail _read().
    (repaired_entry / "manifest.json").write_text(json.dumps(repaired_manifest))
    snapshot_path.symlink_to(ref_cif)
    with pytest.raises(RuntimeError, match="symlink"):
        backend.generate_sibling((stretched_req,), 0)

    # Restoring a regular-file snapshot makes replay succeed again.
    snapshot_path.unlink()
    snapshot_path.write_bytes(snapshot_bytes)
    assert backend.generate_sibling((stretched_req,), 0).cache_hit

    # Adding a manifest-declared snapshot to a clean entry that requires no repair must also fail _read().
    (clean_entry / "peptide_reference.cif").write_bytes(snapshot_bytes)
    clean_with_snapshot = dict(clean_manifest)
    clean_with_snapshot["checksums"] = {**clean_manifest["checksums"], "peptide_reference.cif": ref_spec["sha256"]}
    (clean_entry / "manifest.json").write_text(json.dumps(clean_with_snapshot))
    with pytest.raises(RuntimeError, match="requiring no repair"):
        backend.generate_sibling((clean_req,), 0)
