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

        def fingerprint(self):
            return {"weights": hashlib.sha256(weights.read_bytes()).hexdigest(),
                    "software": hashlib.sha256(software.read_bytes()).hexdigest()}

        def _generate_native(self, request: GenerationRequest) -> GeneratedStructure:
            self.calls.append(request)
            sequences = {chain.chain: list(chain.sequence) for chain in request.chains}
            for site in request.plan.released:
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

