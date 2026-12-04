"""CPU-only contracts for bounded whole-sequence candidates and their layout."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, ProtomerTypes, Segment, SegmentManager
from astrolabe.design.legacy import (
    LegacyContext, UnsupportedLegacyState, resolve_legacy_index_map,
    restore_native_sequence, translate_legacy_state,
)
from astrolabe.design.native_mutation import NativeMutationOperation, UnsupportedNativeMutation
from astrolabe.design.store import DataStore, JSONCodec, design_codec
from astrolabe.design.types import (
    Assignment, Chemical, Domain, Polymer, Proposal, Sample,
    key_for, make_candidate, make_system, manifest,
)
from astrolabe.mutators.rfd4_types import ChainSpec, GeneratedStructure, GenerationResult


@pytest.fixture(autouse=True)
def clean_globals():
    global_config.reset()
    for name in ("segments", "protomers", "mutable_protomers", "named_files"):
        global_config.init_const(name, {})
    global_config.init_const("segment_manager", SegmentManager())
    yield
    global_config.reset()


def state(*, bounds=(2, 8)):
    protein = Protomer("A", "ACDE", "p")
    ligand = Protomer("L", "+CFF", "c")
    global_config.protomers.update(A=protein, L=ligand)
    global_config.mutable_protomers.update(A=protein)
    segment = global_config.segments["A_1"]
    segment.length_bounds = bounds
    data, context = DataStore(), LegacyContext()
    translation = context.capture_candidate(assemblies=("AL",), data=data)
    return SimpleNamespace(protein=protein, segment=segment, data=data, context=context,
                           translation=translation, manager=global_config.segment_manager)


def edit(s, sequence, *, base=None):
    return s.translation.system.edit(base or s.translation.candidate,
        (Assignment("A_1", Polymer("protein", tuple(sequence), ())),), data=s.data)


def capture(s):
    return translate_legacy_state(assemblies=("AL",), data=s.data)


def assert_layout(s, sequence):
    assert s.protein.sequence == sequence
    assert s.protein.components_slices == [slice(0, len(sequence))]
    assert s.protein.mutable_mask.tolist() == [True] * len(sequence)
    assert len(s.protein.tied_positions_dict) == len(sequence)
    assert s.protein.ptm_dict == {}


@pytest.mark.parametrize("sequence", ["A", "ACDEFGHIK", "ACX", "AC[SEP]", ""])
def test_out_of_bounds_and_noncanonical_proposals_do_not_change_pending(sequence):
    s = state()
    s.segment.stage_sequence("ACDEF")
    with pytest.raises(ValueError):
        s.segment.stage_sequence(sequence)
    assert s.segment.pending_sequence == "ACDEF"
    with pytest.raises(ValueError):
        edit(s, sequence)
    assert_layout(s, "ACDE")


@pytest.mark.parametrize("attribute,value", [
    ("length_bounds", None), ("is_fixed", True), ("ptm_dict", {1: "SEP"}),
    ("type", ProtomerTypes.RNA), ("mutations", [(0, "A", "G", 0., 0.)]),
])
def test_stage_sequence_requires_explicit_mutable_unmodified_protein(attribute, value):
    segment = Segment("ACDE", {}, length_bounds=(2, 8))
    setattr(segment, attribute, value)
    with pytest.raises(ValueError):
        segment.stage_sequence("ACDEF")
    assert segment.pending_sequence is None
    assert segment.sequence == "ACDE"


def test_fixed_length_activation_restores_initial_assignment_from_changed_live_state():
    s = state(bounds=None)
    initial = s.translation.candidate
    s.segment.sequence = "GHIK"
    s.manager.refresh_protomers()
    with s.context.activate(initial, translation=s.translation, data=s.data):
        assert s.protein.sequence == "ACDE"
    assert s.protein.sequence == "GHIK"


@pytest.mark.parametrize("boundary", ["fixed", "ptm", "locked", "homology", "shared", "multisegment", "repeat", "smiles"])
def test_translation_rejects_unsupported_variable_topology(boundary):
    s = state()
    assemblies = ("AL",)
    if boundary == "fixed":
        s.segment.is_fixed = True
    elif boundary == "ptm":
        s.segment.ptm_dict = {1: "SEP"}
    elif boundary == "locked":
        s.protein.add_locked_positions([1])
    elif boundary == "homology":
        s.protein._homology = {"unpairedMsa": ">query\nACDE\n"}
    elif boundary in {"shared", "multisegment"}:
        s.protein.components.append("A_1")
    elif boundary == "repeat":
        assemblies = ("AAL",)
    elif boundary == "smiles":
        global_config.segments["L_1"].type = ProtomerTypes.SMILES
    with pytest.raises(UnsupportedLegacyState):
        translate_legacy_state(assemblies=assemblies, data=s.data)


def test_mutation_context_rejects_reconstruction_before_invoking_owner():
    state()
    operation = SimpleNamespace(mutation_context=object())
    with pytest.raises(UnsupportedNativeMutation, match="substitution-only"):
        NativeMutationOperation._validate_context_representability(operation)


def test_rfd4_generated_evaluator_grow_accept_shrink_reject_next_accepted_input(tmp_path, monkeypatch):
    """Exercise real preparation, pending sequences, publication and evaluator input."""
    from dataclasses import asdict
    import json
    from pathlib import Path

    from Bio.PDB import Atom, Chain, MMCIFIO, Model, Residue, Structure
    from Bio.SeqUtils import seq3

    from astrolabe.design.generated_structure import publish_generated_structure
    from astrolabe.evaluators.generated_structure import GeneratedStructureEvaluator
    from astrolabe.mutators import rfd4_backend, rfd4_feedback
    from astrolabe.mutators.rfd4 import RFD4Mutator, structure_sequences
    from astrolabe.mutators.rfd4_reconstruction import read_motif_lineage
    from astrolabe.utils.base import construct_standard_input

    def write_structure(path, sequence, shift=0.):
        structure = Structure.Structure("cpu-fixture")
        model = Model.Model(0)
        structure.add(model)
        for chain_id in ("A", "B"):
            chain = Chain.Chain(chain_id)
            model.add(chain)
            residues = list(enumerate(sequence, 1)) if chain_id == "A" else [(1, "CFF")]
            for position, token in residues:
                ligand = chain_id == "B"
                residue = Residue.Residue(("H_CFF" if ligand else " ", position, " "),
                    "CFF" if ligand else seq3(token).upper(), " ")
                chain.add(residue)
                name = "C1" if ligand else "CA"
                residue.add(Atom.Atom(name, np.array([position * 3.8, 6. if ligand else 0., shift]),
                    0., 1., " ", f" {name:3}", position, element="C"))
        writer = MMCIFIO()
        writer.set_structure(structure)
        writer.save(str(path))
        return path

    class FakeBackend:
        def __init__(self, **kwargs):
            self.generation = kwargs["generation"]
            self.inputs = []
            self.outputs = []

        def fingerprint(self):
            return {"fixture": "cpu-variable-length-v1"}

        def generate(self, request):
            source = Path(request.structure_path)
            self.inputs.append((source.read_bytes(), request.chains,
                                read_motif_lineage(source)))
            sequence = ("ACDEFG", "AC", "GHIKL")[len(self.inputs) - 1]
            directory = tmp_path / f"backend-round-{len(self.inputs)}"
            directory.mkdir()
            output = write_structure(directory / "generated.cif", sequence, float(len(self.inputs)))
            annotated = directory / "annotated.cif"
            annotated.write_bytes(source.read_bytes())
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            metadata = directory / "manifest.json"
            metadata.write_text(json.dumps({
                "request": asdict(request), "checksums": {"generated.cif": digest},
                "validation": {"motif_mapping": []},
            }))
            generated = GeneratedStructure(str(output), str(annotated), str(metadata),
                (("A", sequence), ("B", "CFF")), key_for(asdict(request)).digest, digest, False)
            self.outputs.append(generated)
            return generated

        def shutdown(self):
            pass

    feedback_inputs = []

    def analyze_interface(path, binder_chains, target_chains, **kwargs):
        feedback_inputs.append(Path(path).read_bytes())
        return SimpleNamespace(binder_chains=tuple(binder_chains), residues=(),
                               interfacial_hbonds=(), polar_atoms=())

    monkeypatch.setattr(rfd4_backend, "RFD4Backend", FakeBackend)
    monkeypatch.setattr(rfd4_feedback, "analyze_interface", analyze_interface)
    s = state(bounds=None)
    mutator = RFD4Mutator(assembly="AL", binder_chains=["A"], target_chains=["B"],
        python_bin="unused", source_dir="unused", model_dir="unused", cache_dir="unused",
        generation={"mode": "inpaint"}, position_selector="None",
        feedback={"enabled": True, "reconstruction": {"length_min": 2, "length_max": 8}})
    mutator.declare_variable_topology()
    initial = capture(s)
    source = write_structure(tmp_path / "initial.cif", "ACDE")
    evaluator = GeneratedStructureEvaluator(initial_structures={"AL": source})
    accepted_scores = evaluator.evaluate(construct_standard_input(["AL"], 17), {"step": 0})
    accepted_bytes, accepted_sequence = source.read_bytes(), "ACDE"
    round_one_bytes = None
    published = []

    for step, (sequence, accept) in enumerate((("ACDEFG", True), ("AC", False), ("GHIKL", True)), 1):
        previous = capture(s)
        runtime = {"step": step, "seed": 17}
        if step == 2:
            prepared = mutator.prepare_native_mutation(global_config.mutable_protomers, accepted_scores, runtime)
            result = mutator.mutate_prepared(prepared, global_config.mutable_protomers, accepted_scores, runtime)
        else:
            result = mutator.mutate(global_config.mutable_protomers, accepted_scores, runtime)
        assert isinstance(result, GenerationResult)
        assert result.chains[0].sequence == accepted_sequence
        assert s.segment.pending_sequence == sequence
        assert s.segment.mutations in (None, [])
        assert s.protein.mutated_sequence == sequence
        assert_layout(s, accepted_sequence)
        assert capture(s).candidate == previous.candidate
        source_bytes, chains, lineage = mutator.backend.inputs[-1]
        assert source_bytes == accepted_bytes
        assert chains[0].sequence == accepted_sequence
        assert chains[1].sequence == "CFF" and lineage == {}
        assert feedback_inputs[-1] == accepted_bytes
        if step == 3:
            assert source_bytes == round_one_bytes
            assert source_bytes != Path(mutator.backend.outputs[1].structure_path).read_bytes()
            assert chains[0].sequence == "ACDEFG"

        attempt = f"{step}:rfd4"
        index = publish_generated_structure(result, tmp_path / "published", attempt=attempt)
        published.append(index)
        generated_path = index.parent / "rfd4.generated.cif"
        assert read_motif_lineage(generated_path) == {}
        assert structure_sequences(generated_path, result.chains) == {"A": sequence, "B": "CFF"}
        runtime["generated_structure_records"] = {"AL": {
            "step": step, "attempt": attempt, "index_path": str(index),
            "request_digest": result.generated.request_digest,
            "structure_digest": result.generated.structure_digest,
        }}
        proposed_scores = evaluator.evaluate(construct_standard_input(["AL"], 17), runtime)
        assert proposed_scores.complex_paths["AL"].read_bytes() == generated_path.read_bytes()
        if accept:
            s.manager.apply_mutations()
            accepted_scores = proposed_scores
            accepted_sequence, accepted_bytes = sequence, generated_path.read_bytes()
            if step == 1:
                round_one_bytes = accepted_bytes
        else:
            s.manager.clear_mutations()
            assert capture(s).candidate == previous.candidate
            assert accepted_scores.complex_paths["AL"].read_bytes() == round_one_bytes
            assert accepted_sequence == "ACDEFG"
        assert s.segment.pending_sequence is None
        assert_layout(s, accepted_sequence)
        assert capture(s).system == initial.system
    assert len(mutator.backend.inputs) == len(published) == 3
    assert_layout(s, "GHIKL")
    assert source.read_bytes() == mutator.backend.inputs[0][0]
    mutator.shutdown()
