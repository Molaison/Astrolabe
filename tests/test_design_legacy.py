from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design import runtime as design_runtime
from astrolabe.design import legacy as design_legacy
from astrolabe.design.legacy import (
    LegacyContext,
    UnsupportedLegacyState,
    translate_legacy_state,
)
from astrolabe.design.native_scores import (
    invalidate_evidence_projection,
    project_evidence_dependencies,
    standard_scores_to_evidence,
    validate_evidence_rebind,
)
from astrolabe.design.measurements import ImmutableMeasurementView
from astrolabe.design.store import ArrayCodec, DataStore, JSONCodec
from astrolabe.design.types import (
    Assignment,
    Axis,
    Evidence,
    SequenceEntity,
    Reduction,
    Sample,
    key_for,
    manifest,
)
from astrolabe.evaluators.scores import Scores


@pytest.fixture(autouse=True)
def clean_legacy_globals():
    global_config.reset()
    global_config.design_state.segments = {}
    global_config.design_state.protomers = {}
    global_config.design_state.mutable_protomers = {}
    global_config.initializer_state.named_files = {}
    global_config.design_state.segment_manager = SegmentManager()
    yield
    global_config.reset()


def add_protomer(name: str, statement: str, kind: str = "p"):
    protomer = Protomer(name, statement, kind)
    global_config.design_state.protomers[name] = protomer
    return protomer


def sample(index: str = "0") -> Sample:
    return Sample(
        protocol=key_for("protocol"),
        replicate="replicate-1",
        seed=17,
        index=index,
    )




def test_molecule_ptm_fixed_locks_and_chemical_metadata_survive_round_trip():
    protein = add_protomer("A", "+AC")
    rna = add_protomer("R", "AU", "r")
    dna = add_protomer("D", "AC", "d")
    ligand = add_protomer("L", "CCO", "s")
    protein_segment = global_config.design_state.segments[protein.components[0]]
    protein_segment.ptm_dict = {1: "PHOS"}
    protein.add_locked_positions([0])
    data = DataStore()

    translation = translate_legacy_state(
        assemblies=("ARDL",),
        data=data,
    )

    assignments = {
        assignment.variable: assignment.value
        for assignment in translation.candidate.assignments
    }
    assert assignments["A_1"] == SequenceEntity(
        "protein", ("A", "C"), ((1, "PHOS"),)
    )
    assert assignments["R_1"].kind == "rna"
    assert assignments["D_1"].kind == "dna"
    assert assignments["L_1"].__class__.__name__ == "Chemical"
    assert translation.system.domains[0].fixed_tokens == (0, 1)

    chemical_codec = JSONCodec("astrolabe.legacy.chemical/v1")
    payload = data.get(assignments["L_1"].graph, chemical_codec)
    assert payload["kind"] == "smiles"
    assert payload["value"] == "CCO"
    assert payload["is_fixed"] is True

    topology = data.get(
        translation.system.topology,
        JSONCodec("astrolabe.legacy.topology/v1"),
    )
    assert topology["protomers"]["A"]["locked_positions"] == [0]

    # The same Candidate assignments restore the mutable global state exactly.
    context = LegacyContext()
    context.apply_candidate(translation.candidate, translation=translation, data=data)
    assert global_config.design_state.segments[protein.components[0]].sequence == "AC"
    assert global_config.design_state.segments[protein.components[0]].ptm_dict == {1: "PHOS"}
    assert global_config.design_state.segments[rna.components[0]].type.name == "RNA"
    assert global_config.design_state.segments[dna.components[0]].type.name == "DNA"




def test_activation_rolls_back_after_exception_and_serializes_global_owner():
    add_protomer("A", "AC")
    data = DataStore()
    context = LegacyContext()
    translation = context.capture_candidate(assemblies=("A",), data=data)
    proposed = translation.system.edit(
        translation.candidate,
        (Assignment("A_1", SequenceEntity("protein", ("G", "G"), ())),),
        data=data,
    )

    with pytest.raises(RuntimeError, match="synthetic failure"):
        with context.activate(proposed, translation=translation, data=data):
            assert global_config.design_state.segments["A_1"].sequence == "GG"
            raise RuntimeError("synthetic failure")
    assert global_config.design_state.segments["A_1"].sequence == "AC"

    assert design_legacy._LEGACY_OWNER is design_runtime._SCIENTIFIC_OWNER
    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    errors = []
    first_context = LegacyContext()
    second_context = LegacyContext()

    def own_first():
        try:
            with first_context.activate():
                entered.set()
                assert release.wait(5)
        except BaseException as error:
            errors.append(error)

    def own_second():
        try:
            with second_context.activate():
                second_entered.set()
        except BaseException as error:
            errors.append(error)

    first = threading.Thread(target=own_first)
    second = threading.Thread(target=own_second)
    first.start()
    assert entered.wait(5)
    second.start()
    assert not second_entered.wait(0.1)
    release.set()
    first.join(5)
    second.join(5)
    assert not errors
    assert not first.is_alive() and not second.is_alive()
    assert second_entered.is_set()






def test_variable_edit_invalidates_each_coupled_assembly_only():
    add_protomer("A", "AC")
    add_protomer("B", "GT")
    data = DataStore()
    translation = translate_legacy_state(
        assemblies=("A", "B", "AB"),
        data=data,
    )
    evidence = Evidence(
        identity=key_for("evidence"),
        evaluated_candidate=translation.candidate.identity,
        artifacts=(),
        measurements=(),
        inputs=manifest(()),
    )
    projection = project_evidence_dependencies(
        evidence,
        translation.system,
        translation.candidate,
        assemblies=("A", "B", "AB"),
    )
    edited = translation.system.edit(
        translation.candidate,
        (Assignment("A_1", SequenceEntity("protein", ("G", "C"), ())),),
        data=data,
    )

    validity = invalidate_evidence_projection(
        projection,
        translation.system,
        edited,
    )
    assert {item.assembly: item.status for item in validity} == {
        "A": "invalid",
        "AB": "invalid",
        "B": "reference",
    }
    assert validate_evidence_rebind(
        projection, "B", translation.system, edited
    ).status == "reference"
    with pytest.raises(ValueError, match="changed variable dependencies"):
        validate_evidence_rebind(projection, "A", translation.system, edited)
    with pytest.raises(ValueError, match="changed variable dependencies"):
        validate_evidence_rebind(projection, "AB", translation.system, edited)


def test_mixed_nonfinite_array_keeps_repeated_chain_axes_and_raw_snapshot():
    add_protomer("A", "AC")
    shared = global_config.design_state.segments["A_1"]
    global_config.design_state.segments["shared"] = shared
    add_protomer("B", "shared")
    data = DataStore()
    translation = translate_legacy_state(assemblies=("AAB",), data=data)
    raw = np.asarray([0.91, np.nan, 0.73, 0.82, 0.67, 0.94], dtype=np.float32)
    original = raw.copy()
    scores = Scores(
        names=["AAB"],
        plddt={"AAB": [raw]},
        complex_paths={},
    )
    quantity = "legacy.Scores.per_residue.plddt.AAB.view_0"
    unlabelled = standard_scores_to_evidence(
        scores, translation.system, translation.candidate, data
    )
    unlabelled_measurement = next(item for item in unlabelled.measurements if item.quantity == quantity)
    assert unlabelled_measurement.axes[0].kind == "unmapped_position"
    unlabelled_map = data.get(
        unlabelled_measurement.axes[0].index_map, JSONCodec("astrolabe.legacy.index-map/v1")
    )
    assert unlabelled_map["labels"] is None

    # Confidence axes require producer-declared physical chain/residue labels.
    scores.residue_order = {"AAB": (
        ("A", 1), ("A", 2), ("B", 1), ("B", 2), ("C", 1), ("C", 2),
    )}

    evidence = standard_scores_to_evidence(
        scores,
        translation.system,
        translation.candidate,
        data,
    )
    measurement = next(
        item
        for item in evidence.measurements
        if item.quantity == quantity
    )
    values = data.get(measurement.values, ArrayCodec())
    mask = data.get(measurement.valid_mask, ArrayCodec())
    index_map = data.get(
        measurement.axes[0].index_map,
        JSONCodec("astrolabe.legacy.index-map/v1"),
    )

    assert measurement.missing == "partial"
    assert values.dtype == np.float32
    assert values.shape == (6,)
    np.testing.assert_array_equal(values, original)
    np.testing.assert_array_equal(
        mask,
        np.asarray([True, False, True, True, True, True]),
    )
    assert measurement.axes[0].kind == "residue"
    assert index_map["schema"] == "astrolabe.score.native-axis/v1"
    assert [entry["chain"] for entry in index_map["labels"]] == [
        "A",
        "A",
        "B",
        "B",
        "C",
        "C",
    ]
    assert [entry["position"] for entry in index_map["labels"]] == [1, 2, 1, 2, 1, 2]
    first_copy, second_copy, third_copy = translation.system.occurrences
    assert [copy.chain for copy in (first_copy, second_copy, third_copy)] == ["A", "B", "C"]
    assert measurement.subjects[0].occurrences == (
        first_copy.identity, second_copy.identity, third_copy.identity,
    )
    assert first_copy.identity != second_copy.identity
    assert first_copy.variable == second_copy.variable
    assert second_copy.variable == third_copy.variable
    assert len(
        {
            first_copy.identity,
            second_copy.identity,
            third_copy.identity,
        }
    ) == 3
    np.testing.assert_array_equal(raw, original)
