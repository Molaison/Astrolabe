"""CPU behavioral acceptance for AF3 publications and durable closure reuse.

Native AF3 result objects and deterministic model callbacks replace GPU inference;
the evaluator, archive, selectors, LossEngine, DataStore and journal remain real.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, Ligand, ProteinChain
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.design.configured_refinement import _resolved_active_config, _selected_asset_manifest
from astrolabe.design.configured_sample_confidence import (
    CONFIGURED_SAMPLE_REFERENCE_CODECS,
    ConfiguredSamplePlan,
    SampleConfidenceQuery,
    configured_sample_score_view,
)
from astrolabe.design.native_scores import (
    NATIVE_SCORES_REFERENCE_CODECS,
    restore_scores,
    snapshot_scores,
)
from astrolabe.design.store import DataStore
from astrolabe.evaluators.contract import CoordinateLabel, EvaluationRequest, SampleKey
from astrolabe.losses.confidence import plddt


@pytest.fixture(autouse=True)
def _isolated_run_owners():
    global_config.reset()
    yield
    global_config.reset()


@pytest.mark.parametrize("model_type", ["soluble_mpnn", "protein_mpnn", "ligand_mpnn"])
def test_configured_mpnn_retains_registry_defaults_and_model_files(tmp_path, model_type):
    defaults = OmegaConf.load(Path(__file__).resolve().parents[1] /
                              "config/components/mutator/LigandMPNN.yaml")
    stock_names = {
        key: value.rsplit("/", 1)[1]
        for key, value in defaults.items_ex(resolve=False) if key.startswith("checkpoint_")
    }
    replacement = tmp_path / "alias-override.pt"
    replaced_key = f"checkpoint_{model_type}"
    expected_files = {
        tmp_path / name for key, name in stock_names.items() if key != replaced_key
    } | {replacement}
    for path in expected_files:
        path.write_bytes(path.name.encode("utf-8"))

    backend = model_type.replace("_", "")
    config = OmegaConf.create({
        "seed": 17,
        "exclude_AA": "C",
        "weight_path": {"ligandmpnn": str(tmp_path)},
        "initializer": {"kind": "sequence_sampling"},
        "mutator": {
            "enabled_aliases": ["design"],
            "LigandMPNN": defaults,
            "inactive": {"checkpoint": "${weight_path.inactive}/missing.pt"},
            "mutator_terms": {"design": {
                "_type": "mpnn", "backend": backend, "model_type": model_type,
                replaced_key: str(replacement),
            }},
        },
        "stages": {"default": {"mutators": ["design"], "evaluator": []}},
    })

    resolved = _resolved_active_config(config)["mutator"]
    assert "inactive" not in resolved
    assert resolved["LigandMPNN"]["seed"] == 17
    assert resolved["LigandMPNN"]["omit_AA"] == "C"
    assert resolved["LigandMPNN"]["temperature"] == 0.3
    assert resolved["mutator_terms"]["design"][replaced_key] == str(replacement)
    for key, name in stock_names.items():
        if key != replaced_key:
            assert resolved["LigandMPNN"][key] == str(tmp_path / name)

    manifest = _selected_asset_manifest(config)
    component, = [row for row in manifest.components if row.role == "mutator:design"]
    assert (component.type, component.state) == ("mpnn", "hashed")
    assert {Path(row.path) for row in manifest.files} == expected_files
    assert all(row.role == "mutator:design" for row in manifest.files)


_STATE = "AB"
_SEED = 17
_SAMPLE_KEYS = (SampleKey("sample-0", _SEED), SampleKey("sample-1", _SEED))
_PAE = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
_LIGAND_SELECTOR = {"expression": 'ligand_atoms(names="MG", chain="B")',
                    "identity": "complex", "source": "sample"}
_MEASUREMENT_PLAN = ConfiguredSamplePlan(
    metrics=frozenset({"plddt"}),
    retain_pde_matrix=False,
    required=(("ligand_confidence", SampleConfidenceQuery.from_specs(
        _STATE, "plddt", (_LIGAND_SELECTOR,),
    )),),
    retain_coordinates=True,
)


@pytest.fixture
def af3_publication(tmp_path, monkeypatch):
    from alphafold3 import structure
    from alphafold3.model.model import InferenceResult

    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator, ResultsForSeed

    global_config.reset()
    try:
        global_config.runtime_resources.out_dir = tmp_path / "output"
        global_config.design_state.segment_manager = SegmentManager()
        global_config.design_state.protomers.update({
            "A": Protomer("A", "AC", "protein"),
            "B": Protomer("B", "MG", "ccd"),
        })
        inputs = {_STATE: Input(
            name=_STATE, rng_seeds=(_SEED,), chains=(
                ProteinChain(id="A", sequence="AC", ptms=()),
                Ligand(id="B", ccd_ids=("MG",)),
            ),
        )}
        control = SimpleNamespace(x_offset=0.0)

        def predict_structure(fold_input, **_):
            assert tuple(fold_input.rng_seeds) == (_SEED,)
            assert tuple(chain.id for chain in fold_input.chains) == ("A", "B")
            samples = []
            for index in range(2):
                native_structure = structure.from_atom_arrays(
                    name=f"sample-{index}",
                    chain_id=np.array(["A", "A", "B"], dtype=object),
                    chain_type=np.array(["polypeptide(L)", "polypeptide(L)", "non-polymer"],
                                        dtype=object),
                    res_id=np.array([1, 2, 1], dtype=np.int32),
                    res_name=np.array(["ALA", "CYS", "MG"], dtype=object),
                    atom_name=np.array(["CA", "CA", "MG"], dtype=object),
                    atom_element=np.array(["C", "C", "MG"], dtype=object),
                    atom_x=np.array([0, 4, 6 + index + control.x_offset], dtype=np.float32),
                    atom_b_factor=np.array([65, 75, 55 + 30 * index], dtype=np.float32),
                )
                samples.append(InferenceResult(
                    predicted_structure=native_structure,
                    metadata={
                        "ranking_score": 0.6 + 0.2 * index,
                        "ptm": 0.7, "iptm": 0.6, "predicted_distance_error": 3.0,
                        "has_clash": False, "fraction_disordered": 0.0,
                        "chain_pair_pae_min": np.array([[1.0, 3.0], [7.0, 9.0]]),
                        "chain_pair_iptm": np.array([[0.7, 0.6], [0.6, 0.8]]),
                        "iptm_ichain": np.array([0.7, 0.8]),
                        "iptm_xchain": np.array([0.6, 0.6]),
                        "pae_xchain": np.array([3.0, 7.0]),
                        "token_chain_ids": np.array(["A", "A", "B"]),
                        "token_res_ids": np.array([1, 2, 1]),
                        "astrolabe_single_atom_tokens": ((2, "B", 1, "MG", True),),
                        "astrolabe_reference_frame_mask": np.array([True, True, False]),
                    },
                    numerical_data={
                        "full_pae": _PAE + 10 * index,
                        "full_pde": _PAE + index,
                        "contact_probs": np.full((3, 3), 0.5, dtype=np.float32),
                    },
                ))
            return [ResultsForSeed(seed=_SEED, inference_results=samples, full_fold_input=fold_input)]

        # Replace prediction only, not the evaluator, archive, CIF or Scores writers.
        monkeypatch.setattr(AlphaFold3Evaluator, "predict_structure", staticmethod(predict_structure))
        evaluator = AlphaFold3Evaluator(model_runner=None, output_dir=tmp_path / "native")
        yield evaluator, inputs, control
    finally:
        global_config.reset()


def _capture(publication, directory, data, request_id):
    from astrolabe.design.configured_refinement import _prediction_capture

    evaluator, inputs, _ = publication
    capture = _prediction_capture(None, data, directory, request_id, None, _MEASUREMENT_PLAN)["capture"]
    return capture(evaluator, inputs, {})


def _native_records(scores):
    return {record.identity: record for owner in scores.scopes.values() for record in owner.native}


def _sample_bytes(scores, request_id):
    artifacts = {artifact.sample: artifact for artifact in scores.artifacts.samples}
    assert set(artifacts) == set(_SAMPLE_KEYS)
    records = _native_records(scores)
    assert {record.sample for record in records.values()} == set(_SAMPLE_KEYS)
    for record in records.values():
        assert record.request_id == request_id
        assert record.artifact == artifacts[record.sample]
    return {key: artifact.path.read_bytes() for key, artifact in artifacts.items()}


def _cold_restore(blob, store, directory):
    cold = DataStore(store)
    for codec in (*NATIVE_SCORES_REFERENCE_CODECS, *CONFIGURED_SAMPLE_REFERENCE_CODECS):
        cold.register(codec)
    return restore_scores(blob, cold, directory), cold


def test_capture_sample_paths_survive_scratch_and_cold_restore(tmp_path, af3_publication):
    store = tmp_path / "store"
    data = DataStore(store)
    directory = tmp_path / "capture"
    request_id = "scratch-retention"
    scores = _capture(af3_publication, directory, data, request_id)

    sample_root = directory / request_id / "sample-coordinates"
    assert list(sample_root.parent.iterdir()) == [sample_root]
    for artifact in scores.artifacts.samples:
        assert artifact.path.parent == sample_root / "state-0"
    original_bytes = _sample_bytes(scores, request_id)
    blob = snapshot_scores(scores, data)
    data.persist((blob,))

    for artifact in scores.artifacts.samples:
        artifact.path.unlink()
    restored, _ = _cold_restore(blob, store, tmp_path / "restored")
    assert _sample_bytes(restored, request_id) == original_bytes


def test_restored_measurement_keeps_native_scores_and_ligand_selector(tmp_path, af3_publication):
    store = tmp_path / "store"
    data = DataStore(store)
    request_id = "measurement"
    scores = _capture(af3_publication, tmp_path / "capture", data, request_id)
    blob = snapshot_scores(scores, data)
    data.persist((blob,))
    restored, cold = _cold_restore(blob, store, tmp_path / "restored")

    original = _native_records(scores)
    assert {"atom_plddt", "full_pae", "full_pde", "contact_probs", "reference_frame_mask",
            "chain_pair_iptm"} <= {record.metric.name for record in original.values()}
    selected_pae, = restored.confidence.read(
        "pae", _STATE, scope="residue_pair",
    ).require()
    assert selected_pae.metric.axes[0].labels == (
        CoordinateLabel("A", 1), CoordinateLabel("A", 2), CoordinateLabel("B", 1),
    )
    np.testing.assert_array_equal(selected_pae.metric.values, _PAE + 10)
    with configured_sample_score_view(restored, cold, request_id=request_id, plan=_MEASUREMENT_PLAN) as view:
        observed = _native_records(view)
        assert observed.keys() == original.keys()
        assert _sample_bytes(view, request_id) == _sample_bytes(scores, request_id)
        for identity, record in observed.items():
            expected = original[identity].metric
            assert (record.metric.unit, record.metric.axes) == (expected.unit, expected.axes)
            np.testing.assert_array_equal(record.metric.values, expected.values)

        producer, bound_request, selected = view.artifacts.selected_predictions[_STATE]
        assert (bound_request, selected) == (request_id, _SAMPLE_KEYS[1])
        for index, sample in enumerate(_SAMPLE_KEYS):
            record, = view.confidence.read(
                "pae", _STATE, sample=sample, scope="residue_pair",
                producer=producer, request_id=request_id,
            ).require()
            assert record.metric.axes[0].labels == (
                CoordinateLabel("A", 1), CoordinateLabel("A", 2), CoordinateLabel("B", 1, "MG"),
            )
            np.testing.assert_array_equal(record.metric.values[:2, :2], _PAE[:2, :2] + 10 * index)

        assert plddt(view, selector=_LIGAND_SELECTOR) == {_STATE: pytest.approx(0.70)}


def test_capture_isolates_request_coordinates(tmp_path, af3_publication):
    data = DataStore()
    directory = tmp_path / "capture"
    first = _capture(af3_publication, directory, data, "first")
    first_bytes = _sample_bytes(first, "first")

    _, _, control = af3_publication
    control.x_offset = 8.0
    second = _capture(af3_publication, directory, data, "second")
    second_bytes = _sample_bytes(second, "second")

    for scores, request_id in ((first, "first"), (second, "second")):
        assert {row.path.parent.parent for row in scores.artifacts.samples} == {
            directory / request_id / "sample-coordinates",
        }
    assert all(first_bytes[key] != second_bytes[key] for key in _SAMPLE_KEYS)
    assert _sample_bytes(first, "first") == first_bytes


def _file_revision(path):
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns, path.read_bytes()


@pytest.mark.parametrize("confidence_only", [True, False], ids=["confidence-only", "archive"])
def test_af3_sample_republication_requires_exact_bytes(tmp_path, af3_publication, confidence_only):
    evaluator, inputs, control = af3_publication
    sample_directory = tmp_path / "samples"
    sample_directory.mkdir()
    request = EvaluationRequest(inputs, request_id="repeat")
    evaluate = (evaluator.evaluate_core_for_frozen_confidence if confidence_only else evaluator.evaluate_core)

    first = evaluate(request, sample_directory=sample_directory)
    paths = tuple(sample.structure for sample in first.predictions[0].samples)
    assert paths == tuple(sample_directory / "state-0" / f"seed-{_SEED}_sample-{index}.cif"
                          for index in range(2))
    originals = [_file_revision(path) for path in paths]
    repeated = evaluate(request, sample_directory=sample_directory)
    assert tuple(sample.structure for sample in repeated.predictions[0].samples) == paths
    assert [_file_revision(path) for path in paths] == originals

    control.x_offset = 8.0
    with pytest.raises(ValueError, match="AF3 sample coordinates conflict.*seed-17_sample-0"):
        evaluate(request, sample_directory=sample_directory)
    assert [_file_revision(path) for path in paths] == originals

    control.x_offset = 0.0
    crlf = originals[0][2].replace(b"\n", b"\r\n")
    assert crlf != originals[0][2]
    paths[0].write_bytes(crlf)
    crlf_revision = _file_revision(paths[0])
    with pytest.raises(ValueError, match="AF3 sample coordinates conflict.*seed-17_sample-0"):
        evaluate(request, sample_directory=sample_directory)
    assert [_file_revision(path) for path in paths] == [crlf_revision, originals[1]]

# Durable closure comparisons exercise the native controller and real disk/journal
# owners. Only the model callbacks are deterministic CPU fixtures.
def _durable_events(monkeypatch):
    import astrolabe.design.store as store_module

    events = []
    monkeypatch.setattr(
        store_module, "event",
        lambda name, **values: events.append((name, values)),
    )
    return events


def _native_case(root, reuse, recorder=None):
    import test_native_refinement_recovery as native
    from astrolabe.core import global_config
    from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
    from astrolabe.design.legacy import LegacyContext
    from astrolabe.design.native_refinement import NativeMeasurement, NativeProposal, NativeRefinementSpec
    from astrolabe.design.runtime import Runtime
    from astrolabe.design.store import DataStore
    from astrolabe.evaluators.scores import Scores

    # Older recovery fixtures still use the retired init_const facade. Build
    # this fixture through the current typed owners, without adding a facade.
    global_config.reset()
    state = global_config.design_state
    state.segment_manager = SegmentManager()
    protomer = Protomer("A", "AC@shared", "p")
    state.protomers["A"] = protomer
    state.mutable_protomers["A"] = protomer
    recorder = recorder or native.Recorder(calls=[], loads=[])
    data = DataStore(root / "framework" / "data", reuse_durable_closures=reuse)
    context = LegacyContext()
    translation = context.capture_candidate(assemblies=("A",), data=data)
    mutator, evaluator = native.FakeMutator(), native.FakeEvaluator()

    def load(name, model):
        values = native._draw(recorder, "load_" + name)
        recorder.loads.append((name, *values))
        return model

    def propose(model, candidate, scores, **fields):
        assert model is mutator
        native._draw(recorder, "propose", seed=fields["seed"], step=fields["step"],
                     parent_id=fields["parent_id"], label=native._label(candidate))
        segment = state.segments[protomer.components[0]]
        segment.sequence = "GC" if fields["step"] % 2 else "GU"
        captured = context.capture_candidate(assemblies=("A",), state=translation.state, data=data)
        return NativeProposal(captured.candidate, native._label(captured.candidate))

    def evaluate(model, candidate, **fields):
        assert model is evaluator
        draw = native._draw(recorder, "evaluate", seed=fields["seed"],
                            step=fields["step"], proposal_id=fields["proposal_id"],
                            label=native._label(candidate), assemblies=tuple(fields["assemblies"]))
        directory = Path(fields["output"]) / "raw"
        directory.mkdir(parents=True, exist_ok=True)
        structure = directory / f"prediction_{fields['proposal_id']}.cif"
        structure.write_text(f"data_{fields['proposal_id']}\n# {native._label(candidate)}\n")
        base = np.float32(0.25 + draw[1] / 100.0)
        plddt = np.asarray([base, base + np.float32(0.25)], dtype=np.float32)
        return Scores(names=["A"], plddt={"A": [plddt]},
                      complex_paths={"A": structure},
                      per_proto_scores={"A": [plddt.astype(np.float64)]},
                      pae={"A": [np.asarray([[0., 1.], [1., 0.]], dtype=np.float32)]})

    def measure(candidate, scores, job):
        label = native._label(candidate)
        assert state.protomers["A"].mutated_sequence == label
        native._draw(recorder, "measure", evaluation_id=job.id, label=label)
        values = np.asarray(scores.plddt["A"][0], dtype=np.float32)
        return NativeMeasurement(float(values.mean()), {"label": label, "plddt": values.tolist()},
                                 str(scores.complex_paths["A"]))

    spec = NativeRefinementSpec(
        output=root / "output", seed=71, width=1, proposals_per_parent=1, max_evaluations=2,
        evaluator_alias="fake-fold", mutator_alias="fake-mutate", assemblies=("A",),
        initial_candidate=translation.candidate, context=context, translation=translation, data=data,
        load_mutator=lambda: load("mutator", mutator), load_evaluator=lambda: load("evaluator", evaluator),
        propose=propose, evaluate=evaluate, measure=measure, label=native._label, proposal_seed=native._seed,
    )
    runtime = Runtime(root=root / "framework", data=data, scientific_contract=native.CONTRACT)
    return native.Case(root, data, runtime, spec, recorder, mutator, evaluator)


def _native_output(result, case):
    from dataclasses import fields
    from astrolabe.design.native_scores import restore_scores

    records = []
    for identifier, record in result.member_items():
        restored = restore_scores(
            record.scores, case.data, case.root / "inspection" / str(identifier),
        )
        records.append({
            "id": identifier, "candidate": record.candidate,
            "label": record.label, "score": record.score,
            "metrics": result.metrics(record),
            "generation": record.generation, "parent": record.parent_id,
            "step": record.proposal_step,
            "plddt": [value.tolist() for value in restored.plddt["A"]],
            "plddt_dtypes": [str(value.dtype) for value in restored.plddt["A"]],
            "pae": [value.tolist() for value in restored.pae["A"]],
            "per_proto": [value.tolist() for value in restored.per_proto_scores["A"]],
            "structures": {name: path.read_bytes()
                           for name, path in restored.complex_paths.items()},
            "delivered_structure": Path(record.structure_path).read_bytes(),
        })
    return {
        "records": records,
        "selected": tuple((item.id, item.key, item.score) for item in result.selected),
        # Member envelope identities include the recorded absolute delivery
        # path. Compare their full decoded scientific payload above and every
        # path-independent control field here.
        "state_records": tuple(tuple((field.name, getattr(item, field.name))
                                     for field in fields(item) if field.name != "value")
                               for item in result.state.records),
        "evaluations": result.evaluations, "proposals": result.proposals,
    }


def _native_control_calls(case):
    return [(name, *draws, {key: value for key, value in fields.items() if key != "output"})
            for name, *draws, fields in case.recorder.calls
            if not name.startswith("load_")]


def _run_native_pair_member(root, reuse, *, boundary=None):
    import test_native_refinement_recovery as native

    case = _native_case(root, reuse)
    try:
        if boundary is not None:
            case.crash_after(boundary)
            with pytest.raises(RuntimeError, match="injected crash"):
                native._run(case)
            recorder = case.recorder
            case.close()
            case = _native_case(root, reuse, recorder=recorder)
            # A restarted owner must never inherit in-process durability proofs.
            assert not case.data._durable_members
        result, rng = native._run(case)
        try:
            output = _native_output(result, case)
            calls = _native_control_calls(case)
        finally:
            result.owner.shutdown()
        return output, rng, calls
    finally:
        case.close()


def test_durable_closure_paired_normal_refinement_outputs_and_rng(tmp_path, monkeypatch):
    events = _durable_events(monkeypatch)
    strict = _run_native_pair_member(tmp_path / "strict", False)
    assert not any(name == "datastore.persist.reuse" for name, _ in events)
    events.clear()
    reused = _run_native_pair_member(tmp_path / "reused", True)
    assert reused == strict
    assert reused[0]["evaluations"] == 2
    assert reused[0]["proposals"] == 1
    assert any(name == "datastore.persist.reuse" and values["served"] > 0
               for name, values in events)


@pytest.mark.parametrize("boundary", [
    "native-refinement/evaluate/0/measurement",
    "native-refinement/propose/1/proposal",
    "native-refinement/evaluate/1/prediction",
    "native-refinement/evaluate/1/score",
    "native-refinement/evaluate/1/measurement",
])
def test_durable_closure_paired_refinement_crash_recovery(tmp_path, boundary):
    baseline = _run_native_pair_member(tmp_path / "baseline", False)
    strict = _run_native_pair_member(tmp_path / "strict", False, boundary=boundary)
    reused = _run_native_pair_member(tmp_path / "reused", True, boundary=boundary)
    assert strict == reused == baseline
    assert [name for name, *_ in reused[2]].count("evaluate") == 2
    assert [name for name, *_ in reused[2]].count("propose") == 1
    assert [name for name, *_ in reused[2]].count("measure") == 2


def _closure_tree(data):
    from astrolabe.design.store import ArrayCodec, JSONCodec, design_codec

    leaf = data.put(np.asarray([1.25, 2.5], dtype=np.float32), ArrayCodec())
    metadata = data.put({"seed": 71, "sample": "native-0"}, JSONCodec())
    inner = data.put({"coordinates": leaf, "metadata": metadata}, design_codec)
    root = data.put({"raw": inner, "selected": "native-0"}, design_codec)
    return root, inner, leaf, metadata


def _closure_reader(root, reuse):
    from astrolabe.design.store import ArrayCodec, DataStore, JSONCodec, design_codec

    data = DataStore(root, reuse_durable_closures=reuse)
    for codec in (ArrayCodec(), JSONCodec(), design_codec):
        data.register(codec)
    return data


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "reopened"])
@pytest.mark.parametrize("member", [0, 2], ids=["root", "nested-array"])
@pytest.mark.parametrize("damage", ["same-size-tamper", "missing"])
def test_durable_closure_rejects_damaged_members(
    tmp_path, monkeypatch, reuse, cold, member, damage,
):
    import os
    from astrolabe.design.runtime import Runtime
    from astrolabe.design.store import BlobUnavailable

    events = _durable_events(monkeypatch)
    data = _closure_reader(tmp_path / "data", reuse)
    references = _closure_tree(data)
    root = references[0]
    data.persist((root,))
    data.persist((root,))
    if reuse:
        assert any(values["served"] == 4 for name, values in events
                   if name == "datastore.persist.reuse")
    path = data._path_for(references[member])
    original = path.read_bytes()
    status = path.stat()
    if damage == "missing":
        path.unlink()
    else:
        altered = bytearray(original)
        altered[-1] ^= 1
        path.write_bytes(altered)
        # Equal length and restored mtime must not fool an already warm proof.
        os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
    if cold:
        data = _closure_reader(data.root, reuse)
    with Runtime(root=tmp_path / "journal", data=data) as runtime:
        if damage == "missing" and not cold:
            events.clear()
            # Live, verified bytes can repair a missing member; the missing
            # member must leave the reuse path and pass full persistence again.
            runtime.save("recovered", {"raw": root})
            assert path.read_bytes() == original
            if reuse:
                assert any(values["miss"] >= 1 for name, values in events
                           if name == "datastore.persist.reuse")
        else:
            error = BlobUnavailable if damage == "missing" else ValueError
            with pytest.raises(error):
                runtime.save("damaged", {"raw": root})
            assert runtime.load("damaged") is None
            if damage != "missing":
                assert path.read_bytes() == altered


@pytest.mark.parametrize("reuse", [False, True])
def test_durable_closure_custom_codec_rechecks_references(tmp_path, reuse):
    from astrolabe.design.store import BlobUnavailable, JSONCodec

    class ChangingReferences(JSONCodec):
        children = ()

        def references(self, value):
            super().references(value)
            return self.children

    data = _closure_reader(tmp_path / "data", reuse)
    child = data.put({"value": 7}, JSONCodec())
    codec = ChangingReferences("test/changing-closure/v1")
    root = data.put({"value": 1}, codec)
    data.persist((root, child))
    codec.children = (child,)
    data._path_for(child).unlink()
    data._memory.pop(child)
    with pytest.raises(BlobUnavailable):
        data.persist((root,))


def _exit_during_closure_save(root, reuse, boundary):
    import os
    import stat
    from astrolabe.design.runtime import Runtime
    import astrolabe.design.store as store_module

    data = _closure_reader(Path(root) / "data", reuse)
    reference, *_ = _closure_tree(data)
    runtime = Runtime(root=Path(root) / "journal", data=data)
    real_fsync = store_module.os.fsync

    def cut(descriptor):
        real_fsync(descriptor)
        directory = stat.S_ISDIR(os.fstat(descriptor).st_mode)
        if (boundary == "file" and not directory) or (boundary == "directory" and directory):
            os._exit(73)

    if boundary == "before-journal":
        original_write = runtime._write

        def cut_journal(kind, name, value):
            if kind == "checkpoint":
                os._exit(73)
            original_write(kind, name, value)

        runtime._write = cut_journal
    else:
        store_module.os.fsync = cut
    runtime.save("published", {"raw": reference})
    os._exit(74)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("boundary", ["file", "directory", "before-journal"])
def test_durable_closure_process_death_keeps_partial_state_uncommitted(
    tmp_path, reuse, boundary,
):
    import multiprocessing
    from astrolabe.design.runtime import Runtime

    child = multiprocessing.get_context("spawn").Process(
        target=_exit_during_closure_save, args=(str(tmp_path), reuse, boundary),
    )
    child.start()
    child.join(timeout=30)
    try:
        assert child.exitcode == 73
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=5)
    data = _closure_reader(tmp_path / "data", reuse)
    assert not data._durable_members
    with Runtime(root=tmp_path / "journal", data=data, require_existing=True) as runtime:
        assert runtime.load("published") is None
        reference, inner, leaf, metadata = _closure_tree(data)
        runtime.save("published", {"raw": reference})
    disk = _closure_reader(data.root, reuse)
    with Runtime(root=tmp_path / "journal", data=disk, require_existing=True) as runtime:
        assert runtime.load("published") == {"raw": reference}
        assert disk.get(reference)["raw"] == inner
        assert disk.get(inner) == {"coordinates": leaf, "metadata": metadata}
        np.testing.assert_array_equal(disk.get(leaf), np.asarray([1.25, 2.5], dtype=np.float32))
        assert disk.get(metadata) == {"seed": 71, "sample": "native-0"}


def _configured_pair_member(root, reuse, monkeypatch):
    import test_configured_refinement as configured
    from astrolabe.design.repeats import RepeatRun
    from astrolabe.design.stage_manager import StageManager
    from astrolabe.evaluators.base import Evaluator
    from astrolabe.evaluators.contract import CoreExecution, EvaluatorContract
    from astrolabe.losses.base import LossEngine

    class ConfiguredEvaluator(configured._FakeEvaluator, Evaluator):
        core_contract = EvaluatorContract(frozenset(), CoreExecution.LOCAL)

    class Mutator:
        see_previous_mutations = False

        def __init__(self, alias):
            self.alias = self.name = alias

        def mutate(self, protomers, scores, runtime_config):
            del scores, runtime_config
            name = "A" if self.alias == "first" else "B"
            state = global_config.design_state
            segment_name = protomers[name].components[0]
            segment = state.segments[segment_name]
            state.segment_manager.add_mutations([(segment_name, (
                0, segment.sequence[0], configured._next_residue(segment.sequence[0]), 0.0, 1.0,
            ))], 1)

        def shutdown(self):
            pass

    class Probe(configured._Probe):
        def prepare(self, args, *, apply_initialization=True):
            import run

            self.prepare_calls += 1
            self.prepare_apply_flags.append(apply_initialization)
            state = global_config.design_state
            state.segment_manager = SegmentManager()
            resources = global_config.runtime_resources
            for name in ("out_dir", "raw_model_results_dir", "skip_complex_poses", "enable_pyrosetta"):
                setattr(resources, name, getattr(args, name))
            for name, statement in args.seqs.items():
                protomer = Protomer(name, str(statement), str(args.types[name]),
                                    getattr(args, "homologies", {}).get(name))
                state.protomers[name] = protomer
                state.mutable_protomers[name] = protomer
            return run.PreparedPipelineState(
                runtime_context=global_config.build_runtime_context(), initializer_mode="random",
                initializer_result=object() if apply_initialization else None,
            )

        def load(self, args, prepared):
            self.component_load_calls += 1
            loss = LossEngine(args.loss, runtime_context=prepared.runtime_context)
            manager = StageManager(args.stages, loss_computer=loss,
                                   runtime_context=prepared.runtime_context)
            self.evaluator = ConfiguredEvaluator(self.root, self)
            components = global_config.components
            components.loss_computer = loss
            components.stage_manager = manager
            components.mutators = {alias: Mutator(alias) for alias in args.mutator.enabled_aliases}
            components.evaluators = {"fold": self.evaluator}
            return loss, manager, {}

    global_config.reset()
    probe = Probe(root / "raw" / "models")
    configured._install_probe(monkeypatch, probe)
    raw = configured._base_config(root)
    raw["search"].pop("owner")
    raw["search"]["algorithm"] = "beam"
    raw["loss"]["loss_terms"] = {"mean_plddt": {"_type": "plddt"}}
    if reuse is not None:
        raw["search"]["execution"]["reuse_durable_closures"] = reuse
    summary = configured.run_configured_refinement(
        configured._cfg(raw), RepeatRun(index=0, total=1, seed=71, output=root / "outputs"),
    )
    expected = True if reuse is None else reuse
    assert summary["search"]["execution"]["reuse_durable_closures"] is expected
    saved = OmegaConf.load(Path(summary["out_dir"]) / "config.yaml")
    from astrolabe.design.configured_refinement import _search_settings
    assert _search_settings(saved).reuse_durable_closures is expected
    summary["out_dir"] = "<run>"
    summary["search"]["execution"].pop("reuse_durable_closures")
    for record in (*summary["evaluations"], *summary["beam"]):
        record["structure_paths"] = {name: Path(path).read_bytes()
                                      for name, path in record["structure_paths"].items()}
        if "score_evidence" in record:
            ev = dict(record["score_evidence"])
            assert Path(ev["store"]).exists()
            ev["store"] = "<store>"
            ref = dict(ev["reference"])
            assert len(ref["digest"]) == 64
            ref["digest"] = "<digest>"
            ev["reference"] = ref
            record["score_evidence"] = ev
    return summary


def test_configured_reuse_default_and_explicit_switch_reach_real_controller(tmp_path, monkeypatch):
    events = _durable_events(monkeypatch)
    strict = _configured_pair_member(tmp_path / "strict", False, monkeypatch)
    assert not any(name == "datastore.persist.reuse" for name, _ in events)
    events.clear()
    reused = _configured_pair_member(tmp_path / "reused", True, monkeypatch)
    assert any(name == "datastore.persist.reuse" and values["served"] > 0
               for name, values in events)
    default = _configured_pair_member(tmp_path / "default", None, monkeypatch)
    assert default == reused == strict


@pytest.mark.parametrize("reuse", [None, False, True], ids=["default", "strict", "reuse"])
@pytest.mark.parametrize("damage", ["tamper", "missing"])
def test_refinement_worker_applies_reuse_and_rejects_cached_receipt_damage(
    tmp_path, monkeypatch, reuse, damage,
):
    import json
    import test_refinement_worker as support
    from astrolabe.design import refinement_worker as worker
    from astrolabe.design.runtime import OutcomeUnknown
    from astrolabe.evaluators.registry import EvaluatorRegistry
    from astrolabe.evaluators.scores import Scores
    from astrolabe.evaluators.base import Evaluator as CoreEvaluator
    from astrolabe.evaluators.contract import CoreExecution, EvaluatorContract

    class Evaluator(support._Evaluator, CoreEvaluator):
        core_contract = EvaluatorContract(frozenset(), CoreExecution.LOCAL)

        def evaluate(self, inputs, runtime_config):
            sequences = {name: [chain.sequence for chain in fold.chains]
                         for name, fold in inputs.items()}
            self.calls.append(sequences)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            content = json.dumps(sequences, sort_keys=True)
            (self.output_dir / "confidence.json").write_text(content)
            structure = Path(global_config.runtime_resources.out_dir) / "structures" / "sample.cif"
            structure.parent.mkdir(parents=True, exist_ok=True)
            structure.write_text(content)
            return Scores(names=list(inputs),
                          plddt={name: [np.asarray([0.25, 0.5], dtype=np.float32)] for name in inputs},
                          complex_paths={next(iter(inputs)): structure})

    global_config.reset()
    monkeypatch.setattr(worker, "_WORKER", None)
    calls = []
    support._install(monkeypatch, calls)
    monkeypatch.setitem(
        EvaluatorRegistry._registry, "worker_fake",
        lambda term_conf, *, alias, raw_model_results_dir, oligo_names, evaluator_conf:
            Evaluator(Path(raw_model_results_dir) / "fake", calls),
    )
    config = OmegaConf.create(support._config())
    config.initializer = {"kind": "sequence_sampling", "sampling": {"method": "random"}}
    if reuse is not None:
        config.search = {"execution": {"reuse_durable_closures": reuse}}
    args = (OmegaConf.to_yaml(config), str(tmp_path / "data"),
            support.ASSEMBLIES, support.STATE, str(tmp_path / "worker"))
    try:
        worker.initialize(*args, role="prediction")
        owner = worker._WORKER
        assert owner.data.reuse_durable_closures is (True if reuse is None else reuse)
        assert calls == []
        task = support._task((owner, calls, args))
        receipt = worker.execute(task)
        assert len(calls) == 1
        assert worker.read_raw_receipt(owner.data.root, owner.root, task) == receipt
        reference = worker._blob(receipt["raw_scores"])
        assert reference in owner.data._memory
        path = owner.data._path_for(reference)
        if damage == "tamper":
            contents = path.read_bytes()
            path.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
        else:
            path.unlink()
        # Reentry must use the fresh disk verifier even while the worker has
        # the original envelope and its closure in memory. Unknown is fenced.
        with pytest.raises(OutcomeUnknown, match="incomplete worker receipt"):
            worker.execute(task)
        assert len(calls) == 1
    finally:
        if worker._WORKER is not None:
            worker._WORKER.shutdown()
            worker._WORKER.finalizer.cancel()
            worker.atexit.unregister(worker._WORKER.shutdown)
        global_config.reset()
