"""CPU behavior at RNA preparation, Beam and read-only finalization entries.

Native model constructors are replaced with bounded CPU components. Source and
asset manifests, Candidate/Score persistence and shared Beam control are real;
these checks make no claim about native AF3/NA-MPNN inference.
"""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import random
import shutil
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from omegaconf import OmegaConf, open_dict
import pytest

from astrolabe.design.repeats import RepeatRun
from astrolabe.design.runtime import ContractConflict, Runtime
from astrolabe.design.store import DataStore, design_codec
from astrolabe.design.beam.rna_beam import execution_plan_settings, run_configured_refinement
from astrolabe.design.beam.rna_prepared import (
    RNA_PREPARED_CODEC, RNA_PROVENANCE_CODEC, prepared_index, read_rna_prepared,
)


@pytest.fixture
def rna_cpu(tmp_path, monkeypatch):
    from astrolabe.core import global_config
    from astrolabe.evaluators.scores import Scores, ScoreArtifact
    import astrolabe.evaluators.utils as evaluator_utils
    import astrolabe.mutators.base as mutator_base

    model_dir = tmp_path / "models" / "alphafold3"
    model_dir.mkdir(parents=True)
    (model_dir / "af3.bin").write_bytes(b"CPU asset fixture")
    checkpoint = tmp_path / "models" / "nampnn.pt"
    checkpoint.write_bytes(b"CPU asset fixture")
    repo = tmp_path / "nampnn-source"
    repo.mkdir()
    (repo / "model.py").write_text("MODEL = 'CPU provenance fixture'\n")
    cfg = OmegaConf.create(dict(
        seqs={"A": ("ACGU" * 21 + "ACG") + "@shared"}, types={"A": "rna"},
        homologies={}, oligo=["AAAA"], structure_start=None, exclude_AA=[],
        search=dict(algorithm="rna_beam", width=2, proposals_per_parent=3,
                    max_evaluations=4, measurement="confidence", initialization="configured"),
        evaluator=dict(evaluator_terms={"AF3": dict(
            _type="alphafold3", num_seeds=1, num_samples=2, execution_mode="in_process",
        )}, alphafold3=dict(model_dir=str(model_dir))),
        mutator=dict(mutator_terms={"MPNN": dict(_type="nampnn")},
                     NAMPNN=dict(checkpoint=str(checkpoint), repo_path=str(repo))),
    ))
    package = tmp_path / "runtime-source" / "alphafold3"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# CPU provenance fixture, no model\n")
    converters = package / "constants" / "converters"
    converters.mkdir(parents=True)
    (package / "constants" / "__init__.py").write_text("")
    (converters / "__init__.py").write_text("")
    for name in ("ccd.pickle", "chemical_component_sets.pickle"):
        (converters / name).write_bytes(b"CPU fixture; not used by native inference")
    module = ModuleType("alphafold3")
    module.__path__ = [str(package)]
    module.__spec__ = importlib.util.spec_from_file_location(
        "alphafold3", package / "__init__.py",
        submodule_search_locations=[str(package)],
    )
    monkeypatch.setitem(sys.modules, "alphafold3", module)
    for name in ("alphafold3.constants", "alphafold3.constants.converters"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv("ASTROLABE_MODEL_PROVIDERS", raising=False)
    monkeypatch.delenv("ASTROLABE_MODEL_EXECUTION", raising=False)
    output = tmp_path / "rna-run"
    observed = dict(constructors=[], constructor_config_exists=[], shutdowns=[],
                    proposals=[0], evaluations=[], order=[])

    class Mutator:
        def __init__(self):
            self.runner = SimpleNamespace(batch_size=None, number_of_batches=None,
                                          extra_args={}, job_name=None)
            self.position_selector = self.max_mutations_per_proto = None

        def mutate(self, protomers, scores, runtime_config):
            position = observed["proposals"][0]
            observed["proposals"][0] += 1
            observed["order"].append(("propose", position))
            segment = global_config.design_state.segments["shared"]
            token = next(item for item in "ACGU" if item != segment.sequence[position])
            segment.sequence = segment.sequence[:position] + token + segment.sequence[position + 1:]
            random.random()
            np.random.random()

        def shutdown(self):
            observed["shutdowns"].append("mutator")

    class Evaluator:
        def evaluate(self, inputs, runtime_config):
            step = global_config.current_run_state.step
            observed["evaluations"].append(step)
            observed["order"].append(("evaluate", step))
            assembly = next(iter(inputs))
            assert len(inputs[assembly].chains) == 4
            paths = tuple(output / "raw_model_results" / f"{step}-{index}.cif" for index in range(2))
            for index, path in enumerate(paths):
                path.write_text(f"CPU coordinate fixture {step}/{index}\n")
            scores = Scores(names=[assembly], plddt={assembly: [
                np.asarray([0.4 + step / 10, 0.6 + step / 10], dtype=np.float32),
                np.asarray([0.5 + step / 10, 0.7 + step / 10], dtype=np.float32),
            ]}, complex_paths={assembly: paths[0]})
            # Two coordinates with unknown sample identity stay two unknown
            # artifacts, even though there are also two pLDDT rows.
            scores.artifacts.samples = tuple(ScoreArtifact(assembly, path, None, None, None)
                                             for path in paths)
            return scores

        def shutdown(self):
            observed["shutdowns"].append("evaluator")

    def construct(kind, alias, cls):
        observed["constructors"].append(kind)
        observed["constructor_config_exists"].append((output / "04_config.yaml").is_file())
        return {alias: cls()}

    monkeypatch.setattr(mutator_base, "build_mutators",
                        lambda *a, **k: construct("mutator", "MPNN", Mutator))
    monkeypatch.setattr(evaluator_utils, "construct_evaluators",
                        lambda *a, **k: construct("evaluator", "AF3", Evaluator))
    yield cfg, output, observed
    for name in ("alphafold3.constants", "alphafold3.constants.converters"):
        sys.modules.pop(name, None)
    global_config.reset()


def _run(cfg, output):
    return run_configured_refinement(
        cfg, RepeatRun(index=0, total=1, seed=71, output=output),
    )


def test_prepare_persists_effective_selection_and_reads_without_runtime(rna_cpu, monkeypatch):
    cfg, output, observed = rna_cpu
    repo = output.parent / "selected-nampnn"
    checkpoint = repo / "models" / "design_model" / "s_19137.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"selected default checkpoint")
    (repo / "selected.py").write_text("SELECTED = True\n")
    with open_dict(cfg):
        cfg.search.prepare_only = True
        cfg.mutator.NAMPNN.repo_path = str(output.parent / "unused-repository")
        cfg.mutator.NAMPNN.checkpoint = None
        cfg.mutator.mutator_terms.MPNN.repo_path = str(repo)
        # Factories resolve against the original root, before selected-stage
        # projection adds its identity-only fields.
        cfg.evaluator.evaluator_terms.AF3.num_samples = "${search.width}"
    result = _run(cfg, output)
    assert result["state"] == "prepared"
    assert result["evaluations"] == result["proposals"] == 0
    assert observed["constructors"] == []
    assert not (output / "01_evaluations.jsonl").exists()
    assert not (output / "03_final_beam.json").exists()
    prepared, provenance, candidate = read_rna_prepared(output)
    assert prepared.protocol == provenance.protocol
    selected = provenance.selected_components
    assert selected["mutator"]["defaults"]["repo_path"] == str(repo)
    assert selected["mutator"]["defaults"]["checkpoint"] == str(checkpoint)
    assert selected["evaluator"]["defaults"]["num_samples"] == 2
    assert any(item.role.startswith("runtime/alphafold3") for item in provenance.sources)
    assert provenance.assets["complete"]
    assert OmegaConf.load(output / "04_config.yaml").search.prepare_only

    def forbidden(*args, **kwargs):
        pytest.fail("cold provenance reader constructed a Runtime or inspected live sources")

    monkeypatch.setattr(Runtime, "__init__", forbidden)
    import astrolabe.design.beam.rna_beam as rna
    monkeypatch.setattr(rna, "_rna_provenance", forbidden)
    shutil.rmtree(repo)
    shutil.rmtree(output.parent / "runtime-source")
    shutil.rmtree(output.parent / "models")
    (output / "04_config.yaml").unlink()
    before = random.getstate(), np.random.get_state()
    restored = read_rna_prepared(output)
    assert restored == (prepared, provenance, candidate)
    assert random.getstate() == before[0]
    after = np.random.get_state()
    assert after[0] == before[1][0] and np.array_equal(after[1], before[1][1])
    assert after[2:] == before[1][2:]


@pytest.mark.parametrize("failure", ["index", "protocol", "candidate", "rng"])
def test_cold_reader_rejects_incomplete_prepared_closure(rna_cpu, failure):
    cfg, output, _ = rna_cpu
    cfg.search.prepare_only = True
    _run(cfg, output)
    prepared, _, _ = read_rna_prepared(output)
    if failure == "index":
        prepared_index(output).unlink()
        with pytest.raises(ContractConflict, match="missing.*legacy"):
            read_rna_prepared(output)
        return
    data = DataStore(output / ".framework" / "data")
    data.register(design_codec)
    data.register(RNA_PREPARED_CODEC)
    data.register(RNA_PROVENANCE_CODEC)
    if failure == "protocol":
        from astrolabe.design.types import key_for
        prepared = replace(prepared, protocol=key_for("conflicting protocol"))
    else:
        wrong = data.put("not a Candidate or RNG state", design_codec)
        prepared = replace(prepared, **{"candidate" if failure == "candidate" else "rng_after": wrong})
    reference = data.put(prepared, RNA_PREPARED_CODEC)
    data.persist((reference,))
    index = json.loads(prepared_index(output).read_text())
    index["prepared"] = dict(identity=reference.identity.digest, codec=reference.codec)
    prepared_index(output).write_text(json.dumps(index))
    with pytest.raises(ContractConflict, match="protocol|candidate|RNG"):
        read_rna_prepared(output)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_public_proposal_batch_reaches_beam_without_forging_score_identity(
    rna_cpu, monkeypatch, batch_size,
):
    import astrolabe.design.beam.rna_beam as rna
    from astrolabe.design.branching import BranchingPolicy

    cfg, output, observed = rna_cpu
    cfg.search.proposal_batch_size = batch_size
    assert execution_plan_settings(cfg)["proposal_batch_size"] == batch_size
    policies, measured = [], []
    original_policy, original_measure = BranchingPolicy.__init__, rna._measure_native_scores

    def policy(self, **kwargs):
        policies.append(kwargs)
        original_policy(self, **kwargs)

    def measure(**kwargs):
        scores = kwargs["scores"]
        measured.append(scores)
        return original_measure(**kwargs)

    monkeypatch.setattr(BranchingPolicy, "__init__", policy)
    monkeypatch.setattr(rna, "_measure_native_scores", measure)
    result = _run(cfg, output)
    assert policies[0]["proposal_batch_size"] == batch_size
    assert policies[0]["immediate_evaluation"] == (batch_size == 1)
    assert policies[0]["evaluation_width"] == 1
    assert result["evaluations"] == 4 and result["proposals"] == 3
    assert observed["evaluations"] == [0, 1, 2, 3]
    assert len(measured) == 4
    for scores in measured:
        assert len(scores.artifacts.samples) == 2
        assert len({item.path for item in scores.artifacts.samples}) == 2
        assert all(item.sample is None and item.request_id is None and item.producer is None
                   for item in scores.artifacts.samples)
        assert len(scores.plddt["ABCD"]) == 2
        assert scores.artifacts.selected_predictions == {}
        assert all(origin.request_id is None for origin in scores.origins.values())
    events = [json.loads(line) for line in (output / "01_evaluations.jsonl").read_text().splitlines()]
    proposals = [event for event in events if event["event"] == "proposal_completed"]
    assert len(proposals) == 3
    operations = [kind for kind, _ in observed["order"]]
    assert operations == (["evaluate", "propose", "evaluate", "propose", "evaluate",
                           "propose", "evaluate"] if batch_size == 1 else
                          ["evaluate", "propose", "propose", "propose", "evaluate",
                           "evaluate", "evaluate"])
    _, provenance, _ = read_rna_prepared(output)
    assert provenance.controls["proposal_batch_size"] == batch_size
    assert provenance.scientific_config["search"]["proposal_batch_size"] == batch_size


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5, "3"])
def test_invalid_public_batch_is_rejected_before_preparation(rna_cpu, batch_size):
    cfg, output, observed = rna_cpu
    cfg.search.proposal_batch_size = batch_size
    with pytest.raises(ValueError, match="proposal_batch_size.*positive integer"):
        _run(cfg, output)
    assert not output.exists() and observed["constructors"] == []


def test_policy_batch_alias_and_conflict(rna_cpu):
    cfg, output, _ = rna_cpu
    cfg.search.policy = {"proposal_batch_size": 2}
    assert execution_plan_settings(cfg)["proposal_batch_size"] == 2
    cfg.search.proposal_batch_size = 3
    with pytest.raises(ValueError, match="conflicting.*proposal_batch_size"):
        _run(cfg, output)
    assert not output.exists()


@pytest.mark.parametrize("control, value, message", [
    ("service_socket", "/tmp/unverified-af3.sock", "remote service owner"),
    ("execution_python_bin", "/unverified/python", "execution_python_bin"),
    ("execution_env", {"RNA_UNVERIFIED_ENV": "changed"}, "execution_env"),
    ("execution_cwd", "/unverified/cwd", "execution_cwd"),
])
def test_unverifiable_af3_context_is_rejected_before_models(rna_cpu, control, value, message):
    cfg, output, observed = rna_cpu
    term = cfg.evaluator.evaluator_terms.AF3
    term.execution_mode = "daemon"
    term[control] = value
    cfg.search.prepare_only = True
    with pytest.raises(ValueError, match=message):
        _run(cfg, output)
    assert not output.exists() and observed["constructors"] == []


@pytest.mark.parametrize("backend", ["alphafold3", "protenix"])
def test_provider_selection_is_scoped_by_backend_owner(rna_cpu, monkeypatch, backend):
    cfg, output, observed = rna_cpu
    cfg.evaluator.evaluator_terms.AF3.execution_mode = "daemon"
    cfg.search.prepare_only = True
    monkeypatch.setenv("ASTROLABE_MODEL_PROVIDERS", json.dumps({
        backend: {"provider": "native", "mode": "off"},
    }))
    if backend == "alphafold3":
        with pytest.raises(ValueError, match="AF3 runtime provider"):
            _run(cfg, output)
        assert not output.exists()
    else:
        assert _run(cfg, output)["state"] == "prepared"
    assert observed["constructors"] == []


def test_prepare_only_does_not_grant_execution_resume(rna_cpu):
    cfg, output, observed = rna_cpu
    cfg.search.prepare_only = True
    _run(cfg, output)
    cfg.search.prepare_only = False
    cfg.search.resume = True
    with pytest.raises(ContractConflict, match="not execution resume"):
        _run(cfg, output)
    assert observed["constructors"] == []


@pytest.mark.parametrize("missing_index", [False, True])
def test_finalize_rejects_rna_without_export_provenance_and_writes_nothing(
    rna_cpu, monkeypatch, missing_index,
):
    from astrolabe.design.refinement_finalization import finalize_run

    cfg, output, _ = rna_cpu
    _run(cfg, output)
    if missing_index:
        prepared_index(output).unlink()
    destination = output.parent / "derivative"
    monkeypatch.setattr(Runtime, "__init__", lambda *a, **k: pytest.fail("finalize constructed Runtime"))
    message = "provenance index is missing" if missing_index else "lack committed native request/sample"
    with pytest.raises(ValueError, match=message):
        finalize_run(output, destination)
    assert not destination.exists()
    assert (output / "03_final_beam.json").is_file()
