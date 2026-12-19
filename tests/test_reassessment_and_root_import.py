"""CPU regressions for credible structure links in reports and root imports."""
import csv
from io import StringIO
import json
import pickle
from types import SimpleNamespace

from Bio.PDB import MMCIFIO, PDBParser
from omegaconf import OmegaConf
import pytest

from astrolabe.analysis.constraint_compliance import ParsedRun, evaluate_run
from astrolabe.core import global_config
from astrolabe.core.binding_site import BindingSiteSpec, ChainPositions
from astrolabe.design.beam.protein_beam_calibration import validate_native_result
from astrolabe.design.beam.protein_beam_contract import native_artifact_manifest
from astrolabe.design.beam.protein_beam_policy import DIRECTIONS
from astrolabe.design.beam.protein_beam_seeds import import_root_scores, load_root
from astrolabe.design.decision_maker import Decisions
from astrolabe.evaluators.scores import Scores


def _structure(root):
    path = root / "structures/step_000_AB_model.cif"
    path.parent.mkdir(parents=True)
    pdb = StringIO(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  GLY B   1       3.000   0.000   0.000  1.00  0.00           C\n"
    )
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("AB", pdb))
    writer.save(str(path))
    return path


def test_reassessment_binds_latest_accepted_row_to_real_structure(tmp_path):
    spec = BindingSiteSpec(ChainPositions("A", (1,)), ChainPositions("B", (1,)))
    run = ParsedRun(tmp_path, "cpu", "both", "case", "task", True, spec)
    structure = _structure(tmp_path)
    result = Scores(names=["AB"], complex_paths={"AB": structure})
    decisions = Decisions({0: {"pA": "A"}}, {0: 1.}, {0: result}, {0: {}}, [0], 0, {0: "one"})
    global_config.reset()
    try:
        global_config.runtime_resources.out_dir = tmp_path
        global_config.components.stage_manager = SimpleNamespace(
            stage_state=SimpleNamespace(stage_name="two"), current_mutators=(),
        )
        decisions.dump_results(tmp_path)
        assert evaluate_run(run)["status"] == "ok"
        loss = SimpleNamespace(compute_loss=lambda scores, cfg: (2., {}))
        decisions.recompute_last_score(loss, {})
    finally:
        global_config.reset()
    report = evaluate_run(run)
    assert report["status"] == "ok"
    assert (report["stage"], report["source_row"], report["weighted_score"]) == ("two", 3, 2.)
    assert report["ca_allowed_min_dist"] == 3.
    path = tmp_path / "scores.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    saved = path.read_bytes()
    with path.open("a") as handle:
        csv.DictWriter(handle, fieldnames=rows[0]).writerow(rows[-1])
    assert evaluate_run(run)["status"] == "ambiguous_step_structure"
    digest = rows[-1]["reassessment_AB_sha256"]
    for row in rows:
        del row["reassessment_AB_sha256"]
    for bound in (False, True):
        if bound:
            for row in rows:
                row.update(structure_sha256=digest, structure_path=str(structure))
        with path.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        assert evaluate_run(run)["status"] == ("ok" if bound else "ambiguous_step_structure")
    path.write_bytes(saved)
    structure.write_text("replaced")
    assert evaluate_run(run)["status"] == "ambiguous_step_structure"


def test_imported_root_is_owned_by_new_run_and_hash_checked(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    path = _structure(old / "workers/0")
    snapshot = old / "candidates/000000/scores.pkl"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(pickle.dumps(Scores(names=["AB"], complex_paths={"AB": path})))
    root = dict(id=0, parent_id=None, status="done", generation=0, sequence="A",
                seed=1, metrics=dict.fromkeys(DIRECTIONS, 1.), score=1.,
                snapshot=str(snapshot), structure_path=str(path), af3_call_token="old:0:1")
    root["native_artifacts"] = native_artifact_manifest(root)
    (snapshot.parent / "result.json").write_text(json.dumps(root))
    cfg = OmegaConf.create(dict(seqs={"A": "A"}, seed=1, types={}, homologies={}, loss={},
                                evaluator={"alphafold3": {}}, protein_beam={}))
    contract = dict(config_yaml=OmegaConf.to_yaml(cfg), readonly_weight_asset_stat={},
                    source_sha256={"interface_holes.py": "x", "interaction.py": "y"}, data_sha256={})
    state = old / "beam_state.json"
    state.write_text(json.dumps(dict(status="complete", budget_complete=True, config_hash="old",
                                     scientific_contract=contract, records=[root])))
    task = dict(load_root(cfg, state, contract), kind="rescore")
    assert "af3_call_token" not in task
    worker = new / "workers/0"
    scores = import_root_scores(task, worker)
    imported = scores.artifacts.structures["AB"]
    assert imported.is_relative_to(worker) and imported.read_bytes() == path.read_bytes()
    delivered = new / "candidates/000000/scores.pkl"
    delivered.parent.mkdir(parents=True)
    delivered.write_bytes(pickle.dumps(scores))
    raw = dict(task, status="done", structure_path=str(imported), snapshot=str(delivered))
    validate_native_result(task, raw, new, require_geometry=False, require_holes=False)
    with pytest.raises(ValueError, match="outside its worker"):
        validate_native_result(task, dict(raw, structure_path=str(path)), new,
                               require_geometry=False, require_holes=False)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="structure changed"):
        import_root_scores(task, worker)
    snapshot.write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot changed"):
        import_root_scores(task, worker)
    assert pickle.loads(delivered.read_bytes()).artifacts.structures["AB"] == imported
