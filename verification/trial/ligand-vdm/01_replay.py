"""Drive a real Trial against a finite, delayed Designer-format CPU fixture.

This is not COMBS or RF3. The synthetic producer is a separate interpreter.
Only the candidate source is instrumented; Astrolabe owns dispatch, geometry,
sequence selection, preview, Decision and parent invalidation.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time


def atom(serial, name, residue, chain, number, x, y, *, het=False):
    label = "HETATM" if het else "ATOM"
    return (f"{label:6}{serial:5} {name:4} {residue:3} {chain}{number:4}    "
            f"{x:8.3f}{y:8.3f}{0.:8.3f}{1.:6.2f}{0.:6.2f}          {name[0]:>2}  \n")


def parent_pdb():
    lines = []
    for pos in range(1, 17):
        aa = "CYS" if pos == 13 else "ALA"
        for name, dx, dy in (("N", -1, 0), ("CA", 0, 0), ("C", 1, 0),
                             ("O", 1, -1), ("CB", 0, 4)):
            lines.append(atom(len(lines)+1, name, aa, "A", pos, pos*10+dx, dy))
        if pos == 13:
            lines.append(atom(len(lines)+1, "SG", aa, "A", pos, pos*10, 5.7))
            sulfur = len(lines)
    lines.append(atom(len(lines)+1, "CAB", "ZBV", "B", 1, 130, 7.5, het=True))
    return "".join(lines) + f"CONECT{sulfur:5}{len(lines):5}\nEND\n"


def designer():
    parser = argparse.ArgumentParser()
    for flag in ("input_dir", "output_dir", "vdm_database", "cg_atommap",
                 "protein_chains", "ligand_chain", "n_threads"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--defer_clashes", required=True, action="store_true")
    args = parser.parse_args()
    # Two placements per identity. Include Cys13 even when the selector
    # permits it. At site 5, the new serine collides only with site 6's old CB.
    output = Path(args.output_dir)
    time.sleep(0.25)
    for line in Path(args.input_dir).read_text().splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        pos, original = int(line[22:26]), line[17:20]
        if pos not in {5, 6, 9, 10, 11, 12, 13, 14} or original not in {"ALA", "CYS"}:
            continue
        directory = output / "chain_A" / f"res_{pos}_{original}"
        directory.mkdir(parents=True)
        for index in range(2):
            aa = "SER" if pos == 5 else "GLY"
            rows = atom(1, "CA", aa, "X", 10, 10*pos, 0)
            if aa == "SER":
                rows += atom(2, "CB", aa, "X", 10, 60, 4)
                rows += atom(3, "OG", aa, "X", 10, 60, 5.4)
            (directory / f"Lig-0_key_0-0_rmsd_0.40_2.0__fixture{index}.pdb").write_text(rows+"END\n")
    print("fixture - INFO - Status: completed")


def main():
    from astrolabe.cli.main import main as cli
    from astrolabe.core import global_config
    from astrolabe.design import native_core_prediction
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=("live", "cut", "resume", "exhaust", "blocked"), default="live")
    args = parser.parse_args()
    root = args.root.absolute()
    resume = args.mode == "resume"
    root.mkdir(parents=True, exist_ok=resume)
    sampler = root / "designer/vdm_core/sample_vdm_with_anchor_ligand_polars_cg_first.py"
    if not resume:
        sampler.parent.mkdir(parents=True)
        shutil.copyfile(__file__, sampler)
        (root / "database/fixture").mkdir(parents=True)
        (root / "database/fixture/schema.txt").write_text("finite-cpu-intake-v1\n")
        (root / "groups.json").write_text('{"0_0":{"cg":"fixture","lgd_sel":["CAB"]}}')
        (root / "root.pdb").write_text(parent_pdb())
    os.environ.update(VDM_PYTHON=sys.executable, VDM_DESIGNER=str(root/"designer"),
                      VDM_DATABASE=str(root/"database"), VDM_CG_MAP=str(root/"groups.json"))
    task = {
        "task_name": "ligand-vdm-intake", "steps": 41, "seed": 17,
        "seqs": {"A": "AAAAAAAAAAAACAAA", "B": "ZBV"}, "types": {"A": "p", "B": "c"},
        "covalent_bonds": [{"atom1": {"chain_id": "A", "resseq": 13, "atom_name": "SG"},
                            "atom2": {"chain_id": "B", "resseq": 1, "atom_name": "CAB"}}],
        "out_dir": str(root/"out"), "raw_model_results_dir": str(root/"raw"),
        "use_metropolis_acceptance": False, "skip_complex_poses": True,
        "enable_pyrosetta": False, "ananas_path": None,
        "loss": {"loss_terms": {"fraction": {"_type": "sequence_residue_fraction",
                                             "residues": "G", "included_protomers": "A"}}},
        "stages": {"default": {"oligo": ["AB"], "evaluator": [], "active_loss_terms": ["fraction"],
                               "weighted_score_expression": "fraction", "acceptance_gate": "step == 32"}},
    }
    if args.mode in {"cut", "resume"}:
        task["recovery"] = {"mode": "durable", "resume": resume}
        if resume:
            task["out_dir"] = str(root/"out/ligand-vdm-intake/001_run")
    if args.mode == "cut":
        from astrolabe.design.runtime import Runtime
        write = Runtime._write
        completed = 0
        def cut(self, kind, name, value):
            nonlocal completed
            write(self, kind, name, value)
            if (kind == "attempt" and value.get("component") == "native_proposal_batch"
                    and value.get("status") == "completed"):
                completed += 1
                if completed == 4:
                    raise SystemExit(86)
        Runtime._write = cut
    task_path = root/"task.json"
    task_path.write_text(json.dumps(task))
    overlay = Path(__file__).resolve().parents[3]/"examples/06_tmp15_vdm.overlay.yaml"
    import yaml
    options = yaml.safe_load(overlay.read_text())
    options["mutator"]["mutator_terms"]["VDMLigand"]["position_selector"] = "hotspot('A_1:5-14')"
    if args.mode in {"exhaust", "blocked"}:
        task["steps"] = 5
        task_path.write_text(json.dumps(task))
        options["mutator"]["mutator_terms"]["VDMLigand"]["position_selector"] = "hotspot('A_1:6;A_1:13')"
        if args.mode == "blocked":
            # Only site 5 can change. It clashes with the retained CB of site 6.
            options["mutator"]["mutator_terms"]["VDMLigand"]["position_selector"] = "hotspot('A_1:5;A_1:13')"
    overlay = root/"short-chain.overlay.yaml"
    overlay.write_text(yaml.safe_dump(options))
    original = native_core_prediction.evaluate_candidate_source
    def intake(source, request, *, step):
        scores = original(source, request, step=step)
        if source is not None:
            raise ValueError("Expected evaluator: []")
        path = root/"root.pdb"
        if step:
            receipt = Path(global_config.runtime_resources.out_dir)/"proposal_steps"/f"step-{step:06}.json"
            candidate = json.loads(receipt.read_text())["candidate"]
            path = Path(candidate["structures"]["VDMLigand"]["path"])
        scores.artifacts.structures = {"AB": path}
        return scores
    native_core_prediction.evaluate_candidate_source = intake
    result = cli(["run", "--standalone", str(task_path), "--overlay", str(overlay), "--no-chdir"])
    if args.mode in {"exhaust", "blocked"}:
        report = root / "out/ligand-vdm-intake/001_run/proposal_steps/readiness.json"
        metric = json.loads(report.read_text())["metric"]
        expected = 1 if args.mode == "exhaust" else 0
        assert metric["evaluator_request_slots"] == expected
        assert metric["rejected_draws"] == 4 - expected
        assert 0 <= metric["rejected_empty_draws"] <= metric["rejected_draws"]
        assert 0 <= metric["rejected_wait_ns"] <= metric["starvation_wait_ns"]
        if not expected:
            assert metric["rejected_wait_ns"] == metric["starvation_wait_ns"]
    return result


if __name__ == "__main__":
    if Path(__file__).stem.startswith("sample_vdm"):
        designer()
    else:
        raise SystemExit(main())
