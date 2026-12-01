"""Run a CPU structure-preparation replay; no evaluator or sequence model is run."""
from argparse import ArgumentParser
import json
import logging
from pathlib import Path

from Bio.PDB import PDBParser
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.evaluators.utils import StandardScores
from astrolabe.losses.base import LossEngine
from astrolabe.losses.predocker import autodock_penalty
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.structure_processors.base import (
    initialize_predockers,
    proposal_condition_scores,
    run_nested_predocker_on_structures,
)


ASSEMBLY = "ABC"
FIXTURE = """\
ATOM      1  CA  VAL B  11       0.000   0.000   0.000  1.00 20.00           C
ATOM      2  CA  VAL B  12       3.000   0.000   0.000  1.00 20.00           C
ATOM      3  CA  VAL B  13       0.000   4.000   0.000  1.00 20.00           C
ATOM      4  CA  GLY A   1       5.000   5.000   1.000  1.00 20.00           C
HETATM    5  C1  LIG C   1      10.000  10.000   1.000  1.00 20.00           C
HETATM    6  O1  LIG C   1      11.000  10.000   1.000  1.00 20.00           O
END
"""


def write_structure(path, *, shift=0, omit_b13=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for line in FIXTURE.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            if omit_b13 and line[21:26] == "B  13":
                continue
            line = f"{line[:30]}{float(line[30:38]) + shift:8.3f}{line[38:]}"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_structure(path):
    model = PDBParser(QUIET=True).get_structure("prepared", path)[0]
    ligand = next(iter(model["C"]))
    return {
        "file": str(path),
        "B12_x": round(float(model["B"][12]["CA"].coord[0]), 3),
        "B13_present": 13 in model["B"],
        "B12_resname": model["B"][12].resname,
        "ligand_coords": [[round(float(x), 3) for x in atom.coord] for atom in ligand],
    }


def write_c2(path, scale):
    records = []
    for chain, sign in (("A", 1), ("B", -1)):
        for position, (x, y, z) in enumerate(((7, 0, 1), (8, 2, 1), (7, 1, 3)), 1):
            records.append(
                f"ATOM  {len(records) + 1:5d}  CA  ALA {chain}{position:4d}    "
                f"{scale * sign * x:8.3f}{scale * sign * y:8.3f}{scale * z:8.3f}"
                "  1.00 20.00           C"
            )
    path.write_text("\n".join([*records, "END", ""]), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vina", default="/alphafold3_venv/bin/vina")
    parser.add_argument("--obabel", default="/alphafold3_venv/bin/obabel")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    out = args.output.resolve()
    out.mkdir(parents=True)
    path_one = write_structure(out / "one" / "step_000_ABC_model.pdb")
    path_two = write_structure(out / "two" / path_one.name, shift=10)
    reference = write_structure(out / "reference.pdb")
    failed_input = write_structure(out / "short" / path_one.name, shift=20, omit_b13=True)
    global_config.init_const("out_dir", out)
    global_config.init_const("is_debug", False)
    global_config.init_const("named_files", {})
    global_config.init_const("segments", {})
    global_config.init_const("segment_manager", SegmentManager())
    protein = {"A": Protomer("A", "G", "protein"), "B": Protomer("B", "VVV", "protein")}
    global_config.init_const("protomers", {**protein, "C": Protomer("C", "LIG", "ccd")})
    losses = LossEngine({})
    losses.setup("ABC.plddt", None, None)
    global_config.init_const("loss_computer", losses)
    global_config.set_variable("step", 1)
    config = OmegaConf.create({"predocker_terms": {
        "Mask": {"_type": "all_alanine", "cache_enabled": True, "_condition": "ABC.plddt > 0.5"},
        "LegacyDimer": {"_type": "dimer_interface_placer", "cache_enabled": True},
        "DimerNoCache": {"_type": "dimer_interface_placer", "cache_enabled": False},
        "C2": {
            "_type": "symmetry_canonicalizer", "mode": "cyclic_oligomer",
            "backend": "rfdiffusion", "order": 2, "cache_enabled": True,
        },
        "Vina": {
            "_type": "small_molecule", "method": "autodock_vina", "cache_enabled": True,
            "_condition": "ABC.plddt > 0.5", "obabel_path": args.obabel,
            "vina_path": args.vina, "exhaustiveness": 1, "num_modes": 5,
            "rank_vina_order": True, "cache_first_pose_only": False, "fail_on_error": False,
            "binding_site_strategy": "aligned_reference_pocket",
            "reference_alignment_mode": "ordinal", "reference_structure_path": str(reference),
            "reference_structure_chain": "B", "current_structure_chain": "B",
            "reference_pocket_positions": [11, 12, 13], "reference_box_padding": 6.0,
        },
    }})
    config.predocker_terms.VinaStrict = {
        **OmegaConf.to_container(config.predocker_terms.Vina), "fail_on_error": True,
    }
    (out / "effective-predocker.yaml").write_text(OmegaConf.to_yaml(config, resolve=True), encoding="utf-8")
    initialize_predockers(config)
    unexpected = []

    def observe(label, observed, as_expected=True):
        print(json.dumps({"case": label, "result": observed, "as_expected": as_expected}), flush=True)
        if not as_expected:
            unexpected.append(label)

    def prepare(alias, path, *, confidence=0.8, step=1):
        scores = StandardScores([ASSEMBLY], {ASSEMBLY: [confidence]}, {ASSEMBLY: path})
        global_config.set_variable("step", step)
        mutator = LigandMPNNMutator(sequence_model_runner=None, predocker=[alias])
        with proposal_condition_scores(scores):
            features = mutator.prepare_mutation_input(protein, scores, {})[ASSEMBLY]
        if scores.complex_paths[ASSEMBLY] != path or scores.plddt[ASSEMBLY] != [confidence]:
            raise RuntimeError("source evaluator evidence was modified")
        return read_structure(Path(features["pdb_path"]))

    initial = prepare("Mask", path_one)
    same = prepare("Mask", path_one)
    false = prepare("Mask", path_one, confidence=0.2)
    observe("Mask true, identical hit, false with warm cache", [initial, same, false],
            initial == same and initial["B12_resname"] == "ALA"
            and false["file"] == str(path_one) and false["B12_resname"] == "VAL")
    distinct = prepare("Mask", path_two)
    observe("already isolated canonical same-basename control", [initial, distinct],
            initial["file"] != distinct["file"] and distinct["B12_x"] == 13)
    legacy_one = prepare("LegacyDimer", path_one)
    legacy_two = prepare("LegacyDimer", path_two)
    legacy_hit = prepare("LegacyDimer", path_one)
    observe("same-basename legacy Dimer cache ownership", [legacy_one, legacy_two, legacy_hit],
            legacy_one == legacy_hit and legacy_one["file"] != legacy_two["file"]
            and legacy_two["B12_x"] == 13)
    uncached_one = prepare("DimerNoCache", path_one)
    uncached_two = prepare("DimerNoCache", path_two)
    retained = read_structure(uncached_one["file"])
    observe("uncached Dimer does not overwrite handed-off coordinates", [uncached_one, uncached_two, retained],
            uncached_one == retained and uncached_one["file"] != uncached_two["file"])
    write_structure(path_one, shift=7)
    revised = prepare("Mask", path_one)
    observe("same-path coordinate rewrite", [initial, revised, read_structure(initial["file"])],
            revised["B12_x"] == 10 and revised["file"] != initial["file"]
            and read_structure(initial["file"]) == initial)

    c2_input = out / "c2.pdb"
    write_c2(c2_input, scale=1)
    c2_initial = run_nested_predocker_on_structures(["C2"], {"AA": c2_input})["AA"]

    def c2_x(path):
        model = PDBParser(QUIET=True).get_structure("c2", path)[0]
        return float(model["A"][1]["CA"].coord[0])

    initial_x = c2_x(c2_initial)
    write_c2(c2_input, scale=2)
    c2_changed = run_nested_predocker_on_structures(["C2"], {"AA": c2_input})["AA"]
    c2_coords = [initial_x, c2_x(c2_changed), c2_x(c2_initial)]
    observe("same-path exact C2 projection and retained case", {
        "files": [str(c2_initial), str(c2_changed)], "A1_x": c2_coords,
    }, c2_initial != c2_changed and abs(c2_coords[1] - 2 * initial_x) < 0.002
       and c2_coords[2] == initial_x)

    vina = global_config.predockers["Vina"]
    first = prepare("Vina", path_one, step=2)
    binding = {"alias": "Vina", "effective_options": OmegaConf.to_container(config.predocker_terms.Vina)}
    draws = [first, *(prepare("Vina", path_one, step=step) for step in range(3, 8))]
    before_skip = vina.snapshot_bank_state(binding=binding)
    skip = prepare("Vina", path_one, confidence=0.2, step=8)
    checkpoint = vina.snapshot_bank_state(binding=binding)
    key, = checkpoint.payload["cache"]
    count = checkpoint.payload["consumptions"][key]
    bank = [read_structure(item["path"]) for item in checkpoint.payload["banks"][key]]
    first_path = Path(first["file"])
    native = first_path.with_name(first_path.stem.split("_merged_")[0] + ".pdbqt")
    native_count = sum(line.startswith("MODEL ") for line in native.read_text().splitlines())
    observe("native Vina pose bank and condition skip", {
        "poses": bank, "native_pdbqt": str(native), "native_models": native_count,
        "drawn": [Path(draw["file"]).name for draw in draws], "count": count, "skip": skip,
        "skip_kept_rng": checkpoint.payload["rng"] == before_skip.payload["rng"],
    }, len(bank) == native_count > 1 and all(pose["B12_x"] == 10 for pose in bank)
       and all(draw in bank for draw in draws) and count == 6 and skip["file"] == str(path_one)
       and checkpoint.payload["rng"] == before_skip.payload["rng"])
    checkpoint_file = out / "predocker-bank.json"
    checkpoint_file.write_text(json.dumps(checkpoint.to_dict()), encoding="utf-8")
    expected_next = prepare("Vina", path_one, step=9)
    global_config.predockers.clear()
    initialize_predockers(config)
    restored = global_config.predockers["Vina"]
    restored.restore_bank_state(json.loads(checkpoint_file.read_text()), binding=binding)
    restored_next = prepare("Vina", path_one, step=9)
    restored_count = restored.snapshot_bank_state(binding=binding).payload["consumptions"][key]
    observe("JSON checkpoint and next actual cache draw", {
        "uninterrupted": expected_next, "restored": restored_next, "count": restored_count,
    }, expected_next == restored_next and restored_count == count + 1)

    # Use the original live owner: a successful bank precedes the known failure.
    global_config.predockers["Vina"] = vina
    failure = prepare("Vina", failed_input, step=10)
    scores = StandardScores([ASSEMBLY], {ASSEMBLY: [0.8]}, {ASSEMBLY: failed_input})
    loss_first = autodock_penalty(scores)[ASSEMBLY]
    failure_hit = prepare("Vina", failed_input, step=11)
    loss_hit = autodock_penalty(scores)[ASSEMBLY]
    success_at_same_step = prepare("Vina", path_one, step=11)
    loss_after_success = autodock_penalty(scores)[ASSEMBLY]
    observe("known Vina failure after successful bank and later penalty", {
        "first": failure, "hit": failure_hit,
        "penalty": [loss_first, loss_hit, loss_after_success],
    }, failure == failure_hit and failure["B12_x"] == 23 and not failure["B13_present"]
       and loss_first == loss_hit == 100 and success_at_same_step in bank and loss_after_success == 0)
    failure_checkpoint = vina.snapshot_bank_state(binding=binding)
    (out / "predocker-bank-with-penalty.json").write_text(
        json.dumps(failure_checkpoint.to_dict()), encoding="utf-8",
    )
    failed_key, = set(failure_checkpoint.payload["banks"]) - {key}
    fallback = failure_checkpoint.payload["cache"][failed_key]["path"]
    write_structure(failed_input, shift=30, omit_b13=True)
    next_failure = prepare("Vina", failed_input, step=12)
    existing_fallback = read_structure(fallback)
    observe("published failure fallback remains bound to original bytes", {
        "retained": existing_fallback, "recomputed": next_failure,
    }, existing_fallback["B12_x"] == 23 and next_failure["B12_x"] == 33
       and next_failure["file"] != fallback)

    write_structure(failed_input, shift=20, omit_b13=True)
    global_config.predockers["Vina"] = restored
    restored.restore_bank_state(failure_checkpoint.to_dict(), binding=binding)
    resumed_failure = prepare("Vina", failed_input, step=14)
    resumed_penalty = autodock_penalty(scores)[ASSEMBLY]
    observe("restored failed bank republishes current-step penalty", {
        "fallback": resumed_failure, "penalty": resumed_penalty,
    }, resumed_failure == failure and resumed_penalty == 100)

    from astrolabe.structure_processors.autodock import DockingPenaltyError

    try:
        prepare("VinaStrict", failed_input, step=15)
    except DockingPenaltyError as error:
        strict = global_config.predockers["VinaStrict"]
        observe("strict failure remains an error with no cache entry", str(error),
                error.reason == "binding_site_unavailable" and strict.get_cache_stats()["cache_size"] == 0)
    else:
        observe("strict failure remains an error with no cache entry", "no error", False)

    write_structure(reference, omit_b13=True)
    ref_failure = prepare("Vina", path_one, step=16)
    ref_loss = autodock_penalty(StandardScores([ASSEMBLY], {ASSEMBLY: [0.8]}, {ASSEMBLY: path_one}))[ASSEMBLY]
    observe("rewriting only Vina reference invalidates bank", {"fallback": ref_failure, "penalty": ref_loss},
            ref_failure["ligand_coords"] == read_structure(path_one)["ligand_coords"] and ref_loss == 100)
    if unexpected:
        raise SystemExit("Mismatch in actual structure-preparation replay: " + "; ".join(unexpected))


if __name__ == "__main__":
    main()
