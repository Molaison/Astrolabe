#!/usr/bin/env python3
"""Validate the completed TY3 RF3 ZBV canary without rerunning inference."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path

import gemmi


EXPECTED_BOND = (("A", "CYS", "13", "SG"), ("B", "ZBV", "1", "CAB"))
EXPECTED_SEED = 20274993
EXPECTED_EVALUATIONS = 2
EXPECTED_SAMPLES = 5
EXPECTED_HEAVY_ATOMS = 43
EXPECTED_INTERNAL_BONDS = 46
DISTANCE_BOUNDS = (1.5, 2.5)


def _category(block, name):
    value = block.get_mmcif_category(name)
    if not value:
        raise ValueError(f"missing CIF category {name}")
    return value


def _rows(category):
    keys = tuple(category)
    count = len(category[keys[0]])
    for index in range(count):
        yield {key: category[key][index] for key in keys}


def _heavy_atoms(block):
    atoms = _category(block, "_chem_comp_atom.")
    return {
        row["atom_id"]: row["type_symbol"].upper()
        for row in _rows(atoms)
        if row["type_symbol"].upper() != "H"
    }


def _internal_bonds(block, heavy):
    bonds = _category(block, "_chem_comp_bond.")
    return [
        tuple(sorted((row["atom_id_1"], row["atom_id_2"])))
        for row in _rows(bonds)
        if row["comp_id"] == "ZBV"
        and row["atom_id_1"] in heavy
        and row["atom_id_2"] in heavy
    ]


def _atom_sites(block):
    return list(_rows(_category(block, "_atom_site.")))


def _coordinate(rows, chain, component, sequence, atom):
    matches = [
        row for row in rows
        if row["label_asym_id"] == chain
        and row["label_comp_id"] == component
        and row["label_seq_id"] == sequence
        and row["label_atom_id"] == atom
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one {chain}/{component}/{sequence}/{atom}, found {len(matches)}"
        )
    row = matches[0]
    return tuple(float(row[f"Cartn_{axis}"]) for axis in "xyz")


def _struct_conn(block):
    category = _category(block, "_struct_conn.")
    rows = list(_rows(category))
    return [
        (
            row["ptnr1_label_asym_id"], row["ptnr1_label_comp_id"],
            row["ptnr1_label_seq_id"], row["ptnr1_label_atom_id"],
            row["ptnr2_label_asym_id"], row["ptnr2_label_comp_id"],
            row["ptnr2_label_seq_id"], row["ptnr2_label_atom_id"],
        )
        for row in rows
        if row["conn_type_id"] == "covale"
    ]


def _parse_evaluation(input_path):
    step = input_path.name.removesuffix("__input.json")
    eval_dir = input_path.parent
    nested = eval_dir / step
    request = json.loads(input_path.read_text(encoding="utf-8"))
    if request.get("bonds") != [["/".join(EXPECTED_BOND[0]), "/".join(EXPECTED_BOND[1])]]:
        raise ValueError(f"{step}: native request bond mismatch: {request.get('bonds')}")

    custom_paths = [Path(item["path"]) for item in request.get("components", []) if item.get("path")]
    custom_paths = [path for path in custom_paths if path.name == "custom_ligand.cif"]
    if len(custom_paths) != 1:
        raise ValueError(f"{step}: expected one custom_ligand.cif component")
    custom_block = gemmi.cif.read(str(custom_paths[0])).sole_block()
    heavy = _heavy_atoms(custom_block)
    internal = _internal_bonds(custom_block, heavy)

    ranking_path = nested / f"{step}_ranking_scores.csv"
    with ranking_path.open(newline="", encoding="utf-8") as handle:
        ranking = list(csv.DictReader(handle))
    if len(ranking) != EXPECTED_SAMPLES:
        raise ValueError(f"{step}: expected {EXPECTED_SAMPLES} ranking rows, got {len(ranking)}")
    indices = sorted(int(row["sample"]) for row in ranking)
    if indices != list(range(EXPECTED_SAMPLES)):
        raise ValueError(f"{step}: unexpected sample indices {indices}")

    samples = []
    for row in ranking:
        seed = int(row["seed"])
        index = int(row["sample"])
        if seed != EXPECTED_SEED:
            raise ValueError(f"{step}: sample seed mismatch {seed}")
        sample_dir = nested / f"seed-{seed}_sample-{index}"
        model_path = sample_dir / f"{step}_seed-{seed}_sample-{index}_model.cif"
        summary_path = sample_dir / f"{step}_seed-{seed}_sample-{index}_summary_confidences.json"
        confidence_path = sample_dir / f"{step}_seed-{seed}_sample-{index}_confidences.json"
        for path in (model_path, summary_path, confidence_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"{step}: missing/empty sample artifact {path}")

        model_block = gemmi.cif.read(str(model_path)).sole_block()
        sites = _atom_sites(model_block)
        model_numbers = sorted({row["pdbx_PDB_model_num"] for row in sites})
        ligand_heavy = {
            row["label_atom_id"] for row in sites
            if row["label_asym_id"] == "B"
            and row["label_comp_id"] == "ZBV"
            and row["type_symbol"].upper() != "H"
        }
        model_internal = _internal_bonds(model_block, set(ligand_heavy))
        connections = _struct_conn(model_block)
        expected_connection = EXPECTED_BOND[0] + EXPECTED_BOND[1]
        sg = _coordinate(sites, *EXPECTED_BOND[0])
        cab = _coordinate(sites, *EXPECTED_BOND[1])
        distance = math.dist(sg, cab)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        iptm = summary.get("iptm")
        if not isinstance(iptm, (int, float)):
            raise ValueError(f"{step}: sample {index} has no numeric iptm")
        samples.append({
            "sample": index,
            "seed": seed,
            "model": str(model_path),
            "model_count": len(model_numbers),
            "zbv_heavy_atoms": len(ligand_heavy),
            "zbv_internal_bonds": len(set(model_internal)),
            "covalent_connections": connections,
            "sg_cab_distance_angstrom": distance,
            "distance_in_range": DISTANCE_BOUNDS[0] <= distance <= DISTANCE_BOUNDS[1],
            "iptm": float(iptm),
            "ptm": summary.get("ptm"),
            "overall_plddt": summary.get("overall_plddt"),
            "summary_receipt": str(summary_path),
            "confidence_receipt": str(confidence_path),
            "internal_bond_graph_matches": set(model_internal) == set(internal),
            "unique_expected_covalent": connections == [expected_connection],
        })

    checks = {
        "ranking_rows": len(ranking),
        "sample_indices": indices,
        "custom_ccd_heavy_atoms": len(heavy),
        "custom_ccd_internal_bonds": len(set(internal)),
        "request_bonds": request.get("bonds"),
    }
    return {"step": step, "evaluation_dir": str(eval_dir), "checks": checks, "samples": samples}


def validate(run_root):
    inputs = sorted(run_root.glob("raw/**/step_*_AB__input.json"))
    if len(inputs) != EXPECTED_EVALUATIONS:
        raise ValueError(f"expected {EXPECTED_EVALUATIONS} RF3 evaluations, found {len(inputs)}")
    evaluations = sorted((_parse_evaluation(path) for path in inputs), key=lambda item: item["step"])
    samples = [sample for evaluation in evaluations for sample in evaluation["samples"]]
    geometry_pass = [sample["distance_in_range"] for sample in samples]
    checks = {
        "evaluation_count": len(evaluations),
        "total_samples": len(samples),
        "samples_with_readable_cif_and_score": sum(
            sample["model_count"] == 1
            and sample["zbv_heavy_atoms"] == EXPECTED_HEAVY_ATOMS
            and sample["zbv_internal_bonds"] == EXPECTED_INTERNAL_BONDS
            for sample in samples
        ),
        "samples_with_43_heavy_atoms": sum(
            sample["zbv_heavy_atoms"] == EXPECTED_HEAVY_ATOMS for sample in samples
        ),
        "samples_with_46_internal_bonds": sum(
            sample["zbv_internal_bonds"] == EXPECTED_INTERNAL_BONDS for sample in samples
        ),
        "samples_with_unique_expected_covalent": sum(
            sample["unique_expected_covalent"] for sample in samples
        ),
        "samples_in_distance_range": sum(geometry_pass),
        "distance_bounds_angstrom": list(DISTANCE_BOUNDS),
        "seed": EXPECTED_SEED,
        "loss_objective": "iptm only",
        "rf3_receipt_metrics": sorted({
            key for sample in samples for key in ("iptm", "ptm", "overall_plddt")
            if sample.get(key) is not None
        }),
    }
    passed = (
        checks["evaluation_count"] == EXPECTED_EVALUATIONS
        and checks["total_samples"] == EXPECTED_EVALUATIONS * EXPECTED_SAMPLES
        and checks["samples_with_readable_cif_and_score"] == checks["total_samples"]
        and checks["samples_with_43_heavy_atoms"] == checks["total_samples"]
        and checks["samples_with_46_internal_bonds"] == checks["total_samples"]
        and checks["samples_with_unique_expected_covalent"] == checks["total_samples"]
        and checks["samples_in_distance_range"] == checks["total_samples"]
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "run_root": str(run_root),
        "checks": checks,
        "evaluations": evaluations,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distance-csv", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.run_root)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with args.distance_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "sample", "seed", "distance_angstrom", "in_range", "iptm"])
        for evaluation in result["evaluations"]:
            for sample in evaluation["samples"]:
                writer.writerow([
                    evaluation["step"], sample["sample"], sample["seed"],
                    f"{sample['sg_cab_distance_angstrom']:.6f}",
                    sample["distance_in_range"], sample["iptm"],
                ])
    print(json.dumps(result["checks"], indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

