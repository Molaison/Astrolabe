"""Read completed repeat_design CLI canaries through the owning Runtime and codecs."""

from collections import Counter
import json
from math import dist
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf

from astrolabe.design.configured_repeat_design import lower_configured_repeat_design
from astrolabe.design.runtime import Runtime
from astrolabe.design.store import ArrayCodec, DataStore, JSONCodec
from astrolabe.structure_processors.typed_coordinates import (
    PROCESSED_COORDINATES, alpha_positions, coordinates,
)


def atoms(data, artifact):
    return {(chain.name, str(residue.seqid), atom.name): (atom.pos.x, atom.pos.y, atom.pos.z)
            for chain in coordinates(data, artifact)[0]
            for residue in chain for atom in residue}


def examine(root, name, expected, expected_sites, *, repack=None, optional=False):
    output = root / name
    overview = json.loads((output / "repeat_design.json").read_text())
    config = OmegaConf.load(overview["config"])
    data = DataStore(output / "data")
    _, _, trial, _, _, _ = lower_configured_repeat_design(config, data=data, seed=config["seed"])
    operation_by_role = {
        "initialize": trial.initialize, "predict": trial.predict,
        "transform": trial.transform, "choose": trial.choose, "select": trial.select,
        "pack": trial.pack, "propose": trial.propose, "measure": trial.measure,
        "assess": trial.assess, "condition": trial.condition[0],
    }
    attempts = Runtime.inspect_attempts(output)
    states = Counter(attempt.status for attempt in attempts)
    if states != {"completed": 22} or any(attempt.rng is None for attempt in attempts):
        raise ValueError("Expected 22 completed typed calls with RNG receipts")
    outputs = {}
    for attempt in attempts:
        role = attempt.key.named_round.rsplit("/", 1)[1]
        outputs[attempt.key.named_round] = data.get(attempt.result, operation_by_role[role].descriptor.result_codec)

    values, packed_lengths, native = [], [], []
    previous = None
    for phase in ("root", "design/0", "design/1"):
        measurement = outputs[f"{phase}/measure"]
        values.append(float(data.get(measurement.values, ArrayCodec())))
        prediction, = outputs[f"{phase}/predict"].artifacts
        if previous is not None:
            selected = outputs[f"{phase}/choose"]
            packing = outputs[f"{phase}/pack"]
            sites = [row["site"] for row in data.get(packing.mapping, JSONCodec())["selected"]]
            if sites != expected_sites or previous.identity not in selected.derived_from:
                raise ValueError("The packed selection does not belong to the named physical coordinates")
            packed_lengths.append(sites)
            skipped = any(row.role == "conditioning-skipped:unsupported-coordinate_frame"
                          for row in prediction.inputs.dependencies)
            if skipped != optional:
                raise ValueError("Unexpected optional conditioning disposition")
            before, after = alpha_positions(data, previous), alpha_positions(data, selected)
            if repack:
                report = data.get(data.get(selected.content, PROCESSED_COORDINATES).report, JSONCodec())
                movement = max(dist(before[site], after[site]) for site in before)
                original, changed = atoms(data, previous), atoms(data, selected)
                common = {key for key in original.keys() & changed.keys()
                          if key[2] not in ("N", "CA", "C", "O", "OXT") and not key[2].startswith("H")}
                moved = sum(dist(original[key], changed[key]) > 0.01 for key in common)
                if report["status"] != repack or movement != 0 or (moved > 0) != (repack == "applied"):
                    raise ValueError("Rosetta output did not preserve C-alpha layout or honor its energy gate")
                native.append({**report, "CA_count": len(before), "CA_max_movement_angstrom": movement,
                               "shared_sidechain_atoms": len(common), "sidechain_atoms_moved": moved})
            elif not all(np.allclose(after[site], (xyz[0] + 2, *xyz[1:]), rtol=0, atol=1e-5)
                         for site, xyz in before.items()):
                raise ValueError("The selected transform is not the requested +2 A coordinate bank member")
        previous = prediction
    if not np.allclose(values, expected, rtol=0, atol=1e-7):
        raise ValueError(f"{name}: {values} differs from the archive's {expected}")
    print(json.dumps({"case": name, "completed_calls": states["completed"], "angstrom": values,
                      "packed_sites": packed_lengths, "optional_frame_skipped": optional,
                      "native_repack": native}))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    mono, c3 = ["A:2"], ["A:2", "B:2", "C:2"]
    examine(root, "monomer-durable", [3.8, 5.8, 7.8], mono)
    examine(root, "optional", [3.8, 3.8, 3.8], mono, optional=True)
    examine(root, "c3", [0.8929014926847838, 2.4784618366314874, 4.414552420760086], c3)
    examine(root, "rosetta-c3", [0.8929014926847838] * 3, c3, repack="applied")
    examine(root, "rosetta-threshold", [0.8929014926847838] * 3, c3, repack="threshold_skipped")
