"""Cold-read Audit #15's two real monomer runs; do not start a model."""

import argparse
from collections import Counter
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import numpy as np
from omegaconf import OmegaConf

from astrolabe.design.configured_refinement import (
    _PREPARED_CHECKPOINT_CODEC,
    _scientific_config_payload,
)
from astrolabe.design.configured_sample_confidence import read_configured_sample_confidence
from astrolabe.design.native_refinement_runtime import _RAW_PREDICTION_CODEC
from astrolabe.design.native_scores import NATIVE_STRUCTURE_BYTES_CODEC, restore_scores
from astrolabe.design.runtime import Runtime
from astrolabe.design.store import ArrayCodec
from astrolabe.design.types import key_for


def atom_coordinates(cif):
    rows = list(zip(
        cif["_atom_site.auth_asym_id"], cif["_atom_site.auth_seq_id"],
        cif["_atom_site.label_atom_id"], cif["_atom_site.Cartn_x"],
        cif["_atom_site.Cartn_y"], cif["_atom_site.Cartn_z"], strict=True,
    ))
    coordinates = {(chain, int(position), atom): (float(x), float(y), float(z))
                   for chain, position, atom, x, y, z in rows}
    if len(coordinates) != len(rows):
        raise ValueError("Non-unique author atom identity in Audit #15 monomer")
    return coordinates


def examine(catalog_path, backend):
    catalog = json.loads(catalog_path.read_text())
    task, = catalog["tasks"]
    coordinate, = task["coordinates"]
    if task["state"] != "delivered" or not coordinate["available"]:
        raise ValueError("Audit #15 requires a delivered native evaluation")
    out = Path(catalog["run_output"])
    record = json.loads((out / coordinate["artifacts"]["native_beam"]["path"]).read_text())
    run = Path(record["out_dir"])
    selected_coordinate = atom_coordinates(MMCIF2Dict(str(out / coordinate["path"])))
    if run.resolve() != run or not (run / ".framework" / "journal.sqlite").is_file():
        raise ValueError("Keep the original attempt payload when collecting this audit")
    saved = OmegaConf.load(run / "config.yaml")
    scientific_identity = key_for((
        "astrolabe.configured-refinement.scientific/v1", _scientific_config_payload(saved),
    ))
    with Runtime(root=run / ".framework", scientific_contract=scientific_identity,
                 require_existing=True) as runtime, TemporaryDirectory(prefix="audit15-raw-") as tmp:
        attempts = runtime.attempts()
        result, = [attempt.result for attempt in attempts
                   if attempt.status == "completed" and attempt.key.named_round.endswith("/prediction")]
        prediction = runtime.data.get(result, _RAW_PREDICTION_CODEC)
        prepared = runtime.load("configured_refinement/prepare", _PREPARED_CHECKPOINT_CODEC)
        request_id = key_for((
            "configured-sample-confidence", prepared.protocol, prediction.job.id, prediction.candidate.identity,
        )).digest
        scores = restore_scores(prediction.scores, runtime.data, tmp)
        raw, _, frozen = read_configured_sample_confidence(scores, runtime.data, request_id=request_id)
        expected_seed, expected_suffix = (None, "_model_0") if backend == "boltz" else (17, "seed-17_sample-0")
        state, = raw.states
        if (state.state != "A" or len(state.samples) != 2 or not raw.retain_pde_matrix or frozen
                or state.selected.seed != expected_seed or not state.selected.native_id.endswith(expected_suffix)):
            raise ValueError("Unexpected original sample set, selected sample, or retained matrix policy")
        expected_labels = [("A", position) for position in range(1, 21)]
        rows, native_coordinates = [], []
        for sample in state.samples:
            if sample.key.seed != expected_seed:
                raise ValueError("Native sample seed was missing or assigned from request order")
            content = runtime.data.get(sample.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC)
            atoms = atom_coordinates(MMCIF2Dict(StringIO(content.decode())))
            if len(atoms) != 167 or {(chain, position) for chain, position, _ in atoms} != set(expected_labels):
                raise ValueError("Retained sample does not contain the original 167 atoms / 20 physical residues")
            native_coordinates.append(atoms)
            metrics = {metric.name: metric for metric in sample.metrics}
            local, = [metric for metric in metrics.values()
                      if metric.name in {"plddt", "token_plddt", "residue_plddt"}]
            local_axis, = local.axes
            local_values = runtime.data.get(local.values, ArrayCodec())
            if ([(label.chain_id, label.residue_index) for label in local_axis.labels] != expected_labels
                    or local_values.shape != (20,) or not np.isfinite(local_values).all()
                    or local.unit != "fraction" or ((local_values < 0) | (local_values > 1)).any()):
                raise ValueError(f"{sample.key}: pLDDT is not bound to the physical residue axis")
            shapes = {"plddt": list(local_values.shape)}
            for pair in ("pae", "pde"):
                metric = metrics[pair]
                labels = [[(label.chain_id, label.residue_index) for label in axis.labels]
                          for axis in metric.axes]
                values = runtime.data.get(metric.values, ArrayCodec())
                if (labels != [expected_labels, expected_labels] or values.shape != (20, 20)
                        or not np.isfinite(values).all() or metric.unit != "angstrom"):
                    raise ValueError(f"{sample.key}: {pair} is not bound to both physical axes")
                shapes[pair] = list(values.shape)
            representative_difference = None
            if sample.key == state.selected:
                if set(atoms) != set(selected_coordinate):
                    raise ValueError("Selected raw and delivered representative atom identities differ")
                representative_difference = float(np.max(np.abs(
                    np.array([atoms[key] for key in atoms]) -
                    np.array([selected_coordinate[key] for key in atoms])
                )))
                limit = 0.00051 if backend == "boltz" else 0.0
                if representative_difference > limit:
                    raise ValueError("Selected raw and delivered representative coordinates differ")
            rows.append({"native_id": sample.key.native_id, "native_seed": sample.key.seed,
                         "atoms": len(atoms), "axes": shapes,
                         "axis_domain": "A:1..20",
                         "selected": sample.key == state.selected,
                         "representative_max_component_difference_angstrom": representative_difference})
        if native_coordinates[0] == native_coordinates[1]:
            raise ValueError("Two native sample identities presented the same structure")
        print(json.dumps({"backend": backend, "uplift_run": catalog["run_id"],
                          "attempts": dict(Counter(row.status for row in attempts)),
                          "samples": rows}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boltz_catalog", type=Path)
    parser.add_argument("rf3_catalog", type=Path)
    args = parser.parse_args()
    examine(args.boltz_catalog, "boltz")
    examine(args.rf3_catalog, "rf3")
