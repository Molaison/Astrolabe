"""Controlled AF3 native responses for the public configured refinement CLI.

The CPU replay supplies InferenceResult objects at the native return boundary.
Copy this file to sitecustomize.py on an isolated PYTHONPATH so spawned
workers receive the same response and log each actual evaluator request.
"""

import json
import os
from pathlib import Path


def install_replay(events):
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np
    from alphafold3.model.model import InferenceResult
    from alphafold3.structure.parsing import from_atom_arrays

    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator
    from astrolabe.evaluators import af3_predictions
    from astrolabe.evaluators.wrappers import alphafold3 as wrapper

    def record(phase, **fields):
        with events.open("a") as log:
            print(json.dumps(dict(phase=phase, pid=os.getpid(), **fields), sort_keys=True), file=log)

    def construct(config):
        record("construction")
        return SimpleNamespace()

    def native_sample(index):
        xs, confidence = (((0, 15, 3), (80, 40, 60)), ((15, 0, 3), (20, 100, 80)))[index]
        pde = (
            ((1, 4, 2), (5, 1, 8), (16, 10, 1)),
            ((1, 13, 14), (17, 1, 6), (9, 12, 1)),
        )[index]
        structure = from_atom_arrays(
            name=f"cpu-replay-{index}", res_id=np.array([1, 2, 1], dtype=np.int32),
            chain_id=np.array(["A", "A", "B"], dtype=object),
            chain_type=np.full(3, "polypeptide(L)", dtype=object),
            res_name=np.array(["ALA", "GLY", "GLY"], dtype=object),
            atom_name=np.full(3, "CA", dtype=object), atom_element=np.full(3, "C", dtype=object),
            atom_x=np.array(xs, dtype=np.float32), atom_y=np.zeros(3, dtype=np.float32),
            atom_z=np.zeros(3, dtype=np.float32), atom_b_factor=np.array(confidence, dtype=np.float32),
        )
        side = np.array([0.5, 0.6], dtype=np.float32)
        pairs = np.array([[0.5, 0.7], [0.7, 0.6]], dtype=np.float32)
        return InferenceResult(
            structure,
            {"full_pae": np.full((3, 3), 6., dtype=np.float32),
             "full_pde": np.asarray(pde, dtype=np.float32),
             "contact_probs": np.full((3, 3), 0.5, dtype=np.float32)},
            {"token_chain_ids": np.array(["A", "A", "B"]), "token_res_ids": np.array([1, 2, 1]),
             "astrolabe_reference_frame_mask": np.ones(3, dtype=bool),
             "ptm": 0.6, "iptm": 0.7, "ranking_score": 0.9 - 0.1 * index,
             "fraction_disordered": 0.0, "has_clash": False,
             "predicted_distance_error": 3. + 4 * index,
             "iptm_ichain": side, "iptm_xchain": side, "chain_pair_iptm": pairs,
             "chain_pair_pae_min": pairs, "pae_ichain": side, "pae_xchain": side},
            model_id=b"cpu-replay",
        )

    def native_return(self, inputs):
        folds = {state: [[chain.id, chain.sequence] for chain in fold.chains]
                 for state, fold in inputs.items()}
        seeds = {state: list(fold.rng_seeds) for state, fold in inputs.items()}
        record("native_response", folds=folds, seeds=seeds)
        return {
            state: [wrapper.ResultsForSeed(
                seed=seed, inference_results=[native_sample(0), native_sample(1)], full_fold_input=fold,
            )]
            for state, fold in inputs.items() for seed, in (fold.rng_seeds,)
        }

    extract = af3_predictions._sample_metrics

    def extract_with_independent_pde_axes(result, **kwargs):
        metrics = extract(result, **kwargs)
        # The producer's AF3 PyTree normally has a common token order. Use a
        # controlled equivalent layout to exercise separate row/column labels.
        second = result.metadata["ranking_score"] < 0.9
        rows, cols = ((2, 0, 1), (1, 2, 0)) if second else ((1, 2, 0), (2, 0, 1))
        out = []
        for metric in metrics:
            if metric.name == "full_pde":
                axes = tuple(replace(axis, labels=tuple(axis.labels[i] for i in order))
                             for axis, order in zip(metric.axes, (rows, cols), strict=True))
                if second and os.environ.get("ASTROLABE_IZO29_REPLAY_MISSING_AXIS"):
                    axes = (axes[0], replace(axes[1], labels=None))
                metric = replace(metric, values=metric.values[np.ix_(rows, cols)], axes=axes)
            out.append(metric)
        return tuple(out)

    wrapper.alphafold3_setup = construct
    AlphaFold3Evaluator.run_function = native_return
    af3_predictions._sample_metrics = extract_with_independent_pde_axes

    stop = os.environ.get("ASTROLABE_IZO29_REPLAY_STOP")
    if stop:
        from astrolabe.design import refinement_worker

        complete = refinement_worker._complete

        def stop_publication(path, payload):
            is_score = "score_receipt" in payload
            if (stop == "score" and is_score) or (stop == "raw" and not is_score):
                record(f"interrupted_before_{stop}_publication")
                raise RuntimeError(f"controlled interruption before {stop} publication")
            return complete(path, payload)

        refinement_worker._complete = stop_publication


def describe_root(receipt_path):
    from tempfile import TemporaryDirectory

    from astrolabe.design.configured_frozen_af3 import read_configured_frozen_af3
    from astrolabe.design.configured_sample_confidence import read_configured_sample_confidence
    from astrolabe.design.native_scores import restore_scores
    from astrolabe.design.refinement_worker import _blob, read_root_prediction

    receipt, data, _ = read_root_prediction(receipt_path)
    request_id = receipt["_request_hash"]
    with TemporaryDirectory(prefix="izo29-root-") as structures:
        scores = restore_scores(_blob(receipt["raw_scores"]), data, structures)
        base = (read_configured_frozen_af3(scores, data, request_id=request_id)
                if hasattr(scores, "frozen_af3_raw") else None)
        raw, _, frozen = read_configured_sample_confidence(
            scores, data, request_id=request_id, frozen_af3=base,
        )
        print("Raw", request_id, "retain_pde_matrix", raw.retain_pde_matrix,
              "native sidecars", len(receipt["sidecars"]))
        for state in raw.states:
            print("state", state.state, "selected", state.selected)
            for sample in state.samples:
                print("sample", sample.key, "coordinates",
                      sample.coordinates.relative_path if sample.coordinates else None)
                for metric in sample.metrics:
                    print(metric.name, metric.unit, data.get(metric.values).tolist(),
                          [tuple((label.chain_id, label.residue_index) for label in axis.labels)
                           for axis in metric.axes])
        for query, rows in frozen.items():
            print("frozen", query)
            for row in rows:
                print(row.key, row.angstrom, row.selected_axes, row.missing_reason)


if __name__ == "sitecustomize" and (log := os.environ.get("ASTROLABE_IZO29_REPLAY_EVENTS")):
    install_replay(Path(log))


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        describe_root(Path(path))
