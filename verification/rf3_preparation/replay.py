"""Replay Foundry RF3 preparation to its model-facing batch on one CPU."""

import argparse
from collections.abc import Mapping
import gzip
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
from unittest.mock import patch

from atomworks.ml.transforms.msa import msa
from biotite.structure import AtomArray
import numpy as np
from rf3.data.pipelines import build_af3_transform_pipeline
from rf3.inference_engines.rf3 import RF3InferenceEngine
import torch

from astrolabe.evaluators.runtime_stages import resident_engine_kernel


SEED = 17
ROWS = 513
QUERY_A = "ACDEFGHIKLMN"
QUERY_B = "PQRSTVWYACDE"
MUTANT = "ACDEWGHIKLMN"


class BatchDelivered(Exception):
    """The native engine reached its device handoff."""


class PreparationEngine(RF3InferenceEngine):
    def __init__(self, device="cpu", **kwargs):
        self.device = device
        super().__init__(ckpt_path="./unused.ckpt", metrics_cfg=None, **kwargs)

    def initialize(self):
        if self.initialized_:
            return
        self.pipeline = build_af3_transform_pipeline(
            is_inference=True, residue_cache_dir=None, run_confidence_head=True,
            **self.transform_overrides,
        )
        self.trainer = SimpleNamespace(fabric=SimpleNamespace(
            world_size=1, global_rank=0, to_device=self.capture_batch,
        ))
        self.initialized_ = True

    def capture_batch(self, batch):
        self.elapsed_ms = (time.perf_counter() - self.started) * 1000
        self.batch = batch
        raise BatchDelivered

    def run(self, **kwargs):
        self.batch = None
        self.started = time.perf_counter()
        try:
            super().run(**kwargs)
        except BatchDelivered:
            return
        raise RuntimeError("Foundry did not deliver a model batch")


def alignment(query, *, edited=False):
    rng = random.Random(1234)
    lines = [">query", query]
    for index in range(1, ROWS):
        positions = list(query)
        positions[index % len(query)] = rng.choice("ACDEFGHIKLMNPQRSTVWY-")
        if index % 3 == 0:
            positions[2] += "g"
        if edited and index % 7 == 1:
            positions[1] = "Y"
        lines.extend((f">synthetic_{index} TaxID={100 + index % 47}", "".join(positions)))
    return "\n".join(lines) + "\n"


def template(path, *, shift=0):
    lines = []
    for residue in range(1, 6):
        for atom, x, y in (("N", 0.0, 0.0), ("CA", 1.4, 0.2), ("C", 2.5, 0.0), ("O", 3.1, 0.9)):
            x += 3.8 * residue
            if residue == 3:
                y += shift
            lines.append(
                f"ATOM  {len(lines)+1:5d} {atom:^4s} ALA T{residue:4d}    "
                f"{x:8.3f}{y:8.3f}{0:8.3f}{1:6.2f}{20:6.2f}          {atom[0]:>2s}\n"
            )
    path.write_text("".join(lines) + "TER\nEND\n")


def inputs(root):
    align_a = root / "a.a3m"
    align_same = root / "same-bytes.a3m"
    align_mutant = root / "mutant.a3m"
    align_b = root / "b.a3m"
    align_gzip = root / "a.a3m.gz"
    for path, query in ((align_a, QUERY_A), (align_same, QUERY_A),
                        (align_mutant, MUTANT), (align_b, QUERY_B)):
        path.write_text(alignment(query))
    with gzip.open(align_gzip, "wt") as stream:
        stream.write(alignment(QUERY_A))
    template(root / "template.pdb")
    template(root / "moved.pdb", shift=1.25)

    def request(name, *, sequence=QUERY_A, source=align_a, chain_id="A",
                template_file="template.pdb", cyclic=False):
        chain = {"seq": sequence, "chain_id": chain_id, "chain_type": "polypeptide(L)"}
        if source is not None:
            chain["msa_path"] = str(source)
        path = root / f"{name}.json"
        path.write_text(json.dumps({
            "name": "synthetic",
            "components": [
                chain,
                {"seq": QUERY_B, "chain_id": "B", "msa_path": str(align_b),
                 "chain_type": "polypeptide(L)"},
                {"path": str(root / template_file)},
            ],
            "template_selection": ["T"],
        }))
        return {"inputs": path, "cyclic_chains": [chain_id] if cyclic else []}

    cases = [
        ("unchanged", request("base"), ["a.a3m", "b.a3m"], []),
        ("same_bytes_new_path", request("same", source=align_same), ["same-bytes.a3m", "b.a3m"], []),
        ("query_with_new_alignment", request("mutant", sequence=MUTANT, source=align_mutant),
         ["mutant.a3m", "b.a3m"], ["mutant.a3m"]),
        ("query_with_same_alignment_bytes", request("only-query", sequence=MUTANT),
         ["a.a3m", "b.a3m"], ["a.a3m"]),
        ("alignment_bytes_at_same_path", request("base"), ["a.a3m", "b.a3m"], ["a.a3m"]),
        ("template_coordinates", request("move-template", template_file="moved.pdb"),
         ["a.a3m", "b.a3m"], []),
        ("covalent_topology", request("cyclize", cyclic=True), ["a.a3m", "b.a3m"], []),
        ("chain_mapping", request("rename", chain_id="C"), ["b.a3m", "a.a3m"], []),
        ("compressed_alignment", request("gzip", source=align_gzip), ["a.a3m.gz", "b.a3m"], ["a.a3m.gz"]),
        ("alignment_removed", request("no-msa", source=None), ["b.a3m"], []),
    ]
    return align_a, cases


def leaves(value, path=""):
    prefix = path + "/" if path else ""
    if isinstance(value, AtomArray):
        yield prefix + "coord", value.coord
        for key in value.get_annotation_categories():
            yield prefix + key, value.get_annotation(key)
        if value.bonds is not None:
            yield prefix + "bonds", value.bonds.as_array()
    elif isinstance(value, torch.Tensor):
        yield path, value.detach().cpu().numpy()
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from leaves(item, prefix + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from leaves(item, prefix + str(index))
    else:
        yield path, np.asarray(value)


def changed(left, right):
    differences = []
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            differences.append(key)
            continue
        before, after = left[key], right[key]
        if before.dtype != after.dtype or not np.array_equal(
            before, after, equal_nan=before.dtype.kind in "fc",
        ):
            differences.append(key)
    return differences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("Hide CUDA devices before running the CPU replay")
    align_a, cases = inputs(args.out.resolve())
    settings = {"n_recycles": 1, "diffusion_batch_size": 1, "num_steps": 2}
    native_parse = msa.load_msa_data_from_path
    parses = []

    def trace_parse(msa_file_path, **kwargs):
        started = time.perf_counter()
        result = native_parse(msa_file_path, **kwargs)
        parses.append({
            "path": Path(msa_file_path).name,
            "rows": len(result["msa"]),
            "ms": round((time.perf_counter() - started) * 1000, 4),
        })
        return result

    def observe(call, engine, request):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        parses.clear()
        call(request)
        loader_ms = next(
            record["processing_time"] * 1000
            for record in engine.batch.__transform_history__
            if record["name"] == "LoadPolymerMSAs"
        )
        stats = {"native_parses": list(parses), "loader_ms": round(loader_ms, 4),
                 "prepare_ms": round(engine.elapsed_ms, 4)}
        return dict(leaves(engine.batch)), stats

    full = PreparationEngine(**settings)
    full.initialize()
    with patch.object(msa, "load_msa_data_from_path", trace_parse):
        for round_id in range(1, args.rounds + 1):
            cached, kernel = resident_engine_kernel(PreparationEngine, {**settings, "device": "cpu"})
            try:
                _, first_request, native_paths, _ = cases[0]
                baseline, full_stats = observe(lambda req: full.run(**req), full, first_request)
                cold, cold_stats = observe(kernel, cached, first_request)
                if changed(baseline, cold) or any(
                    [p["path"] for p in stats["native_parses"]] != native_paths
                    for stats in (full_stats, cold_stats)
                ):
                    raise RuntimeError("Cold cached preparation diverged from native full preparation")
                print(json.dumps({"round": round_id, "case": "cold", "batch_leaves": len(cold),
                                  "full": full_stats, "cached": cold_stats}), flush=True)
                for name, request, full_paths, cached_paths in cases:
                    if name == "alignment_bytes_at_same_path":
                        align_a.write_text(alignment(QUERY_A, edited=True))
                    reference, full_stats = observe(lambda req: full.run(**req), full, request)
                    incremental, cached_stats = observe(kernel, cached, request)
                    if name == "alignment_bytes_at_same_path":
                        align_a.write_text(alignment(QUERY_A))
                    diffs = changed(reference, incremental)
                    if diffs:
                        raise RuntimeError(f"{name}: cached/full model batches differ at {diffs}")
                    for stats, paths in ((full_stats, full_paths), (cached_stats, cached_paths)):
                        if [p["path"] for p in stats["native_parses"]] != paths:
                            raise RuntimeError(f"{name}: expected parse paths {paths}, observed {stats}")
                    changed_fields = changed(baseline, reference)
                    equivalent = name in {"unchanged", "same_bytes_new_path", "compressed_alignment"}
                    if equivalent and changed_fields:
                        raise RuntimeError(f"{name}: equivalent fixture changed {changed_fields}")
                    if not equivalent and not changed_fields:
                        raise RuntimeError(f"{name}: fixture did not change the model batch")
                    print(json.dumps({"round": round_id, "case": name, "batch_leaves": len(reference),
                                      "changed_from_baseline": changed_fields,
                                      "full": full_stats, "cached": cached_stats}), flush=True)
            finally:
                kernel.close()


if __name__ == "__main__":
    main()
