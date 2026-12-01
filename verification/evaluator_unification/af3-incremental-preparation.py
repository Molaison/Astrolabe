"""CPU-only replay of the AF3 host prepare path, stopping at model handoff."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import wraps
import json
import logging
from pathlib import Path
import random
import statistics
import tempfile
import time
from types import SimpleNamespace

import jax
import numpy as np
from omegaconf import OmegaConf
from alphafold3.data import msa, msa_features
from alphafold3.model import features
from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator


class PreparationReceipt:
    def __init__(self):
        self.handoffs = []

    def run_inference_and_extract_for_seed(self, batch, seed, target_name):
        # Nothing after this boundary is executed by this replay.
        self.handoffs.append((batch, seed, target_name))
        return ()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def put_a3m(query, homologs):
    return ">query\n" + query + "\n" + "".join(
        f">sp|P{index:05d}|X_S{index % 15}\n{row}\n"
        for index, row in enumerate(homologs, start=1)
    )


def make_input(depth):
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    rng = random.Random(17)
    query = alphabet * 16
    homologs = []
    for index in range(depth - 1):
        row = list(query)
        for site in rng.sample(range(len(row)), 12):
            row[site] = rng.choice(alphabet + "-")
        row.insert((index * 19) % len(row), "x")
        homologs.append("".join(row))
    other = alphabet[::-1]
    return Input(name="prepare_only", rng_seeds=(17,), chains=(
        ProteinChain(id="A", sequence=query, ptms=(), templates=(),
                     unpaired_msa=put_a3m(query, homologs), paired_msa=""),
        ProteinChain(id="B", sequence=other, ptms=(), templates=(),
                     unpaired_msa=put_a3m(other, ("a" + other,)), paired_msa=""),
    )), homologs


class NativePreparationReplay:
    def __init__(self, model_handoff, config, output_dir, markers):
        self.model_handoff = model_handoff
        self.config = config
        self.output_dir = output_dir
        self.times = defaultdict(float)
        self.encoder_rows = Counter()
        self.marker_rows = Counter()
        self.markers = markers

        native_encoder = msa_features.extract_msa_features

        @wraps(native_encoder)
        def measure_encoder(msa_sequences, chain_poly_type):
            self.encoder_rows["single_call" if len(msa_sequences) == 1 else "multi_call"] += len(msa_sequences)
            for row in msa_sequences:
                if marker := self.markers.get(row):
                    self.marker_rows[marker] += 1
            started = time.perf_counter()
            try:
                return native_encoder(msa_sequences, chain_poly_type)
            finally:
                self.times["row_encoder"] += time.perf_counter() - started

        msa_features.extract_msa_features = measure_encoder

        for name in ("MSA", "Templates", "RefStructure", "AtomCrossAtt", "TokenFeatures",
                     "ConvertModelOutput", "PredictedStructureInfo", "PolymerLigandBondInfo",
                     "LigandLigandBondInfo", "PseudoBetaInfo", "Frames"):
            owner = getattr(features, name)
            original = owner.compute_features

            def measured(*args, name=name, original=original, **kwargs):
                started = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    self.times[name] += time.perf_counter() - started

            owner.compute_features = staticmethod(measured)

    def evaluator(self, *, cache_entries=None):
        config = self.config
        if cache_entries is not None:
            config = OmegaConf.merge(config, {"msa_cache_max_entries": cache_entries})
        evaluator = AlphaFold3Evaluator(self.model_handoff, self.output_dir, config)
        evaluator._request_context = SimpleNamespace(num_tokens={})
        return evaluator

    @staticmethod
    def clear_native_caches():
        # Fresh feature build in the same process; the installed CCD asset and imports stay warm.
        for name in ("_MSA_FEATURES_CACHE", "_REFSTRUCTURE_REFERENCE_CACHE"):
            cache = getattr(features, name, None)
            if cache is not None:
                cache.clear()

    def measure(self, label, evaluator, fold, *, error=None):
        self.times.clear()
        self.encoder_rows.clear()
        self.marker_rows.clear()
        self.model_handoff.handoffs.clear()
        started = time.perf_counter()
        try:
            evaluator.run_function(evaluator.prepare_input({"AB": fold}))
        except (msa.Error, ValueError) as failure:
            if error is None or error not in str(failure):
                raise
            return self._rejected(label, failure)
        require(error is None, f"{label}: expected native rejection")
        elapsed = time.perf_counter() - started
        require(len(self.model_handoff.handoffs) == 1, f"{label}: missing or duplicate handoff")
        batch, seed, name = self.model_handoff.handoffs[0]
        require((seed, name) == (17, fold.name), f"{label}: seed or target changed")
        receipt = dict(case=label, wall_ms=round(elapsed * 1000, 3),
                       native_encoder_rows=dict(self.encoder_rows),
                       native_encoder_markers=dict(self.marker_rows),
                       native_stage_ms={key: round(value * 1000, 3) for key, value in self.times.items()})
        print(json.dumps(receipt), flush=True)
        return batch, receipt

    def _rejected(self, label, failure):
        require(not self.model_handoff.handoffs, f"{label}: invalid MSA reached the model")
        message = str(failure).split("target_sequence:")[0].strip()
        print(json.dumps(dict(case=label, handoffs=0, native_error=message)), flush=True)
        return type(failure), str(failure)


def same_layout(first, second, label):
    for field in ("chain_id", "res_id", "res_name", "atom_name", "atom_element", "chain_type"):
        left, right = getattr(first, field), getattr(second, field)
        require(np.array_equal(left, right), f"{label}: layout field {field} changed")


def compare(first, second, label):
    require(first.keys() == second.keys(), f"{label}: native keys changed")
    arrays = [key for key, value in first.items() if value.dtype.kind != "O"]
    for key in arrays:
        left, right = first[key], second[key]
        require(left.dtype == right.dtype and np.array_equal(left, right), f"{label}: {key} differs")
    axes = ("token_atoms_layout", "flat_output_layout")
    for key in axes:
        same_layout(first[key].item(), second[key].item(), label)
    print(json.dumps(dict(parity=label, arrays=len(arrays), physical_axes=axes)), flush=True)


def replace_a(fold, query, homologs):
    chain_a, chain_b = fold.chains
    return replace(fold, chains=(
        replace(chain_a, sequence=query, unpaired_msa=put_a3m(query, homologs)), chain_b,
    ))


def run(args):
    require(all(device.platform == "cpu" for device in jax.devices()), "CPU device required")
    config = OmegaConf.load(args.config).evaluator.alphafold3
    settings = {key: config[key] for key in ("bucket_size", "bucket_pad_tolerance", "buckets",
                                           "refstructure_workers", "refstructure_cache",
                                           "refstructure_cache_max_entries", "msa_cache",
                                           "msa_cache_max_entries")}
    print(json.dumps(dict(backend="cpu", jax=jax.__version__, numpy=np.__version__,
                          af3_features=features.__file__, encoder=msa_features.__file__,
                          native_whole_msa_cache=hasattr(features, "_MSA_FEATURES_CACHE"),
                          native_refstructure_cache=hasattr(features, "_REFSTRUCTURE_REFERENCE_CACHE"),
                          settings=settings, chain_A_depth=args.depth, seed=17)), flush=True)
    fold, homologs = make_input(args.depth)
    original_query = fold.chains[0].sequence
    mutation_site = 8
    query = original_query[:mutation_site] + "W" + original_query[mutation_site + 1:]
    changed = replace_a(fold, query, homologs)
    changed_homologs = homologs.copy()
    changed_homologs[0] = "q" + changed_homologs[0]
    changed_dependency = replace_a(fold, query, changed_homologs)
    incorrect_homologs = changed_homologs.copy()
    incorrect_homologs[0] = incorrect_homologs[0] + "A"
    bad_row = replace_a(fold, query, incorrect_homologs)
    stale_query = replace(changed, chains=(
        replace(changed.chains[0], unpaired_msa=fold.chains[0].unpaired_msa), fold.chains[1],
    ))
    with tempfile.TemporaryDirectory(prefix="af3-prepare-only.") as directory:
        markers = {query: "changed_query", changed_homologs[0]: "changed_homolog",
                   homologs[-1]: "unchanged_homolog"}
        replay = NativePreparationReplay(PreparationReceipt(), config, Path(directory), markers)
        replay.measure("asset_warmup", replay.evaluator(), replace(fold, chains=(fold.chains[1],)))
        local_times = []
        for round_number in range(1, args.rounds + 1):
            replay.clear_native_caches()
            warm = replay.evaluator()
            original, first = replay.measure(f"{round_number}/first", warm, fold)
            identical, _ = replay.measure(f"{round_number}/identical", warm, fold)
            incremental, partial = replay.measure(f"{round_number}/query_only", warm, changed)
            updated, invalidation = replay.measure(f"{round_number}/changed_homolog_insertion",
                                                  warm, changed_dependency)
            compare(original, identical, "identical input")
            require(np.flatnonzero(original["aatype"] != incremental["aatype"]).tolist()
                    == [mutation_site], "query mutation did not change exactly its token")
            require(np.argwhere(original["msa"] != incremental["msa"]).tolist() == [[0, mutation_site]],
                    "query mutation changed an unexpected MSA cell")
            require(np.array_equal(original["asym_id"], incremental["asym_id"])
                    and np.array_equal(original["residue_index"], incremental["residue_index"])
                    and np.array_equal(original["token_index"], incremental["token_index"]),
                    "single query substitution shifted the token axes")
            changed_deletions = np.argwhere(incremental["deletion_matrix"] != updated["deletion_matrix"])
            require(changed_deletions.tolist() == [[1, 0]], "changed homolog insertion did not affect its column")
            replay.clear_native_caches()
            cold_query, _ = replay.measure(f"{round_number}/query_only_cold", replay.evaluator(cache_entries=0), changed)
            replay.clear_native_caches()
            cold_dependency, _ = replay.measure(f"{round_number}/changed_homolog_insertion_cold",
                                                replay.evaluator(cache_entries=0), changed_dependency)
            compare(incremental, cold_query, "changed query vs fresh build")
            compare(updated, cold_dependency, "changed homolog vs fresh build")
            local_times.append((first["wall_ms"], partial["wall_ms"], invalidation["wall_ms"]))
            if args.expect_reuse:
                for label, receipt in (("query", partial), ("homolog", invalidation)):
                    actual = sum(receipt["native_encoder_rows"].values())
                    require(0 < actual <= 12, f"{label}: expected only changed/dependency rows, encoded {actual}")
                    markers = receipt["native_encoder_markers"]
                    require(markers.get(f"changed_{label}", 0) and "unchanged_homolog" not in markers,
                            f"{label}: native encoder did not receive just the affected rows")
            elif hasattr(features, "_MSA_FEATURES_CACHE"):
                require(partial["native_encoder_rows"].get("multi_call") == args.depth,
                        "baseline did not reproduce full mutated-chain re-encoding")
        disabled = replay.evaluator(cache_entries=0)
        replay.measure("zero_entries_first", disabled, fold)
        _, disabled_query = replay.measure("zero_entries_query_only", disabled, changed)
        require(disabled_query["native_encoder_rows"].get("multi_call", 0) >= args.depth,
                "zero native MSA cache entries did not disable row reuse")
        bad_warm = replay.measure("invalid_width_warm", warm, bad_row, error="Invalid shape")
        replay.clear_native_caches()
        bad_cold = replay.measure("invalid_width_cold", replay.evaluator(), bad_row, error="Invalid shape")
        require(bad_warm == bad_cold, "incompatible width failed differently after reuse")
        replay.measure("stale_query", warm, stale_query, error="is not the query_sequence")
        print(json.dumps(dict(median_wall_ms=dict(zip(
            ("first", "query_only", "changed_homolog_insertion"),
            (statistics.median(values) for values in zip(*local_times, strict=True)), strict=True,
        )))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/components/evaluator.yaml"))
    parser.add_argument("--depth", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--expect-reuse", action="store_true")
    logging.getLogger().setLevel(logging.WARNING)
    args = parser.parse_args()
    if args.depth < 3 or args.rounds < 1:
        parser.error("requires at least three MSA rows and one round")
    run(args)
