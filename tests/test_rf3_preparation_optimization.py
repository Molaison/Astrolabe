"""Unit and regression coverage for the RF3 preparation/reuse optimizations.

Covers:
- ``preparation_cache`` LRU/byte-budget caching, same-length diffs, and
  content-addressed static file staging.
- ``rf3_conformer`` in-process single-file loading (zero ProcessPoolExecutor
  fork) and REPLACE conformer validation.
- ``rf3_daemon`` timeout-strategy switching, in-process residue conformer
  caching, REPLACE bypass, component parse reuse, and same-length input reuse.
- ``rf3.py`` template/MSA/conformer staging reuse through
  ``StaticFileArtifactCache`` and ``PreparationCache``.
"""
from __future__ import annotations

import concurrent.futures
import copy
import enum
import inspect
import io
import json
import os
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain as BioChain
from Bio.PDB.Model import Model as BioModel
from Bio.PDB.Residue import Residue as BioResidue
from Bio.PDB.Structure import Structure as BioStructure
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, Ligand, ProteinChain, Template
from astrolabe.evaluators import preparation_cache as prep_cache
from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    SameLengthSequenceDiff,
    StaticFileArtifactCache,
    diff_same_length_sequences,
    estimate_size_bytes,
    file_stat_signature,
    preparation_reuse_enabled,
    sha256_bytes,
)
from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator, _materialize_msa
from astrolabe.evaluators.wrappers import rf3_conformer, rf3_daemon


# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------

class FakeGroundTruthConformerPolicy(enum.IntEnum):
    IGNORE = 0
    ADD = 1
    REPLACE = 2


class FakeMol:
    def __init__(self, n_conformers: int = 1, n_atoms: int = 3) -> None:
        self._n_conformers = int(n_conformers)
        self._n_atoms = int(n_atoms)

    def GetNumConformers(self) -> int:
        return self._n_conformers

    def GetNumAtoms(self) -> int:
        return self._n_atoms


class FakeAtomArray:
    """Small AtomArray-like object used by the conformer helpers."""

    def __init__(
        self,
        res_name,
        coord=None,
        *,
        chain_id=None,
        res_id=None,
        element=None,
        annotations=None,
    ) -> None:
        names = [str(value) for value in res_name]
        count = len(names)
        self.res_name = np.asarray(names, dtype=object)
        self.coord = (
            np.zeros((count, 3), dtype=float)
            if coord is None
            else np.asarray(coord, dtype=float).reshape(count, 3)
        )
        self.chain_id = np.asarray(
            [str(value) for value in (chain_id if chain_id is not None else ["A"] * count)],
            dtype=object,
        )
        self.res_id = np.asarray(
            list(res_id) if res_id is not None else list(range(1, count + 1)), dtype=int
        )
        self.element = np.asarray(
            [str(value) for value in (element if element is not None else ["C"] * count)],
            dtype=object,
        )
        self.atom_name = np.asarray(
            [f"{name}{index + 1}" for index, name in enumerate(names)], dtype=object
        )
        self.charge = np.zeros(count, dtype=float)
        self._annotations = {
            key: np.array(value) for key, value in (annotations or {}).items()
        }

    def __len__(self) -> int:
        return int(self.res_name.shape[0])

    def get_annotation_categories(self):
        return list(self._annotations)

    def set_annotation(self, name, values):
        self._annotations[str(name)] = np.asarray(values)

    def get_annotation(self, name):
        return self._annotations[str(name)]

    def __getattr__(self, name):
        # AtomWorks exposes annotation arrays as plain attributes.
        annotations = self.__dict__.get("_annotations")
        if annotations is not None and name in annotations:
            return annotations[name]
        raise AttributeError(name)

    @property
    def is_input_file_templated(self):
        return self._annotations.get("is_input_file_templated", np.zeros(len(self), dtype=bool))

    def copy(self):
        return FakeAtomArray(
            self.res_name.copy(),
            self.coord.copy(),
            chain_id=self.chain_id.copy(),
            res_id=self.res_id.copy(),
            element=self.element.copy(),
            annotations={key: value.copy() for key, value in self._annotations.items()},
        )


class FakeInferenceInput:
    def __init__(
        self,
        *,
        atom_array,
        chain_info=None,
        example_id=None,
        template_selection=None,
        ground_truth_conformer_selection=None,
        cyclic_chains=None,
    ) -> None:
        self.atom_array = atom_array
        self.chain_info = dict(chain_info or {})
        self.example_id = example_id
        self.template_selection = template_selection
        self.ground_truth_conformer_selection = ground_truth_conformer_selection
        self.cyclic_chains = cyclic_chains

    def model_copy(self, *, update):
        cloned = object.__new__(type(self))
        cloned.__dict__ = dict(self.__dict__)
        cloned.__dict__.update(update)
        return cloned


class FakeNativeInput:
    def __init__(
        self,
        atom_array,
        *,
        template_selection=None,
        ground_truth_conformer_selection=None,
    ) -> None:
        self.atom_array = atom_array
        self.template_selection = template_selection
        self.ground_truth_conformer_selection = ground_truth_conformer_selection


def _install_package(monkeypatch, name: str):
    module = types.ModuleType(name)
    module.__path__ = []  # mark as a package for import machinery
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _link(parent, attr: str, child) -> None:
    setattr(parent, attr, child)


def _install_fake_rf3_inference(monkeypatch, inference_module: types.ModuleType):
    rf3_pkg = _install_package(monkeypatch, "rf3")
    utils = _install_package(monkeypatch, "rf3.utils")
    _link(rf3_pkg, "utils", utils)
    _link(utils, "inference", inference_module)
    monkeypatch.setitem(sys.modules, "rf3.utils.inference", inference_module)
    return rf3_pkg


def _install_fake_atomworks_enums(monkeypatch):
    atomworks = _install_package(monkeypatch, "atomworks")
    enums = _install_package(monkeypatch, "atomworks.enums")
    enums.GroundTruthConformerPolicy = FakeGroundTruthConformerPolicy
    _link(atomworks, "enums", enums)
    return atomworks, enums


def _component_sequence(payload: dict) -> dict[str, str]:
    sequences: dict[str, str] = {}
    for index, component in enumerate(payload.get("components") or []):
        if "seq" in component:
            chain_id = str(component.get("chain_id") or f"__seq_{index}")
            sequences[chain_id] = str(component["seq"])
    return sequences


def _build_fake_input_from_payload(payload: dict) -> FakeInferenceInput:
    sequences = _component_sequence(payload)
    res_names: list[str] = []
    chain_ids: list[str] = []
    for chain_id, sequence in sequences.items():
        res_names.extend(list(sequence))
        chain_ids.extend([chain_id] * len(sequence))
    chain_info = {}
    for component in payload.get("components") or []:
        chain_id = component.get("chain_id")
        if chain_id:
            chain_info[str(chain_id)] = {
                "sequence": str(component.get("seq", "")),
                "msa_path": component.get("msa_path"),
            }
    return FakeInferenceInput(
        atom_array=FakeAtomArray(res_names, chain_id=chain_ids or None),
        chain_info=chain_info,
        example_id=payload.get("name"),
        template_selection=payload.get("template_selection"),
        ground_truth_conformer_selection=payload.get("ground_truth_conformer_selection"),
    )


def _write_rf3_input_json(
    path: Path,
    sequences: dict[str, str],
    *,
    name: str = "AB",
    msa_paths: dict[str, str] | None = None,
    template_selection=None,
    ground_truth_conformer_selection=None,
) -> Path:
    components = []
    for chain_id, sequence in sequences.items():
        component = {"seq": sequence, "chain_id": chain_id}
        if msa_paths and chain_id in msa_paths:
            component["msa_path"] = msa_paths[chain_id]
        components.append(component)
    payload = {
        "name": name,
        "components": components,
        "bonds": [],
        "template_selection": list(template_selection or []),
        "ground_truth_conformer_selection": list(ground_truth_conformer_selection or []),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# preparation_cache.PreparationCache
# ---------------------------------------------------------------------------

def test_preparation_cache_lru_eviction_by_entry_count() -> None:
    cache = PreparationCache(max_entries=2, max_bytes=1_000_000, size_fn=lambda _: 1)
    assert cache.put("a", 1) is True
    assert cache.put("b", 2) is True
    assert cache.get("a") == 1  # refresh recency: order is now b, a
    assert cache.put("c", 3) is True
    assert len(cache) == 2
    assert "b" not in cache
    assert "a" in cache and "c" in cache
    assert cache.evictions == 1
    assert cache.stats()["entries"] == 2


def test_preparation_cache_lru_eviction_by_byte_budget() -> None:
    cache = PreparationCache(max_entries=10, max_bytes=100, size_fn=len)
    assert cache.put("a", b"x" * 40)
    assert cache.put("b", b"y" * 40)
    assert cache.bytes_used == 80
    assert cache.put("c", b"z" * 40)
    assert cache.bytes_used == 80
    assert "a" not in cache
    assert cache.get("a") is None
    assert cache.evictions == 1


def test_preparation_cache_rejects_entry_larger_than_byte_budget() -> None:
    cache = PreparationCache(max_entries=10, max_bytes=100, size_fn=len)
    assert cache.put("small", b"x" * 10)
    assert cache.put("big", b"y" * 200) is False
    assert "big" not in cache
    assert cache.bytes_used == 10
    # Replacing an existing oversized entry also removes the stale value.
    assert cache.put("small", b"z" * 200) is False
    assert "small" not in cache
    assert cache.bytes_used == 0


def test_preparation_cache_disable_via_zero_limits() -> None:
    for cache in (
        PreparationCache(max_entries=0),
        PreparationCache(max_bytes=0),
    ):
        assert cache.put("k", b"value") is False
        assert len(cache) == 0
        assert cache.get("k") is None
        assert cache.stats()["hits"] == 0
        assert cache.stats()["misses"] == 1


def test_preparation_cache_stats_and_invalidate_clear() -> None:
    cache = PreparationCache(max_entries=4, max_bytes=1_000_000, size_fn=lambda _: 1)
    assert cache.get("missing") is None
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    stats = cache.stats()
    assert stats == {
        "entries": 2,
        "max_entries": 4,
        "bytes_used": 2,
        "max_bytes": 1_000_000,
        "hits": 1,
        "misses": 1,
        "evictions": 0,
    }
    assert cache.invalidate("a") is True
    assert cache.invalidate("a") is False
    assert stats["bytes_used"] == 2 and cache.bytes_used == 1
    cache.clear()
    assert len(cache) == 0 and cache.bytes_used == 0
    assert cache.hits == 1 and cache.misses == 1
    cache.clear(reset_stats=True)
    assert cache.hits == 0 and cache.misses == 0 and cache.evictions == 0
    assert cache.stats()["bytes_used"] == 0


def test_preparation_cache_copy_fn_isolates_values() -> None:
    cache = PreparationCache(
        max_entries=2, max_bytes=1_000_000, size_fn=lambda _: 1, copy_fn=copy.deepcopy
    )
    original = {"value": [1, 2, 3]}
    cache.put("k", original)
    original["value"].append(4)  # stored copy is unaffected
    first = cache.get("k")
    first["value"].append(5)
    second = cache.get("k")
    assert second == {"value": [1, 2, 3]}


def test_preparation_cache_get_or_compute_hits_and_misses() -> None:
    cache = PreparationCache(max_entries=2, max_bytes=1_000_000, size_fn=lambda _: 1)
    calls: list[int] = []

    def compute() -> list[int]:
        calls.append(1)
        return [len(calls)]

    first = cache.get_or_compute("k", compute)
    assert first == [1]
    second = cache.get_or_compute("k", compute)
    assert second == [1]
    assert calls == [1]
    assert cache.hits == 1
    assert cache.misses == 1


def test_preparation_cache_get_or_compute_returns_value_when_oversized() -> None:
    cache = PreparationCache(max_entries=4, max_bytes=10, size_fn=len)
    value = cache.get_or_compute("k", lambda: b"x" * 20)
    assert value == b"x" * 20
    assert len(cache) == 0
    assert cache.misses == 1


def test_preparation_cache_thread_safety_entry_and_byte_bounds() -> None:
    cache = PreparationCache(max_entries=8, max_bytes=4096, size_fn=len)
    errors: list[BaseException] = []
    get_count = 0
    get_lock = threading.Lock()

    def worker(worker_id: int) -> None:
        nonlocal get_count
        try:
            for index in range(200):
                key = f"{worker_id}-{index % 16}"
                cache.put(key, b"x" * (index % 64 + 1))
                with get_lock:
                    get_count += 1
                cache.get(key)
                cache.get(f"missing-{worker_id}-{index}")
                with get_lock:
                    get_count += 1
        except BaseException as exc:  # pragma: no cover - failure capture
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    stats = cache.stats()
    assert stats["entries"] <= cache.max_entries
    assert stats["bytes_used"] <= cache.max_bytes
    assert stats["hits"] + stats["misses"] == get_count


def test_preparation_cache_concurrent_get_or_compute_consistent() -> None:
    cache = PreparationCache(max_entries=4, max_bytes=1_000_000, size_fn=lambda _: 1)
    build_calls: list[int] = []
    barrier = threading.Barrier(8)
    results: list[int] = []
    lock = threading.Lock()

    def compute() -> int:
        with lock:
            build_calls.append(1)
        return 42

    def worker() -> None:
        barrier.wait(timeout=10)
        value = cache.get_or_compute("shared", compute)
        with lock:
            results.append(value)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == [42] * 8
    assert len(build_calls) >= 1
    assert cache.get("shared") == 42
    assert cache.stats()["entries"] == 1


def test_estimate_size_bytes_handles_common_values() -> None:
    assert estimate_size_bytes(None) > 0
    assert estimate_size_bytes(b"x" * 17) == 17
    assert estimate_size_bytes(np.zeros(10, dtype=np.float32)) == 40
    assert estimate_size_bytes({"key": [1, 2, 3]}) > 0
    fake_mol = FakeMol(n_conformers=2, n_atoms=10)
    assert estimate_size_bytes(fake_mol) > 0
    fake_array = FakeAtomArray(["ALA", "GLY"], coord=np.zeros((2, 3)))
    assert estimate_size_bytes(fake_array) > 0


@pytest.mark.parametrize("value", ["off", "0", "false", "no", "disable", "disabled"])
def test_preparation_reuse_disabled_values(monkeypatch, value: str) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", value)
    assert preparation_reuse_enabled() is False


@pytest.mark.parametrize("value", ["on", "1", "true", "yes", "enable", "enabled"])
def test_preparation_reuse_enabled_values(monkeypatch, value: str) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", value)
    assert preparation_reuse_enabled() is True


def test_preparation_reuse_unknown_value_uses_default(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "maybe")
    assert preparation_reuse_enabled(default=True) is True
    assert preparation_reuse_enabled(default=False) is False


def test_preparation_reuse_evaluator_specific_switch(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setenv("ASTROLABE_TEST_REUSE", "0")
    assert preparation_reuse_enabled("ASTROLABE_TEST_REUSE") is False
    monkeypatch.setenv("ASTROLABE_TEST_REUSE", "1")
    assert preparation_reuse_enabled("ASTROLABE_TEST_REUSE", default=False) is True
    # The global kill switch always wins.
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    assert preparation_reuse_enabled("ASTROLABE_TEST_REUSE") is False


# ---------------------------------------------------------------------------
# preparation_cache.diff_same_length_sequences
# ---------------------------------------------------------------------------

def test_diff_same_length_identical_sequences() -> None:
    diff = diff_same_length_sequences({"A": "ACDE"}, {"A": "ACDE"})
    assert diff is not None
    assert diff.is_identical is True
    assert diff.total_mutations == 0
    assert diff.mutations == {}
    assert diff.chain_ids == ("A",)
    assert diff.lengths == {"A": 4}
    assert diff.mutated_chain_ids == ()


def test_diff_same_length_single_chain_point_mutations() -> None:
    diff = diff_same_length_sequences({"A": "ACDE"}, {"A": "AXDX"})
    assert diff is not None
    assert diff.is_identical is False
    assert diff.mutations == {"A": (1, 3)}
    assert diff.total_mutations == 2
    assert diff.mutated_chain_ids == ("A",)
    assert diff.lengths == {"A": 4}


def test_diff_same_length_multi_chain_mutations() -> None:
    prev = {"A": "AAAA", "B": "GGGG", "C": "CCCC"}
    curr = {"A": "AAAT", "B": "GGGG", "C": "CCCA"}
    diff = diff_same_length_sequences(prev, curr)
    assert diff is not None
    assert diff.chain_ids == ("A", "B", "C")
    assert diff.mutations == {"A": (3,), "C": (3,)}
    assert diff.mutated_chain_ids == ("A", "C")
    assert diff.total_mutations == 2
    assert diff.lengths == {"A": 4, "B": 4, "C": 4}


def test_diff_same_length_returns_none_for_length_change() -> None:
    assert diff_same_length_sequences({"A": "ACDE"}, {"A": "ACDEF"}) is None


def test_diff_same_length_returns_none_for_chain_id_mismatch() -> None:
    assert diff_same_length_sequences({"A": "ACDE"}, {"B": "ACDE"}) is None


def test_diff_same_length_returns_none_for_chain_order_change() -> None:
    # Same keys, different insertion order: topology changed for consumers that
    # rely on deterministic chain order.
    assert diff_same_length_sequences({"A": "AAAA", "B": "BBBB"}, {"B": "BBBB", "A": "AAAA"}) is None


def test_diff_same_length_returns_none_when_chain_added() -> None:
    assert diff_same_length_sequences({"A": "AAAA"}, {"A": "AAAA", "B": "BBBB"}) is None


def test_diff_same_length_handles_empty_sequences() -> None:
    diff = diff_same_length_sequences({"A": ""}, {"A": ""})
    assert diff is not None
    assert diff.is_identical is True
    assert diff.lengths == {"A": 0}


def test_same_length_sequence_diff_dataclass_is_frozen() -> None:
    diff = SameLengthSequenceDiff(
        chain_ids=("A",), lengths={"A": 4}, mutated_positions=(("A", (1,)),)
    )
    assert diff.mutations == {"A": (1,)}
    with pytest.raises(Exception):
        diff.chain_ids = ("B",)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# preparation_cache.StaticFileArtifactCache
# ---------------------------------------------------------------------------

def _count_atomic_writes(monkeypatch) -> dict[str, int]:
    counter = {"writes": 0}
    original = StaticFileArtifactCache._atomic_write_bytes

    def counting(target_path, data):
        counter["writes"] += 1
        return original(target_path, data)

    monkeypatch.setattr(StaticFileArtifactCache, "_atomic_write_bytes", staticmethod(counting))
    return counter


def test_static_file_cache_skips_rewrite_when_digest_matches(tmp_path, monkeypatch) -> None:
    counter = _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    target = tmp_path / "nested" / "input.a3m"
    cache.stage_bytes(target, b">q\nACDE\n")
    stat_before = target.stat()
    assert counter["writes"] == 1
    assert cache.writes == 1

    cache.stage_bytes(target, b">q\nACDE\n")
    stat_after = target.stat()
    assert counter["writes"] == 1
    assert cache.skip_hits == 1
    assert cache.writes == 1
    assert (stat_after.st_ino, stat_after.st_mtime_ns, stat_after.st_size) == (
        stat_before.st_ino,
        stat_before.st_mtime_ns,
        stat_before.st_size,
    )


def test_static_file_cache_cold_cache_verifies_existing_disk_content(tmp_path, monkeypatch) -> None:
    counter = _count_atomic_writes(monkeypatch)
    target = tmp_path / "existing.cif"
    target.write_bytes(b"data_existing\n")
    cold_cache = StaticFileArtifactCache()
    cold_cache.stage_bytes(target, b"data_existing\n")
    assert counter["writes"] == 0
    assert cold_cache.skip_hits == 1
    assert target.read_bytes() == b"data_existing\n"


def test_static_file_cache_rewrites_when_content_changes(tmp_path, monkeypatch) -> None:
    counter = _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    target = tmp_path / "input.a3m"
    cache.stage_bytes(target, b"first")
    first_inode = target.stat().st_ino

    cache.stage_bytes(target, b"second-content")
    assert counter["writes"] == 2
    assert cache.writes == 2
    assert target.read_bytes() == b"second-content"
    assert target.stat().st_ino != first_inode


def test_static_file_cache_hardlinks_identical_content_across_paths(tmp_path, monkeypatch) -> None:
    _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    first = tmp_path / "step_001" / "chain.a3m"
    second = tmp_path / "step_002" / "chain.a3m"
    cache.stage_bytes(first, b">q\nACDE\n")
    cache.stage_bytes(second, b">q\nACDE\n")

    assert cache.writes == 1
    assert cache.hardlink_hits == 1
    assert cache.hits == 1
    assert first.read_bytes() == second.read_bytes()
    assert os.stat(first).st_ino == os.stat(second).st_ino


def test_static_file_cache_hardlink_rewrite_does_not_corrupt_other_step(tmp_path, monkeypatch) -> None:
    _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    first = tmp_path / "step_001" / "chain.a3m"
    second = tmp_path / "step_002" / "chain.a3m"
    cache.stage_bytes(first, b">q\nACDE\n")
    cache.stage_bytes(second, b">q\nACDE\n")
    assert os.stat(first).st_ino == os.stat(second).st_ino

    # Rewriting step 1 must atomically replace its inode, leaving step 2 intact.
    cache.stage_bytes(first, b">q\nACDF\n")
    assert first.read_bytes() == b">q\nACDF\n"
    assert second.read_bytes() == b">q\nACDE\n"
    assert os.stat(first).st_ino != os.stat(second).st_ino


def test_static_file_cache_invalidates_stale_hardlink_source(tmp_path, monkeypatch) -> None:
    _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    first = tmp_path / "step_001" / "chain.a3m"
    second = tmp_path / "step_002" / "chain.a3m"
    cache.stage_bytes(first, b">q\nACDE\n")
    # Simulate an external writer replacing the cached source with different bytes.
    # (The size changes so the stat signature detects the stale source.)
    first.write_bytes(b"tampered content")
    cache.stage_bytes(second, b">q\nACDE\n")
    assert second.read_bytes() == b">q\nACDE\n"
    assert cache.writes == 2
    assert cache.hardlink_hits == 0


def test_static_file_cache_allow_hardlink_false_writes_independently(tmp_path, monkeypatch) -> None:
    counter = _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    first = tmp_path / "step_001" / "chain.a3m"
    second = tmp_path / "step_002" / "chain.a3m"
    cache.stage_bytes(first, b"same")
    cache.stage_bytes(second, b"same", allow_hardlink=False)
    assert counter["writes"] == 2
    assert cache.hardlink_hits == 0
    assert os.stat(first).st_ino != os.stat(second).st_ino


def test_static_file_cache_disabled_py_env_always_writes(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    counter = _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    target = tmp_path / "chain.a3m"
    cache.stage_bytes(target, b"same")
    cache.stage_bytes(target, b"same")
    assert counter["writes"] == 2
    assert cache.writes == 2
    assert cache.skip_hits == 0
    assert cache.hardlink_hits == 0
    assert target.read_bytes() == b"same"


def test_static_file_cache_evaluator_specific_env_var(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setenv("ASTROLABE_TEST_REUSE", "0")
    counter = _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache(env_var="ASTROLABE_TEST_REUSE")
    target = tmp_path / "chain.a3m"
    cache.stage_bytes(target, b"same")
    cache.stage_bytes(target, b"same")
    assert counter["writes"] == 2
    assert cache.skip_hits == 0


def test_static_file_cache_stage_text_and_file(tmp_path, monkeypatch) -> None:
    _count_atomic_writes(monkeypatch)
    cache = StaticFileArtifactCache()
    text_target = tmp_path / "msa.a3m"
    cache.stage_text(text_target, ">q\nACDE\n")
    assert text_target.read_text(encoding="utf-8") == ">q\nACDE\n"

    source = tmp_path / "source.cif"
    source.write_bytes(b"data_test\n")
    file_target = tmp_path / "copy.cif"
    cache.stage_file(source, file_target)
    assert file_target.read_bytes() == b"data_test\n"

    stats = cache.stats()
    assert stats["writes"] == 2
    assert stats["misses"] == cache.misses == 2
    assert stats["hits"] == cache.hits
    assert stats["entries"] >= 1
    assert cache.evictions >= 0


def test_sha256_helpers_match(tmp_path) -> None:
    payload = b"content"
    path = tmp_path / "payload.bin"
    path.write_bytes(payload)
    assert sha256_bytes(payload) == prep_cache.sha256_file(path)
    signature = file_stat_signature(path)
    assert signature is not None and len(signature) == 4
    assert file_stat_signature(tmp_path) is None
    assert file_stat_signature(tmp_path / "missing.bin") is None


# ---------------------------------------------------------------------------
# rf3_conformer: zero-fork in-process loading
# ---------------------------------------------------------------------------

def _install_single_path_inference(monkeypatch, process_single, *, prepare_fallback=None):
    inference = types.ModuleType("rf3.utils.inference")
    inference._process_single_path = process_single
    if prepare_fallback is not None:
        inference.prepare_inference_inputs_from_paths = prepare_fallback
    _install_fake_rf3_inference(monkeypatch, inference)
    return inference


def _forbid_process_pool(monkeypatch) -> None:
    def _boom(*args, **kwargs):  # pragma: no cover - should never run
        raise AssertionError("ProcessPoolExecutor must not be used for in-process preparation")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _boom)


def test_prepare_single_input_in_process_uses_process_single_path_without_fork(
    tmp_path, monkeypatch
) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")
    native = FakeNativeInput(FakeAtomArray(["ALA"]))
    calls: list[dict] = []

    def process_single(
        path,
        *,
        existing_outputs_dir=None,
        sharding_pattern=None,
        template_selection=None,
        ground_truth_conformer_selection=None,
        add_missing_atoms=True,
    ):
        calls.append(
            {
                "path": path,
                "existing_outputs_dir": existing_outputs_dir,
                "sharding_pattern": sharding_pattern,
                "template_selection": template_selection,
                "ground_truth_conformer_selection": ground_truth_conformer_selection,
                "add_missing_atoms": add_missing_atoms,
            }
        )
        return native

    _install_single_path_inference(monkeypatch, process_single)
    _forbid_process_pool(monkeypatch)

    run_kwargs = {
        "inputs": str(input_path),
        "existing_outputs_dir": str(tmp_path / "out"),
        "sharding_pattern": None,
        "template_selection": ["A"],
        "ground_truth_conformer_selection": ["A"],
        "add_missing_atoms": False,
    }
    assert rf3_conformer.prepare_single_input_in_process(run_kwargs) is True
    assert run_kwargs["inputs"] is native
    assert len(calls) == 1
    assert calls[0]["path"] == input_path
    assert calls[0]["existing_outputs_dir"] == str(tmp_path / "out")
    assert calls[0]["template_selection"] == ["A"]
    assert calls[0]["ground_truth_conformer_selection"] == ["A"]
    assert calls[0]["add_missing_atoms"] is False


def test_load_inference_inputs_in_process_filters_unsupported_signature(
    tmp_path, monkeypatch
) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")
    native = FakeNativeInput(FakeAtomArray(["ALA"]))
    seen: list[str] = []

    def process_single(path):
        seen.append(str(path))
        return [native]

    _install_single_path_inference(monkeypatch, process_single)
    run_kwargs = {"inputs": input_path, "add_missing_atoms": True}
    loaded = rf3_conformer.load_inference_inputs_in_process(run_kwargs, fallback_to_pool=False)
    assert loaded == [native]
    assert seen == [str(input_path)]


def test_prepare_single_input_in_process_returns_false_without_process_single(
    tmp_path, monkeypatch
) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")

    inference = types.ModuleType("rf3.utils.inference")
    _install_fake_rf3_inference(monkeypatch, inference)
    run_kwargs = {"inputs": str(input_path)}
    assert rf3_conformer.prepare_single_input_in_process(run_kwargs) is False
    assert run_kwargs["inputs"] == str(input_path)


def test_prepare_single_input_in_process_returns_false_for_directory(tmp_path, monkeypatch) -> None:
    directory = tmp_path / "inputs"
    directory.mkdir()
    called: list[str] = []

    def process_single(path):  # pragma: no cover - must not be called
        called.append(str(path))
        return FakeNativeInput(FakeAtomArray(["ALA"]))

    _install_single_path_inference(monkeypatch, process_single)
    run_kwargs = {"inputs": str(directory)}
    assert rf3_conformer.prepare_single_input_in_process(run_kwargs) is False
    assert called == []
    assert run_kwargs["inputs"] == str(directory)


def test_prepare_single_input_in_process_returns_false_for_already_loaded_input(monkeypatch) -> None:
    native = FakeNativeInput(FakeAtomArray(["ALA"]))
    run_kwargs = {"inputs": native}
    assert rf3_conformer.prepare_single_input_in_process(run_kwargs) is False
    assert run_kwargs["inputs"] is native


def test_prepare_single_input_in_process_handles_missing_rf3(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "rf3", None)
    monkeypatch.delitem(sys.modules, "rf3.utils", raising=False)
    monkeypatch.delitem(sys.modules, "rf3.utils.inference", raising=False)
    run_kwargs = {"inputs": str(input_path)}
    assert rf3_conformer.prepare_single_input_in_process(run_kwargs) is False
    assert run_kwargs["inputs"] == str(input_path)


def test_prepare_single_input_in_process_returns_false_when_process_single_returns_none(
    tmp_path, monkeypatch
) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")
    _install_single_path_inference(monkeypatch, lambda path: None)
    run_kwargs = {"inputs": str(input_path)}
    assert rf3_conformer.prepare_single_input_in_process(run_kwargs) is False
    assert run_kwargs["inputs"] == str(input_path)


def test_load_inference_inputs_falls_back_to_pool_helper(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")
    native = FakeNativeInput(FakeAtomArray(["ALA"]))
    fallback_calls: list[dict] = []

    def process_single(path, *, required_unknown_parameter):  # noqa: ANN001 - signature probe
        raise AssertionError("should not be called")

    def prepare_fallback(
        inputs=None,
        *,
        existing_outputs_dir=None,
        sharding_pattern=None,
        template_selection=None,
        ground_truth_conformer_selection=None,
        add_missing_atoms=True,
    ):
        fallback_calls.append(
            {
                "inputs": inputs,
                "template_selection": template_selection,
                "ground_truth_conformer_selection": ground_truth_conformer_selection,
                "add_missing_atoms": add_missing_atoms,
            }
        )
        return [native]

    _install_single_path_inference(
        monkeypatch, process_single, prepare_fallback=prepare_fallback
    )
    run_kwargs = {"inputs": str(input_path), "template_selection": ["A"], "add_missing_atoms": True}
    assert rf3_conformer.prepare_single_input_in_process(run_kwargs) is False
    loaded = rf3_conformer.load_inference_inputs_in_process(run_kwargs, fallback_to_pool=True)
    assert loaded == [native]
    assert fallback_calls[0]["inputs"] == str(input_path)
    assert fallback_calls[0]["template_selection"] == ["A"]


def test_invoke_with_signature_uses_positional_only_parameters() -> None:
    def target(path, /, *, flag=True):
        return path, flag

    matched, result = rf3_conformer._invoke_with_signature(
        target, {"path": "x", "flag": False}
    )
    assert matched is True
    assert result == ("x", False)

    def requires_missing(path, /, *, required):
        return path, required  # pragma: no cover - never called

    matched, result = rf3_conformer._invoke_with_signature(requires_missing, {"path": "x"})
    assert matched is False and result is None


# ---------------------------------------------------------------------------
# rf3_conformer: REPLACE conformer validation
# ---------------------------------------------------------------------------

def _install_replace_environment(monkeypatch, apply_mask):
    _install_fake_atomworks_enums(monkeypatch)
    inference = types.ModuleType("rf3.utils.inference")
    inference.apply_atom_selection_mask = apply_mask
    _install_fake_rf3_inference(monkeypatch, inference)
    return inference


def _fake_apply_mask(atoms, selections):
    mask = np.zeros(len(atoms), dtype=bool)
    for selection in selections:
        if selection == "lig":
            mask |= atoms._lig_mask
        elif selection == "tmpl":
            mask |= atoms._tmpl_mask
        elif selection == "none":
            continue
        else:  # pragma: no cover - guard against unexpected selectors
            raise AssertionError(f"unexpected selector {selection!r}")
    return mask


def _replace_atom_array(*, templated=False, nan_coord=False):
    elements = ["C", "C", "N"]
    coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    if nan_coord:
        coords[1] = [float("nan"), 0.0, 0.0]
    atoms = FakeAtomArray(["UNL", "UNL", "GLY"], coords, element=elements)
    atoms._lig_mask = np.array([True, True, False])
    atoms._tmpl_mask = np.array([False, False, True])
    if templated:
        atoms.set_annotation("is_input_file_templated", np.array([True, False, False]))
    return atoms


def test_prepare_replaced_conformers_marks_policy_without_fork(monkeypatch) -> None:
    _install_replace_environment(monkeypatch, _fake_apply_mask)
    atoms = _replace_atom_array()
    native = FakeNativeInput(atoms, template_selection=[], ground_truth_conformer_selection=[])
    run_kwargs = {"inputs": native}

    rf3_conformer.prepare_replaced_conformers(run_kwargs, ["lig"])
    assert run_kwargs["inputs"] is native
    policy = atoms.get_annotation("ground_truth_conformer_policy")
    assert policy[0] == FakeGroundTruthConformerPolicy.REPLACE
    assert policy[1] == FakeGroundTruthConformerPolicy.REPLACE
    assert policy[2] == FakeGroundTruthConformerPolicy.IGNORE


def test_prepare_replaced_conformers_loads_single_file_without_pool_helper(
    tmp_path, monkeypatch
) -> None:
    _install_replace_environment(monkeypatch, _fake_apply_mask)
    atoms = _replace_atom_array()
    native = FakeNativeInput(atoms, template_selection=[], ground_truth_conformer_selection=[])
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")
    calls: list[str] = []

    def process_single(path):  # pragma: no cover - verified via calls
        calls.append(str(path))
        return [native]

    process_single.__name__ = "_process_single_path"
    inference = sys.modules["rf3.utils.inference"]
    inference._process_single_path = process_single
    _forbid_process_pool(monkeypatch)

    run_kwargs = {"inputs": str(input_path)}
    rf3_conformer.prepare_replaced_conformers(run_kwargs, ["lig"])
    assert calls == [str(input_path)]
    assert run_kwargs["inputs"] is native
    assert atoms.get_annotation("ground_truth_conformer_policy")[0] == FakeGroundTruthConformerPolicy.REPLACE


def test_prepare_replaced_conformers_rejects_template_conflict(monkeypatch) -> None:
    _install_replace_environment(monkeypatch, _fake_apply_mask)
    atoms = _replace_atom_array()
    atoms._tmpl_mask = np.array([True, False, False])
    native = FakeNativeInput(atoms, template_selection=["tmpl"], ground_truth_conformer_selection=[])
    with pytest.raises(ValueError, match="conflicts with a template or ADD selection"):
        rf3_conformer.prepare_replaced_conformers({"inputs": native}, ["lig"])


def test_prepare_replaced_conformers_rejects_add_conflict(monkeypatch) -> None:
    _install_replace_environment(monkeypatch, _fake_apply_mask)
    atoms = _replace_atom_array()
    atoms._tmpl_mask = np.array([False, True, False])
    native = FakeNativeInput(
        atoms, template_selection=[], ground_truth_conformer_selection=["tmpl"]
    )
    with pytest.raises(ValueError, match="conflicts with a template or ADD selection"):
        rf3_conformer.prepare_replaced_conformers({"inputs": native}, ["lig"])


def test_prepare_replaced_conformers_rejects_non_finite_geometry(monkeypatch) -> None:
    _install_replace_environment(monkeypatch, _fake_apply_mask)
    atoms = _replace_atom_array(nan_coord=True)
    native = FakeNativeInput(atoms, template_selection=[], ground_truth_conformer_selection=[])
    with pytest.raises(ValueError, match="finite native ligand heavy atoms"):
        rf3_conformer.prepare_replaced_conformers({"inputs": native}, ["lig"])


def test_prepare_replaced_conformers_rejects_hydrogen_only_selection(monkeypatch) -> None:
    _install_replace_environment(monkeypatch, _fake_apply_mask)
    atoms = FakeAtomArray(["UNL", "UNL"], element=["H", "H"])
    atoms._lig_mask = np.array([True, True])
    atoms._tmpl_mask = np.array([False, False])
    native = FakeNativeInput(atoms, template_selection=[], ground_truth_conformer_selection=[])
    with pytest.raises(ValueError, match="finite native ligand heavy atoms"):
        rf3_conformer.prepare_replaced_conformers({"inputs": native}, ["lig"])


def test_prepare_replaced_conformers_rejects_native_templating(monkeypatch) -> None:
    _install_replace_environment(monkeypatch, _fake_apply_mask)
    atoms = _replace_atom_array(templated=True)
    native = FakeNativeInput(atoms, template_selection=[], ground_truth_conformer_selection=[])
    with pytest.raises(ValueError, match="conflicts with native templating"):
        rf3_conformer.prepare_replaced_conformers({"inputs": native}, ["lig"])


# ---------------------------------------------------------------------------
# rf3_daemon: timeout strategy
# ---------------------------------------------------------------------------

def _make_reference_transform():
    cls = type("GetAF3ReferenceMoleculeFeatures", (), {})
    transform = cls()
    transform.timeout_strategy = "subprocess"
    transform.generate_conformers_kwargs = {"timeout_strategy": "subprocess"}
    return transform


def _install_fake_af3_reference_module(monkeypatch, *, accepts_timeout=True):
    calls: list[str] = []
    atomworks = _install_package(monkeypatch, "atomworks")
    ml = _install_package(monkeypatch, "atomworks.ml")
    transforms = _install_package(monkeypatch, "atomworks.ml.transforms")
    af3 = types.ModuleType("atomworks.ml.transforms.af3_reference_molecule")
    monkeypatch.setitem(sys.modules, "atomworks.ml.transforms.af3_reference_molecule", af3)
    _link(atomworks, "ml", ml)
    _link(ml, "transforms", transforms)
    _link(transforms, "af3_reference_molecule", af3)

    if accepts_timeout:
        def get_af3_reference_molecule_features(
            atom_array=None, *, timeout_strategy="subprocess", **kwargs
        ):
            calls.append(timeout_strategy)
            return timeout_strategy
    else:
        def get_af3_reference_molecule_features(atom_array=None):
            calls.append("no-timeout-arg")
            return "no-timeout-arg"

    af3.get_af3_reference_molecule_features = get_af3_reference_molecule_features
    return af3, calls


def test_resolve_rf3_timeout_strategy_defaults_to_signal(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_RF3_TIMEOUT_STRATEGY", raising=False)
    assert rf3_daemon.resolve_rf3_timeout_strategy() == "signal"
    assert rf3_daemon.resolve_rf3_timeout_strategy("SIGNAL") == "signal"
    assert rf3_daemon.resolve_rf3_timeout_strategy(" subprocess ") == "subprocess"


def test_resolve_rf3_timeout_strategy_honors_env(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_TIMEOUT_STRATEGY", "subprocess")
    assert rf3_daemon.resolve_rf3_timeout_strategy() == "subprocess"
    # Explicit argument wins over the environment.
    assert rf3_daemon.resolve_rf3_timeout_strategy("signal") == "signal"


def test_resolve_rf3_timeout_strategy_rejects_invalid(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_TIMEOUT_STRATEGY", "thread")
    with pytest.raises(ValueError, match="Unsupported ASTROLABE_RF3_TIMEOUT_STRATEGY"):
        rf3_daemon.resolve_rf3_timeout_strategy()
    with pytest.raises(ValueError, match="Unsupported ASTROLABE_RF3_TIMEOUT_STRATEGY"):
        rf3_daemon.resolve_rf3_timeout_strategy("thread")


def test_configure_timeout_strategy_patches_nested_pipeline(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_RF3_TIMEOUT_STRATEGY", raising=False)
    af3, calls = _install_fake_af3_reference_module(monkeypatch)
    transform = _make_reference_transform()
    inner = types.SimpleNamespace(transforms=[transform])
    pipeline = types.SimpleNamespace(transforms=[inner])
    engine = types.SimpleNamespace(pipeline=pipeline)

    info = rf3_daemon.configure_rf3_timeout_strategy(engine, strategy="signal")
    assert info["strategy"] == "signal"
    assert info["patched_transforms"] == 1
    assert info["patched_module_fn"] is True
    assert transform.timeout_strategy == "signal"
    assert transform.generate_conformers_kwargs["timeout_strategy"] == "signal"

    assert af3.get_af3_reference_molecule_features() == "signal"
    assert af3.get_af3_reference_molecule_features(timeout_strategy="subprocess") == "signal"
    assert calls == ["signal", "signal"]


def test_configure_timeout_strategy_can_opt_back_into_subprocess(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_RF3_TIMEOUT_STRATEGY", raising=False)
    af3, calls = _install_fake_af3_reference_module(monkeypatch)
    transform = _make_reference_transform()
    engine = types.SimpleNamespace(pipeline=types.SimpleNamespace(transforms=[transform]))

    rf3_daemon.configure_rf3_timeout_strategy(engine, strategy="signal")
    info = rf3_daemon.configure_rf3_timeout_strategy(engine, strategy="subprocess")
    assert info["strategy"] == "subprocess"
    assert transform.timeout_strategy == "subprocess"
    assert transform.generate_conformers_kwargs["timeout_strategy"] == "subprocess"

    # The wrapper only rewrites timeouts while the active strategy is "signal".
    assert af3.get_af3_reference_molecule_features() == "subprocess"
    assert af3.get_af3_reference_molecule_features(timeout_strategy="signal") == "signal"
    assert calls[-2:] == ["subprocess", "signal"]


def test_configure_timeout_strategy_uses_env_var(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_TIMEOUT_STRATEGY", "subprocess")
    af3, _ = _install_fake_af3_reference_module(monkeypatch)
    transform = _make_reference_transform()
    engine = types.SimpleNamespace(pipeline=types.SimpleNamespace(transforms=[transform]))
    info = rf3_daemon.configure_rf3_timeout_strategy(engine)
    assert info["strategy"] == "subprocess"
    assert transform.timeout_strategy == "subprocess"


def test_configure_timeout_strategy_handles_missing_atomworks(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "atomworks", None)
    monkeypatch.delitem(sys.modules, "atomworks.ml", raising=False)
    monkeypatch.delitem(sys.modules, "atomworks.ml.transforms.af3_reference_molecule", raising=False)
    transform = _make_reference_transform()
    engine = types.SimpleNamespace(pipeline=types.SimpleNamespace(transforms=[transform]))
    info = rf3_daemon.configure_rf3_timeout_strategy(engine, strategy="signal")
    assert info["patched_transforms"] == 1
    assert info["patched_module_fn"] is False
    assert transform.timeout_strategy == "signal"


def test_patch_reference_module_refuses_incompatible_signature(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "atomworks", None)
    monkeypatch.delitem(sys.modules, "atomworks.ml", raising=False)
    af3, calls = _install_fake_af3_reference_module(monkeypatch, accepts_timeout=False)
    assert rf3_daemon._patch_af3_reference_module_timeout_strategy("signal") is False
    # The fake function is untouched and never wrapped.
    assert af3.get_af3_reference_molecule_features() == "no-timeout-arg"
    assert calls == ["no-timeout-arg"]


# ---------------------------------------------------------------------------
# rf3_daemon: RF3ConformerCache
# ---------------------------------------------------------------------------

def test_conformer_cache_defaults_to_strict_cold_start_rng(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_RF3_CONFORMER_CACHE", raising=False)
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    cache = rf3_daemon.RF3ConformerCache()
    assert cache.enabled is False
    assert cache.stats()["enabled"] is False


def test_conformer_cache_residue_hits_and_misses(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    cache = rf3_daemon.RF3ConformerCache()
    mol = FakeMol(n_conformers=2, n_atoms=8)

    assert cache.lookup_residue_mol("ALA", 1) is None
    assert cache.misses == 1
    assert cache.remember_residue_mol("ALA", mol) is True
    # Smaller conformer counts never replace a richer cached entry.
    assert cache.remember_residue_mol("ALA", FakeMol(n_conformers=1)) is False
    cached = cache.lookup_residue_mol("ALA", 2)
    assert cached is not mol
    assert isinstance(cached, FakeMol)
    assert cached.GetNumConformers() == mol.GetNumConformers()
    assert cache.hits == 1
    assert cache.lookup_residue_mol("ALA", 3) is None
    assert cache.misses == 2

    stats = cache.stats()
    assert stats["hits"] == 1 and stats["misses"] == 2
    assert stats["entries"] == 1
    assert stats["enabled"] is True


def test_conformer_cache_rejects_zero_conformer_mol() -> None:
    cache = rf3_daemon.RF3ConformerCache()
    assert cache.remember_residue_mol("ALA", FakeMol(n_conformers=0)) is False
    assert cache.lookup_residue_mol("ALA", 1) is None


def test_conformer_cache_returns_independent_mol_copies(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    cache = rf3_daemon.RF3ConformerCache()
    mol = FakeMol(n_conformers=2)
    assert cache.remember_residue_mol("ALA", mol) is True
    first = cache.lookup_residue_mol("ALA", 1)
    second = cache.lookup_residue_mol("ALA", 1)
    assert first is not mol and second is not mol and first is not second

    built = cache.get_or_build_replace_mol(("key",), lambda: mol)
    again = cache.get_or_build_replace_mol(("key",), lambda: mol)
    assert built is not mol and again is not mol and built is not again


@pytest.mark.parametrize(
    ("env", "expected_enabled"),
    [
        (None, False),
        ("1", True),
        ("0", False),
        ("off", False),
    ],
)
def test_conformer_cache_enabled_env_switch(monkeypatch, env, expected_enabled) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.delenv("ASTROLABE_RF3_CONFORMER_CACHE", raising=False)
    if env is not None:
        monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", env)
    cache = rf3_daemon.RF3ConformerCache()
    assert cache.enabled is expected_enabled


def test_conformer_cache_global_kill_switch(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    cache = rf3_daemon.RF3ConformerCache(enabled=True)
    assert cache.enabled is False


def test_conformer_cache_explicit_disable(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.delenv("ASTROLABE_RF3_CONFORMER_CACHE", raising=False)
    cache = rf3_daemon.RF3ConformerCache(enabled=False)
    assert cache.enabled is False


def test_conformer_cache_replace_mol_cache_builds_once(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    cache = rf3_daemon.RF3ConformerCache()
    build_calls: list[int] = []

    def build() -> FakeMol:
        build_calls.append(1)
        return FakeMol(n_conformers=1)

    first = cache.get_or_build_replace_mol(("key",), build)
    second = cache.get_or_build_replace_mol(("key",), build)
    assert first is not second
    assert isinstance(first, FakeMol) and isinstance(second, FakeMol)
    assert build_calls == [1]
    stats = cache.stats()
    assert stats["replace_mol_cache_hits"] == 1
    assert stats["replace_mol_cache_misses"] == 1


def test_conformer_cache_clear_resets(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_RF3_CONFORMER_CACHE", raising=False)
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    cache = rf3_daemon.RF3ConformerCache()
    cache.remember_residue_mol("ALA", FakeMol())
    cache.lookup_residue_mol("ALA", 1)
    cache.record_replace_bypass()
    cache.clear(reset_stats=True)
    stats = cache.stats()
    assert stats["hits"] == 0 and stats["misses"] == 0
    assert stats["entries"] == 0
    assert stats["replace_bypass_hits"] == 0


def test_replace_residue_names_and_cache_key(monkeypatch) -> None:
    _install_fake_atomworks_enums(monkeypatch)
    atoms = FakeAtomArray(
        ["UNL", "GLY"],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        annotations={
            "ground_truth_conformer_policy": np.array(
                [FakeGroundTruthConformerPolicy.REPLACE, FakeGroundTruthConformerPolicy.IGNORE]
            )
        },
    )
    assert rf3_daemon._replace_residue_names(atoms) == frozenset({"UNL"})

    key = rf3_daemon._replace_residue_cache_key(atoms)
    again = rf3_daemon._replace_residue_cache_key(atoms.copy())
    assert key == again

    moved = atoms.copy()
    moved.coord[0, 0] = 5.0
    assert rf3_daemon._replace_residue_cache_key(moved) != key

    no_policy = FakeAtomArray(["GLY"])
    assert rf3_daemon._replace_residue_names(no_policy) == frozenset()


def test_residue_stoichiometry_counts_residues() -> None:
    atoms = FakeAtomArray(
        ["ALA", "ALA", "GLY"],
        chain_id=["A", "A", "A"],
        res_id=[1, 1, 2],
    )
    assert rf3_daemon._residue_stoichiometry(atoms) == {"ALA": 1, "GLY": 1}


# ---------------------------------------------------------------------------
# rf3_daemon: REPLACE conformer bypass + reference-molecule forward cache
# ---------------------------------------------------------------------------

class _BypassEnvironment:
    def __init__(self, monkeypatch, *, sample_fn):
        self.build_calls: list[dict] = []
        self.orig_calls: list[tuple] = []
        atomworks, enums = _install_fake_atomworks_enums(monkeypatch)
        io_module = _install_package(monkeypatch, "atomworks.io")
        tools = _install_package(monkeypatch, "atomworks.io.tools")
        rdkit_module = types.ModuleType("atomworks.io.tools.rdkit")
        monkeypatch.setitem(sys.modules, "atomworks.io.tools.rdkit", rdkit_module)
        _link(atomworks, "io", io_module)
        _link(io_module, "tools", tools)
        _link(tools, "rdkit", rdkit_module)

        def atom_array_to_rdkit(atom_array, *, hydrogen_policy=None):
            self.build_calls.append({"hydrogen_policy": hydrogen_policy})
            return FakeMol(n_conformers=1, n_atoms=len(atom_array))

        rdkit_module.atom_array_to_rdkit = atom_array_to_rdkit

        ml = _install_package(monkeypatch, "atomworks.ml")
        transforms = _install_package(monkeypatch, "atomworks.ml.transforms")
        af3 = types.ModuleType("atomworks.ml.transforms.af3_reference_molecule")
        rdkit_utils = types.ModuleType("atomworks.ml.transforms.rdkit_utils")
        monkeypatch.setitem(sys.modules, af3.__name__, af3)
        monkeypatch.setitem(sys.modules, rdkit_utils.__name__, rdkit_utils)
        _link(atomworks, "ml", ml)
        _link(ml, "transforms", transforms)
        _link(transforms, "af3_reference_molecule", af3)
        _link(transforms, "rdkit_utils", rdkit_utils)

        def wrapped_sample(*args, **kwargs):
            self.orig_calls.append((args, kwargs))
            return ("orig", args[0] if args else kwargs.get("atom_array"))

        af3.sample_rdkit_conformer_for_atom_array = sample_fn or wrapped_sample
        rdkit_utils.sample_rdkit_conformer_for_atom_array = sample_fn or wrapped_sample
        self.af3 = af3


def _replace_ready_atom_array():
    return FakeAtomArray(
        ["UNL", "UNL"],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        annotations={
            "ground_truth_conformer_policy": np.array(
                [FakeGroundTruthConformerPolicy.REPLACE] * 2
            )
        },
    )


def test_replace_conformer_bypass_installs_and_caches(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setattr(rf3_daemon, "_ACTIVE_CONFORMER_CACHE", None)
    env = _BypassEnvironment(monkeypatch, sample_fn=None)
    cache = rf3_daemon.RF3ConformerCache()

    first = rf3_daemon.install_rf3_replace_conformer_bypass(cache)
    assert first == {"installed": True, "reason": "installed"}
    second = rf3_daemon.install_rf3_replace_conformer_bypass(cache)
    assert second == {"installed": True, "reason": "already_installed"}

    atoms = _replace_ready_atom_array()
    result = env.af3.sample_rdkit_conformer_for_atom_array(atoms)
    assert isinstance(result, FakeAtomArray)
    assert result is not atoms
    assert np.array_equal(result.coord, atoms.coord)
    assert env.orig_calls == []
    assert env.build_calls == [{"hydrogen_policy": "remove"}]
    assert cache.replace_bypass_hits == 1

    # Same geometry reuses the cached mol instead of rebuilding.
    second_result = env.af3.sample_rdkit_conformer_for_atom_array(atoms.copy())
    assert isinstance(second_result, FakeAtomArray)
    assert len(env.build_calls) == 1
    assert cache.replace_bypass_hits == 2
    assert cache.stats()["replace_mol_cache_hits"] == 1


def test_replace_conformer_bypass_returns_mol_when_requested(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setattr(rf3_daemon, "_ACTIVE_CONFORMER_CACHE", None)
    env = _BypassEnvironment(monkeypatch, sample_fn=None)
    cache = rf3_daemon.RF3ConformerCache()
    rf3_daemon.install_rf3_replace_conformer_bypass(cache)

    cloned, mol = env.af3.sample_rdkit_conformer_for_atom_array(
        _replace_ready_atom_array(), return_mol=True
    )
    assert isinstance(cloned, FakeAtomArray)
    assert isinstance(mol, FakeMol)
    assert mol.GetNumConformers() == 1
    assert env.orig_calls == []


def test_replace_conformer_bypass_positional_return_mol(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setattr(rf3_daemon, "_ACTIVE_CONFORMER_CACHE", None)

    def sample_pos(atom_array, seed, return_mol=False):
        return ("orig", atom_array, seed, return_mol)

    env = _BypassEnvironment(monkeypatch, sample_fn=sample_pos)
    cache = rf3_daemon.RF3ConformerCache()
    rf3_daemon.install_rf3_replace_conformer_bypass(cache)

    cloned, mol = env.af3.sample_rdkit_conformer_for_atom_array(_replace_ready_atom_array(), 7, True)
    assert isinstance(cloned, FakeAtomArray)
    assert isinstance(mol, FakeMol)
    assert env.orig_calls == []


@pytest.mark.parametrize(
    "atoms_factory",
    [
        lambda: FakeAtomArray(["UNL"], [[0.0, 0.0, 0.0]]),
        lambda: FakeAtomArray(
            ["UNL"],
            [[float("nan"), 0.0, 0.0]],
            annotations={
                "ground_truth_conformer_policy": np.array(
                    [FakeGroundTruthConformerPolicy.REPLACE]
                )
            },
        ),
    ],
    ids=["no-replace-policy", "non-finite-coords"],
)
def test_replace_conformer_bypass_falls_back_for_ineligible_residues(
    monkeypatch, atoms_factory
) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setattr(rf3_daemon, "_ACTIVE_CONFORMER_CACHE", None)
    env = _BypassEnvironment(monkeypatch, sample_fn=None)
    cache = rf3_daemon.RF3ConformerCache()
    rf3_daemon.install_rf3_replace_conformer_bypass(cache)

    result = env.af3.sample_rdkit_conformer_for_atom_array(atoms_factory())
    assert result[0] == "orig"
    assert len(env.orig_calls) == 1
    assert cache.replace_bypass_hits == 0


def test_replace_conformer_bypass_disabled_by_env(monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "0")
    monkeypatch.setattr(rf3_daemon, "_ACTIVE_CONFORMER_CACHE", None)
    env = _BypassEnvironment(monkeypatch, sample_fn=None)
    cache = rf3_daemon.RF3ConformerCache()
    rf3_daemon.install_rf3_replace_conformer_bypass(cache)

    result = env.af3.sample_rdkit_conformer_for_atom_array(_replace_ready_atom_array())
    assert result[0] == "orig"
    assert len(env.orig_calls) == 1
    assert cache.replace_bypass_hits == 0


class _ForwardTransform:
    def __init__(self) -> None:
        self.use_cached_conformers = True
        self.max_conformers_per_residue = None
        self.save_rdkit_mols = False
        self.seen_data: list[dict] = []
        self.save_flags: list[bool] = []
        self.result: dict = {}

    def forward(self, data):
        # Shallow snapshot: preserve object identity for the injected cache payload.
        self.seen_data.append(dict(data))
        self.save_flags.append(self.save_rdkit_mols)
        return dict(self.result)


def test_reference_molecule_forward_reuses_residue_conformers(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setitem(sys.modules, "atomworks", None)
    monkeypatch.delitem(sys.modules, "atomworks.ml", raising=False)

    transform = _ForwardTransform()
    mol = FakeMol(n_conformers=1)
    transform.result = {"rdkit": {"ALA": mol}}
    cache = rf3_daemon.RF3ConformerCache()
    wrapper = rf3_daemon._CachedReferenceMoleculeForward(transform, cache)
    data = {"atom_array": FakeAtomArray(["ALA"])}

    first = wrapper(data)
    assert "cached_residue_level_data" not in data
    assert "rdkit" not in first  # save_rdkit_mols defaulted off; mol cached then dropped
    assert transform.save_flags == [True]
    assert transform.save_rdkit_mols is False

    second = wrapper({"atom_array": FakeAtomArray(["ALA"])})
    injected = transform.seen_data[-1]["cached_residue_level_data"]["residues"]["ALA"]["mol"]
    assert injected is not mol
    assert isinstance(injected, FakeMol)
    assert injected.GetNumConformers() == mol.GetNumConformers()
    assert cache.hits == 1 and cache.misses == 1
    assert "rdkit" not in second


def test_reference_molecule_forward_preserves_disk_entries(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setitem(sys.modules, "atomworks", None)
    monkeypatch.delitem(sys.modules, "atomworks.ml", raising=False)

    transform = _ForwardTransform()
    transform.save_rdkit_mols = True
    mol = FakeMol(n_conformers=2)
    transform.result = {"rdkit": {"ALA": mol}}
    cache = rf3_daemon.RF3ConformerCache()
    wrapper = rf3_daemon._CachedReferenceMoleculeForward(transform, cache)

    disk_mol = FakeMol(n_conformers=3)
    data = {
        "atom_array": FakeAtomArray(["ALA"]),
        "cached_residue_level_data": {"residues": {"ALA": {"mol": disk_mol}}},
    }
    result = wrapper(data)
    # Disk entry already has enough conformers: cache was not consulted.
    assert cache.misses == 0
    assert transform.seen_data[-1]["cached_residue_level_data"]["residues"]["ALA"]["mol"] is disk_mol
    # Original data payload restored after the call.
    assert data["cached_residue_level_data"]["residues"]["ALA"]["mol"] is disk_mol
    assert "rdkit" in result


def test_reference_molecule_forward_disabled_cache(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    monkeypatch.setitem(sys.modules, "atomworks", None)
    monkeypatch.delitem(sys.modules, "atomworks.ml", raising=False)

    transform = _ForwardTransform()
    transform.result = {"rdkit": {"ALA": FakeMol()}}
    cache = rf3_daemon.RF3ConformerCache(enabled=True)  # global kill switch wins
    wrapper = rf3_daemon._CachedReferenceMoleculeForward(transform, cache)
    wrapper({"atom_array": FakeAtomArray(["ALA"])})
    assert "cached_residue_level_data" not in transform.seen_data[-1]
    assert cache.misses == 0


def test_reference_molecule_forward_respects_use_cached_conformers(monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_RF3_CONFORMER_CACHE", "1")
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    monkeypatch.setitem(sys.modules, "atomworks", None)
    monkeypatch.delitem(sys.modules, "atomworks.ml", raising=False)

    transform = _ForwardTransform()
    transform.use_cached_conformers = False
    cache = rf3_daemon.RF3ConformerCache()
    wrapper = rf3_daemon._CachedReferenceMoleculeForward(transform, cache)
    wrapper({"atom_array": FakeAtomArray(["ALA"])})
    assert cache.misses == 0 and cache.hits == 0
    assert "cached_residue_level_data" not in transform.seen_data[-1]


# ---------------------------------------------------------------------------
# rf3_daemon: same-length input parse reuse
# ---------------------------------------------------------------------------

@pytest.fixture()
def fake_prepare_single(monkeypatch):
    calls: list[str] = []

    def fake_prepare(run_kwargs):
        path = Path(run_kwargs["inputs"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        calls.append(str(path))
        run_kwargs["inputs"] = _build_fake_input_from_payload(payload)
        return True

    monkeypatch.setattr(
        "astrolabe.evaluators.wrappers.rf3_conformer.prepare_single_input_in_process",
        fake_prepare,
    )
    return calls


def _prepare_request(
    cache,
    path,
    *,
    template_selection=(),
    ground_truth_conformer_selection=(),
):
    """Mimic one daemon request: a fresh ``run_kwargs`` holding the input path."""
    run_kwargs = {
        "inputs": str(path),
        "template_selection": list(template_selection),
        "ground_truth_conformer_selection": list(ground_truth_conformer_selection),
    }
    ok = cache.prepare_run_inputs(run_kwargs)
    return ok, run_kwargs


def test_parse_cache_reuses_identical_inputs_and_clones(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    input_path = _write_rf3_input_json(tmp_path / "step_001.json", {"A": "ACDE"})
    cache = rf3_daemon.RF3SameLengthInputParseCache()

    ok, first_kwargs = _prepare_request(cache, input_path)
    assert ok is True
    first = first_kwargs["inputs"]
    assert isinstance(first, FakeInferenceInput)
    assert list(first.atom_array.res_name) == ["A", "C", "D", "E"]
    assert fake_prepare_single == [str(input_path)]

    ok, second_kwargs = _prepare_request(cache, input_path)
    assert ok is True
    second = second_kwargs["inputs"]
    assert second is not first
    assert second.atom_array is not first.atom_array
    assert fake_prepare_single == [str(input_path)]
    stats = cache.stats()
    assert stats["input_misses"] == 1 and stats["input_hits"] == 1

    # Mutating a reused clone must never poison the cached snapshot.
    second.atom_array.res_name[0] = "W"
    second.chain_info.clear()
    ok, third_kwargs = _prepare_request(cache, input_path)
    assert ok is True
    third = third_kwargs["inputs"]
    assert list(third.atom_array.res_name) == ["A", "C", "D", "E"]
    assert set(third.chain_info) == {"A"}
    assert cache.stats()["input_hits"] == 2


def test_parse_cache_same_length_mutation_reparses_with_new_identity(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    first_path = _write_rf3_input_json(tmp_path / "step_001.json", {"A": "ACDE", "B": "GGGG"})
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    ok, first_kwargs = _prepare_request(cache, first_path)
    assert ok is True
    first = first_kwargs["inputs"]

    # Same lengths, one mutated residue in chain A.
    second_path = _write_rf3_input_json(tmp_path / "step_002.json", {"A": "ACDE", "B": "GGGE"})
    ok, second_kwargs = _prepare_request(cache, second_path)
    assert ok is True
    mutated = second_kwargs["inputs"]
    assert fake_prepare_single == [str(first_path), str(second_path)]
    stats = cache.stats()
    assert stats["same_length_mutations"] == 1
    assert stats["input_misses"] == 2
    assert stats["input_hits"] == 0
    assert list(mutated.atom_array.res_name) == ["A", "C", "D", "E", "G", "G", "G", "E"]
    # The mutated residue reflects the new identity, never the stale one.
    assert mutated.atom_array.res_name[-1] == "E"
    assert list(first.atom_array.res_name) == ["A", "C", "D", "E", "G", "G", "G", "G"]

    # An immediate repeat of the mutated input is a clean hit.
    ok, repeat_kwargs = _prepare_request(cache, second_path)
    assert ok is True
    assert list(repeat_kwargs["inputs"].atom_array.res_name)[-1] == "E"
    assert cache.stats()["input_hits"] == 1
    assert fake_prepare_single == [str(first_path), str(second_path)]


def test_parse_cache_invalidates_on_length_change(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    first_path = _write_rf3_input_json(tmp_path / "step_001.json", {"A": "ACDE"})
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    assert _prepare_request(cache, first_path)[0] is True

    longer_path = _write_rf3_input_json(tmp_path / "step_002.json", {"A": "ACDEF"})
    ok, longer_kwargs = _prepare_request(cache, longer_path)
    assert ok is True
    assert longer_kwargs["inputs"].atom_array.res_name.shape[0] == 5
    stats = cache.stats()
    assert stats["invalidations"] == 1
    assert stats["same_length_mutations"] == 0

    # A repeat now hits the refreshed snapshot.
    ok, repeat_kwargs = _prepare_request(cache, longer_path)
    assert ok is True
    assert repeat_kwargs["inputs"].atom_array.res_name.shape[0] == 5
    assert cache.stats()["input_hits"] == 1


def test_parse_cache_invalidates_on_chain_topology_change(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    first_path = _write_rf3_input_json(tmp_path / "step_001.json", {"A": "ACDE"})
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    assert _prepare_request(cache, first_path)[0] is True

    reordered_path = _write_rf3_input_json(
        tmp_path / "step_002.json", {"B": "GGGG", "A": "ACDE"}
    )
    assert _prepare_request(cache, reordered_path)[0] is True
    assert cache.stats()["invalidations"] == 1


def test_parse_cache_invalidates_on_selection_change(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    input_path = _write_rf3_input_json(tmp_path / "step_001.json", {"A": "ACDE"})
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    assert _prepare_request(cache, input_path)[0] is True

    assert _prepare_request(cache, input_path, template_selection=["A"])[0] is True
    assert cache.stats()["invalidations"] == 1
    assert fake_prepare_single == [str(input_path), str(input_path)]

    # Repeat with the new signature is a hit.
    assert _prepare_request(cache, input_path, template_selection=["A"])[0] is True
    assert cache.stats()["input_hits"] == 1

    assert _prepare_request(
        cache,
        input_path,
        template_selection=["A"],
        ground_truth_conformer_selection=["A"],
    )[0] is True
    assert cache.stats()["invalidations"] == 2


def test_parse_cache_repairs_msa_paths_on_reuse(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    first_path = _write_rf3_input_json(
        tmp_path / "step_001.json", {"A": "ACDE"}, msa_paths={"A": "step_001/A.a3m"}
    )
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    ok, first_kwargs = _prepare_request(cache, first_path)
    assert ok is True
    assert first_kwargs["inputs"].chain_info["A"]["msa_path"] == "step_001/A.a3m"

    second_path = _write_rf3_input_json(
        tmp_path / "step_002.json", {"A": "ACDE"}, msa_paths={"A": "step_002/A.a3m"}
    )
    ok, second_kwargs = _prepare_request(cache, second_path)
    assert ok is True
    assert fake_prepare_single == [str(first_path)]
    assert cache.stats()["input_hits"] == 1
    assert second_kwargs["inputs"].chain_info["A"]["msa_path"] == "step_002/A.a3m"

    # Snapshot remains isolated from chain_info mutation.
    second_kwargs["inputs"].chain_info["A"]["msa_path"] = "tampered"
    ok, third_kwargs = _prepare_request(cache, second_path)
    assert ok is True
    assert third_kwargs["inputs"].chain_info["A"]["msa_path"] == "step_002/A.a3m"


def test_parse_cache_disabled_by_preparation_reuse(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    input_path = _write_rf3_input_json(tmp_path / "step_001.json", {"A": "ACDE"})
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    assert cache.enabled is False
    assert _prepare_request(cache, input_path)[0] is True
    assert _prepare_request(cache, input_path)[0] is True
    assert fake_prepare_single == [str(input_path), str(input_path)]
    stats = cache.stats()
    assert stats["enabled"] is False
    assert stats["input_hits"] == 0
    assert stats["input_misses"] == 0


def test_parse_cache_disabled_explicitly(tmp_path, monkeypatch, fake_prepare_single) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    input_path = _write_rf3_input_json(tmp_path / "step_001.json", {"A": "ACDE"})
    cache = rf3_daemon.RF3SameLengthInputParseCache(enabled=False)
    assert _prepare_request(cache, input_path)[0] is True
    assert _prepare_request(cache, input_path)[0] is True
    assert fake_prepare_single == [str(input_path), str(input_path)]


def test_parse_cache_malformed_json_falls_back_to_plain_parse(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    # Valid JSON, but the path component does not reference an existing file so
    # no reusable descriptor can be built.
    input_path = tmp_path / "unresolvable.json"
    input_path.write_text(
        json.dumps({"name": "x", "components": [{"path": "missing.pdb"}]}),
        encoding="utf-8",
    )
    cache = rf3_daemon.RF3SameLengthInputParseCache()

    # The fake loader ignores the payload shape, so preparation still succeeds.
    assert _prepare_request(cache, input_path)[0] is True
    assert cache.stats()["input_misses"] == 0
    assert cache._snapshot is None


def test_parse_cache_non_json_input_skips_snapshot(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    input_path = tmp_path / "input.cif"
    input_path.write_text("data_x\n", encoding="utf-8")
    calls: list[str] = []

    def fake_prepare(run_kwargs):
        calls.append(str(run_kwargs["inputs"]))
        run_kwargs["inputs"] = FakeInferenceInput(atom_array=FakeAtomArray(["ALA"]))
        return True

    monkeypatch.setattr(
        "astrolabe.evaluators.wrappers.rf3_conformer.prepare_single_input_in_process",
        fake_prepare,
    )
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    run_kwargs = {"inputs": str(input_path)}
    assert cache.prepare_run_inputs(run_kwargs) is True
    assert cache.prepare_run_inputs(run_kwargs) is False  # inputs is no longer a path
    assert calls == [str(input_path)]
    assert cache.stats()["input_hits"] == 0


def test_parse_cache_component_parse_reuse(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    atomworks = _install_package(monkeypatch, "atomworks")
    io_module = _install_package(monkeypatch, "atomworks.io")
    tools = _install_package(monkeypatch, "atomworks.io.tools")
    inference = types.ModuleType("atomworks.io.tools.inference")
    monkeypatch.setitem(sys.modules, "atomworks.io.tools.inference", inference)
    _link(atomworks, "io", io_module)
    _link(io_module, "tools", tools)
    _link(tools, "inference", inference)

    component_path = tmp_path / "template.pdb"
    component_path.write_text("ATOM ...\n", encoding="utf-8")

    class FakeParsedComponent:
        parse_calls: list[str] = []

        def __init__(self, path, msa_path=None):
            self.path = str(path)
            self.msa_path = msa_path
            self.atom_array = None
            self.chain_info = None
            self.__post_init__()

        def __post_init__(self):
            type(self).parse_calls.append(self.path)
            self.atom_array = FakeAtomArray(["ALA"], coord=[[1.0, 2.0, 3.0]])
            if self.msa_path:
                self.chain_info = {"msa_path": self.msa_path}

    inference.CIFOrPDBFileComponent = FakeParsedComponent
    cache = rf3_daemon.RF3SameLengthInputParseCache()

    with cache.component_parse_scope():
        first = FakeParsedComponent(component_path)
        second = FakeParsedComponent(component_path)
    assert FakeParsedComponent.parse_calls == [str(component_path)]
    assert second.atom_array is not first.atom_array
    assert np.array_equal(second.atom_array.coord, first.atom_array.coord)
    assert cache.stats()["component_hits"] >= 1

    # Components carrying explicit MSA state are deliberately not identity-cached
    # (a fresh cache parses each one rather than storing a stale delta).
    FakeParsedComponent.parse_calls.clear()
    msa_cache = rf3_daemon.RF3SameLengthInputParseCache()
    with msa_cache.component_parse_scope():
        FakeParsedComponent(component_path, msa_path="first.a3m")
        FakeParsedComponent(component_path, msa_path="second.a3m")
    assert FakeParsedComponent.parse_calls == [str(component_path), str(component_path)]


def test_component_parse_signature_options() -> None:
    from astrolabe.evaluators.wrappers.rf3_daemon import _component_parse_signature

    path = Path("template.pdb")
    base = _component_parse_signature({"path": str(path), "chain_id": "A"}, hash_fn=lambda _: "d")
    assert base == ("path", (".pdb",), "d", json.dumps({"chain_id": "A"}, sort_keys=True))

    with_msa_paths = _component_parse_signature(
        {"path": str(path), "msa_paths": {"A": "x.a3m"}}, hash_fn=lambda _: "d"
    )
    other_msa_paths = _component_parse_signature(
        {"path": str(path), "msa_paths": {"A": "y.a3m"}}, hash_fn=lambda _: "d"
    )
    assert with_msa_paths == other_msa_paths

    with_msa_path = _component_parse_signature(
        {"path": str(path), "msa_path": "x.a3m"}, hash_fn=lambda _: "d"
    )
    other_msa_path = _component_parse_signature(
        {"path": str(path), "msa_path": "y.a3m"}, hash_fn=lambda _: "d"
    )
    assert with_msa_path != other_msa_path

    seq_with_id = _component_parse_signature({"seq": "ACDE", "chain_id": "A", "msa_path": "x"})
    seq_with_other_msa = _component_parse_signature({"seq": "ACDE", "chain_id": "A", "msa_path": "y"})
    assert seq_with_id == seq_with_other_msa

    seq_without_id = _component_parse_signature({"seq": "ACDE", "msa_path": "x"})
    seq_without_id_other = _component_parse_signature({"seq": "ACDE", "msa_path": "y"})
    assert seq_without_id != seq_without_id_other

    assert _component_parse_signature({"path": str(path / "missing")}) is None


def test_extract_json_parse_descriptor_rejects_invalid_payloads(tmp_path) -> None:
    from astrolabe.evaluators.wrappers.rf3_daemon import _extract_json_parse_descriptor

    def descriptor(path):
        return _extract_json_parse_descriptor(
            path,
            template_selection=[],
            ground_truth_conformer_selection=[],
            add_missing_atoms=True,
        )

    non_json = tmp_path / "broken.json"
    non_json.write_text("not json", encoding="utf-8")
    assert descriptor(non_json) is None

    scalar = tmp_path / "scalar.json"
    scalar.write_text("42", encoding="utf-8")
    assert descriptor(scalar) is None

    multi = tmp_path / "multi.json"
    multi.write_text(json.dumps([{"name": "a"}, {"name": "b"}]), encoding="utf-8")
    assert descriptor(multi) is None

    missing_components = tmp_path / "no_components.json"
    missing_components.write_text(json.dumps({"name": "a"}), encoding="utf-8")
    assert descriptor(missing_components) is None

    bad_component = tmp_path / "bad_component.json"
    bad_component.write_text(json.dumps({"components": ["not-a-dict"]}), encoding="utf-8")
    assert descriptor(bad_component) is None

    valid = _write_rf3_input_json(tmp_path / "valid.json", {"A": "ACDE"})
    parsed = descriptor(valid)
    assert parsed is not None
    assert parsed["seq_map"] == {"A": "ACDE"}
    assert parsed["example_id"] == "AB"


def test_extract_json_parse_descriptor_top_level_msa_paths_win_last(tmp_path) -> None:
    from astrolabe.evaluators.wrappers.rf3_daemon import _extract_json_parse_descriptor

    payload = {
        "name": "AB",
        "components": [
            {"seq": "ACDE", "chain_id": "A", "msa_path": "component.a3m"},
        ],
        "msa_paths": {"A": "top-level.a3m"},
    }
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    descriptor = _extract_json_parse_descriptor(
        path, template_selection=[], ground_truth_conformer_selection=[],
        add_missing_atoms=True,
    )
    assert descriptor is not None
    # Foundry maps top-level chain MSA paths after component-local fields.
    assert descriptor["msa_paths"] == {"A": "top-level.a3m"}
    assert descriptor["msa_paths_explicit"] is True


def test_extract_json_parse_descriptor_marks_unreliable_chain_mapping(tmp_path) -> None:
    from astrolabe.evaluators.wrappers.rf3_daemon import _extract_json_parse_descriptor

    payload = {
        "name": "AB",
        "components": [
            {"seq": "ACDE", "annotations": {"query": "A"}, "msa_path": "component.a3m"},
        ],
    }
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    descriptor = _extract_json_parse_descriptor(
        path, template_selection=[], ground_truth_conformer_selection=[],
        add_missing_atoms=True,
    )
    assert descriptor is not None
    # No explicit chain_id: component MSAs cannot be mapped onto chain_info.
    assert descriptor["msa_paths_explicit"] is False


def test_parse_cache_bypasses_snapshot_for_unreliable_chain_mapping(
    tmp_path, monkeypatch, fake_prepare_single
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    path = tmp_path / "mapped.json"
    path.write_text(json.dumps({
        "name": "AB",
        "components": [
            {"seq": "ACDE", "annotations": {"query": "A"}, "msa_path": "component.a3m"},
        ],
    }), encoding="utf-8")
    cache = rf3_daemon.RF3SameLengthInputParseCache()
    assert _prepare_request(cache, path)[0] is True
    assert _prepare_request(cache, path)[0] is True
    # The snapshot cache must not patch chain_info from an unreliable mapping.
    assert fake_prepare_single == [str(path), str(path)]
    assert cache.stats()["input_hits"] == 0


# ---------------------------------------------------------------------------
# rf3.py: template / MSA / conformer staging reuse
# ---------------------------------------------------------------------------

def _protein_chain(
    *,
    chain_id: str = "A",
    sequence: str = "ACDE",
    unpaired_msa: str = "",
    templates=None,
) -> ProteinChain:
    return ProteinChain(
        id=chain_id,
        sequence=sequence,
        ptms=[],
        unpaired_msa=unpaired_msa,
        paired_msa="",
        templates=templates or [],
    )


def _write_protein_pdb(path: Path, *, chain_id: str, resnames: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    serial = 1
    x = 0.0
    atom_specs = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")]
    for resseq, resname in enumerate(resnames, start=1):
        for atom_name, element in atom_specs:
            if resname == "GLY" and atom_name == "CB":
                continue
            x += 1.0
            lines.append(
                f"ATOM  {serial:5d} {atom_name:<4} {resname:>3} {chain_id}{resseq:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00          {element:>2}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _single_chain_mmcif_text(path: Path) -> str:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("template", str(path))
    out = io.StringIO()
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(out)
    return out.getvalue()


def _write_ligand_pdb(
    path: Path,
    *,
    chain_id: str,
    resname: str,
    resseq: int,
    atoms: list[tuple[str, float, float, float, str]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for serial, (atom_name, x, y, z, element) in enumerate(atoms, start=1):
        lines.append(
            f"HETATM{serial:5d} {atom_name:<4} {resname:>3} {chain_id}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2}"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _ligand_cif_atom_names(path: Path, *, chain_id: str, resname: str) -> list[str]:
    structure = MMCIFParser(QUIET=True).get_structure("ligand", str(path))
    names: list[str] = []
    for model in structure:
        for chain in model:
            if str(chain.id).strip() != chain_id:
                continue
            for residue in chain:
                if str(residue.get_resname()).strip() != resname:
                    continue
                names.extend(str(atom.get_name()).strip() for atom in residue.get_atoms())
    return names


def test_materialize_msa_staging_reuse(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    archive = tmp_path / "archive"
    artifact_cache = StaticFileArtifactCache()

    first = _materialize_msa(
        chain_id="A",
        jobname="job",
        unpaired_msa=">q\nACDE",
        paired_msa=None,
        archive=archive,
        artifact_cache=artifact_cache,
    )
    assert first is not None
    path = Path(first)
    assert path.read_text(encoding="utf-8") == ">q\nACDE\n"

    second = _materialize_msa(
        chain_id="A",
        jobname="job",
        unpaired_msa=">q\nACDE\n",
        paired_msa=None,
        archive=archive,
        artifact_cache=artifact_cache,
    )
    assert second == first
    assert artifact_cache.writes == 1
    assert artifact_cache.skip_hits == 1

    third = _materialize_msa(
        chain_id="A",
        jobname="job",
        unpaired_msa=">q\nACDF",
        paired_msa=None,
        archive=archive,
        artifact_cache=artifact_cache,
    )
    assert Path(third).read_text(encoding="utf-8") == ">q\nACDF\n"
    assert artifact_cache.writes == 2
    assert _materialize_msa(
        chain_id="A", jobname="job", unpaired_msa="", paired_msa="", archive=archive,
        artifact_cache=artifact_cache,
    ) is None


def test_rf3_template_and_msa_staging_reuse_across_steps(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    global_config.current_run_state.step = 1

    template_pdb = _write_protein_pdb(
        tmp_path / "protein_template.pdb", chain_id="A", resnames=["ALA"] * 4
    )
    template = Template(
        mmcif=_single_chain_mmcif_text(template_pdb),
        query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3},
    )
    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create({}),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[
                _protein_chain(
                    sequence="GYSF", unpaired_msa=">query\nGYSF\n", templates=[template]
                )
            ],
            rng_seeds=[7],
        )
    }

    first = evaluator.prepare_input(inputs, runtime_config={"step": 1})["AB"]
    assert evaluator.preparation_cache_stats()["enabled"] is True
    global_config.current_run_state.step = 2
    second = evaluator.prepare_input(inputs, runtime_config={"step": 2})["AB"]

    first_payload = json.loads(first.prepared_input_path.read_text(encoding="utf-8"))
    second_payload = json.loads(second.prepared_input_path.read_text(encoding="utf-8"))
    first_component = first_payload["components"][0]
    second_component = second_payload["components"][0]
    assert first_component["path"] != second_component["path"]
    assert Path(first_component["path"]).read_text(encoding="utf-8") == Path(
        second_component["path"]
    ).read_text(encoding="utf-8")

    stats = evaluator.preparation_cache_stats()
    assert stats["artifacts"]["hardlink_hits"] >= 2  # MSA + protein template PDB
    assert stats["artifacts"]["skip_hits"] == 0
    assert stats["template_text"]["misses"] == 1
    assert stats["template_text"]["hits"] == 1
    assert Path(first_component["msa_paths"]["A"]).read_text(encoding="utf-8") == (
        ">query\nGYSF\n"
    )


def test_rf3_staging_reuse_disabled_by_global_switch(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ASTROLABE_PREPARATION_REUSE", "0")
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    global_config.current_run_state.step = 1

    template_pdb = _write_protein_pdb(
        tmp_path / "protein_template.pdb", chain_id="A", resnames=["ALA"] * 4
    )
    template = Template(
        mmcif=_single_chain_mmcif_text(template_pdb),
        query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3},
    )
    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create({}),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[
                _protein_chain(
                    sequence="GYSF", unpaired_msa=">query\nGYSF\n", templates=[template]
                )
            ],
            rng_seeds=[7],
        )
    }
    evaluator.prepare_input(inputs, runtime_config={"step": 1})
    global_config.current_run_state.step = 2
    evaluator.prepare_input(inputs, runtime_config={"step": 2})

    stats = evaluator.preparation_cache_stats()
    assert stats["enabled"] is False
    assert stats["artifacts"]["skip_hits"] == 0
    assert stats["artifacts"]["hardlink_hits"] == 0
    assert stats["artifacts"]["writes"] == 4  # MSA + template PDB per step
    assert stats["template_text"] == {
        "entries": 0,
        "max_entries": 128,
        "bytes_used": 0,
        "max_bytes": 32 * 1024 * 1024,
        "hits": 0,
        "misses": 0,
        "evictions": 0,
    }


def test_rf3_conformer_cif_cache_reuses_structure_residue_across_steps(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("ASTROLABE_PREPARATION_REUSE", raising=False)
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    global_config.current_run_state.step = 1

    source_path = _write_ligand_pdb(
        tmp_path / "channel_input.pdb",
        chain_id="B",
        resname="R13",
        resseq=1,
        atoms=[("C1", 1.0, 2.0, 3.0, "C"), ("C2", 2.0, 2.0, 3.0, "C")],
    )
    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create(
            {
                "fixed_ligands": {
                    "B": {
                        "source": "structure_residue",
                        "structure_path": str(source_path),
                        "residue": {
                            "chain_id": "B",
                            "resname": "R13",
                            "resseq": 1,
                            "icode": "",
                        },
                    }
                }
            }
        ),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[_protein_chain(sequence="ACDE"), Ligand(id="B", ccd_ids=["R13"])],
            rng_seeds=[7],
        )
    }

    first = evaluator.prepare_input(inputs, runtime_config={"step": 1})["AB"]
    global_config.current_run_state.step = 2
    second = evaluator.prepare_input(inputs, runtime_config={"step": 2})["AB"]

    first_payload = json.loads(first.prepared_input_path.read_text(encoding="utf-8"))
    second_payload = json.loads(second.prepared_input_path.read_text(encoding="utf-8"))
    first_conformer = Path(first_payload["components"][1]["path"])
    second_conformer = Path(second_payload["components"][1]["path"])
    assert first_conformer != second_conformer
    assert first_conformer.read_text(encoding="utf-8") == second_conformer.read_text(encoding="utf-8")
    assert _ligand_cif_atom_names(first_conformer, chain_id="B", resname="R13") == ["C1", "C2"]
    assert _ligand_cif_atom_names(second_conformer, chain_id="B", resname="R13") == ["C1", "C2"]

    stats = evaluator.preparation_cache_stats()
    assert stats["conformer_cif"]["misses"] == 1
    assert stats["conformer_cif"]["hits"] == 1
    assert stats["artifacts"]["hardlink_hits"] >= 1


def test_copy_rf3_mol_preserves_atomworks_dynamic_annotations_on_rdkit_mol():
    from unittest import mock
    import numpy as np
    from astrolabe.evaluators.wrappers.rf3_daemon import _copy_rf3_mol

    class _FakeRdkitMol:
        def __init__(self, other=None):
            if other is not None:
                # Mimic RDKit C++ Chem.Mol(mol) copy constructor: copies C++ state only,
                # dropping dynamic Python attributes unless explicitly copied.
                self.smiles = other.smiles
            else:
                self.smiles = "NCC(=O)O"

    fake_rdkit = types.ModuleType("rdkit")
    fake_chem = types.ModuleType("rdkit.Chem")
    fake_chem.Mol = _FakeRdkitMol
    fake_rdkit.Chem = fake_chem

    mol = _FakeRdkitMol()
    mol._annotations = {
        "atom_name": np.array(["N", "CA", "C", "O"], dtype="<U4"),
        "rdkit_atom_id": np.array([0, 1, 2, 3], dtype=np.int64),
    }

    with mock.patch.dict(sys.modules, {"rdkit": fake_rdkit, "rdkit.Chem": fake_chem}):
        cloned = _copy_rf3_mol(mol)

    assert cloned is not mol
    assert hasattr(cloned, "_annotations")
    assert list(cloned._annotations["atom_name"]) == ["N", "CA", "C", "O"]
    assert list(cloned._annotations["rdkit_atom_id"]) == [0, 1, 2, 3]
    # Mutating cloned annotations must not pollute cached original
    cloned._annotations["atom_name"][0] = "MUT"
    assert list(mol._annotations["atom_name"]) == ["N", "CA", "C", "O"]


def test_fast_dump_json_compact_arrays_matches_json_semantics():
    import io
    from astrolabe.evaluators.wrappers.rf3_daemon import fast_dump_json_compact_arrays

    payloads = [
        {
            "atom_chain_ids": ["A", "A", "B"],
            "atom_plddts": [0.91, 0.88, 0.74],
            "pae": [[0.1, 1.2, 3.4], [1.1, 0.2, 2.5], [3.6, 2.4, 0.3]],
            "summary": {"iptm": 0.785, "ptm": 0.855, "has_clash": False, "none_val": None},
        },
        {},
        [1, 2, [3, 4]],
        {1: "int-key", 2: [0.5, 1.5]},
    ]
    for obj in payloads:
        buf = io.StringIO()
        fast_dump_json_compact_arrays(obj, buf)
        text = buf.getvalue()
        assert json.loads(text) == json.loads(json.dumps(obj))
    # Verify top-level dict keys are indented while arrays stay compact single-line
    buf = io.StringIO()
    fast_dump_json_compact_arrays(payloads[0], buf)
    rendered = buf.getvalue()
    assert rendered.startswith("{\n  \"atom_chain_ids\": [\"A\",\"A\",\"B\"],\n")
    assert "\n  \"pae\": [[0.1,1.2,3.4],[1.1,0.2,2.5],[3.6,2.4,0.3]],\n" in rendered


def test_configure_rf3_fast_json_dump_patches_and_restores(monkeypatch):
    import io
    from astrolabe.evaluators.wrappers.rf3_daemon import configure_rf3_fast_json_dump

    calls = []

    def _orig_dump(obj, f):
        calls.append("orig")
        f.write(json.dumps(obj, indent=2))

    fake_mod = types.ModuleType("fake_rf3_engine_mod")
    fake_mod.dump_json_compact_arrays = _orig_dump

    monkeypatch.delenv("ASTROLABE_RF3_FAST_JSON", raising=False)
    info = configure_rf3_fast_json_dump(module=fake_mod)
    assert info == {"enabled": True, "patched": True}
    assert getattr(fake_mod.dump_json_compact_arrays, "_astrolabe_fast_json_patched", False) is True

    # Idempotent re-patch
    patched_fn = fake_mod.dump_json_compact_arrays
    assert configure_rf3_fast_json_dump(module=fake_mod) == {"enabled": True, "patched": True}
    assert fake_mod.dump_json_compact_arrays is patched_fn

    buf = io.StringIO()
    fake_mod.dump_json_compact_arrays({"pae": [[1, 2], [3, 4]]}, buf)
    assert calls == []
    assert json.loads(buf.getvalue()) == {"pae": [[1, 2], [3, 4]]}

    # Explicit disable via env restores original callable
    monkeypatch.setenv("ASTROLABE_RF3_FAST_JSON", "0")
    disabled_info = configure_rf3_fast_json_dump(module=fake_mod)
    assert disabled_info == {"enabled": False, "patched": False}
    assert fake_mod.dump_json_compact_arrays is _orig_dump
    buf2 = io.StringIO()
    fake_mod.dump_json_compact_arrays({"a": 1}, buf2)
    assert calls == ["orig"]


