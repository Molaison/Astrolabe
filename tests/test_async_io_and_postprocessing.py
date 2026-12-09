"""Unit, concurrency, failure-propagation, and numerical-equivalence tests for
async artifact I/O, structure caching, and multi-sample post-processing.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import CancelledError
from contextvars import ContextVar
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.evaluators import async_io
from astrolabe.evaluators.async_io import (
    AsyncArtifactWriter,
    parallel_map_ordered,
    resolve_postprocess_workers,
)
from astrolabe.evaluators.af3_predictions import (
    af3_state_prediction,
    offload_af3_archive_copies,
)
from astrolabe.evaluators.contract import Axis, CoordinateLabel, Metric, SampleKey, SamplePrediction, StatePrediction
from astrolabe.evaluators.protenix_samples import ProtenixSampleAxes
from astrolabe.evaluators.rf3_samples import (
    rf3_native_sample_metrics,
    rf3_native_sample_metrics_batch,
)
from astrolabe.losses import interaction
from astrolabe.losses.sample_confidence import mean_sample_scores
from astrolabe.losses.structure_cache import (
    StructureCache,
    clear_structure_cache,
    load_biopdb_model_copy,
    load_heavy_atom_coords,
    load_readonly_model,
    load_residue_structure,
    structure_cache_stats,
)


@pytest.fixture(autouse=True)
def _clean_caches_and_default_writer():
    clear_structure_cache()
    async_io.reset_default_writer()
    yield
    async_io.reset_default_writer()
    clear_structure_cache()


def _write_test_pdb(path: Path, *, shift_x: float = 0.0) -> Path:
    """Write a small 3-chain protein PDB with backbone + CB atoms for contact tests."""
    lines: list[str] = []
    atom_serial = 1
    # Chain A: residues 1..15 along x-axis near y=0
    # Chain B: residues 1..15 along x-axis near y=4.2 (in SC & CA contact with A)
    # Chain C: residues 1..10 along x-axis near y=11.0 (in CA/SC contact with B only)
    chain_specs = [
        ("A", 15, 0.0),
        ("B", 15, 4.2),
        ("C", 10, 11.0),
    ]
    for chain_id, n_res, y_base in chain_specs:
        for resseq in range(1, n_res + 1):
            x = shift_x + resseq * 3.8
            y = y_base + (0.3 if resseq % 2 == 0 else -0.3)
            z = 0.5 * (resseq % 3)
            atoms = [
                ("N", "N", x - 1.2, y, z),
                ("CA", "C", x, y, z),
                ("C", "C", x + 1.2, y, z),
                ("O", "O", x + 1.2, y + 1.1, z),
                ("CB", "C", x, y + (1.5 if chain_id == "A" else -1.5), z + 0.4),
            ]
            for name, elem, ax, ay, az in atoms:
                lines.append(
                    f"ATOM  {atom_serial:5d}  {name:<3s} ALA {chain_id}{resseq:4d}    "
                    f"{ax:8.3f}{ay:8.3f}{az:8.3f}  1.00 80.00          {elem:>2s}\n"
                )
                atom_serial += 1
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _write_test_mmcif(
    path: Path,
    *,
    atoms: list[tuple[str, int, str, float, float, float, float]],
    resname: str = "ALA",
) -> Path:
    """Write a minimal valid mmCIF file with explicit atom coordinates and B-factors."""
    header = [
        "data_test\n",
        "#\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.type_symbol\n",
        "_atom_site.label_atom_id\n",
        "_atom_site.label_alt_id\n",
        "_atom_site.label_comp_id\n",
        "_atom_site.label_asym_id\n",
        "_atom_site.label_entity_id\n",
        "_atom_site.label_seq_id\n",
        "_atom_site.pdbx_PDB_ins_code\n",
        "_atom_site.Cartn_x\n",
        "_atom_site.Cartn_y\n",
        "_atom_site.Cartn_z\n",
        "_atom_site.occupancy\n",
        "_atom_site.B_iso_or_equiv\n",
        "_atom_site.auth_seq_id\n",
        "_atom_site.auth_comp_id\n",
        "_atom_site.auth_asym_id\n",
        "_atom_site.auth_atom_id\n",
        "_atom_site.pdbx_PDB_model_num\n",
    ]
    rows = []
    for idx, (chain, resnum, atom_name, x, y, z, bfactor) in enumerate(atoms, start=1):
        elem = atom_name[0]
        rows.append(
            f"ATOM {idx} {elem} {atom_name} . {resname} {chain} 1 {resnum} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bfactor:.2f} {resnum} {resname} {chain} {atom_name} 1\n"
        )
    path.write_text("".join(header + rows + ["#\n"]), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. AsyncArtifactWriter unit, concurrency, backpressure, error propagation
# ---------------------------------------------------------------------------

def test_async_writer_wait_path_and_copy(tmp_path):
    slow_gate = threading.Event()
    fast_path = tmp_path / "fast.txt"
    slow_path = tmp_path / "slow.txt"
    copied_path = tmp_path / "copied.txt"

    with AsyncArtifactWriter(max_workers=2, max_pending=8, enabled=True) as writer:
        def _slow_write():
            slow_gate.wait(timeout=5.0)
            slow_path.write_text("slow-done", encoding="utf-8")

        writer.submit(_slow_write, path=slow_path)
        writer.write_text(fast_path, "fast-done")
        # Waiting on fast_path must complete even while slow_path is blocked.
        writer.wait(fast_path)
        assert fast_path.read_text(encoding="utf-8") == "fast-done"
        assert not slow_path.exists()

        writer.copy_file(fast_path, copied_path)
        writer.wait(copied_path)
        assert copied_path.read_text(encoding="utf-8") == "fast-done"

        slow_gate.set()
        writer.wait(slow_path)
        assert slow_path.read_text(encoding="utf-8") == "slow-done"


def test_async_writer_same_path_fifo_ordering(tmp_path):
    target = tmp_path / "ordered.bin"
    gate = threading.Event()

    with AsyncArtifactWriter(max_workers=4, max_pending=8, enabled=True) as writer:
        def _first():
            gate.wait(timeout=5.0)
            target.write_bytes(b"first")

        writer.submit(_first, path=target)
        # Release gate in background so the second write waits on the first write.
        threading.Timer(0.05, gate.set).start()
        writer.write_bytes(target, b"second")
        writer.wait(target)
        assert target.read_bytes() == b"second"


def test_async_writer_backpressure_blocks_above_max_pending(tmp_path):
    gate = threading.Event()
    started = threading.Event()
    third_admitted = threading.Event()

    with AsyncArtifactWriter(max_workers=1, max_pending=2, enabled=True) as writer:
        def _block():
            started.set()
            gate.wait(timeout=5.0)

        writer.submit(_block, path=tmp_path / "p1")
        assert started.wait(timeout=2.0)
        writer.submit(lambda: None, path=tmp_path / "p2")

        def _submit_third():
            writer.submit(lambda: None, path=tmp_path / "p3")
            third_admitted.set()

        t = threading.Thread(target=_submit_third)
        t.start()
        # With max_pending=2, the 3rd submission must block while p1 & p2 occupy slots.
        assert not third_admitted.wait(timeout=0.08)
        assert writer.pending_count <= 2

        gate.set()
        assert third_admitted.wait(timeout=2.0)
        t.join(timeout=2.0)
        writer.flush()
        assert writer.pending_count == 0


def test_async_writer_strict_error_propagation_on_wait_flush_submit_and_exit(tmp_path):
    # 1) Propagates on wait(path)
    with AsyncArtifactWriter(max_workers=2, enabled=True) as writer:
        def _boom():
            raise OSError("disk full on p1")

        writer.submit(_boom, path=tmp_path / "p1")
        with pytest.raises(OSError, match="disk full on p1"):
            writer.wait(tmp_path / "p1")

    # 2) Propagates on flush()
    with AsyncArtifactWriter(max_workers=2, enabled=True) as writer:
        writer.submit(lambda: (_ for _ in ()).throw(RuntimeError("flush boom")), path=tmp_path / "p2")
        with pytest.raises(RuntimeError, match="flush boom"):
            writer.flush()

    # 3) Propagates on next submit()
    with AsyncArtifactWriter(max_workers=2, enabled=True) as writer:
        done = threading.Event()

        def _fail_then_signal():
            try:
                raise ValueError("submit boom")
            finally:
                done.set()

        writer.submit(_fail_then_signal, path=tmp_path / "p3")
        assert done.wait(timeout=2.0)
        # Wait briefly until future finishes recording its error.
        time.sleep(0.02)
        with pytest.raises(ValueError, match="submit boom"):
            writer.write_text(tmp_path / "p4", "should not hide error")

    # 4) Propagates on context manager __exit__
    with pytest.raises(OSError, match="exit boom"):
        with AsyncArtifactWriter(max_workers=2, enabled=True) as writer:
            writer.submit(lambda: (_ for _ in ()).throw(OSError("exit boom")), path=tmp_path / "p5")


def test_async_writer_env_disable_forces_sync(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROLABE_ASYNC_IO", "0")
    out = tmp_path / "sync.txt"
    with AsyncArtifactWriter(max_workers=2) as writer:
        assert not writer.enabled
        fut = writer.write_text(out, "sync-data")
        assert fut is None
        assert out.read_text(encoding="utf-8") == "sync-data"
        st = writer.stats()
        assert st["sync_executed"] == 1
        assert st["submitted"] == 0


# ---------------------------------------------------------------------------
# 2. StructureCache safety, invalidation, LRU eviction, immutability
# ---------------------------------------------------------------------------

def test_structure_cache_invalidation_lru_and_immutability(tmp_path):
    p1 = _write_test_pdb(tmp_path / "s1.pdb", shift_x=0.0)
    p2 = _write_test_pdb(tmp_path / "s2.pdb", shift_x=5.0)
    p3 = _write_test_pdb(tmp_path / "s3.pdb", shift_x=10.0)

    cache = StructureCache(maxsize=2)
    m1 = load_readonly_model(p1, cache=cache)
    m1_again = load_readonly_model(p1, cache=cache)
    assert m1 is m1_again
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 1

    # Immutability: coordinate arrays and frozen dataclasses cannot be poisoned.
    first_atom = next(m1.get_atoms())
    assert not first_atom.coord.flags.writeable
    with pytest.raises(ValueError):
        first_atom.coord[0] = 999.0
    with pytest.raises(FrozenInstanceError):
        first_atom.coord = np.zeros(3)  # type: ignore[misc]

    # Overwriting p1 with new coordinates & bumped mtime invalidates immediately.
    orig_x = float(first_atom.coord[0])
    _write_test_pdb(p1, shift_x=25.0)
    st = os.stat(p1)
    os.utime(p1, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    m1_new = load_readonly_model(p1, cache=cache)
    assert m1_new is not m1
    assert float(next(m1_new.get_atoms()).coord[0]) == pytest.approx(orig_x + 25.0, abs=1e-3)

    # LRU eviction with maxsize=2
    load_readonly_model(p2, cache=cache)
    load_readonly_model(p3, cache=cache)
    assert cache.stats()["currsize"] == 2
    assert cache.stats()["evictions"] >= 1


def test_structure_cache_residue_structure_and_biopdb_copy_isolation(tmp_path):
    pdb = _write_test_pdb(tmp_path / "iso.pdb")
    parsed = load_residue_structure(pdb)
    assert not parsed["xyz"].flags.writeable
    with pytest.raises(ValueError):
        parsed["xyz"][0, 0, 0] = -123.0
    with pytest.raises(TypeError):
        parsed["xyz"] = np.zeros((1, 1, 3))  # type: ignore[index]

    # Isolated mutable BioPython Model copy must never poison the cache.
    copy1 = load_biopdb_model_copy(pdb)
    atom1 = next(copy1.get_atoms())
    original_coord = atom1.get_coord().copy()
    atom1.transform(np.eye(3), np.array([100.0, 200.0, 300.0]))

    copy2 = load_biopdb_model_copy(pdb)
    atom2 = next(copy2.get_atoms())
    np.testing.assert_allclose(atom2.get_coord(), original_coord, atol=1e-12)


def test_structure_cache_waits_for_pending_async_write(tmp_path):
    target = tmp_path / "async_written.pdb"
    src = _write_test_pdb(tmp_path / "src.pdb")
    payload = src.read_bytes()
    gate = threading.Event()

    writer = async_io.get_default_writer()

    def _delayed_write():
        gate.wait(timeout=5.0)
        target.write_bytes(payload)

    writer.submit(_delayed_write, path=target)
    threading.Timer(0.05, gate.set).start()

    # StructureCache must wait for pending async write before statting/reading.
    model = load_readonly_model(target)
    assert len(list(model.get_chains())) == 3


def test_structure_cache_concurrent_threads(tmp_path):
    paths = [_write_test_pdb(tmp_path / f"c{i}.pdb", shift_x=float(i)) for i in range(4)]

    def _worker(idx: int):
        p = paths[idx % len(paths)]
        coords = load_heavy_atom_coords(p)
        assert not coords.flags.writeable
        return float(coords[:, 0].mean())

    results = parallel_map_ordered(_worker, range(16), max_workers=4)
    for i in range(4):
        for j in range(i, 16, 4):
            assert results[j] == pytest.approx(results[i], abs=1e-12)
    assert structure_cache_stats()["hits"] >= 12


# ---------------------------------------------------------------------------
# 3. Numerical equivalence of vectorized contact loops & PAE reduction
# ---------------------------------------------------------------------------

def _reference_ca_contact_pairs(parsed, chain_a=None, chain_b=None, *, cutoff=8.0):
    from scipy.spatial import cKDTree

    xyz = np.asarray(parsed.get("xyz"), dtype=float)
    mask = np.asarray(parsed.get("mask"), dtype=bool)
    if xyz.ndim != 3 or xyz.shape[1] <= 1 or mask.shape[:2] != xyz.shape[:2]:
        return []
    pdb_idx = parsed.get("pdb_idx", [])
    if chain_a is None and chain_b is None:
        chains = np.asarray([str(cid) for cid, _ in pdb_idx], dtype=object)
        pairs = []
        ca_ok = mask[:, 1]
        for i in np.where(ca_ok)[0]:
            for j in np.where(ca_ok)[0]:
                if i >= j or chains[i] == chains[j]:
                    continue
                if float(np.linalg.norm(xyz[i, 1] - xyz[j, 1])) < float(cutoff):
                    pairs.append((int(i), int(j)))
        return pairs
    a_idx = np.asarray([i for i, (c, _) in enumerate(pdb_idx) if str(c) == str(chain_a)], dtype=int)
    b_idx = np.asarray([i for i, (c, _) in enumerate(pdb_idx) if str(c) == str(chain_b)], dtype=int)
    a_idx = a_idx[mask[a_idx, 1]]
    b_idx = b_idx[mask[b_idx, 1]]
    if a_idx.size == 0 or b_idx.size == 0:
        return []
    raw_pairs = cKDTree(xyz[a_idx, 1]).query_ball_tree(cKDTree(xyz[b_idx, 1]), r=float(cutoff))
    pairs = []
    for ia, neighbors in enumerate(raw_pairs):
        for ib in neighbors:
            i, j = int(a_idx[ia]), int(b_idx[ib])
            if float(np.linalg.norm(xyz[i, 1] - xyz[j, 1])) < float(cutoff):
                pairs.append((i, j))
    return pairs


def _reference_sc_contact_pairs(parsed, chain_a=None, chain_b=None, *, cutoff=5.0):
    from scipy.spatial import cKDTree

    xyz = np.asarray(parsed.get("xyz"), dtype=float)
    mask = np.asarray(parsed.get("mask"), dtype=bool)
    pdb_idx = parsed.get("pdb_idx", [])
    chains = np.asarray([str(cid) for cid, _ in pdb_idx], dtype=object)
    if chain_a is None and chain_b is None:
        a_idx = np.arange(len(pdb_idx), dtype=int)
        b_idx = a_idx
    else:
        a_idx = np.asarray([i for i, (c, _) in enumerate(pdb_idx) if str(c) == str(chain_a)], dtype=int)
        b_idx = np.asarray([i for i, (c, _) in enumerate(pdb_idx) if str(c) == str(chain_b)], dtype=int)
    a_coords, a_res, b_coords, b_res = [], [], [], []
    for i in a_idx:
        ids = np.where(mask[i])[0]
        a_coords.extend(xyz[i, ids])
        a_res.extend([int(i)] * len(ids))
    for j in b_idx:
        ids = np.where(mask[j])[0]
        b_coords.extend(xyz[j, ids])
        b_res.extend([int(j)] * len(ids))
    if not a_coords or not b_coords:
        return []
    b_arr = np.asarray(b_coords, dtype=float)
    raw = cKDTree(np.asarray(a_coords, dtype=float)).query_ball_tree(cKDTree(b_arr), r=float(cutoff))
    pairs = set()
    for ia, neighbors in enumerate(raw):
        i = int(a_res[ia])
        for ib in neighbors:
            j = int(b_res[ib])
            if i == j or chains[i] == chains[j]:
                continue
            if float(np.linalg.norm(a_coords[ia] - b_arr[ib])) <= float(cutoff):
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def test_vectorized_contact_pairs_and_pae_exact_equivalence(tmp_path):
    pdb = _write_test_pdb(tmp_path / "contacts.pdb")
    parsed = interaction._parse_residue_structure(pdb)

    for ca_cut in (4.5, 8.0, 12.0):
        assert interaction._ca_contact_pairs(parsed, cutoff=ca_cut) == _reference_ca_contact_pairs(
            parsed, cutoff=ca_cut
        )
        assert interaction._ca_contact_pairs(
            parsed, chain_a="A", chain_b="B", cutoff=ca_cut
        ) == _reference_ca_contact_pairs(parsed, chain_a="A", chain_b="B", cutoff=ca_cut)

    for sc_cut in (3.0, 5.0, 9.0):
        assert interaction._sc_contact_pairs(parsed, cutoff=sc_cut) == _reference_sc_contact_pairs(
            parsed, cutoff=sc_cut
        )
        assert interaction._sc_contact_pairs(
            parsed, chain_a="A", chain_b="B", cutoff=sc_cut
        ) == _reference_sc_contact_pairs(parsed, chain_a="A", chain_b="B", cutoff=sc_cut)

    # Contact caching + invalidation
    clear_structure_cache()
    pairs_1 = interaction.find_interchain_contact_pairs(pdb, contact_method="sc", sc_cutoff=5.0)
    pairs_2 = interaction.find_interchain_contact_pairs(pdb, contact_method="sc", sc_cutoff=5.0)
    assert pairs_1 == pairs_2
    assert structure_cache_stats()["hits"] >= 1

    # PAE reduction exact numerical equivalence (atol=1e-12)
    rng = np.random.default_rng(42)
    n_res = len(parsed["pdb_idx"])
    pae = rng.uniform(0.5, 25.0, size=(n_res, n_res))
    for sym in ("mean", "max", "min"):
        for red in ("mean", "minimal"):
            got = interaction._compute_contact_pair_pae(pae, pairs_1, symmetric=sym, reduction=red)
            vals = []
            for i, j in pairs_1:
                a, b = float(pae[i, j]), float(pae[j, i])
                vals.append((a + b) / 2.0 if sym == "mean" else max(a, b) if sym == "max" else min(a, b))
            expected = float(np.mean(vals)) if red == "mean" else float(np.min(vals))
            assert got == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Deterministic multi-sample concurrency (parallel_map_ordered & evaluators)
# ---------------------------------------------------------------------------

def test_parallel_map_ordered_preserves_order_context_and_first_error(monkeypatch):
    cv = ContextVar("test_ctx", default="unset")
    token = cv.set("bound-value")
    try:
        def _work(idx: int):
            # Later indices finish faster to test ordering determinism.
            time.sleep(0.01 * (4 - idx))
            return idx, cv.get()

        out = parallel_map_ordered(_work, range(5), max_workers=4, preserve_context=True)
        assert out == [(i, "bound-value") for i in range(5)]
    finally:
        cv.reset(token)

    # Deterministic first failing index even when index 3 fails faster than index 1.
    def _fail_work(idx: int):
        if idx == 1:
            time.sleep(0.05)
            raise ValueError("fail-idx-1")
        if idx == 3:
            raise ValueError("fail-idx-3")
        return idx

    with pytest.raises(ValueError, match="fail-idx-1"):
        parallel_map_ordered(_fail_work, range(5), max_workers=4)

    # ASTROLABE_POSTPROCESS_WORKERS=1 forces sequential
    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "1")
    assert resolve_postprocess_workers(5) == 1


def test_mean_sample_scores_parallel_parity_and_deterministic_error(tmp_path, monkeypatch):
    from astrolabe.losses import sample_confidence

    sample_paths = []
    samples = []
    for idx in range(5):
        p = tmp_path / f"sample_{idx}.cif"
        p.write_text("data_x\n", encoding="utf-8")
        sample_paths.append(p)
        samples.append(SamplePrediction(SampleKey(f"sample-{idx}", seed=7), structure=p, metrics=()))

    evidence = SimpleNamespace(
        request_id="req-1",
        input=SimpleNamespace(oligomer="AB"),
        prediction=StatePrediction("AB", tuple(samples), selected=samples[0].key),
        ligand_atom_ids={},
    )
    eval_result = SimpleNamespace(
        names=["AB"],
        sample_loss_evidence={"AB": evidence},
        scopes={},
    )

    monkeypatch.setattr(
        sample_confidence,
        "_sample_context",
        lambda state, path, inp, protomers, lig: SimpleNamespace(path=Path(path)),
    )

    cv = ContextVar("sample_cv", default=0.0)
    tok = cv.set(1.5)
    try:
        def _measure(sample, context, ev):
            idx = int(sample.key.native_id.split("-")[1])
            time.sleep(0.005 * (5 - idx))
            return float(idx * 0.25 + cv.get())

        monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "1")
        seq = mean_sample_scores(eval_result, "plddt", protomers={}, measure=_measure)

        monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "4")
        par = mean_sample_scores(eval_result, "plddt", protomers={}, measure=_measure)
        assert list(par.keys()) == list(seq.keys()) == ["AB"]
        assert par["AB"] == seq["AB"]
    finally:
        cv.reset(tok)

    # First failing sample by index order (sample-1 beats sample-3 even if sample-3 fails sooner)
    def _failing_measure(sample, context, ev):
        idx = int(sample.key.native_id.split("-")[1])
        if idx == 1:
            time.sleep(0.04)
            raise ValueError("boom-1")
        if idx == 3:
            raise ValueError("boom-3")
        return 0.5

    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "4")
    with pytest.raises(ValueError, match="sample-1.*boom-1"):
        mean_sample_scores(eval_result, "plddt", protomers={}, measure=_failing_measure)


def test_rf3_native_sample_metrics_cache_and_batch_parity(tmp_path, monkeypatch):
    items = []
    for idx in range(5):
        atoms = [
            ("A", 1, "N", 0.0 + idx, 0.0, 0.0, 80.0 + idx),
            ("A", 1, "CA", 1.5 + idx, 0.0, 0.0, 82.0 + idx),
            ("A", 2, "CA", 3.0 + idx, 0.0, 0.0, 84.0 + idx),
        ]
        cif_path = _write_test_mmcif(tmp_path / f"rf3_{idx}.cif", atoms=atoms)
        full = {
            "native_atoms": [["A", 1, "N"], ["A", 1, "CA"], ["A", 2, "CA"]],
            "atom_plddts": [80.0 + idx, 82.0 + idx, 84.0 + idx],
            "atom_plddt_scale": 100.0,
            "native_tokens": [
                {"chain_id": "A", "residue_id": 1, "atom_ids": ["N", "CA"]},
                {"chain_id": "A", "residue_id": 2, "atom_ids": ["CA"]},
            ],
            "pae": [[1.0, 2.0], [2.0, 1.0]],
            "pde": [[0.5, 1.5], [1.5, 0.5]],
            "token_has_frame": [True, True],
        }
        items.append((cif_path, full))

    clear_structure_cache()
    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "1")
    seq = rf3_native_sample_metrics_batch(items, ("A",))

    # Second run hits the CIF cache for all 5 samples!
    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "4")
    par = rf3_native_sample_metrics_batch(items, ("A",))
    assert structure_cache_stats()["hits"] >= 5

    assert len(seq) == len(par) == 5
    for m_seq, m_par in zip(seq, par, strict=True):
        assert [m.name for m in m_seq] == [m.name for m in m_par]
        for a, b in zip(m_seq, m_par, strict=True):
            np.testing.assert_allclose(a.values, b.values, atol=1e-12)
            assert a.axes == b.axes

    # Single-sample repeated call also hits cache
    before_hits = structure_cache_stats()["hits"]
    rf3_native_sample_metrics(items[0][0], items[0][1], ("A",))
    assert structure_cache_stats()["hits"] == before_hits + 1


def test_af3_state_prediction_parallel_parity_and_async_offload(tmp_path, monkeypatch):
    class _FakeStructure:
        def __init__(self, idx: int):
            self.idx = idx
            self.chain_id = np.array(["A", "A", "B"], dtype=object)
            self.res_id = np.array([1, 2, 1], dtype=np.int32)
            self.atom_name = np.array(["CA", "CA", "MG"], dtype=object)
            self.atom_b_factor = np.array([70.0 + idx, 80.0 + idx, 90.0 - idx], dtype=np.float32)
            self.chains = ("A", "B")

        def to_mmcif(self) -> str:
            return f"data_sample_{self.idx}\n"

    results = [
        SimpleNamespace(
            seed=11,
            inference_results=[
                SimpleNamespace(
                    predicted_structure=_FakeStructure(i),
                    metadata={
                        "ptm": 0.7 + 0.01 * i,
                        "iptm": 0.6 + 0.01 * i,
                        "ranking_score": 0.8 + 0.01 * i,
                        "token_chain_ids": ["A", "A", "B"],
                        "token_res_ids": [1, 2, 1],
                    },
                    numerical_data={
                        "full_pae": np.full((3, 3), 2.0 + i, dtype=np.float32),
                        "full_pde": np.full((3, 3), 1.0 + i, dtype=np.float32),
                    },
                )
                for i in range(5)
            ],
        )
    ]

    root_seq = tmp_path / "seq"
    root_par = tmp_path / "par"
    root_async = tmp_path / "async"

    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "1")
    monkeypatch.setenv("ASTROLABE_ASYNC_IO", "0")
    pred_seq = af3_state_prediction("AB", results, (11, 2), {}, coordinate_root=root_seq)

    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "4")
    monkeypatch.setenv("ASTROLABE_ASYNC_IO", "1")
    pred_par = af3_state_prediction("AB", results, (11, 2), {}, coordinate_root=root_par)

    assert pred_seq.selected == pred_par.selected == SampleKey("sample-2", seed=11)
    assert [s.key for s in pred_seq.samples] == [s.key for s in pred_par.samples]
    for s_seq, s_par in zip(pred_seq.samples, pred_par.samples, strict=True):
        assert s_seq.structure.read_bytes() == s_par.structure.read_bytes()
        assert [m.name for m in s_seq.metrics] == [m.name for m in s_par.metrics]
        for m1, m2 in zip(s_seq.metrics, s_par.metrics, strict=True):
            np.testing.assert_allclose(m1.values, m2.values, atol=1e-12)

    # Async offload (wait_writes=False) + archival copy offload
    archive_dir = tmp_path / "archive"
    with AsyncArtifactWriter(max_workers=2, enabled=True) as writer:
        pred_async = af3_state_prediction(
            "AB",
            results,
            (11, 2),
            {},
            coordinate_root=root_async,
            writer=writer,
            wait_writes=False,
        )
        writer.flush()
        copies = [
            (s.structure, archive_dir / s.structure.name)
            for s in pred_async.samples
        ]
        offload_af3_archive_copies(copies, writer=writer)
        writer.flush()
        for src, dst in copies:
            assert dst.read_bytes() == src.read_bytes()


def test_protenix_sample_axes_polymer_plddt_and_batch_coords(tmp_path, monkeypatch):
    atoms = [
        ("A", 1, "N", 0.0, 0.0, 0.0, 70.0),
        ("A", 1, "CA", 1.5, 0.0, 0.0, 90.0),
        ("A", 2, "CA", 3.0, 0.0, 0.0, 80.0),
    ]
    native_labels = tuple(CoordinateLabel(c, r, a) for c, r, a, *_ in atoms)
    axes = ProtenixSampleAxes(
        native_atoms=native_labels,
        physical_atoms=Axis("atom", native_labels),
        tokens=Axis("token", (CoordinateLabel("A", 1), CoordinateLabel("A", 2))),
        chains=Axis("chain", (CoordinateLabel("A"),)),
        atom_to_token=np.array([0, 0, 1]),
        token_asym=np.array([1, 1]),
        polymer_chains=frozenset({"A"}),
        chain_names={"A": "A"},
    )

    plddt_vals = np.array([0.70, 0.90, 0.80], dtype=np.float64)
    metric = axes.polymer_plddt(plddt_vals)
    assert metric is not None
    assert metric.axes[0].labels == (CoordinateLabel("A", 1), CoordinateLabel("A", 2))
    np.testing.assert_allclose(metric.values, np.array([0.80, 0.80]), atol=1e-12)

    # Batch coordinate verification + async offload
    items = []
    for idx in range(4):
        shifted = [(c, r, a, x + idx, y, z, b) for c, r, a, x, y, z, b in atoms]
        src = _write_test_mmcif(tmp_path / f"ptx_src_{idx}.cif", atoms=shifted)
        coords = np.array([[x, y, z] for _, _, _, x, y, z, _ in shifted], dtype=float)
        dst = tmp_path / "out" / f"ptx_dst_{idx}.cif"
        items.append((src, coords, dst))

    monkeypatch.setenv("ASTROLABE_POSTPROCESS_WORKERS", "4")
    with AsyncArtifactWriter(max_workers=2, enabled=True) as writer:
        targets = axes.take_written_coordinates_batch(items, writer=writer, wait=False)
        writer.flush()
        for (src, _, _), dst in zip(items, targets, strict=True):
            assert dst.read_bytes() == src.read_bytes()

    # Chain remapping path
    remap_axes = ProtenixSampleAxes(
        native_atoms=native_labels,
        physical_atoms=Axis("atom", tuple(CoordinateLabel("X", r, a) for _, r, a, *_ in atoms)),
        tokens=Axis("token", (CoordinateLabel("X", 1), CoordinateLabel("X", 2))),
        chains=Axis("chain", (CoordinateLabel("X"),)),
        atom_to_token=np.array([0, 0, 1]),
        token_asym=np.array([1, 1]),
        polymer_chains=frozenset({"X"}),
        chain_names={"A": "X"},
    )
    remapped_target = tmp_path / "remapped.cif"
    out_path = remap_axes.take_written_coordinates(items[0][0], items[0][1], remapped_target)
    assert out_path.is_file()
    assert " X " in out_path.read_text(encoding="utf-8")


def test_boltz_sample_axis_async_sidecar_and_hash_dedup(tmp_path):
    from astrolabe.evaluators import boltz_samples

    boltz_samples.clear_hash_cache()
    cif = tmp_path / "job_model_0.cif"
    cif.write_text("data_boltz\n", encoding="utf-8")
    npz = tmp_path / "plddt_job_model_0.npz"
    np.savez(npz, plddt=np.array([0.8, 0.9], dtype=np.float32))

    # Populate hash cache via _member_digests, then write sidecar asynchronously.
    members = boltz_samples._member_digests(cif)
    assert boltz_samples.hash_cache_stats()["misses"] == 2

    sidecar = boltz_samples._identity_sidecar(cif)
    gate = threading.Event()
    payload = json.dumps({
        "token_labels": [["A", 1, None], ["A", 2, None]],
        "members": members,
    })

    def _delayed_sidecar():
        gate.wait(timeout=5.0)
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(payload, encoding="utf-8")

    async_io.get_default_writer().submit(_delayed_sidecar, path=sidecar)
    threading.Timer(0.05, gate.set).start()

    # boltz1_sample_axis waits for pending async sidecar and reuses cached digests!
    axis = boltz_samples.boltz1_sample_axis(cif, {"A": "A"})
    assert axis.labels == (CoordinateLabel("A", 1, None), CoordinateLabel("A", 2, None))
    assert boltz_samples.hash_cache_stats()["hits"] >= 2

    # Tampering with the rank CIF invalidates the hash cache and raises ValueError.
    cif.write_text("data_boltz_tampered_content\n", encoding="utf-8")
    st = os.stat(cif)
    os.utime(cif, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    with pytest.raises(ValueError, match="differ from their native writer receipt"):
        boltz_samples.boltz1_sample_axis(cif, {"A": "A"})


# ---------------------------------------------------------------------------
# 5. Review 2 regressions: cancellation, atomic registration, exclusive
#    publication, close/semaphore ordering, per-path errors, path freezing
# ---------------------------------------------------------------------------

def test_async_writer_cancelled_queued_write_releases_slot_and_never_hangs(tmp_path):
    gate = threading.Event()
    started = threading.Event()
    writer = AsyncArtifactWriter(max_workers=1, max_pending=1, enabled=True)
    try:
        writer.submit(
            lambda: (started.set(), gate.wait(timeout=5.0)), path=tmp_path / "block",
        )
        assert started.wait(timeout=2.0)

        cancelled_path = tmp_path / "cancelled.bin"
        queued = writer.write_bytes(cancelled_path, b"never")
        assert queued.cancel()
        deadline = time.monotonic() + 2.0
        while writer.pending_count and time.monotonic() < deadline:
            time.sleep(0.005)
        # The cancelled queued write released its semaphore slot and pending map.
        assert writer.pending_count == 0

        # Cancellation is a terminal state for the path; waiting must not hang.
        with pytest.raises(CancelledError):
            writer.wait(cancelled_path)

        # The freed backpressure slot admits another write while the worker is
        # still occupied by the blocked task.
        admitted = threading.Event()

        def submit_after_cancel():
            writer.submit(lambda: None, path=tmp_path / "after")
            admitted.set()

        thread = threading.Thread(target=submit_after_cancel)
        thread.start()
        assert admitted.wait(timeout=2.0)
        thread.join(timeout=2.0)

        gate.set()
        writer.flush()
        assert writer.pending_count == 0
    finally:
        gate.set()
        writer.close(raise_on_error=False)


def test_async_writer_same_path_registration_is_atomic(tmp_path):
    target = tmp_path / "same.bin"
    writer = AsyncArtifactWriter(max_workers=2, max_pending=8, enabled=True)
    guard = threading.Lock()
    state = {"active": 0, "max_parallel": 0}
    barrier = threading.Barrier(2)

    def write(tag: bytes):
        with guard:
            state["active"] += 1
            state["max_parallel"] = max(state["max_parallel"], state["active"])
        try:
            time.sleep(0.1)
            target.write_bytes(tag)
        finally:
            with guard:
                state["active"] -= 1

    def submit(tag: bytes):
        barrier.wait()
        writer.submit(write, tag, path=target)

    try:
        threads = [threading.Thread(target=submit, args=(tag,)) for tag in (b"a", b"b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)
        writer.flush()
    finally:
        writer.close(raise_on_error=False)
    # The second submitter observed the first in-flight Future and serialized.
    assert state["max_parallel"] == 1
    assert target.read_bytes() in {b"a", b"b"}


def test_async_writer_exclusive_publishes_full_bytes_atomically(tmp_path, monkeypatch):
    writer = AsyncArtifactWriter(max_workers=2, enabled=True)
    dest = tmp_path / "exclusive.bin"
    links: list[Path] = []

    def spy_link(src, dst):
        if not links:
            # First publish: the complete temp payload is linked to a path
            # that is not visible yet, never a partially written "xb" file.
            assert Path(src).read_bytes() == b"payload"
            assert not Path(dst).exists()
        links.append(Path(dst))
        return real_link(src, dst)

    real_link = os.link
    monkeypatch.setattr(async_io.os, "link", spy_link)
    try:
        writer.write_bytes(dest, b"payload", exclusive=True).result(timeout=5.0)
        assert links == [dest]
        assert dest.read_bytes() == b"payload"
        assert not list(tmp_path.glob(".exclusive.bin.*.tmp"))

        # verify_if_exists accepts an identical already-published file.
        writer.write_bytes(
            dest, b"payload", exclusive=True, verify_if_exists=True,
        ).result(timeout=5.0)
        with pytest.raises(ValueError, match="already exists"):
            writer.write_bytes(
                dest, b"different", exclusive=True, verify_if_exists=True,
            ).result(timeout=5.0)
        # The background failure is also queued for the next synchronous
        # barrier; consume it before the next submit.
        with pytest.raises(ValueError, match="already exists"):
            writer.flush()
        assert dest.read_bytes() == b"payload"
        with pytest.raises(FileExistsError):
            writer.write_bytes(dest, b"other", exclusive=True).result(timeout=5.0)
        assert dest.read_bytes() == b"payload"
    finally:
        writer.close(raise_on_error=False)


def test_async_writer_close_stops_admission_before_draining(tmp_path):
    gate = threading.Event()
    started = threading.Event()
    writer = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    writer.submit(
        lambda: (started.set(), gate.wait(timeout=5.0)), path=tmp_path / "block",
    )
    assert started.wait(timeout=2.0)
    errors: list[BaseException] = []

    def do_close():
        try:
            writer.close()
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    thread = threading.Thread(target=do_close)
    thread.start()
    deadline = time.monotonic() + 2.0
    while not writer._closed and time.monotonic() < deadline:
        time.sleep(0.005)
    assert writer._closed
    # New submissions are rejected immediately while the drain is blocked.
    with pytest.raises(RuntimeError, match="closed"):
        writer.write_text(tmp_path / "new.txt", "late")

    gate.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert errors == []
    assert not (tmp_path / "new.txt").exists()


def test_async_writer_wait_for_path_survives_global_error_consumption(tmp_path):
    writer = AsyncArtifactWriter(max_workers=2, enabled=True)
    failing = tmp_path / "failing.bin"
    try:
        writer.submit(
            lambda: (_ for _ in ()).throw(OSError("path-specific boom")), path=failing,
        )
        deadline = time.monotonic() + 2.0
        while writer.stats()["failed"] < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        # Another consumer pops the global misc error list.
        with pytest.raises(OSError, match="path-specific boom"):
            writer.flush()
        # The per-path terminal error is still available to ``wait(path)``.
        with pytest.raises(OSError, match="path-specific boom"):
            writer.wait(failing)
    finally:
        writer.close(raise_on_error=False)


def test_async_writer_freezes_destination_before_execution(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    gate = threading.Event()
    started = threading.Event()
    writer = AsyncArtifactWriter(max_workers=1, max_pending=4, enabled=True)
    original_cwd = os.getcwd()
    try:
        writer.submit(
            lambda: (started.set(), gate.wait(timeout=5.0)), path=first / "block",
        )
        assert started.wait(timeout=2.0)
        os.chdir(first)
        future = writer.write_text("relative.txt", "frozen-destination")
        # The queued task must still target the directory that was current at
        # submission time, not the new working directory.
        os.chdir(second)
        gate.set()
        future.result(timeout=5.0)
        assert (first / "relative.txt").read_text(encoding="utf-8") == "frozen-destination"
        assert not (second / "relative.txt").exists()
    finally:
        os.chdir(original_cwd)
        gate.set()
        writer.close(raise_on_error=False)
