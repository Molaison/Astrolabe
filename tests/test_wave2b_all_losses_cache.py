"""Every structure-parsing loss and selector shares the read-only structure cache.

The tests drive the real module loaders that each registered loss uses, cold and
warm, sequentially and through ``LossEngine`` with ``ASTROLABE_LOSS_WORKERS=4``.
They also verify that mutable alignment/export paths receive isolated copies and
that the repository-wide thread-safety audit marks every loss with process-global
side effects as ``thread_safe=False``.
"""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import astrolabe.losses  # noqa: F401 - import every registered loss module
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.losses import (
    binding_site,
    channel_hole,
    cyclic,
    cyclic_closure,
    design_screening,
    peptide_plug,
    ph_binding_endpoint,
    repeat_symmetry,
    structure,
)
from astrolabe.losses.base import LossEngine, loss_registry
from astrolabe.losses.structure_cache import (
    clear_structure_cache,
    load_atom_table,
    load_biopdb_model_copy,
    load_readonly_model,
    load_readonly_models,
)
from astrolabe.losses.utils import LossRegistry
from astrolabe.selectors import preparation
from astrolabe.selectors.selection import SelectionContext


# ---------------------------------------------------------------------------
# Toy structure builders and parser instrumentation
# ---------------------------------------------------------------------------


def _toy_structure(*, shift_x: float = 0.0):
    from Bio.PDB import Atom, Chain, Model, Residue, Structure

    root = Structure.Structure("toy")
    model = Model.Model(0)
    root.add(model)

    def add_atom(residue, name, xyz, element):
        residue.add(Atom.Atom(name, np.asarray(xyz, dtype=float), 20.0, 1.0, " ", f"{name:>4}", 1, element=element))

    binder = Chain.Chain("A")
    model.add(binder)
    for index in range(3):
        residue = Residue.Residue((" ", index + 1, " "), "ALA", "")
        binder.add(residue)
        base = np.array([index * 4.0 + shift_x, 0.0, 0.0])
        for name, offset, element in (
            ("N", (-1.0, 0.0, 0.0), "N"),
            ("CA", (0.0, 0.3, 0.0), "C"),
            ("C", (1.0, 0.0, 0.0), "C"),
            ("O", (1.2, -0.7, 0.3), "O"),
            ("CB", (0.0, 1.4, 0.4), "C"),
        ):
            add_atom(residue, name, base + np.asarray(offset), element)

    for chain_id, angle in (("B", 0.0), ("C", np.pi)):
        chain = Chain.Chain(chain_id)
        model.add(chain)
        for index in range(1, 5):
            residue = Residue.Residue((" ", index, " "), "ALA", "")
            chain.add(residue)
            x = 8.0 * np.cos(angle) + shift_x
            y = 8.0 * np.sin(angle)
            z = index * 3.0
            for name, offset, element in (
                ("N", (-1.0, 0.0, 0.0), "N"),
                ("CA", (0.0, 0.0, 0.0), "C"),
                ("C", (1.0, 0.0, 0.0), "C"),
            ):
                add_atom(residue, name, np.array([x, y, z]) + np.asarray(offset), element)
    return root


def _write_pdb(path: Path, *, shift_x: float = 0.0) -> Path:
    from Bio.PDB import PDBIO

    writer = PDBIO()
    writer.set_structure(_toy_structure(shift_x=shift_x))
    writer.save(str(path))
    return path


def _write_cif(path: Path, *, shift_x: float = 0.0) -> Path:
    from Bio.PDB import MMCIFIO

    writer = MMCIFIO()
    writer.set_structure(_toy_structure(shift_x=shift_x))
    writer.save(str(path))
    return path


def _rewrite_with_new_mtime(path: Path, *, shift_x: float) -> None:
    before = path.stat()
    _write_pdb(path, shift_x=shift_x)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10_000_000))


class _ParserCounts:
    def __init__(self) -> None:
        self.pdb = 0
        self.cif = 0

    def total(self) -> int:
        return self.pdb + self.cif

    def reset(self) -> None:
        self.pdb = 0
        self.cif = 0


@pytest.fixture
def parser_counts(monkeypatch):
    """Count every Bio.PDB parser construction from both cache and file_parser."""
    import Bio.PDB as bio_pdb
    import astrolabe.utils.file_parser as file_parser

    counts = _ParserCounts()
    real_pdb = bio_pdb.PDBParser
    real_cif = bio_pdb.MMCIFParser

    def make_counting(parser_cls, key):
        class _CountingParser:
            def __init__(self, *args, **kwargs):
                setattr(counts, key, getattr(counts, key) + 1)
                self._parser = parser_cls(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._parser, name)

        return _CountingParser

    for module in (bio_pdb, file_parser):
        monkeypatch.setattr(module, "PDBParser", make_counting(real_pdb, "pdb"))
        monkeypatch.setattr(module, "MMCIFParser", make_counting(real_cif, "cif"))
    yield counts


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_structure_cache()
    yield
    clear_structure_cache()


@pytest.fixture
def toy_pdb(tmp_path):
    return _write_pdb(tmp_path / "toy.pdb")


# ---------------------------------------------------------------------------
# Loader helpers representing each migrated loss module
# ---------------------------------------------------------------------------


def _binding_site_loader(path):
    model = binding_site._load_biopython_structure(Path(path))
    return float(next(model.get_atoms()).coord[0])


def _channel_hole_loader(path):
    parsed = channel_hole._load_structure(path)
    return float(next(parsed.get_atoms()).coord[0])


def _cyclic_loader(path):
    return float(cyclic.get_coord_CA(str(path))[0][2])


def _cyclic_closure_loader(path):
    return float(len(cyclic_closure._load_atom_index(Path(path))))


def _design_screening_loader(path):
    parsed = design_screening._load_biopython_structure(Path(path))
    atoms = design_screening._iter_atoms(Path(path))
    design_screening._chain_residue_indices(Path(path), "A")
    return float(next(parsed.get_atoms()).coord[0]) + float(len(atoms))


def _peptide_plug_loader(path):
    metrics = peptide_plug.compute_peptide_plug_metrics_for_structure(
        path, binder_chain="A", target_chains=("B", "C"),
    )
    return float(metrics["plug_score"])


def _repeat_symmetry_loader(path):
    parsed = repeat_symmetry._load_cached_structure(path)
    return float(next(parsed.get_atoms()).coord[0])


def _structure_loader(path):
    readonly = structure.load_readonly_model(path)
    full = structure._load_full_structure(path, "audit")
    return float(next(readonly.get_atoms()).coord[0]) + float(next(full.get_atoms()).coord[0])


ALL_LOADERS = (
    _structure_loader,
    _binding_site_loader,
    _channel_hole_loader,
    _cyclic_loader,
    _cyclic_closure_loader,
    _design_screening_loader,
    _peptide_plug_loader,
    _repeat_symmetry_loader,
)


def _exercise_all_loaders(path) -> list[float]:
    return [loader(path) for loader in ALL_LOADERS]


# ---------------------------------------------------------------------------
# 1. Cold/warm cache behavior across every loss loader
# ---------------------------------------------------------------------------


def test_every_loss_loader_shares_cache_and_never_reparses(toy_pdb, parser_counts):
    first = _exercise_all_loaders(toy_pdb)
    # Every Bio.PDB consumer now derives from one cached multi-MODEL parse:
    # the frozen read-only view and mutable deep copies share it. parse_pdb
    # has no PDBParser, so PDB files contribute exactly this one construction.
    assert parser_counts.pdb == 1, parser_counts.__dict__
    assert parser_counts.cif == 0

    for _ in range(3):
        assert _exercise_all_loaders(toy_pdb) == pytest.approx(first)
    assert parser_counts.pdb == 1, "warm loaders must not re-parse"
    assert parser_counts.cif == 0


def test_cif_loss_loaders_share_cache_too(tmp_path, parser_counts):
    path = _write_cif(tmp_path / "toy.cif")
    first = _exercise_all_loaders(path)
    # One shared Bio.PDB multi-MODEL parse plus the parse_mmcif residue table.
    assert parser_counts.cif == 2, parser_counts.__dict__
    assert parser_counts.pdb == 0

    assert _exercise_all_loaders(path) == pytest.approx(first)
    assert parser_counts.cif == 2, "warm CIF loaders must not re-parse"


# ---------------------------------------------------------------------------
# 2. Parallel LossEngine execution uses the same cache
# ---------------------------------------------------------------------------


def _make_scores(names=("ABC",), path=None):
    return Scores(
        names=list(names),
        overall=OverallScores(metrics={"plddt": {name: [85.0] for name in names}}),
        artifacts=ScoreArtifacts(structures={name: Path(path) for name in names}),
    )


def _make_engine(registry: LossRegistry):
    engine = LossEngine.__new__(LossEngine)
    engine.registry = registry
    engine.stage_state = None
    engine.runtime_context = SimpleNamespace(
        design_state=SimpleNamespace(protomers={}),
        selector_preparation=None,
        current_run_state=SimpleNamespace(step=3),
        components=SimpleNamespace(stage_manager=SimpleNamespace(current_stage="stage_a")),
    )
    engine._last_loss_measurements = {}
    engine._last_loss_measurement_records = {}
    return engine


def _loader_registry(path) -> LossRegistry:
    registry = LossRegistry()

    def make_term(operation):
        def _term(eval_result):
            return float(operation(path))

        return _term

    def register(name, operation):
        registry.register(name=name, result_scope="aggregate")(make_term(operation))

    register("term_structure", _structure_loader)
    register("term_binding_site", _binding_site_loader)
    register("term_channel_hole", _channel_hole_loader)
    register("term_cyclic", _cyclic_loader)
    register("term_cyclic_closure", _cyclic_closure_loader)
    register("term_design_screening", _design_screening_loader)
    register("term_peptide_plug", _peptide_plug_loader)
    register("term_repeat_symmetry", _repeat_symmetry_loader)

    def make_selector_term(index):
        def _selector_term(eval_result):
            context = SelectionContext.from_structures({"ABC": path})
            context.model("ABC")
            return float(len(context.chains) + index)

        return _selector_term

    for index in range(4):
        registry.register(
            name=f"term_selector_preparation_{index}", result_scope="aggregate",
        )(make_selector_term(index))

    return registry


def _run_engine(registry, path, workers: int, monkeypatch):
    monkeypatch.setenv("ASTROLABE_LOSS_WORKERS", str(workers))
    engine = _make_engine(registry)
    loss_specs = {
        name: (name, registry.get_function(name), {})
        for name in registry.valid_losses
    }
    _, terms = engine._extract_scores_from_specs(_make_scores(path=path), loss_specs)
    return terms


def test_parallel_loss_engine_shares_cache_without_reparsing(toy_pdb, parser_counts, monkeypatch):
    registry = _loader_registry(toy_pdb)

    clear_structure_cache()
    parser_counts.reset()
    sequential = _run_engine(registry, toy_pdb, 1, monkeypatch)
    sequential_parses = (parser_counts.pdb, parser_counts.cif)

    clear_structure_cache()
    parser_counts.reset()
    parallel = _run_engine(registry, toy_pdb, 4, monkeypatch)

    assert dict(parallel) == pytest.approx(dict(sequential))
    assert (parser_counts.pdb, parser_counts.cif) == sequential_parses
    # Residue parsing and the BioPython cache now share one parse path.
    assert parser_counts.pdb == 1, parser_counts.__dict__
    assert parser_counts.cif == 0


# ---------------------------------------------------------------------------
# 3. Overwriting the file invalidates every loader immediately
# ---------------------------------------------------------------------------


def test_file_overwrite_invalidates_every_loss_cache(toy_pdb, parser_counts):
    baseline = _exercise_all_loaders(toy_pdb)
    assert parser_counts.pdb == 1

    _rewrite_with_new_mtime(toy_pdb, shift_x=50.0)
    updated = _exercise_all_loaders(toy_pdb)

    assert parser_counts.pdb >= 2, "the shared parse must re-read the new revision"
    # The structure loader sums a frozen model and a mutable copy.
    assert updated[0] - baseline[0] == pytest.approx(100.0, abs=1e-3)
    for index in (1, 2, 3, 5, 7):
        assert updated[index] - baseline[index] == pytest.approx(50.0, abs=1e-3)
    # Atom counts and the peptide-plug geometry are recomputed, not stale.
    assert updated[4] == baseline[4]
    assert np.isfinite(updated[6])


# ---------------------------------------------------------------------------
# 4. Mutable copies cannot poison the shared template under concurrency
# ---------------------------------------------------------------------------


def _translate_every_atom(structure_model, delta):
    for atom in structure_model.get_atoms():
        atom.transform(np.eye(3), np.asarray(delta, dtype=float))


def test_mutating_alignment_copies_never_poison_cached_structures(toy_pdb):
    baseline_readonly = float(next(load_readonly_model(toy_pdb).get_atoms()).coord[0])
    baseline_copy = float(next(load_biopdb_model_copy(toy_pdb).get_atoms()).coord[0])

    def mutate(module):
        parsed = module(toy_pdb)
        _translate_every_atom(parsed, (1000.0, 0.0, 0.0))
        return float(next(parsed.get_atoms()).coord[0])

    operations = (
        channel_hole._load_structure,
        design_screening._load_biopython_structure,
        repeat_symmetry._load_cached_structure,
        lambda path: structure._load_full_structure(path, "mutated"),
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        mutated = list(pool.map(mutate, operations * 4))

    assert all(value == pytest.approx(baseline_copy + 1000.0, abs=1e-3) for value in mutated)
    assert float(next(load_readonly_model(toy_pdb).get_atoms()).coord[0]) == pytest.approx(baseline_readonly)
    assert float(next(load_biopdb_model_copy(toy_pdb).get_atoms()).coord[0]) == pytest.approx(baseline_copy)

    copy_a = load_biopdb_model_copy(toy_pdb)
    copy_b = load_biopdb_model_copy(toy_pdb)
    assert copy_a is not copy_b


# ---------------------------------------------------------------------------
# 5. Selector preparation shares bytes and the parsed gemmi model
# ---------------------------------------------------------------------------


def test_selector_preparation_shares_bytes_and_models(toy_pdb, monkeypatch):
    from astrolabe.selectors import structure as selector_structure

    real_read_bytes = Path.read_bytes
    real_read_model = selector_structure.read_model
    reads = {"bytes": 0, "models": 0}

    def counting_read_bytes(self):
        reads["bytes"] += 1
        return real_read_bytes(self)

    def counting_read_model(*args, **kwargs):
        reads["models"] += 1
        return real_read_model(*args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    monkeypatch.setattr(selector_structure, "read_model", counting_read_model)

    source = preparation.read_coordinate_source(toy_pdb)
    snapshot = preparation.prepare_coordinate_snapshot(source)
    baseline_x = float(next(iter(next(iter(snapshot.model))))[0].pos.x)

    def prepare():
        cached_source = preparation.read_coordinate_source(toy_pdb)
        assert cached_source.contents is source.contents
        return preparation.prepare_coordinate_snapshot(cached_source)

    with ThreadPoolExecutor(max_workers=8) as pool:
        snapshots = list(pool.map(lambda _: prepare(), range(8)))

    assert reads == {"bytes": 1, "models": 1}, reads
    assert all(float(next(iter(next(iter(item.model))))[0].pos.x) == pytest.approx(baseline_x) for item in snapshots)

    # A new revision invalidates both the byte and the model snapshot.
    _rewrite_with_new_mtime(toy_pdb, shift_x=25.0)
    updated = preparation.prepare_coordinate_snapshot(preparation.read_coordinate_source(toy_pdb))
    updated_x = float(next(iter(next(iter(updated.model))))[0].pos.x)
    assert updated_x - baseline_x == pytest.approx(25.0, abs=1e-3)
    assert reads["models"] == 2


def test_independent_selection_contexts_share_coordinate_snapshots(toy_pdb, monkeypatch):
    from astrolabe.selectors import structure as selector_structure

    real_read_model = selector_structure.read_model
    models = []

    def counting_read_model(*args, **kwargs):
        models.append(1)
        return real_read_model(*args, **kwargs)

    monkeypatch.setattr(selector_structure, "read_model", counting_read_model)

    def context_model(_):
        context = SelectionContext.from_structures({"ABC": toy_pdb})
        return [chain.name for chain in context.model("ABC")]

    with ThreadPoolExecutor(max_workers=6) as pool:
        observed = list(pool.map(context_model, range(6)))

    assert all(chains == ["A", "B", "C"] for chains in observed)
    assert len(models) == 1, models


# ---------------------------------------------------------------------------
# 6. ph_binding_endpoint binds source bytes only after the async-write barrier
# ---------------------------------------------------------------------------


def test_ph_binding_endpoint_waits_for_pending_async_writes(toy_pdb, monkeypatch):
    import astrolabe.evaluators.async_io as async_io

    seen: list[str] = []
    real_wait = async_io.wait_for_path

    def recording_wait(path):
        seen.append(str(path))
        return real_wait(path)

    monkeypatch.setattr(async_io, "wait_for_path", recording_wait)
    monkeypatch.setattr(
        ph_binding_endpoint,
        "_live_cached",
        lambda request_json, digest: json.dumps({"rosetta": 1.25}),
    )

    scores = Scores(names=["ABC"], artifacts=ScoreArtifacts(structures={"ABC": toy_pdb}))
    result = ph_binding_endpoint.ph_binding_endpoint(
        scores,
        metric="rosetta",
        binder_chains=["A"],
        target_chains=["B"],
        local_residues=["A:1"],
    )

    assert result == {"ABC": pytest.approx(1.25)}
    assert str(toy_pdb) in seen


# ---------------------------------------------------------------------------
# 7. Repository-wide thread-safety audit
# ---------------------------------------------------------------------------


EXPECTED_THREAD_UNSAFE_LOSSES = {
    # Seeded/scoped process-global state in an isolated worker; already audited.
    "ph_binding_endpoint",
    "proton_state_gap",
    # Unsynchronised process-global network cache and shared audit attachment.
    "ph_core_network",
    # Advances the process-global random module stream.
    "circle_dual_cyclic",
    # Shared per-step HOLE output directories and a process-global runtime context.
    "channel_hole",
    "best_channel_effective_path_len",
    "best_channel_min_radius",
    "channel_softplus_radius",
    # First-use compile races on one shared binary path.
    "odesign_tmscore",
    # InterfaceAnalyzerMover pack-separated sampling shares the process-global
    # Rosetta RNG.
    "physical_interface_score",
    "bindcraft_interface_sc",
    "bindcraft_interface_dG",
    "bindcraft_interface_dSASA",
    "bindcraft_interface_interface_hbonds",
    "bindcraft_interface_delta_unsat_hbonds",
    "bindcraft_binder_score",
    "bindcraft_surface_hydrophobicity",
    # pH states are built with PackRotamersMover (process-global Rosetta RNG).
    "ph_score",
    "ph_histidine_cation_acceptors",
    "ph_positive_charge_count",
    "ph_dddg_elec",
    # Writes the shared eval_result._interface_holes_details mapping.
    "interface_holes",
}


def test_thread_safety_audit_marks_every_global_side_effect_loss_unsafe():
    actual = {
        name for name in loss_registry.valid_losses
        if loss_registry.get_metadata(name).thread_safe is False
    }
    assert actual == EXPECTED_THREAD_UNSAFE_LOSSES

    for name in loss_registry.valid_losses:
        metadata = loss_registry.get_metadata(name)
        assert type(metadata.thread_safe) is bool
        assert callable(loss_registry.get_function(name))


# ---------------------------------------------------------------------------
# 8. True immutability of every cached read-only array
# ---------------------------------------------------------------------------


def test_cached_arrays_reject_setflags_write_true(toy_pdb):
    from astrolabe.losses.structure_cache import load_heavy_atom_coords

    arrays = [
        load_atom_table(toy_pdb)["atom_coord"],
        load_atom_table(toy_pdb)["res_index"],
        load_atom_table(toy_pdb)["chain_name"],
        load_heavy_atom_coords(toy_pdb),
        next(load_readonly_model(toy_pdb).get_atoms()).coord,
    ]
    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.setflags(write=True)


# ---------------------------------------------------------------------------
# 9. BioPython parses are serialized against warning-filter leaks
# ---------------------------------------------------------------------------


def test_biopdb_parsing_lock_serializes_get_structure(tmp_path, monkeypatch):
    from Bio.PDB import PDBParser

    paths = [_write_pdb(tmp_path / f"lock{i}.pdb", shift_x=float(i)) for i in range(4)]
    real_get_structure = PDBParser.get_structure
    active = 0
    peak = 0
    guard = threading.Lock()

    def wrapped(self, *args, **kwargs):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.02)
            return real_get_structure(self, *args, **kwargs)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(PDBParser, "get_structure", wrapped)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(load_readonly_model, paths))

    assert peak == 1


# ---------------------------------------------------------------------------
# 10. Caller-visible format/compression precedes symlink resolution
# ---------------------------------------------------------------------------


def test_symlink_format_and_compression_included_in_cache_key(tmp_path):
    target = tmp_path / "coordinates_without_extension"
    _write_cif(target)
    cif_link = tmp_path / "model.cif"
    pdb_link = tmp_path / "model.pdb"
    cif_link.symlink_to(target)
    pdb_link.symlink_to(target)

    model = load_readonly_model(cif_link)
    assert [chain.id for chain in model] == ["A", "B", "C"]

    # A PDB-named symlink to the same resolved target must not reuse the mmCIF
    # cache entry: the format belongs to the caller-visible name and the key.
    with pytest.raises(Exception):
        load_readonly_model(pdb_link)


# ---------------------------------------------------------------------------
# 11. Multi-MODEL structures retain every model
# ---------------------------------------------------------------------------


def test_multi_model_structure_retains_every_model(tmp_path):
    from Bio.PDB import PDBIO

    single = _write_pdb(tmp_path / "single.pdb")
    structure = _toy_structure()
    second = copy.deepcopy(structure[0])
    second.detach_parent()
    second.id = 1
    structure.add(second)
    multi = tmp_path / "multi.pdb"
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(multi))

    assert len(load_readonly_models(single)) == 1
    assert len(load_readonly_models(multi)) == 2
    single_atoms = load_atom_table(single)["atom_coord"].shape[0]
    multi_atoms = load_atom_table(multi)["atom_coord"].shape[0]
    assert multi_atoms == single_atoms * 2
    assert len(cyclic.get_coord_CA(str(multi))) == len(cyclic.get_coord_CA(str(single))) * 2


# ---------------------------------------------------------------------------
# 12. Frozen references verify fresh bytes, not a stale stat-cache entry
# ---------------------------------------------------------------------------


def _coordinate_pdb(x: float) -> bytes:
    return (
        "ATOM      1  CA  ALA A   1    "
        f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           C\n"
        "END\n"
    ).encode("ascii")


def test_frozen_reference_detects_same_size_same_mtime_swap(tmp_path):
    from astrolabe.evaluators.contract import SampleKey
    from astrolabe.selectors.frozen_reference import ReferenceSample
    from astrolabe.selectors.preparation import read_coordinate_source

    path = tmp_path / "frozen.pdb"
    first_bytes = _coordinate_pdb(0.0)
    second_bytes = _coordinate_pdb(1.0)
    assert len(first_bytes) == len(second_bytes)
    path.write_bytes(first_bytes)
    source = read_coordinate_source(path)
    sample = ReferenceSample(
        request_id="req", assembly="A", sample=SampleKey("native-0"),
        _input=None, _source=source, _context=None, _evidence=None,
    )
    sample._verify_coordinates()

    before = os.stat(path)
    path.write_bytes(second_bytes)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(path)
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns

    # The stat-keyed byte cache would still hold first_bytes here.
    assert read_coordinate_source(path).contents == first_bytes
    with pytest.raises(ValueError, match="coordinates changed"):
        sample._verify_coordinates()


# ---------------------------------------------------------------------------
# 13. SelectionContext.model() never exposes a shared mutable gemmi model
# ---------------------------------------------------------------------------


def test_selection_context_model_returns_isolated_clone(toy_pdb):
    context = SelectionContext.from_structures({"ABC": toy_pdb})
    first = context.model("ABC")
    second = context.model("ABC")
    assert first is not second

    original_x = first[0][0][0].pos.x
    first[0][0][0].pos.x = original_x + 100.0
    assert context.model("ABC")[0][0][0].pos.x == pytest.approx(original_x)


# ---------------------------------------------------------------------------
# 14. Contact search filters non-finite atoms and preserves exact boundaries
# ---------------------------------------------------------------------------

_CA_BOUNDARY = 2.4981450686011595
_SC_BOUNDARY = 4.055604584107955


def _contact_parsed(residues, *, atom_index=1):
    """Build the parser-shaped dict consumed by the contact helpers.

    ``residues`` is a list of ``(chain, resseq, xyz)`` and every residue gets a
    single observed atom at ``atom_index`` (1 = Cα, 2 = first sidechain slot).
    """
    xyz = np.zeros((len(residues), 14, 3), dtype=float)
    mask = np.zeros((len(residues), 14), dtype=bool)
    pdb_idx = []
    for row, (chain, resseq, coord) in enumerate(residues):
        pdb_idx.append((str(chain), int(resseq)))
        if coord is not None:
            xyz[row, atom_index] = coord
            mask[row, atom_index] = True
    return {"xyz": xyz, "mask": mask, "pdb_idx": pdb_idx}


def test_ca_contact_pairs_ignore_nonfinite_coordinates():
    from astrolabe.losses import interaction as interaction_losses

    parsed = _contact_parsed([
        ("A", 1, (0.0, 0.0, 0.0)),
        ("B", 2, (float("nan"), float("nan"), float("nan"))),
        ("C", 3, (1.0, 0.0, 0.0)),
    ])
    assert interaction_losses._ca_contact_pairs(parsed) == [(0, 2)]


def test_ca_contact_pairs_keep_strict_cutoff_at_boundary():
    from astrolabe.losses import interaction as interaction_losses

    below = float(np.nextafter(_CA_BOUNDARY, 0.0))
    above = float(np.nextafter(_CA_BOUNDARY, float("inf")))

    def _pairs(distance):
        parsed = _contact_parsed([
            ("A", 1, (0.0, 0.0, 0.0)),
            ("B", 2, (distance, 0.0, 0.0)),
        ])
        return interaction_losses._ca_contact_pairs(parsed, cutoff=_CA_BOUNDARY)

    # Cα contacts use a strict ``<`` comparison.
    assert _pairs(_CA_BOUNDARY) == []
    assert _pairs(above) == []
    assert _pairs(below) == [(0, 1)]


def test_sc_contact_pairs_ignore_nonfinite_atoms():
    from astrolabe.losses import interaction as interaction_losses

    parsed = _contact_parsed([
        ("A", 1, (0.0, 0.0, 0.0)),
        ("B", 2, (float("inf"), 0.0, 0.0)),
        ("C", 3, (1.0, 0.0, 0.0)),
    ], atom_index=2)
    assert interaction_losses._sc_contact_pairs(parsed) == [(0, 2)]


def test_sc_contact_pairs_keep_inclusive_cutoff_at_boundary():
    from astrolabe.losses import interaction as interaction_losses

    above = float(np.nextafter(_SC_BOUNDARY, float("inf")))

    def _pairs(distance):
        parsed = _contact_parsed([
            ("A", 1, (0.0, 0.0, 0.0)),
            ("B", 2, (distance, 0.0, 0.0)),
        ], atom_index=2)
        return interaction_losses._sc_contact_pairs(parsed, cutoff=_SC_BOUNDARY)

    # Sidechain contacts use an inclusive ``<=`` comparison.
    assert _pairs(_SC_BOUNDARY) == [(0, 1)]
    assert _pairs(above) == []
