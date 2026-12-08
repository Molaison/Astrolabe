"""Phase 6 / T6.2 Wave 2: leaf loss modules stay free of direct global_config coupling."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.scores import OverallScores, ScoreArtifacts, Scores
from astrolabe.losses import (
    binding_site,
    channel_hole,
    confidence,
    cyclic_closure,
    interaction,
    pair_pae,
    predocker,
    repeat_symmetry,
    rna_secondary,
    sequence,
    structure,
)
from astrolabe.losses.base import (
    LossEngine,
    LossRuntimeContext,
    resolve_loss_runtime_context,
    use_loss_runtime_context,
)


LOSSES_DIR = Path(__file__).resolve().parents[1] / "astrolabe" / "losses"
SELECTORS_DIR = Path(__file__).resolve().parents[1] / "astrolabe" / "selectors"
WAVE2_LEAF_MODULES = (
    "structure.py",
    "channel_hole.py",
    "repeat_symmetry.py",
    "interaction.py",
    "sequence.py",
    "confidence.py",
    "binding_site.py",
    "pair_pae.py",
    "rna_secondary.py",
    "predocker.py",
    "cyclic_closure.py",
)


@pytest.fixture(autouse=True)
def _isolated_global_config():
    global_config.reset()
    yield
    global_config.reset()


def _protein_protomer(seq: str):
    return SimpleNamespace(
        type=ProtomerTypes.PROTEIN,
        sequence=seq,
        mutated_sequence=seq,
        length=len(seq),
    )


def _rna_protomer(seq: str):
    return SimpleNamespace(
        type=ProtomerTypes.RNA,
        sequence=seq,
        mutated_sequence=seq,
        length=len(seq),
    )


def _ligand_protomer():
    return SimpleNamespace(
        type=ProtomerTypes.SMILES,
        sequence="CCO",
        mutated_sequence="CCO",
        length=1,
    )


def _make_scores(
    names: list[str],
    *,
    structures: dict[str, Path] | None = None,
    chain_pair_metrics: dict[str, dict[str, list[np.ndarray]]] | None = None,
) -> Scores:
    return Scores(
        names=list(names),
        overall=OverallScores(chain_pair_metrics=chain_pair_metrics or {}),
        artifacts=ScoreArtifacts(structures=structures or {}),
    )


def test_leaf_loss_modules_have_no_global_config_references():
    """AST and source boundary check: zero global_config refs in astrolabe/losses and astrolabe/selectors."""
    present_files = sorted(p.name for p in LOSSES_DIR.glob("*.py"))
    for leaf_name in WAVE2_LEAF_MODULES:
        assert leaf_name in present_files, f"Expected leaf loss module missing: {leaf_name}"

    offenders_regex: list[str] = []
    offenders_ast: list[str] = []
    token_re = re.compile(r"\bglobal_config\b")

    for pkg_dir in (LOSSES_DIR, SELECTORS_DIR):
        for path in sorted(pkg_dir.glob("*.py")):
            rel = f"{pkg_dir.name}/{path.name}"
            source = path.read_text(encoding="utf-8")
            if token_re.search(source):
                offenders_regex.append(rel)

            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "global_config" in alias.name.split(".") or alias.asname == "global_config":
                            offenders_ast.append(f"{rel}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    module_parts = (node.module or "").split(".")
                    if "global_config" in module_parts or any(
                        alias.name == "global_config" or alias.asname == "global_config"
                        for alias in node.names
                    ):
                        offenders_ast.append(f"{rel}:{node.lineno}")
                elif isinstance(node, ast.Name) and node.id == "global_config":
                    offenders_ast.append(f"{rel}:{node.lineno}")
                elif isinstance(node, ast.Attribute) and node.attr == "global_config":
                    offenders_ast.append(f"{rel}:{node.lineno}")

    assert offenders_regex == [], f"Modules referencing global_config in source: {offenders_regex}"
    assert offenders_ast == [], f"Modules referencing global_config in AST: {offenders_ast}"


def test_loss_runtime_context_tracks_live_state_reset_monkeypatch_and_scope(monkeypatch):
    global_config.current_run_state.step = 3
    global_config.design_state.protomers = {"A": _protein_protomer("AAAA")}
    ctx = resolve_loss_runtime_context()
    assert isinstance(ctx, LossRuntimeContext)
    assert ctx.current_run_state.step == 3
    assert ctx.protomers["A"].mutated_sequence == "AAAA"

    # Live mutation on the same active state is visible immediately (no stale caching).
    global_config.current_run_state.step = 4
    global_config.design_state.protomers["A"].mutated_sequence = "AAGG"
    assert resolve_loss_runtime_context().current_run_state.step == 4
    assert resolve_loss_runtime_context().protomers["A"].mutated_sequence == "AAGG"

    # Resetting global_config switches default resolution to the new live run.
    global_config.reset()
    assert resolve_loss_runtime_context().current_run_state.step == 0
    assert resolve_loss_runtime_context().protomers == {}

    # Monkeypatching global_config._current_state is respected dynamically.
    patched_state = global_config.RuntimeState()
    patched_state.get_owner("current_run_state").step = 42
    monkeypatch.setattr(global_config, "_current_state", patched_state)
    assert resolve_loss_runtime_context().current_run_state.step == 42

    # Scoped use_loss_runtime_context overrides without mutating global_config and restores on exit.
    scoped_state = global_config.RuntimeState()
    scoped_state.get_owner("current_run_state").step = 99
    with use_loss_runtime_context(scoped_state) as bound:
        assert bound is not None
        assert resolve_loss_runtime_context().current_run_state.step == 99
        scoped_state.get_owner("current_run_state").step = 100
        assert resolve_loss_runtime_context().current_run_state.step == 100
        # Explicit runtime_context argument beats the active scope.
        explicit_state = global_config.RuntimeState()
        explicit_state.get_owner("current_run_state").step = 7
        assert resolve_loss_runtime_context(explicit_state).current_run_state.step == 7
    assert resolve_loss_runtime_context().current_run_state.step == 42


def test_sequence_loss_live_updates_and_scoped_isolation():
    global_config.design_state.protomers = {"A": _protein_protomer("ACDE")}
    eval_result = _make_scores(["A"])
    assert sequence.sequence_residue_fraction(eval_result, "A", "A") == pytest.approx(0.25)

    # Updating mutated_sequence in place is observed on the very next call.
    global_config.design_state.protomers["A"].mutated_sequence = "AAAA"
    assert sequence.sequence_residue_fraction(eval_result, "A", "A") == pytest.approx(1.0)

    # Isolated RuntimeState via use_loss_runtime_context drives sequence loss independently.
    isolated = global_config.RuntimeState()
    isolated.get_owner("design_state").protomers = {"A": _protein_protomer("GGGG")}
    with use_loss_runtime_context(isolated):
        assert sequence.sequence_residue_fraction(eval_result, "A", "A") == pytest.approx(0.0)
        assert sequence.sequence_residue_fraction(eval_result, "A", "G") == pytest.approx(1.0)
    assert sequence.sequence_residue_fraction(eval_result, "A", "A") == pytest.approx(1.0)


def test_confidence_loss_reads_binding_site_and_runtime_values_via_base_boundary(tmp_path):
    mat = np.array(
        [
            [0.90, 0.20, 0.80],
            [0.20, 0.90, 0.40],
            [0.80, 0.40, 0.90],
        ],
        dtype=float,
    )
    eval_result = _make_scores(
        ["ABC"],
        chain_pair_metrics={"ABC": {"chain_pair_iptm": [mat]}},
    )

    global_config.input_factory.binding_site = {
        "binder": "A:1-2",
        "target": "B:1-2",
        "mode": "pocket",
    }
    # Binder chain A -> mean(M[0,1]=0.20, M[0,2]=0.80) = 0.50.
    assert confidence.binder_iptm(eval_result)["ABC"] == pytest.approx(0.50)

    # Mutating binding_site to chain B -> mean(M[1,0]=0.20, M[1,2]=0.40) = 0.30.
    global_config.input_factory.binding_site = {
        "binder": "B:1-2",
        "target": "A:1-2",
        "mode": "pocket",
    }
    assert confidence.binder_iptm(eval_result)["ABC"] == pytest.approx(0.30)

    # Isolated context with binder chain C -> mean(M[2,0]=0.80, M[2,1]=0.40) = 0.60.
    isolated = global_config.RuntimeState()
    isolated.get_owner("input_factory").binding_site = {
        "binder": "C:1-2",
        "target": "A:1-2",
        "mode": "pocket",
    }
    isolated.get_owner("runtime_resources").raw_model_results_dir = tmp_path / "raw"
    isolated.get_owner("current_run_state").step = 11
    with use_loss_runtime_context(isolated):
        assert confidence.binder_iptm(eval_result)["ABC"] == pytest.approx(0.60)
        assert confidence._maybe_get_runtime_value("raw_model_results_dir") == tmp_path / "raw"
        assert confidence._maybe_get_runtime_value("step") == 11


def test_interaction_loss_resolves_protomers_via_base_boundary():
    mat = np.array(
        [
            [0.90, 0.75],
            [0.75, 0.90],
        ],
        dtype=float,
    )
    eval_result = _make_scores(
        ["AL"],
        chain_pair_metrics={"AL": {"chain_pair_iptm": [mat]}},
    )
    global_config.design_state.protomers = {
        "A": _protein_protomer("ACDE"),
        "L": _ligand_protomer(),
    }
    ligands, _ = interaction._resolve_ligand_chains("AL")
    assert ligands == [("L", "B")]
    assert interaction._protein_chains_for_oligo("AL") == ["A"]
    assert interaction.ligand_protein_iptm(eval_result)["AL"] == pytest.approx(0.75)

    # Scoped context with flipped protomer types resolves cleanly without touching global_config.
    isolated = global_config.RuntimeState()
    isolated.get_owner("design_state").protomers = {
        "A": _ligand_protomer(),
        "L": _protein_protomer("ACDE"),
    }
    with use_loss_runtime_context(isolated):
        ligands_iso, _ = interaction._resolve_ligand_chains("AL")
        assert ligands_iso == [("A", "A")]
        assert interaction._protein_chains_for_oligo("AL") == ["B"]


def test_cyclic_closure_resolves_cyclization_and_protomers_via_base_boundary(tmp_path):
    pdb = "\n".join(
        [
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ALA A   3       1.500   0.000   0.000  1.00 20.00           C",
            "TER",
            "END",
            "",
        ]
    )
    pdb_path = tmp_path / "cyclic.pdb"
    pdb_path.write_text(pdb, encoding="utf-8")
    eval_result = _make_scores(["A"], structures={"A": pdb_path})

    global_config.design_state.protomers = {"A": _protein_protomer("AAA")}
    global_config.input_factory.cyclization = {
        "bonds": [
            {
                "a": {"proto": "A", "pos": 1, "atom": "N"},
                "b": {"proto": "A", "pos": 3, "atom": "C"},
                "target_distance": 1.33,
            }
        ]
    }
    # Observed distance = 1.50 A, target = 1.33 A -> excess = 0.17 A.
    assert cyclic_closure.cyclic_closure_max_excess(eval_result)["A"] == pytest.approx(0.17, abs=1e-4)
    assert cyclic_closure.cyclic_all_bonds_closed(eval_result, margin=0.20)["A"] == pytest.approx(1.0)

    # Scoped context with tighter target_distance (1.00 A) yields excess = 0.50 A.
    isolated = global_config.RuntimeState()
    isolated.get_owner("design_state").protomers = {"A": _protein_protomer("AAA")}
    isolated.get_owner("input_factory").cyclization = {
        "bonds": [
            {
                "a": {"proto": "A", "pos": 1, "atom": "N"},
                "b": {"proto": "A", "pos": 3, "atom": "C"},
                "target_distance": 1.00,
            }
        ]
    }
    with use_loss_runtime_context(isolated):
        assert cyclic_closure.cyclic_closure_max_excess(eval_result)["A"] == pytest.approx(0.50, abs=1e-4)
        assert cyclic_closure.cyclic_all_bonds_closed(eval_result, margin=0.20)["A"] == pytest.approx(0.0)


def test_pair_pae_resolves_protomers_through_base_boundary_when_not_explicit(monkeypatch):
    seen: list[dict] = []

    def _capture(eval_result, kind, options, *, protomers, alias):
        seen.append(dict(protomers))
        return {"AB": 1.25}

    monkeypatch.setattr(pair_pae, "_selected_pair_pae", _capture)
    eval_result = _make_scores(["AB"])

    global_config.design_state.protomers = {"A": _protein_protomer("AAA")}
    assert pair_pae.interchain_pae(
        eval_result, left="chain A", right="chain B", direction="both", reduction="mean"
    ) == {"AB": 1.25}
    assert list(seen[-1]) == ["A"]

    isolated = global_config.RuntimeState()
    isolated.get_owner("design_state").protomers = {"B": _protein_protomer("GGG")}
    with use_loss_runtime_context(isolated):
        assert pair_pae.contact_pae(
            eval_result, left="chain A", right="chain B", direction="both", reduction="mean"
        ) == {"AB": 1.25}
    assert list(seen[-1]) == ["B"]


def test_repeat_symmetry_predocker_channel_hole_structure_rna_and_binding_site(tmp_path):
    # repeat_symmetry: resolves runtime_resources.ananas_path dynamically.
    fake_ananas_a = tmp_path / "ananas_a"
    fake_ananas_b = tmp_path / "ananas_b"
    fake_ananas_a.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_ananas_b.write_text("#!/bin/sh\n", encoding="utf-8")
    global_config.runtime_resources.ananas_path = str(fake_ananas_a)
    assert repeat_symmetry._resolve_ananas_path() == str(fake_ananas_a.resolve())
    isolated = global_config.RuntimeState()
    isolated.get_owner("runtime_resources").ananas_path = str(fake_ananas_b)
    with use_loss_runtime_context(isolated):
        assert repeat_symmetry._resolve_ananas_path() == str(fake_ananas_b.resolve())

    # predocker: resolves out_dir and live step transitions.
    out_dir = tmp_path / "run_out"
    (out_dir / "predocker").mkdir(parents=True)
    (out_dir / "predocker" / "autodock_penalty_step_002_AB.json").write_text(
        json.dumps({"penalty_active": True}), encoding="utf-8"
    )
    global_config.runtime_resources.out_dir = out_dir
    global_config.current_run_state.step = 1
    eval_ab = _make_scores(["AB"])
    assert predocker.autodock_penalty(eval_ab, penalty_value=50.0)["AB"] == pytest.approx(0.0)
    global_config.current_run_state.step = 2
    assert predocker.autodock_penalty(eval_ab, penalty_value=50.0)["AB"] == pytest.approx(50.0)

    # channel_hole: resolves hole_path, hole_radius_file, raw_model_results_dir, and step.
    isolated_hole = global_config.RuntimeState()
    isolated_hole.get_owner("runtime_resources").hole_path = str(tmp_path / "hole_bin")
    isolated_hole.get_owner("runtime_resources").hole_radius_file = str(tmp_path / "simple.rad")
    isolated_hole.get_owner("runtime_resources").out_dir = tmp_path / "hole_out"
    isolated_hole.get_owner("current_run_state").step = 5
    with use_loss_runtime_context(isolated_hole):
        assert channel_hole._resolve_hole_executable(None) == str((tmp_path / "hole_bin").absolute())
        assert channel_hole._resolve_hole_radius_file(None) == str(tmp_path / "simple.rad")
        assert channel_hole._channel_hole_output_dir("AB") == (
            (tmp_path / "hole_out" / "raw_model_results" / "channel_hole" / "step_005_AB").resolve()
        )

    # structure: resolves protomer lengths and named_files via base boundary.
    tpl = tmp_path / "tpl.pdb"
    tpl.write_text("END\n", encoding="utf-8")
    isolated_struct = global_config.RuntimeState()
    isolated_struct.get_owner("design_state").protomers = {
        "A": _protein_protomer("AAAA"),
        "B": _protein_protomer("GG"),
    }
    isolated_struct.get_owner("initializer_state").named_files = {
        "ref_tpl": SimpleNamespace(file_path=str(tpl)),
    }
    with use_loss_runtime_context(isolated_struct):
        assert structure._protomer_sse_fraction_from_dssp_list(
            ["H", "H", "C", "C", "E", "E"], "AB", "A", "H"
        ) == pytest.approx(0.5)
        assert structure._resolve_tmscore_templates(None, "ref_tpl") == [str(tpl)]

    # rna_secondary: resolves RNA protomer sequences dynamically.
    isolated_rna = global_config.RuntimeState()
    isolated_rna.get_owner("design_state").protomers = {"R": _rna_protomer("GCGC")}
    with use_loss_runtime_context(isolated_rna):
        targets = rna_secondary._resolve_targets({"t1": {"strands": ["R"], "structure": "...."}})
        assert targets[0].strands == ("GCGC",)
        isolated_rna.get_owner("design_state").protomers["R"].mutated_sequence = "AUGC"
        targets2 = rna_secondary._resolve_targets({"t1": {"strands": ["R"], "structure": "...."}})
        assert targets2[0].strands == ("AUGC",)

    # binding_site: reads static and dynamic binding_site configs dynamically via base boundary.
    bs_pdb = tmp_path / "bs.pdb"
    bs_pdb.write_text(
        "\n".join(
            [
                "ATOM      1  CA  ALA A   1       5.000   0.000   0.000  1.00 20.00           C",
                "ATOM      2  CA  THR B  10       0.000   0.000   0.000  1.00 20.00           C",
                "TER",
                "END",
                "",
            ]
        ),
        encoding="utf-8",
    )
    bs_scores = _make_scores(["AB"], structures={"AB": bs_pdb})
    isolated_bs = global_config.RuntimeState()
    isolated_bs.get_owner("input_factory").binding_site = {
        "binder": "A:1",
        "target": "B:10",
        "mode": "pocket",
        "max_distance": 10.0,
    }
    isolated_bs.get_owner("current_run_state").dynamic_binding_site = None
    with use_loss_runtime_context(isolated_bs):
        assert binding_site.binding_site_allowed_min_dist(bs_scores, use_ca=True)["AB"] == pytest.approx(5.0)
        assert binding_site.dynamic_binding_site_allowed_min_dist(bs_scores, use_ca=True) == {}
        assert binding_site.dynamic_binding_site_allowed_min_dist(
            bs_scores, use_ca=True, missing_value=999.0
        )["AB"] == pytest.approx(999.0)
        isolated_bs.get_owner("current_run_state").dynamic_binding_site = {
            "AB": {"binder": "A:1", "target": "B:10", "mode": "both", "max_distance": 10.0}
        }
        assert binding_site.dynamic_binding_site_allowed_min_dist(bs_scores, use_ca=True)["AB"] == pytest.approx(5.0)


def test_loss_engine_binds_explicit_runtime_context_for_leaf_losses():
    """LossEngine._extract_scores_from_specs routes leaf losses through its own runtime_context."""
    global_config.design_state.protomers = {"A": _protein_protomer("GGGG")}

    isolated_state = global_config.RuntimeState()
    isolated_state.get_owner("design_state").protomers = {"A": _protein_protomer("AAAA")}
    isolated_ctx = global_config.build_runtime_context(isolated_state)

    engine = LossEngine(
        {
            "loss_terms": {
                "ala_frac": {
                    "_type": "sequence_residue_fraction",
                    "included_protomers": "A",
                    "residues": "A",
                }
            }
        },
        runtime_context=isolated_ctx,
        validate_config=False,
    )
    engine.setup(
        "ala_frac",
        early_stopping=None,
        acceptance_threshold=None,
        validate_config=True,
    )

    _per_oligo, per_term = engine._extract_scores_from_specs(
        _make_scores(["A"]), engine.loss_specs
    )
    assert per_term["ala_frac"] == pytest.approx(1.0)

    # Live mutation on isolated_state is reflected on the next extraction without leaking to global_config.
    isolated_state.get_owner("design_state").protomers["A"].mutated_sequence = "AAGG"
    _per_oligo2, per_term2 = engine._extract_scores_from_specs(
        _make_scores(["A"]), engine.loss_specs
    )
    assert per_term2["ala_frac"] == pytest.approx(0.5)
    assert sequence.sequence_residue_fraction(_make_scores(["A"]), "A", "A") == pytest.approx(0.0)
