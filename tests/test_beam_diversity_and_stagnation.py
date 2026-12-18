"""Behavior of shared Beam selection, stagnation and terminal RNA reporting."""
from __future__ import annotations

from dataclasses import replace
import json

import pytest

from astrolabe.design.branch_checkpoint import BranchCheckpointStore
from astrolabe.design.branch_types import (
    BranchEvent, BranchJob, BranchMember, BranchProposal, BranchTerminal,
    BranchingState, branch_codec,
)
from astrolabe.design.branching import BranchingPolicy
from astrolabe.design.coordinator import drive
from astrolabe.design.repeats import RepeatRun
from astrolabe.design.store import DataStore, JSONCodec
from astrolabe.design.beam.rna_beam import run_configured_refinement
from test_4o9_rna_provenance_and_batch import rna_cpu


def _policy(**overrides):
    return BranchingPolicy(**{
        "width": 2, "proposals_per_parent": 1, "max_evaluations": 32,
        "proposal_cap": 32, "max_generations": 1, "seed": 7,
        "evaluation_seed": 13, "proposal_batch_size": 8,
        "evaluation_width": 8, **overrides,
    })


def _run(rows, *, reverse=False, ineligible=(), data=None, **overrides):
    """Deliver scripted sequence/score observations through actual admitted jobs."""
    policy = _policy(**overrides)
    if data is None:
        data = DataStore()
    codec = JSONCodec()
    scores = dict(rows)
    jobs, generations = [], []

    class Trial:
        def perform(self, request):
            if not request.jobs:
                generations.append(request.state)
            terminals = []
            for job in request.jobs:
                jobs.append(job)
                sequence = rows[job.id][0] if job.proposal is None else job.proposal.key
                value = data.put({"sequence": sequence}, codec)
                if job.phase == "propose":
                    observation = BranchProposal(job.id, job.parent.id, sequence, value)
                else:
                    observation = BranchMember(
                        job.id, sequence, value, scores[sequence],
                        eligible=sequence not in ineligible,
                        parent_id=job.parent.id if job.parent else None,
                        generation=job.generation,
                    )
                terminals.append(BranchTerminal(job, "completed", observation))
            if reverse:
                terminals.reverse()
            return BranchEvent(tuple(terminals))

    root = BranchJob("evaluate", 0, 0, policy.evaluation_seed)
    final = drive(policy, Trial(), policy.start(root))
    assert final == generations[-1] and final.finished
    return generations, jobs


def _ids(members):
    return tuple(member.id for member in members)


@pytest.mark.parametrize("rule,width,expected", [
    ("score", 3, (0, 1, 2)),
    ("min_hamming_niching", 3, (0, 2, 4)),
    ("min_hamming_niching", 5, (0, 2, 4, 5, 1)),
    ("cluster_top1", 3, (0, 4, 5)),
    ("cluster_top1", 4, (0, 4, 5, 1)),
])
def test_diversity_selection_and_score_backfill(rule, width, expected):
    # AAAA and CCAA are exactly 2 apart. CAAA bridges them with two
    # distance-1 edges, so single linkage puts all three in one cluster.
    # GGAA is exactly 2 away from AAAA, CCAA and GGGG; it stays separate.
    rows = [("AAAA", 10.), ("CAAA", 10.), ("CCAA", 9.),
            ("ACAA", 8.), ("GGGG", 7.), ("GGAA", 6.)]
    options = dict(width=width, proposals_per_parent=5, selection_rule=rule,
                   min_beam_hamming=0 if rule == "score" else 2)
    forward, _ = _run(rows, **options)
    backward, _ = _run(rows, reverse=True, **options)
    assert _ids(forward[-1].frontier) == expected
    assert forward[-1].frontier == backward[-1].frontier
    assert forward[-1].stop_reason == "generation_limit"


@pytest.mark.parametrize("missing", [{}, None], ids=["chemical", "none"])
def test_score_reports_unavailable_hamming(missing):
    states, _ = _run(
        [("AA", 3.), ("AC", 2.), ("ligand", 1.)], width=3, proposals_per_parent=2,
        member_sequences=lambda member: missing if member.id == 2 else {"A": member.key},
        member_sequences_identity="mixed-frontier",
    )
    row = states[-1].generations[-1]
    assert row.frontier_ids == (0, 1, 2)
    assert row.frontier_pairwise_hamming_mean is None
    assert row.frontier_pairwise_hamming_min is None


@pytest.mark.parametrize("missing", [{}, None], ids=["chemical", "none"])
@pytest.mark.parametrize("rule", ["min_hamming_niching", "cluster_top1"])
def test_diversity_rejects_unavailable_sequence(missing, rule):
    with pytest.raises(ValueError, match="sequence"):
        _run(
            [("AA", 2.), ("ligand", 1.)], selection_rule=rule, min_beam_hamming=1,
            member_sequences=lambda member: missing if member.id else {"A": member.key},
            member_sequences_identity="mixed-candidates",
        )


def test_rescue_rejects_unavailable_ancestor_sequence():
    with pytest.raises(ValueError, match="sequence"):
        _run(
            [("ligand", 1.), ("AA", 3.), ("AC", 2.), ("CC", 1.)],
            width=1, max_generations=3,
            stagnation_ancestor_rescue=True,
            member_sequences=lambda member: {"A": member.key} if member.id else {},
            member_sequences_identity="chemical-ancestor",
        )


def test_chain_boundaries_and_unpaired_suffixes_do_not_shift_other_chains():
    states, _ = _run([("A:GGGG", 3.), ("AA:GGGG", 2.), ("A:GG", 1.)],
                     proposals_per_parent=2, min_beam_hamming=2,
                     selection_rule="min_hamming_niching")
    assert _ids(states[-1].frontier) == (0, 2)
    assert states[-1].generations[-1].frontier_pairwise_hamming_min == 2


def test_elitist_archive_keeps_displaced_best():
    def newest_first(members, width):
        return tuple(sorted(members, key=lambda member: -member.id)[:width])

    states, _ = _run(
        [("AAAA", 10.), ("CAAA", 8.), ("GGGG", 9.)],
        width=1, proposals_per_parent=2, selection=newest_first,
        selection_identity="test-newest-first", elitist_archive_size=2,
    )
    final = states[-1]
    assert _ids(final.frontier) == (2,)
    assert _ids(final.elitist_archive) == (0, 2)
    assert final.best_score == 10.


@pytest.mark.parametrize("ids", [(0, 0), (2, 0), (1, 0), (0, 1, 2)],
                         ids=["duplicate", "score-order", "tie-order", "oversized"])
def test_rejects_corrupt_restored_elitist_archive(ids):
    options = dict(width=3, proposals_per_parent=2, elitist_archive_size=2)
    states, _ = _run([("AA", 3.), ("AC", 3.), ("CC", 1.)], **options)
    final = states[-1]
    corrupt = replace(final, elitist_archive=tuple(final.records[i] for i in ids))
    codec = branch_codec(BranchingState)
    restored = codec.decode(codec.encode(corrupt))
    with pytest.raises(ValueError, match="archive"):
        _policy(**options).selected(restored)


def test_evaluation_budget_takes_priority_over_stagnation():
    states, _ = _run([("AA", 2.), ("AC", 1.)], max_generations=3,
                     max_evaluations=2, max_stagnant_generations=1)
    final = states[-1]
    assert final.stagnant_generations == 1
    assert final.stop_reason == final.generations[-1].stop_reason == "evaluation_budget"


def test_stagnation_delta_annealing_reset_and_early_stop(tmp_path):
    data = DataStore(tmp_path)
    states, jobs = _run(
        [("AAAA", 1.), ("CAAA", 1.25), ("CCAA", 2.),
         ("CCCA", 2.25), ("CCCC", 2.375)],
        width=1, max_generations=10, max_stagnant_generations=2,
        stagnation_min_delta=0.5, stagnation_anneal_after=1,
        elitist_archive_size=2, data=data,
    )
    assert [state.stagnant_generations for state in states] == [0, 1, 0, 1, 2]
    assert [state.proposal_step_hint for state in states[:4]] == [None, 1, None, 1]
    assert states[0].best_score == 1.
    assert states[2].best_score == 2.
    assert states[-1].stop_reason == "stagnant_generations_exhausted"
    assert [job.id for job in jobs if job.phase == "evaluate"] == list(range(5))
    assert [job.id for job in jobs if job.phase == "propose"] == list(range(1, 5))

    annealed = states[1]
    assert _ids(annealed.elitist_archive) == (1, 0)
    codec = branch_codec(BranchingState)
    assert codec.decode(codec.encode(annealed)) == annealed
    store = BranchCheckpointStore(data)
    references = [store.put(state, codec) for state in states]
    legacy = store.put(BranchingState(next_evaluation=1), codec)
    data.persist((*references, legacy))
    restored = BranchCheckpointStore(DataStore(tmp_path))
    assert restored.get(references[1], codec) == annealed
    assert restored.get(references[-1], codec) == states[-1]
    assert restored.get(legacy, codec).stagnant_generations == 0


def test_width_one_rescue_does_not_lose_best_or_charge_it_again():
    states, jobs = _run([("AA", 2.), ("CC", 4.), ("CG", 1.), ("AG", 3.)],
                        width=1, max_generations=3, min_beam_hamming=2,
                        selection_rule="min_hamming_niching", elitist_archive_size=1,
                        stagnation_ancestor_rescue=True)
    assert _ids(states[2].frontier) == (0,)
    assert _ids(states[-1].frontier) == (3,)
    assert _ids(states[-1].elitist_archive) == (1,)
    assert states[-1].best_score == 4.
    assert [job.id for job in jobs if job.phase == "evaluate"] == [0, 1, 2, 3]


def test_ancestor_rescue_reuses_diverse_eligible_member_without_extra_calls():
    rows = [("AAAA", 9.), ("CCAA", 10.), ("GGGG", 8.),
            ("CCCA", 9.5), ("UUUU", 9.75)]
    rows += [(sequence, 1.) for sequence in (
        "ACCC", "GGGA", "UAAA", "UUAA", "UGGA", "UUUG", "ACGU", "AGCU",
        "AAAU", "AAUC", "AUUC", "AUUG", "AUGG", "AGGG", "AGGC", "AGCC",
    )]
    options = dict(width=2, proposals_per_parent=4, max_generations=10,
                   selection_rule="min_hamming_niching", min_beam_hamming=2,
                   max_stagnant_generations=2, stagnation_anneal_after=1,
                   elitist_archive_size=2,
                   ineligible=("UUUU",))
    control, control_jobs = _run(rows, **options)
    rescued, rescued_jobs = _run(rows, stagnation_ancestor_rescue=True, **options)

    # All three rejected alternatives are historical by generation 2.
    # CCCA is closer to CCAA than permitted and UUUU is ineligible.
    assert set(_ids(rescued[1].frontier)) == {0, 1}
    assert set(_ids(control[2].frontier)) == {0, 1}
    assert set(_ids(rescued[2].frontier)) == {1, 2}
    assert rescued[2].stagnant_generations == 1
    assert rescued[2].best_score == rescued[1].best_score == 10.
    assert _ids(rescued[2].elitist_archive) == (1, 4)
    assert not rescued[2].elitist_archive[1].eligible
    assert rescued[2].proposal_step_hint == 1
    assert rescued[2].generations[-1].rescued_member_id == 2
    assert rescued[2].generations[-1].rescue_reason == "ancestor_rescued"
    assert {job.parent.id for job in rescued_jobs
            if job.phase == "propose" and job.generation == 3} == {1, 2}
    assert set(_ids(rescued[-1].frontier)) == {1, 2}
    assert rescued[-1].stagnant_generations == 2
    assert rescued[-1].stop_reason == "stagnant_generations_exhausted"
    assert [(job.phase, job.id) for job in rescued_jobs] == [
        (job.phase, job.id) for job in control_jobs
    ]
    assert len(rescued[-1].records) == len(rows)


@pytest.mark.parametrize("override", [
    {"selection_rule": "unknown"}, {"min_beam_hamming": -1},
    {"elitist_archive_size": -1}, {"max_stagnant_generations": -1},
    {"stagnation_min_delta": -0.1}, {"stagnation_anneal_after": -1},
])
def test_invalid_beam_controls(override):
    with pytest.raises(ValueError):
        _policy(**override)


def test_generic_beam_compares_candidate_tokens_not_assignment_digests(tmp_path, monkeypatch):
    from astrolabe.core import global_config
    from astrolabe.design.configured_refinement import run_configured_refinement as run_generic
    from test_phase2_refinement_retention import _base_config, _install_deterministic_components

    cfg = _base_config(tmp_path, max_evaluations=5, proposals_per_parent=1)
    cfg.search.selection_rule = "cluster_top1"
    cfg.search.min_beam_hamming = 2
    cfg.search.max_stagnant_generations = 1
    cfg.search.stagnation_min_delta = 100.
    calls, _ = _install_deterministic_components(monkeypatch)
    global_config.reset()
    try:
        summary = run_generic(cfg, RepeatRun(index=0, total=1, seed=71, output=tmp_path / "run"))
    finally:
        global_config.reset()
    assert len(calls) == 2
    assert summary["search"]["selection_rule"] == "cluster_top1"
    assert summary["search"]["stop_reason"] == "stagnant_generations_exhausted"
    assert summary["generations"][-1]["frontier_pairwise_hamming_mean"] == 1
    assert len(summary["elitist_archive"]) == 2


def test_protein_beam_export_preserves_committed_niches_and_archive(tmp_path):
    from types import SimpleNamespace
    from astrolabe.design.beam.protein_beam import METRICS, export_results, protein_beam_report
    from astrolabe.design.beam.protein_beam_recovery import _verify_exports

    states, _ = _run([("AA", 3.), ("AC", 2.), ("CC", 1.)], proposals_per_parent=2,
                     selection_rule="min_hamming_niching", min_beam_hamming=2)
    final = states[-1]
    records = [dict(id=item.id, sequence=item.key, score=item.score, status="done",
                    generation=item.generation, parent_id=item.parent_id, structure_path="sample.cif",
                    metrics={name: .5 for name in METRICS}) for item in final.records]
    state = dict(config_hash="cpu", status="complete", budget_complete=False, wall_s=1.,
                 records=records, beam=[records[0], records[2]], pending=[], **protein_beam_report(final))
    settings = {"selection": "weighted"}
    export_results(state, tmp_path, settings, "raw_sum")
    _verify_exports(SimpleNamespace(protein_beam=settings), tmp_path, state)
    saved = json.loads((tmp_path / "final_beam.json").read_text())
    assert [item["sequence"] for item in saved["beam"]] == ["AA", "CC"]
    assert [item["sequence"] for item in saved["elitist_archive"]] == ["AA", "AC"]


def test_rna_stagnation_writes_complete_final_beam(rna_cpu):
    cfg, output, observed = rna_cpu
    cfg.search.width = 4
    cfg.search.max_evaluations = 12
    cfg.search.selection_rule = "min_hamming_niching"
    cfg.search.min_beam_hamming = 2
    cfg.search.elitist_archive_size = 2
    cfg.search.max_stagnant_generations = 1
    cfg.search.stagnation_min_delta = 1.
    result = run_configured_refinement(
        cfg, RepeatRun(index=0, total=1, seed=71, output=output),
    )
    report = json.loads((output / "03_final_beam.json").read_text())
    assert observed["evaluations"] == [0, 1, 2, 3]
    assert observed["proposals"] == [3]
    assert report["evaluations"] == result["evaluations"] == 4
    assert report["proposals"] == 3 and not report["budget_complete"]
    assert report["stop_reason"] == "stagnant_generations_exhausted"
    assert {member["evaluation_id"] for member in report["beam"]} == {0, 1, 2, 3}

    root, last = report["generations"]
    assert (root["generation"], last["generation"]) == (0, 1)
    assert (root["stagnant_generations"], last["stagnant_generations"]) == (0, 1)
    assert root["stop_reason"] is None
    assert last["stop_reason"] == report["stop_reason"]
    for generation in (root, last):
        assert {"frontier_pairwise_hamming_mean", "frontier_pairwise_hamming_min",
                "elitist_archive", "rescue_reason"} <= generation.keys()
    # The CPU mutator changes one distinct root position per proposal. The
    # three root-child distances are 1 and the three child-child distances 2.
    assert last["frontier_pairwise_hamming_mean"] == pytest.approx(1.5)
    assert last["frontier_pairwise_hamming_min"] == 1
    scores = {member["evaluation_id"]: member["score"] for member in report["beam"]}
    expected_archive = [{"evaluation_id": i, "score": scores[i]} for i in (3, 2)]
    assert root["elitist_archive"] == [{"evaluation_id": 0, "score": scores[0]}]
    assert last["elitist_archive"] == expected_archive
    archive_projection = [
        {"evaluation_id": item["evaluation_id"], "score": item["score"]}
        for item in report["elitist_archive"]
    ]
    assert archive_projection == expected_archive
    assert all(item["eligible"] for item in report["elitist_archive"])
