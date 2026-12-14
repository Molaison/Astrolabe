#!/usr/bin/env python3
"""Run bounded, real-coordinate score/Loss/stage acceptance, without inference.

This is an execution workflow on the bundled 9TP coordinates, not a unit-test
runner. The separate literal confidence example is explicitly not model data.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, Ligand, ProteinChain
from astrolabe.design.decision_context import build_decision_score_context, passes_stage_entry_acceptance_gate
from astrolabe.design.native_scores import restore_scores, scores_to_evidence, snapshot_scores
from astrolabe.design.store import DataStore, JSONCodec
from astrolabe.design.types import Assignment, Chemical, SegmentPlacement, SequenceEntity, key_for, make_candidate, make_system
from astrolabe.evaluators.contract import Axis, CoordinateLabel, EvaluationRequest, Metric
from astrolabe.evaluators.generated_structure import GeneratedStructureEvaluator
from astrolabe.evaluators.scores import ScoreObservation, ScoreOrigin, Scores
from astrolabe.losses.base import LossEngine
from astrolabe.design.stage_transition import snapshot_standard_scores


def sample_confidence_counterexamples():
    """Read literal publications through the public API, without model data."""
    from astrolabe.evaluators.contract import SampleKey

    scores = Scores(names=["A"])
    sample = SampleKey("literal", 17)
    value = np.array(0.0)
    publications = (
        ("first", "r1", sample, "partial", 0.8),
        ("first", "r2", sample, "unsupported", None),
        ("second", "r1", sample, "present", value),
        ("first", "r1", SampleKey("other", 17), "missing", None),
    )
    for producer, request, key, status, number in publications:
        scores.publish_observation("overall", ScoreObservation(
            Metric("ptm", number, "fraction", definition="literal input"), "A", "assembly",
            producer=producer, request_id=request, sample=key, producer_kind="evaluator",
            candidate_id="literal", availability=status,
        ))

    for qualifier in ({"producer": "first"}, {"request_id": "r1"}):
        try:
            scores.confidence.read("ptm", "A", sample=sample, **qualifier)
        except ValueError:
            continue
        raise RuntimeError(f"Ambiguous sample accepted with {qualifier}")

    receipt = {}
    failures = []

    def check(label, result, expected):
        try:
            records = result.require()
        except ValueError:
            accepted = False
        else:
            if not records or records != result.observations:
                raise RuntimeError(f"{label}: require() changed the observations")
            accepted = True
        receipt[label] = f"{result.status}, accepted={accepted}"
        if result.status != expected or accepted != (expected == "present"):
            failures.append(f"{label}: {receipt[label]}")

    for producer, request, key, status, number in publications:
        address = dict(producer=producer, request_id=request, sample=key)
        stored = scores.lookup("ptm", subject="A", **address)
        result = scores.confidence.read("ptm", "A", **address)
        if stored.status != status or stored.metric.values != number or result.observations != (stored,):
            raise RuntimeError(f"Wrong sample publication for {address}")
        check(status, result, status)

    value[...] = np.nan
    check("nonfinite", scores.confidence.read("ptm", "A", sample=sample, producer="second"), "partial")
    for values, expected in (([0.8, 0.0], "present"), ([0.8, None], "partial"), ([None, None], "missing")):
        scores.overall.publish("ptm", "A", values, unit="fraction")
        check(f"series-{expected}", scores.confidence.read("ptm", "A"), expected)
    if failures:
        raise RuntimeError("; ".join(failures))
    return receipt


def mixed_scope_counterexamples():
    """Read literal chain summaries and mixed-scope publications through Loss."""
    from astrolabe.losses.confidence import pae_min, plddt, scaled_pae_min

    receipt = {}
    failures = []

    def observe(label, inputs, loss, expected, *selectors):
        try:
            values = loss(Scores.merge(inputs), *selectors)
        except ValueError as error:
            failures.append(f"{label}: {error}")
            return
        if values != expected:
            failures.append(f"{label}: expected {expected}, got {values}")
        receipt[label] = values

    matrix = np.array([[0., 2., 14.], [4., 0., 5.], [12., 7., 0.]])

    def pairs(name):
        block = matrix[:len(name), :len(name)]
        return Scores([name], chain_pair_scores={name: {"chain_pair_pae_min": [block]}})

    ab, abc = pairs("AB"), pairs("ABC")
    observe("AB", [ab], scaled_pae_min, {"AB": 0.8}, "A", "others")
    observe("ABC", [abc], scaled_pae_min, {"ABC": 0.4}, "A", "others")
    observe("raw_group", [abc], pae_min, {"ABC": 7.0}, "A", "others")
    observe("copies", [pairs("AAB")], scaled_pae_min, {"AAB": 0.5}, "protomer:A", "C")
    for order in ([ab, abc], [abc, ab]):
        label = "+".join(item.names[0] for item in order)
        observe(label, order, scaled_pae_min, {"AB": 0.8, "ABC": 0.4}, "A", "others")
    try:
        scaled_pae_min(Scores.merge([abc, ab]), "A", "C")
    except ValueError as error:
        receipt["missing_chain"] = str(error)
    else:
        raise RuntimeError("AB accepted an explicitly required chain C")

    percent = Scores(["A"])
    percent.per_residue.publish("plddt", "A", [np.full(2, 80.)], unit="percent", axes=(Axis("unmapped_position"),))
    summary = Scores(["B"])
    summary.overall.publish("plddt", "B", [0.6], unit="fraction")
    legacy = Scores(["B"], plddt={"B": [0.6]})
    vector = Scores(["B"], plddt={"B": [np.full(2, 0.6)]})
    overall = Scores(["A"])
    overall.overall.publish("plddt", "A", [80.], unit="percent")
    for label, a, b in (("canonical", percent, summary), ("legacy_summary", percent, legacy),
                        ("legacy_vector", overall, vector)):
        observe(label + "_AB", [a, b], plddt, {"A": 0.8, "B": 0.6})
        observe(label + "_BA", [b, a], plddt, {"A": 0.8, "B": 0.6})
    for label, order in (("conflict_AB", [percent, vector]), ("conflict_BA", [vector, percent])):
        try:
            Scores.merge(order)
        except ValueError as error:
            receipt[label] = str(error)
        else:
            raise RuntimeError(f"{label}: accepted conflicting per-residue pLDDT units")

    if failures:
        raise RuntimeError("; ".join(failures))
    return receipt


def review_counterexamples(output, archive, source, ca_positions, positions):
    """Execute the reviewer's literal API inputs through real score consumers.

    These values are declared counterexamples, never native inference metrics.
    The archive is an existing completed slot and is read without re-dispatch.
    """
    from astrolabe.evaluators.evidence import attach_evaluation_records, observe_evaluation_inputs, resolve_evaluation_scalar
    from astrolabe.evaluators.score_snapshot import build_standard_score_snapshot
    from astrolabe.evaluators.evaluation_metric_reference import parse_score_expression
    from astrolabe.losses.confidence import (
        _resolve_residue_level_pae_matrices, pae, pae_min, pde, plddt, target_hotspot_plddt,
    )
    from astrolabe.losses.design_screening import plddt_mean, plddt_mean_norm
    from astrolabe.posthoc.refold_samples import read_refold_sample_scores
    from astrolabe.selectors.selection import SelectionContext
    from astrolabe.losses.sample_confidence import measure_sample_confidence
    from astrolabe.evaluators.contract import SampleKey, SamplePrediction, StatePrediction

    forward = Axis("residue", (CoordinateLabel("A", 1), CoordinateLabel("A", 2)))
    reverse = Axis("residue", forward.labels[::-1])
    context = SelectionContext.from_sequences({"A": "AA"})
    selector = {"expression": 'positions("1", chain="A")', "identity": "chain"}
    receipt = {"kind": "literal API counterexamples; not model predictions"}

    def require_equal(label, actual, expected):
        if not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise RuntimeError(f"{label}: expected {expected}, observed {actual}")
        return actual

    axis_scores = Scores(names=["A"])
    axis_scores.per_residue.publish("plddt", "A", [np.array([0.9, 0.1])], unit="fraction", axes=(reverse,))
    receipt["canonical_only_A1"] = require_equal("canonical-only A1", plddt(
        axis_scores, selector=selector, selector_context=context,
    )["A"], 0.1)
    axis_scores.residue_order = {"A": (("A", 1), ("A", 2))}
    receipt["canonical_over_legacy_A1"] = require_equal("canonical over legacy", plddt(
        axis_scores, selector=selector, selector_context=context,
    )["A"], 0.1)
    receipt["hotspot_A1"] = require_equal("hotspot axis", target_hotspot_plddt(axis_scores, "A:1")["A"], 0.1)

    merged_receipts = {}
    for metric, consumer, detailed_scope, detailed_value in (
        ("plddt", plddt, "per_residue", np.array([0.9, 0.9])),
        ("pae", pae, "residue_pair", np.full((2, 2), 0.9)),
        ("pde", pde, "residue_pair", np.full((2, 2), 0.9)),
    ):
        kwargs = {} if metric == "plddt" else {"normalize_factor": 1}
        older = Scores(names=["A"], producer="older-array", **{metric: {"A": [detailed_value]}})
        newer = Scores(names=["A"], producer="newer-summary", **{metric: {"A": [0.1]}})
        native_metric = Metric(metric, detailed_value, "fraction" if metric == "plddt" else "angstrom",
                               (forward,) if metric == "plddt" else (forward, reverse))
        key = SampleKey("literal-review", 17)
        older.bind_predictions((StatePrediction("A", (SamplePrediction(key, source, (native_metric,)),), key),),
                               producer="older-array", request_id="literal-old-request")
        merged = Scores.merge([older, newer])
        retained = merged.confidence.read(metric, "A", sample=key, producer="older-array", request_id="literal-old-request").require()
        if len(retained) != 1 or retained[0].metric.axes != native_metric.axes:
            raise RuntimeError(f"{metric}: evaluation replacement changed explicit native identity/axes")
        require_equal(f"{metric} retained native values", retained[0].metric.values, detailed_value)
        value = require_equal(f"{metric} array then scalar", consumer(merged, **kwargs)["A"], 0.1)
        if merged.scopes[detailed_scope].values(metric, "A") is not None:
            raise RuntimeError(f"{metric}: stale detailed publication survived")
        reverse_merge = Scores.merge([newer, older])
        require_equal(f"{metric} scalar then array", consumer(reverse_merge, **kwargs)["A"], 0.9)
        blocked = Scores(names=["A"], availability={(metric, "A"): "unsupported"})
        if Scores.merge([older, blocked]).confidence.read(metric, "A").status != "unsupported":
            raise RuntimeError(f"{metric}: unsupported publication revived old values")
        restored_data = DataStore(output / (metric + "-store"))
        blob = snapshot_scores(merged, restored_data)
        restored_data.persist((blob,))
        restored = restore_scores(blob, DataStore(restored_data.root), output / (metric + "-restored"))
        filtered = restored.clone().filter_by_oligomer(["A"])
        require_equal(f"{metric} cold/clone/filter", consumer(filtered, **kwargs)["A"], 0.1)
        merged_receipts[metric] = {"array_then_scalar": value, "scalar_then_array": 0.9,
                                   "effective_producer": merged.confidence.read(metric, "A").require()[0].producer,
                                   "cold_clone_filter": 0.1, "unsupported": "unsupported"}
        if metric != "plddt":
            pair = Scores(names=["A"])
            pair.residue_pair.publish(metric, "A", [np.array([[1., 2.], [3., 4.]])], unit="angstrom", axes=(forward, reverse))
            pair.residue_order = {"A": (("A", 1), ("A", 2))}
            merged_receipts[metric]["row_A1_col_A1"] = require_equal(f"{metric} independent axes", consumer(
                pair, selector=selector, selector_context=context, normalize_factor=1,
            )["A"], 2.0)
    receipt["merge_and_pair_axes"] = merged_receipts

    unit_receipts = {}
    for unit, value in (("percent", 80.0), ("fraction", 0.8)):
        scores = Scores(names=["A"])
        scores.per_residue.publish("plddt", "A", [np.full(2, value)], unit=unit, axes=(reverse,))
        scores.per_residue.protomer_metrics = {"A": {"plddt": [np.full(2, value)]}}
        scores.overall.chain_pair_metrics = {"A": {"chain_pair_plddt": [np.full((2, 2), value)]}}
        scores.overall.units["chain_pair_plddt"] = unit
        attach_evaluation_records(
            scores, observe_evaluation_inputs({"A": Input(name="A", chains=[ProteinChain(id="A", sequence="AA", ptms=[])], rng_seeds=[17])}),
            invocation_id=f"literal-{unit}", step=0, committed_stage="review", execution_stage="review",
            backend_alias="literal", evaluator_alias="review",
        )
        publication = dict(scores.evaluation_records[0].scalar_scores)
        expression = parse_score_expression("A.review.plddt")
        observed = {
            "Loss": plddt(scores)["A"], "report": build_standard_score_snapshot(scores)["plddt"],
            "invocation_scalar": publication["plddt"],
            "expression": expression.evaluate({}, {}, lambda *args: resolve_evaluation_scalar(scores.evaluation_records, *args)),
            "alias": plddt_mean(scores)["A"], "alias_norm": plddt_mean_norm(scores)["A"],
            "protomer_report": build_standard_score_snapshot(scores)["per_residue_plddt_mean"],
            "chain_report": build_standard_score_snapshot(scores)["chain_pair_plddt"],
        }
        for name, result in observed.items():
            require_equal(f"{unit} {name}", result, 0.8)
        if scores.confidence.read("plddt", "A").require()[0].metric.unit != unit:
            raise RuntimeError("The read boundary erased producer unit provenance")
        data = DataStore(output / (unit + "-store"))
        blob = snapshot_scores(scores, data)
        data.persist((blob,))
        cold = restore_scores(blob, DataStore(data.root), output / (unit + "-restored"))
        require_equal(f"{unit} cold unit", plddt(cold)["A"], 0.8)
        unit_receipts[unit] = {**observed, "raw_value": value, "raw_unit": unit, "cold_Loss": 0.8}
    receipt["units"] = unit_receipts

    # This literal crop defines one segment on A; bare coordinates carry
    # no Segment identity. Do not infer that identity for archived samples.
    from dataclasses import replace
    from astrolabe.selectors.selection import SegmentSpan
    physical = SelectionContext.from_structures({"ABC": source})
    sample_context = SelectionContext(tuple(
        replace(chain, segments=(SegmentSpan("literal-A", 1, len(chain.sequence)),))
        if chain.name == "A" else chain for chain in physical.chains
    ), physical.structures)
    native = SamplePrediction(SampleKey("literal-native-percent", 17), source, (
        Metric("plddt", np.array([90., 10.]), "percent", (reverse,)),
        Metric("pae", np.array([[1., 2.], [3., 4.]]), "angstrom", (forward, reverse)),
        Metric("pde", np.array([[11., 12.], [13., 14.]]), "angstrom", (forward, reverse)),
    ))
    receipt["native_literal_crops"] = {}
    for metric, expected in (("plddt", 0.1), ("pae", 2.0), ("pde", 12.0)):
        value, _ = measure_sample_confidence(native, metric, (selector,) * (1 if metric == "plddt" else 2), sample_context)
        receipt["native_literal_crops"][metric] = require_equal(f"native {metric} crop", value, expected)

    # A replacement through a historical property must drop old axis/unit
    # metadata; the compatibility projection is not another observation owner.
    try:
        axis_scores.plddt = {"A": [np.zeros((2, 2))]}
    except ValueError:
        if axis_scores.per_residue.axes["plddt"]["A"] != (reverse,):
            raise RuntimeError("Rejected legacy replacement corrupted the previous canonical axis")
    else:
        raise RuntimeError("Legacy replacement accepted residue-pair pLDDT")
    axis_scores.per_residue.units["plddt"] = "percent"
    axis_scores.plddt = {"A": [0.8]}
    require_equal("legacy property replacement", plddt(axis_scores)["A"], 0.8)
    if axis_scores.per_residue.axes.get("plddt") or axis_scores.overall.axes.get("plddt"):
        raise RuntimeError("Legacy replacement retained previous canonical axes")
    receipt["legacy_replacement"] = "fraction 0.8; previous axes cleared"

    # These are independent literal API examples, not values read from the
    # archived prediction. Keep the original CA-only case without padding it.
    def reversed_columns(labels):
        axis = Axis("residue", tuple(labels))
        matrix = np.arange(len(labels) ** 2, dtype=float).reshape(len(labels), -1)
        derived = Scores(names=["ABC"], complex_paths={"ABC": source})
        derived.residue_pair.publish("pae", "ABC", [matrix[:, ::-1]], unit="angstrom",
                                     axes=(axis, Axis("residue", axis.labels[::-1])))
        return derived, matrix

    incomplete, _ = reversed_columns(ca_positions)
    try:
        _resolve_residue_level_pae_matrices(incomplete, oligo_name="ABC")
    except ValueError as error:
        if "missing 1 of 173 physical labels" not in str(error) or "('C'," not in str(error):
            raise
        receipt["ca_only_axis"] = {"positions": len(ca_positions), "rejected": str(error)}
    else:
        raise RuntimeError("Accepted a CA-only axis for the entire ABC structure")

    derived, matrix = reversed_columns(positions)
    aligned = _resolve_residue_level_pae_matrices(derived, oligo_name="ABC")[0]
    require_equal("derived PAE column axis", aligned, matrix)
    receipt["derived_pae_min"] = require_equal("derived PAE minimum", pae_min(
        derived, chain_a="A", chain_b="B",
    )["ABC"], 85.0)
    receipt["derived_pae_axis"] = f"{len(positions)}x{len(positions)}; independent column reversal restored by labels"
    receipt["second_review"] = second_review_counterexamples(output, source, positions)

    if archive is not None:
        scores = read_refold_sample_scores(archive, backend="af3", step=0, oligo="ABC")
        if scores is None:
            raise RuntimeError("The completed review archive was reported unavailable")
        evidence = scores.sample_loss_evidence["ABC"]
        if evidence.request_id != "independent-refold-storage-repro":
            raise RuntimeError("Archive request identity changed")
        if scores.origins["ABC"].producer != "af3" or scores.origins["ABC"].request_id != evidence.request_id:
            raise RuntimeError("Archive producer/request provenance was dropped")
        sample_rows = []
        for sample in evidence.prediction.samples:
            if Path(sample.structure).read_bytes() != (archive / "source.cif").read_bytes():
                raise RuntimeError("Archive original coordinate bytes changed")
            sample_rows.append({"native_id": sample.key.native_id, "seed": sample.key.seed,
                                "metrics": [{"name": metric.name, "unit": metric.unit,
                                             "axes": repr(metric.axes), "values": np.asarray(metric.values).tolist()}
                                            for metric in sample.metrics]})
        receipt["retained_archive"] = {"path": str(archive), "producer": "af3", "request_id": evidence.request_id,
                                        "samples": sample_rows, "coordinate_bytes": "unchanged",
                                        "boundary": "existing 9TP coordinate archive; no native confidence metrics or inference"}
    return receipt


def second_review_counterexamples(output, source, positions):
    """Replay the second review through public consumers on declared inputs."""
    from astrolabe.evaluators.score_snapshot import build_standard_score_snapshot
    from astrolabe.evaluators.contract import SampleKey, SamplePrediction, StatePrediction
    from astrolabe.losses.confidence import (
        _resolve_residue_level_pae_matrices, ipsae, pae_min, plddt, target_hotspot_plddt,
    )
    from astrolabe.losses.interaction import compute_interface_pae

    receipt = {"kind": "literal confidence values on API inputs and real 9TP coordinates; no model inference"}

    def measured(label, actual, expected):
        if not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise RuntimeError(f"{label}: expected {expected}, observed {actual}")
        return actual

    def rejected_hotspot(scores, target):
        try:
            target_hotspot_plddt(scores, target)
        except ValueError as error:
            return str(error)
        raise RuntimeError(f"Ambiguous/stale hotspot was accepted: {target}")

    hotspot = {}
    for label, assembly_value in (("scalar", 0.5), ("unlabelled_vector", np.array([0.5]))):
        scores = Scores(names=["A"], plddt={"A": [assembly_value]}, per_proto_scores={"A": [[0.9, 0.1]]})
        hotspot[label + "_and_protomer_A2"] = measured(label, target_hotspot_plddt(scores, "A:2")["A"], 0.1)
        measured(label + " clone/filter", target_hotspot_plddt(scores.clone().filter_by_oligomer(["A"]), "A:2")["A"], 0.1)
    scores = Scores(names=["A"], plddt={"A": [np.array([0.9, 0.1])]})
    hotspot["sole_unlabelled_A2"] = measured("sole vector", target_hotspot_plddt(scores, "A:2")["A"], 0.1)
    overall = Scores(names=["A"])
    overall.overall.publish("plddt", "A", [np.array([0.9, 0.1])], unit="fraction", axes=(Axis("summary_component"),))
    hotspot["sole_overall_vector_A2"] = measured("overall vector", target_hotspot_plddt(overall, "A:2")["A"], 0.1)
    independent = Scores.merge([scores, Scores(names=["A"], ptm={"A": [0.7]})])
    hotspot["sole_vector_other_metric_merge"] = measured("unchanged vector", target_hotspot_plddt(independent, "A:2")["A"], 0.1)
    if scores.per_residue.axes.get("plddt") or overall.overall.axes["plddt"]["A"][0].labels is not None:
        raise RuntimeError("The sole-vector compatibility path fabricated canonical labels")
    hotspot["multiple_vectors_rejected"] = rejected_hotspot(Scores(
        names=["A"], plddt={"A": [np.array([0.9, 0.1]), np.array([0.8, 0.2])]},
    ), "A:2")
    hotspot["multiple_chains_rejected"] = rejected_hotspot(Scores(
        names=["AB"], plddt={"AB": [np.array([0.9, 0.1])]},
    ), "A:2")
    many_samples = Scores(names=["A"], plddt={"A": [np.array([0.9, 0.1])]})
    native = tuple(SamplePrediction(SampleKey(str(index), 17), source, ()) for index in range(2))
    many_samples.bind_predictions((StatePrediction("A", native, native[0].key),), producer="literal", request_id="many-native-samples")
    hotspot["multiple_bound_native_samples_rejected"] = rejected_hotspot(many_samples, "A:2")
    copies = Scores(names=["AA"], plddt={"AA": [0.5]}, per_proto_scores={"A": [[0.9, 0.1], [0.8, 0.2]]})
    hotspot["copy_B2"] = measured("second copy", target_hotspot_plddt(copies, "chain:B:2")["AA"], 0.2)
    hotspot["both_copies_2"] = measured("both copies", target_hotspot_plddt(copies, "protomer:A:2")["AA"], 0.15)
    old = Scores(names=["A"], plddt={"A": [0.5]}, per_proto_scores={"A": [[0.9, 0.1]]})
    hotspot["retained_old_projection_rejected"] = rejected_hotspot(Scores.merge([
        old, Scores(names=["A"], plddt={"A": [0.3]}),
    ]), "A:2")
    old.per_residue.protomer_origins["A"] = ScoreOrigin("boltz", "stale-request")
    old.bind_producer("boltz", "current-request")
    hotspot["different_request_rejected"] = rejected_hotspot(old, "A:2")
    receipt["hotspot"] = hotspot

    percent = Scores(names=["A"])
    percent.per_residue.publish("plddt", "A", [np.full(2, 80.)], unit="percent", axes=(Axis("unmapped_position"),))
    percent.per_residue.protomer_plddt = {"A": [np.full(2, 80.)]}
    percent.per_residue.protomer_metrics = {"A": {"plddt": [np.full(2, 80.)]}}
    merged = Scores.merge([percent, Scores(names=["A"], plddt={"A": [0.1]})])
    units = {}
    units["original_percent_hotspot_A2"] = measured("percent protomer hotspot", target_hotspot_plddt(percent, "A:2")["A"], 0.8)
    for label, scores in (("merged", merged), ("clone_filter", merged.clone().filter_by_oligomer(["A"]))):
        report = build_standard_score_snapshot(scores)
        units[label] = {
            "overall": measured(label + " overall", plddt(scores)["A"], 0.1),
            "protomer_mean": measured(label + " protomer mean", report["per_residue_plddt_mean"], 0.8),
            "raw_protomer": measured(label + " raw projection", scores.per_proto_scores["A"][0], [0.8, 0.8]).tolist(),
            "unit": scores.per_residue.units["plddt"],
        }
    data = DataStore(output / "retained-protomer-store")
    blob = snapshot_scores(merged, data)
    data.persist((blob,))
    cold = restore_scores(blob, DataStore(data.root), output / "retained-protomer-restored").clone().filter_by_oligomer(["A"])
    units["cold_report"] = measured("cold retained projection", build_standard_score_snapshot(cold)["per_residue_plddt_mean"], 0.8)
    replacement = percent.clone()
    replacement.plddt = {"A": [0.1]}
    units["legacy_property_report"] = measured("property retained projection", build_standard_score_snapshot(replacement)["per_residue_plddt_mean"], 0.8)
    canonical_summary = Scores(names=["A"])
    canonical_summary.overall.publish("plddt", "A", [0.1], unit="fraction")
    canonical_merge = Scores.merge([percent, canonical_summary])
    units["canonical_summary_report"] = measured("canonical summary retained projection", build_standard_score_snapshot(canonical_merge)["per_residue_plddt_mean"], 0.8)
    measured("canonical summary overall", plddt(canonical_merge)["A"], 0.1)
    measured("source projection unchanged", percent.per_proto_scores["A"][0], [80., 80.])
    receipt["retained_protomer_units"] = units

    sidecar_dir = output / "current-pae-sidecar"
    sidecar_dir.mkdir()
    structure = sidecar_dir / "step_000_ABC_model.cif"
    structure.write_bytes(source.read_bytes())
    confidence = sidecar_dir / "step_000_ABC_confidences.json"
    size = len(positions)
    shape = (size, size)
    payload = {"token_res_ids": [label.residue_index for label in positions],
               "token_chain_ids": [label.chain_id for label in positions],
               "pae": np.full(shape, 2.).tolist()}
    confidence.write_text(json.dumps(payload))
    current = Scores(names=["ABC"], pae={"ABC": [2.]}, complex_paths={"ABC": structure})
    matrices = _resolve_residue_level_pae_matrices(current, oligo_name="ABC")
    if len(matrices) != 1 or matrices[0].shape != shape:
        raise RuntimeError(f"Current matching sidecar did not supply one {shape} matrix")
    measured("current sidecar matrix", matrices[0], np.full(shape, 2.))
    sidecar = {
        "matrices": len(matrices), "shape": list(matrices[0].shape),
        "pae_min": measured("current sidecar PAE minimum", pae_min(current, chain_a="A", chain_b="B")["ABC"], 2.),
        "ipsae": measured("current sidecar ipSAE", ipsae(current, chain_a="A", chain_b="B")["ABC"], 0.7382241251517785),
        "interface_pae": measured("current sidecar interface PAE", compute_interface_pae(
            current, chain_a="A", chain_b="B",
        )["ABC"], 2.),
    }
    if len(_resolve_residue_level_pae_matrices(current.clone().filter_by_oligomer(["ABC"]), oligo_name="ABC")) != 1:
        raise RuntimeError("Clone/filter lost the current sidecar publication")
    sidecar["rejected"] = []
    mismatched = current.clone()
    mismatched.overall.origins = {"pae": {"ABC": ScoreOrigin("af3", "new-request")}}
    unknown = Scores(names=["ABC"], pae={"ABC": [2.]}, complex_paths={"ABC": structure}, origins={})
    old_artifact_boundary = current.clone()
    old_artifact_boundary.artifacts.origins = {}
    old_artifact_boundary.bind_producer("af3", "known-request")
    # Represent a pre-provenance snapshot: a known current metric request does
    # not retroactively attest the retained structure's unknown publication.
    unrelated = Scores(names=["A"], plddt={"A": [0.7]})
    if len(_resolve_residue_level_pae_matrices(Scores.merge([current, unrelated]), oligo_name="ABC")) != 1:
        raise RuntimeError("Unrelated assembly publication suppressed the current sidecar")
    for label, scores in (
        ("stale_structure_after_merge", Scores.merge([current, Scores(names=["ABC"], pae={"ABC": [2.]})])),
        ("different_request", mismatched), ("unknown_boundary", unknown),
        ("unknown_structure_publication", old_artifact_boundary),
    ):
        if _resolve_residue_level_pae_matrices(scores, oligo_name="ABC"):
            raise RuntimeError(f"Unproven PAE sidecar was accepted: {label}")
        sidecar["rejected"].append(label)
    for label, changed in (
        ("incomplete_matrix", {**payload, "pae": [[2.]]}),
        ("wrong_residue_labels", {**payload, "token_chain_ids": ["Z"] * size}),
    ):
        confidence.write_text(json.dumps(changed))
        if _resolve_residue_level_pae_matrices(current, oligo_name="ABC"):
            raise RuntimeError(f"Invalid PAE sidecar was accepted: {label}")
        sidecar["rejected"].append(label)
    confidence.write_text(json.dumps(payload))
    ordered_matrix = np.arange(size * size, dtype=float).reshape(shape)
    confidence.write_text(json.dumps({**payload, "pae": ordered_matrix.tolist()}))
    ordered = _resolve_residue_level_pae_matrices(current, oligo_name="ABC")[0]
    measured("sidecar aggregated labels to physical order", ordered, ordered_matrix)
    sidecar["physical_order_entries"] = [float(ordered[0, 1]), float(ordered[1, 0])]
    confidence.write_text(json.dumps(payload))
    # The exported alias structure must have the same bytes as the native
    # structure to which the sidecar is adjacent.
    alias_root = output / "alias-sidecar"
    alias_structure = alias_root / "structures/evaluators/af3/step_000_ABC_model.cif"
    alias_structure.parent.mkdir(parents=True)
    native_dir = alias_root / "raw_model_results/evaluators/af3/alphafold3/step_000_ABC"
    native_dir.mkdir(parents=True)
    native_structure = native_dir / "step_000_ABC_model.cif"
    native_structure.write_bytes(source.read_bytes())
    (native_dir / "step_000_ABC_confidences.json").write_text(json.dumps(payload))
    alias_structure.write_bytes(source.read_bytes())
    alias_scores = Scores(names=["ABC"], pae={"ABC": [2.]}, complex_paths={"ABC": alias_structure})
    if len(_resolve_residue_level_pae_matrices(alias_scores, oligo_name="ABC")) != 1:
        raise RuntimeError("Matching exported-alias sidecar was rejected")
    alias_structure.write_bytes(source.read_bytes() + b"\n# different publication\n")
    if _resolve_residue_level_pae_matrices(alias_scores, oligo_name="ABC"):
        raise RuntimeError("Mismatched exported/native coordinates were accepted")
    sidecar["rejected"].append("exported_native_structure_mismatch")
    alias_structure.write_bytes(source.read_bytes())
    data = DataStore(output / "current-sidecar-store")
    blob = snapshot_scores(current, data)
    data.persist((blob,))
    cold = restore_scores(blob, DataStore(data.root), output / "current-sidecar-restored", preserve_paths=True)
    if len(_resolve_residue_level_pae_matrices(cold, oligo_name="ABC")) != 1:
        raise RuntimeError("Cold preserve-path read lost the current publication")
    sidecar["cold_preserve_paths"] = "one matrix; publication and structure origins retained"
    # Explicit, independently labelled direct matrices keep priority over sidecars.
    direct = current.clone()
    axis = Axis("residue", tuple(positions))
    direct.residue_pair.publish("pae", "ABC", [np.full(shape, 3.)], unit="angstrom", axes=(axis, axis))
    sidecar["direct_matrix_priority"] = measured("direct PAE priority", pae_min(direct, chain_a="A", chain_b="B")["ABC"], 3.)
    receipt["pae_sidecar"] = sidecar
    return receipt


def binding_review_counterexamples(output, source, positions, fold):
    """Replay source binding through cold storage and actual Loss consumers.

    PAE and pLDDT are literal counterexamples on retained 9TP coordinates,
    not native prediction results. Keep every observed failure in the receipt.
    """
    from astrolabe.evaluators.contract import CoreEvaluation, SampleKey, SamplePrediction, StatePrediction
    from astrolabe.evaluators.evidence import (
        attach_evaluation_records, bind_sample_loss_evidence, observe_evaluation_inputs,
    )
    from astrolabe.losses.confidence import _resolve_residue_level_pae_matrices, pae_min, target_hotspot_plddt

    outcomes = {}

    def observe(label, expected, operation):
        try:
            actual = operation()
        except ValueError as error:
            actual = str(error)
        outcomes[label] = {"expected": expected, "observed": actual, "status": "PASS" if actual == expected else "FAIL"}

    def attach(scores, invocation_id, inputs):
        return attach_evaluation_records(
            scores, observe_evaluation_inputs(inputs), invocation_id=invocation_id,
            step=0, committed_stage="binding-review", execution_stage="binding-review",
            backend_alias="literal", evaluator_alias="literal",
        )

    def cold(scores, label, *, preserve_paths=False):
        data = DataStore(output / (label + "-store"))
        blob = snapshot_scores(scores, data)
        data.persist((blob,))
        return restore_scores(blob, DataStore(data.root), output / (label + "-restored"), preserve_paths=preserve_paths)

    sidecar = output / "binding-sidecar"
    sidecar.mkdir()
    structure = sidecar / "step_000_ABC_model.cif"
    structure.write_bytes(source.read_bytes())
    (sidecar / "step_000_ABC_confidences.json").write_text(json.dumps({
        "token_res_ids": [label.residue_index for label in positions],
        "token_chain_ids": [label.chain_id for label in positions],
        "pae": np.full((len(positions), len(positions)), 2.).tolist(),
    }))
    inputs = {"ABC": fold}
    matrices = lambda scores: len(_resolve_residue_level_pae_matrices(scores, oligo_name="ABC"))
    for label, origins in (("missing", {}), ("explicit_unknown", {"ABC": ScoreOrigin()})):
        scores = Scores(names=["ABC"], pae={"ABC": [2.]}, complex_paths={"ABC": structure}, origins={})
        scores.artifacts.origins = origins
        restored = cold(scores, "unknown-" + label, preserve_paths=True)
        observe(label + "_cold_matrices", 0, lambda: matrices(restored))
        direct = restored.clone()
        direct.bind_producer("literal", "new-observational-request")
        observe(label + "_direct_bind_matrices", 0, lambda: matrices(direct))
        observe(label + "_direct_origin_retained", True, lambda: direct.artifacts.origins == origins)
        # Candidates are annotated through the same public attachment path.
        restored.candidate_scores = [restored.clone()]
        attach(restored, "new-observational-request", inputs)
        observe(label + "_attached_matrices", 0, lambda: matrices(restored))
        observe(label + "_attached_origin_retained", True, lambda: restored.artifacts.origins == origins)
        observe(label + "_candidate_matrices", 0, lambda: matrices(restored.candidate_scores[0]))
        observe(label + "_clone_filter_matrices", 0, lambda: matrices(restored.clone().filter_by_oligomer(["ABC"])))
        again = cold(restored, "rebound-" + label, preserve_paths=True)
        observe(label + "_rebound_cold_matrices", 0, lambda: matrices(again))

    known_origin = ScoreOrigin("literal", "known-structural-request", publication_id="known-publication")
    known = Scores(names=["ABC"], pae={"ABC": [2.]}, complex_paths={"ABC": structure}, origins={"ABC": known_origin})
    known.artifacts.origins = {"ABC": known_origin}
    known = cold(known, "known-sidecar", preserve_paths=True)
    attach(known, "other-observational-invocation", inputs)
    observe("known_origin_matrices", 1, lambda: matrices(known))
    observe("known_origin_pae_min", 2., lambda: pae_min(known, chain_a="A", chain_b="B")["ABC"])
    observe("known_request_retained", "known-structural-request", lambda: known.origins["ABC"].request_id)
    conflict = known.clone()
    conflict.artifacts.origins["ABC"] = ScoreOrigin(
        "literal", "different-structural-request", publication_id=known_origin.publication_id,
    )
    conflict.bind_producer("literal", "known-structural-request")
    observe("known_conflicting_request_matrices", 0, lambda: matrices(conflict))

    def vector(producer, request, count):
        scores = Scores(names=["A"], plddt={"A": [np.array([0.9, 0.1])]})
        scores.bind_producer(producer, request)
        native = tuple(SamplePrediction(SampleKey(str(index), 17), source, (
            Metric("plddt", np.array([0.9, 0.1]), "fraction", (Axis("unmapped_position"),)),
        )) for index in range(count))
        scores.bind_predictions((StatePrediction("A", native, native[0].key),), producer=producer, request_id=request)
        return scores

    current = vector("literal", "current-request", 1)
    for label, producer, request in (
        ("old_request", "literal", "old-request"),
        ("other_producer", "other-producer", "current-request"),
    ):
        merged = Scores.merge([vector(producer, request, 2), current])
        for variant, scores in (
            ("merged", merged), ("clone_filter", merged.clone().filter_by_oligomer(["A"])),
            ("cold", cold(merged, label)),
        ):
            observe(label + "_" + variant + "_A2", 0.1, lambda: target_hotspot_plddt(scores, "A:2")["A"])
        for source_kind in ("native_only", "artifacts_only"):
            isolated = merged.clone()
            if source_kind == "native_only":
                isolated.artifacts.samples = ()
            else:
                isolated.per_residue.native = ()
            observe(label + "_" + source_kind + "_A2", 0.1, lambda: target_hotspot_plddt(isolated, "A:2")["A"])
    unrelated = Scores(names=["A"], ptm={"A": [0.7]})
    unrelated.bind_producer("another-producer", "later-ptm-request")
    native = tuple(SamplePrediction(SampleKey(str(index), 17), source, ()) for index in range(2))
    unrelated.bind_predictions((StatePrediction("A", native, native[0].key),),
                               producer="another-producer", request_id="later-ptm-request")
    effective = Scores.merge([current, unrelated])
    observe("metric_origin_over_assembly_origin_A2", 0.1, lambda: target_hotspot_plddt(effective, "A:2")["A"])
    observe("metric_origin_cold_A2", 0.1, lambda: target_hotspot_plddt(cold(effective, "metric-origin"), "A:2")["A"])
    multiple = Scores.merge([vector("other-producer", "old-request", 1), vector("literal", "current-request", 2)])
    def rejects_current_multiple(scores):
        try:
            target_hotspot_plddt(scores, "A:2")
        except ValueError:
            return True
        return False
    observe("current_multiple_still_rejected", True, lambda: rejects_current_multiple(multiple))
    # Scalar native confidence can carry samples without structure artifacts.
    # The ambiguity check must include those overall records as well.
    summary = current.clone()
    native = tuple(SamplePrediction(SampleKey(str(index), 17), None, (
        Metric("complex_plddt", 0.5, "fraction"),
    )) for index in range(2))
    summary.bind_predictions((StatePrediction("A", native, native[0].key),),
                             producer="literal", request_id="current-request")
    observe("current_overall_native_multiple_rejected", True, lambda: rejects_current_multiple(summary))
    summary = Scores.merge([summary, vector("literal", "newer-request", 1)])
    observe("historical_overall_native_A2", 0.1, lambda: target_hotspot_plddt(summary, "A:2")["A"])

    # Unknown on either side is compatible for ambiguity counting, but a known
    # conflict in the other field still excludes the historical sample. These
    # are literal records, not a claim of verified native sample alignment.
    source_cases = (
        ("native_unknown_producer", "literal", "current-request", None, "current-request", True),
        ("native_unknown_request", "literal", "current-request", "literal", None, True),
        ("native_unknown_both", "literal", "current-request", None, None, True),
        ("metric_unknown_producer", None, "current-request", "literal", "current-request", True),
        ("metric_unknown_request", "literal", None, "literal", "current-request", True),
        ("metric_unknown_both", None, None, "literal", "current-request", True),
        ("opposite_unknown_fields", None, "current-request", "literal", None, True),
        ("reverse_unknown_fields", "literal", None, None, "current-request", True),
        ("other_producer_unknown_request", "literal", "current-request", "other-producer", None, False),
        ("other_request_unknown_producer", "literal", "current-request", None, "old-request", False),
    )

    def observe_sources(label, scores, reject):
        for source_kind in ("both", "native_only", "artifacts_only"):
            isolated = scores.clone()
            if source_kind == "native_only":
                isolated.artifacts.samples = ()
            elif source_kind == "artifacts_only":
                for owner in isolated.scopes.values():
                    owner.native = ()
            # SampleLossEvidence is a live input view, outside the durable
            # Score codec. Persist its bound native records/artifacts alone.
            durable = isolated.clone()
            if hasattr(durable, "sample_loss_evidence"):
                del durable.sample_loss_evidence
            for variant, observed in (
                ("bound", isolated),
                ("clone_filter", isolated.clone().filter_by_oligomer(["A"])),
                ("cold", cold(durable, label + "-" + source_kind)),
            ):
                key = label + "_" + source_kind + "_" + variant
                if reject:
                    observe(key, True, lambda: rejects_current_multiple(observed))
                else:
                    observe(key, 0.1, lambda: target_hotspot_plddt(observed, "A:2")["A"])

    for label, producer, request, native_producer, native_request, reject in source_cases:
        scores = Scores(names=["A"])
        scores.per_residue.publish(
            "plddt", "A", [np.array([0.9, 0.1])], unit="fraction",
            axes=(Axis("unmapped_position"),),
            origin=ScoreOrigin(producer, request, publication_id="literal-source-case"),
        )
        # The public binder permits an unknown producer. Legacy native records
        # may also lack a request; cold restore must preserve that unknown.
        scores.bind_predictions((StatePrediction("A", tuple(
            SamplePrediction(SampleKey(str(index), 17), source, (
                Metric("plddt", np.array([0.9, 0.1]), "fraction", (Axis("unmapped_position"),)),
            )) for index in range(2)
        )),), producer=native_producer, request_id=native_request)
        observe_sources(label, scores, reject)

    unknown_summary = current.clone()
    unknown_summary.bind_predictions((StatePrediction("A", tuple(
        SamplePrediction(SampleKey(str(index), 17), None, (Metric("complex_plddt", 0.5, "fraction"),))
        for index in range(2)
    )),), producer=None, request_id="current-request")
    for variant, scores in (("bound", unknown_summary),
                            ("clone_filter", unknown_summary.clone().filter_by_oligomer(["A"])),
                            ("cold", cold(unknown_summary, "unknown-overall-native"))):
        observe("unknown_overall_native_" + variant, True, lambda: rejects_current_multiple(scores))

    for variant, scores in (("bound", current), ("clone_filter", current.clone().filter_by_oligomer(["A"])),
                            ("cold", cold(current, "known-single"))):
        observe("known_single_" + variant + "_A2", 0.1, lambda: target_hotspot_plddt(scores, "A:2")["A"])

    # The sibling evidence binder derives producer=None from mixed known
    # assembly origins. Keep distinct original paths as its contract requires.
    second_structure = output / "binding-second-sample.cif"
    second_structure.write_bytes(source.read_bytes())
    sibling = Scores(names=["A", "B"], plddt={"A": [np.array([0.9, 0.1])]}, origins={
        "A": ScoreOrigin("literal", "current-request", publication_id="literal-sibling"),
        "B": ScoreOrigin("other-producer", "other-request"),
    })
    sibling_inputs = {name: Input(name=name, chains=[ProteinChain(id="A", sequence="AA", ptms=[])],
                                 rng_seeds=[17]) for name in sibling.names}
    sibling_predictions = (StatePrediction("A", tuple(
        SamplePrediction(SampleKey(str(index), 17), path, (
            Metric("plddt", np.array([0.9, 0.1]), "fraction", (Axis("unmapped_position"),)),
        )) for index, path in enumerate((source, second_structure))
    )), StatePrediction("B", ()))
    bind_sample_loss_evidence(CoreEvaluation("current-request", sibling, sibling_predictions, ()),
                              observe_evaluation_inputs(sibling_inputs))
    observe("sibling_binder_retains_unknown_producer", True,
            lambda: all(record.producer is None for record in sibling.per_residue.native)
            and len(sibling.per_residue.native) == 2)
    # Consume A alone so a missing B score cannot masquerade as A's rejection.
    observe_sources("sibling_binder", sibling.filter_by_oligomer(["A"]), True)

    # Exercise attachment's mixed-origin branch, which cannot bulk-bind.
    mixed = Scores(names=["A", "B"], origins={
        "A": ScoreOrigin(None, "original-request", publication_id="original-publication"),
        "B": ScoreOrigin("other-producer", "other-request"),
    })
    mixed_inputs = {name: Input(name=name, chains=[ProteinChain(id="A", sequence="AA", ptms=[])], rng_seeds=[17]) for name in mixed.names}
    attach(mixed, "later-invocation", mixed_inputs)
    observe("mixed_request_retained", "original-request", lambda: mixed.origins["A"].request_id)
    observe("mixed_publication_retained", "original-publication", lambda: mixed.origins["A"].publication_id)
    receipt = {"kind": "literal binding counterexamples; retained 9TP coordinates; no inference", "outcomes": outcomes}
    receipt["status"] = "FAIL" if any(row["status"] == "FAIL" for row in outcomes.values()) else "PASS"
    (output / "binding-review.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    if receipt["status"] != "PASS":
        raise RuntimeError("Source binding counterexamples failed; see binding-review.json")
    return receipt


def replay_stage_history(scores, system, candidate, sequences, output):
    """Measure one file under two documented units and replay its decision history."""
    from astrolabe.design.decision_maker import Decisions
    from astrolabe.design.portable_native_state import restore_decision_state, snapshot_decision_state
    from astrolabe.design.stage_manager import StageState

    rows = []
    for step, method in enumerate(("bfactor_mean", "bfactor_mean", "bfactor_mean_norm")):
        stage = f"measurement-{step}"
        state = StageState(
            stage_name=stage, execution_stage_name=stage, entrance_condition=None,
            evaluator_alias="archive", oligos=("ABC",), ignored_complexes=(),
            negative_design_complexes=(), mutators=(), mutator_weights=None,
            weighted_score_expression="observed", acceptance_gate=None, acceptance_threshold=None,
            early_stopping=None, prefix_early_stopping=None, active_loss_terms=None,
            mutation_num=None, transition_consistency_gate=None,
        )
        engine = LossEngine({"loss_terms": {"stored": {"_type": method}},
                             "expression_terms": {"observed": "stored"}})
        engine.setup("observed", None, None, stage_state=state)
        current = scores.clone()
        current.bind_loss_input(candidate_id=candidate.identity.digest, system_id=system.identity.digest,
                                request_id=stage)
        decision = build_decision_score_context(
            eval_result=current, loss_computer=engine, runtime_config={},
            previous_scores=history.scores_detail[0] if step else None,
            previous_weighted=history.scores[0] if step else None, include_previous_delta=bool(step),
        )
        details = decision.scores_detail
        if not step:
            history = Decisions(sequences={step: sequences}, scores={step: decision.weighted_score},
                                evaluation_results={step: current}, scores_detail={step: details},
                                accepted_steps=[step], last_accepted=step, stage_history={step: stage})
        else:
            history.sequences[step] = sequences
            history.scores[step] = decision.weighted_score
            history.evaluation_results[step] = current
            history.scores_detail[step] = details
            history.stage_history[step] = stage
            history._record_assessment("stage_reassessment", step, False)
        best = history._build_prefix_best_score_context(through_step=step)
        rows.append({"stage": stage, "method": method, "value": decision.weighted_score,
                     "previous": details.get("previous_stored"), "delta": details.get("delta_observed"),
                     "weighted_delta": details.get("delta_weighted_score"), "best": best["observed"]})
    data = DataStore()
    restored = restore_decision_state(snapshot_decision_state(history, data), data, output / "history")
    recovered = restored._build_prefix_best_score_context(through_step=2)
    if (rows[1]["previous"] != rows[0]["value"] or rows[1]["delta"] != 0
            or rows[1]["weighted_delta"] != 0 or rows[2]["best"] != rows[2]["value"]
            or recovered["observed"] != rows[2]["value"]
            or any(rows[2][key] is not None for key in ("previous", "delta", "weighted_delta"))):
        raise RuntimeError(f"Incompatible Loss histories were compared: {rows}; restored={recovered['observed']}")
    return {"stages": rows, "restored_best": recovered["observed"]}


def replay_coverage(scores):
    """Ask for two objects but supply only the real ABC input."""
    from astrolabe.design.decision_maker import Decisions
    from astrolabe.losses.base import LossMeasurementUnavailable

    engine = LossEngine({"loss_terms": {
        "stored_bfactor": {"_type": "bfactor_mean", "_for": ["ABC", "D"]},
    }})
    engine.setup("ABC.stored_bfactor", None, None)
    decision = build_decision_score_context(
        eval_result=scores, loss_computer=engine, runtime_config={}, include_self_delta=True,
    )
    details = decision.scores_detail
    history = Decisions(sequences={}, scores={0: decision.weighted_score},
                        evaluation_results={0: scores}, scores_detail={0: details},
                        accepted_steps=[0], last_accepted=0, stage_history={})
    best = history._build_prefix_best_score_context(through_step=0)
    record = details.loss_measurements["stored_bfactor"]
    followup = build_decision_score_context(
        eval_result=scores, loss_computer=engine, runtime_config={},
        previous_scores=details, previous_weighted=decision.weighted_score, include_previous_delta=True,
    )
    report = {
        "status": record["aggregate"]["status"], "observed_mean": record["aggregate"]["value"],
        "object": decision.weighted_score, "best": best.get("stored_bfactor"),
        "previous": details.get("previous_stored_bfactor"), "delta": details.get("delta_stored_bfactor"),
        "next_previous": followup.scores_detail.get("previous_stored_bfactor"),
        "next_delta": followup.scores_detail.get("delta_stored_bfactor"),
    }
    if (report["status"] != "partial" or report["observed_mean"] != report["object"]
            or best["ABC"]["stored_bfactor"] != report["object"]
            or any(report[key] is not None for key in ("best", "previous", "delta", "next_previous", "next_delta"))):
        raise RuntimeError(f"Partial coverage changed the decision projection: {report}")
    for expression in ("stored_bfactor", "D.stored_bfactor"):
        try:
            engine.weighted_score(details, expression)
        except LossMeasurementUnavailable as error:
            report[expression] = error.measurement.status
        else:
            raise RuntimeError(f"Incomplete {expression} supplied a decision value")
    return report


def replay_loss_publications(scores, system, candidate, data, output):
    """Read two real measurements of the same input across a cold store reopen."""
    from astrolabe.design.beam.protein_beam import _native_request_record
    from astrolabe.design.beam.protein_beam_policy import validate_loss_receipt, validate_score_record
    from astrolabe.design.native_scores import UnsupportedLegacyState
    from astrolabe.losses.base import project_loss_context

    history = scores.clone()
    engine = LossEngine({"loss_terms": {"stored_bfactor": {"_type": "bfactor_mean"}}})
    reference = "loss.stored_bfactor.system.value"
    engine.setup(reference, None, None)
    identity = dict(candidate_id=candidate.identity.digest, system_id=system.identity.digest)
    other = make_system(system.variables, system.occurrences,
                        data.put({"assembly": "ABC", "revision": "other"}, JSONCodec()))
    admitted = scores.clone()
    admitted.bind_loss_input(**identity, request_id="measurement-1")
    try:
        admitted.to_evidence(other, make_candidate(other, candidate.assignments), data, state="cpu")
    except UnsupportedLegacyState as error:
        mismatch_evidence = str(error)
    else:
        raise RuntimeError("The admitted input was projected onto a different Candidate/System")
    first, original = engine.compute_loss(history, {}, **identity, request_id="measurement-1")
    first_receipt = project_loss_context(engine, original, history.names)
    try:
        engine.publish_results(history, original, first, **identity, request_id="measurement-2")
    except ValueError as error:
        conflict = str(error)
    else:
        raise RuntimeError("A previous Loss result was relabeled as a new measurement")
    history.bind_loss_input(**identity, request_id="measurement-2")
    store = DataStore(output / "publication-store")
    blob = snapshot_scores(history, store)
    store.persist((blob,))
    current = restore_scores(blob, DataStore(output / "publication-store"), output / "publication-input")
    value, context = engine.compute_loss(current, {})
    # Exercise the persisted receipt reader with the one measured term.
    # This is not a five-term Beam assessment or a selection run.
    request = _native_request_record(dict(kind="evaluate", prediction_request_id="measurement-2",
                                          comparison_context=context.loss_reference_definitions["objective"]))
    row = dict(candidate_identity=candidate.identity.digest, system_identity=system.identity.digest,
               inputs=request["inputs"], prediction_request_id="measurement-2",
               score=value, metrics={"stored_bfactor": value},
               loss=project_loss_context(engine, context, current.names))
    saved = store.put(row, JSONCodec())
    store.persist((saved,))
    restored_row = DataStore(store.root).get(saved, JSONCodec())
    validate_loss_receipt(restored_row, ("stored_bfactor",))
    try:
        validate_loss_receipt(dict(restored_row, loss=first_receipt), ("stored_bfactor",))
    except ValueError as error:
        if "different candidate, system or request" not in str(error):
            raise
        receipt_conflict = str(error)
    else:
        raise RuntimeError("Equal values concealed a stale Loss receipt")
    incomplete = dict(restored_row)
    del incomplete["loss"]
    try:
        validate_score_record(incomplete)
    except ValueError as error:
        if "Missing required Loss receipt" not in str(error):
            raise
        missing_receipt = str(error)
    else:
        raise RuntimeError("A bound scoring request was downgraded to a flat report")
    stage = engine.eval_score(current, "loss.stored_bfactor.ABC.value")
    short = engine.eval_score(current, "system.stored_bfactor.value")
    previous = engine.weighted_score(context, reference + "(request_id='measurement-1')")
    try:
        engine.compute_loss(current, {}, **identity, request_id="measurement-1")
    except ValueError as error:
        mismatch = str(error)
    else:
        raise RuntimeError("A conflicting request overrode the restored admission")
    requests = [row.request_id for row in current.overall.native
                if row.producer == "stored_bfactor" and row.subject_kind == "system"]
    evidence = current.to_evidence(system, candidate, data, state="cpu")
    provenance = [json.loads(row.provenance) for row in evidence.measurements if row.provenance]
    projected = [row["request_id"] for row in provenance if row["producer_kind"] == "loss"]
    if projected != ["measurement-1"] * 3 + ["measurement-2"] * 3:
        raise RuntimeError(f"Lost request attribution projecting Loss evidence: {projected}")
    if (requests != ["measurement-1", "measurement-2"] or context.loss_publication["published"] != 3
            or not first == value == stage == short == previous):
        raise RuntimeError(f"Loss history or stage result changed: {requests}, {first}, {value}, {stage}, {previous}")
    return {"system_requests": requests, "first": first, "reopened": value, "stage": stage,
            "cold_receipt": {"term": "stored_bfactor", "value": restored_row["score"],
                             "request": restored_row["prediction_request_id"], "stale_rejection": receipt_conflict,
                             "missing_rejection": missing_receipt},
            "short": short, "explicit_history": previous, "publication": context.loss_publication,
            "projected_requests": projected, "projection_error": mismatch_evidence,
            "republication_error": conflict, "request_error": mismatch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-archive", type=Path,
                        help="Also execute literal review counterexamples and read this retained completed 9TP slot")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = root / "examples/input/9TP_cid.cif"
    if Path(inspect.getfile(Scores)).resolve() != root / "astrolabe/evaluators/scores.py":
        raise RuntimeError("The acceptance command imported a different checkout")
    model = MMCIFParser(QUIET=True).get_structure("9TP", str(source))[0]
    chains = []
    positions, coordinates, chain_labels = [], [], []
    for chain in model:
        residues = list(chain.get_residues())
        if all(residue.id[0] == " " for residue in residues):
            chains.append(ProteinChain(id=chain.id, sequence=seq1("".join(residue.resname for residue in residues)), ptms=[]))
            for residue in residues:
                positions.append(CoordinateLabel(chain.id, residue.id[1]))
                coordinates.append(residue["CA"].coord)
                chain_labels.append(chain.id)
        elif len(residues) == 1:
            chains.append(Ligand(id=chain.id, ccd_ids=[residues[0].resname]))
        else:
            raise ValueError("This workflow needs canonical protein chains or a single CCD per ligand chain")
    fold = Input(name="ABC", chains=chains, rng_seeds=[17])
    evaluator = GeneratedStructureEvaluator(initial_structures={"ABC": source})
    core = evaluator.evaluate_core(EvaluationRequest({"ABC": fold}, request_id="9tp-score-contract-cpu-17"))
    scores = core.scores

    # The same coordinates may be published in two independent assessments.
    from astrolabe.selectors.measurement import CoordinateSelection
    scope = {"identity": "complex", "expression": 'positions(chain="A")'}
    selection = CoordinateSelection.from_evaluation(scores, "ABC", scope)
    CoordinateSelection.from_evaluation(scores, "ABC", scope, context=selection.context)
    next_core = evaluator.evaluate_core(EvaluationRequest({"ABC": fold}, request_id="9tp-second-assessment"))
    try:
        CoordinateSelection.from_evaluation(next_core.scores, "ABC", scope, context=selection.context)
    except ValueError as error:
        if "another evaluation request" not in str(error):
            raise
        coordinate_conflict = str(error)
    else:
        raise RuntimeError("Reused coordinate context across requests for the same file")

    # These are actual coordinate measurements. No distance is called PAE/PDE,
    # and stored B factors are not republished as prediction confidence.
    ca = np.asarray(coordinates, dtype=float)
    distances = np.linalg.norm(ca[:, None] - ca[None, :], axis=-1)
    different_chain = np.not_equal.outer(chain_labels, chain_labels)
    nearest_partner = np.min(np.where(different_chain, distances, np.inf), axis=1)
    axis = Axis("residue", tuple(positions))
    origin = ScoreOrigin("CPU CA-coordinate measurement", core.request_id, "Euclidean CA distances on the supplied coordinates")
    scores.overall.publish("ca_distance_mean", "ABC", [float(np.mean(distances))], unit="angstrom", origin=origin)
    scores.per_residue.publish("nearest_partner_ca_distance", "ABC", [nearest_partner], unit="angstrom", axes=(axis,), origin=origin)
    scores.residue_pair.publish("ca_distance", "ABC", [distances], unit="angstrom", axes=(axis, axis), origin=origin)
    original, = scores.artifacts.samples
    if original.assembly != "ABC" or original.path != source or original.request_id != core.request_id:
        raise RuntimeError("Expected the supplied ABC coordinates from this request")
    coordinate_origin = ScoreOrigin(original.producer, original.request_id, "input coordinates")
    scores.residue_pair.native = (ScoreObservation(
        Metric("ca_distance", distances, "angstrom", (axis, axis)), "ABC", "assembly",
        origin.producer, core.request_id, original.sample, origin.definition,
        input_origins=(coordinate_origin,),
    ),)
    scores.validate()

    global_config.reset()
    global_config.build_runtime_context().runtime_resources.out_dir = output
    engine = LossEngine({"loss_terms": {"stored_bfactor": {"_type": "bfactor_mean"}}})
    engine.setup("stored_bfactor", None, None, acceptance_gate="stored_bfactor > 80")
    first = build_decision_score_context(eval_result=scores, loss_computer=engine, runtime_config={})
    repeated, _ = engine.compute_loss(scores, {})
    cache_reuse = engine._extract_scores_with_registry_cached.cache_info()._asdict()
    if first.weighted_score != repeated or cache_reuse["hits"] < 1:
        raise RuntimeError("The real Loss did not reuse the unchanged score input")
    if not passes_stage_entry_acceptance_gate(eval_result=scores, loss_computer=engine, runtime_config={}):
        raise RuntimeError("The documented >80 stage gate rejected the measured B-factor mean")
    engine.setup("stored_bfactor", None, None, acceptance_gate="stored_bfactor > 90")
    rejected = not passes_stage_entry_acceptance_gate(eval_result=scores, loss_computer=engine, runtime_config={})
    if not rejected:
        raise RuntimeError("The documented >90 stage gate accepted the measured B-factor mean")
    stage = snapshot_standard_scores(scores, output_dir=output / "stage")
    stage_value, _ = engine.compute_loss(stage, {})
    if stage_value != first.weighted_score or scores.artifacts.structures["ABC"] != source:
        raise RuntimeError("Stage snapshot changed the source or the measured value")

    # Public durable snapshot -> fresh DataStore -> real Loss consumer.
    data = DataStore(output / "store")
    blob = snapshot_scores(scores, data)
    data.persist((blob,))
    restored = restore_scores(blob, DataStore(output / "store"), output / "restored")
    preserved = restore_scores(blob, DataStore(output / "store"), output / "preserve-paths", preserve_paths=True)
    if preserved.artifacts.samples[0].path != source or preserved.artifacts.structures["ABC"] != source:
        raise RuntimeError("preserve_paths retargeted the original sample or delivery")
    restored_value, _ = engine.compute_loss(restored, {})
    if restored_value != first.weighted_score:
        raise RuntimeError("Restored coordinates changed the real Loss result")
    if (not np.array_equal(restored.residue_pair.values("ca_distance", "ABC")[0], distances)
            or not np.array_equal(restored.per_residue.values("nearest_partner_ca_distance", "ABC")[0], nearest_partner)):
        raise RuntimeError("Round-trip changed the measured residue or residue-pair distances")
    if restored.artifacts.selected_predictions != scores.artifacts.selected_predictions:
        raise RuntimeError("Round-trip changed the original native selection")
    native, = restored.residue_pair.native
    recovered, = restored.artifacts.samples
    if (native.sample != original.sample or native.metric.unit != "angstrom"
            or native.metric.axes != (axis, axis) or native.producer != origin.producer
            or native.input_origins != (coordinate_origin,) or native.artifact is not None
            or recovered.sample != original.sample or recovered.producer != original.producer
            or recovered.request_id != original.request_id or recovered.assembly != original.assembly
            or recovered.path.read_bytes() != source.read_bytes()):
        raise RuntimeError("Round-trip changed native sample, axes, units or original coordinates")

    # Translate actual measurements into the design Measurement contract.
    json_codec = JSONCodec()
    occurrences, assignments = [], []
    for chain in chains:
        mapping = data.put({"chain": chain.id, "positions": [label.residue_index for label in positions if label.chain_id == chain.id]}, json_codec)
        occurrences.append(SegmentPlacement(key_for(("cpu-9tp", chain.id)), "cpu", "ABC", chain.id, chain.id, chain.id, mapping))
        value = (SequenceEntity("protein", tuple(chain.sequence), ()) if isinstance(chain, ProteinChain)
                 else Chemical(data.put({"ccd": chain.ccd_ids[0]}, json_codec)))
        assignments.append(Assignment(chain.id, value))
    system = make_system(tuple(chain.id for chain in chains), tuple(occurrences), data.put({"assembly": "ABC"}, json_codec))
    candidate = make_candidate(system, tuple(assignments))
    stage_history = replay_stage_history(
        restored, system, candidate, {chain.id: chain.sequence for chain in chains if isinstance(chain, ProteinChain)},
        output,
    )
    coverage = replay_coverage(restored)
    loss_history = replay_loss_publications(restored, system, candidate, data, output)
    evidence = scores_to_evidence(restored, system, candidate, data, state="cpu", producer_label="9tp-cpu")
    measured = [record for record in evidence.measurements if ".ca_distance." in record.quantity]
    if not measured or any(record.subjects[0].sample is not None for record in measured):
        raise RuntimeError("Measurement translation omitted distances or fabricated a design Sample binding")

    # Literal API example, explicitly separate from the real-coordinate run.
    literal = Scores(names=["literal-input"])
    literal.overall.publish("ptm", "literal-input", [0.0], unit="fraction", origin=ScoreOrigin("explicit contract input; not inference"))
    confidence_engine = LossEngine({"loss_terms": {"confidence": {"_type": "ptm"}}})
    confidence_engine.setup("confidence", None, None)
    zero, _ = confidence_engine.compute_loss(literal, {})
    literal.overall.publish("ptm", "literal-input", [1.0], unit="fraction")
    changed, _ = confidence_engine.compute_loss(literal, {})
    confidence_engine.compute_loss(literal, {})
    changed_cache = confidence_engine._extract_scores_with_registry_cached.cache_info()._asdict()
    if changed != 1.0 or changed_cache["misses"] != 2 or changed_cache["hits"] < 1:
        raise RuntimeError("A changed score value reused stale Loss output")
    try:
        literal.residue_pair.publish("ptm", "literal-input", [np.zeros((2, 2))], unit="fraction", axes=(Axis("residue"), Axis("residue")))
    except ValueError as error:
        scope_error = str(error)
    else:
        raise RuntimeError("A residue-pair scope accepted a global pTM metric")
    literal.availability[("pae", "literal-input")] = "unsupported"
    confidence_engine.setup("iptm", None, None)
    try:
        confidence_engine.compute_loss(literal, {})
    except ValueError as error:
        missing_error = str(error)
    else:
        raise RuntimeError("Missing ipTM was silently converted into a numerical score")
    if zero != 0.0 or scores.confidence.read("plddt", "ABC").status != "missing":
        raise RuntimeError("Missing confidence was confused with a numerical zero")

    review = None
    if options.review_archive:
        # The bundled model contains two polymer chains plus one CCD on C.
        # CA distances above deliberately use only polymer positions.
        physical = [CoordinateLabel(chain.id, residue.id[1]) for chain in model for residue in chain]
        if len(positions) != 172 or len(physical) != 173 or physical[-1].chain_id != "C":
            raise RuntimeError("Expected the original 9TP model: 172 CA positions and one CCD on C")
        review = review_counterexamples(output, options.review_archive, source, positions, physical)
        review["source_binding"] = binding_review_counterexamples(output, source, physical, fold)

    receipt = {
        "status": "PASS", "input": str(source), "input_chains": {chain.id: len(chain.sequence) if isinstance(chain, ProteinChain) else chain.ccd_ids for chain in chains},
        "command": sys.argv, "cwd": str(Path.cwd()), "python": sys.executable, "host": platform.node(),
        "coordinate_requests": {"selected": len(selection.residues["A"]), "conflict": coordinate_conflict},
        "commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "biopython", "omegaconf")},
        "evaluator": type(evaluator).__name__, "request_id": core.request_id,
        "native_sample": {"native_id": original.sample.native_id, "seed": original.sample.seed},
        "loss": {"type": "bfactor_mean", "value": first.weighted_score, "roundtrip_value": restored_value, "cache": cache_reuse},
        "stages": {"gt_80": first.hard_gate_passed, "gt_90_rejected": rejected, "snapshot_value": stage_value},
        "loss_history": loss_history,
        "stage_history": stage_history,
        "coverage": coverage,
        "scopes": {"overall": "ca_distance_mean", "per_residue": list(nearest_partner.shape), "residue_pair": list(distances.shape)},
        "measured_zero_self_distance": float(distances[0, 0]), "zero_confidence_literal": zero, "missing_iptm_error": missing_error,
        "changed_confidence_literal": changed, "changed_metric_cache": changed_cache, "wrong_scope_error": scope_error,
        "unsupported_pae": literal.confidence.read("pae", "literal-input").status,
        "sample_confidence_literal": sample_confidence_counterexamples(),
        "mixed_scope_literal": mixed_scope_counterexamples(),
        "measurement_count": len(evidence.measurements), "native_request_sample_mapping": "retained; no fabricated design Sample",
        "preserve_paths": "original native sample and delivery retained",
        "artifacts": {"snapshot": str(output / "store"), "restored": str(output / "restored"), "stage": str(output / "stage")},
        "boundaries": "No model inference, GPU, mutator execution, throughput or scientific-equivalence claim. Literal confidence inputs are not model predictions.",
        "review_counterexamples": review,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
