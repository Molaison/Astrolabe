"""Bounded CPU acceptance through real configuration and component owners.

This is an executable workflow receipt, not a unit-test suite. No model is
mocked and no prediction confidence is manufactured: residue values below are
the directly computed alanine indicator of the dispatched sequences.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random

import numpy as np

from astrolabe.app import _load_run_module
from astrolabe.configuration import load_composed_config
from astrolabe.core import global_config as gc
from astrolabe.core.evaluation_conditions import AtomRef, Condition, FocusSites, ResidueRef
from astrolabe.core.identity import SegmentRef, molecule_kind
from astrolabe.core.protomer_config_parser import Protomer, register_files
from astrolabe.design.legacy import LegacyContext, standard_scores_to_evidence, translate_legacy_state
from astrolabe.design.measurements import ImmutableMeasurementView
from astrolabe.design.portable_native_state import NUMERIC_TREE_CODEC, read_numeric_tree
from astrolabe.design.store import ArrayCodec, DataStore, JSONCodec, design_codec
from astrolabe.design.types import Assignment, Reduction, SequenceEntity
from astrolabe.evaluators.contract import Axis, CoordinateLabel, CoreProjectionRejected, EvaluationRequest, UnsupportedCondition
from astrolabe.evaluators.sequence import SequenceEvaluator
from astrolabe.evaluators.evidence import attach_evaluation_records, observe_evaluation_inputs
from astrolabe.losses.sequence import sequence_residue_fraction
from astrolabe.losses.sample_confidence import _axis_indices
from astrolabe.mutators.random_substitution import PoreBlockingSubstitutionMutator, RandomSubstitutionMutator
from astrolabe.mutators.ligandmpnn import GroupedLigandMPNNMutator
from astrolabe.score_contributions import ScoreContribution
from astrolabe.selectors.selection import AtomName, Chain, SelectionContext, Site
from astrolabe.selectors.utils import construct_position_selector, select
from astrolabe.utils.base import construct_standard_input


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def reject(function, exception, fragment):
    try:
        function()
    except exception as error:
        require(fragment in str(error), f"Unexpected rejection: {error}")
        return str(error)
    raise RuntimeError(f"Expected rejection containing {fragment!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    cfg = load_composed_config(root / "verification/domain_identity/case.yaml")
    cfg.named_files.source = str(root / cfg.named_files.source)
    gc.reset()
    register_files(dict(cfg.named_files))
    runner = _load_run_module()
    runner.initialize_global_config(cfg)
    runner.setup_protomers(cfg)
    data = DataStore(args.output / "data")
    translation = translate_legacy_state(assemblies=("AAB", "ACD"), data=data)
    system, candidate = translation.system, translation.candidate
    require([item.identity for item in system.complexes] == ["AAB", "ACD"], "Missing complexes")
    require([len(item.protomers) for item in system.complexes] == [3, 3], "Concrete copy count changed")
    require(gc.protomers["A"].segment_refs == gc.protomers["B"].segment_refs[:1], "Shared interval lost identity")
    # Grouping is a CPU owner operation; no inverse-folding model is invoked.
    require(GroupedLigandMPNNMutator(None)._sync_protomers("AAB") == {SegmentRef("A_1")},
            "MPNN synchronization did not use the canonical mutable Segment")
    require(candidate.entity(SegmentRef("A_1")).tokens == tuple("ADK"), "Structure-derived sequence was not parsed")

    evaluator = SequenceEvaluator()

    def evaluate(inputs, request_id):
        observations = observe_evaluation_inputs(inputs)
        result = evaluator.evaluate_core(EvaluationRequest(inputs, request_id=request_id))
        attach_evaluation_records(
            result.scores, observations, invocation_id=request_id, step=0,
            committed_stage="default", execution_stage="default", backend_alias="sequence",
        )
        return result

    inputs = construct_standard_input(("AAB", "ACD"), 37)
    core = evaluate(inputs, "domain-identity-cpu")
    focus = FocusSites((ResidueRef("A", 1),))
    optional = evaluator.evaluate_core(EvaluationRequest({"AAB": replace(
        inputs["AAB"], conditions=(Condition(focus, required=False),))}, request_id="domain-identity-optional"))
    require([receipt.status for receipt in optional.condition_receipts] == ["skipped"],
            "Unsupported optional condition lost its skip receipt")
    required_condition = reject(lambda: evaluator.evaluate_core(EvaluationRequest({"AAB": replace(
        inputs["AAB"], conditions=(Condition(focus),))}, request_id="domain-identity-required")),
        CoreProjectionRejected, "not declared")
    context = SelectionContext.from_evaluation(core.scores, gc.protomers)
    for complex in system.complexes:
        require(inputs[complex.identity].protomer_refs == tuple(item.identity for item in complex.protomers),
                "Evaluator input copy identities differ from Candidate topology")

    labels = tuple(CoordinateLabel(chain.id, position) for chain in inputs["AAB"].chains
                   for position in range(1, len(chain.sequence) + 1))
    resolved = Axis("residue", labels).resolve("AAB", context)
    require(resolved[0] == context.residue_identity(Site("AAB", "A", 1))
            == ResidueRef("A", 1).resolve("AAB", context), "Reference/axis/Selector disagreement")
    require(resolved[0].segment == resolved[3].segment and resolved[0].protomer != resolved[3].protomer,
            "Repeated molecular copies were conflated")
    unmapped_atom = reject(lambda: AtomRef("A", 1, "CA").resolve("AAB", context),
                           ValueError, "explicit chemical atom mapping")

    values = np.asarray([token == "A" for chain in inputs["AAB"].chains for token in chain.sequence], dtype=float)
    fraction = sequence_residue_fraction(core.scores, "A,A,B", "A")
    require(np.isclose(values.mean(), fraction), "Per-copy denominator changed")
    core.scores.score_contributions = [ScoreContribution(
        "sequence", "is_alanine", values, scope="oligo", entity="AAB", shape="residue",
        provenance="direct per-residue alanine indicator of issued input, not model confidence",
    )]
    evidence = standard_scores_to_evidence(core.scores, system, candidate, data)
    repeated = evaluate(inputs, "domain-identity-cpu-repeat")
    repeated.scores.score_contributions = core.scores.score_contributions
    repeated_evidence = standard_scores_to_evidence(repeated.scores, system, candidate, data)
    require(repeated_evidence.measurements == evidence.measurements,
            "Identical declared sequence inputs changed their measurement identity")
    measurement, = evidence.measurements
    axis, = measurement.axes
    mapping = data.get(axis.index_map, JSONCodec())
    require(mapping["labels"] == [identity.label for identity in resolved], "Score and Selector axis identities differ")
    chosen = select({"identity": "protomer", "expression": "positions('1', complex='AAB', chain='A')"}, context)
    polymer_labels = {(label.chain_id, label.residue_index): Site("AAB", label.chain_id, label.residue_index)
                      for label in labels}
    require(_axis_indices(Axis("residue", labels), len(labels), context, polymer_labels, chosen.sites).tolist() == [0],
            "Sample-confidence axis gather lost the concrete-copy identity")
    projection = chosen.measurement_selection(axis, measurement.subjects[0], context, data)
    view = ImmutableMeasurementView(measurement, data).select(projection)
    materialized = view.materialize()
    require(data.get(materialized.values, ArrayCodec()).tolist() == [1.0], "Selected the wrong physical residue")
    require(len(data.get(materialized.axes[0].index_map, JSONCodec())["entries"]) == 1,
            "Materialized axis retained unselected identity entries")
    reduced = view.reduce(Reduction((axis.name,), "mean", data.put({}, JSONCodec()), "fail"))
    require(float(data.get(reduced.values, ArrayCodec())) == 1.0, "Score reduction changed")

    partial_copy = reject(lambda: construct_position_selector(
        {"identity": "protomer", "expression": "positions('1', complex='AAB', chain='A')"},
        core.scores, gc.protomers), ValueError, "differs across copies")
    sync = {"identity": "segment", "expression": "segment('A_1', '1')"}
    masks = construct_position_selector(sync, core.scores, gc.protomers)
    require(np.flatnonzero(masks["A"]).tolist() == [0] and np.flatnonzero(masks["B"]).tolist() == [0],
            "Shared Segment did not reach both design templates")
    mutator = RandomSubstitutionMutator("frequency_adjusted", "uniform", position_selector=sync,
                                        allowed_residues=["V"])
    features = mutator.prepare_mutation_input(gc.mutable_protomers, core.scores, {})
    require(features["segments_per_template"]["A"][0] == resolved[0].segment,
            "Mutator received a different Segment identity")
    mutator.compute_mutation(features)
    require(gc.segments["A_1"].probs is not None, "Real Mutator failed to supply probabilities")
    prepared_blob = data.put(features, NUMERIC_TREE_CODEC)
    data.persist((prepared_blob,))
    restored_features = read_numeric_tree(DataStore(args.output / "data"), prepared_blob)
    require(type(restored_features["segments_per_template"]["A"][0]) is SegmentRef,
            "Durable prepared input lost its typed SegmentRef")
    mutator.compute_mutation(restored_features)
    pore_branches = []
    for active_steps in (None, [999]):
        pore = PoreBlockingSubstitutionMutator(sync, active_steps=active_steps)
        pore_features = pore.prepare_mutation_input(
            gc.mutable_protomers, core.scores, {"defer_pore_proposal_activation": True},
        )
        pore_restored = NUMERIC_TREE_CODEC.decode(NUMERIC_TREE_CODEC.encode(pore_features))
        require(type(pore_restored["segments_per_template"]["A"][0]) is SegmentRef,
                "A PoreBlocker prepared-input branch lost its SegmentRef")
        pore.compute_mutation(pore_restored)
        pore_branches.append(pore_restored["pore_blocker_active"])
    bad_features = dict(features, segments_per_template={"A": (SegmentRef("stale"),)})
    stale = reject(lambda: mutator.compute_mutation(bad_features), ValueError, "stale Segment")
    bad_axis = reject(lambda: Axis("residue").resolve("AAB", context), ValueError, "unmapped")

    # Exercise an actual edit, inverse legacy application and second evaluation;
    # same lengths cannot authorize reuse of the old axis or score identity.
    changed = system.edit(candidate, (Assignment("A_1", SequenceEntity("protein", tuple("VDK"), ())),), data=data)
    LegacyContext().apply_candidate(changed, translation=translation, data=data)
    updated_inputs = construct_standard_input(("AAB", "ACD"), 37)
    updated = evaluate(updated_inputs, "domain-identity-cpu-edited")
    updated.scores.score_contributions = [replace(core.scores.score_contributions[0], value=np.asarray(
        [token == "A" for chain in updated_inputs["AAB"].chains for token in chain.sequence], dtype=float))]
    new_evidence = standard_scores_to_evidence(updated.scores, system, changed, data)
    require(new_evidence.measurements[0].subjects[0].candidate == changed.identity,
            "Edited score subject retains old candidate")
    require(new_evidence.measurements[0].identity != measurement.identity,
            "Same-length sequence edit reused old measurement")
    new_mapping = data.get(new_evidence.measurements[0].axes[0].index_map, JSONCodec())
    require(new_mapping["labels"] == mapping["labels"] and new_mapping["entries"][0]["token"] == "V",
            "Sequence edits must preserve residue addresses and replace their input tokens")
    require(all(chain.sequence.startswith("V") for chain in updated_inputs["AAB"].chains),
            "Shared Segment edit did not update every concrete copy")
    # The actual evaluation is ADK, while the consumer is the same-length VDK.
    # Check both explicit contributions and all sibling native array fields.
    stale_evidence = standard_scores_to_evidence(core.scores, system, changed, data)
    require(all(axis.kind == "legacy_position" for axis in stale_evidence.measurements[0].axes),
            "Old ADK contribution was published under the VDK token identity")
    false_axis_rejection = reject(lambda: chosen.measurement_selection(
        stale_evidence.measurements[0].axes[0], stale_evidence.measurements[0].subjects[0], context, data),
        ValueError, "canonical residue identity axis")
    missing_records = core.scores.clone()
    missing_records.evaluation_records = None
    unbound = standard_scores_to_evidence(missing_records, system, candidate, data)
    require(all(axis.kind == "legacy_position" for axis in unbound.measurements[0].axes),
            "An unbound contribution acquired a canonical residue identity")
    # Conversion-only controls reuse the measured alanine indicators; these
    # fields do not represent predicted confidence, distances or a native run.
    native = core.scores.clone()
    native.score_contributions = None
    native.plddt = {"AAB": [values]}
    native.pae = {"AAB": [np.zeros((len(values), len(values)))]}
    native.pde = {"AAB": [np.ones((len(values), len(values)))]}
    native.residue_order = {"AAB": tuple((label.chain_id, label.residue_index) for label in labels)}
    matching_native = standard_scores_to_evidence(native, system, candidate, data)
    require(all(axis.kind == "residue" for measurement in matching_native.measurements for axis in measurement.axes),
            "Matching native inputs and explicit residue order lost canonical axes")
    stale_native = standard_scores_to_evidence(native, system, changed, data)
    require(all(axis.kind == "legacy_position" for measurement in stale_native.measurements for axis in measurement.axes),
            "Old native arrays were published under the VDK token identity")
    native.residue_order = {"AAB": tuple(reversed(native.residue_order["AAB"]))}
    unordered_native = standard_scores_to_evidence(native, system, candidate, data)
    require(all(axis.kind == "legacy_position" for measurement in unordered_native.measurements for axis in measurement.axes),
            "Native axis order was replaced with the Candidate order")
    native.residue_order = {}
    unmapped_native = standard_scores_to_evidence(native, system, candidate, data)
    require(all(axis.kind == "legacy_position" for measurement in unmapped_native.measurements for axis in measurement.axes),
            "Native arrays without a declared residue order acquired canonical axes")
    conflicting = core.scores.clone()
    conflicting.evaluation_records += updated.scores.evaluation_records
    mixed = standard_scores_to_evidence(conflicting, system, candidate, data)
    require(all(axis.kind == "legacy_position" for axis in mixed.measurements[0].axes),
            "Conflicting ADK/VDK dispatches acquired a canonical residue identity")
    stale_selector = reject(lambda: chosen.measurement_selection(
        new_evidence.measurements[0].axes[0], new_evidence.measurements[0].subjects[0], context, data),
        ValueError, "different input Segment")

    # Reuse the existing AB.L / AC.L coordinate fixtures. Only AB.L is mapped.
    ligand_paths = {name: root / "verification/selector" / f"{name}.pdb" for name in ("AB", "AC")}
    oxygen = Site("AB", "L", AtomName(1, "", "LIG", "O1"))
    ligand_context = SelectionContext(
        (Chain("AB", "L", "L", None, polymer_type="ligand"),
         Chain("AC", "L", "L", None, polymer_type="ligand")),
        ligand_paths, {oxygen: "reference-O"}, require_ligand_atom_ids=True,
    )
    ligand_expression = "ligand_atoms(ids='reference-O', complex='AB', chain='L')"
    for identity in ("complex", "protomer"):
        require(select(ligand_expression, ligand_context, identity=identity).sites == {oxygen},
                f"{identity} selection incorrectly required AC.L's atom mapping")
    shared_atom_rejections = {
        identity: reject(lambda: select(ligand_expression, ligand_context, identity=identity),
                         ValueError, "Missing explicit ligand atom IDs")
        for identity in ("chain", "segment")
    }
    selected_atom_rejection = reject(lambda: select(
        "ligand_atoms(ids='reference-O', chain='L')", ligand_context, identity="protomer"),
        ValueError, "Missing explicit ligand atom IDs")
    mapped_ligands = replace(ligand_context, ligand_atom_ids={
        oxygen: "reference-O", Site("AC", "L", AtomName(1, "", "LIG", "OX")): "reference-O",
    })
    for identity in ("chain", "segment"):
        require(len(select(ligand_expression, mapped_ligands, identity=identity).sites) == 2,
                f"{identity} no longer synchronizes explicitly mapped ligand copies")
    unrelated_oxygen = Site("AC", "M", AtomName(1, "", "LIG", "OX"))
    multiple_ligands = replace(
        mapped_ligands, chains=(*mapped_ligands.chains, Chain("AC", "M", "M", None, polymer_type="ligand")),
        ligand_atom_ids={**mapped_ligands.ligand_atom_ids, unrelated_oxygen: "reference-M-O"},
    )
    for identity in ("complex", "protomer", "chain", "segment"):
        multiple = select("ligand_atoms(ids=('reference-O', 'reference-M-O'))", multiple_ligands, identity=identity)
        require(len(multiple.sites) == 3, f"{identity} required atom IDs on an unrelated ligand template")
    structure_context = SelectionContext.from_structures({"AB": ligand_paths["AB"]})
    require(structure_context.by_chain["AB", "L"].kind == "chemical", "Structural ligand is not chemical")
    require(molecule_kind("chemical") == molecule_kind("ligand") == "chemical", "Chemical aliases disagree")

    # Fourth leaf: CCD and SMILES are encodings of Chemical, not molecular levels.
    gc.protomers["E"] = Protomer("E", "ATP", "ccd")
    chemical = translate_legacy_state(assemblies=("AAB", "ACD", "AE"), data=data)
    require({item.value.kind for item in chemical.candidate.assignments} == {"protein", "dna", "rna", "chemical"},
            "Four leaf molecule kinds are incomplete")
    chemistry = reject(lambda: evaluator.evaluate_core(EvaluationRequest(
        construct_standard_input(("AE",), 37), request_id="domain-identity-unsupported-chemical")),
        UnsupportedCondition, "CCD")
    # Read the v1 wire format through the real durable decoder; no hash checks.
    old = b'{"$dataclass":"astrolabe.design.types.Polymer","fields":{"kind":"rna","tokens":{"$tuple":["A","C"]},"modifications":{"$tuple":[]}}}'
    legacy_leaf = design_codec.decode(old)
    require(type(legacy_leaf) is SequenceEntity and legacy_leaf.kind == "rna", "v1 leaf did not translate")
    require(design_codec.decode(design_codec.encode(chemical.candidate)) == chemical.candidate,
            "Canonical Candidate did not survive durable encoding")
    require(design_codec.decode(design_codec.encode(chemical.system)) == chemical.system,
            "Canonical System placements/edit spaces did not survive durable encoding")
    old_numeric = b'{"$dict":{"budget":1,"segments":{"$tuple":["A_1"]}}}'
    require(NUMERIC_TREE_CODEC.decode(old_numeric) == {"budget": 1, "segments": ("A_1",)},
            "Existing v1 numeric-tree records are unreadable")
    require(NUMERIC_TREE_CODEC.encode({"budget": 1, "segments": ("A_1",)}) == old_numeric,
            "Existing v1 numeric-tree encoding changed")
    data.persist((axis.index_map, measurement.values))
    receipt = {
        "task": "Astrolabe-8pm.2.1", "status": "PASS", "seed": 37,
        "complexes": {item.identity: [copy.identity.chain for copy in item.protomers]
                      for item in chemical.system.complexes},
        "leaf_kinds": sorted({item.value.kind for item in chemical.candidate.assignments}),
        "shared_segment": resolved[0].segment.name, "axis_residues": len(mapping["labels"]),
        "initial_fraction": fraction, "edited_fraction": sequence_residue_fraction(updated.scores, "A,A,B", "A"),
        "selected_axis_identity": resolved[0].record(),
        "rejections": {"partial_copy": partial_copy, "stale_mutator": stale, "unmapped_axis": bad_axis,
                       "stale_selector": stale_selector, "unsupported_sequence_chemical": chemistry,
                       "required_condition": required_condition, "unmapped_atom": unmapped_atom},
        "optional_condition": optional.condition_receipts[0].status,
        "review_fixes": {
            "durable_prepared_segment_type": type(restored_features["segments_per_template"]["A"][0]).__name__,
            "pore_prepared_active_branches": pore_branches,
            "stale_contribution_axes": [axis.kind for axis in stale_evidence.measurements[0].axes],
            "false_axis_rejection": false_axis_rejection,
            "stale_native_axes": [[axis.kind for axis in measurement.axes] for measurement in stale_native.measurements],
            "physical_ligand_sites": [f"{oxygen.complex}.{oxygen.chain}.{oxygen.position.name}"],
            "shared_atom_rejections": shared_atom_rejections,
            "selected_atom_rejection": selected_atom_rejection,
            "structure_ligand_kind": structure_context.by_chain["AB", "L"].kind,
        },
        "evidence": evidence.identity.digest, "edited_evidence": new_evidence.identity.digest,
        "limits": "CPU sequence control and constructed coordinate input; no native prediction, GPU, performance or recovery claim",
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    random.seed(37)
    np.random.seed(37)
    main()
