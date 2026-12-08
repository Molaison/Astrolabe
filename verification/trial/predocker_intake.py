"""Read real LigandMPNN features after the common CPU Predocker boundary.

The native sequence model is deliberately not loaded; this verifies the actual
coordinate input and assembly filtering, separately from model qualification.
"""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.core.protomer_config_parser import ParsedFile
from astrolabe.evaluators.utils import ComplexPoses, StandardScores
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.proteinmpnn import MultistateProteinMPNNMutator
from astrolabe.mutators.random_substitution import RandomSubstitutionMutator
from astrolabe.mutators.structure_inputs import mutation_structure_input
from astrolabe.structure_processors.base import initialize_predockers, run_nested_predocker_on_scores


def multistate_intake(protomers, source):
    protomers["C"] = Protomer("C", protomers["B"].sequence, "protein")
    reference_ac = Path(global_config.out_dir) / "reference-AC.pdb"
    with source.open(encoding="utf-8") as original, reference_ac.open("w", encoding="utf-8") as extended:
        for line in original:
            if line.startswith(("ATOM  ", "HETATM")) and line[21:22] == "B":
                extended.write(line[:21] + "C" + line[22:])
            extended.write(line)
    global_config.named_files["intake_AB"] = ParsedFile(str(source))
    global_config.named_files["intake_AC"] = ParsedFile(str(reference_ac))
    from astrolabe.config.structure_references import StructureReferences

    global_config.init_const("structure_references", StructureReferences({
        "positive_reference": {
            "file": "intake_AB", "chain_map": {"A": "A", "B": "B"},
            "oligo": "AB",
        },
        "negative_reference": {
            "file": "intake_AC", "chain_map": {"A": "A", "C": "C"},
            "oligo": "AC",
        },
    }))
    names = ["AB", "AC", "BA", "AD"]
    paths = {name: source for name in names}
    paths["AC"] = reference_ac
    scores = StandardScores(names, {name: [0.9] for name in names}, paths)
    runtime = {"oligo": ["AB", "AC", "BA"], "ignored_complexes": ["BA"],
               "negative_design_complexes": ["AC"]}
    mutator = MultistateProteinMPNNMutator(
        sequence_model_runner=None, predocker=["Prepare"],
        supplemental_structures=["positive_reference", "negative_reference"],
    )
    with mutation_structure_input(mutator, scores, runtime) as prepared:
        features = mutator.prepare_mutation_input(protomers, prepared, runtime)
        if set(features) != {"AB", "AC"} or set(prepared.derived_structures) != {"AB", "AC"}:
            raise RuntimeError("Multistate preparation did not match the consuming states")
        consumed = {}
        for name, feature in features.items():
            path = Path(feature["pdb_path"])
            record, = prepared.derived_structures[name]
            supplemental, = feature["supplemental_inputs"]
            supplement_path = Path(supplemental["features"]["pdb_path"])
            if (path == source or path != record.output_path or supplement_path == source
                    or feature["_multistate_beta"] != (-1.0 if name == "AC" else 1.0)):
                raise RuntimeError(f"{name}: consumed an unprepared or incorrectly signed state")
            pose = ComplexPoses.construct_complex_poses(
                StandardScores(names=[name], plddt={}, complex_paths={name: path})
            ).poses[name]
            if set(pose.sequence()) != {"A"}:
                raise RuntimeError(f"{name}: delivered coordinate is not AllAlanine")
            consumed[name] = {"pdb_path": str(path), "beta": feature["_multistate_beta"],
                              "supplemental_path": str(supplement_path), "sequence": pose.sequence(),
                              "delivery_receipt": str(record.receipt)}
        if (scores.complex_paths != paths or scores.derived_structures
                or scores.plddt != {name: [0.9] for name in names}):
            raise RuntimeError("Preparation mutated original Evaluator evidence")
    return {"states": consumed, "prepared_assemblies": ["AB", "AC"],
            "ignored_or_out_of_stage": ["BA", "AD"], "native_model_calls": 0}


def serialize_exclusions(value):
    return {
        "excluded_pos_per_proto": {
            protomer: list(positions)
            for protomer, positions in value["excluded_pos_per_proto"].items()
        },
        "segments_per_template": {
            protomer: [segment.name for segment in segments]
            for protomer, segments in value["segments_per_template"].items()
        },
    }


def surface_intake(protomers, source):
    scores = StandardScores(["AB"], {"AB": [0.9]}, {"AB": source})
    scores.complex_poses = ComplexPoses.construct_complex_poses(scores)
    original_poses = scores.complex_poses
    mutator = RandomSubstitutionMutator(
        mutation_method="sample", select_positions="random",
        # The extended CPU fixture discriminates Gly from Ala at 80 A^2;
        # at 40 A^2 both views select every site and cannot detect stale poses.
        position_selector="legacy_surface(core_cutoff=20, surface_cutoff=80)", predocker=["Prepare"],
    )
    stale = mutator.prepare_mutation_input(protomers, scores, {})
    direct = run_nested_predocker_on_scores(["Prepare"], scores)
    if direct.complex_poses is not None:
        raise RuntimeError("Direct Predocker entry retained stale poses")
    with mutation_structure_input(mutator, scores, {}) as prepared:
        observed = mutator.prepare_mutation_input(protomers, prepared, {})
        rebuilt = prepared.clone()
        rebuilt.complex_poses = ComplexPoses.construct_complex_poses(prepared)
        expected = mutator.prepare_mutation_input(protomers, rebuilt, {})
        if observed != expected or observed == stale:
            raise RuntimeError(f"Surface exclusions do not discriminate delivered and stale poses: "
                               f"observed={observed!r}, rebuilt={expected!r}, stale={stale!r}")
        if (scores.complex_poses is not original_poses or scores.complex_paths["AB"] != source
                or scores.plddt != {"AB": [0.9]} or scores.derived_structures
                or set(original_poses.poses["AB"].sequence()) == {"A"}):
            raise RuntimeError("Original Evaluator pose/path evidence changed")
        result = {"delivered_path": str(prepared.complex_paths["AB"]),
                  "original_sequence": original_poses.poses["AB"].sequence(),
                  "delivered_sequence": rebuilt.complex_poses.poses["AB"].sequence(),
                  "stale_exclusions": serialize_exclusions(stale),
                  "observed_exclusions": serialize_exclusions(observed),
                  "rebuilt_exclusions": serialize_exclusions(expected), "native_model_calls": 0}
    # A selected subset must not reintroduce the original poses during merge.
    mixed = StandardScores(["AB", "BA"], {"AB": [0.9], "BA": [0.9]}, {"AB": source, "BA": source})
    mixed.complex_poses = ComplexPoses.construct_complex_poses(mixed)
    mixed_poses = mixed.complex_poses
    with mutation_structure_input(mutator, mixed, {"ignored_complexes": ["BA"]}) as prepared:
        if (prepared.complex_poses is not None or set(prepared.derived_structures) != {"AB"}
                or prepared.complex_paths["AB"] == source or prepared.complex_paths["BA"] != source):
            raise RuntimeError("Partial assembly merge retained stale poses")
        observed = mutator.prepare_mutation_input(protomers, prepared, {})
        rebuilt = prepared.clone()
        rebuilt.complex_poses = ComplexPoses.construct_complex_poses(prepared)
        expected = mutator.prepare_mutation_input(protomers, rebuilt, {})
        if (observed != expected or set(rebuilt.complex_poses.poses["AB"].sequence()) != {"A"}
                or rebuilt.complex_poses.poses["BA"].sequence() != mixed_poses.poses["BA"].sequence()
                or mixed.complex_poses is not mixed_poses
                or mixed.complex_paths != {"AB": source, "BA": source} or mixed.derived_structures):
            raise RuntimeError("Partial merge did not rebuild the delivered coordinate view")
        result["partial_merge_invalidated"] = True
        result["partial_merge_exclusions"] = serialize_exclusions(observed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=("ligand", "multistate", "surface"), default="ligand")
    args = parser.parse_args()
    args.output.mkdir()
    source = args.source.resolve(strict=True)
    global_config.init_const("out_dir", args.output.resolve())
    global_config.init_const("is_debug", False)
    global_config.init_const("named_files", {})
    global_config.init_const("segments", {})
    global_config.init_const("segment_manager", SegmentManager())
    if args.case == "multistate":
        parsed_source = ParsedFile(str(source))
        protomers = {name: Protomer(name, parsed_source[name][1], "protein")
                     for name in ("A", "B")}
    else:
        protomers = {"A": Protomer("A", "ACDEFGHIKLMNP", "protein"),
                     "B": Protomer("B", "QRSTFGHIKTVWY", "protein")}
    global_config.init_const("protomers", protomers)
    global_config.set_variable("step", 1)
    initialize_predockers(OmegaConf.create({"predocker_terms": {"Prepare": {"_type": "all_alanine"}}}))
    if args.case != "ligand":
        import pyrosetta
        from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized

        ensure_pyrosetta_initialized(pyrosetta, "-mute all -constant_seed -jran 17")
        function = multistate_intake if args.case == "multistate" else surface_intake
        report = {"source": str(source), "case": args.case, **function(protomers, source)}
        (args.output / "intake.json").write_text(json.dumps(report, indent=2, default=int) + "\n")
        print(json.dumps(report, default=int), flush=True)
        return
    mutator = LigandMPNNMutator(sequence_model_runner=None, predocker=["Prepare"])
    names = ["AB", "BA", "AC"]
    scores = StandardScores(names, {name: [0.9] for name in names}, {name: source for name in names})
    runtime = {"ignored_complexes": ["BA"], "negative_design_complexes": ["AC"]}
    with mutation_structure_input(mutator, scores, runtime) as prepared:
        features = mutator.prepare_mutation_input(protomers, prepared, runtime)
        consumed = Path(features["AB"]["pdb_path"])
        if set(features) != {"AB"} or consumed == source or scores.complex_paths["AB"] != source:
            raise RuntimeError("MPNN did not consume the derived active coordinate")
        deliveries = prepared.derived_structures["AB"]
        if len(deliveries) != 1 or set(prepared.derived_structures) != {"AB"}:
            raise RuntimeError("Predocker prepared an ignored assembly or advanced twice")
        report = {"source": str(source), "native_feature_pdb_path": str(consumed),
                  "delivery_receipt": str(deliveries[0].receipt), "prepared_assemblies": ["AB"],
                  "excluded_assemblies": ["BA", "AC"],
                  "native_model_calls": 0}
    (args.output / "intake.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
