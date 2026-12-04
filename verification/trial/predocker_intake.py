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
from astrolabe.evaluators.utils import StandardScores
from astrolabe.mutators.ligandmpnn import LigandMPNNMutator
from astrolabe.mutators.structure_inputs import mutation_structure_input
from astrolabe.structure_processors.base import initialize_predockers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    global_config.init_const("out_dir", args.output.resolve())
    global_config.init_const("is_debug", False)
    global_config.init_const("named_files", {})
    global_config.init_const("segments", {})
    global_config.init_const("segment_manager", SegmentManager())
    protomers = {"A": Protomer("A", "ACDEFGHIKLMNP", "protein"),
                 "B": Protomer("B", "QRSTFGHIKTVWY", "protein")}
    global_config.init_const("protomers", protomers)
    global_config.set_variable("step", 1)
    initialize_predockers(OmegaConf.create({"predocker_terms": {"Prepare": {"_type": "all_alanine"}}}))
    mutator = LigandMPNNMutator(sequence_model_runner=None, predocker=["Prepare"])
    source = args.source.resolve(strict=True)
    scores = StandardScores(["AB", "BA"], {"AB": [0.9], "BA": [0.9]}, {"AB": source, "BA": source})
    runtime = {"ignored_complexes": ["BA"]}
    with mutation_structure_input(mutator, scores, runtime) as prepared:
        features = mutator.prepare_mutation_input(protomers, prepared, runtime)
        consumed = Path(features["AB"]["pdb_path"])
        if set(features) != {"AB"} or consumed == source or scores.complex_paths["AB"] != source:
            raise RuntimeError("MPNN did not consume the derived active coordinate")
        deliveries = prepared.derived_structures["AB"]
        if len(deliveries) != 1 or "BA" in prepared.derived_structures:
            raise RuntimeError("Predocker prepared an ignored assembly or advanced twice")
        report = {"source": str(source), "native_feature_pdb_path": str(consumed),
                  "delivery_receipt": str(deliveries[0].receipt), "prepared_assemblies": ["AB"],
                  "native_model_calls": 0}
    (args.output / "intake.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
