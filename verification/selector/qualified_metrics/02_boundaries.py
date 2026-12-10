"""Registered-selector comparisons and genuine failure controls (no inference)."""
import json
import os
from tempfile import TemporaryDirectory
import shutil
import sys
from pathlib import Path

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.evaluators.scores import Scores, ScoreArtifacts
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.losses.base import LossEngine
from astrolabe.selectors.selection import SelectionContext
from astrolabe.selectors.utils import select


def report(label, action):
    try:
        value = action()
        row = {"label": label, "value": value}
    except Exception as exc:
        row = {"label": label, "error": type(exc).__name__, "message": str(exc)}
    print("RECEIPT " + json.dumps(row), flush=True)


def loss(kind, source, **options):
    engine = LossEngine({"loss_terms": {"m": {"_type": kind, **options}}})
    engine.setup("m", None, None)
    return float(engine.compute_loss(Scores(["AB"], artifacts=ScoreArtifacts(structures={"AB": source})), {})[0])


root, ca_only = map(Path, sys.argv[1:])
path = root / "0.pdb"
global_config.runtime_resources.out_dir = root
global_config.runtime_resources.dssp_path = shutil.which("mkdssp")
report("DSSP executable", lambda: global_config.runtime_resources.dssp_path)
report("DSSP full backbone", lambda: loss("min_dssp_fractions", path, EHL_fractions="0.3,None,None"))
report("DSSP chain H", lambda: loss("secondary_structure_fraction", path, sse_type="H", included_protomers="A"))
report("DSSP CA-only", lambda: loss("min_dssp_fractions", ca_only, EHL_fractions="0.3,None,None"))
# Exercise discovery with ONLY the genuine mkdssp binary on PATH, not a
# simulated/error-producing binary. V4 rejects the historical -i/-o CLI.
with TemporaryDirectory() as directory:
    executable = global_config.runtime_resources.dssp_path
    Path(directory, "mkdssp").symlink_to(executable)
    saved_path = os.environ["PATH"]
    try:
        os.environ["PATH"] = directory
        global_config.runtime_resources.dssp_path = None
        report("mkdssp discovery without configured adapter", lambda: loss(
            "secondary_structure_fraction", path, sse_type="H", included_protomers="A"))
    finally:
        os.environ["PATH"] = saved_path
        global_config.runtime_resources.dssp_path = executable
report("protein centroid: water not protein", lambda: loss("protein_ca_centroid_distance", root / "1AAR.pdb", buried_protomer="A"))
report("prior to opt-in", lambda: {"torch": "torch" in sys.modules, "pyrosetta": "pyrosetta" in sys.modules})

import torch
report("scalar torch bool gate", lambda: LossEngine({}).eval_condition({"v": torch.tensor(True)}, "v"))
report("nonscalar torch bool gate", lambda: LossEngine({}).eval_condition({"v": torch.tensor([True, False])}, "v"))

import pyrosetta
from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized
ensure_pyrosetta_initialized(pyrosetta, "-mute all -constant_seed -jran 17")
print("ENV", sys.version, pyrosetta.version(), torch.__version__)
global_config.design_state.segment_manager = SegmentManager()
protomers = {chain.name: Protomer(chain.name, chain.sequence, "protein")
             for chain in SelectionContext.from_structures({"AB": path}).chains}
global_config.design_state.protomers = protomers
data = Scores(["AB"], artifacts=ScoreArtifacts(structures={"AB": path}))
data.artifacts.poses = ComplexPoses.construct_complex_poses(data)
context = SelectionContext.from_evaluation(data, protomers)
for expression in (
        "interface(8.0, mode='ca')", "interface(8.0, mode='ca', backend='rosetta')",
        "bfactor(10,25)", "bfactor(10,25,sequence_flank=1)",
        "bfactor(17,18,sequence_flank=1)", "bfactor(17,18,backend='rosetta')",
        "bfactor(10,25,sequence_flank=0,backend='rosetta')", "bfactor(10,25,backend='rosetta')",
        "surface(min_sasa=20)", "surface(backend='rosetta')",
        "interface(mode='buried_sasa',backend='biotite')", "interface(mode='buried_sasa',backend='rosetta')",
        "sse('H')", "surface_high_sap(threshold=1.0)", "buried_unsat()"):
    report(expression, lambda: sorted((s.chain, s.position) for s in select(expression, context, identity="chain").sites))

# Bound the residue-wise native BUNS filter to six residues. This is an
# execution/control fixture, not a buried-polar benchmark or a new molecule.
with TemporaryDirectory() as directory:
    small = Path(directory, "six.pdb")
    small.write_text("\n".join(line for line in path.read_text().splitlines()
                               if line.startswith("ATOM  ") and int(line[22:26]) <= 3) + "\nEND\n")
    data = Scores(["AB"], artifacts=ScoreArtifacts(structures={"AB": small}))
    data.artifacts.poses = ComplexPoses.construct_complex_poses(data)
    global_config.design_state.segments = {}
    global_config.design_state.segment_manager = SegmentManager()
    small_protomers = {c.name: Protomer(c.name, c.sequence, "protein")
                       for c in SelectionContext.from_structures({"AB": small}).chains}
    context = SelectionContext.from_evaluation(data, small_protomers)
    report("six residues strict BUNS", lambda: sorted((s.chain, s.position) for s in select(
        "buried_unsat(backend='rosetta',method='filter')", context, identity="chain").sites))
