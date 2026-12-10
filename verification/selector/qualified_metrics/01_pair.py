"""CPU coordinate qualification; see docs/thirdparty_tool_replace_rosetta.md."""
import argparse
import json
import random
import sys
import time
from pathlib import Path


def inputs(source, directory):
    """Fixed geometry controls, not independent biological samples."""
    lines = source.read_text().splitlines()
    for index, dx in enumerate((0, 6, 24, -6)):
        records = []
        for line in lines:
            if line.startswith("ATOM  "):
                if line[21] == "B":
                    line = line[:30] + f"{float(line[30:38]) + dx:8.3f}" + line[38:]
                records.append(line)
        if not records:
            raise ValueError("Missing 1AAR ATOM records")
        (directory / f"{index}.pdb").write_text("\n".join(records + ["END", ""]))


def measure(arm, files, workspace):
    started = time.perf_counter()
    from astrolabe.core import global_config
    from astrolabe.evaluators.scores import Scores, ScoreArtifacts
    from astrolabe.evaluators.utils import ComplexPoses
    from astrolabe.losses.base import LossEngine
    from astrolabe.selectors.selection import SelectionContext
    from astrolabe.selectors.utils import select

    random.seed(17)
    global_config.runtime_resources.out_dir = workspace
    if arm == "baseline":
        import pyrosetta
        from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized
        ensure_pyrosetta_initialized(pyrosetta, "-mute all -constant_seed -jran 17")
    metric = "com_distance" if arm == "baseline" else "protein_ca_centroid_distance"
    engine = LossEngine({"loss_terms": {"distance": {"_type": metric, "buried_protomer": "chain:A"}}})
    engine.setup("distance", None, None)
    rows = []
    for path in files:
        request = time.perf_counter()
        data = Scores(["AB"], artifacts=ScoreArtifacts(structures={"AB": path}))
        if arm == "baseline":
            data.artifacts.poses = ComplexPoses.construct_complex_poses(data)
        value, _ = engine.compute_loss(data, {})
        context = SelectionContext.from_structures({"AB": path})
        selection = select("interface(8.0, mode='ca')", context, identity="complex")
        rows.append({"input": path.name, "distance_A": float(value),
                     "mask": sorted((site.chain, site.position) for site in selection.sites),
                     "request_s": time.perf_counter() - request,
                     "elapsed_s": time.perf_counter() - started})
    print(json.dumps({"arm": arm, "pyrosetta_loaded": "pyrosetta" in sys.modules, "rows": rows}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "baseline", "candidate"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "prepare":
        inputs(args.files[0], args.directory)
    else:
        measure(args.mode, args.files, args.directory)
