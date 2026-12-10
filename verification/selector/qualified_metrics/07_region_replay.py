"""Run CPU metric requests on the 1AAR files from 01_pair.py (no prediction)."""
import json
from pathlib import Path
import sys
from time import perf_counter

start = perf_counter()
from astrolabe.core import global_config
from astrolabe.evaluators.scores import ScoreArtifacts, Scores
from astrolabe.evaluators.utils import ComplexPoses
from astrolabe.losses.base import LossEngine

arm, mode, raw = sys.argv[1:]
root = Path(raw)
global_config.runtime_resources.out_dir = root


def region(expression):
    return {"identity": "complex", "source": "evaluation", "expression": expression}


def measure(data, settings):
    engine = LossEngine({"loss_terms": {"m": settings}})
    engine.setup("m", None, None)
    return float(engine.compute_loss(data, {})[0])


orig = (root / "0.pdb").read_text().splitlines()
if mode == "prepare":
    far = [(l[:30] + f"{float(l[30:38])+100:8.3f}" + l[38:])
           if l.startswith("ATOM") and l[21] == "B" else l for l in orig]
    (root / "far.pdb").write_text("\n".join(far) + "\n")
    extra = [l[:21] + "C" + l[22:30] + f"{float(l[30:38])+30:8.3f}" + l[38:]
             for l in orig if l.startswith("ATOM") and l[21] == "B" and int(l[22:26]) <= 4]
    (root / "group.pdb").write_text("\n".join([*orig[:-1], "TER", *extra, "END", ""]))
    sys.exit()

if mode == "biotite-api":
    import gemmi
    import numpy as np
    import biotite
    from biotite.structure import sasa
    from biotite.structure.io import load_structure

    for file in ("0.pdb", "1.pdb", "far.pdb"):
        atoms = load_structure(root / file, model=1)
        areas = {}
        for label in ("A", "B", "AB"):
            array = atoms[np.isin(atoms.chain_id, list(label))]
            radii = np.array([gemmi.Element(e).vdw_r for e in array.element], dtype=np.float32)
            areas[label] = float(sasa(array, probe_radius=1.4, ignore_ions=False, point_number=512,
                                      point_distr="Fibonacci", vdw_radii=radii).sum(dtype=np.float64))
        print("RECEIPT " + json.dumps(dict(file=file, version=biotite.__version__, areas=areas,
              value=areas["A"] + areas["B"] - areas["AB"], unit="angstrom^2")), flush=True)
    sys.exit()

if arm == "baseline":
    import pyrosetta
    from astrolabe.utils.pyrosetta_init import ensure_pyrosetta_initialized
    ensure_pyrosetta_initialized(pyrosetta, "-mute all -constant_seed -jran 17")

roi_metric = "com_distance" if arm == "baseline" else "protein_ca_centroid_distance"
left = region('positions("2-5", chain="A")')
right = region('positions("20-25", chain="B")')
requests = []
if mode == "roi":
    for file in ("0.pdb", "1.pdb", "far.pdb", "group.pdb"):
        assembly = "ABC" if file == "group.pdb" else "AB"
        right_group = (region(right["expression"] + ' | positions("1-3", chain="C")')
                       if assembly == "ABC" else right)
        requests.append((file, assembly, dict(_type=roi_metric, buried_protomer="A",
                                              left=left, right=right_group)))
elif mode == "area":
    metric = "bindcraft_interface_dSASA" if arm == "baseline" else "biotite_interface_delta_sasa"
    for file in ("0.pdb", "1.pdb", "far.pdb"):
        requests.append((file, "AB", dict(_type=metric, chain_a="A", chain_b="B")))
elif mode == "sc-cms" and arm == "baseline":
    # Different native observables, no equivalence or speed comparison.
    for file in ("0.pdb", "1.pdb"):
        requests.extend((file, "AB", settings) for settings in [
            dict(_type="protomer_shape_complementarity", protomer_a="A", protomer_b="B", strict=True),
            dict(_type="contact_molecular_surface", protomer_a="A", protomer_b="B"),
            dict(_type="contact_molecular_surface", protomer_a="B", protomer_b="A"),
            dict(_type="contact_molecular_surface_norm", protomer_a="A", protomer_b="B"),
        ])
elif mode == "controls" and arm == "candidate":
    requests = [
        ("group.pdb", "ABC", dict(_type=roi_metric, left=region('positions("1-3", chain="C") | positions("20-25", chain="B")'), right=left)),
        ("0.pdb", "AB", dict(_type=roi_metric, left=left, right=left)),
        ("0.pdb", "AB", dict(_type=roi_metric, buried_protomer="A", left=right, right=left)),
        ("0.pdb", "AB", dict(_type=roi_metric, left=left)),
        ("0.pdb", "AB", dict(_type=roi_metric, left=left, right=dict(right, identity="chain"))),
        ("0.pdb", "AB", dict(_type=roi_metric, buried_protomer="A")),
        ("0.pdb", "AB", dict(_type=roi_metric, left=region("False"), right=right)),
        ("0.pdb", "AB", dict(_type="biotite_interface_delta_sasa", chain_a="B", chain_b="A")),
        ("0.pdb", "AB", dict(_type="biotite_interface_delta_sasa", chain_a="A", chain_b="A")),
        ("0.pdb", "AB", dict(_type="biotite_interface_delta_sasa", chain_a="A", chain_b="C")),
    ]
else:
    raise ValueError((arm, mode))
for file, assembly, settings in requests:
    begin = perf_counter()
    data = Scores([assembly], artifacts=ScoreArtifacts(structures={assembly: root / file}))
    if arm == "baseline" and mode in {"roi", "sc-cms"}:
        data.artifacts.poses = ComplexPoses.construct_complex_poses(data)
    row = dict(file=file, assembly=assembly, method=arm, mode=mode, settings=settings)
    try:
        row["value"] = measure(data, settings)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    print("RECEIPT " + json.dumps(dict(row, seconds=perf_counter()-begin, elapsed=perf_counter()-start,
                                       pyrosetta_loaded="pyrosetta" in sys.modules)), flush=True)
