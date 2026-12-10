"""Revisit only the eight unresolved rows from 05_registry_presets.jsonl, without launching jobs."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

from omegaconf import OmegaConf, open_dict
from astrolabe.config.config_merge import merge_configs
from astrolabe.config.configuration import load_composed_config
from astrolabe.config.environment_plan import selected_configuration
from astrolabe.runtime.runtime_requirements import task_requirements

repo, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
fixture_source = "scripts/validation/sif_cli_execution_smoketest.py"
fixture = runpy.run_path(str(repo / fixture_source))
# Only real geometry and metadata inputs from the fixture, not its test runner,
# mock HOLE, fabricated scores, or archived predictions.
fixture["_write_channel_pdb"](output / "channel.pdb", screen=False)
(output / "mutable.txt").write_text("2-4\n")
(output / "spheres.pdb").write_text("\n".join([
    fixture["_pdb_atom"](i, "X", "SPH", "S", i, 6.0, 0., z, "C", record="HETATM", occupancy=r)
    for i, (z, r) in enumerate([(-10., 2.), (0., 1.), (10., 2.)], start=1)
] + ["END", ""]))
(output / "shared_hotspots.yaml").write_text("shared_hotspots: {}\n")


def build(stem, args):
    dump = output / (stem + ".yaml")
    cmd = [sys.executable, "-B", "-m", "astrolabe", "--config-dir", str(repo / "config"), *args,
           "--task-name", stem, "--out-dir", str(output / stem), "--dry-run", "--dump-config", str(dump)]
    with (output / (stem + ".log")).open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return OmegaConf.load(dump)


panel = repo / "examples/paper/inputs"
cases = [
    ("benchmark_multidomain_binder_v1", fixture_source + ":459",
     ["design", "multidomain-binder", "--variant", "af3", "--target-name", "smoke", "--binder-len", "8",
      "--target-seq", "ACDEFGHIKL", "--domain-indices", "1-2", "--domain-indices", "8-9"]),
    *[(stem, fixture_source + ":461; same explicit sequences and sites, variant=" + variant,
       ["design", "multitarget-binder", "--variant", variant, "--pair-name", "smoke",
        "--shared-hotspot-manifest", str(output / "shared_hotspots.yaml"), "--binder-len", "8",
        "--target-b-seq", "ACDE", "--target-c-seq", "FGHI", "--target-b-hotspots", "1", "--target-c-hotspots", "2"])
      for stem, variant in [("benchmark_multitarget_binder_dplm_v1", "dplm-protenix"),
                            ("benchmark_multitarget_binder_xinit_v1", "x-init-direct-dual-protenix")]],
    ("benchmark_channel_v1_refine", fixture_source + ":278-294,472",
     ["refine", "channel", "--structure", str(output / "channel.pdb"), "--protein-chain", "A",
      "--ligand-residue", "L:LIG:101", "--mutable-positions", str(output / "mutable.txt"),
      "--spheres", str(output / "spheres.pdb")]),
    ("paper/pseudo_c3", "examples/paper/inputs/assemblies/manifest.csv:2",
     panel / "assemblies/01_C3_seed2503_step024_input.yaml"),
    ("paper/single_target_control_archived", "original single-control overlay (metadata only)",
     panel / "protein/single_archived_il4.yaml"),
    ("rna_secondary_to_joint", "task-local threshold and joint_weight; no overlay", None),
    ("benchmark_binder_omni_optimize_refine", "template comments lines 6-10; original reference not bound", None),
]
# Not a recovered production reference. The template explicitly requests a
# user-supplied AB reference. Bind a *separate* illustrated case with the
# original portable ACGS/GASG pair and matching target-homology fixture.
interface = output / "interface_complex.pdb"
fixture["_write_protein_pdb"](interface, {"A": ("ALA", "CYS", "GLY", "SER"), "B": ("GLY", "ALA", "SER", "GLY")},
                              chain_offset_step=4.0)
homology = output / "target_homology.json"
homology.write_text(json.dumps({"name": "cli_interface_smoke", "sequences": [{"protein": {
    "id": ["B"], "sequence": "GASG", "unpairedMsa": "", "pairedMsa": "", "templates": []
}}]}))
cases.append(("benchmark_binder_omni_optimize_refine",
              fixture_source + ":244-277; illustrative reference binding, not a production input",
              {"seqs": {"A": "ACGS", "B": "+GASG"}, "homologies": {"B": str(homology) + ":B"},
               "task_name": "public_pair_reference", "out_dir": str(output / "reference"),
               "named_files": {"reference_complex": str(interface)},
               "structure_references": {"reference_complex": {"file": "reference_complex", "oligo": "AB",
                   "chain_map": {"A": "A", "B": "B"}, "sequence_policy": "strict"}},
               "reference_selection": {"references": ["reference_complex"]}}))
for name, source, binding in cases:
    row = dict(template=name, source=source)
    try:
        if isinstance(binding, list):
            row["builder_args"] = binding
            cfg = build(name, binding)
        else:
            cfg = load_composed_config(repo / "config" / (name + ".yaml"))
            if isinstance(binding, dict):
                row["binding"] = binding
                with open_dict(cfg):
                    cfg = merge_configs(cfg, OmegaConf.create(binding))
            elif binding:
                row["overlay"] = str(binding.relative_to(repo))
                cfg = merge_configs(cfg, OmegaConf.load(binding))
            if name == "paper/pseudo_c3":
                p = (binding.parent / cfg.paper_protocol.reference_structure).resolve(strict=True)
                cfg.paper_protocol.reference_structure = str(p)
        raw = selected_configuration(cfg)
        req = task_requirements(raw, inspect_installation=False)
        row.update(status="resolved", pyrosetta="pyrosetta" in req["required_imports"],
                   selectors=sorted({x["backend"] for x in req["selector_backends"]}),
                   stages=list(raw["stages"]), active_losses=req["loss_types"])
    except Exception as exc:
        row.update(status="unresolved", error=f"{type(exc).__name__}: {exc}")
    print("PLAN " + json.dumps(row), flush=True)
