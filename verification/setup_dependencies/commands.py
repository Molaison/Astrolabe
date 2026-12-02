"""Bounded verification of Astrolabe's public setup command dependency routing."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from dataclasses import dataclass, field
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


# Independent ownership inventory at bfad591. One argparse leaf can have
# multiple spellings. A legacy rewrite instead precedes argparse entirely.
CORE = """
profile report
profile compare
paper list
paper show
paper prepare-inputs
paper collect
paper analyze scores
paper analyze ligand-rank
paper analyze sensitivity
paper analyze ddg
paper analyze agreement
paper analyze two-state
paper analyze cre
paper analyze rna
setup
doctor
demo
daemon backends
daemon status
daemon stop
completion bash
completion zsh
completion complete
posthoc collect
posthoc filter
posthoc prune
posthoc report
posthoc refold-export
config wizard
config scaffold
config compose
env wizard
env doctor
""".strip().splitlines()

COMPOSES = """
run
paper run
bench-binder-v1-4
bench-idr-binder-v1
bench-peptide-binder-v1
bench-aptamer-v1
bench-antibody-v1
design ph-binder
design protein-binder
design idr-binder
design multidomain-binder
design oligomer
design multitarget-binder
design peptide
design aptamer
design dna-aptamer
design antibody
design ligand-binder
design cid-generate
refine-oligomer-v3
refine binder
refine ligand
refine ligand-pocket
refine channel
refine oligomer
bench-pseudocycle-v1
bench-tandem-repeat-v1
refine-heterooligomer-v1
""".strip().splitlines()

RESOLVERS = {
    "paper baseline": "paper._baseline_requirements",
    "daemon serve": "daemon_cli._serve_requirements",
    "experimental candidate-batch": "cli._candidate_batch_requirements",
    "design vdm-library build": "cli._vdm_library_requirements",
    "design vdm-library inspect": "cli._vdm_library_requirements",
    "design vdm-library missing-originals": "cli._vdm_library_requirements",
    "refine interface": "cli._refine_interface_requirements",
    "posthoc ph-batch": "cli._ph_batch_requirements",
    "posthoc hipae-screen": "cli._hipae_requirements",
    "posthoc propose-proteinmpnn": "cli._hipae_requirements",
    "posthoc proteinmpnn-refold-inputs": "cli._hipae_requirements",
    "posthoc compare-hipae": "cli._hipae_requirements",
    "posthoc summarize-hipae-rounds": "cli._hipae_requirements",
    "posthoc proton-parity": "cli._proton_parity_requirements",
    "posthoc proton-states": "cli._proton_states_requirements",
    "posthoc channel-screen": "cli._channel_screen_requirements",
    "posthoc refold": "cli._refold_requirements",
    "posthoc refold-run": "cli._refold_requirements",
}

ALIASES = {
    "design vdm-library extract": "design vdm-library build",
    "design binder": "design protein-binder",
    "design peptide-binder": "design peptide",
    "design ligand": "design ligand-binder",
    "design cid": "design cid-generate",
    "posthoc refold-prepare": "posthoc refold-export",
    "posthoc refold-predict": "posthoc refold-run",
}

REWRITES = {
    "posthoc refold export": "posthoc refold-export",
    "posthoc refold prepare": "posthoc refold-export",
    "posthoc refold run": "posthoc refold-run",
    "posthoc refold predict": "posthoc refold-run",
}

OWNERS = dict.fromkeys(CORE, "cli_command_definitions.core_requirements")
OWNERS.update(dict.fromkeys(COMPOSES, "run-config capture"))
OWNERS.update(RESOLVERS)


def _leaves(parser, prefix=()):
    children = {
        name: child
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for name, child in action.choices.items()
    }
    if not children:
        yield " ".join(prefix), parser
    for name, child in children.items():
        yield from _leaves(child, (*prefix, name))


def _minimal_arguments(parser):
    """Generate one syntactic witness. Path values are placeholders for parsing."""
    required = {
        action
        for group in parser._mutually_exclusive_groups
        if group.required
        for action in group._group_actions[:1]
    }
    arguments = []
    for action in parser._actions:
        positional = not action.option_strings
        if positional:
            if action.nargs in ("?", "*", argparse.REMAINDER):
                continue
        elif action.required or action in required:
            arguments.append(action.option_strings[0])
        else:
            continue
        count = action.nargs if isinstance(action.nargs, int) else 1
        if count:
            value = next(iter(action.choices)) if action.choices else (
                "1" if action.type in (int, float) else "verification-input"
            )
            arguments.extend([str(value)] * count)
    return arguments


def _owner(defaults):
    resolver = defaults.get("_requirements_resolver")
    composes = defaults.get("_composes_run_config", False)
    if callable(resolver) and not composes:
        return f"{resolver.__module__.removeprefix('astrolabe.')}.{resolver.__name__}"
    if resolver is None and composes:
        return "run-config capture"
    return None


def _register_routes(cli, root):
    leaves = dict(_leaves(cli._build_parser()))
    rewritten = {" ".join(source): " ".join(target) for source, target in cli.LEGACY_COMMAND_REWRITES}
    source_routes = {name: leaf.prog.removeprefix("astrolabe ") for name, leaf in leaves.items()}
    expected = {name: name for name in OWNERS}
    expected.update(ALIASES)
    findings = []
    records = []
    if source_routes != expected or rewritten != REWRITES:
        findings.append({
            "id": "commands.public-route-inventory",
            "message": "The public argparse leaves, aliases or legacy rewrite routes changed.",
            "routes": _map_differences(expected, source_routes),
            "legacy_rewrites": _map_differences(REWRITES, rewritten),
        })
    for name, canonical in sorted((source_routes | rewritten).items()):
        leaf = leaves.get(canonical, leaves.get(name))
        kind = "leaf"
        if name in rewritten:
            kind = "legacy rewrite"
        elif name != canonical:
            kind = "argparse alias"
        record = {
            "route": name,
            "canonical": canonical,
            "kind": kind,
            "checks": ["registration", "argument parsing"],
            "expected_owner": OWNERS.get(canonical),
        }
        records.append(record)
        report_id = f"commands.registration.{name.replace(' ', '-')}"
        if leaf is None:
            findings.append({"id": report_id, "message": "Legacy rewrite target has no argparse leaf.", **record})
            continue
        prefix = ["--debug", "--config-dir", str(root / "config")] if name in rewritten else []
        arguments = [*prefix, *name.split(), *_minimal_arguments(leaf)]
        record["arguments"] = arguments
        stderr = StringIO()
        try:
            with redirect_stderr(stderr):
                parsed = vars(cli._parse_command_for_requirements(arguments))
        except (SystemExit, ValueError) as exc:
            findings.append({
                "id": report_id, "message": "The CLI dependency parser rejected its argument witness.",
                "exit": str(exc), "stderr": stderr.getvalue(), **record,
            })
            continue
        record["owner"] = _owner(parsed)
        if (
            not record["owner"]
            or record["owner"] != record["expected_owner"]
            or parsed.get("_command_name") != leaf.prog
            or not callable(parsed.get("_handler"))
            or parsed["_handler"] is not leaf._defaults.get("_handler_registered")
        ):
            findings.append({
                "id": report_id, "message": "The parsed route did not reach its registered dependency owner.",
                "parsed_command": parsed.get("_command_name"), **record,
            })
    return leaves, records, findings


def _map_differences(expected, observed):
    return {
        key: {"expected": expected.get(key), "observed": observed.get(key)}
        for key in sorted(expected.keys() | observed.keys())
        if expected.get(key) != observed.get(key)
    }


@dataclass(frozen=True)
class PlanCase:
    id: str
    route: str
    arguments: tuple[str, ...] = ()
    software_roots: tuple[str, ...] = ()
    configuration_count: int = 0
    python_extras: tuple[str, ...] = ()
    required_commands: dict[str, str] = field(default_factory=dict)
    required_paths: dict[str, str] = field(default_factory=dict)
    manual: bool = False
    attached_services: tuple[dict[str, str], ...] = ()
    env_keys: dict[str, bool] = field(default_factory=dict)
    global_args: tuple[str, ...] = ()
    installer_args: tuple[str, ...] = ()


def _fixture(directory, name, value):
    path = directory / name
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    return str(path)


def _interface_fixture(directory):
    # Two identical cases exercise per-input config capture. Each has four Ala
    # residues in chain A and four Gly in chain B, with backbone atoms in contact.
    lines = []
    for chain, residue, y in (("A", "ALA", 0), ("B", "GLY", 4)):
        for index in range(1, 5):
            for offset, atom in enumerate(("N", "CA", "C", "O")):
                x = index * 3.8 + offset
                lines.append(
                    f"ATOM  {len(lines) + 1:5d} {atom:>4} {residue} {chain}{index:4d}    "
                    f"{x:8.3f}{y:8.3f}{0:8.3f}{1:6.2f}{0:6.2f}          {atom[0]:>2}"
                )
    cases = directory / "interface"
    cases.mkdir()
    for name in ("first.pdb", "second.pdb"):
        (cases / name).write_text("\n".join([*lines, "END", ""]), encoding="ascii")
    homology = _fixture(directory, "target.json", {
        "sequences": [{"protein": {"id": "B", "sequence": "GGGG", "unpairedMsa": ">target\nGGGG\n"}}],
    })
    return ("--input", str(cases), "--target-homology", homology, "--out-dir", "interface-output")


def _sequence_preset_cases():
    task = ("--task-name", "verification", "--out-dir", "preset-output")
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    target = ("--target-seq", sequence)
    binder = ("--binder-len", "12-14", *target)
    peptide = ("--peptide-len", "8-10", *target)
    aptamer = ("--aptamer-len", "12-14", *target)
    repeat = ("--unit-len", "12-14", "--copies", "2")
    refine = ("--seq", sequence, "--copies", "2")
    ligand = ("--protein-len", "12-14", "--ligand", "ATP")
    cid = ("--protein-a-len", "12-14", "--protein-b-len", "12-14", "--ligand", "ATP")
    for routes, arguments, roots in (
        (("bench-binder-v1-4", "design protein-binder", "design binder"), binder,
         ("protenix", "dplm", "ligandmpnn", "dssp", "gemmi", "pyrosetta")),
        (("bench-idr-binder-v1", "design idr-binder"), binder,
         ("protenix", "alphafold3", "dplm", "ligandmpnn", "dssp", "gemmi", "pyrosetta")),
        (("bench-peptide-binder-v1", "design peptide", "design peptide-binder"), peptide,
         ("protenix", "ligandmpnn", "gemmi", "pyrosetta")),
        (("bench-aptamer-v1", "design aptamer", "design dna-aptamer"), aptamer, ("alphafold3", "nampnn")),
        (("bench-pseudocycle-v1", "bench-tandem-repeat-v1"), repeat, ("alphafold3", "ligandmpnn", "dplm")),
        (("design oligomer",), ("--shape", "C2", "--protein-len", "12-14"),
         ("alphafold2", "dplm", "ligandmpnn", "rpxdock", "dssp", "gemmi")),
        (("refine oligomer", "refine-oligomer-v3"), refine, ("alphafold3", "ligandmpnn", "esm3", "dssp", "pyrosetta")),
        (("refine-heterooligomer-v1",), (*refine, "--interface", "4-8"), ("alphafold3", "ligandmpnn", "dplm")),
        (("design ligand", "design ligand-binder"), ligand,
         ("protenix", "alphafold3", "dplm", "ligandmpnn", "autodock-vina", "rosetta", "dssp", "pyrosetta", "dalphaball")),
        (("design cid", "design cid-generate"), cid,
         ("alphafold3", "ligandmpnn", "autodock-vina", "dplm", "rosetta", "pyrosetta", "dalphaball")),
    ):
        for route in routes:
            yield PlanCase(f"preset-{route.replace(' ', '-')}", route, (*task, *arguments), roots, 1)


def _multitarget_preset_cases(root, fixtures):
    task = ("--task-name", "verification", "--out-dir", "preset-output", "--binder-len", "12-14")
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    yield PlanCase(
        "preset-multidomain", "design multidomain-binder",
        (*task, "--variant", "af3", "--target-name", "synthetic", "--target-seq", sequence,
         "--domain-indices", "1-8", "--domain-indices", "10-18"),
        ("protenix", "alphafold3", "dplm", "ligandmpnn", "dssp", "gemmi", "pyrosetta"), 1,
    )
    hotspots = _fixture(fixtures, "hotspots.json", {"B": [2, 3], "C": [3, 4]})
    yield PlanCase(
        "preset-multitarget", "design multitarget-binder",
        (*task, "--variant", "dplm-protenix", "--pair-name", "synthetic", "--shared-hotspot-manifest", hotspots,
         "--target-b-seq", sequence, "--target-c-seq", sequence,
         "--target-b-hotspots", "2-3", "--target-c-hotspots", "3-4"),
        ("protenix", "dplm", "ligandmpnn", "dssp", "usalign", "gemmi", "pyrosetta"), 1,
    )
    archived_inputs = _fixture(fixtures, "archived-dual-target.json", {
        "seqs": {"B": "+" + sequence, "C": "+" + sequence[::-1]},
        "homologies": {
            "B": {"unpairedMsa": f">query\n{sequence}\n"},
            "C": {"unpairedMsa": f">query\n{sequence[::-1]}\n"},
        },
    })
    yield PlanCase(
        "paper-archived-dual-target-checkpoints", "paper run",
        ("dual-target-af3-archived", "--config-env", "env", "--inputs", archived_inputs,
         "--out-dir", "preset-output"),
        ("alphafold3", "ligandmpnn", "dplm", "dssp", "usalign", "gemmi", "pyrosetta"), 1,
    )
    yield PlanCase(
        "preset-ph-binder", "design ph-binder",
        ("--task", "container_protenix_smoke", "--protocol", str(root / "examples/03_ph_binder.protocol.yaml")),
        ("protenix", "vdm_pair", "proton_pottsmpnn", "gemmi", "biotite"), 1,
    )


def _structure_preset_cases(fixtures):
    structure = fixtures / "interface" / "first.pdb"
    task = ("--task-name", "verification", "--out-dir", "preset-output")
    yield PlanCase(
        "preset-refine-binder", "refine binder",
        (*task, "--structure", str(structure), "--target-chain", "B", "--binder-chains", "A"),
        ("alphafold3", "ligandmpnn", "gemmi", "pyrosetta"), 1,
    )
    ligand_structure = fixtures / "covalent.pdb"
    structure_lines = structure.read_text(encoding="ascii").splitlines()
    ligand_atom = "HETATM   33  C1  LIG C   1       3.000   1.000   0.000  1.00 20.00           C"
    ligand_structure.write_text(
        "\n".join([*structure_lines[:-1], ligand_atom, "CONECT    1   33", "END", ""]), encoding="ascii",
    )
    ligand_input = (*task, "--structure", str(ligand_structure), "--protein-chain", "A")
    ligand_roots = ("alphafold3", "ligandmpnn", "autodock-vina", "dssp", "pyrosetta", "rosetta", "dalphaball")
    yield PlanCase("preset-refine-ligand", "refine ligand", (*ligand_input, "--ligand", "ATP"), ligand_roots, 1)
    yield PlanCase(
        "preset-refine-ligand-pocket", "refine ligand-pocket", (*ligand_input, "--ligand", "ATP"),
        (*ligand_roots, "gemmi", "biotite"), 1,
    )
    positions = fixtures / "mutable.txt"
    positions.write_text("1-2\n", encoding="ascii")
    spheres = fixtures / "spheres.pdb"
    spheres.write_text(ligand_atom + "\nEND\n", encoding="ascii")
    yield PlanCase(
        "preset-refine-channel", "refine channel",
        (*ligand_input, "--ligand-residue", "C:LIG:1", "--mutable-positions", str(positions), "--spheres", str(spheres)),
        ("rf3", "ligandmpnn", "hole", "gemmi", "pyrosetta", "rosetta"), 1,
    )


def _plan_cases(root, fixtures, leaves):
    for route in CORE:
        if route in leaves and not _minimal_arguments(leaves[route]):
            yield PlanCase(f"core-{route.replace(' ', '-')}", route)
    yield PlanCase("run-finalize", "run", ("--finalize-run", "drained", "--finalize-output", "derivatives"))
    for route in ("design antibody", "bench-antibody-v1"):
        yield PlanCase(f"{route.replace(' ', '-')}-list-frameworks", route, ("--list-frameworks",))
    yield PlanCase("run-protenix", "run", ("--task", "container_protenix_smoke", "--overrides", "out_dir=run-output"),
                   ("protenix",), 1)
    yield PlanCase("antibody-vhh", "design antibody",
                   ("--framework", "vhh_7eow", "-t", "verification", "-o", "antibody-output",
                    "--target-seq", "ACDEFGHIKLMNPQRSTVWY"),
                   ("protenix", "ligandmpnn", "pyrosetta"), 1)
    yield PlanCase("paper-run-evaluation", "paper run",
                   ("evaluate-protenix2", "--overrides", "seqs.A=ACDEFGHIKLMNPQRSTVWY seqs.B=ACDEFGHIKLMNPQRSTVWY",
                    "--out-dir", "paper-output", "--dump-config", "composed.yaml"),
                   ("protenix",), 1)
    yield from _sequence_preset_cases()
    yield from _multitarget_preset_cases(root, fixtures)

    vdm_build = ("--database", "combs", "--originals", "pdbs", "--output", "library", "--inventory", "inventory.json")
    for route in ("design vdm-library build", "design vdm-library extract"):
        yield PlanCase(route.replace(" ", "-"), route, vdm_build, python_extras=("vdm-library",))
    yield PlanCase("vdm-missing-originals", "design vdm-library missing-originals",
                   ("--database", "combs", "--originals", "pdbs", "--output", "missing"), python_extras=("vdm-library",))
    yield PlanCase("vdm-inspect", "design vdm-library inspect", ("library",))

    python = sys.executable
    daemon = _fixture(fixtures, "daemon.json", {
        "backend": "verification", "factory": "verification_factory:build", "settings": {},
        "python_bin": python, "cwd": str(fixtures),
    })
    yield PlanCase("daemon-serve", "daemon serve", ("--spec", daemon), manual=True,
                   required_commands={"daemon.serve.python_bin": python}, required_paths={"daemon.serve.cwd": str(fixtures)})
    baseline = str(root / "examples/paper/baselines/02_boltzgen.yaml")
    baseline_args = ("boltzgen", "--inputs", baseline, "--tool-dir", "boltzgen", "--out-dir", "baseline-output")
    yield PlanCase("paper-baseline-dry", "paper baseline", (*baseline_args, "--dry-run"))
    yield PlanCase("paper-baseline", "paper baseline", baseline_args, manual=True,
                   required_commands={"paper.baseline.command.1.python": python},
                   required_paths={
                       "paper.baseline.asset.1": "{cwd}/boltzgen",
                       "paper.baseline.asset.2": "{cwd}/boltzgen/src/boltzgen/cli/boltzgen.py",
                       "paper.baseline.asset.3": str(root / "data/baselines/boltzgen_target.yaml"),
                       "paper.baseline.asset.4": str(root / "data/baselines/boltzgen_models"),
                   })
    candidate_cfg = str(root / "config/container_protenix_smoke.yaml")
    candidate = ("--config-yaml", candidate_cfg, "--out-root", "candidate-output")
    yield PlanCase("candidate-dry", "experimental candidate-batch", (*candidate, "--dry-run"))
    yield PlanCase("candidate-custom", "experimental candidate-batch", (*candidate, "--runner", "custom-runner"),
                   required_commands={"candidate-batch.runner": "{cwd}/custom-runner"}, manual=True)
    yield PlanCase("candidate-checkout", "experimental candidate-batch", candidate, ("protenix",), 1)

    interface = _interface_fixture(fixtures)
    yield from _structure_preset_cases(fixtures)
    yield PlanCase("interface-prepare", "refine interface", (*interface, "--prepare-only"))
    yield PlanCase("interface-owned", "refine interface", (*interface, "--budget", "3"),
                   ("alphafold3", "dalphaball", "ligandmpnn", "pyrosetta"), 2,
                   env_keys={"weight_path.alphafold3": True})
    socket = str(fixtures / "af3.sock")
    yield PlanCase("interface-attached", "refine interface", (*interface, "--service-socket", socket),
                   ("alphafold3", "dalphaball", "ligandmpnn", "pyrosetta"), 2,
                   attached_services=({"alias": "Alphafold3", "socket": socket},),
                   env_keys={"weight_path.alphafold3": False})

    runtime = {"python_bin": python, "repo_path": str(fixtures / "proton"),
               "checkpoint_path": str(fixtures / "proton.pt"), "hbplus_bin": str(fixtures / "hbplus")}
    ph_batch = _fixture(fixtures, "ph-batch.yaml", {
        "schema_version": 1, "seed": 1, "proton": runtime, "wyman_python": python,
        "cases": [{"id": "case", "structure": "example.pdb", "mode": "score", "binder_chains": ["A"],
                   "target_chains": ["B"], "ph_window": [6.0, 7.4], "local_residues": ["A:1"]}],
    })
    ph_args = ("--input", ph_batch, "--out-dir", "ph-output")
    yield PlanCase("ph-batch-dry", "posthoc ph-batch", (*ph_args, "--dry-run"))
    yield PlanCase("ph-batch-reexport", "posthoc ph-batch", ("--from-results", "previous", "--out-html", "report.html"))
    yield PlanCase("ph-batch", "posthoc ph-batch", ph_args, ("proton_pottsmpnn", "propka", "pyrosetta"),
                   required_commands={"ph-batch.proton.python_bin": python, "ph-batch.proton.hbplus_bin": runtime["hbplus_bin"],
                                      "ph-batch.propka.python_bin": python},
                   required_paths={f"ph-batch.proton.{key}": runtime[key] for key in ("repo_path", "checkpoint_path")})

    proposal = _fixture(fixtures, "proposal.yaml", {"mutator": {"LigandMPNN": {
        "checkpoint_protein_mpnn": str(fixtures / "protein.pt"),
        "checkpoint_ligand_mpnn": str(fixtures / "ligand.pt"),
    }}})
    hipae = ("--manifest", "starts.jsonl", "--out-dir", "hipae-output")
    for model, extra in (("protein", ()), ("ligand", ("--ligand-side-chain-context", "on"))):
        yield PlanCase(f"propose-{model}mpnn", "posthoc propose-proteinmpnn", (*hipae, "--config-yaml", proposal, *extra),
                       ("ligandmpnn",),
                       required_paths={f"propose-proteinmpnn.checkpoint_{model}_mpnn": str(fixtures / f"{model}.pt")})
    yield PlanCase("compare-hipae", "posthoc compare-hipae", (*hipae, "--proposals", "proposals", "--fold-run", "fold"),
                   required_commands={"compare-hipae.uplift": "uplift"}, manual=True)
    yield PlanCase("hipae-screen", "posthoc hipae-screen", hipae)
    yield PlanCase("hipae-refold-inputs", "posthoc proteinmpnn-refold-inputs", (*hipae, "--proposals", "proposals"))
    yield PlanCase("hipae-summary", "posthoc summarize-hipae-rounds", (*hipae, "--rounds-dir", "rounds", "--rounds", "1"))

    proton_cfg = _fixture(fixtures, "proton.yaml", {"mutator": {"ProtonPottsMPNN": runtime}})
    def audit(positions):
        return {"schema": "astrolabe_proton_state_audit_v1", "items": [{"item_id": "case", "histidine_positions": positions}]}
    proton_states = ("--config", proton_cfg, "--out-dir", "states")
    center_args = (*proton_states, "--inputs", _fixture(fixtures, "centers.json", audit(["A:1"])))
    empty_args = (*proton_states, "--inputs", _fixture(fixtures, "no-centers.json", audit([])))
    yield PlanCase("proton-states-dry", "posthoc proton-states", (*center_args, "--dry-run"))
    yield PlanCase("proton-states-no-centers", "posthoc proton-states", empty_args)
    yield PlanCase("proton-states-network-only", "posthoc proton-states", (*empty_args, "--network-scores"), ("pyrosetta",))
    yield PlanCase("proton-states-network-and-centers", "posthoc proton-states", (*center_args, "--network-scores"),
                   ("pyrosetta", "proton_pottsmpnn"),
                   required_commands={f"proton-states.{key}": runtime[key] for key in ("python_bin", "hbplus_bin")},
                   required_paths={f"proton-states.{key}": runtime[key] for key in ("repo_path", "checkpoint_path")})
    yield PlanCase("proton-parity", "posthoc proton-parity",
                   ("--repo-root", str(root), "--checkpoint", runtime["checkpoint_path"], "--hbplus", runtime["hbplus_bin"],
                    "--inputs", "parity.json", "--output", "parity-output", "--arm", "legacy", "--python-bin", python),
                   ("proton_pottsmpnn",),
                   required_commands={"proton-parity.hbplus": runtime["hbplus_bin"], "proton-parity.python_bin": python},
                   required_paths={"proton-parity.repo_root": str(root), "proton-parity.checkpoint": runtime["checkpoint_path"],
                                   "proton-parity.source_root": str(root / "vendor/proton_pottsmpnn_legacy")})

    channel = ("--structure", "example.pdb", "--protein-chain", "A", "--ligand-residue", "A:LIG:1",
               "--mutable-positions", "mask.txt", "--spheres", "spheres.dat")
    yield PlanCase("posthoc-channel-screen-dependencies", "posthoc channel-screen", channel, ("pyrosetta", "hole"),
                   required_commands={"channel-screen.hole_executable": "hole"},
                   required_paths={"channel-screen.hole_radius_file": "${oc.env:GH_HOLE_RADIUS_FILE}"})
    yield PlanCase("posthoc-channel-screen-explicit-paths", "posthoc channel-screen",
                   (*channel, "--hole-executable", "site/hole", "--hole-radius-file", "site/simple.rad"), ("pyrosetta", "hole"),
                   required_commands={"channel-screen.hole_executable": "{cwd}/site/hole"},
                   required_paths={"channel-screen.hole_radius_file": "{cwd}/site/simple.rad"})

    yield PlanCase("rna-nupack-site-option", "run", ("--task", "rna_secondary_to_joint"),
                   ("alphafold3", "nupack"), 1,
                   global_args=("--config-dir", str(root / "config")),
                   installer_args=("--nupack-site-packages", "nupack-site"))

    refold_src = _fixture(fixtures, "refold-config.yaml", {"evaluator": {"protenix": {"model_name": "protenix-v2"}}})
    refold_db = ("--db", "untouched.sqlite", "--expr", "true", "--evaluators", "protenix")
    yield PlanCase("refold-db-preview", "posthoc refold", (*refold_db, "--dry-run"))
    yield PlanCase("posthoc-refold-db-protenix-assets", "posthoc refold", refold_db, ("protenix",), manual=True)
    yield PlanCase("refold-db-config", "posthoc refold", (*refold_db, "--config-yaml", refold_src), ("protenix",), 1)
    manifest = _fixture(fixtures, "refold.jsonl", {
        "task": "verification", "run": "1", "seqs": {"A": "AAAA"}, "needed_evaluators": ["protenix"],
        "src_config": refold_src,
    })
    refold_run = ("--manifest", manifest, "--out-root", "refold-output")
    portable = _fixture(fixtures, "refold-portable.yaml", {
        "weight_path": {"protenix": "${oc.env:GH_WEIGHT_PROTENIX,/models/protenix/release_model/protenix-v2.pt}"},
        "protenix": {
            "ccd_components_file": "${oc.env:GH_PROTENIX_CCD,/models/protenix/release_data/components.v20240608.cif}",
            "ccd_components_rdkit_mol_file": (
                "${oc.env:GH_PROTENIX_CCD_RDKIT,/models/protenix/release_data/components.v20240608.cif.rdkit_mol.pkl}"
            ),
        },
        "evaluator": {"protenix": {
            "model_name": "protenix-v2", "load_checkpoint_path": "${weight_path.protenix}",
            "data": {
                "ccd_components_file": "${protenix.ccd_components_file}",
                "ccd_components_rdkit_mol_file": "${protenix.ccd_components_rdkit_mol_file}",
            },
        }},
    })
    portable_manifest = _fixture(fixtures, "refold-portable.jsonl", {
        "task": "verification", "run": "1", "seqs": {"A": "AAAA"}, "needed_evaluators": ["protenix"],
        "src_config": portable,
    })
    yield PlanCase(
        "refold-portable-managed-assets", "posthoc refold-run",
        ("--manifest", portable_manifest, "--out-root", "refold-output"),
        ("protenix",), 1, installer_args=("--protenix-assets", str(fixtures / "site-protenix")),
    )
    indirect = _fixture(fixtures, "refold-indirect.yaml", {
        "paths": {"checkpoint": "/site/protenix/base.pt"},
        "weight_path": {"protenix": "${paths.checkpoint}"},
        "evaluator": {"protenix": {"load_checkpoint_path": "${weight_path.protenix}"}},
    })
    indirect_manifest = _fixture(fixtures, "refold-indirect.jsonl", {
        "task": "verification", "run": "1", "seqs": {"A": "AAAA"}, "needed_evaluators": ["protenix"],
        "src_config": indirect,
    })
    yield PlanCase(
        "refold-indirect-site-assets", "posthoc refold-run",
        ("--manifest", indirect_manifest, "--out-root", "refold-output"), ("protenix",), 1,
    )
    conflicting_ccds = fixtures / "refold-conflicting-ccds.jsonl"
    with conflicting_ccds.open("w", encoding="utf-8") as stream:
        for index, variant in enumerate(("first", "second"), 1):
            source = _fixture(fixtures, f"refold-{variant}-ccd.yaml", {
                "evaluator": {"protenix": {
                    "load_checkpoint_path": "/site/protenix/base.pt",
                    "data": {"ccd_components_file": f"/site/protenix/{variant}.cif"},
                }},
            })
            row = {"task": "verification", "run": str(index), "seqs": {"A": "AAAA"},
                   "needed_evaluators": ["protenix"], "src_config": source}
            stream.write(json.dumps(row) + "\n")
    yield PlanCase(
        "refold-conflicting-ccd-assets", "posthoc refold-run",
        ("--manifest", str(conflicting_ccds), "--out-root", "refold-output"), ("protenix",), 2,
    )
    refold_export = ("--db", "untouched.sqlite", "--expr", "true", "--out-manifest", "exported.jsonl")
    for action in ("run", "predict"):
        yield PlanCase(f"posthoc-refold-{action}", f"posthoc refold-{action}", refold_run, ("protenix",), 1)
        yield PlanCase(f"legacy-posthoc-refold-{action}", f"posthoc refold {action}", refold_run, ("protenix",), 1,
                       global_args=(f"--config-dir={root / 'config'}",))
    yield PlanCase("refold-run-preview", "posthoc refold-run", (*refold_run, "--dry-run"))
    for action in ("export", "prepare"):
        yield PlanCase(f"posthoc-refold-{action}", f"posthoc refold-{action}", refold_export)
        yield PlanCase(f"legacy-posthoc-refold-{action}", f"posthoc refold {action}", refold_export,
                       global_args=("--debug", "--config-dir", str(root / "config")))


def _plan_record(case, directory, root):
    cwd = directory / case.id
    cwd.mkdir()
    home = cwd / "home"
    home.mkdir()
    environment = {
        "PATH": os.defpath,
        "HOME": str(home),
        "TMPDIR": str(cwd),
        "PYTHONPATH": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "ASTROLABE_RUNTIME_ACTIVE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
    }
    argv = [
        sys.executable, "-m", "astrolabe", "setup", "--json", "--root", str(cwd / "install"),
        *case.installer_args, "--command", *case.global_args, *case.route.split(), *case.arguments,
    ]
    record = {"id": f"commands.{case.id}", "route": case.route, "argv": argv, "cwd": str(cwd)}
    try:
        result = subprocess.run(argv, cwd=cwd, env=environment, text=True, capture_output=True, timeout=45)
    except subprocess.TimeoutExpired:
        return record | {"issue": "Public setup exceeded 45 seconds."}
    record.update(returncode=result.returncode, stderr=result.stderr, writes=sorted(
        str(path.relative_to(cwd)) for path in cwd.rglob("*") if path != home
    ))
    if result.returncode:
        return record | {"stdout": result.stdout, "issue": "Public setup returned a nonzero exit status."}
    try:
        plan = json.loads(result.stdout)
        requirements = plan["command_requirements"]
        observed = {
            "software_roots": sorted(plan["software_roots"]),
            "configuration_count": requirements["configuration_count"],
            "core_only": requirements["core_only"],
            "python_extras": requirements["python_extras"],
            "required_commands": requirements["required_commands"],
            "required_paths": requirements["required_paths"],
            "manual": bool(requirements["manual"]),
            "attached_services": plan["attached_services"],
            "env_keys": {key: key in plan["required_env_keys"] for key in case.env_keys},
        }
    except (ValueError, KeyError, TypeError) as exc:
        return record | {"stdout": result.stdout, "issue": f"Unexpected public plan JSON: {exc}"}
    expected = {
        "software_roots": sorted(case.software_roots),
        "configuration_count": case.configuration_count,
        "core_only": not any((case.software_roots, case.configuration_count, case.python_extras,
                              case.required_commands, case.required_paths, case.manual)),
        "python_extras": list(case.python_extras),
        "required_commands": {key: value.replace("{cwd}", str(cwd)) for key, value in case.required_commands.items()},
        "required_paths": {key: value.replace("{cwd}", str(cwd)) for key, value in case.required_paths.items()},
        "manual": case.manual,
        "attached_services": list(case.attached_services),
        "env_keys": case.env_keys,
    }
    record.update(observed=observed, manual_entries=requirements["manual"], differences=_map_differences(expected, observed))
    record["unresolved"] = requirements["unresolved"]
    if "protenix" in plan["components"]:
        record["protenix_assets"] = {
            "required_env_keys": plan["required_env_keys"],
            "sources": plan["components"]["protenix"]["sources"],
            "advertised_downloadable": "protenix" in plan["downloadable_assets"],
            "site_files": plan["components"]["protenix"].get("site_files", {}),
            "ccd_conflicts": plan["components"]["protenix"].get("ccd_conflicts", {}),
        }
    if record["writes"]:
        record["issue"] = "Public setup wrote to the isolated working directory."
    elif record["differences"]:
        record["issue"] = "The public setup plan differs from the expected dependencies."
    elif case.id == "rna-nupack-site-option":
        actual = plan["components"]["nupack"].get("site_packages")
        record["nupack_site_packages"] = actual
        if actual != str(cwd / "nupack-site") or "nupack" in plan["image_software"]:
            record["issue"] = "Setup failed to pass the NUPACK site package directory to the installer."
    elif case.id == "paper-archived-dual-target-checkpoints":
        checkpoints = {
            asset["scope"].rsplit(".", 1)[-1]: asset["field"]
            for asset in plan["backend_resources"] if asset["field"].startswith("checkpoint_")
            and asset["scope"].startswith("mutator.mutator_terms.LigandMPNN_")
        }
        record["archived_checkpoints"] = checkpoints
        if checkpoints != {
            "LigandMPNN_itf": "checkpoint_protein_mpnn", "LigandMPNN_noitf": "checkpoint_soluble_mpnn",
        }:
            record["issue"] = "The archived tied MPNN plan did not retain its configured checkpoint choices."
    elif case.id == "posthoc-refold-db-protenix-assets":
        assets = record["protenix_assets"]
        if assets["advertised_downloadable"] or assets["sources"] or not any(
            "--config-yaml" in item and "manifest" in item for item in record["unresolved"]
        ):
            record["issue"] = (
                "DB-only refold must report unresolved source settings with an actionable input "
                "and omit the unselected Protenix assets."
            )
        else:
            install = subprocess.run(
                [arg for arg in argv if arg != "--json"], cwd=cwd, env=environment,
                text=True, capture_output=True, timeout=45,
            )
            record["unresolved_install"] = {"exit": install.returncode, "stderr": install.stderr}
            if (not install.returncode or "--config-yaml" not in install.stderr
                    or any(path != home for path in cwd.iterdir())):
                record["issue"] = "Setup with unresolved refold configuration must stop before writing."
    elif case.id in {"refold-db-config", "refold-portable-managed-assets"}:
        assets = record["protenix_assets"]
        required = {"weight_path.protenix", "protenix.ccd_components_file", "protenix.ccd_components_rdkit_mol_file"}
        if not required.issubset(assets["required_env_keys"]) or len(assets["sources"]) != 3:
            record["issue"] = "Explicit Protenix v2 refold config did not select its checkpoint and both CCD files."
    elif case.id == "refold-indirect-site-assets":
        checkpoint = record["protenix_assets"]["site_files"].get("weight_path.protenix", {})
        if checkpoint.get("container_path") != "/site/protenix/base.pt":
            record["issue"] = "The refold plan did not resolve the site checkpoint through its source configuration."
    elif case.id == "refold-conflicting-ccd-assets":
        conflicts = record["protenix_assets"]["ccd_conflicts"]
        if conflicts != {"ccd_components_file": ["/site/protenix/first.cif", "/site/protenix/second.cif"]}:
            record["issue"] = "The refold plan did not report the conflicting CCD files for one runner."
    return record


def collect(root: Path, *, focus=None) -> dict:
    """Enumerate every leaf spelling and replay the named plan cases on one checkout."""
    from astrolabe import cli

    root = Path(root).resolve()
    source = Path(cli.__file__).resolve()
    if source != root / "astrolabe/cli.py":
        raise ValueError(f"Command verifier imported {source}, expected the CLI under {root}.")
    try:
        leaves, routes, findings = _register_routes(cli, root)
    except (RuntimeError, ValueError) as exc:
        return {"checked": 1, "findings": [{"id": "commands.public-route-inventory", "message": str(exc)}]}
    with TemporaryDirectory(prefix="astrolabe-setup-commands-") as scratch:
        directory = Path(scratch)
        fixtures = directory / "fixtures"
        fixtures.mkdir()
        cases = list(_plan_cases(root, fixtures, leaves))
        covered = {case.route for case in cases}
        for route in routes:
            name = route["route"]
            if name in covered or route["expected_owner"] != "cli_command_definitions.core_requirements":
                continue
            arguments = route["arguments"][len(name.split()):]
            cases.append(PlanCase(f"core-{name.replace(' ', '-')}", name, tuple(arguments)))
        if focus is not None:
            cases = [case for case in cases if f"commands.{case.id}" == focus]
            if not cases:
                raise ValueError(f"No public setup plan case matches {focus!r}")
        # Each public setup call has its own absent install/output paths.
        with ThreadPoolExecutor(max_workers=4) as pool:
            plans = list(pool.map(lambda case: _plan_record(case, directory, root), cases))
    for result in plans:
        if "issue" in result:
            findings.append({**result, "message": result["issue"]})
    plan_ids = {}
    for result in plans:
        plan_ids.setdefault(result["route"], []).append(result["id"])
    for route in routes:
        replays = plan_ids.get(route["route"], [])
        route["public_setup_plans"] = replays
        if replays:
            route["checks"].append("public setup plan")
        elif focus is None:
            findings.append({
                "id": f"commands.no-setup-plan.{route['route'].replace(' ', '-')}",
                "message": "The registered route needs a concrete public setup plan case.",
            })
    return {
        "checked": len(routes) + len(plans),
        "findings": findings,
        "routes": routes,
        "plans": plans,
        "summary": {
            "canonical_leaves": len({id(leaf) for leaf in leaves.values()}),
            "argparse_aliases": sum(route["kind"] == "argparse alias" for route in routes),
            "legacy_rewrites": sum(route["kind"] == "legacy rewrite" for route in routes),
            "registration_and_parse_only": sum(not route["public_setup_plans"] for route in routes),
            "routes_with_public_setup_plans": len(plan_ids),
            "public_setup_plan_calls": len(plans),
        },
    }
