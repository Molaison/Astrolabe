#!/usr/bin/env python3
"""Run the finite setup verification and check its ability to catch regressions."""

import argparse
from collections import Counter
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_SECTIONS = ("graph", "options", "commands", "configurations", "examples")


@dataclass(frozen=True)
class Mutation:
    name: str
    section: str
    path: str
    before: str
    after: str
    counterexample: str


_MUTATIONS = (
    Mutation("omit-transitive-dependency", "graph", "astrolabe/software_catalog.py",
             "                selected.append(dependency)", "                pass  # omit dependency",
             "bounded-closure"),
    Mutation("accept-dependency-cycle", "graph", "astrolabe/software_catalog.py",
             "        TopologicalSorter(graph).prepare()", "        pass  # accept cycles", "bounded-cycle"),
    Mutation("select-unknown-host-recipe", "graph", "astrolabe/software_catalog.py",
             '        host_envs=("hole2",),', '        host_envs=("missing-hole-recipe",),', "recipe-ownership"),
    Mutation("image-feature-without-recipe", "graph", "astrolabe/environment_plan.py",
             '    "anarcii", "abnumber", "prody", "kalign", "cxx", "viennarna", "openmm",',
             '    "anarcii", "abnumber", "prody", "kalign", "cxx", "viennarna", "openmm", "tmol",',
             "image-recipe-ownership"),
    Mutation("omit-turboab-assets", "options", "astrolabe/environment_plan.py",
             '                add("af3-turboab", reason)', '                pass  # omit TurboAb', "af3-001"),
    Mutation("omit-rna-secondary-software", "options", "astrolabe/runtime_requirements.py",
             '        require_software(backend, f"loss.loss_terms.{alias}")',
             '        pass  # omit RNA secondary software', "rna-secondary-licensed-default"),
    Mutation("omit-rhofold-openmm", "options", "astrolabe/runtime_requirements.py",
             '                require_software("openmm", f"evaluator.evaluator_terms.{alias}.relax_steps")',
             '                pass  # omit OpenMM', "rhofold-relax-enabled"),
    Mutation("omit-protenix-site-assets", "options", "scripts/install.py",
             "                protenix_site_files[label] = (host, target, supplied)",
             "                pass  # omit the site asset", "protenix-mapped-evaluator-files"),
    Mutation("retain-unneeded-opendde-recipe", "options", "scripts/install.py",
             '        skip_host_envs.add("opendde_assets")', '        pass  # schedule redundant assets',
             "opendde-001"),
    Mutation("download-opendde-asset-already-bound", "options", "scripts/install.py",
             "            opendde_bound_assets[rel_path] = host",
             "            pass  # ignore the resolved site bind", "opendde-bound-default-checkpoint"),
    Mutation("plan-ignores-reused-parent", "options", "scripts/install.py",
             '        selection["sif"] = None if host_command_only else str(sif)',
             '        selection["sif"] = None if host_command_only else str(root / "images" / default_sif_name)',
             "opendde-reuse-parent"),
    Mutation("nupack-path-follows-checkout-cwd", "options", "astrolabe/onboarding.py",
             "            path = Path(os.path.expandvars(os.path.expanduser(value))).resolve()",
             "            path = Path(value)", "nupack-software-caller"),
    Mutation("omit-channel-screen-hole", "commands", "astrolabe/cli.py",
             '        software=("pyrosetta", "hole"),', '        software=("pyrosetta",),',
             "commands.posthoc-channel-screen-dependencies"),
    Mutation("hide-unresolved-refold-assets", "commands", "astrolabe/environment_plan.py",
             '"unresolved": list(command.unresolved),', '"unresolved": [],',
             "commands.posthoc-refold-db-protenix-assets"),
    Mutation("resolve-portable-refold-assets-too-early", "commands", "astrolabe/posthoc/refold.py",
             "        selected_config = _load_eval_subcfg(cfg, _backend_config_key(backend), for_setup=True)",
             "        selected_config = _load_eval_subcfg(cfg, _backend_config_key(backend))",
             "commands.refold-portable-managed-assets"),
    Mutation("ignore-stage-evaluator-override", "configurations", "astrolabe/runtime_usage.py",
             '        note(stage_conf.get("evaluator") or default_alias)', '        note(default_alias)',
             "configurations/config/benchmark_dihedral_d2_dplm_protenix_af2_rpxdock_v1.yaml/"
             "stage-dependency/evaluator.evaluator_terms.alphafold2"),
    Mutation("invalid-stage-with-pending-inputs", "configurations", "config/benchmark_multidomain_binder_v1.yaml",
             "      - A\n    evaluator: Protenix",
             "      - A\n    unsupported_verification_field: 1\n    evaluator: Protenix",
             "configurations/config/benchmark_multidomain_binder_v1.yaml/setup-plan"),
    Mutation("example-selects-unknown-backend", "examples",
             "examples/hcar1/hcar1_chai1_ep64_68_paratope_smoke.yaml",
             "      _type: chai1", "      _type: verification_missing",
             "examples/hcar1/hcar1_chai1_ep64_68_paratope_smoke.yaml/preview-1"),
)


def _run(*args, root, timeout=120):
    return subprocess.run(args, cwd=root, text=True, capture_output=True, timeout=timeout,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


def _section(root, name, focus=None):
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.path.insert(1, str(_HERE.parent))
    collector = importlib.import_module(f"setup_dependencies.{name}").collect
    return collector(root, focus=focus) if focus is not None else collector(root)


def _collect(root, name, focus=None):
    args = [sys.executable, "-B", str(Path(__file__).resolve()), "--section", name, "--root", str(root)]
    if focus is not None:
        args.extend(("--case", focus))
    completed = _run(*args, root=root, timeout=480)
    if completed.returncode:
        raise RuntimeError(f"{name} verification could not run (exit {completed.returncode}):\n{completed.stderr}")
    return json.loads(completed.stdout)


def _finding_counts(section):
    return Counter(item["id"] for item in section["findings"])


def _scratch_product(root, directory):
    create = _run("git", "worktree", "add", "--detach", str(directory), "HEAD", root=root)
    if create.returncode:
        raise RuntimeError(f"could not create mutation checkout:\n{create.stderr}")


def _prove_detector(root, baseline):
    results = []
    affected = {item.section for item in _MUTATIONS}
    with TemporaryDirectory(prefix="astrolabe-verify-dependency-mutations-") as temp:
        directory = Path(temp) / "checkout"
        _scratch_product(root, directory)
        try:
            patch = _run("git", "diff", "--binary", "HEAD", "--", "astrolabe", "scripts", "config", "container",
                         "examples", "setup.py", ".gitmodules", root=root)
            patch.check_returncode()
            if patch.stdout:
                applied = subprocess.run(["git", "apply", "--index", "--whitespace=nowarn"], cwd=directory,
                                         input=patch.stdout, text=True, capture_output=True, check=True)
                if applied.stderr:
                    print(applied.stderr, file=sys.stderr, end="")
            for mutation in _MUTATIONS:
                file = directory / mutation.path
                original = file.read_text()
                if original.count(mutation.before) != 1:
                    results.append({"id": mutation.name, "detected": False,
                                    "message": "mutation anchor must occur exactly once"})
                    continue
                try:
                    file.write_text(original.replace(mutation.before, mutation.after, 1))
                    focus = None if mutation.section == "graph" else mutation.counterexample
                    observed = _collect(directory, mutation.section, focus=focus)
                finally:
                    file.write_text(original)
                before = _finding_counts(baseline[mutation.section])[mutation.counterexample]
                after = _finding_counts(observed)[mutation.counterexample]
                results.append({"id": mutation.name, "detected": after > before,
                                "counterexamples": [entry for entry in observed["findings"]
                                                    if entry["id"] == mutation.counterexample]})
            restored = {}
            for section in sorted(affected):
                observed = _collect(directory, section)
                original = baseline[section]
                restored[section] = (observed["checked"] == original["checked"]
                                     and _finding_counts(observed) == _finding_counts(original))
        finally:
            _run("git", "worktree", "remove", "--force", str(directory), root=root).check_returncode()
    return {"mutations": results, "baseline_restored": restored}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Prove the detectors with real-code mutations.")
    parser.add_argument("--output", type=Path, help="Write the complete JSON receipt to a new file.")
    parser.add_argument("--section", choices=_SECTIONS, help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, default=_ROOT, help=argparse.SUPPRESS)
    settings = parser.parse_args(argv)
    root = settings.root.resolve()
    if settings.case and (not settings.section or settings.section == "graph"):
        parser.error("--case requires a non-graph verification section")
    if settings.section:
        print(json.dumps(_section(root, settings.section, focus=settings.case)))
        return 0
    if settings.output and settings.output.exists():
        parser.error(f"receipt already exists: {settings.output}")

    result = {"mode": "self-test" if settings.self_test else "audit", "python": sys.version.split()[0],
              "commit": _run("git", "rev-parse", "HEAD", root=root).stdout.strip(), "sections": {}}
    try:
        for section in _SECTIONS:
            report = _collect(root, section)
            result["sections"][section] = report
            print(f"{section}: {report['checked']} checked, {len(report['findings'])} findings", flush=True)
        if settings.self_test:
            result["self_test"] = _prove_detector(root, result["sections"])
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        result["status"] = "error"
        result["error"] = str(error)
    else:
        detectors = result.get("self_test", {})
        detector_failed = (
            any(not item["detected"] for item in detectors.get("mutations", ()))
            or not all(detectors.get("baseline_restored", {}).values())
        )
        if detector_failed:
            result["status"] = "detector-failed"
        elif any(section["findings"] for section in result["sections"].values()):
            result["status"] = "findings"
        else:
            result["status"] = "passed"
    if settings.output:
        with settings.output.open("x") as output:
            json.dump(result, output, indent=2)
            output.write("\n")
        print(f"Receipt: {settings.output}")
    else:
        print(json.dumps(result, indent=2))
    print(f"Setup dependency verification: {result['status']}")
    return {"passed": 0, "findings": 1, "detector-failed": 2, "error": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
