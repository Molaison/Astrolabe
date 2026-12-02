"""Compare installer plans to explicit option-selection requirements."""

from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .graph import plan_findings


_AF3 = "evaluator.evaluator_terms.Alphafold3"
_PX = "evaluator.evaluator_terms.Protenix"
_HMMER = {"hmmer." + name for name in ("hmmalign", "hmmbuild", "hmmsearch", "jackhmmer", "nhmmer")}
_PX_CCD = {"protenix.ccd_components_file", "protenix.ccd_components_rdkit_mol_file"}


def _bool(value):
    return str(value).lower()


def _af3_cases(scratch):
    for attached, pipeline, turbo in product((False, True), (False, True), (False, True)):
        fields = [f"{_AF3}.run_data_pipeline={_bool(pipeline)}"]
        socket = str(scratch / "af3.sock")
        if attached:
            fields.append(f"+{_AF3}.service_socket={socket}")
        if turbo:
            fields.append(f"+{_AF3}.turboab={{A:{{A:IgG}}}}")
        software = {"alphafold3"}
        if turbo:
            software.add("af3-turboab")
        if turbo or (pipeline and not attached):
            software.add("hmmer")
        keys = set() if attached else {"weight_path.alphafold3"}
        if pipeline and not attached:
            keys |= _HMMER
        yield {
            "id": f"af3-{int(attached)}{int(pipeline)}{int(turbo)}", "task": "release_protein",
            "options": fields, "software": software, "keys": keys,
            "turbo": ["IgG"] if turbo else [], "services": [socket] if attached else [],
            "rejection": "turboab: cannot combine with run_data_pipeline" if turbo and pipeline else None,
        }


def _protenix_cases():
    for use, dynamic, expression in product((False, True), (False, True), (False, True)):
        options = [f"{_PX}.use_constraints={_bool(use)}"]
        if expression:
            options.extend((f"++{_PX}.dynamic_binding_site=${{dynamic_binding_site_enabled}}",
                            f"++dynamic_binding_site_enabled={_bool(dynamic)}"))
        else:
            options.append(f"++{_PX}.dynamic_binding_site={_bool(dynamic)}")
        variant = "protenix_constraint" if use and dynamic else "protenix"
        yield {
            "id": f"protenix-{int(use)}{int(dynamic)}{int(expression)}", "task": "container_protenix_smoke",
            "options": options, "software": {"protenix", "esm2-runtime"},
            "keys": _PX_CCD | {"weight_path." + variant},
            "checkpoint": "protenix_base_constraint_v0.5.0.pt" if use and dynamic else "protenix-v2.pt",
        }


def _opendde_cases(scratch):
    for template, rna, explicit in product((False, True), (False, True), (False, True)):
        overlay = scratch / f"opendde-{int(template)}{int(rna)}{int(explicit)}.yaml"
        explicit_path = f"      opendde_root_dir: {scratch / 'site-opendde'}\n" if explicit else ""
        overlay.write_text(
            "stages:\n  default:\n    evaluator: VerifyOpenDDE\n    weighted_score_expression: '0'\n"
            "evaluator:\n  evaluator_terms:\n    VerifyOpenDDE:\n      _type: OpenDDE\n"
            f"      use_msa: false\n      use_template: {_bool(template)}\n"
            f"      use_rna_msa: {_bool(rna)}\n" + explicit_path,
        )
        database_fields = set()
        if template:
            database_fields.add("seqres_database_path")
        if rna:
            database_fields |= {"ntrna_database_path", "rfam_database_path", "rna_central_database_path"}
        software = {"opendde"}
        if template or rna:
            software.add("hmmer")
        if template:
            software.add("kalign")
        yield {
            "id": overlay.stem, "task": "release_protein", "options": [], "overlay": overlay,
            "software": software,
            "opendde_database_fields": database_fields, "opendde_program": template,
            "opendde_sources": 0 if explicit else 5,
            "forbidden_host_recipes": {"opendde_assets"} if explicit else set(),
        }


def _check_case(plan, case, catalog):
    problems = plan_findings(plan, catalog)

    def equal(subject, actual, expected):
        if actual != expected:
            problems.append(f"{subject}: expected {sorted(expected)}, got {sorted(actual)}")

    if "software" in case:
        equal("software", set(plan["software"]), case["software"])
    if "keys" in case:
        equal("environment requirements", set(plan["required_env_keys"]), case["keys"])
    if "turbo" in case:
        equal("TurboAb subsets", [subset for item in plan["turboab_databases"].values()
                                  for subset in item["subsets"]], case["turbo"])
        equal("attached sockets", [item["socket"] for item in plan["attached_services"]], case["services"])
    if "checkpoint" in case:
        urls = plan["components"].get("protenix", {}).get("sources", ())
        equal("Protenix checkpoint", [url.rsplit("/", 1)[-1] for url in urls if url.endswith(".pt")],
              [case["checkpoint"]])
    if "opendde_database_fields" in case:
        equal("OpenDDE FASTA fields", {key.rsplit(".", 1)[-1] for key in plan["opendde_databases"]},
              case["opendde_database_fields"])
        equal("OpenDDE Kalign", set(plan["software"]) & {"kalign"},
              {"kalign"} if case["opendde_program"] else set())
        actual = plan["components"].get("opendde", {}).get("sources", ())
        if len(actual) != case["opendde_sources"]:
            problems.append(f"OpenDDE managed sources: expected {case['opendde_sources']}, got {list(actual)}")
        redundant = set(plan["host_envs"]) & case["forbidden_host_recipes"]
        if redundant:
            problems.append(f"explicit OpenDDE root still schedules host recipes {sorted(redundant)}")
    return problems


def collect(root):
    from astrolabe import software_catalog as catalog

    report = {"checked": 0, "findings": [], "cases": []}
    plan_env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("GH_", "ASTROLABE_", "HYDRA_")) and key != "OPENDDE_ROOT_DIR"
    }
    plan_env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="astrolabe-verify-options-") as temp:
        scratch = Path(temp)
        install_root = scratch / "uncreated"
        for case in (*_af3_cases(scratch), *_protenix_cases(), *_opendde_cases(scratch)):
            argv = [sys.executable, "-B", "scripts/install.py", "--root", str(install_root), "--plan",
                    "--command", "run", "--task", case["task"]]
            if case["options"]:
                argv.extend(("--overrides", " ".join(case["options"])))
            if "overlay" in case:
                argv.extend(("--overlay", str(case["overlay"])))
            output = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=60,
                                    env=plan_env)
            report["checked"] += 1
            problems = []
            observed = {"exit": output.returncode}
            if case.get("rejection"):
                if not output.returncode or case["rejection"] not in output.stderr:
                    problems.append(f"expected rejection {case['rejection']!r}; "
                                    f"received exit {output.returncode}: {output.stderr[-1500:]}")
            elif output.returncode:
                problems.append(f"installer plan exited {output.returncode}: {output.stderr[-3000:]}")
            else:
                plan = json.loads(output.stdout)
                problems.extend(_check_case(plan, case, catalog))
                observed.update(
                    software=plan["software"],
                    host_envs=plan["host_envs"],
                    required_env_keys=plan["required_env_keys"],
                    opendde_fasta_fields=sorted(plan["opendde_databases"]),
                )
                if case["id"] == "opendde-001":
                    preview_flags = ["--dry-run", "--skip-build", "--skip-submodules",
                                     "--skip-import-smoke", "--skip-doctor"]
                    index = argv.index("--plan")
                    preview = subprocess.run(
                        [*argv[:index], *preview_flags, *argv[index + 1:]],
                        cwd=root, capture_output=True, text=True, timeout=60, env=plan_env,
                    )
                    host_commands = [line for line in preview.stdout.splitlines()
                                     if "scripts/installation/env_setup.py" in line]
                    observed["dry_run_host_commands"] = host_commands
                    if preview.returncode:
                        problems.append(f"actual installer dry-run exited {preview.returncode}: "
                                        f"{preview.stderr[-1500:]}")
                    if any("opendde_assets" in line for line in host_commands):
                        problems.append("actual installer dry-run also schedules opendde_assets")
            if install_root.exists():
                problems.append("--plan created the installation root")
            report["cases"].append({
                "id": case["id"], "status": "findings" if problems else "passed",
                "task": case["task"], "overrides": case["options"], "observed": observed,
            })
            for problem in problems:
                report["findings"].append({"id": case["id"], "message": problem})
    return report
