"""Compare installer plans to explicit option-selection requirements."""

from itertools import product
import json
import os
from pathlib import Path
import re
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


def _protenix_cases(scratch):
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
    for label, keys, expected_downloads, options in (
        ("site-checkpoint", {"weight_path.protenix"}, 2, []),
        ("site-all", {"weight_path.protenix", *_PX_CCD}, 0, []),
        ("site-constraint", {"weight_path.protenix_constraint"}, 2,
         [f"{_PX}.use_constraints=true", f"++{_PX}.dynamic_binding_site=true"]),
    ):
        yield {
            "id": f"protenix-{label}", "task": "container_protenix_smoke",
            "options": [*options, *(f"{key}={scratch / key}" for key in sorted(keys))],
            "site_protenix_keys": keys, "protenix_downloads": expected_downloads,
        }
    target = scratch / "mounted-protenix"
    host = scratch / "host-protenix"
    names = {
        "load_checkpoint_path": "site.pt",
        "data.ccd_components_file": "components.cif",
        "data.ccd_components_rdkit_mol_file": "components.pkl",
    }
    yield {
        "id": "protenix-mapped-evaluator-files", "task": "container_protenix_smoke",
        "options": [f"++{_PX}.{key}={target / name}" for key, name in names.items()],
        "installer_args": ["--extra-bind", f"{host}:{target}:ro"],
        "site_protenix_keys": {f"{_PX}.{key}" for key in names},
        "protenix_downloads": 0,
        "protenix_host_paths": {str(host / name) for name in names.values()},
    }
    reference = "${oc.env:GH_VERIFY_PROTENIX_V1,???}"
    yield {
        "id": "protenix-unresolved-site-checkpoint", "task": "container_protenix_smoke",
        "options": [f"++{_PX}.load_checkpoint_path={reference}"],
        "site_protenix_keys": set(),
        "protenix_downloads": 2,
        "protenix_unresolved": {f"{_PX}.load_checkpoint_path": {"kind": "file", "reference": reference}},
    }
    environment = {"GH_VERIFY_PROTENIX_V1": str(host / "site.pt")}
    yield {
        "id": "protenix-resolved-site-checkpoint", "task": "container_protenix_smoke",
        "options": [f"++{_PX}.load_checkpoint_path={reference}"],
        "site_protenix_keys": {f"{_PX}.load_checkpoint_path"},
        "protenix_downloads": 2,
        "environment": environment,
    }
    yield {
        "id": "protenix-checkpoint-directory", "task": "container_protenix_smoke",
        "options": [f"++{_PX}.load_checkpoint_path=null", f"++{_PX}.load_checkpoint_dir={host}"],
        "site_protenix_keys": {f"{_PX}.load_checkpoint_dir"},
        "protenix_downloads": 2,
        "protenix_host_paths": {str(host / "protenix-v2.pt")},
    }
    yield {
        "id": "protenix-no-checkpoint", "task": "container_protenix_smoke",
        "options": [f"++{_PX}.load_checkpoint_path=null"],
        "site_protenix_keys": set(),
        "protenix_downloads": 2,
        "protenix_unresolved": {f"{_PX}.load_checkpoint_path": {"kind": "file", "reference": None}},
    }
    yield {
        "id": "protenix-unresolved-weight-env", "task": "container_protenix_smoke",
        "options": [f"weight_path.protenix={reference}"],
        "site_protenix_keys": set(),
        "protenix_downloads": 2,
        "protenix_unresolved": {"weight_path.protenix": {"kind": "file", "reference": reference}},
    }
    link_root = scratch / "protenix-link-source"
    link_root.mkdir()
    link_destination = scratch / "external-site.pt"
    link_destination.write_text("site path fixture\n", encoding="ascii")
    (link_root / "outside-link.pt").symlink_to(link_destination)
    (link_root / "checkpoint-entry.pt").symlink_to("outside-link.pt")
    yield {
        "id": "protenix-unbound-link", "task": "container_protenix_smoke",
        "options": [f"weight_path.protenix={target / 'checkpoint-entry.pt'}"],
        "installer_args": ["--extra-bind", f"{link_root}:{target}:ro"],
        "site_protenix_keys": {"weight_path.protenix"},
        "protenix_downloads": 2,
        "protenix_host_paths": {str(link_destination)},
        "protenix_unbound_link": {"weight_path.protenix": str(link_destination)},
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
    site_overlay = scratch / "opendde-site.yaml"
    site_overlay.write_text(
        "stages:\n  default:\n    evaluator: VerifyOpenDDE\n    weighted_score_expression: '0'\n"
        "evaluator:\n  evaluator_terms:\n    VerifyOpenDDE:\n      _type: OpenDDE\n"
        "      use_template: true\n      python_bin: /usr/bin/python3\n",
    )
    for site in ("a", "b"):
        yield {
            "id": f"opendde-site-{site}", "task": "release_protein", "options": [],
            "overlay": site_overlay, "installer_args": ["--opendde-assets", str(scratch / f"assets-{site}")],
            "software": {"opendde", "hmmer", "kalign"}, "opendde_sources": 5,
            "opendde_program": True, "opendde_database_fields": {"seqres_database_path"},
            "forbidden_host_recipes": {"opendde", "opendde_assets"},
            "profile_group": "opendde-site-profiles",
        }
    plain_overlay = scratch / "opendde-000.yaml"
    (scratch / "opendde-container.yaml").write_text(plain_overlay.read_text() + "      python_bin: null\n")
    relative_overlay = scratch / "opendde-relative.yaml"
    relative_overlay.write_text(plain_overlay.read_text() + "      python_bin: /site/env/bin/python\n")
    for name in ("a", "b"):
        caller = scratch / f"opendde-caller-{name}"
        caller.mkdir()
        yield {
            "id": f"opendde-relative-caller-{name}", "task": "release_protein", "options": [],
            "overlay": relative_overlay, "installer_args": ["--extra-bind", "env:/site/env:ro"],
            "cwd": caller, "profile_group": "opendde-relative-profiles",
        }
    checkpoint = scratch / "bound-opendde"
    yield {
        "id": "opendde-bound-default-checkpoint", "task": "release_protein", "options": [],
        "overlay": plain_overlay, "installer_args": ["--extra-bind", f"{checkpoint}:/models/opendde/checkpoint:ro"],
        "opendde_sources": 4, "opendde_program": False, "opendde_database_fields": set(),
        "forbidden_host_recipes": set(),
        "opendde_bound_paths": {str(checkpoint / "opendde.pt")},
    }
    parent_sif = scratch / "parent.sif"
    (scratch / "parent.sif.build.json").write_text(
        json.dumps({"build_contract": {"partial_runtime": True}, "build_features": []}),
    )
    yield {
        "id": "opendde-reuse-parent", "task": "release_protein", "options": [],
        "overlay": plain_overlay, "installer_args": ["--from-sif", str(parent_sif)],
        "sif": parent_sif,
    }


def _rna_secondary_cases(scratch):
    for label, overrides, backend, image in (
        ("licensed-default", [], "nupack", False),
        ("vienna-selected", ["rna_secondary.threshold=0.21", "rna_secondary.joint_weight=1.8",
                             "loss.loss_terms.defect.backend=viennarna",
                             "loss.loss_terms.defect.targets.duplex.strands=[A]",
                             "loss.loss_terms.defect.targets.duplex.structure='........................'"],
         "viennarna", True),
        ("invalid-selected", ["loss.loss_terms.defect.backend=missing"], "missing", False),
    ):
        yield {
            "id": f"rna-secondary-{label}", "task": "rna_secondary_to_joint",
            "options": overrides, "rna_backend": backend, "rna_image": image,
            "rejection": "Unknown RNA secondary backend" if backend == "missing" else None,
        }
    overlay = scratch / "rna-secondary-inactive.yaml"
    overlay.write_text(
        "loss:\n  loss_terms:\n    unused:\n      _type: rna_ensemble_defect\n"
        "      backend: missing\nstages:\n  default:\n    active_loss_terms: [plddt]\n",
    )
    yield {
        "id": "rna-secondary-inactive", "task": "release_protein", "options": [],
        "overlay": overlay, "rna_backend": None, "rna_image": False,
    }


def _rhofold_cases():
    for label, value, extra in (
        ("disabled", "0", []),
        ("enabled", "200", []),
        ("interpolated", "${verification_relax_steps}", ["+verification_relax_steps=200"]),
    ):
        enabled = label != "disabled"
        yield {
            "id": f"rhofold-relax-{label}", "task": "container_rhofold_smoke",
            "options": [f"evaluator.evaluator_terms.RhoFold.relax_steps={value}", *extra],
            "software": {"rhofold", "openmm"} if enabled else {"rhofold"},
            "relax": enabled,
        }


def _startup_cases(scratch):
    for name, task, body, rejection in (
        ("segment-alias-interpolation", "test",
         "seqs: {A: '${seq_source}', C: shared}\n"
         "seq_source: ACDE@shared\n"
         "loss: {loss_terms: {hotspot_dsasa: {select_expression: 'shared:1-4'}}}\n", None),
        ("segment-interpolation-cycle", "profiling_cpu_example",
         "seqs: {A: '${seqs.A}'}\n", "seqs.A"),
        ("literal-with-other-type-alias", "profiling_cpu_example",
         "seqs: {A: '2@ACG', B: ACG}\n"
         "types: {A: protein, B: rna}\n"
         "stages: {default: {oligo: [AB]}}\n"
         "binding_site: {binder: 'B:3', target: 'A:1'}\n", None),
        ("stage-entrance-source-term", "test_stages",
         "stages: {stage_1: {active_loss_terms: [ptm, iptm]}}\n", None),
        ("stage-entrance-target-term", "test_stages",
         "stages: {stage_1: {_entrance: 'iptm > 0.5'}}\n", "iptm"),
    ):
        overlay = scratch / f"{name}.yaml"
        overlay.write_text(body, encoding="utf-8")
        yield {"id": name, "task": task, "options": [], "overlay": overlay, "rejection": rejection}

    paper = "bivalent-rna"
    for length in (19, 20):
        yield {
            "id": f"bivalent-configured-repeat-{length}", "task": paper, "paper": paper,
            "options": ["search.initialization=configured", f"'seqs.A={length}@repeat repeat'"],
            "rejection": "repeat" if length == 19 else None,
        }
    for residue in (40, 41):
        inputs = scratch / f"bivalent-site-{residue}.yaml"
        inputs.write_text(f"binding_site: {{binder: 'A:{residue}', target: 'B:1'}}\n", encoding="utf-8")
        yield {
            "id": f"bivalent-site-{residue}", "task": paper, "paper": paper, "inputs": inputs, "options": [],
            "rejection": "upper bound 40" if residue == 41 else None,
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
    if "site_protenix_keys" in case:
        component = plan["components"]["protenix"]
        equal("Protenix site asset keys", set(component["site_files"]), case["site_protenix_keys"])
        if len(component["sources"]) != case["protenix_downloads"] or any(
            url.endswith(".pt") for url in component["sources"]
        ):
            problems.append(f"Protenix scheduled unselected managed files: {component['sources']}")
        if ("protenix" in plan["downloadable_assets"]) != bool(case["protenix_downloads"]):
            problems.append("Protenix downloadable status differs from its managed source selection")
        if "protenix_host_paths" in case:
            equal("Protenix mapped host paths", {file["host_path"] for file in component["site_files"].values()},
                  case["protenix_host_paths"])
        unresolved = component.get("unresolved_site_files", {})
        if unresolved != case.get("protenix_unresolved", {}):
            problems.append(f"Protenix reported unexpected unresolved site files: {unresolved}")
        site_environment = component.get("site_environment", {})
        if site_environment != case.get("environment", {}):
            problems.append(f"Protenix reported unexpected site environment: {site_environment}")
        unbound_links = {
            key: asset["unbound_link"] for key, asset in component["site_files"].items() if "unbound_link" in asset
        }
        if unbound_links != case.get("protenix_unbound_link", {}):
            problems.append(f"Protenix reported unexpected missing link targets: {unbound_links}")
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
        if ("opendde" in plan["downloadable_assets"]) != bool(case["opendde_sources"]):
            problems.append("OpenDDE downloadable status differs from its managed source selection")
    if "opendde_bound_paths" in case:
        files = plan["components"]["opendde"].get("site_files", {})
        equal("OpenDDE mapped site assets", {file["host_path"] for file in files.values()}, case["opendde_bound_paths"])
    if "sif" in case and plan["sif"] != str(case["sif"]):
        problems.append(f"Expected setup to reuse {case['sif']}, received {plan['sif']}")
    if "rna_backend" in case:
        backend = case["rna_backend"]
        equal("RNA secondary software", set(plan["software"]) & {"nupack", "viennarna"},
              {backend} if backend else set())
        equal("RNA secondary image feature", set(plan["image_software"]) & {"nupack", "viennarna"},
              {backend} if case["rna_image"] else set())
        equal("RNA secondary imports", set(plan["required_imports"]) & {"nupack", "RNA"},
              {"nupack"} if backend == "nupack" else {"RNA"} if backend == "viennarna" else set())
        equal("RNA secondary site input", set(plan["site_inputs"]) & {"nupack", "viennarna"},
              {"nupack"} if backend == "nupack" else set())
    if "relax" in case:
        equal("OpenMM image feature", set(plan["image_software"]) & {"openmm"},
              {"openmm"} if case["relax"] else set())
        equal("OpenMM Python import", set(plan["required_imports"]) & {"simtk.openmm.app"},
              {"simtk.openmm.app"} if case["relax"] else set())
    return problems


def collect(root, *, focus=None):
    from astrolabe.config import software_catalog as catalog

    report = {"checked": 0, "findings": [], "cases": []}
    plan_env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("GH_", "ASTROLABE_", "HYDRA_")) and key != "OPENDDE_ROOT_DIR"
    }
    plan_env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="astrolabe-verify-options-") as temp:
        scratch = Path(temp)
        install_root = scratch / "uncreated"
        opendde_profile_groups = {}
        for case in (*_af3_cases(scratch), *_protenix_cases(scratch), *_opendde_cases(scratch),
                     *_rna_secondary_cases(scratch), *_rhofold_cases(), *_startup_cases(scratch)):
            if focus is not None and focus != case["id"]:
                continue
            cwd = case.get("cwd", root)
            argv = [sys.executable, "-B", str(root / "scripts/install.py"), "--root", str(install_root), "--plan",
                    *case.get("installer_args", []), "--command", "--config-dir", str(root / "config")]
            if "paper" in case:
                argv.extend(("paper", "run", case["paper"], "--config-env", "env"))
                if "inputs" in case:
                    argv.extend(("--inputs", str(case["inputs"])))
            else:
                argv.extend(("run", "--task", case["task"]))
            if case["options"]:
                argv.extend(("--overrides", " ".join(case["options"])))
            if "overlay" in case:
                argv.extend(("--overlay", str(case["overlay"])))
            output = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=60,
                                    env={**plan_env, **case.get("environment", {})})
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
                if "protenix" in plan["components"]:
                    observed["protenix_assets"] = {
                        key: plan["components"]["protenix"][key]
                        for key in ("sources", "site_files", "unresolved_site_files", "site_environment")
                        if key in plan["components"]["protenix"]
                    }
                if "profile_group" in case:
                    observed.update(site_profile=plan["site_profile"], sif=plan["sif"])
                    opendde_profile_groups.setdefault(case["profile_group"], []).append(
                        (plan["site_profile"], plan["sif"]),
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
        for group, observations in opendde_profile_groups.items():
            profiles, images = map(set, zip(*observations))
            if focus is None and (len(profiles) != 2 or len(images) != 1):
                report["findings"].append({
                    "id": group,
                    "message": "Changing the site assets or bind source must change the profile and reuse the same image.",
                })
        preview_flags = [
            sys.executable, "-B", "scripts/install.py", "--root", str(install_root),
            "--dry-run", "--no-nv", "--skip-build", "--skip-submodules", "--skip-doctor",
        ]
        clone = scratch / "uncreated-clone-root"
        opendde = scratch / "opendde-000.yaml"
        for name, arguments, expected in (
            ("rapidock-fresh-root", ["--skip-import-smoke", "--software", "rapidock"],
             ["--only rapidock,rapidock_assets", "/rapidock_local.pt", "/rapidock_global.pt"]),
            ("opendde-clone-root", ["--skip-import-smoke", "--clone-root", str(clone),
                                    "--opendde-python", "/usr/bin/python3", "--task", "release_protein",
                                    "--overlay", str(opendde)],
             ["--only opendde_assets", str(clone / "opendde/checkpoint/opendde.pt")]),
            ("opendde-explicit-python", ["--task", "release_protein", "--overlay",
                                         str(scratch / "opendde-site.yaml"),
                                         "--opendde-assets", str(scratch / "external-opendde")],
             ["/usr/bin/python3 -c 'import opendde, torch'"]),
            ("opendde-env-default-python", ["--task", "release_protein", "--overlay", str(opendde),
                                            "--env-default", "GH_OPENDDE_PYTHON=/site/env/bin/python",
                                            "--extra-bind", f"{Path(sys.executable).parent.parent}:/site/env:ro"],
             [f"{Path(sys.executable).parent / 'python'} -c 'import opendde, torch'"]),
            ("opendde-container-python", ["--task", "release_protein", "--overlay",
                                          str(scratch / "opendde-container.yaml")],
             ["OpenDDE container Python import ok"]),
            ("opendde-bound-checkpoint-preview", ["--task", "release_protein", "--overlay", str(opendde),
                                                  "--download-assets", "--skip-import-smoke",
                                                  "--extra-bind", f"{scratch / 'bound-opendde'}:/models/opendde/checkpoint:ro"],
             ["/common/components.cif"]),
        ):
            if focus is not None and focus != name:
                continue
            preview = subprocess.run(
                [*preview_flags, *arguments], cwd=root, capture_output=True, text=True, timeout=60, env=plan_env,
            )
            problems = [f"dry-run omitted {value!r}" for value in expected if value not in preview.stdout]
            if preview.returncode or install_root.exists() or clone.exists():
                problems.append(f"expected successful preview without writes: exit {preview.returncode}, {preview.stderr}")
            if name.endswith("-python") and re.search(r"--only opendde(?:,|\s|$)", preview.stdout):
                problems.append("OpenDDE unexpectedly schedules a managed interpreter")
            if name == "opendde-bound-checkpoint-preview" and any(
                line.startswith("+ download") and "/checkpoint/opendde.pt" in line for line in preview.stdout.splitlines()
            ):
                problems.append("OpenDDE downloads a checkpoint already supplied by the site")
            report["checked"] += 1
            report["cases"].append({
                "id": name, "status": "findings" if problems else "passed",
                "observed": {"exit": preview.returncode, "stdout": preview.stdout},
            })
            report["findings"].extend({"id": name, "message": problem} for problem in problems)
        name = "nupack-software-caller"
        if focus in (None, name):
            caller = scratch / "nupack-caller"
            caller.mkdir()
            argv = [sys.executable, "-B", "-m", "astrolabe", "setup", "--json", "--root", str(install_root),
                    "--software", "nupack", "--nupack-site-packages", "nupack-site"]
            plan = subprocess.run(
                argv, cwd=caller, capture_output=True, text=True, timeout=60, env={**plan_env, "PYTHONPATH": str(root)},
            )
            backend_args = json.loads(plan.stdout).get("backend_args", []) if plan.returncode == 0 else []
            expected = ["--nupack-site-packages", str(caller / "nupack-site")]
            correct = plan.returncode == 0 and backend_args == expected and not install_root.exists()
            report["checked"] += 1
            report["cases"].append({
                "id": name, "status": "passed" if correct else "findings",
                "observed": {"exit": plan.returncode, "backend_args": backend_args, "stderr": plan.stderr},
            })
            if not correct:
                report["findings"].append({"id": name, "message": "NUPACK packages must be relative to the setup caller."})
    if focus is not None and not report["checked"]:
        raise ValueError(f"No installer option case matches {focus!r}")
    return report
