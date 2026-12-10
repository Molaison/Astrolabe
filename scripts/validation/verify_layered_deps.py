#!/usr/bin/env python3
"""Audit declared vendor manifests and check Level 0 thin-layer resolution.

Reports use schema_version 1. Each tool has independent manifest_audit and l0
receipts. A catalog mismatch or resolver failure exits 1; invalid CLI arguments
exit 2. Missing or unsupported vendor sources are coverage gaps, not failures.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

import yaml
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet

REPO_ROOT = Path(__file__).resolve().parents[2]
# An installed regular "scripts" package shadows the repo's namespace on Python 3.9.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
if __name__ == "__main__":
    sys.dont_write_bytecode = True
from installation.layered_runtime import (
    AF3_CORE_OVERRIDE,
    canonical_layer_software,
    detect_overconstrained_specs,
    ensure_uv,
    load_core_pins,
    resolve_thin_layer_with_uv,
)

CATALOG = REPO_ROOT / "container/layers/relaxations.yaml"
FINDING_KINDS = {
    "exact_pin", "narrow_tilde_pin", "non_inference_bloat", "conservative_python_cap",
}
COMPATIBILITY_STATUSES = {"candidate_relax_pending_gpu_canary", "verify"}
MAX_MANIFEST_BYTES = 4 * 1024 * 1024


class CatalogLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently replacing declarations."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"duplicate key at {node.start_mark}")
        return mapping


def _mapping(value, label):
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return value


def _string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _list(value, label):
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def _strings(value, label):
    return [_string(item, label) for item in _list(value, label)]


def _relative(value, label):
    path = PurePosixPath(_string(value, label))
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or path.as_posix() != value or "\\" in value or "\0" in value):
        raise ValueError(f"{label} must be a normalized relative path: {value!r}")
    return value


def _contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{relative!r} resolves outside {root}")
    return path


def _catalog_file(root, relative, label):
    path = _contained(root, _relative(relative, label))
    if not path.is_file():
        raise ValueError(f"{label} does not name an existing file: {path}")
    return path


def load_catalog(path: str | Path) -> dict:
    """Return the schema-1 mapping after validating all declarations and local inputs."""
    path = Path(path).absolute()
    root = path.parent.resolve()
    try:
        catalog = _mapping(yaml.load(path.read_text(encoding="utf-8"), Loader=CatalogLoader), "catalog")
        if type(catalog.get("schema_version")) is not int or catalog["schema_version"] != 1:
            raise ValueError("expected schema_version: 1")
        bases = _mapping(catalog.get("bases"), "bases")
        tools = _mapping(catalog.get("tools"), "tools")
        if not bases or not tools:
            raise ValueError("bases and tools must not be empty")
        for name, raw_base in bases.items():
            if not re.fullmatch(r"base-v[1-9][0-9]*", name):
                raise ValueError(f"invalid base ID: {name!r}")
            label = f"bases.{name}"
            base = _mapping(raw_base, label)
            version = _string(base.get("python_version"), f"{label}.python_version")
            if not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", version):
                raise ValueError(f"{label}.python_version must be major.minor[.patch]")
            _string(base.get("python_platform"), f"{label}.python_platform")
            _strings(base.get("extra_index_urls"), f"{label}.extra_index_urls")
            core = _catalog_file(root, base.get("core_file"), f"{label}.core_file")
            _catalog_file(root.parent, base.get("lock_file"), f"{label}.lock_file")
            try:
                load_core_pins(core)
            except ValueError as exc:
                raise ValueError(f"{label}.core_file ({core}): {exc}") from exc

        requirements = set()
        for name, raw_tool in tools.items():
            label = f"tools.{name}"
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
                raise ValueError(f"invalid tool ID: {name!r}")
            tool = _mapping(raw_tool, label)
            assigned = _string(tool.get("assigned_base"), f"{label}.assigned_base")
            if assigned not in bases:
                raise ValueError(f"{label}.assigned_base references unknown base {assigned!r}")
            requirement = tool["requirement_file"]
            if requirement is not None:
                _catalog_file(root, requirement, f"{label}.requirement_file")
                requirements.add(requirement)
            manifests = {
                _relative(source, f"{label}.manifest_paths")
                for source in _list(tool.get("manifest_paths"), f"{label}.manifest_paths")
            }
            for field in ("upstream_overconstrained", "stripped_non_inference_deps"):
                for raw in _list(tool.get(field), f"{label}.{field}"):
                    entry = _mapping(raw, f"{label}.{field}")
                    source = _relative(entry.get("source"), f"{label}.{field}.source")
                    if source not in manifests:
                        raise ValueError(f"{label}.{field} source {source!r} is not in manifest_paths")
                    _string(entry.get("spec"), f"{label}.{field}.spec")
                    if field == "upstream_overconstrained":
                        kind = _string(entry.get("kind"), f"{label}.{field}.kind")
                        if kind not in FINDING_KINDS:
                            raise ValueError(f"{label}.{field} has unknown finding kind {kind!r}")
            _strings(tool.get("relaxed_specs"), f"{label}.relaxed_specs")
            overrides = _mapping(tool.get("allowlisted_core_overrides"), f"{label}.allowlisted_core_overrides")
            if overrides and (name != "alphafold3" or overrides != AF3_CORE_OVERRIDE):
                raise ValueError(f"{label}: only AF3 Triton 3.1.0 in subprocess /opt/af3-runtime may override a core pin")
            status = _string(tool.get("compatibility_status"), f"{label}.compatibility_status")
            if status == "retired":
                raise ValueError(f"{label}: retired tools cannot have a layer")
            if status not in COMPATIBILITY_STATUSES:
                raise ValueError(f"{label}: invalid compatibility_status {status!r}")
            if "note" in tool or requirement is None:
                _string(tool["note"], f"{label}.note")

        orphaned = {item.relative_to(root).as_posix() for item in (root / "tools").glob("*.in")} - requirements
        if orphaned:
            raise ValueError(f"orphan tool requirements: {', '.join(sorted(orphaned))}")
    except (OSError, KeyError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return catalog


def _requirements(text):
    specs, notes = [], []
    for line in re.sub(r"\\\r?\n[ \t]*", " ", text).splitlines():
        spec = re.split(r"\s+#|\s+--hash=", line.strip(), maxsplit=1)[0]
        if not spec or spec.startswith("#"):
            continue
        if spec.startswith(("-r", "-c", "-e", "--requirement", "--constraint", "--editable")):
            notes.append(f"not following requirements directive: {spec}")
        elif not spec.startswith("-"):
            specs.append(spec)
    return specs, notes


def _python_spec(bound):
    return f"requires-python: {_string(bound, 'Python requirement')}"


def _poetry_specs(dependencies):
    specs, notes = [], []
    for name, entry in _mapping(dependencies, "Poetry dependencies").items():
        if isinstance(entry, dict):
            if set(entry) - {"version", "optional", "extras", "markers", "source"}:
                notes.append(f"unsupported Poetry dependency declaration: {name}")
                continue
            extras = entry.get("extras", [])
            package = name + ("[" + ",".join(_strings(extras, "Poetry extras")) + "]" if extras else "")
            marker = "; " + _string(entry["markers"], "Poetry marker") if "markers" in entry else ""
            version = entry.get("version", "*")
        else:
            package, marker, version = name, "", entry
        if not isinstance(version, str) or "||" in version:
            notes.append(f"unsupported Poetry version constraint: {name}")
            continue
        version = version.strip()
        if version.startswith(("~", "^")) and not version.startswith("~="):
            operator, low = version[0], version[1:]
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", low):
                notes.append(f"unsupported Poetry version constraint: {name} {version}")
                continue
            parts = [int(part) for part in low.split(".")]
            pivot = min(1, len(parts) - 1) if operator == "~" else next(
                (i for i, part in enumerate(parts) if part), len(parts) - 1,
            )
            upper = ".".join(map(str, parts[:pivot] + [parts[pivot] + 1]))
            version = f"~={low}" if operator == "~" and len(parts) == 3 else f">={low},<{upper}"
        elif version and version != "*" and version[0].isdigit():
            version = "==" + version
        if version == "*":
            version = ""
        if name == "python":
            if version:
                specs.append(_python_spec(version))
        else:
            specs.append(package + version + marker)
    return specs, notes


def _pyproject(text):
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            return [], ["TOML parser unavailable; use Python 3.11+ or existing tomli"], False
    data = tomllib.loads(text)
    project = data.get("project", {})
    specs = _strings(project.get("dependencies", []), "project.dependencies")
    for dependencies in project.get("optional-dependencies", {}).values():
        specs.extend(_strings(dependencies, "project.optional-dependencies"))
    if "requires-python" in project:
        specs.append(_python_spec(project["requires-python"]))

    dynamic = {"dependencies", "optional-dependencies", "requires-python"}.intersection(project.get("dynamic", []))
    notes = [f"dynamic project.{field} cannot be read statically" for field in sorted(dynamic)]
    poetry = data.get("tool", {}).get("poetry", {})
    groups = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
    groups.extend(group.get("dependencies", {}) for group in poetry.get("group", {}).values())
    for group in groups:
        entries, limitations = _poetry_specs(group)
        specs.extend(entries)
        notes.extend(limitations)
    return specs, notes, "project" in data or bool(poetry)


def _setup_py(text):
    tree = ast.parse(text)
    assignments = {}
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = None if target.id in assignments else statement.value
    specs, notes = [], []
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not (
            isinstance(node.func, ast.Name) and node.func.id == "setup"
            or isinstance(node.func, ast.Attribute) and node.func.attr == "setup"
        ):
            continue
        found = True
        for arg in node.keywords:
            if arg.arg is None:
                notes.append("setup(**kwargs) cannot be read statically")
            if arg.arg not in {"install_requires", "extras_require", "python_requires"}:
                continue
            value = assignments.get(arg.value.id) if isinstance(arg.value, ast.Name) else arg.value
            try:
                literal = ast.literal_eval(value)
            except (ValueError, TypeError):
                notes.append(f"dynamic setup.{arg.arg} cannot be read statically")
                continue
            if arg.arg == "python_requires":
                specs.append(_python_spec(literal))
            elif arg.arg == "install_requires":
                specs.extend(_strings(list(literal) if isinstance(literal, tuple) else literal, arg.arg))
            else:
                for dependencies in _mapping(literal, arg.arg).values():
                    specs.extend(_strings(list(dependencies) if isinstance(dependencies, tuple) else dependencies, arg.arg))
    return specs, notes, found


def _conda_spec(spec):
    # Ignore channel and build selectors; the audit tracks the version constraint.
    spec = spec.split("::", 1)[-1]
    pin = re.fullmatch(r"([\w.-]+)\s*=\s*([^=<>!, ]+)(?:=[^ ]+)?", spec)
    return f"{pin[1]}=={pin[2]}" if pin else spec


def _environment(text):
    env = _mapping(yaml.safe_load(text), "environment")
    specs = []
    notes = []
    for entry in _list(env.get("dependencies", []), "environment.dependencies"):
        if isinstance(entry, str):
            specs.append(_conda_spec(entry))
        elif isinstance(entry, dict) and set(entry) == {"pip"}:
            entries, limitations = _requirements("\n".join(_strings(entry["pip"], "environment pip dependencies")))
            specs.extend(entries)
            notes.extend(limitations)
        else:
            notes.append("unsupported entry in environment.dependencies")
    return specs, notes, "dependencies" in env


def _read_manifest(path):
    if path.suffix in {".txt", ".in"}:
        reader = lambda text: (*_requirements(text), True)
    elif path.name == "pyproject.toml":
        reader = _pyproject
    elif path.name == "setup.py":
        reader = _setup_py
    elif path.suffix in {".yml", ".yaml"}:
        reader = _environment
    else:
        return [], ["unsupported manifest format"], False
    with path.open("rb") as stream:
        data = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(data) > MAX_MANIFEST_BYTES:
        return [], [f"manifest exceeds {MAX_MANIFEST_BYTES} bytes"], False
    return reader(data.decode("utf-8-sig"))


def _spec_key(spec):
    """Match requirements despite cosmetic whitespace or a Python field spelling."""
    prefix = re.match(r"^(?:requires-python|python_requires|python)(?=\s|[=<>!~:])", spec, re.I)
    if prefix:
        bound = re.sub(r"^(?::|=(?=\s*['\"]))", "", spec[prefix.end():].strip()).strip()
        try:
            return ("python", SpecifierSet(bound.strip("'\"")))
        except InvalidSpecifier:
            pass
    try:
        return Requirement(spec)
    except InvalidRequirement:
        normalized = _conda_spec(spec)
        if normalized != spec:
            return _spec_key(normalized)
        return spec.strip()


def audit_manifests(tool, vendor_root):
    selected = {
        (entry["source"], _spec_key(entry["spec"]), entry["kind"])
        for entry in tool["upstream_overconstrained"]
    }
    manifests, observed, unmatched = {}, [], []
    for source in dict.fromkeys(tool["manifest_paths"]):
        try:
            path = _contained(vendor_root, source)
            if not path.exists():
                manifests[source] = {"status": "MISSING", "notes": ["vendor source not present"]}
                continue
            if not path.is_file():
                raise ValueError("not a regular file")
            specs, notes, supported = _read_manifest(path)
            if not supported and not notes:
                notes = ["no supported static dependency fields found"]
            status = ("PARTIAL" if notes else "AUDITED") if supported else "UNSUPPORTED"
            manifests[source] = {"status": status, "notes": notes, "spec_count": len(specs)}
        except (OSError, ValueError, SyntaxError, RuntimeError, yaml.YAMLError) as exc:
            manifests[source] = {"status": "ERROR", "notes": [str(exc)]}
            continue

        present = {_spec_key(spec) for spec in specs}
        findings = detect_overconstrained_specs(dict.fromkeys(specs))
        observed_keys = {(_spec_key(item["spec"]), item["kind"]) for item in findings}
        for item in findings:
            tracked = (source, _spec_key(item["spec"]), item["kind"]) in selected
            observed.append({**item, "source": source, "tracked": tracked})
        for field in ("upstream_overconstrained", "stripped_non_inference_deps"):
            for item in tool[field]:
                if item["source"] != source:
                    continue
                key = _spec_key(item["spec"])
                if (key, item["kind"]) in observed_keys if field == "upstream_overconstrained" else key in present:
                    continue
                if status in {"AUDITED", "PARTIAL", "UNSUPPORTED"}:
                    unmatched.append({**item, "field": field, "status": "MISMATCH" if status == "AUDITED" else "UNVERIFIED"})

    statuses = {item["status"] for item in manifests.values()}
    if "ERROR" in statuses or any(item["status"] == "MISMATCH" for item in unmatched):
        status = "FAIL"
    elif not statuses & {"AUDITED", "PARTIAL"}:
        status = "SKIPPED"
    elif statuses == {"AUDITED"}:
        status = "PASS"
    else:
        status = "PARTIAL"
    return {"status": status, "manifests": manifests, "findings": observed, "unmatched": unmatched}


def _resolve(tool, base, root, audit_only, bin_dir=None):
    if audit_only:
        return {"status": "SKIPPED", "reason": "audit-only"}
    if tool["requirement_file"] is None:
        return {"status": "SKIPPED", "reason": tool["note"]}
    input_file = root / tool["requirement_file"]
    try:
        uv = ensure_uv(bin_dir)
    except (OSError, RuntimeError) as exc:
        return {"status": "FAIL", "reason": f"{exc}. To install the pinned uv, rerun with --bootstrap-uv."}
    override = os.environ.get("ASTROLABE_UV_BIN")
    os.environ["ASTROLABE_UV_BIN"] = str(uv)
    try:
        resolved = resolve_thin_layer_with_uv(
            root / base["core_file"], input_file,
            python_version=base["python_version"], python_platform=base["python_platform"],
            base_lock_file=root.parent / base["lock_file"],
            extra_index_urls=base["extra_index_urls"],
            allowlisted_overrides=tool["allowlisted_core_overrides"],
        )
        specs, _ = _requirements(input_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError) as exc:
        return {"status": "FAIL", "reason": str(exc)}
    finally:
        if override is None:
            os.environ.pop("ASTROLABE_UV_BIN", None)
        else:
            os.environ["ASTROLABE_UV_BIN"] = override
    l0 = {"status": "PASS", "resolved_packages": resolved.shared_packages}
    if resolved.subprocess_packages is not None:
        l0.update(mode="subprocess", subprocess_packages=resolved.subprocess_packages)
    else:
        l0["mode"] = "incremental" if specs else "base_only"
    return l0


def _table(report):
    rows = ["| Tool | Base | Manifest audit | L0 | Detail |", "| --- | --- | --- | --- | --- |"]
    for name, tool in report["tools"].items():
        audit, l0 = tool["manifest_audit"], tool["l0"]
        counts = Counter(item["status"] for item in audit["manifests"].values())
        detail = ", ".join(f"{count} {status.lower()}" for status, count in sorted(counts.items()))
        if not counts:
            detail = "no declared manifests"
        detail += f"; {len(audit['findings'])} findings"
        if l0["status"] == "PASS":
            detail += f"; {l0['mode']}, {len(l0['resolved_packages'])} shared packages"
            if "subprocess_packages" in l0:
                detail += f", {len(l0['subprocess_packages'])} subprocess packages"
        else:
            detail += "; " + l0["reason"].splitlines()[0]
        detail = detail.replace("|", r"\|")
        rows.append(f"| {name} | {tool['assigned_base']} | {audit['status']} | {l0['status']} | {detail} |")
    return "\n".join(rows)


def _markdown(report):
    lines = [
        "# Layered dependency validation", "",
        f"Catalog: `{report['catalog']}`", f"Vendor root: `{report['vendor_root']}`",
        f"Audit-only: {report['audit_only']}", "",
        _table(report),
        "", "L0 checks dependency resolution only. It does not qualify a runtime or GPU canary.",
    ]
    if "catalog_error" in report:
        lines.extend(["", report["catalog_error"]])
    for name, tool in report["tools"].items():
        audit = tool["manifest_audit"]
        target = tool["base"]
        lines.extend([
            "", f"## {name}", "",
            f"Python {target['python_version']} / {target['python_platform']}; "
            f"core `{target['core_file']}`; lock `{target['lock_file']}`.",
            f"Compatibility: `{tool['compatibility_status']}`.",
        ])
        if tool["note"]:
            lines.append(tool["note"])
        for source, manifest in audit["manifests"].items():
            detail = "; ".join(manifest["notes"])
            lines.append(f"- {manifest['status']} `{source}`" + (f": {detail}" if detail else ""))
        for item in audit["findings"]:
            tracking = "tracked" if item["tracked"] else "untracked"
            lines.append(f"- {tracking} {item['kind']}: `{item['spec']}` in `{item['source']}`")
        for item in audit["unmatched"]:
            lines.append(f"- {item['status']} {item['field']}: `{item['spec']}` in `{item['source']}`")
        for spec in tool["relaxed_specs"]:
            lines.append(f"- Candidate change: {spec}")
        for item in tool["stripped_non_inference_deps"]:
            lines.append(f"- Omitted from candidate: `{item['spec']}` in `{item['source']}`")
        if tool["l0"]["status"] == "FAIL":
            lines.extend(["", tool["l0"]["reason"]])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--vendor-root", type=Path, default=REPO_ROOT / "vendor",
                        help="local vendor checkout root (default: repository vendor/)")
    parser.add_argument("--tools", nargs="+", action="extend", metavar="NAME",
                        help="catalog tool names, separated by spaces (default: all tools)")
    parser.add_argument("--audit-only", action="store_true", help="audit without running the uv resolver")
    parser.add_argument("--report-json", type=Path, metavar="PATH", help="write a JSON report to PATH")
    parser.add_argument("--report-md", type=Path, metavar="PATH", help="write a Markdown report to PATH")
    parser.add_argument("--bootstrap-uv", action="store_true",
                        help="Install pinned uv if no executable override or PATH uv is available.")
    parser.add_argument("--bin-dir", type=Path, default=Path.home() / ".local/bin",
                        help="uv bootstrap destination (default: ~/.local/bin).")
    args = parser.parse_args(argv)
    if args.report_json and args.report_md and args.report_json.resolve() == args.report_md.resolve():
        parser.error("--report-json and --report-md need different output paths")
    vendor = args.vendor_root.resolve()
    report = {
        "schema_version": 1, "catalog": str(CATALOG), "vendor_root": str(vendor),
        "audit_only": args.audit_only, "tools": {},
    }
    code = 0
    try:
        catalog = load_catalog(CATALOG)
    except ValueError as exc:
        report["catalog_error"] = str(exc)
        print(str(exc), file=sys.stderr)
        code = 1
    else:
        names = list(dict.fromkeys(canonical_layer_software(name) for name in (args.tools or catalog["tools"])))
        unknown = [name for name in names if name not in catalog["tools"]]
        if unknown:
            parser.error(f"unknown catalog tool(s): {', '.join(unknown)}; choose from {', '.join(catalog['tools'])}")
        for name in names:
            tool = catalog["tools"][name]
            base = catalog["bases"][tool["assigned_base"]]
            audit = audit_manifests(tool, vendor)
            l0 = _resolve(tool, base, CATALOG.parent, args.audit_only,
                          args.bin_dir if args.bootstrap_uv else None)
            report["tools"][name] = {
                "assigned_base": tool["assigned_base"], "base": base,
                "compatibility_status": tool["compatibility_status"],
                "requirement_file": tool["requirement_file"],
                "note": tool.get("note", ""),
                "relaxed_specs": tool["relaxed_specs"],
                "stripped_non_inference_deps": tool["stripped_non_inference_deps"],
                "allowlisted_core_overrides": tool["allowlisted_core_overrides"],
                "manifest_audit": audit, "l0": l0,
            }
            if audit["status"] == "FAIL" or l0["status"] == "FAIL":
                code = 1

    report["summary"] = {
        "tool_count": len(report["tools"]),
        **{
            field: dict(Counter(tool[field]["status"] for tool in report["tools"].values()))
            for field in ("manifest_audit", "l0")
        },
        "status": "FAIL" if code else "PASS",
    }
    if report["tools"]:
        print(_table(report))
    outputs = (
        (args.report_json, lambda: json.dumps(report, indent=2, sort_keys=True) + "\n"),
        (args.report_md, lambda: _markdown(report)),
    )
    for path, render in outputs:
        if path is not None:
            try:
                path.write_text(render(), encoding="utf-8")
            except OSError as exc:
                print(f"could not write {path}: {exc}", file=sys.stderr)
                code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
