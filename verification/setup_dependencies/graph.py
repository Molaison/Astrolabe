"""Finite checks of the production software resolver and installer catalog."""

from itertools import combinations, product
import json
import os
import re
import subprocess
import sys


def _reachable(graph, roots):
    # Enumerate walks by length. Every reachable vertex has a simple path of
    # length at most |V|-1, and every cycle has a closed walk of length <= |V|.
    layers = set(roots)
    seen = layers.copy()
    for _ in range(len(graph)):
        layers = {dep for node in layers for dep in graph[node]}
        seen.update(layers)
    return seen


def _cyclic(graph, vertices):
    for start in vertices:
        layer = {start}
        for _ in range(len(graph)):
            layer = {dep for node in layer for dep in graph[node]}
            if start in layer:
                return True
    return False


def _root_sets(names):
    return [roots for size in range(len(names) + 1) for roots in combinations(names, size)]


def _check_selection(catalog, graph, roots, tokens):
    expected = _reachable(graph, roots)
    cyclic = _cyclic(graph, expected)
    try:
        observed = catalog.resolve_software(tokens)
    except ValueError as error:
        if cyclic and "Cyclic software requirements" in str(error):
            return None
        return f"expected {sorted(expected)}, received {error}"
    if cyclic:
        return f"accepted reachable cycle as {list(observed)}"
    if set(observed) != expected or len(observed) != len(expected):
        return f"expected {sorted(expected)} exactly once, received {list(observed)}"
    if tuple(observed[:len(roots)]) != roots:
        return f"expected the requested roots first in order {roots}, received {observed}"
    return None


def _closed_namespace(catalog, findings):
    names = ("verify_a", "verify_b", "verify_c")
    edges = tuple(product(names, repeat=2))
    selections = _root_sets(names)
    saved = catalog.SOFTWARE
    checked = 0
    first = {}
    try:
        for bits in product((False, True), repeat=len(edges)):
            graph = {name: [] for name in names}
            for (source, destination), present in zip(edges, bits):
                if present:
                    graph[source].append(destination)
            catalog.SOFTWARE = {
                node: catalog.SoftwareSpec(node, "verification", "verification", "", requires=tuple(deps))
                for node, deps in graph.items()
            }
            for roots in selections:
                tokens = [",".join(roots), *roots]
                message = _check_selection(catalog, graph, roots, tokens)
                checked += 1
                if message:
                    kind = "cycle" if _cyclic(graph, _reachable(graph, roots)) else "closure"
                    if kind not in first:
                        first[kind] = {"id": f"bounded-{kind}", "roots": roots, "graph": graph,
                                       "message": message, "violations": 0}
                    first[kind]["violations"] += 1
        catalog.SOFTWARE = {
            names[0]: catalog.SoftwareSpec(names[0], "verification", "verification", "", requires=("missing",)),
        }
        for tokens, diagnostic in ((["missing"], "Unknown software selection"),
                                   ([names[0]], "requires unknown software")):
            checked += 1
            try:
                catalog.resolve_software(tokens)
            except ValueError as error:
                if diagnostic in str(error):
                    continue
                detail = str(error)
            else:
                detail = "selection succeeded"
            findings.append({"id": "unknown-software", "tokens": tokens, "message": detail})
    finally:
        catalog.SOFTWARE = saved
    findings.extend(first.values())
    return checked


def plan_findings(plan, catalog):
    """Check the plan's dependency closure and each immediate ownership edge."""
    for key, kind in (("software", list), ("software_roots", list), ("components", dict)):
        if not isinstance(plan.get(key), kind):
            return [f"missing or invalid {key} in setup plan"]
    selected = plan["software"]
    roots = plan["software_roots"]
    graph = {name: spec.requires for name, spec in catalog.SOFTWARE.items()}
    unknown = (set(roots) | set(selected)) - graph.keys()
    if unknown:
        return [f"unknown software in plan: {sorted(unknown)}"]
    expected = _reachable(graph, roots)
    problems = []
    if set(selected) != expected or len(selected) != len(expected):
        problems.append(f"software should equal {sorted(expected)} once each, received {selected}")
    if set(plan["components"]) != set(selected):
        problems.append("components and selected software differ")
    for name, info in plan["components"].items():
        if name not in graph or info.get("requires") != list(graph[name]):
            problems.append(f"{name}: dependency list differs from catalog")
        if not info.get("required_by"):
            problems.append(f"{name}: missing consumer")
        for dependency in graph.get(name, ()):
            consumers = plan["components"].get(dependency, {}).get("required_by", ())
            if f"software.{name}" not in consumers:
                problems.append(f"{dependency}: missing required_by software.{name}")
    return problems


def collect(root):
    from astrolabe.config import software_catalog as catalog
    from astrolabe.evaluators.backend_catalog import BACKENDS
    from astrolabe.config.environment_plan import IMAGE_SOFTWARE, LICENSED_IMAGE_SOFTWARE
    from scripts import install
    from scripts.installation import container_runtime
    from yaml import safe_load

    findings = []
    graph = {name: spec.requires for name, spec in catalog.SOFTWARE.items()}
    bounded_calls = _closed_namespace(catalog, findings)
    checked = bounded_calls
    names = tuple(graph)
    unknown = {dep for deps in graph.values() for dep in deps} - graph.keys()
    if unknown:
        findings.append({"id": "catalog-edge", "message": f"unknown targets: {sorted(unknown)}"})
    else:
        for size in (1, 2):
            for roots in combinations(names, size):
                checked += 1
                problem = _check_selection(catalog, graph, roots, roots)
                if problem:
                    findings.append({"id": "catalog-closure", "roots": roots, "message": problem})
        for name, roots in catalog.SOFTWARE_PROFILES.items():
            checked += 1
            if set(roots) - graph.keys():
                findings.append({"id": "catalog-profile", "profile": name,
                                 "message": f"unknown roots: {sorted(set(roots) - graph.keys())}"})
            else:
                problem = _check_selection(catalog, graph, tuple(dict.fromkeys(roots)), [name])
                if problem:
                    findings.append({"id": "catalog-profile", "profile": name, "message": problem})

    envs = safe_load((root / "config/third_party_envs.yaml").read_text())["envs"]
    recipe_names = {env["name"] for env in envs}
    if len(recipe_names) != len(envs):
        findings.append({"id": "recipe-ownership", "message": "duplicate host recipe names"})
    result = subprocess.run(
        [sys.executable, "-B", "scripts/installation/env_setup.py", "--plan"], cwd=root,
        capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    observed_recipes = set(json.loads(result.stdout)["environments"]) if not result.returncode else set()
    if result.returncode or observed_recipes != recipe_names:
        findings.append({"id": "recipe-ownership", "message": "host CLI did not resolve the declared recipes",
                         "detail": result.stderr[-3000:]})
    tracked_sources = set(subprocess.check_output(
        ["git", "ls-files", "-z", "--", "vendor"], cwd=root, text=True,
    ).split("\0"))
    for backend in BACKENDS:
        for name in backend.software:
            if name not in graph:
                findings.append({"id": "backend-owner", "backend": backend.name, "software": name,
                                 "message": "backend names software outside the catalog"})
    for name, spec in catalog.SOFTWARE.items():
        for recipe in spec.host_envs:
            if recipe not in recipe_names:
                findings.append({"id": "recipe-ownership", "software": name, "recipe": recipe,
                                 "message": "software names a missing host recipe"})
        for source in spec.submodules:
            if source not in tracked_sources and not any(p.startswith(source + "/") for p in tracked_sources):
                findings.append({"id": "source-ownership", "software": name, "path": source,
                                 "message": "software names a source path absent from Git"})
        if spec.asset_policy.startswith(("public", "gated")) and (
            name not in install.DOWNLOADABLE_ASSET_SOFTWARE and name != "af3-turboab"
        ):
            findings.append({"id": "download-ownership", "software": name, "policy": spec.asset_policy,
                             "message": "catalog promises a public or gated asset without a download owner"})
    unidentified = (IMAGE_SOFTWARE | LICENSED_IMAGE_SOFTWARE | install.DOWNLOADABLE_ASSET_SOFTWARE) - graph.keys()
    for name in sorted(unidentified):
        findings.append({"id": "installer-owner", "software": name,
                         "message": "installer names software outside the catalog"})
    definition = (root / "container/Astrolabe.af3.def").read_text()
    system_recipes = set(re.findall(r"\bsoftware_selected ([a-z0-9-]+)", definition))
    licensed_recipes = {
        name for name in LICENSED_IMAGE_SOFTWARE if f"/opt/gh-build-features/{name}" in definition
    }
    image_recipes = (set(container_runtime.FEATURE_PACKAGES) | set(container_runtime.VENDOR_PACKAGES)
                     | set(container_runtime.CONDA_FEATURE_PACKAGES) | system_recipes | licensed_recipes)
    if not unknown:
        for name in sorted(IMAGE_SOFTWARE & graph.keys()):
            if not _reachable(graph, [name]) & IMAGE_SOFTWARE & image_recipes:
                findings.append({"id": "image-recipe-ownership", "software": name,
                                 "message": "no image recipe in the selected dependency closure"})
    return {"checked": checked, "bounded_calls": bounded_calls, "catalog_software": len(graph),
            "catalog_profiles": len(catalog.SOFTWARE_PROFILES), "backend_declarations": len(BACKENDS),
            "host_recipes": len(envs), "image_features": len(IMAGE_SOFTWARE), "findings": findings}
