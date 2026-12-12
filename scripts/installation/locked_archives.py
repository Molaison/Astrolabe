"""Materialize official locked archives, then install the unlicensed compute base with uv offline."""
from __future__ import annotations

from contextlib import nullcontext
import ast
import fcntl
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import time
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import Request

from installation.package_metadata import (
    Requirement, canonicalize_name, compatible_tags, cpython_tags, default_environment, parse_wheel_filename,
)

from astrolabe.config.software_catalog import af3_install_scope
from astrolabe.utils.asset_download import download_url, open_asset_url, sha256_file, validate_file
from installation.qualified_setup import verified_wheel_inventory


# Public code distributions (not checkpoints). Never selected by --prepare-base.
RELEASE_CODE = {'opendde-v2-deps': {'pin': 'opendde==2.0.0', 'file': 'opendde-2.0.0-py3-none-any.whl', 'url': 'https://files.pythonhosted.org/packages/bc/e7/38cabfd839e73d1dd6bc5dfd9bb251956e1397845c523e29421c7b16ad6c/opendde-2.0.0-py3-none-any.whl', 'bytes': 417826, 'sha256': '35fe1aef16862c7a206d51a159c43598692812d11e0680c9c602524a1ff9a1c4'}, 'esmfold2-release-deps': {'pin': 'esm==3.5.1', 'file': 'esm-3.5.1-py3-none-any.whl', 'url': 'https://files.pythonhosted.org/packages/09/28/6d9bb53783919db12578386c7d605c37f05818ecde6ebe09a77b51cb93c0/esm-3.5.1-py3-none-any.whl', 'bytes': 2829747, 'sha256': 'b0b323d062db320a37bf9311139177b177354b6aa69b3fdd067a0b38933f97c1'}}


def pins(path):
    result = {}
    for line in path.read_text().replace("\\\n", " ").splitlines():
        match = re.match(r"^([\w.-]+)==(\S+)\s+", line)
        if match:
            result[f"{canonicalize_name(match[1])}=={match[2]}"] = set(re.findall(r"--hash=sha256:([a-f0-9]{64})", line))
    return result


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href")
        if tag == "a" and href:
            self.hrefs.append(href)


def official_archive(pin, digests, ranks):
    name, version = pin.split("==")
    candidates = []
    if name in {"torch", "triton"}:
        index = f"https://download.pytorch.org/whl/cu126/{name}/"
        links = Links()
        with open_asset_url(index, timeout=30) as response:
            links.feed(response.read().decode())
        for href in links.hrefs:
            url = urljoin(index, href)
            parts = urlsplit(url)
            digest = parts.fragment.removeprefix("sha256=")
            if digest in digests:
                candidates.append((unquote(parts.path.split("/")[-1]), url.split("#")[0], digest, None))
    else:
        with open_asset_url(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30) as response:
            entries = json.load(response)["urls"]
        for entry in entries:
            digest = entry["digests"]["sha256"]
            if digest in digests:
                candidates.append((entry["filename"], entry["url"], digest, entry["size"]))
    eligible = []
    for filename, url, digest, size in candidates:
        if filename.endswith(".whl"):
            dist, ver, _, wt = parse_wheel_filename(filename)
            matching = ranks.keys() & wt
            if not matching or canonicalize_name(dist) != name or str(ver) != version:
                continue
            rank = min(ranks[tag] for tag in matching)
        elif filename.endswith((".tar.gz", ".zip")):
            rank = len(ranks) + 1
        else:
            continue
        eligible.append((rank, filename, url, digest, size))
    if not eligible:
        raise ValueError(f"No compatible official archive matching the lock for {pin}")
    _, filename, url, digest, size = min(eligible)
    if not size:
        with open_asset_url(Request(url, method="HEAD"), timeout=30) as response:
            size = int(response.headers["Content-Length"])
    return {"pin": pin, "file": filename, "url": url, "sha256": digest, "bytes": size}


def cli_pins(repo, commit, locked, baseline):
    """Resolve the package's declared dependencies, not a model or Rosetta environment."""
    source = subprocess.check_output(["git", "show", f"{commit}:setup.py"], cwd=repo, text=True)
    call = next(node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "setup")
    fields = {kw.arg: kw.value for kw in call.keywords}
    requirements = ast.literal_eval(fields["install_requires"]) + ast.literal_eval(fields["extras_require"])["selectors"]
    # Build the ordinary (non-editable) wheel and the pinned ANTLR sdist locally.
    todo = [Requirement(raw) for raw in (*requirements, "setuptools", "wheel")]
    environment = dict(default_environment(), python_version="3.11", python_full_version="3.11.14", extra="")
    versions = {pin.split("==")[0]: pin for pin in locked}
    groups = {}
    while todo:
        req = todo.pop()
        if req.marker and not req.marker.evaluate(environment):
            continue
        pin = versions.get(canonicalize_name(req.name))
        if not pin or pin.split("==")[1] not in req.specifier:
            raise ValueError(f"No compatible locked distribution for {req} in {baseline}")
        if pin in groups:
            continue
        with open_asset_url("https://pypi.org/pypi/" + pin.replace("==", "/") + "/json", timeout=30) as response:
            deps = json.load(response)["info"].get("requires_dist") or []
        groups[pin] = locked[pin]
        todo.extend(Requirement(raw) for raw in deps)
    return groups


def install_cli(root, repo, revision, cache, archives, packages, uv):
    from containers.overlay_layers import _prefix_lock
    prefix = root / "envs/pose-free-cli"
    with _prefix_lock(prefix):
        root.mkdir(parents=True, exist_ok=True)
        python = prefix / "bin/python"
        marker = prefix / ".astrolabe-source"
        if prefix.exists() and any(prefix.iterdir()) and (not marker.exists() or marker.read_text() != revision):
            raise ValueError(f"Prefix already has another owner or revision: {prefix}")
        if not python.exists():
            subprocess.run([uv, "--no-config", "venv", "--allow-existing", "--no-python-downloads",
                            "--no-project", "--python", "3.11", "--cache-dir", cache, prefix], check=True)
            marker.write_text(revision)
        with tempfile.TemporaryDirectory(prefix=".cli-build.", dir=root) as tmp:
            stage = Path(tmp)
            # Package a pinned committed tree without modifying the source worktree.
            pack = stage / "source.tar"
            paths = ["setup.py", "pyproject.toml", "MANIFEST.in", "run.py", "astrolabe", "config",
                     "resources", "examples/input", "examples/paper", "data/framework_fastas",
                     "data/framework_homologies", "README.md", "LICENSE"]
            subprocess.run(["git", "archive", "-o", pack, revision, "--", *paths], cwd=repo, check=True)
            source = stage / "source"
            with tarfile.open(pack) as tar:
                tar.extractall(source, filter="data")
            lock = stage / "cli.lock"
            lock.write_text("".join(f"{(archives / r['file']).as_uri()} --hash=sha256:{r['sha256']}\n" for r in packages))
            install = [uv, "--no-config", "--offline", "pip", "install", "--python", python, "--cache-dir", cache,
                       "--no-index", "--find-links", archives, "--link-mode=hardlink"]
            subprocess.run([*install, "--no-deps", "--require-hashes", "-r", lock], check=True)
            subprocess.run([*install, "--no-deps", "--no-build-isolation", source], check=True)
        subprocess.run([uv, "--no-config", "--offline", "pip", "check", "--python", python], check=True)
        entry = root / "bin/astrolabe"
        entry.parent.mkdir(exist_ok=True)
        if not entry.exists():
            entry.symlink_to("../envs/pose-free-cli/bin/astrolabe")
        if entry.resolve() != prefix / "bin/astrolabe":
            raise ValueError(f"Unmanaged CLI entry {entry}")
        subprocess.run([entry, "--version"], cwd=root, check=True)
        return entry


def prepare(args, base_spec, root, cache, repo, preview, *, activate_release=False, return_plan=False):
    from containers.overlay_layers import build_host_base_runtime
    from installation.layered_runtime import ensure_uv

    base_id = args.prepare_base
    is_cli = base_id == "pose-free-cli"
    release_deps = base_id in {"opendde-v2-deps", "esmfold2-release-deps"}
    revision = (subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                        (args.cli_revision or "HEAD") + "^{commit}"], cwd=repo, text=True).strip()
                if is_cli else None)
    lockfile = base_spec["lock_file"]
    lockpins = pins(lockfile)
    released = {}
    if release_deps:
        for line in lockfile.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            pin, sha, _, size, url = line.split()
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.netloc not in {
                "files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org",
            }:
                raise ValueError(f"Unrecognized official release source for {pin}")
            released[pin] = dict(pin=pin, file=unquote(parts.path.rsplit("/", 1)[-1]), url=url,
                                 sha256=sha.removeprefix("--hash=sha256:"), bytes=int(size))
    # The sdist in base-v2 needs wheel for a local, isolated PEP 517 build.
    buildpins = pins(repo / "container/requirements.runtime.lock")
    if not any(k.startswith("wheel==") for k in lockpins):
        lockpins.update({k: v for k, v in buildpins.items() if k.startswith("wheel==")})
    if activate_release:
        code = RELEASE_CODE[base_id]
        lockpins[code["pin"]] = {code["sha256"]}
        released[code["pin"]] = code
        if base_id == "esmfold2-release-deps":
            # Dependencies of the Astrolabe child bootstrap, outside Biohub's inference recipe.
            for key in ("jsonschema", "jsonschema-specifications", "rpds-py", "referencing", "attrs",
                        "omegaconf", "antlr4-python3-runtime"):
                if not any(p.startswith(key + "==") for p in lockpins):
                    lockpins.update({p: v for p, v in buildpins.items() if p.startswith(key + "==")})
    archive_dir = cache / "archives"
    if not preview:
        archive_dir.mkdir(parents=True, exist_ok=True)
        os.environ["GH_ASSET_VALIDATION_CACHE"] = str(cache / "validation")
    def packaging_identity(commit):
        return subprocess.check_output(["git", "rev-parse", commit + ":setup.py", commit + ":pyproject.toml"],
                                       cwd=repo, text=True).splitlines()
    manifest_prefix = base_id + "-" + sha256_file(lockfile)[:20]
    spec_identity = packaging_identity(revision) if is_cli else []
    suffix = "-" + "-".join(spec_identity) if is_cli else "-with-code" if activate_release else ""
    catalog_file = cache / (manifest_prefix + suffix + ".archives.json")
    meter_file = cache / "download-meter.json"
    with (nullcontext() if preview else (cache / ".archive-preparation.lock").open("a")) as guard:
        if guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Another package download owns {cache}; retry after it finishes.") from exc
        previous = json.loads(catalog_file.read_text()) if catalog_file.exists() else {}
        if is_cli and not previous:
            # A new scientific or planner commit with identical packaging inputs
            # does not require fetching package metadata or recomputing the lock.
            for prior in sorted(cache.glob(manifest_prefix + "-*.archives.json")):
                candidate = json.loads(prior.read_text())
                candidate_revision = candidate.get("cli_revision")
                if (candidate.get("base") == base_id and candidate_revision and
                        packaging_identity(candidate_revision) == spec_identity):
                    previous = candidate
                    break
        packages = previous.get("packages", {})
        existing_archives = {}
        for prior in sorted(cache.glob("*.archives.json")):
            for pin, row in json.loads(prior.read_text()).get("packages", {}).items():
                if (pin in lockpins and row["sha256"] in lockpins[pin]
                        and row["file"] == Path(row["file"]).name and (archive_dir / row["file"]).is_file()):
                    existing_archives[pin] = row
        if is_cli:
            if packages:
                lockpins = {pin: lockpins[pin] for pin in packages}
            elif args.offline:
                raise ValueError("No cached CLI resolution for this exact source commit")
            else:
                lockpins = cli_pins(repo, revision, lockpins, lockfile)
        version = tuple(map(int, base_spec["python_version"].split(".")))
        tags = list(cpython_tags(version)) + list(compatible_tags(version, "cp" + "".join(map(str, version))))
        ranks = {t: i for i, t in reversed(list(enumerate(tags)))}
        # Release rows already have official filenames and sizes for the body
        # scan below. Supplemental build pins come from the runtime lock.
        if release_deps:
            unresolved = {pin: digests for pin, digests in lockpins.items()
                          if pin not in released and pin not in packages and pin not in existing_archives}
        else:
            unresolved = {pin: digests for pin, digests in lockpins.items()
                          if pin not in packages or not (archive_dir / packages[pin]["file"]).is_file()}
        local = {}
        if unresolved:
            data = verified_wheel_inventory(
                {"selected": unresolved}, {"selected": set(tags)},
                [Path(x).expanduser().resolve() for x in args.pip_source_cache],
                Path(args.wheelhouse).resolve() if args.wheelhouse else None,
            )
            local = {row["pin"]: row for row in data["archives"]}
        for pin, digests in lockpins.items():
            if pin in local:
                row = local[pin]
                packages[pin] = {"pin": pin, "file": row["wheel"], "sha256": row["sha256"],
                                 "bytes": row["bytes"], "site_file": row["source"]}
            elif pin not in packages and pin in existing_archives:
                packages[pin] = existing_archives[pin]
            elif pin not in packages and pin in released:
                packages[pin] = released[pin]
            elif pin not in packages:
                if args.offline:
                    raise ValueError(f"Offline cache lacks a verified entry for {pin}; first fill without --offline")
                packages[pin] = official_archive(pin, digests, ranks)
            row = packages[pin]
            if row.get("url"):
                origin = urlsplit(row["url"])
                if origin.scheme != "https" or origin.netloc not in {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"}:
                    raise ValueError(f"Unexpected package download origin for {pin}; inspect the cache catalog")
            if row["sha256"] not in digests or row["file"] != Path(row["file"]).name or row["bytes"] <= 0:
                raise ValueError(f"Invalid cached identity for {pin}")
        records = [packages[p] for p in lockpins]
        # pip's HTTP cache also retains sdists and PEP 517 build wheels. Match
        # those by size then the exact official lock digest, not a guessed filename.
        source_bodies = {}
        expected_sizes = {row["bytes"] for row in records if not row.get("site_file")
                          and not (archive_dir / row["file"]).is_file()}
        if expected_sizes:
            if args.wheelhouse:
                for body in Path(args.wheelhouse).glob("*.whl"):
                    if body.stat().st_size in expected_sizes:
                        source_bodies.setdefault(body.stat().st_size, []).append(body)
            for source in args.pip_source_cache:
                for body in (Path(source).expanduser() / "http-v2").glob("*/*/*/*/*/*.body"):
                    size = body.stat().st_size
                    if size in expected_sizes:
                        source_bodies.setdefault(size, []).append(body)
        for row in records:
            for body in source_bodies.get(row["bytes"], ()):
                if sha256_file(body) == row["sha256"]:
                    row["site_file"] = str(body.resolve())
                    break
        needed = 0
        for row in records:
            path = archive_dir / row["file"]
            if path.is_file() or row.get("site_file"):
                continue
            part = Path(str(path) + ".part")
            needed += row["bytes"] - (part.stat().st_size if part.is_file() else 0)
        plan = {"base": base_id, "cli_revision": revision if is_cli else None, "root": str(root), "archives": str(archive_dir),
                "packages": packages, "remaining_payload_bytes": needed,
                "af3_install_scope": af3_install_scope(),
                "models": [], "submodules": []}
        if preview:
            if return_plan:
                return plan
            print(json.dumps(plan, indent=2))
            return 0
        write_json(catalog_file, plan)
        meter = json.loads(meter_file.read_text()) if meter_file.exists() else {"charged_bytes": 0, "requests": []}
        budget = args.download_budget_bytes
        if args.offline and needed:
            raise ValueError(f"Offline cache is missing {needed} package bytes")
        if needed and (budget is None or meter["charged_bytes"] + needed > budget):
            raise ValueError(f"Need {needed} more package bytes; pass sufficient --download-budget-bytes")
        print(f"Preparing {base_id}: {needed} new package bytes; archive inventory {catalog_file}", flush=True)
        downloaded = 0
        http_seconds = 0.0
        verify_seconds = 0.0
        for row in records:
            path = archive_dir / row["file"]
            if not path.exists() and row.get("site_file"):
                source = Path(row["site_file"])
                if not source.is_file():
                    raise ValueError(f"Registered read-only wheel is unavailable: {source}")
                path.symlink_to(source)
            if not path.is_file():
                if args.offline:
                    raise ValueError(f"Missing offline package {path}")
                part = Path(str(path) + ".part")
                offset = part.stat().st_size if part.exists() else 0
                charge = row["bytes"] - offset
                if charge < 0 or meter["charged_bytes"] + charge > budget:
                    raise ValueError(f"Invalid partial or transfer budget exceeded for {path}")
                # Reserve before I/O. A killed process cannot lose its accounting.
                meter["charged_bytes"] += charge
                event = dict(file=path.name, offset=offset, reserved_bytes=charge, state="issued")
                meter["requests"].append(event)
                write_json(meter_file, meter)
                transfer = {}
                try:
                    download_url(row["url"], path, minimum_size=row["bytes"], expected_sha256=row["sha256"],
                                 exact_size=row["bytes"], attempts=1, timeout_seconds=60, transfer_receipt=transfer)
                finally:
                    retained = path if path.is_file() else part
                    received = (retained.stat().st_size if retained.exists() else offset) - offset
                    downloaded += received
                    # A short/error read may have transferred bytes the HTTP client
                    # did not return to us; retain its reservation conservatively.
                    if path.is_file():
                        meter["charged_bytes"] -= charge - received
                    http_seconds += transfer.get("http_seconds", 0.0)
                    event.update(transfer)
                    event.update(received_bytes=received, state="complete" if path.is_file() else "partial")
                    write_json(meter_file, meter)
            verification_start = time.monotonic()
            validate_file(path, minimum_size=row["bytes"], expected_sha256=row["sha256"], use_adjacent_stamp=False)
            if path.stat().st_size != row["bytes"]:
                raise ValueError(f"Size mismatch: {path}")
            verify_seconds += time.monotonic() - verification_start
    # Even on first fill, every subsequent solver/build operation is local.
    uv = ensure_uv()  # never bootstrap from an unmetered network source
    os.environ.update(UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PIP_NO_INDEX="1", UV_CACHE_DIR=str(cache / "uv"))
    started = time.monotonic()
    if release_deps:
        from containers.overlay_layers import _prefix_lock
        dest = {"opendde-v2-deps": "opendde-v2", "esmfold2-release-deps": "esmfold2"}[base_id] if activate_release else base_id
        prefix = root / "envs" / dest
        python = prefix / "bin/python"
        with _prefix_lock(prefix):
            marker = prefix / ".astrolabe-dependency-lock"
            identity = sha256_file(lockfile)
            if prefix.exists() and any(prefix.iterdir()) and (not marker.exists() or marker.read_text() != identity):
                raise ValueError(f"Refusing to change unmatched dependency prefix {prefix}")
            prefix.mkdir(exist_ok=True)
            marker.write_text(identity)
            if not python.is_file():
                subprocess.run([uv, "--no-config", "venv", "--allow-existing", "--no-python-downloads",
                                "--no-project", "--python", "3.12", "--cache-dir", cache / "uv", prefix], check=True)
            install = [uv, "--no-config", "--offline", "pip", "install", "--no-index", "--find-links", archive_dir,
                       "--link-mode=hardlink", "--cache-dir", cache / "uv", "--no-deps", "--require-hashes", "--python", python]
            code_pin = RELEASE_CODE[base_id]["pin"]
            with tempfile.TemporaryDirectory(dir=root) as temp:
                resolved = Path(temp) / "deps.txt"
                resolved.write_text("".join(f"{(archive_dir/r['file']).as_uri()} --hash=sha256:{r['sha256']}\n"
                                             for r in records if r["pin"] != code_pin))
                subprocess.run([*install, "-r", resolved], check=True)
                # Check the entire locked dependency prefix before adding model code.
                if not activate_release or not (prefix / "model-code.json").exists():
                    subprocess.run([uv, "--no-config", "--offline", "pip", "check", "--python", python], check=True)
                if activate_release:
                    code = RELEASE_CODE[base_id]
                    resolved.write_text(f"{(archive_dir/code['file']).as_uri()} --hash=sha256:{code['sha256']}\n")
                    subprocess.run([*install, "-r", resolved], check=True)
                    write_json(prefix / "model-code.json", code)
            subprocess.run([python, "-I", "-c", "import biotite, scipy, torch; print(torch.__version__, torch.version.cuda)"],
                           cwd=root, check=True)
            receipt = {"status": "installed-software" if activate_release else "installed-dependencies", "python": str(python), "lock_sha256": identity,
                       "software": base_id, "models_installed": False, "source_checkouts": [],
                       "install_seconds": time.monotonic()-started, "downloaded_package_bytes": downloaded,
                       "http_seconds": http_seconds, "archive_validation_seconds": verify_seconds,
                       "archive_inventory": str(catalog_file)}
            write_json(prefix / "dependencies.json", receipt)
            print(json.dumps(receipt))
        return 0
    if is_cli:
        entry = install_cli(root, repo, revision, cache / "uv", archive_dir, records, uv)
        receipt = {"status": "installed-pose-free-cli", "entry": str(entry), "source_commit": revision,
                   "install_seconds": time.monotonic()-started, "downloaded_package_bytes": downloaded,
                       "http_seconds": http_seconds, "archive_validation_seconds": verify_seconds,
                   "archive_inventory": str(catalog_file), "pyrosetta_selected": False}
        write_json(root / "pose-free-install.json", receipt)
        print(json.dumps(receipt))
        return 0
    build_host_base_runtime("base-v2", repo_root=repo, root_prefix=root, uv_bin=uv,
                            uv_cache_dir=cache / "uv", install_astrolabe=False,
                            extra_uv_args=("--no-index", "--find-links", str(archive_dir)))
    print(json.dumps({"status": "installed-compute-base", "python": str(root / "bases/base-v2/bin/python"),
                      "install_seconds": time.monotonic()-started, "downloaded_package_bytes": downloaded,
                       "http_seconds": http_seconds, "archive_validation_seconds": verify_seconds,
                      "meter": str(meter_file), "models_installed": False}))
    return 0
