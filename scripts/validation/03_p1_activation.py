"""Exercise setup, activation and run previews without installing or executing a container."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace


SOURCE = Path(__file__).resolve().parents[2]


def isolated_checkout(work):
    checkout = work / "checkout"
    subprocess.run(["git", "init", "-q", checkout], check=True)
    tracked = subprocess.check_output([
        "git", "ls-files", "-z", "--", "astrolabe", "config", "scripts/install.py",
        "scripts/astrolabe", "scripts/installation", "scripts/containers",
        "scripts/validation/verify_layered_deps.py", "container/layers", "container/requirements.runtime.lock",
    ], cwd=SOURCE, text=True)
    for name in filter(None, tracked.split("\0")):
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / name, path, follow_symlinks=False)
    # The installer publishes only tracked config entries.
    subprocess.run(["git", "add", "config"], cwd=checkout, check=True)
    return checkout


def cli(entry, *args, cwd=None):
    result = subprocess.run([entry, *args], cwd=cwd, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise SystemExit(f"{entry} {args}: exit {result.returncode}: {result.stderr}")
    return result.stdout


def offline_preflight(entry, wheel, expect):
    work = Path.cwd()
    cache = work / "download-cache"
    root = work / "offline-root"
    wheelhouse = work / "wheelhouse"
    pip = work / "pip"
    archive = wheelhouse / wheel.name
    body = pip / "http-v2/a/b/c/d/e/build.body"
    for path in (archive, body):
        path.parent.mkdir(parents=True)
        shutil.copyfile(wheel, path)
    setup = [entry, "setup", "--runner-backend", "layered-host", "--root", root,
             "--download-cache", cache, "--no-activate-checkout", "--offline", "--preflight"]
    for software, stage, option, source, payload in (
        ("opendde-v2", "opendde-v2-deps", "--wheelhouse", wheelhouse, archive),
        ("esmfold2", "esmfold2-release-deps", "--pip-source-cache", pip, body),
    ):
        command = [*setup, "--software", software, "--prepare-base", stage, option, source]
        result = subprocess.run(command, text=True, capture_output=True, timeout=60)
        if result.returncode:
            expect(f"#17 {option}", result.stderr.strip(), "preflight JSON")
            continue
        plan = json.loads(result.stdout)
        build = next(row for pin, row in plan["packages"].items() if pin.startswith("wheel=="))
        expect(f"#17 {option} {build['pin']}", build.get("site_file"), str(payload))
        remaining = sum(row["bytes"] for row in plan["packages"].values() if row != build)
        expect(f"#17 {stage} missing bytes", plan["remaining_payload_bytes"], remaining)
        expect(f"#17 {stage} wrote install or cache", root.exists() or cache.exists(), False)
    with archive.open("ab") as stream:
        stream.write(b"damaged")
    bad = subprocess.run([*setup, "--software", "opendde-v2", "--prepare-base", "opendde-v2-deps",
                          "--wheelhouse", wheelhouse], text=True, capture_output=True, timeout=60)
    expect("#17 damaged build wheel rejected", bad.returncode != 0 and "wheel==" in bad.stderr, True)


def verify(work, wheel):
    checkout = isolated_checkout(work)
    caller = work / "caller"
    caller.mkdir()
    os.chdir(caller)
    os.environ.clear()
    os.environ.update(HOME=str(work), TMPDIR=str(work), PYTHONDONTWRITEBYTECODE="1",
                      OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
                      PATH=os.pathsep.join([str(Path(sys.executable).parent), os.defpath]))
    sys.path.insert(0, str(checkout / "scripts"))
    import install
    from astrolabe.cli import launcher
    from astrolabe.cli.dev_wrapper import resolve_default_astrolabe_python
    from containers.apptainer_build import write_python_runner
    from installation import env_setup, qualified_setup
    from omegaconf import OmegaConf

    if install.REPO_ROOT != checkout:
        raise SystemExit("Refusing to activate a non-temporary checkout")
    config = checkout / "config/env"
    entry = checkout / "scripts/astrolabe"
    host = work / "host"
    python = host / "bases/base-v1/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (python.parent / "astrolabe").symlink_to(entry)
    (python.parent.parent / "astrolabe").symlink_to(checkout / "astrolabe")
    recipe = env_setup._load_env_yaml(checkout / "config/third_party_envs.yaml", resolve=False)
    specs = {spec["name"]: spec for spec in recipe["layered_envs"]}
    runner = checkout / "apptainer-runner"
    write_python_runner(runner, apptainer=str(checkout / "no-engine"), sif_path=str(checkout / "no-image"))
    local = config / "runtime_local.json"
    failures = []

    def expect(label, observed, expected):
        if observed != expected:
            failures.append(label)
            print(f"FAIL {label}: {observed}, expected {expected}")
        else:
            print(f"PASS {label}: {observed}")

    def activate_host():
        install._publish_layered_host(
            host, ["base-v1"], [], specs, python, {}, {},
            SimpleNamespace(activate_checkout=True), {"consolidated_tools": []},
        )

    def check(label, expected, env=None, command="run"):
        env = env or {}
        argv = [command, "--help"]
        profile = launcher.runtime_profile(checkout, argv, env)
        if profile is None:
            selected = resolve_default_astrolabe_python(checkout)
        else:
            args, _ = launcher.runtime_command(checkout, argv, profile, env)
            selected = args[0]
        if selected != str(expected):
            raise SystemExit(f"FAIL {label}: {command} --help selected {selected}, expected {expected}")
        print(f"PASS {label}: {command} --help -> {selected}")

    activate_host()
    check("layered-host", python)
    published = qualified_setup.publish_root_entry(host, checkout, python)
    task = checkout / "config/profiling_cpu_example.yaml"

    def hmmer(command, *overrides):
        output = cli(command, "run", "--dry-run", "--standalone", task, *overrides)
        return OmegaConf.create(output).hmmer

    expect("explicit env_local", hmmer(published, "env=env_local").dir, str(python.parent))
    expect("explicit portable env", hmmer(published, "env=env").dir, "/usr/bin")
    explicit_task = cli(published, "run", "--dry-run", "--task", task.stem)
    expect("task-selected portable env", OmegaConf.create(explicit_task).hmmer.dir, "/usr/bin")
    expect("user override", hmmer(published, "hmmer.dir=/user/bin").dir, "/user/bin")
    for label, command in (("published", published), ("checkout", entry)):
        config_hmmer = hmmer(command)
        expect(f"#16 {label} hmmer.dir", config_hmmer.dir, str(python.parent))
        expect(f"#16 {label} jackhmmer", config_hmmer.jackhmmer, str(python.parent / "jackhmmer"))

    image = caller / "example.sif"
    image.touch()
    (caller / "engine").symlink_to(sys.executable)
    setup = ("setup", "--software", "hmmer", "--json")
    plan = json.loads(cli(entry, *setup, "--sif", image.name, "--apptainer-bin", "./engine", "--fpocket-bin", "./engine",
                          "--container-build-cache", "cache", "--hmmer-bin-dir", "tools"))["argv"]
    for flag, path in (("--sif", image), ("--apptainer-bin", caller / "engine"),
                       ("--fpocket-bin", caller / "engine"),
                       ("--container-build-cache", caller / "cache"), ("--hmmer-bin-dir", caller / "tools")):
        expect(f"#18 {flag}", plan[plan.index(flag) + 1], str(path))
    plan = json.loads(cli(entry, *setup, "--from-sif", image.name, "--apptainer-bin", "apptainer",
                          "--fpocket-bin", "fpocket", "--container-python", "python"))["argv"]
    expect("#18 --from-sif", plan[plan.index("--from-sif") + 1], str(image))
    for flag, value in (("--apptainer-bin", "apptainer"), ("--fpocket-bin", "fpocket"),
                        ("--container-python", "python")):
        expect(f"command {flag}", plan[plan.index(flag) + 1], value)

    plan = json.loads(cli(entry, *setup, "--sif", "output.sif", "--apptainer-bin", "python3",
                          "--skip-submodules", "--skip-import-smoke", "--skip-doctor", "--no-nv",
                          "--no-setup-host-envs", "--no-activate-checkout"))["argv"]
    preview = cli(*plan, "--dry-run", cwd=checkout)
    build = shlex.split(next(line for line in preview.splitlines() if "apptainer_build.py " in line))
    expect("#18 installer SIF", build[build.index("--output") + 1], str(caller / "output.sif"))
    engine = Path(build[build.index("--apptainer-bin") + 1])
    expect("#18 installer PATH", engine.resolve(), Path(shutil.which("python3")).resolve())

    profile = {"command": ["run"], "engine": sys.executable, "image": str(image)}
    for flags in (["--dry-run"], ["--explain"], []):
        args, _ = launcher.runtime_command(checkout, ["run", *flags], profile, {"JAX_COMPILATION_CACHE_DIR": ""})
        result = ("--nv" in args, "CUDA_VISIBLE_DEVICES=" in args, "JAX_PLATFORMS=cpu" in args)
        expect(f"#19 {' '.join(['run', *flags])} nv,hide_cuda,cpu", result, (not flags, bool(flags), bool(flags)))

    if wheel:
        offline_preflight(entry, wheel, expect)

    install._write_checkout_activation(runner, dry_run=False)
    check("layered-host to Apptainer", runner)
    explicit = {"ASTROLABE_RUNTIME_CONFIG": str(local)}
    check("explicit host profile", python, explicit)
    python.unlink()
    check("removed host interpreter", runner)
    try:
        launcher.runtime_profile(checkout, ["run", "--help"], explicit)
    except ValueError as error:
        print(f"PASS explicit interpreter error: {error}")
    else:
        raise SystemExit("FAIL invalid explicit host interpreter silently ignored")
    python.symlink_to(sys.executable)
    activate_host()
    check("switch back", python)

    # The pre-existing native format, plus a user-defined command.
    native = [
        {"command": [name], "backend": "native", "python": str(python), "env": {"GH_WEIGHT_AF3": "/models"}}
        for name in ("run", "env", "doctor", "config", "refold", "design", "posthoc")
    ]
    custom = {"command": ["profile"], "backend": "native", "python": str(python)}
    local.write_text(json.dumps({"version": 1, "profiles": [*native, custom]}))
    install._write_checkout_activation(runner, dry_run=False)
    check("legacy native to Apptainer", runner)
    check("additional custom command", python, command="profile")

    local.write_text(json.dumps({"version": 1, "profiles": [dict(custom, command=["run"])]}))
    install._write_checkout_activation(runner, dry_run=False)
    check("custom checkout profile", python)
    local.write_text("{")
    try:
        launcher.runtime_profile(checkout, ["run", "--help"], {})
    except json.JSONDecodeError:
        print("PASS invalid checkout JSON reported")
    else:
        raise SystemExit("FAIL invalid checkout JSON silently ignored")
    if failures:
        raise SystemExit(f"Failed: {', '.join(failures)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Include offline preflight with a locked build wheel.")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="p1-activation-") as work:
        verify(Path(work), options.wheel.absolute() if options.wheel else None)
