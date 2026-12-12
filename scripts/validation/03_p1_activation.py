"""Check checkout activation and launcher command selection without executing a container."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace


SOURCE = Path(__file__).resolve().parents[2]


def verify(checkout):
    config = checkout / "config/env"
    config.mkdir(parents=True)
    shutil.copy2(SOURCE / "config/env_container.yaml", checkout / "config")
    (checkout / "scripts").mkdir()
    shutil.copy2(SOURCE / "scripts/install.py", checkout / "scripts")
    for directory in ("astrolabe", "scripts/installation", "scripts/containers"):
        (checkout / directory).symlink_to(SOURCE / directory)
    sys.path.insert(0, str(checkout / "scripts"))
    import install
    from astrolabe.cli import launcher
    from astrolabe.cli.dev_wrapper import resolve_default_astrolabe_python
    from containers.apptainer_build import write_python_runner

    if install.REPO_ROOT != checkout:
        raise SystemExit("Refusing to activate a non-temporary checkout")
    host = checkout / "host"
    python = host / "bases/base-v1/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    runner = checkout / "apptainer-runner"
    write_python_runner(runner, apptainer=str(checkout / "no-engine"), sif_path=str(checkout / "no-image"))
    local = config / "runtime_local.json"

    def activate_host():
        install._publish_layered_host(
            host, ["base-v1"], [], {"base-v1": {}}, python, {}, {},
            SimpleNamespace(activate_checkout=True), {},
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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="p1-activation-", dir="/tmp/zpzeng") as work:
        verify(Path(work))
