"""Installed CLI bootstrap; machine runtime configuration is separate from cases.

Only the standard library and the data-only path flags are imported at bootstrap.
Native Python installations need no profile. Container installations can put a
command-scoped profile in config/env/runtime_local.json (not in a case YAML).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from astrolabe.cli import cli_path_options as path_options


_CPU_POSTHOC = {("posthoc", "ph-batch"), ("posthoc", "membrane-composition")}


def _is_executable_interpreter(value):
    path = Path(value)
    return path.is_absolute() and path.is_file() and os.access(str(path), os.X_OK)


def command_words(argv):
    """Skip supported global options without searching arbitrary option values."""
    i = 0
    while i < len(argv):
        word = argv[i]
        if word in ("--debug", "--autoselect-gpu") or word.startswith(path_options.CONFIG_DIR + "="):
            i += 1
        elif word == path_options.CONFIG_DIR and i + 1 < len(argv):
            i += 2
        else:
            return argv[i:]
    return []


def _is_cached_host_setup(argv):
    """A host provisioning request must not be sent to the runtime it sets up."""
    words = command_words(argv)
    if words[:1] != ["setup"]:
        return False
    for index, token in enumerate(words[1:], start=1):
        if token in ("--command", "--"):
            break  # remaining tokens belong to the inspected task
        if token == "--cached-site" or token.startswith("--cached-site="):
            return True
        if token == "--runner-backend=cached-host":
            return True
        if token == "--runner-backend" and words[index + 1:index + 2] == ["cached-host"]:
            return True
    return False


def host_runtime_profiles(python, env, *, layered=False):
    """Command group published by native and layered-host setup."""
    commands = ("run", "env", "doctor", "config", "refold", "design", "posthoc")
    if layered:
        commands += ("paper",)
    return [
        {"command": [name], "backend": "native", "python": str(python), "env": env}
        for name in commands
    ]


def _checkout_host_defaults(profiles):
    # Older checkouts have no ownership marker. Match the full generated group,
    # not arbitrary native commands, before checking a possibly removed Python.
    for entry in profiles:
        if not isinstance(entry, dict) or entry.get("command") != ["run"]:
            continue
        python, env = entry.get("python"), entry.get("env")
        if not isinstance(python, str) or not Path(python).is_absolute():
            continue
        if not isinstance(env, dict) or not all(key and isinstance(value, str) for key, value in env.items()):
            continue
        for layered, required in ((True, "PYTHONPATH"), (False, "GH_WEIGHT_AF3")):
            if required not in env:
                continue
            defaults = host_runtime_profiles(python, env, layered=layered)
            if all(profile in profiles for profile in defaults):
                return defaults
    return ()


def runtime_profile(root, argv, env):
    if env.get("ASTROLABE_RUNTIME_ACTIVE") == "1":
        return None
    path = Path(env.get("ASTROLABE_RUNTIME_CONFIG", str(root / "config/env/runtime_local.json"))).expanduser()
    if not path.exists():
        if "ASTROLABE_RUNTIME_CONFIG" in env:
            raise ValueError(f"Astrolabe runtime profile does not exist: {path}")
        return None
    settings = json.loads(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError(f"{path}: expected a runtime configuration mapping")
    if settings.get("version") != 1:
        raise ValueError(f"Unsupported Astrolabe runtime profile: {path}")
    profiles = settings.get("profiles", [])
    if not isinstance(profiles, list):
        raise ValueError(f"{path}: profiles must be a list")
    inactive = ()
    if "ASTROLABE_RUNTIME_CONFIG" not in env and not path.is_symlink():
        overlay = path.with_name("env_local.yaml")
        if overlay.is_symlink() and overlay.resolve() == (root / "config/env_container.yaml").resolve():
            inactive = _checkout_host_defaults(profiles)
    words = command_words(argv)
    run_profile = None
    for index, profile in enumerate(profiles):
        if profile in inactive:
            continue
        field = f"{path}: profiles[{index}]"
        _validate_runtime_profile(profile, field)
        prefix = profile["command"]
        if prefix and words[:len(prefix)] == prefix:
            return profile
        if prefix == ["run"] and run_profile is None:
            run_profile = profile
    # Existing container installations already configure the CPU dependencies
    # through "run". An explicit posthoc profile still takes precedence.
    if tuple(words[:2]) in _CPU_POSTHOC or words[:2] == ["design", "ph-binder"]:
        return run_profile
    return None


def _validate_runtime_profile(profile, field="runtime profile"):
    if not isinstance(profile, dict):
        raise ValueError(f"{field}: expected a mapping")
    for key in ("command", "binds", "forward_env"):
        value = profile.get(key, [] if key != "command" else None)
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            raise ValueError(f"{field}.{key}: expected a list of nonempty strings")
    backend = profile.get("backend", "apptainer")
    if backend not in ("apptainer", "native"):
        raise ValueError(f"{field}.backend: unsupported runtime backend {backend!r}")
    required_paths = ("python",) if backend == "native" else ("engine", "image")
    for key in required_paths:
        if not isinstance(profile.get(key), str) or not profile[key].strip():
            raise ValueError(f"{field}.{key}: expected a nonempty path")
    if backend == "native" and not _is_executable_interpreter(profile["python"]):
        raise ValueError(f"{field}.python: expected an executable absolute interpreter")
    if backend == "native" and any(profile.get(key) for key in ("engine", "image", "binds")):
        raise ValueError(f"{field}: native runtime profiles do not support container engines, images or binds")
    for key in ("python", "repo_mount"):
        if key in profile and (not isinstance(profile[key], str) or not profile[key].strip()):
            raise ValueError(f"{field}.{key}: expected a nonempty string")
    if "host_pid_namespace" in profile and not isinstance(profile["host_pid_namespace"], bool):
        raise ValueError(f"{field}.host_pid_namespace: expected a boolean")
    values = profile.get("env", {})
    if not isinstance(values, dict) or not all(
        isinstance(key, str) and key and isinstance(value, (str, int, float, bool))
        for key, value in values.items()
    ):
        raise ValueError(f"{field}.env: expected string keys and scalar values")


def _existing_directory(value, cwd, *, resolve=True):
    path = Path(os.path.expanduser(value))
    path = Path(os.path.abspath(path if path.is_absolute() else cwd / path))
    if resolve:
        path = path.resolve()
    if not path.is_dir():
        path = path.parent
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _input_mounts(argv, cwd):
    cwd = Path(cwd)
    mounts = {str(cwd.resolve())}
    # The run CLI resolves its standalone/config-dir against the caller, then
    # changes directory before reading overlays and resolving output overrides.
    run_cwd = cwd
    words = command_words(argv)
    if words and (words[0] == "run" or words[:2] == ["design", "ph-binder"]):
        standalone = None
        chdir = True
        for i, argument in enumerate(argv):
            key, equal, value = argument.partition("=")
            if key == path_options.STANDALONE:
                standalone = value if equal else (argv[i + 1] if i + 1 < len(argv) else None)
            elif argument in ("--chdir", "--no-chdir"):
                chdir = argument == "--chdir"
        if standalone and chdir:
            path = cwd / Path(standalone).expanduser()
            if path.is_file():
                run_cwd = path.resolve().parent
    membrane_audit = words[:2] == ["posthoc", "membrane-composition"]
    options = path_options.PATH_OPTIONS
    if membrane_audit:
        options = options | path_options.MEMBRANE_PATH_OPTIONS
    for i, argument in enumerate(argv):
        key, equal, value = argument.partition("=")
        if membrane_audit and key == path_options.SELECTED_STRUCTURES:
            values = [value] if equal else []
            for item in argv[i + 1:]:
                if item.startswith("-"):
                    break
                values.append(item)
        elif key in options or key.lstrip("+") in path_options.HYDRA_PATH_OVERRIDE_KEYS:
            values = [value] if equal else argv[i + 1:i + 2]
        else:
            continue
        base = cwd if key in (path_options.STANDALONE, path_options.CONFIG_DIR, path_options.PROTOCOL) else run_cwd
        for value in values:
            if not value or value.startswith("-"):
                continue
            if key == path_options.TARGET_HOMOLOGY and not (base / Path(value).expanduser()).exists():
                # The native homology parser also accepts file.json:chain.
                value = value.rsplit(":", 1)[0]
            for resolve in (True, False):
                directory = _existing_directory(value, base, resolve=resolve)
                # A missing path immediately under / must not bind the whole host.
                if directory != Path(directory.anchor):
                    mounts.add(str(directory))
    return sorted(mounts)


def runtime_command(root, argv, profile, environment=None, cwd=None):
    """Build one direct engine exec with unchanged native CLI arguments."""
    _validate_runtime_profile(profile)
    if profile.get("backend") == "native":
        env = dict(os.environ if environment is None else environment)
        env.update({key: str(value) for key, value in profile.get("env", {}).items()})
        env["ASTROLABE_RUNTIME_ACTIVE"] = "1"
        python = profile["python"]
        env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        return [python, "-P", "-m", "astrolabe", *argv], env

    from astrolabe.runtime.admission import (
        AdmissionError, CONTAINER_GPU_LOCK_DIRECTORY, GPU_ADMISSION_WAIT_ENV,
        GPU_LOCK_MOUNT_ID_ENV, HOST_GPU_LOCK_DIRECTORY, RESOURCE_SOCKET_ENV,
        gpu_lock_mount_identity, resource_socket_directory,
    )

    _validate_runtime_profile(profile)
    env = dict(os.environ if environment is None else environment)
    cwd = Path.cwd() if cwd is None else Path(cwd)
    engine = str(Path(profile["engine"]).expanduser())
    image = str(Path(profile["image"]).expanduser())
    if not os.access(engine, os.X_OK) or not Path(image).is_file():
        raise ValueError("Configured Astrolabe container engine/image is unavailable")
    container_root = profile.get("repo_mount", "/opt/Astrolabe")
    # NVML reports host task IDs. A local resource broker must be able to
    # attest those same IDs through /proc; a private PID namespace cannot.
    containment = ["--contain", "--ipc"] if profile.get("host_pid_namespace") else ["--containall"]
    command = [engine, "exec", *containment, "--cleanenv", "--no-home", "--no-mount", "cwd", "--pwd", str(cwd)]
    words = command_words(argv)
    preview = any(arg in ("--dry-run", "--explain", "--help", "-h") for arg in argv)
    cpu_only = preview or tuple(words[:2]) in _CPU_POSTHOC or any(
        arg in ("--prepare-only", path_options.SERVICE_SOCKET)
        or arg.startswith(path_options.SERVICE_SOCKET + "=")
        for arg in argv
    )
    values = dict(profile.get("env", {}))
    if cpu_only:
        values.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    else:
        command.append("--nv")
        values["CUDA_DEVICE_ORDER"] = env.get("CUDA_DEVICE_ORDER", values.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"))
        # An assigned device, UUID, empty restriction or scheduler mask wins.
        for key in ("CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
            if key in env:
                values[key] = env[key]
    for key in (*profile.get("forward_env", []), "GH_DALPHABALL", "ASTROLABE_PROFILE_SESSION",
                "ASTROLABE_FRAMEWORK_STORAGE", GPU_ADMISSION_WAIT_ENV):
        if key in env:
            values[key] = env[key]
    if cpu_only:
        values.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    values["ASTROLABE_RUNTIME_ACTIVE"] = "1"
    values["PYTHONPATH"] = container_root + (":" + values["PYTHONPATH"] if values.get("PYTHONPATH") else "")
    if words[:1] == ["run"] or words[:2] == ["design", "ph-binder"]:
        from astrolabe.utils.git_provenance import GIT_PROVENANCE_ENV, encode_host_git_provenance

        values[GIT_PROVENANCE_ENV] = ""
        if not preview:
            values[GIT_PROVENANCE_ENV] = encode_host_git_provenance(root, container_root)
    binds = [f"{root}:{container_root}:ro", *profile.get("binds", [])]
    values.pop(GPU_LOCK_MOUNT_ID_ENV, None)
    if not cpu_only and profile.get("host_pid_namespace"):
        # Bind the existing lock and fence authority without replacing /tmp
        # used for isolated scratch and private daemon sockets.
        binds.append(f"{HOST_GPU_LOCK_DIRECTORY}:{CONTAINER_GPU_LOCK_DIRECTORY}")
        values[GPU_LOCK_MOUNT_ID_ENV] = gpu_lock_mount_identity(HOST_GPU_LOCK_DIRECTORY)
    broker_socket = env.get(RESOURCE_SOCKET_ENV, values.get(RESOURCE_SOCKET_ENV))
    if not cpu_only and broker_socket:
        if not profile.get("host_pid_namespace"):
            raise ValueError("An inherited GPU broker requires host_pid_namespace=true")
        if not isinstance(broker_socket, str) or not Path(broker_socket).is_absolute():
            raise ValueError(f"{RESOURCE_SOCKET_ENV} must be an absolute Unix socket path")
        try:
            directory = resource_socket_directory(broker_socket)
        except (OSError, AdmissionError) as error:
            raise ValueError(f"{RESOURCE_SOCKET_ENV}: {error}") from None
        binds.append(f"{directory}:{directory}:ro")
        values[RESOURCE_SOCKET_ENV] = broker_socket
    # --no-home / HOME=/tmp must not turn the default JAX cache into an
    # ephemeral container path. Resolve and mount it on the host instead.
    from astrolabe.evaluators.af3_compilation import DEFAULT_CACHE_DIR

    cache_directory = env.get(
        "JAX_COMPILATION_CACHE_DIR",
        values.get("JAX_COMPILATION_CACHE_DIR", DEFAULT_CACHE_DIR),
    )
    if cache_directory:
        cache_path = Path(cache_directory).expanduser()
        if not cache_path.is_absolute():
            cache_path = cwd / cache_path
        cache_path = cache_path.resolve()
        cache_path.mkdir(mode=0o700, parents=True, exist_ok=True)
        values["JAX_COMPILATION_CACHE_DIR"] = str(cache_path)
        binds.append(f"{cache_path}:{cache_path}")
    elif "JAX_COMPILATION_CACHE_DIR" in env:
        values["JAX_COMPILATION_CACHE_DIR"] = ""
    binds.extend(f"{p}:{p}" for p in _input_mounts(argv, cwd))
    if env.get("ASTROLABE_PROFILE_SESSION"):
        try:
            descriptor = json.loads(env["ASTROLABE_PROFILE_SESSION"])
            directory = Path(descriptor["directory"]).expanduser()
            if directory.is_absolute() and directory.is_dir():
                binds.append(f"{directory}:{directory}")
        except (ValueError, TypeError, KeyError, OSError):
            # The collector records an unavailable descriptor. Observations
            # must not change whether the scientific child can be launched.
            pass
    if env.get("GH_DALPHABALL"):
        binary = Path(os.path.expandvars(env["GH_DALPHABALL"])).expanduser()
        if binary.is_file():
            binary = binary.absolute()
            values["GH_DALPHABALL"] = str(binary)
            for parent in (binary.parent, binary.resolve().parent):
                binds.append(f"{parent}:{parent}:ro")
    # Preserve full host paths in native outputs and resume fingerprints.
    binds.append(f"{root}:{root}:ro")
    for bind in dict.fromkeys(binds):
        command.extend(["--bind", bind])
    container_home = values.pop("HOME", None)
    for key, value in values.items():
        command.extend(["--env", f"{key}={value}"])
    command.append(image)
    if container_home is not None:
        # Apptainer intentionally rejects HOME through --env.
        command.extend(["/usr/bin/env", f"HOME={container_home}"])
    # The caller's directory can contain another Astrolabe checkout. Keep it
    # as the working directory while importing the mounted source on PYTHONPATH.
    command.extend([profile.get("python", "python"), "-P", "-m", "astrolabe", *argv])
    return command, env


def _dispatch_runtime(root, argv, *, checkout_python=None):
    if _is_cached_host_setup(argv):
        return
    profile = runtime_profile(root, argv, os.environ)
    if profile is not None:
        # A profile replaces the checkout interpreter, bypassing its entry check.
        if checkout_python is not None and checkout_python != sys.executable:
            import subprocess

            result = subprocess.run([
                checkout_python, "-c", "import sys; sys.exit(sys.version_info < (3, 11))"
            ])
            if result.returncode:
                raise ValueError(f"Astrolabe requires Python 3.11 or newer: {checkout_python}")
        command, env = runtime_command(root, argv, profile)
        os.execvpe(command[0], command, env)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[2]
    try:
        _dispatch_runtime(root, argv)
    except (OSError, ValueError, KeyError) as error:
        print(f"astrolabe: runtime setup: {error}", file=sys.stderr)
        return 2
    return _run_cli(argv)


def _run_cli(argv):
    words = command_words(argv)
    if words[:1] == ["profile"]:
        # Offline diagnostics need only the standard library, including on a
        # machine where the scientific environment is available only remotely.
        from astrolabe.profiling.cli import main as profile_main
        return profile_main(words[1:])
    try:
        from astrolabe.cli.main import main as cli_main
    except ModuleNotFoundError as error:
        if words[:1] == ["setup"] and "--debug" not in argv:
            from astrolabe.cli.onboarding import setup_from_bootstrap

            return setup_from_bootstrap(words[1:])
        if "--debug" in argv:
            raise
        print(f"astrolabe: missing CLI dependency {error.name!r} in {sys.executable}", file=sys.stderr)
        return 1
    return cli_main(argv)


_CHECKOUT_ENTRY = """\
import sys
if sys.version_info < (3, 11):
    print("astrolabe: runtime setup: Astrolabe requires Python 3.11 or newer:", sys.executable, file=sys.stderr)
    sys.exit(2)
sys.path.insert(0, sys.argv.pop(1))
from astrolabe.cli.launcher import main
raise SystemExit(main(sys.argv[1:]))
"""


def checkout_main(root, argv):
    """Select the checkout interpreter without collapsing virtualenv symlinks."""
    root = Path(root).resolve()
    try:
        python = os.getenv("ASTROLABE_PY")
        if python is None and not _is_cached_host_setup(argv):
            from astrolabe.cli.dev_wrapper import resolve_default_astrolabe_python

            python = resolve_default_astrolabe_python(root)
        if python is None:
            python = sys.executable
        if not _is_executable_interpreter(python):
            raise ValueError(
                "Astrolabe interpreter must be an executable absolute path: "
                f"{python}"
            )
        _dispatch_runtime(root, argv, checkout_python=python)
        env = os.environ if python == sys.executable else os.environ.copy()
        for key in ("ASTROLABE_HOST_REPO_ROOT", "ASTROLABE_HOST_REPO_MAP_ROOT"):
            env.setdefault(key, str(root))
        env.setdefault("GH_HOST_REPO_ROOT", env["ASTROLABE_HOST_REPO_ROOT"])
        env.setdefault("GH_HOST_REPO_MAP_ROOT", env["ASTROLABE_HOST_REPO_MAP_ROOT"])
        cwd = Path.cwd()
        env["ASTROLABE_HOST_CWD"] = str(cwd)
        env["ASTROLABE_PATH_MOUNTS"] = json.dumps(_input_mounts(argv, cwd))
        if python != sys.executable:
            os.execvpe(python, [python, "-c", _CHECKOUT_ENTRY, str(root), *argv], env)
    except (OSError, ValueError, KeyError) as error:
        print(f"astrolabe: runtime setup: {error}", file=sys.stderr)
        return 2
    return _run_cli(argv)
