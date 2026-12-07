#!/usr/bin/env python3
"""
End-to-end smoke test: run AlphaFold3 evaluator inside the SIF.

This requires AF3 model params to be available on the host and mounted to the
container path used by `config/env_container.yaml` (default: /models/alphafold3).
"""

from __future__ import print_function

import argparse
import os
import pathlib
import shutil
import subprocess
import sys


def _detect_engine(apptainer_bin=None):
    names = (apptainer_bin,) if apptainer_bin else ("apptainer", "singularity")
    for name in names:
        value = os.path.expanduser(os.path.expandvars(name))
        exe = shutil.which(value)
        if exe:
            return str(pathlib.Path(exe).absolute())
    if apptainer_bin:
        raise FileNotFoundError("Container engine is missing or not executable: %s" % apptainer_bin)
    raise FileNotFoundError(
        "Could not find `apptainer` or `singularity` in PATH; pass --apptainer-bin /path/to/apptainer."
    )


def _run(cmd, env=None, cwd=None):
    print("+ " + " ".join([str(x) for x in cmd]))
    subprocess.check_call(cmd, env=env, cwd=cwd)


def _verify_outputs(run_dir):
    scores = run_dir / "scores.csv"
    structures = [path for path in (run_dir / "structures").glob("*") if path.is_file()]
    if not scores.is_file() or scores.stat().st_size == 0:
        raise RuntimeError("Missing non-empty AF3 scores: %s" % scores)
    if not any(path.stat().st_size > 0 for path in structures):
        raise RuntimeError("Missing non-empty AF3 structures under: %s" % (run_dir / "structures"))


def main(argv=None):
    p = argparse.ArgumentParser(description="Run AF3 smoke test inside the SIF.")
    p.add_argument("--apptainer-bin", help="Apptainer executable path or command name (default: search PATH).")
    p.add_argument(
        "--sif",
        default=str(pathlib.Path.home() / ".gh_envs" / "images" / "Astrolabe_af3.sif"),
        help="Path to the built SIF.",
    )
    p.add_argument(
        "--af3-models",
        required=True,
        help="Host path to AF3 model params directory (must contain af3.bin).",
    )
    p.add_argument(
        "--nv",
        action="store_true",
        help="Pass --nv to singularity/apptainer (required for this GPU canary).",
    )
    p.add_argument(
        "--config-name",
        default="af3_explicit_core",
        choices=("af3_explicit_core",),
        help="Frozen image-owned GPU canary task.",
    )
    p.add_argument("--device", default="0", help="Physical GPU index for the no-wait canary.")
    p.add_argument("--device-uuid", required=True, help="Complete physical GPU UUID.")
    p.add_argument("--vram-mib", type=int, default=20480, help="Safe per-device admission budget.")
    p.add_argument("--out-dir", default=None, help="Host-visible smoke output root.")
    args = p.parse_args(argv)
    if not args.nv:
        p.error("--nv is required for the AF3 GPU canary")

    try:
        engine = _detect_engine(args.apptainer_bin)
    except FileNotFoundError as error:
        p.error(str(error))

    sif = pathlib.Path(os.path.expanduser(os.path.expandvars(args.sif))).resolve()
    if not sif.is_file():
        raise SystemExit("SIF not found: %s" % sif)

    af3_models = pathlib.Path(os.path.expanduser(os.path.expandvars(args.af3_models))).resolve()
    if not (af3_models / "af3.bin").exists():
        raise SystemExit("AF3 weights not found at: %s (expected af3.bin)" % af3_models)

    bind_models = "%s:/models/alphafold3" % str(af3_models)
    out_dir = pathlib.Path(os.path.expanduser(os.path.expandvars(args.out_dir))).resolve() if args.out_dir else pathlib.Path(
        "/tmp/zpzeng/gh_af3_container_smoke_%d" % os.getpid()
    )
    task_name = str(args.config_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dir = out_dir / task_name
    previous_runs = set(task_dir.iterdir()) if task_dir.is_dir() else set()

    cmd = [engine, "exec"]
    if args.nv:
        cmd.append("--nv")
    # Match launcher.runtime_command's host_pid_namespace contract. The broker
    # attests NVML host PIDs and must use the host's physical UUID lock files.
    # This stdlib-only wrapper sends the identity checked by admission.py;
    # the image-owned broker remains the resource authority.
    host_locks = pathlib.Path("/tmp")
    lock_info = host_locks.stat()
    lock_identity = "%s:%s:%s" % (
        lock_info.st_dev, lock_info.st_ino,
        pathlib.Path("/proc/self/ns/pid").stat().st_ino,
    )
    cmd += ["--cleanenv", "--contain", "--ipc", "--no-home", "--no-mount", "cwd",
            "--pwd", str(out_dir),
            "--env", "ASTROLABE_GPU_LOCK_MOUNT_ID=" + lock_identity,
            "-B", str(host_locks) + ":/run/astrolabe-host-gpu-locks",
            "-B", bind_models + ":ro", "-B", str(out_dir), str(sif)]
    cmd += [
        "/usr/bin/env", "HOME=/tmp",
        "JAX_COMPILATION_CACHE_DIR=" + str(out_dir / "jax_cache"),
        "python",
        "/opt/Astrolabe/scripts/validation/01_sif_af3_gpu_canary.py",
        "--task", args.config_name,
        "--out-dir", str(out_dir),
        "--device-index", str(args.device),
        "--device-uuid", args.device_uuid,
        "--vram-mib", str(args.vram_mib),
    ]

    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("APPTAINER", "SINGULARITY"))
           and key not in {"PYTHONPATH", "PYTHONHOME"}}
    _run(cmd, env=env, cwd=out_dir)
    # parse_arguments/create_run_directory allocates the next ###_run beneath
    # out_dir/task_name, even with --no-chdir. Never accept an older run.
    new_runs = [path for path in task_dir.iterdir()
                if path.is_dir() and path not in previous_runs] if task_dir.is_dir() else []
    if len(new_runs) != 1:
        raise RuntimeError("Expected one new AF3 run under %s; found %d" % (task_dir, len(new_runs)))
    _verify_outputs(new_runs[0])
    print("run_dir=%s" % new_runs[0])
    print("OK: AF3 smoke test passed inside SIF.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
