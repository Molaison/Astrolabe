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


def _detect_engine():
    for name in ("apptainer", "singularity"):
        exe = shutil.which(name)
        if exe:
            return exe
    return None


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
        help="Hydra config name under repo config/.",
    )
    p.add_argument("--device", default="0", help="Physical GPU index for the no-wait canary.")
    p.add_argument("--device-uuid", required=True, help="Complete physical GPU UUID.")
    p.add_argument("--vram-mib", type=int, default=20480, help="Safe per-device admission budget.")
    p.add_argument("--out-dir", default=None, help="Host-visible smoke output root.")
    args = p.parse_args(argv)
    if not args.nv:
        p.error("--nv is required for the AF3 GPU canary")

    engine = _detect_engine()
    if not engine:
        raise SystemExit("Could not find `apptainer` or `singularity` in PATH.")

    sif = pathlib.Path(os.path.expanduser(os.path.expandvars(args.sif))).resolve()
    if not sif.exists():
        raise SystemExit("SIF not found: %s" % sif)

    af3_models = pathlib.Path(os.path.expanduser(os.path.expandvars(args.af3_models))).resolve()
    if not (af3_models / "af3.bin").exists():
        raise SystemExit("AF3 weights not found at: %s (expected af3.bin)" % af3_models)

    bind_models = "%s:/models/alphafold3" % str(af3_models)
    out_dir = pathlib.Path(args.out_dir).resolve() if args.out_dir else pathlib.Path(
        "/tmp/gh_af3_container_smoke_%d" % os.getpid()
    )
    task_name = str(args.config_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [engine, "exec"]
    if args.nv:
        cmd.append("--nv")
    cmd += ["--cleanenv", "-B", bind_models + ":ro", "-B", str(out_dir), str(sif)]
    cmd += [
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
    _verify_outputs(out_dir / task_name / "001_run")
    print("OK: AF3 smoke test passed inside SIF.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
