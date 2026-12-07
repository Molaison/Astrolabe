#!/usr/bin/env python3
"""Run the frozen AF3 config behind a one-shot native GPU admission broker."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="af3_explicit_core")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument("--device-uuid", required=True)
    parser.add_argument("--vram-mib", type=int, default=20480)
    args = parser.parse_args()
    if args.task != "af3_explicit_core":
        parser.error("the release canary is locked to af3_explicit_core")
    if args.device_index < 0 or not args.device_uuid.startswith("GPU-"):
        parser.error("supply the physical GPU index and its complete UUID")
    if args.vram_mib <= 0:
        parser.error("--vram-mib must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    admission_log = args.out_dir / "admission.jsonl"
    from astrolabe.runtime.admission import ResourceBroker

    broker = ResourceBroker({
        "devices": [{
            "index": args.device_index,
            "uuid": args.device_uuid,
            "vram_bytes": args.vram_mib * 1024**2,
        }],
        "cpu_slots": 2,
        "ram_bytes": 8 * 1024**3,
        "output_bytes": 256 * 1024**2,
        "max_pending": 128,
        "sample_interval": 1.0,
        "telemetry_path": str(admission_log),
    })
    previous_socket = os.environ.get("ASTROLABE_RESOURCE_SOCKET")
    try:
        broker.start()
        os.environ.update(
            ASTROLABE_RUNTIME_ACTIVE="1",
            ASTROLABE_GPU_ADMISSION_WAIT="no-wait",
            CUDA_VISIBLE_DEVICES=str(args.device_index),
            GH_WEIGHT_AF3="/models/alphafold3",
            PYTHONUNBUFFERED="1",
        )
        command = [
            sys.executable, "-m", "astrolabe", "run", "--task", args.task,
            "--no-chdir", f"out_dir={args.out_dir}",
        ]
        print(f"resource_socket={broker.socket_path}", flush=True)
        print(f"admission_log={admission_log}", flush=True)
        print("canary=af3_explicit_core (image-owned config; no scientific overrides)", flush=True)
        return subprocess.run(command, check=False, env=os.environ.copy()).returncode
    finally:
        try:
            broker.close()
        finally:
            if previous_socket is None:
                os.environ.pop("ASTROLABE_RESOURCE_SOCKET", None)
            else:
                os.environ["ASTROLABE_RESOURCE_SOCKET"] = previous_socket


if __name__ == "__main__":
    raise SystemExit(main())
