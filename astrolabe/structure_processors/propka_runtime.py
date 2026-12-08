"""Environment checks for the isolated Wyman endpoint worker."""

import os
from pathlib import Path
import subprocess
import tempfile

from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_KEY, propka_python_path


def endpoint_worker_env(kind):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    if kind in {"proton", "design", "wyman"}:
        env.pop("PYTHONPATH", None)
        env.pop("APPTAINERENV_PYTHONPATH", None)
    return env


def probe_propka_python(value=None):
    """Import the actual worker's dependencies with the selected interpreter before scoring."""
    python = propka_python_path(value)
    worker = Path(__file__).resolve().parent.parent / "losses" / "ph_binding_endpoint.py"
    with tempfile.TemporaryDirectory(prefix="astrolabe-propka-check-") as directory:
        try:
            result = subprocess.run([python, "-B", str(worker), "--check-propka"], cwd=directory,
                                    env=endpoint_worker_env("wyman"), capture_output=True,
                                    encoding="utf-8", errors="replace", timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"{PROPKA_PYTHON_KEY}: PROPKA preflight could not run {python}: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        reason = detail[-1] if detail else f"worker exited {result.returncode}"
        raise ValueError(f"{PROPKA_PYTHON_KEY}: PROPKA 3.5.1 preflight failed in {python}: {reason}")
    return python
