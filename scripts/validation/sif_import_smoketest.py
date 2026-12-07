#!/usr/bin/env python3
"""Check image-owned shared and AF3 Python runtimes from inside the SIF."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _probe(label: str, executable: Path, *, af3: bool) -> None:
    if not executable.is_file():
        raise RuntimeError(f"{label} interpreter is missing: {executable}")
    code = r'''
import importlib.metadata as metadata
import json
import os
import sys
assert sys.version_info[:2] == (3, 11), sys.version
import astrolabe
import alphafold3
import jax
import jsonschema
import triton
from triton.runtime.jit import JITFunction
expected = "3.1.0" if %s else metadata.version("triton")
assert metadata.version("triton") == expected, metadata.version("triton")
if %s:
    assert sys.prefix != sys.base_prefix, (sys.prefix, sys.base_prefix)
    assert any(path.startswith(sys.base_prefix + os.sep) for path in sys.path), sys.path
    assert jax.__file__.startswith(sys.base_prefix + os.sep), jax.__file__
    assert hasattr(JITFunction, "_get_config"), JITFunction
else:
    import torch
    assert metadata.version("triton") == "3.3.1", metadata.version("triton")
print(json.dumps({"python": sys.version.split()[0], "executable": sys.executable,
    "triton": metadata.version("triton"), "jit_get_config": hasattr(JITFunction, "_get_config"),
    "prefix": sys.prefix, "base_prefix": sys.base_prefix,
    "astrolabe": astrolabe.__file__, "alphafold3": alphafold3.__file__,
    "jax": jax.__version__, "jsonschema": metadata.version("jsonschema")}, sort_keys=True))
''' % ("True" if af3 else "False", "True" if af3 else "False")
    print(f"{label}:", flush=True)
    subprocess.run(
        [str(executable), "-I", "-c", code], check=True, text=True,
        env={key: value for key, value in os.environ.items()
             if key not in {"PYTHONPATH", "PYTHONHOME"}},
    )


def main() -> int:
    shared = Path(sys.executable)
    # Preserve this exact venv path when executing; resolving it may bypass
    # the overlay and select the shared image interpreter instead.
    af3 = Path(os.environ.get("ASTROLABE_AF3_PYTHON", "/opt/af3-runtime/bin/python"))
    _probe("shared-runtime", shared, af3=False)
    _probe("af3-runtime", af3, af3=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
