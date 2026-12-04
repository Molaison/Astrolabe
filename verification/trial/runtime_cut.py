"""Interrupt the real Trial after committing a real proposal batch result.

This models loss of the caller before its Trial checkpoint. Resume uses the
ordinary CLI and must consume the completed operation with its recorded RNG.
"""

import runpy
import sys

from astrolabe.design.runtime import Runtime


write = Runtime._write


def cut(self, kind, name, value):
    write(self, kind, name, value)
    if kind == "attempt" and value.get("component") == "native_proposal_batch" and value.get("status") == "completed":
        raise SystemExit(86)


if __name__ == "__main__":
    Runtime._write = cut
    sys.argv = ["astrolabe", *sys.argv[1:]]
    runpy.run_module("astrolabe", run_name="__main__")
