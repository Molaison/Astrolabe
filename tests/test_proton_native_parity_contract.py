"""No model imports/calls: entrypoint and bounded manifest contracts."""
import dataclasses
import builtins
import contextlib
import zlib
import io
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


MODULE = Path(__file__).resolve().parents[1] / "astrolabe/posthoc/proton_parity.py"
spec = importlib.util.spec_from_file_location("parity_contract", MODULE)
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


class ParityContract(unittest.TestCase):

    def original_source(self, root):
        # Actual pinned upstream text, compressed only for portable offline tests.
        # Both files retain upstream licensing in vendor/proton_pottsmpnn.
        fixture = json.loads(zlib.decompress(
            (MODULE.parents[2] / "tests/fixtures/proton_parity_upstream.json.zlib").read_bytes()))
        self.assertEqual(fixture["commit"], parity._UPSTREAM_COMMIT)
        for relative, entry in fixture["files"].items():
            self.assertEqual(entry["upstream_git_blob"], parity._UPSTREAM_BLOBS[relative])
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(entry["content"].encode("utf-8"))
        return root


    def test_patched_default_rejected_before_imports_or_asset_access(self):
        repo = MODULE.parents[2]
        before = {relative: (repo / "vendor/proton_pottsmpnn" / relative).read_bytes()
                  for relative in parity._UPSTREAM_BLOBS}
        original_import = builtins.__import__
        attempted = []

        def no_heavy_import(name, *args, **kwargs):
            if name.split(".")[0] in {"numpy", "torch", "atomworks", "mpnn", "foundry"}:
                attempted.append(name)
                raise AssertionError("Source rejection must precede heavy imports")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs.json"
            inputs.write_text(json.dumps(self.manifest()))
            for arm in ("pristine", "clean"):
                with self.subTest(arm=arm), mock.patch("builtins.__import__", side_effect=no_heavy_import), contextlib.redirect_stdout(io.StringIO()):
                    code = parity.main(["--repo-root", str(repo), "--arm", arm,
                                        "--checkpoint", str(root / "missing.ckpt"),
                                        "--hbplus", str(root / "missing-hbplus"),
                                        "--inputs", str(inputs), "--output", str(root / arm)])
                self.assertEqual(code, 1)
                report = json.loads((root / arm / "report.json").read_text())
                self.assertIn("requires exact upstream", report["traceback"])
                self.assertIn("--source-root", report["traceback"])
                self.assertTrue(all(n == 0 for n in report["budgets"].values()))
        self.assertEqual(attempted, [])
        self.assertEqual(before, {relative: (repo / "vendor/proton_pottsmpnn" / relative).read_bytes()
                                  for relative in parity._UPSTREAM_BLOBS})

    def manifest(self):
        return {"schema": "proton_native_parity_v1", "contexts": ["full_binder_mask", "original_restricted_mask"],
                "items": [{"item_id": "fixture", "binder_sequence": "AHH", "mutable_positions": [1, 2],
                           "fixed_positions": [0], "histidine_positions": [1, 2],
                           "centers": [{"res_id": p, "protonation_type": "HIS-S"} for p in (2, 3)]}],
                "criteria": {"shared": dict(seed_source="inverse", selective_source="potts", selective=True,
                              combined_lambda=.3, max_mutations=3, neighbour_k=16, dep_map={"HIS-S": ["HIS-P"]}),
                             "deterministic": dict(method="block_descent", backend="potts", temperature=0., block_size=2),
                             "stochastic": dict(method="autoregressive", backend="mpnn", temperature=.2)}}






if __name__ == "__main__":
    unittest.main()
