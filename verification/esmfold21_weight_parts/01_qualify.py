"""Qualify selected real ESMFold2.1 Full weights. No Full cache, model init or prediction."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import os
import shutil
import sys
from pathlib import Path
from types import MappingProxyType
from tempfile import NamedTemporaryFile

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from astrolabe.config.software_catalog import ESMFOLD2_CCD_REVISION, ESMFOLD2_MODEL_REVISIONS
from astrolabe.utils.asset_download import sha256_file


_FULL = "biohub/ESMFold2.1"
_SCHEMA = "astrolabe.esmfold21-esmc-part/v1"
# Independently pinned small release files (also locked by Uplift's Full assets).
_CONFIG = "0235e742949fd70bef51ea398a1db4df07e7e45294f45a3f0b0e79d7eb226df2"
_INDEX = "5e1f94eb5cd4b0ff0bfdeae3dbf64be564ba34352fe6ef3a6ee9830f584134b2"


def _verify(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Asset does not match its trusted content pin: {path}")


def _runtime():
    import esm
    import torch
    if version("esm") != "3.5.1" or esm.__version__ != "3.5.1":
        raise ValueError("Prepared parts require Biohub esm==3.5.1")
    return {"esm": version("esm"), "torch": str(torch.__version__),
            "safetensors": version("safetensors")}


class FullSource:
    """One offline preparation session; file pins come from setup, not from a part."""

    def __init__(self, snapshot: Path, ccd: Path, *,
                 shards: Mapping[str, tuple[int, str]], ccd_pin: tuple[int, str]):
        _runtime()
        self.snapshot = snapshot.resolve(strict=True)
        self.ccd = ccd.resolve(strict=True)
        self.shards = MappingProxyType(dict(shards))
        self.ccd_pin = ccd_pin
        self._checked = {}
        _verify(self.snapshot / "config.json", _CONFIG)
        index = self.snapshot / "model.safetensors.index.json"
        _verify(index, _INDEX)
        self.weights = MappingProxyType(json.loads(index.read_bytes())["weight_map"])
        if set(self.shards) != set(self.weights.values()):
            raise ValueError("Setup shard roster does not match the pinned Full index")
        self._verify_pinned(self.ccd, ccd_pin)

    @staticmethod
    def _verify_pinned(path, pin):
        size, digest = pin
        if path.stat().st_size != size:
            raise ValueError(f"Incorrect size for pinned asset: {path}")
        _verify(path, digest)

    def _checked_shard(self, shard):
        path = self.snapshot / shard
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns)
        if self._checked.get(shard) != signature:
            self._verify_pinned(path, self.shards[shard])
            self._checked[shard] = signature
        return path

    def _layout(self, names: Sequence[str]):
        import torch
        from esm.models.esmc.checkpoint_layout import published_to_native_subtree

        names = tuple(names)
        if not names or len(names) != len(set(names)) or any(
            not k.startswith("esmc.") or k not in self.weights for k in names
        ):
            raise ValueError("Expected distinct original ESMC tensor names from the Full index")
        # Ask the original converter for output key and concatenation order.
        # It rejects incomplete q/k/v and gate/up groups. Markers contain no
        # scientific values; the real tensors below come from the snapshot.
        markers = {k: torch.tensor([i], dtype=torch.int64, device="cpu")
                   for i, k in enumerate(names)}
        mapped = published_to_native_subtree(markers, "esmc.")
        if len(mapped) != 1:
            raise ValueError("Select exactly one complete native ESMC tensor")
        native_name, order = next(iter(mapped.items()))
        indices = order.tolist()
        if sorted(indices) != list(range(len(names))):
            raise ValueError("Converter did not account for every selected source once")
        return native_name, tuple(names[i] for i in indices)

    def _identity(self, native_name, order):
        return {"schema": _SCHEMA, "model": _FULL, "revision": ESMFOLD2_MODEL_REVISIONS[_FULL],
                "config_sha256": _CONFIG, "index_sha256": _INDEX,
                "ccd_revision": ESMFOLD2_CCD_REVISION, "ccd_sha256": self.ccd_pin[1],
                "runtime": _runtime(), "dtype": "BF16", "native_name": native_name,
                "source_parts": [(k, self.weights[k], self.shards[self.weights[k]][1]) for k in order]}

    def materialize(self, names: Sequence[str]):
        """Stream the complete selected tensor to its final CPU storage. No file writes."""
        import torch
        from safetensors import safe_open

        native_name, order = self._layout(names)
        with ExitStack() as stack:
            sources = {}
            slices = []
            for key in order:
                shard = self.weights[key]
                path = self._checked_shard(shard)
                if shard not in sources:
                    sources[shard] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                view = sources[shard].get_slice(key)
                if view.get_dtype() != "F32":
                    raise ValueError(f"Unsupported Full source dtype: {key} {view.get_dtype()}")
                slices.append(view)

            shapes = [view.get_shape() for view in slices]
            if not shapes[0] or any(shape[1:] != shapes[0][1:] or shape[0] < 1 for shape in shapes):
                raise ValueError(f"Incompatible source shapes for {native_name}: {shapes}")
            output = torch.empty((sum(s[0] for s in shapes), *shapes[0][1:]),
                                 dtype=torch.bfloat16, device="cpu")
            offset = 0
            for view, shape in zip(slices, shapes):
                for start in range(0, shape[0], 256):
                    stop = min(shape[0], start + 256)
                    output[offset + start:offset + stop].copy_(view[start:stop])
                offset += shape[0]
        return self._identity(native_name, order), output


@dataclass(frozen=True)
class PartReceipt:
    """Keep this receipt in a trusted setup record, not in the untrusted part."""
    identity_json: str
    shape: tuple[int, ...]
    sha256: str


def prepare_part(source: FullSource, names: Sequence[str], destination: Path) -> PartReceipt:
    """Explicit single-part publication. Never replace an existing destination."""
    from safetensors.torch import save_file

    parent = destination.parent.resolve(strict=True)
    if parent.is_relative_to(source.snapshot) or parent.is_relative_to(source.ccd.parent):
        raise ValueError("Prepared parts must not be written into source asset directories")
    if destination.exists():
        raise FileExistsError(destination)
    identity, value = source.materialize(names)
    wire = json.dumps(identity, sort_keys=True)
    with NamedTemporaryFile(dir=destination.parent) as temporary:
        path = Path(temporary.name)
        save_file({identity["native_name"]: value}, path, metadata={"identity": wire})
        path.chmod(0o400)
        receipt = PartReceipt(wire, tuple(value.shape), sha256_file(path))
        os.link(path, destination)
    return receipt


def read_part(source: FullSource, names: Sequence[str], path: Path, receipt: PartReceipt):
    """Reject stale identity, payload corruption and schema/shape changes; no fallback."""
    from safetensors import safe_open

    native_name, order = source._layout(names)
    wire = json.dumps(source._identity(native_name, order), sort_keys=True)
    if wire != receipt.identity_json:
        raise ValueError("Prepared ESMC part does not match the requested source, runtime and tensor")
    for shard in {source.weights[k] for k in order}:
        source._checked_shard(shard)
    _verify(path, receipt.sha256)
    with safe_open(path, framework="pt", device="cpu") as content:
        if content.keys() != [native_name] or content.metadata() != {"identity": wire}:
            raise ValueError("Prepared ESMC part has unrecognized keys or metadata")
        view = content.get_slice(native_name)
        if view.get_dtype() != "BF16" or tuple(view.get_shape()) != receipt.shape:
            raise ValueError("Prepared ESMC part dtype or shape does not match its receipt")
        return content.get_tensor(native_name)


def _read_original(source, name):
    from safetensors import safe_open
    with safe_open(source._checked_shard(source.weights[name]), framework="pt", device="cpu") as data:
        return data.get_tensor(name)


def _comparison(name, observed, expected):
    import torch
    if observed.shape != expected.shape or observed.dtype != expected.dtype:
        raise ValueError(f"Original layout or dtype mismatch: {name}")
    different = int(torch.count_nonzero(observed.view(torch.uint8) != expected.view(torch.uint8)))
    if different:
        raise ValueError(f"{name}: {different} bytes differ from the native conversion")
    return {"key": name, "shape": list(observed.shape), "dtype": str(observed.dtype),
            "different_bytes": different}


def _refusal(operation, expected_reason):
    try:
        operation()
    except ValueError as error:
        if expected_reason not in str(error):
            raise
        return str(error)
    raise RuntimeError(f"Did not reject the invalid input ({expected_reason})")


def qualify(snapshot: Path, ccd: Path, output: Path):
    import torch
    from installation.asset_prefetch import HF_SNAPSHOT_FILE_SPECS
    from astrolabe.runtime.model_execution import capture_random_state

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Run this CPU-only qualification with CUDA_VISIBLE_DEVICES=''")
    # Conformers snapshots the CCD path at import time; validate before unpickling.
    os.environ["ESMCFOLD_CCD_PATH"] = str(ccd.resolve(strict=True))
    source = FullSource(snapshot, ccd, shards=HF_SNAPSHOT_FILE_SPECS["esmfold2"],
                        ccd_pin=HF_SNAPSHOT_FILE_SPECS["esmfold2-ccd"]["ccd.pkl"])
    output = output.resolve()
    if output.is_relative_to(source.snapshot) or output.is_relative_to(source.ccd.parent):
        raise ValueError("Output must be outside the read-only sources")
    from esm.models.esmc.checkpoint_layout import published_to_native_subtree
    from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model
    from esm.models.esmfold2.conformers import CCD_PICKLE_PATH, load_ccd
    from esm.models.hub import read_safetensors_dir

    if CCD_PICKLE_PATH is None or Path(CCD_PICKLE_PATH).resolve() != source.ccd:
        raise ValueError("Native CCD loader was already imported with another source")
    output.mkdir(mode=0o700, exist_ok=False)
    ESMFold2InputBuilder()
    native_ccd = load_ccd()
    if not native_ccd or load_ccd() is not native_ccd:
        raise RuntimeError("Native CCD loader did not reuse its in-process dictionary")

    # Supply V/K/Q on purpose. The vendor owns the actual Q/K/V packed order.
    qkv_names = ["esmc.layers.0.self_attn." + key + "_proj.weight" for key in ("v", "k", "q")]
    before = capture_random_state()
    identity, qkv = source.materialize(qkv_names)
    official = published_to_native_subtree({n: _read_original(source, n) for n in qkv_names}, "esmc.")
    name = identity["native_name"]
    comparisons = [_comparison(name, qkv, official[name].to(torch.bfloat16))]
    del official, qkv

    small = ["esmc.layers.0.input_layernorm.weight"]
    path = output / "model.safetensors"
    receipt = prepare_part(source, small, path)
    # In this qualification the receipt is handed directly from preparation;
    # the JSON below is evidence, not a self-authenticating production trust root.
    verified = read_part(source, small, path, receipt)
    native_id = json.loads(receipt.identity_json)["native_name"]
    from_disk = read_safetensors_dir(output)
    comparisons.append(_comparison(native_id, from_disk[native_id], verified))

    trunk_key = "folding_trunk.layers.0.pair_transition.norm.bias"
    trunk = _read_original(source, trunk_key)
    reference = EsmFold2Model._normalize_checkpoint_layout(
        {trunk_key: trunk, small[0]: _read_original(source, small[0])})
    reopened = EsmFold2Model._normalize_checkpoint_layout({trunk_key: trunk, **from_disk})
    if reopened.keys() != reference.keys():
        raise ValueError("Different normalized key roster")
    for key, tensor in reopened.items():
        expected = reference[key].to(torch.bfloat16) if key.startswith("esmc.") else reference[key]
        comparisons.append(_comparison(key, tensor, expected))
    after = capture_random_state()

    wrong = output / "damaged.part"
    shutil.copyfile(path, wrong)
    with wrong.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        last = stream.read(1)[0]
        stream.seek(-1, os.SEEK_END)
        stream.write(bytes([last ^ 1]))
    refusals = {
        "wrong_tensor": _refusal(lambda: read_part(source, ["esmc.layers.0.self_attn.q_norm.weight"],
                                                   path, receipt), "does not match"),
        "missing_projection": _refusal(lambda: source.materialize(qkv_names[:2]), "incomplete set"),
        "same_size_corruption": _refusal(lambda: read_part(source, small, wrong, receipt),
                                         "does not match its trusted content pin"),
        "wrong_ccd": _refusal(lambda: FullSource(snapshot, path, shards=source.shards,
                                                 ccd_pin=source.ccd_pin), "Incorrect size"),
    }
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected CUDA initialization during CPU qualification")
    (output / "part-rng.json").write_text(json.dumps({"scope": "selected CPU tensors after imports/CCD",
                                                     "before": before, "after": after}))
    return {"schema": "astrolabe.esmfold21-weight-part-qualification/v1", "scope": "CPU subset only",
            "full_model_initialized": False, "cuda_initialized": False,
            "snapshot": str(source.snapshot), "ccd": str(source.ccd), "ccd_entries": len(native_ccd),
            "native_ccd_reused_in_this_process": True, "comparisons": comparisons,
            "part_bytes": path.stat().st_size, "receipt": asdict(receipt), "rejections": refusals,
            "observed_cpu_states_equal": before == after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="Pinned official Full HF snapshot")
    parser.add_argument("--ccd", required=True, type=Path, help="Original release CCD pickle")
    parser.add_argument("--output", required=True, type=Path, help="New private qualification directory")
    args = parser.parse_args()
    result = qualify(args.snapshot, args.ccd, args.output)
    (args.output / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Qualified selected CPU tensors only: {args.output / 'qualification.json'}")


if __name__ == "__main__":
    main()
