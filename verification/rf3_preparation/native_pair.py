"""Compare #21 native deliveries and preparation observations by request."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from biotite.structure.io.pdbx import CIFFile


def load_structures(root, arm):
    receipt = json.loads((root / f"{arm}.structures.json").read_text())
    if not receipt["ok"]:
        raise ValueError(f"No managed Structset receipt for {arm}")
    paths = {}
    for structure in receipt["data"]["structures"]:
        uri = urlparse(structure["uri"])
        if uri.scheme != "file" or uri.netloc:
            raise ValueError(f"Expected local coordinate: {structure['uri']}")
        path = Path(unquote(uri.path))
        step = int(path.name.split("_")[1])
        if step in paths:
            raise ValueError(f"Duplicate delivered step {step} in {arm}")
        paths[step] = path
    return paths


def read_atoms(path):
    atoms = CIFFile.read(path).block["atom_site"]
    identity_columns = (
        "group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id",
        "label_seq_id", "auth_asym_id", "auth_seq_id", "label_alt_id", "pdbx_PDB_model_num",
    )
    identities = {
        name: atoms[name].as_array(str) for name in identity_columns if name in atoms
    }
    coords = np.stack([atoms[name].as_array(float) for name in ("Cartn_x", "Cartn_y", "Cartn_z")], axis=1)
    return identities, coords, atoms["B_iso_or_equiv"].as_array(float)


def compare_coordinates(left, right):
    left_ids, left_xyz, left_b = read_atoms(left)
    right_ids, right_xyz, right_b = read_atoms(right)
    if left_ids.keys() != right_ids.keys() or any(
        not np.array_equal(left_ids[name], right_ids[name]) for name in left_ids
    ):
        raise ValueError(f"Atom identity or order differs between {left} and {right}")
    delta = np.abs(left_xyz - right_xyz)
    delta_b = np.abs(left_b - right_b)
    if not np.isfinite(delta).all() or not np.isfinite(delta_b).all():
        raise ValueError(f"Non-finite coordinate or B-factor in {left} or {right}")
    return {
        "atoms": len(left_xyz),
        "coordinate_max_abs_angstrom": float(delta.max()),
        "coordinate_components_different": int(np.count_nonzero(delta)),
        "b_factor_max_abs": float(delta_b.max()),
        "b_factors_different": int(np.count_nonzero(delta_b)),
    }


def leaves(value, path=""):
    import torch
    from biotite.structure import AtomArray

    prefix = f"{path}/" if path else ""
    if isinstance(value, AtomArray):
        yield prefix + "coord", value.coord
        for name in value.get_annotation_categories():
            yield prefix + name, value.get_annotation(name)
        if value.bonds is not None:
            yield prefix + "bonds", value.bonds.as_array()
    elif isinstance(value, torch.Tensor):
        data = value.detach().cpu()
        yield path, data.float().numpy() if data.dtype == torch.bfloat16 else data.numpy()
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield from leaves(item, prefix + str(name))
    elif isinstance(value, (list, tuple)):
        if all(item is None or np.isscalar(item) for item in value):
            yield path, np.asarray(value)
        else:
            for index, item in enumerate(value):
                yield from leaves(item, prefix + str(index))
    else:
        yield path, np.asarray(value)


def compare_values(left, right, *, ignore=(), report_max=False):
    left, right = dict(leaves(left)), dict(leaves(right))
    names = sorted(name for name in left.keys() | right.keys() if not name.startswith(ignore))
    differences = {}
    for name in names:
        before, after = left.get(name), right.get(name)
        if before is None or after is None or before.dtype != after.dtype or before.shape != after.shape:
            differences[name] = "absent or different shape/dtype"
        elif not np.array_equal(before, after, equal_nan=before.dtype.kind in "fc"):
            differences[name] = "different values"
            if report_max and before.dtype.kind in "if" and before.size:
                delta = np.abs(before.astype(float) - after.astype(float))
                finite = delta[np.isfinite(delta)]
                if finite.size:
                    differences[name] = float(finite.max())
    return {"fields": len(names), "different": differences}


def observations(root, arm, step, backend, state):
    import torch

    loc = root / f"{arm}-capture"

    def read(name):
        path = loc / f"{name}.pt"
        if not path.is_file():
            return None
        # These are the locally recorded observations for the two replay arms.
        return torch.load(path, map_location="cpu", weights_only=False)

    if backend == "rf3":
        payload = read(f"{step:03d}-prepared")
        if payload is None:
            return {}
        features, before, after = payload
        native = read(f"{step:03d}-native-output") or {}
        return {
            "prepared": features,
            "prepare_rng_before": before,
            "prepare_rng_after": after,
            "forward_rng_before": native.get("forward_rng", {}).get("before"),
            "forward_rng_after": native.get("forward_rng", {}).get("after"),
            "prediction": native.get("prediction"),
        }

    label = f"{step:03d}-{state}"
    ready = read(f"{label}-prepared")
    if ready is None:
        return {}
    features, atoms, after = ready
    return {
        "prepared": (features, atoms),
        "prepare_rng_before": read(f"{label}-prepare-entry"),
        "prepare_rng_after": after,
        "forward_rng_before": read(f"model-{step:03d}-entry"),
        "forward_rng_after": read(f"model-{step:03d}-exit"),
        "prediction": read(f"{label}-prediction"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--backend", required=True, choices=("rf3", "protenix"))
    parser.add_argument("--state", required=True)
    parser.add_argument("--pairs", nargs="+", help="Explicit LEFT:RIGHT steps")
    args = parser.parse_args()

    left_paths = load_structures(args.root, args.left)
    right_paths = load_structures(args.root, args.right)
    if args.pairs is None:
        if left_paths.keys() != right_paths.keys():
            raise ValueError("The two arms delivered different request steps")
        pairs = [(step, step) for step in sorted(left_paths)]
    else:
        pairs = [tuple(int(step) for step in item.split(":")) for item in args.pairs]
    for left_step, right_step in pairs:
        coordinates = compare_coordinates(left_paths[left_step], right_paths[right_step])
        left = observations(args.root, args.left, left_step, args.backend, args.state)
        right = observations(args.root, args.right, right_step, args.backend, args.state)
        compared = {
            name: compare_values(
                left[name], right[name],
                ignore=("example_id",) if args.backend == "rf3" and name == "prepared" else (),
                report_max=name in {"prediction", "prepared"},
            )
            for name in left.keys() & right.keys()
            if left[name] is not None and right[name] is not None
        }
        print(json.dumps({
            "backend": args.backend,
            "state": args.state,
            "left": args.left,
            "right": args.right,
            "step": [left_step, right_step],
            **coordinates,
            "observations": compared,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
