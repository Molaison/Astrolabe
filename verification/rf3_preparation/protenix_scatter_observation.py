"""Observe a selected Protenix atom-to-token reduction in an isolated audit."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import torch


def _cpu_snapshot(tensor):
    return tensor.detach().to(device="cpu", copy=True)


def _delta(left, right):
    difference = left.to(torch.float64) - right.to(torch.float64)
    return {
        "different": int(torch.count_nonzero(difference)),
        "elements": left.numel(),
        "max_abs": float(difference.abs().max()),
    }


class AtomToTokenScatter:
    """Record the native scatter and replay its actual inputs after inference."""

    def __init__(self, aggregate_index):
        self.aggregate_index = aggregate_index
        self.calls = []
        self.aggregations = 0
        self.division = {}

    @contextmanager
    def observe(self):
        from protenix.model.modules import transformer

        native_aggregate = transformer.aggregate_atom_to_token
        native_add = torch.Tensor.scatter_add_
        native_divide = torch.Tensor.true_divide_

        def observe_add(destination, dim, index, source, *args, **kwargs):
            if args or kwargs:
                raise RuntimeError("Unexpected Protenix scatter_add_ signature")
            # Observations for the two consecutive operations in scatter_mean:
            # sum the floating atom features, then count the atoms.
            call = {
                "dim": dim,
                "initial": destination.detach().clone(),
                "index": index,
                "source": source,
                "observed_index": index.detach().clone(),
                "observed_source": source.detach().clone(),
                "destination_stride": destination.stride(),
            }
            result = native_add(destination, dim, index, source)
            call["result"] = result.detach().clone()
            self.calls.append(call)
            return result

        def observe_divide(numerator, denominator):
            self.division = {
                "numerator": numerator.detach().clone(),
                "denominator": denominator.detach().clone(),
            }
            result = native_divide(numerator, denominator)
            self.division["result"] = result.detach().clone()
            return result

        def observe_aggregate(*args, **kwargs):
            self.aggregations += 1
            if self.aggregations != self.aggregate_index:
                return native_aggregate(*args, **kwargs)
            with patch.object(torch.Tensor, "scatter_add_", observe_add), \
                    patch.object(torch.Tensor, "true_divide_", observe_divide):
                return native_aggregate(*args, **kwargs)

        with patch.object(transformer, "aggregate_atom_to_token", observe_aggregate):
            yield

    def publish(self, directory, name, *, repeats=32):
        if len(self.calls) != 2 or not self.division:
            raise RuntimeError(f"Expected feature sum, atom count and division, observed {len(self.calls)} scatters")
        payload = {}
        report = {"aggregate_index": self.aggregate_index}
        for label, call in zip(("feature_sum", "atom_count"), self.calls):
            self._replay(label, call, repeats, report, payload)
        for key, value in self.division.items():
            payload[f"division/{key}"] = _cpu_snapshot(value)
        (directory / f"{name}.scatter.json").write_text(json.dumps(report, indent=2) + "\n")
        torch.save(payload, directory / f"{name}.scatter.pt")

    @staticmethod
    def _replay(label, call, repeats, report, payload):
        initial, source, index, dim = (call[key] for key in ("initial", "source", "index", "dim"))
        torch.cuda.synchronize(source.device)
        source_before, index_before = _cpu_snapshot(source), _cpu_snapshot(index)
        if not torch.equal(source_before, _cpu_snapshot(call["observed_source"])) or not torch.equal(
            index_before, _cpu_snapshot(call["observed_index"])
        ):
            raise RuntimeError("Protenix modified the saved scatter inputs after the native call")
        cuda_rng_before = torch.cuda.get_rng_state(source.device)
        native_result = _cpu_snapshot(call["result"])
        for key in ("initial", "source", "index", "result"):
            payload[f"{label}/{key}"] = _cpu_snapshot(call[key])

        outputs = []
        for _ in range(repeats):
            destination = initial.clone(memory_format=torch.preserve_format)
            if destination.stride() != call["destination_stride"]:
                raise RuntimeError("Replay destination layout differs from the native scatter")
            destination.scatter_add_(dim, index, source)
            # Compare the completed kernel with immutable inputs and a fresh
            # destination. None of these outputs return to the running model.
            torch.cuda.synchronize(source.device)
            outputs.append(_cpu_snapshot(destination))

        if not torch.equal(source_before, _cpu_snapshot(source)) or not torch.equal(index_before, _cpu_snapshot(index)):
            raise RuntimeError("Read-only Protenix scatter inputs changed during the replay")
        replay_differences = [_delta(native_result, output) for output in outputs]
        first_diff = next((output for output in outputs[1:] if not torch.equal(outputs[0], output)), None)
        payload[f"{label}/replay_0"] = outputs[0]
        if first_diff is not None:
            payload[f"{label}/replay_different"] = first_diff
        first_cell = None
        if first_diff is not None:
            coordinate = tuple((outputs[0] != first_diff).nonzero()[0].tolist())
            first_cell = {"output_index": list(coordinate),
                          "value_first_replay": float(outputs[0][coordinate]),
                          "value_different_replay": float(first_diff[coordinate])}
        report[label] = {
            "op": "torch.Tensor.scatter_add_",
            "dim": dim,
            "dtype": str(source.dtype),
            "source_shape": list(source.shape),
            "source_stride": list(source.stride()),
            "index_stride": list(index.stride()),
            "destination_stride": list(call["destination_stride"]),
            "replays": repeats,
            "replays_different_from_native": sum(bool(row["different"]) for row in replay_differences),
            "replays_different_from_first": sum(not torch.equal(outputs[0], output) for output in outputs[1:]),
            "max_abs_from_native": max(row["max_abs"] for row in replay_differences),
            "within_replays_first_difference": None if first_diff is None else _delta(outputs[0], first_diff),
            "example": first_cell,
            "cuda_rng_equal_before_after": torch.equal(cuda_rng_before, torch.cuda.get_rng_state(source.device)),
        }
        if label == "feature_sum":
            def ordered_sum():
                total = payload[f"{label}/initial"].clone()
                for atom in range(source_before.size(dim)):
                    total.scatter_add_(dim, index_before.narrow(dim, atom, 1), source_before.narrow(dim, atom, 1))
                return total

            ordered = ordered_sum()
            payload[f"{label}/ordered_cpu_shadow"] = ordered
            report[label]["ordered_cpu_shadow"] = {
                "reproducible": torch.equal(ordered, ordered_sum()),
                "difference_from_native": _delta(native_result, ordered),
            }


def main():
    parser = argparse.ArgumentParser(description="Compare two native Protenix tensor captures.")
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--stages", action="store_true", help="Compare the full stage traces in execution order")
    args = parser.parse_args()
    first, repeat = (
        torch.load(path, weights_only=True, map_location="cpu")
        for path in (args.first, args.repeat)
    )
    if args.stages:
        if tuple(first) != tuple(repeat):
            raise ValueError("Stage ordering or tensor identities changed between the two arms")
        fields = list(first)
    else:
        operands = ("initial", "source", "index", "result")
        fields = [f"{label}/{key}" for label in ("feature_sum", "atom_count") for key in operands]
        fields += [f"division/{key}" for key in ("numerator", "denominator", "result")]
    result = {}
    for key in fields:
        if first[key].shape != repeat[key].shape or first[key].dtype != repeat[key].dtype:
            raise ValueError(f"Shape or dtype changed for {key}")
        if not args.stages or not torch.equal(first[key], repeat[key]):
            result[key] = _delta(first[key], repeat[key])
    if args.stages:
        result = {"tensors": len(first), "differences": result}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
