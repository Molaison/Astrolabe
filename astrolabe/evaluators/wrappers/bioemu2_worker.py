"""Shared BioEmu2 implementation for the resident owner and compatibility CLI."""

import json
import os
from pathlib import Path
import sys


def prepare(request):
    from bioemu2 import Protein, System, get_msa, map_cif_atom_order

    output = Path(request["output_dir"])
    chains = request["chains"]
    system = System([Protein(sequence=chain["sequence"], asym_ids=[chain["id"]]) for chain in chains])
    msa_paths = {}
    for index, chain in enumerate(chains):
        path = output / f"query_{index}.a3m"
        path.write_text(f">query\n{chain['sequence']}\n")
        msa_paths[chain["id"]] = path
    msa = get_msa(system, source=msa_paths)
    start = (map_cif_atom_order(system, request["initial_cif"])
             if request["mode"] == "propagation" else None)
    return request, system, msa, start


def load(settings):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from bioemu2 import load_model

    return load_model(
        checkpoint="bioemu2-preview", cache_dir=Path(settings["cache_dir"]),
        device=settings["device"], precision=settings["precision"],
        matmul_precision=settings["matmul_precision"],
        **({"compile_denoiser": True} if settings.get("compile_denoiser") else {}),
    )


def execute(model, prepared):
    from bioemu2 import EmuSession

    request, system, msa, start = prepared
    mode = request["mode"]
    session = EmuSession(system, model=model, mode="equilibrium" if mode == "propagation" else mode, msa=msa)
    if mode == "propagation":
        trajectory = start[[0] * request["num_samples"]]
        for step in range(request["propagation_steps"]):
            trajectory = session.propagate(
                trajectory, lag_time_ns=request["lag_time_ns"],
                batch_size=request["batch_size"], sampler=request["sampler"],
                seed=request["seed"] + step if request["seed"] is not None else None, progress=False,
            )
    else:
        trajectory = session.sample(
            num_samples=request["num_samples"], batch_size=request["batch_size"],
            sampler=request["sampler"], seed=request["seed"], progress=False,
        )
    return request, system, trajectory


def finalize(completed):
    from bioemu2 import check_physicality, save_frames
    from bioemu2.trajectory_io import save_mdtraj_cif_frame

    request, system, trajectory = completed
    output = Path(request["output_dir"])
    physicality = check_physicality(trajectory, system=system)
    save_frames(trajectory, output, physicality=physicality)
    passed = [i for i, valid in enumerate(physicality.passed) if valid]
    report = {"representative_index": passed[0] if passed else None,
              "num_samples": trajectory.n_frames, "physicality_passed": len(passed)}
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise RuntimeError("No BioEmu2 frame passed physicality; see physicality.json")
    save_mdtraj_cif_frame(trajectory[passed[0]], output / "representative.cif")
    return report


def daemon_factory(settings):
    import torch
    from astrolabe.evaluators.runtime_stages import DirectKernel, configured_device_hint
    from astrolabe.model_execution import EvaluatorStages

    device = configured_device_hint(settings, default="cuda:0")
    resource = "cpu" if device == "cpu" else "gpu"

    def loader(model_settings):
        model = load(model_settings)

        def infer(prepared):
            result = execute(model, prepared)
            if resource == "gpu":
                torch.cuda.synchronize(device)
            return result

        stages = EvaluatorStages(
            prepare, infer, finalize, resource=resource,
            prepare_resource="cpu", finalize_resource="cpu",
        )
        return stages, {
            "backend": "bioemu2", "device": device,
            "compilation_strategy": "compile" if model_settings.get("compile_denoiser") else None,
        }

    kernel = DirectKernel(settings, loader, torch_device=device, lifecycle={
        "device": device, "resource": resource, "residency": "resident_model", "weights_loaded": True,
    })

    def handle(request):
        if request.get("operation") == "describe":
            return {"metadata": kernel.metadata}
        if request.get("operation") != "sample":
            raise ValueError("Unknown BioEmu2 operation")
        payload = request["payload"]
        model_keys = ("cache_dir", "device", "precision", "matmul_precision", "compile_denoiser")
        if any(payload.get(key) != settings.get(key) for key in model_keys):
            raise ValueError("BioEmu2 request differs from the owner's model settings")
        return kernel(payload)

    handle.close = kernel.close
    return handle


def main(request_path):
    request = json.loads(Path(request_path).read_text())
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    prepared = prepare(request)
    finalize(execute(load(request), prepared))


if __name__ == "__main__":
    main(sys.argv[1])
