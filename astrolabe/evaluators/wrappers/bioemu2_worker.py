"""Shared BioEmu2 implementation for the resident owner and compatibility CLI."""

import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import RLock


@dataclass(frozen=True)
class PreparedRequest(Mapping):
    """Private native inputs with the original request's admission projection.

    The mapping exposes exactly the frozen request fields, so moving host work
    does not change resource-profile matching. Native objects stay in this
    owner process and are consumed only by this request's kernel call.
    """

    request: dict
    system: object
    msa: object
    start: object

    def __getitem__(self, key):
        return self.request[key]

    def __iter__(self):
        return iter(self.request)

    def __len__(self):
        return len(self.request)


def prepare(request):
    from bioemu2 import Protein, System, get_msa, map_cif_atom_order

    request = deepcopy(request)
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
    return PreparedRequest(request, system, msa, start)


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

    request, system, msa, start = (prepared.request, prepared.system,
                                  prepared.msa, prepared.start)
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


class PreparationPipeline:
    """One host preparation ahead of the existing serial model owner.

    Two accepted requests cover preparing, ready, executing and finalizing.
    PipelineExecutor owns admission/drain; DirectKernel still owns model RNG,
    GPU leases, completion and quarantine. No request is retried here.
    """

    max_concurrency = 2

    def __init__(self, kernel, settings):
        from astrolabe.inference_pipeline import PipelineExecutor, Stage

        self.kernel = kernel
        self.settings = deepcopy(settings)
        self._lock = RLock()
        self._outputs = set()
        self._cpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bioemu2-prepare")
        self._model = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bioemu2-model")
        self._pipeline = PipelineExecutor(
            {"cpu": self._cpu, "model": self._model},
            max_pending=self.max_concurrency, on_event=None,
        )
        self._stages = (Stage("bioemu2_prepare", "cpu", self._prepare),
                        Stage("bioemu2_evaluate", "model", kernel))

    def _prepare(self, request):
        from contextlib import nullcontext
        from astrolabe.model_execution import _resource_client, resource_shape
        from astrolabe.runtime.admission import GPU_ADMISSION_WAIT_ENV

        client = _resource_client()
        lease = (client.lease(
            resource="cpu", backend="bioemu2", phase="prepare",
            identity=request["output_dir"], shape=resource_shape(request),
            timeout=0 if os.environ.get(GPU_ADMISSION_WAIT_ENV) == "no-wait" else None,
        ) if client is not None else nullcontext())
        with lease:
            return prepare(request)

    def submit(self, request):
        request = deepcopy(request)
        model_keys = ("cache_dir", "device", "precision", "matmul_precision", "compile_denoiser")
        if any(request.get(key) != self.settings.get(key) for key in model_keys):
            raise ValueError("BioEmu2 request differs from the owner's model settings")
        output = str(Path(request["output_dir"]).resolve())
        with self._lock:
            if output in self._outputs:
                raise ValueError("BioEmu2 requests cannot share an active output directory")
            self._outputs.add(output)
        try:
            future = self._pipeline.submit(self._stages, request, identity=output)
        except BaseException:
            with self._lock:
                self._outputs.remove(output)
            raise

        def completed(_):
            with self._lock:
                self._outputs.remove(output)
        future.add_done_callback(completed)
        return future

    def close(self):
        try:
            self._pipeline.shutdown()
        finally:
            self._cpu.shutdown(wait=True)
            self._model.shutdown(wait=True)
            self.kernel.close()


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
            lambda prepared: prepared, infer, finalize, resource=resource,
            prepare_resource="cpu", finalize_resource="cpu",
        )
        return stages, {
            "backend": "bioemu2", "device": device,
            "compilation_strategy": "compile" if model_settings.get("compile_denoiser") else None,
        }

    kernel = DirectKernel(settings, loader, torch_device=device, lifecycle={
        "device": device, "resource": resource, "residency": "resident_model", "weights_loaded": True,
    })
    pipeline = PreparationPipeline(kernel, settings)

    def handle(request):
        if request.get("operation") == "describe":
            return {"metadata": {
                **kernel.metadata,
                "host_preparation": {"max_pending": pipeline.max_concurrency,
                                     "cpu_workers": 1, "model_workers": 1},
            }}
        if request.get("operation") != "sample":
            raise ValueError("Unknown BioEmu2 operation")
        return pipeline.submit(request["payload"]).result()

    handle.max_concurrency = pipeline.max_concurrency
    handle.close = pipeline.close
    return handle


def main(request_path):
    request = json.loads(Path(request_path).read_text())
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    prepared = prepare(request)
    finalize(execute(load(request), prepared))


if __name__ == "__main__":
    main(sys.argv[1])
