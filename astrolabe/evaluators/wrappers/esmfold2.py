from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
import inspect
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from typing import Any


from astrolabe.evaluators.runtime_stages import (
    DirectKernel,
)


_DAEMON_FACTORY = "astrolabe.evaluators.wrappers.esmfold2:daemon_factory"
_FOLD_COUNTS = ("num_loops", "num_sampling_steps", "num_diffusion_samples")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _path_with_optional_src(path: str | Path | None) -> str | None:
    if path is None:
        return None
    root = Path(path).expanduser().resolve()
    src = root / "src"
    if src.exists():
        return str(src)
    return str(root)


def _prepend_path(path: str | None) -> None:
    if path and path not in sys.path:
        sys.path.insert(0, path)


def _resolve_model_source(model_name: str) -> tuple[str, bool]:
    pinned_snapshot = os.environ.get("GH_ESMFOLD2_MODEL_SNAPSHOT")
    if pinned_snapshot and model_name == "biohub/ESMFold2":
        return pinned_snapshot, True
    return model_name, False


def _resolve_esmc_snapshot_path() -> Path | None:
    esmc_snapshot = os.environ.get("GH_ESMFOLD2_ESMC_SNAPSHOT")
    if not esmc_snapshot:
        return None
    esmc_path = Path(esmc_snapshot).expanduser().resolve()
    for required in ("config.json", "model.safetensors.index.json"):
        if not (esmc_path / required).is_file():
            raise FileNotFoundError(
                f"Pinned ESMFold2 ESMC snapshot is missing {required}: {esmc_path}"
            )
    return esmc_path


def _model_load_kwargs(payload: dict[str, Any], *, pinned_snapshot: bool) -> dict[str, Any]:
    model_kwargs: dict[str, Any] = {
        "esmc_precision": payload.get("esmc_precision") or "bf16",
    }
    cache_dir = payload.get("cache_dir")
    if cache_dir:
        model_kwargs["cache_dir"] = str(Path(cache_dir).expanduser())
    offline = bool(payload.get("local_files_only", False)) or pinned_snapshot
    if offline:
        model_kwargs["local_files_only"] = True
    if _resolve_esmc_snapshot_path() is not None:
        model_kwargs["local_files_only"] = True
    elif offline:
        raise FileNotFoundError(
            "Offline ESMFold2 requires GH_ESMFOLD2_ESMC_SNAPSHOT; the nested "
            "ESMC-6B loader does not inherit local_files_only"
        )
    return model_kwargs


def _load_esmfold2_model(
    model_cls: Any,
    model_name: str,
    model_kwargs: dict[str, Any],
    *,
    esmc_snapshot_path: Path | None,
) -> Any:
    if esmc_snapshot_path is None:
        return model_cls.from_pretrained(model_name, **model_kwargs).eval()

    esmc_precision = model_kwargs.get("esmc_precision") or "bf16"
    model = model_cls.from_pretrained(
        model_name,
        load_esmc=False,
        **model_kwargs,
    )
    model.config.esmc_id = str(esmc_snapshot_path)
    model.load_esmc(str(esmc_snapshot_path), precision=esmc_precision)
    return model.eval()


def _ccd_cache_dir(
    model_source: str,
    *,
    pinned_snapshot: bool,
    local_files_only: bool = False,
) -> Path | None:
    """Return the local model directory that owns the pinned CCD pickle."""
    source = Path(model_source).expanduser()
    if not pinned_snapshot and not source.is_dir():
        if local_files_only:
            explicit_ccd = os.environ.get("ESMCFOLD_CCD_PATH")
            if not explicit_ccd:
                raise FileNotFoundError(
                    "Offline ESMFold2 requires GH_ESMFOLD2_MODEL_SNAPSHOT or "
                    "ESMCFOLD_CCD_PATH"
                )
            ccd = Path(explicit_ccd).expanduser().resolve()
            if not ccd.is_file() or ccd.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Explicit ESMFold2 CCD pickle is missing or empty: {ccd}"
                )
        return None
    source = source.resolve()
    ccd = source / "ccd.pkl"
    if not ccd.is_file() or ccd.stat().st_size == 0:
        raise FileNotFoundError(f"Pinned ESMFold2 CCD pickle is missing or empty: {ccd}")
    return source


def _to_python(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


def _mean_float(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().float().cpu()
    if hasattr(value, "numel") and value.numel() != 1:
        value = value.mean()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _model_identity(payload: dict[str, Any]) -> dict[str, Any]:
    kernel_backend = payload.get("kernel_backend")
    if kernel_backend not in (None, "fused"):
        raise ValueError("ESMFold2 kernel_backend must be null or 'fused'")
    model_name, pinned_snapshot = _resolve_model_source(payload["model_name"])
    esmc_snapshot_path = _resolve_esmc_snapshot_path()
    model_kwargs = _model_load_kwargs(payload, pinned_snapshot=pinned_snapshot)
    ccd_cache_dir = _ccd_cache_dir(
        model_name,
        pinned_snapshot=pinned_snapshot,
        local_files_only=bool(payload.get("local_files_only", False)),
    )
    return {
        "model_name": model_name,
        "requested_model_name": payload["model_name"],
        "pinned_snapshot": pinned_snapshot,
        "device": payload.get("device"),
        "model_kwargs": model_kwargs,
        "esmc_snapshot_path": (
            str(esmc_snapshot_path) if esmc_snapshot_path is not None else None
        ),
        "ccd_cache_dir": str(ccd_cache_dir) if ccd_cache_dir is not None else None,
        "chunk_size": payload.get("chunk_size"),
        **({"kernel_backend": kernel_backend} if kernel_backend is not None else {}),
        "esm_repo_path": payload.get("esm_repo_path"),
        "transformers_repo_path": payload.get("transformers_repo_path"),
    }


def _fold_request(payload: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    _validate_scientific_knobs(payload)
    fold_kwargs = {"seed": payload.get("seed")}
    for key in _FOLD_COUNTS:
        if payload.get(key) is not None:
            fold_kwargs[key] = int(payload[key])
    for key in ("early_exit", "noise_scale", "step_scale", "max_inference_sigma"):
        if payload.get(key) is not None:
            fold_kwargs[key] = payload[key]
    return {
        "model_identity": identity,
        "output_dir": payload["output_dir"],
        "jobs": payload["jobs"],
        "fold_kwargs": fold_kwargs,
    }


def _resolve_native_fold_counts(options: dict[str, Any], native_fold) -> dict[str, Any]:
    """Match the installed public fold API while executing its stages separately."""
    missing = [key for key in _FOLD_COUNTS if options.get(key) is None]
    if not missing:
        return options
    parameters = inspect.signature(native_fold).parameters
    resolved = dict(options)
    for key in missing:
        parameter = parameters.get(key)
        default = parameter.default if parameter is not None else inspect.Parameter.empty
        if type(default) is not int or default <= 0:
            raise ValueError(
                f"Biohub fold does not declare a positive integer default for {key}; "
                f"set {key} explicitly for this backend"
            )
        resolved[key] = default
    return resolved


def _validate_scientific_knobs(options: dict[str, Any]) -> None:
    from astrolabe.component_contracts import esmfold2_request_errors

    errors = esmfold2_request_errors(options, path="evaluator.esmfold2")
    if errors:
        raise ValueError("\n".join(errors))


def _job_result(result: Any, *, name: str, output_dir: str) -> dict[str, Any]:
    if isinstance(result, list):
        result = result[0]
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    structure_path = directory / f"{name}_model.cif"
    structure_path.write_text(result.complex.to_mmcif(), encoding="utf-8")
    return {
        "name": name,
        "structure_path": str(structure_path),
        "plddt": _to_python(result.plddt),
        "plddt_mean": _mean_float(result.plddt),
        "ptm": _mean_float(result.ptm),
        "iptm": _mean_float(result.iptm),
        "pae": _to_python(getattr(result, "pae", None)),
        "pde": _to_python(getattr(result, "pde", None)),
    }


def _core_sample_evidence(decoded: Any, prepared, representative_path: Path) -> dict[str, Any]:
    """Retain the coordinates and confidence from each native decoded sample."""
    samples = decoded if isinstance(decoded, list) else [decoded]
    token_coordinates = None
    residue_coordinates = None
    chain_coordinates = None
    if all(
        hasattr(chain, "asym_id") and hasattr(chain, "chain_id") and hasattr(chain, "tokens")
        for chain in prepared.chain_infos
    ):
        # ChainInfo and TokenInfo come from the same native builder as the
        # confidence tensors. Do not infer token order from CIF rows or sequences.
        tokens = {
            token.token_index: [chain.chain_id, token.residue_index + 1]
            for chain in prepared.chain_infos
            for token in chain.tokens
        }
        if tokens and set(tokens) == set(range(len(tokens))):
            token_coordinates = [tokens[index] for index in range(len(tokens))]
        # Match the native decoder's chain order and its grouping of tokens
        # into one coordinate residue and one confidence value per site.
        residue_coordinates = list(dict.fromkeys(
            (chain.chain_id, token.residue_index + 1)
            for chain in prepared.chain_infos
            for token in chain.tokens
        ))
        asym_ids = {chain.asym_id: chain.chain_id for chain in prepared.chain_infos}
        chain_coordinates = {
            "native": [asym_ids.get(index) for index in range(max(asym_ids, default=-1) + 1)],
            "chain_ptm": [
                asym_ids.get(index) for index in prepared.features["asym_id"][0][
                    prepared.features["token_attention_mask"][0].bool()
                ].unique(sorted=True).tolist()
            ],
        }

    rows = []
    sample_directory = representative_path.parent / "samples" / representative_path.stem
    for index, sample in enumerate(samples):
        structure_path = representative_path
        row = {
            "native_id": f"diffusion:{index}",
            "residue_plddt": _to_python(sample.complex.plddt),
        }
        if index != 0:
            sample_directory.mkdir(parents=True, exist_ok=True)
            structure_path = sample_directory / f"diffusion-{index}_model.cif"
            structure_path.write_text(sample.complex.to_mmcif(), encoding="utf-8")
            row.update(
                plddt=_to_python(sample.plddt),
                plddt_mean=_mean_float(sample.plddt),
                ptm=_mean_float(sample.ptm),
                iptm=_mean_float(sample.iptm),
                pae=_to_python(getattr(sample, "pae", None)),
            )
        row["structure_path"] = str(structure_path)
        # Some upstream processors do not copy PDE from the confidence head
        # into the decoded object. The head's leading axis is the same sample
        # axis that decode uses for coordinates, pLDDT, PAE and pTM.
        pde = getattr(sample, "pde", None)
        pde_batch = prepared.output.get("pde")
        if pde is None and pde_batch is not None and pde_batch.shape[0] == len(samples):
            pde = pde_batch[index]
        row["pde"] = _to_python(pde)
        row["pair_chains_iptm"] = _to_python(getattr(sample, "pair_chains_iptm", None))
        rows.append(row)

    return {
        "samples": rows,
        "selected": rows[0]["native_id"],
        "fold_seed": prepared.request["fold_kwargs"].get("seed"),
        "native_token_device": str(prepared.features["token_attention_mask"].device),
        "token_coordinates": token_coordinates,
        "residue_coordinates": residue_coordinates,
        "chain_coordinates": chain_coordinates,
    }


def _chain_ptm_from_logits(output: dict[str, Any], features: dict[str, Any]) -> list[float]:
    """Calculate single-chain pTM from native ESMFold2 PAE distributions.

    Use each chain's length for d0 and the maximum per-alignment mean,
    matching the AF3 chain-pTM aggregation. This is not the diagonal of
    ESMFold2's pair_chains_iptm, which uses a global d0 and pairwise mean.
    """
    import torch

    logits = output.get("pae_logits")
    if logits is None or logits.shape[0] < 1:
        raise ValueError("ESMFold2 chain pTM requires PAE logits")
    # _job_result likewise selects the first decoded sample.
    logits = logits[0].float()
    asym = features["asym_id"][0]
    mask = features["token_attention_mask"][0].bool()
    if logits.ndim != 3 or logits.shape[:2] != (asym.numel(), asym.numel()):
        raise ValueError("ESMFold2 PAE logits do not match token chain identities")
    bins = logits.shape[-1]
    centers = (torch.arange(bins, device=logits.device, dtype=logits.dtype) + 0.5) * (32.0 / bins)
    scores = []
    for chain_id in torch.unique(asym[mask], sorted=True):
        indices = torch.nonzero(mask & (asym == chain_id), as_tuple=True)[0]
        length = int(indices.numel())
        d0 = 1.24 * (max(length, 19) - 15) ** (1.0 / 3.0) - 1.8
        terms = 1.0 / (1.0 + (centers / d0) ** 2)
        selected = logits.index_select(0, indices).index_select(1, indices)
        expected = (torch.softmax(selected, dim=-1) * terms).sum(dim=-1)
        scores.append(float(expected.mean(dim=-1).max().item()))
    if not scores:
        raise ValueError("ESMFold2 chain pTM has no unmasked chains")
    return scores


def _protein_inputs(chains: list[dict[str, Any]]) -> list[Any]:
    from Bio import SeqIO
    from esm.models.esmfold2 import ProteinInput
    from esm.utils.msa import MSA
    from esm.utils.parsing import FastaEntry

    inputs = []
    for chain in chains:
        msa_text = chain.get("unpaired_msa")
        msa = None
        if msa_text:
            records = list(SeqIO.parse(StringIO(msa_text), "fasta"))
            if not records or str(records[0].seq) != str(chain["sequence"]):
                raise ValueError("ESMFold2 MSA query does not match its chain sequence")
            msa = MSA([FastaEntry(r.description, str(r.seq)) for r in records])
        mods = {}
        if chain.get("ccd_modifications"):
            from esm.models.esmfold2.prepare_input import get_ligand_ccd_atoms_with_charges
            from esm.utils.structure.input_builder import Modification

            modifications = []
            for ccd, position in chain["ccd_modifications"]:
                if not get_ligand_ccd_atoms_with_charges(ccd):
                    raise ValueError(f"ESMFold2 CCD {ccd!r} not found; refusing backbone-only substitution")
                modifications.append(Modification(position=position, ccd=ccd))
            mods["modifications"] = modifications
        inputs.append(ProteinInput(id=str(chain["id"]), sequence=str(chain["sequence"]), msa=msa, **mods))
    return inputs


@dataclass
class _PreparedESMFold2:
    request: dict[str, Any]
    features: Any
    chain_infos: Any
    capture_logs: bool
    stdout: StringIO = field(default_factory=StringIO)
    stderr: StringIO = field(default_factory=StringIO)
    output: Any = None

    @contextmanager
    def logs(self):
        if not self.capture_logs:
            yield
        else:
            with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
                yield


@dataclass(frozen=True)
class _ESMFold2Worker:
    model: Any
    builder: Any
    identity: dict[str, Any]
    device: str
    provider_report: dict | None = field(default=None, repr=False, compare=False)
    _kernel: Any = field(default=None, repr=False, compare=False)

    @property
    def metadata(self):
        return self._kernel.metadata

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("operation") == "describe":
            return self._kernel.handle(payload)
        return self.infer(payload)

    def infer(
        self, payload: dict[str, Any], *, capture_logs: bool = True
    ) -> dict[str, Any] | Any:
        if payload.get("model_identity") != self.identity:
            raise ValueError(
                "ESMFold2 request model settings do not match the loaded model owner"
            )
        if self._kernel is None:
            raise RuntimeError("ESMFold2 inference requires the staged runtime")
        result = {"model_name": self.identity["model_name"],
                  "device": self.device, "jobs": []}
        if self.provider_report is not None:
            result["execution_provider"] = self.provider_report
        stdout, stderr = [], []
        # Native fold interleaves prep/model/decode per job. Preparing the whole
        # batch first would change the unseeded random stream and peak memory.
        for job in payload["jobs"]:
            fold_kwargs = dict(payload["fold_kwargs"])
            if fold_kwargs.get("seed") is None and job.get("seed") is not None:
                fold_kwargs["seed"] = int(job["seed"])
            response = self._kernel((
                {**payload, "jobs": [job], "fold_kwargs": fold_kwargs}, capture_logs,
            ))
            if capture_logs:
                stdout.append(response["stdout"])
                stderr.append(response["stderr"])
                response = response["result"]
            result["jobs"].append(response)
        if not capture_logs:
            return result
        return {
            "result": result,
            "stdout": "".join(stdout),
            "stderr": "".join(stderr),
        }

    def stages(self):
        from astrolabe.model_execution import EvaluatorStages

        resource = "cpu" if self.device == "cpu" else "gpu"
        return EvaluatorStages(
            prepare=self._prepare_native,
            execute=self._execute_native,
            finalize=self._finalize_native,
            resource=resource,
            prepare_resource=resource,
            finalize_resource=resource,
            pipeline_slots=1,
        )

    def _prepare_native(self, value):
        from esm.models.esmfold2 import StructurePredictionInput
        from astrolabe.model_execution import preserve_remote_cuda_state

        request, capture_logs = value
        if request.get("model_identity") != self.identity:
            raise ValueError("ESMFold2 request model settings do not match the loaded model owner")
        if len(request["jobs"]) != 1:
            raise ValueError("ESMFold2 stages require exactly one job per request")
        options = request["fold_kwargs"]
        _validate_scientific_knobs(options)
        supported = {"seed", "num_loops", "num_sampling_steps", "num_diffusion_samples",
                     "early_exit", "noise_scale", "step_scale", "max_inference_sigma"}
        unknown = options.keys() - supported
        if unknown:
            raise ValueError(f"Unsupported Biohub ESMFold2 fold options: {sorted(unknown)}")
        options = _resolve_native_fold_counts(options, self.builder.fold)
        request = {**request, "fold_kwargs": options}
        job = request["jobs"][0]
        prepared = _PreparedESMFold2(request, None, None, capture_logs)
        with prepared.logs():
            chains = _protein_inputs(job["chains"])
            seed = options.get("seed")
            # Native preparation restores actual RNG state when explicitly
            # seeded. Preserve only the runtime's virtual CUDA receipt around it.
            with preserve_remote_cuda_state() if seed is not None else nullcontext():
                prepared.features, prepared.chain_infos = self.builder.prepare_input(
                    StructurePredictionInput(sequences=chains),
                    seed=seed, device=self.model.device,
                )
        return self._pending(prepared, keepalive=prepared)

    def _execute_native(self, prepared):
        import torch
        from esm.models.esmfold2.processor import _seed_context
        from astrolabe.model_execution import preserve_remote_cuda_state

        options = dict(prepared.request["fold_kwargs"])
        seed = options.pop("seed", None)
        with prepared.logs(), torch.no_grad():
            with preserve_remote_cuda_state() if seed is not None else nullcontext():
                with _seed_context(seed) if seed is not None else nullcontext():
                    # One complete Biohub forward: ESMC, all recycles, diffusion,
                    # and prediction heads. No decoding, scoring, or D2H here.
                    prepared.output = self.model(**prepared.features, **options)
        return self._pending(prepared, keepalive=prepared)

    def _pending(self, value, *, keepalive):
        """Fence this request's work on the model stream at every boundary."""
        import torch
        from astrolabe.inference_pipeline import Pending

        if self.device == "cpu":
            completion = lambda: None
            event = None
        else:
            with torch.cuda.device(self.model.device):
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(self.model.device))
            completion = event.synchronize
        return Pending(value, completion, keepalive=(self.model, keepalive, event))

    def _finalize_native(self, prepared):
        request = prepared.request
        job = request["jobs"][0]
        with prepared.logs():
            decoded = self.builder.decode(
                prepared.output, prepared.features, prepared.chain_infos,
                num_diffusion_samples=request["fold_kwargs"]["num_diffusion_samples"],
                complex_id=str(job["name"]),
            )
            result = _job_result(decoded, name=str(job["name"]), output_dir=request["output_dir"])
            result["fold_counts"] = {key: request["fold_kwargs"][key] for key in _FOLD_COUNTS}
            result["chain_ptm"] = _chain_ptm_from_logits(prepared.output, prepared.features)
            if job.get("include_sample_evidence"):
                result["sample_evidence"] = _core_sample_evidence(
                    decoded, prepared, Path(result["structure_path"]),
                )
        if prepared.capture_logs:
            result = {"result": result, "stdout": prepared.stdout.getvalue(),
                      "stderr": prepared.stderr.getvalue()}
        # Decode may launch device work unrelated to the exported CPU fields.
        # Retain native outputs and wait for that work before releasing capacity.
        return self._pending(result, keepalive=(prepared, decoded))


def _load_worker(identity, device):
    from esm.models.esmfold2 import ESMFold2InputBuilder
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

    identity["model_kwargs"] = dict(identity["model_kwargs"])
    esmc_snapshot_path = identity.get("esmc_snapshot_path")

    model = _load_esmfold2_model(
        ESMFold2Model,
        identity["model_name"],
        identity["model_kwargs"],
        esmc_snapshot_path=(
            Path(esmc_snapshot_path) if esmc_snapshot_path is not None else None
        ),
    )
    if device != "cpu":
        model = model.to(device)
    if identity.get("kernel_backend") == "fused":
        model.set_kernel_backend("fused")
        model.set_chunk_size(identity["chunk_size"])
    elif identity.get("chunk_size") is not None and hasattr(model, "set_chunk_size"):
        model.set_chunk_size(identity["chunk_size"])

    ccd_cache_dir = identity.get("ccd_cache_dir")
    builder = ESMFold2InputBuilder(
        ccd_cache=Path(ccd_cache_dir) if ccd_cache_dir is not None else None
    )
    return _ESMFold2Worker(
        model=model,
        builder=builder,
        identity=identity,
        device=device,
    )


def daemon_factory(settings: dict[str, Any]) -> _ESMFold2Worker:
    loaded = []

    def loader(raw_settings):
        import torch
        from astrolabe.provider_runtime import load_with_model_provider, validate_staged_esmfold2_provider

        identity = dict(raw_settings["identity"])
        if os.environ.get("ESMFOLD2_OPT", "").strip().lower() not in {"", "off"}:
            validate_staged_esmfold2_provider(identity["requested_model_name"], identity)
        _prepend_path(_path_with_optional_src(identity["transformers_repo_path"]))
        _prepend_path(_path_with_optional_src(identity["esm_repo_path"]))
        device = identity.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        request = raw_settings.get("_provider_request") or {}
        uses_kit = request.get("provider") == "anthropic" and request.get("mode") == "exact"

        def configure(kit, worker):
            kit.stack.apply_to(worker.model, worker.builder, trigger="astrolabe_staged_worker")

        if uses_kit and identity.get("device") == "cpu":
            raise ValueError("ESMFold2 exact requires a supported CUDA device, not an explicit CPU device")
        device_scope = torch.cuda.device(device) if uses_kit and str(device).startswith("cuda:") else nullcontext()
        with device_scope:
            worker, provider_report = load_with_model_provider(
                "esmfold2", raw_settings, lambda: _load_worker(identity, device), configure,
            )
        object.__setattr__(worker, "provider_report", provider_report)
        loaded.append(worker)
        metadata = {"backend": "esmfold2", "device": worker.device,
            "residency": raw_settings.get("residency", "resident_model"),
            "weights_loaded": True}
        if provider_report is not None:
            metadata["execution_provider"] = provider_report
        return worker.stages(), metadata

    kernel = DirectKernel(
        settings, loader,
        torch_device=str(settings["identity"].get("device") or "auto"),
        lifecycle={"backend": "esmfold2", "residency": settings.get("residency", "resident_model"),
                   "weights_loaded": True, "staging": "biohub_prepare_model_decode"},
    )
    worker = loaded[0]
    object.__setattr__(worker, "_kernel", kernel)
    return worker


def _worker_run(payload: dict[str, Any]) -> dict[str, Any]:
    from astrolabe.model_daemon import DaemonSpec
    from astrolabe.provider_runtime import activate_child_provider, prepare_provider_spec

    identity = _model_identity(payload)
    request = _fold_request(payload, identity)
    settings = {"identity": identity, "residency": "one_shot"}
    spec = prepare_provider_spec(DaemonSpec(
        backend="esmfold2", factory=_DAEMON_FACTORY, settings=settings,
    ))
    if spec.provider is not None:
        activate_child_provider(spec)
    worker = daemon_factory(spec.settings)
    return worker.infer(request, capture_logs=False)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Biohub ESMFold2 inference jobs.")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    result = _worker_run(payload)
    Path(args.output_json).write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0


class ESMFold2Runner:
    def __init__(
        self,
        *,
        python_bin: str | None = None,
        esm_repo_path: str | None = None,
        transformers_repo_path: str | None = None,
        model_name: str = "biohub/ESMFold2",
        cache_dir: str | None = None,
        device: str | None = None,
        esmc_precision: str = "bf16",
        num_loops: int | None = None,
        num_sampling_steps: int | None = None,
        num_diffusion_samples: int | None = None,
        seed: int | None = None,
        lm_dropout: float | None = None,
        msa_max_depth: int | None = None,
        msa_column_mask_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        max_inference_sigma: int | None = None,
        early_exit: bool | None = None,
        chunk_size: int | None = 64,
        kernel_backend: str | None = None,
        local_files_only: bool = False,
        timeout_seconds: float | None = None,
        execution_mode: str = "daemon",
    ) -> None:
        if execution_mode not in {"daemon", "subprocess"}:
            raise ValueError(
                "ESMFold2 execution_mode must be 'daemon' or 'subprocess'."
            )
        self.python_bin = python_bin
        self.esm_repo_path = esm_repo_path
        self.transformers_repo_path = transformers_repo_path
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.device = device
        self.esmc_precision = esmc_precision
        self.num_loops = num_loops
        self.num_sampling_steps = num_sampling_steps
        self.num_diffusion_samples = num_diffusion_samples
        self.seed = seed
        self.lm_dropout = lm_dropout
        self.msa_max_depth = msa_max_depth
        self.msa_column_mask_rate = msa_column_mask_rate
        self.noise_scale = noise_scale
        self.step_scale = step_scale
        self.max_inference_sigma = max_inference_sigma
        self.early_exit = early_exit
        self.chunk_size = chunk_size
        if kernel_backend not in (None, "fused"):
            raise ValueError("ESMFold2 kernel_backend must be null or 'fused'")
        self.kernel_backend = kernel_backend
        self.local_files_only = local_files_only
        self.timeout_seconds = timeout_seconds
        self.execution_mode = execution_mode
        self._daemon: Any = None
        self._daemon_settings: dict[str, Any] | None = None

    @classmethod
    def from_config(cls, config: Any) -> "ESMFold2Runner":
        from astrolabe.component_contracts import esmfold2_arguments, normalize_evaluator_options

        if hasattr(config, "items"):
            container = dict(config)
        else:
            from omegaconf import OmegaConf

            container = OmegaConf.to_container(config, resolve=True)
        if not isinstance(container, dict):
            raise TypeError("ESMFold2 config must resolve to a mapping")
        normalized = normalize_evaluator_options("esmfold2", container)
        return cls(**esmfold2_arguments(normalized))

    def _payload(
        self, jobs: list[dict[str, Any]], output_dir: Path
    ) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "cache_dir": self.cache_dir,
            "local_files_only": self.local_files_only,
            "esm_repo_path": self.esm_repo_path,
            "transformers_repo_path": self.transformers_repo_path,
            "esmc_precision": self.esmc_precision,
            "num_loops": self.num_loops,
            "num_sampling_steps": self.num_sampling_steps,
            "num_diffusion_samples": self.num_diffusion_samples,
            "seed": self.seed,
            "lm_dropout": self.lm_dropout,
            "msa_max_depth": self.msa_max_depth,
            "msa_column_mask_rate": self.msa_column_mask_rate,
            "noise_scale": self.noise_scale,
            "step_scale": self.step_scale,
            "max_inference_sigma": self.max_inference_sigma,
            "early_exit": self.early_exit,
            "chunk_size": self.chunk_size,
            "kernel_backend": self.kernel_backend,
            "output_dir": str(output_dir / "structures"),
            "jobs": jobs,
        }

    def _daemon_spec(self, identity: dict[str, Any]) -> Any:
        from astrolabe.model_daemon import DaemonSpec

        env = {}
        import_roots = [str(_repo_root())]
        if os.environ.get("PYTHONPATH"):
            import_roots.append(os.environ["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(import_roots)
        return DaemonSpec(
            backend="esmfold2",
            factory=_DAEMON_FACTORY,
            settings={"identity": identity},
            python_bin=self.python_bin or sys.executable,
            cwd=str(_repo_root()),
            env=env,
        )

    def _ensure_daemon(self, identity: dict[str, Any]) -> Any:
        if getattr(self, "_cleanup_pending", False):
            raise RuntimeError("ESMFold2 daemon cleanup is unresolved")
        if self._daemon is not None and self._daemon_settings == identity:
            return self._daemon
        self.shutdown()

        from astrolabe.model_execution import NativeModelClient

        spec = self._daemon_spec(identity)
        self._daemon = NativeModelClient(
            spec.backend, spec.factory, spec.settings,
            python_bin=spec.python_bin, cwd=spec.cwd, env=spec.env,
            startup_timeout=max(300, self.timeout_seconds or 300),
            request_timeout=self.timeout_seconds,
            shutdown_timeout=30,
            max_pending=4,
            direct_payload=True,
        )
        self._daemon_settings = identity
        return self._daemon

    def prepare_shared_model(self):
        if self.execution_mode != "daemon":
            return None
        return self._ensure_daemon(_model_identity(self._payload([], Path("."))))

    @property
    def pid(self) -> int | None:
        return self._daemon.pid if self._daemon is not None else None

    def shutdown(self) -> None:
        daemon = self._daemon
        self._cleanup_pending = True
        if daemon is not None:
            daemon.shutdown()
        self._daemon = None
        self._daemon_settings = None
        self._cleanup_pending = False

    def _run_daemon(
        self,
        payload: dict[str, Any],
        identity: dict[str, Any],
        output_json: Path,
        stdout_log: Path,
        stderr_log: Path,
    ) -> dict[str, Any]:
        response = self._ensure_daemon(identity).request(
            {
                **payload,
                "model_identity": identity,
                "output_dir": payload["output_dir"],
                "jobs": payload["jobs"],
                "fold_kwargs": _fold_request(payload, identity)["fold_kwargs"],
            }
        )
        if not isinstance(response, dict) or "result" not in response:
            raise RuntimeError(f"Unexpected ESMFold2 daemon response: {response!r}")
        stdout_log.write_text(str(response.get("stdout") or ""), encoding="utf-8")
        stderr_log.write_text(str(response.get("stderr") or ""), encoding="utf-8")
        result = response["result"]
        output_json.write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
        return result

    def _run_subprocess(
        self, payload, *, input_json, output_json, stdout_log, stderr_log,
    ):
        # The child owns loading, stage admission and request memory. An outer
        # CLI bridge lease would hide the strict boundary and deadlock its child.
        return self._run_subprocess_native(payload,
            input_json=input_json, output_json=output_json,
            stdout_log=stdout_log, stderr_log=stderr_log,
        )

    def _run_subprocess_native(
        self,
        payload: dict[str, Any],
        *,
        input_json: Path,
        output_json: Path,
        stdout_log: Path,
        stderr_log: Path,
    ) -> dict[str, Any]:
        python_bin = self.python_bin or sys.executable
        if not shutil.which(python_bin) and not Path(python_bin).exists():
            raise FileNotFoundError(f"ESMFold2 python_bin not found: {python_bin}")
        env = os.environ.copy()
        if env.get("ASTROLABE_MODEL_PROVIDERS") or env.get("ESMFOLD2_OPT"):
            from astrolabe.provider_runtime import validate_staged_esmfold2_provider

            validate_staged_esmfold2_provider(payload["model_name"], payload)
        pythonpath = [str(_repo_root())]
        if env.get("PYTHONPATH"):
            pythonpath.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
        cmd = [
            python_bin,
            "-m",
            "astrolabe.evaluators.wrappers.esmfold2",
            "--input-json",
            str(input_json),
            "--output-json",
            str(output_json),
        ]
        completed = subprocess.run(
            cmd,
            cwd=str(_repo_root()),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self.timeout_seconds,
        )
        stdout_log.write_text(completed.stdout, encoding="utf-8")
        stderr_log.write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            tail = "\n".join(completed.stderr.splitlines()[-30:])
            raise RuntimeError(
                f"ESMFold2 subprocess failed with exit code {completed.returncode}. "
                f"See {stderr_log}. Stderr tail:\n{tail}"
            )
        if not output_json.exists():
            raise FileNotFoundError(f"ESMFold2 output JSON was not written: {output_json}")
        return json.loads(output_json.read_text(encoding="utf-8"))

    def run(self, jobs: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(job.get("include_sample_evidence") for job in jobs):
            output_dir = Path(mkdtemp(prefix="core-", dir=output_dir))
        payload = self._payload(jobs, output_dir)
        _validate_scientific_knobs(payload)
        identity = _model_identity(payload)
        input_json = output_dir / "esmfold2_input.json"
        output_json = output_dir / "esmfold2_output.json"
        stdout_log = output_dir / "esmfold2.stdout.log"
        stderr_log = output_dir / "esmfold2.stderr.log"
        input_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

        if self.execution_mode == "subprocess":
            return self._run_subprocess(
                payload,
                input_json=input_json,
                output_json=output_json,
                stdout_log=stdout_log,
                stderr_log=stderr_log,
            )
        return self._run_daemon(
            payload,
            identity,
            output_json,
            stdout_log,
            stderr_log,
        )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
