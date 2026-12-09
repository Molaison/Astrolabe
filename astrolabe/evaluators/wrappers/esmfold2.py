from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from hashlib import sha256
import inspect
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import threading
from typing import Any
import warnings


from astrolabe.core.component_contracts import (
    ESMFOLD2_DEFAULT_MODEL,
    ESMFOLD2_FAST_MODEL,
    ESMFOLD2_FOLD_OVERRIDES,
)
from astrolabe.evaluators.runtime_stages import DirectKernel
from astrolabe.config.software_catalog import ESMFOLD2_CCD_REPO, ESMFOLD2_CCD_REVISION, ESMFOLD2_MODEL_REVISIONS
from astrolabe.evaluators.worker_pool import GpuEvaluatorPool, resolve_workers_per_gpu


_DAEMON_FACTORY = "astrolabe.evaluators.wrappers.esmfold2:daemon_factory"
_FOLD_COUNTS = ("num_loops", "num_sampling_steps", "num_diffusion_samples")


def _request_payload_identity(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(encoded.encode("utf-8")).hexdigest()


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


def _native_snapshot(model_name: str, variable: str, snapshot: str) -> Path:
    """Verify the local release layout without opening any tensor files."""
    source = Path(snapshot).expanduser().resolve()
    label = f"{variable} ({model_name}): {source}"
    if source.parent.name == "snapshots" and source.parent.parent.name.startswith("models--"):
        if (source.parent.parent.name != "models--" + model_name.replace("/", "--")
                or source.name != ESMFOLD2_MODEL_REVISIONS[model_name]):
            raise ValueError(f"{label} is not the pinned Hugging Face snapshot")

    def metadata(filename):
        path = source / filename
        if not path.is_file():
            raise FileNotFoundError(f"{label} lacks {filename}")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"{label} has an invalid {filename}")
        return value

    config = metadata("config.json")
    msa_enabled = model_name == ESMFOLD2_DEFAULT_MODEL
    esmc = config.get("esmc_config")
    msa = config.get("msa_encoder")
    if (config.get("type") != "release" or config.get("model_type") != "esmfold2"
            or not isinstance(esmc, dict) or esmc.get("model_type") != "esmc"):
        raise ValueError(f"{label} requires a release checkpoint with bundled esmc_config")
    if (not isinstance(msa, dict) or msa.get("enabled") is not msa_enabled
            or config.get("disable_msa_features") is not (model_name == ESMFOLD2_FAST_MODEL)):
        raise ValueError(f"{label} has incompatible MSA settings (expected msa_encoder.enabled={msa_enabled})")
    weights = metadata("model.safetensors.index.json").get("weight_map")
    if (not isinstance(weights, dict) or not any(k.startswith("esmc.") for k in weights)
            or not any(k.startswith("folding_trunk.") for k in weights)
            or any(k.startswith("msa_encoder.") for k in weights) != msa_enabled):
        raise ValueError(f"{label} has an incompatible ESMC/trunk/MSA weight index")
    shards = set()
    for shard in weights.values():
        if not isinstance(shard, str):
            raise ValueError(f"{label} has an invalid shard name {shard!r}")
        shards.add(shard)
    for shard in sorted(shards):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"{label} has an invalid shard name {shard!r}")
        path = source / shard
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"{label} is missing indexed shard {shard} or the file is empty")
    return source


def _resolve_model_source(model_name: str) -> tuple[str, bool]:
    if model_name in ESMFOLD2_MODEL_REVISIONS:
        variable = ("GH_ESMFOLD2_1_FAST_MODEL_SNAPSHOT" if model_name == ESMFOLD2_FAST_MODEL
                    else "GH_ESMFOLD2_1_MODEL_SNAPSHOT")
        snapshot = os.environ.get(variable)
        if snapshot:
            return str(_native_snapshot(model_name, variable, snapshot)), True
    elif model_name == "biohub/ESMFold2":
        snapshot = os.environ.get("GH_ESMFOLD2_MODEL_SNAPSHOT")
        if snapshot:
            return snapshot, True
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
    requested_model = payload["model_name"]
    source, pinned_snapshot = _resolve_model_source(requested_model)
    identity = {
        "model_name": source,
        "requested_model_name": requested_model,
        "pinned_snapshot": pinned_snapshot,
        "device": payload.get("device"),
        "chunk_size": payload.get("chunk_size"),
        **({"kernel_backend": kernel_backend} if kernel_backend is not None else {}),
        "esm_repo_path": payload.get("esm_repo_path"),
    }
    if requested_model in ESMFOLD2_MODEL_REVISIONS:
        model_kwargs = {
            # Both 2.1 releases bundle ESMC. Never fetch or attach another one.
            "load_esmc": False, "esmc_precision": payload.get("esmc_precision", "bf16"),
            "local_files_only": bool(payload.get("local_files_only")) or pinned_snapshot,
        }
        if not pinned_snapshot:
            model_kwargs["revision"] = ESMFOLD2_MODEL_REVISIONS[requested_model]
        if payload.get("cache_dir"):
            model_kwargs["cache_dir"] = str(Path(payload["cache_dir"]).expanduser())
        ccd_path = os.environ.get("ESMCFOLD_CCD_PATH")
        if ccd_path:
            ccd = Path(ccd_path).expanduser().absolute()
            if not ccd.is_file() or ccd.stat().st_size == 0:
                raise FileNotFoundError(f"ESMCFOLD_CCD_PATH is missing or empty: {ccd}")
            ccd_path = str(ccd)
        return {
            **identity, "model_kwargs": model_kwargs, "ccd_path": ccd_path,
            "ccd_hub": None if ccd_path else {
                "repo_id": ESMFOLD2_CCD_REPO, "filename": "ccd.pkl", "revision": ESMFOLD2_CCD_REVISION,
            },
        }

    esmc_snapshot_path = _resolve_esmc_snapshot_path()
    ccd_cache_dir = _ccd_cache_dir(
        source, pinned_snapshot=pinned_snapshot,
        local_files_only=bool(payload.get("local_files_only")),
    )
    return {
        **identity, "model_kwargs": _model_load_kwargs(payload, pinned_snapshot=pinned_snapshot),
        "esmc_snapshot_path": str(esmc_snapshot_path) if esmc_snapshot_path is not None else None,
        "ccd_cache_dir": str(ccd_cache_dir) if ccd_cache_dir is not None else None,
        "transformers_repo_path": payload.get("transformers_repo_path"),
    }


def _fold_request(payload: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    _validate_scientific_knobs(payload)
    fold_kwargs = {"seed": payload.get("seed")}
    for key in (*_FOLD_COUNTS, *ESMFOLD2_FOLD_OVERRIDES):
        if payload.get(key) is not None:
            fold_kwargs[key] = payload[key]
    if identity["requested_model_name"] not in ESMFOLD2_MODEL_REVISIONS and payload.get("early_exit") is not None:
        fold_kwargs["early_exit"] = payload["early_exit"]
    return {
        "model_identity": identity,
        "output_dir": payload["output_dir"],
        "jobs": payload["jobs"],
        "fold_kwargs": fold_kwargs,
    }


def _resolve_native_fold_options(options: dict[str, Any], native_fold, *, native_21: bool) -> dict[str, Any]:
    """Match the installed public fold API while executing its stages separately."""
    defaults = _FOLD_COUNTS
    if native_21:
        defaults += ("lm_dropout", "msa_max_depth", "msa_column_mask_rate", "include_embeddings")
    missing = [key for key in defaults if options.get(key) is None]
    if not missing:
        return options
    parameters = inspect.signature(native_fold).parameters
    resolved = dict(options)
    for key in missing:
        parameter = parameters.get(key)
        default = parameter.default if parameter is not None else inspect.Parameter.empty
        minimum = 0 if native_21 and key == "num_loops" else 1
        if (default is inspect.Parameter.empty
                or (key in _FOLD_COUNTS and (type(default) is not int or default < minimum))):
            raise ValueError(f"Installed Biohub builder.fold() lacks the expected default for {key}")
        resolved[key] = default
    return resolved


def _validate_scientific_knobs(options: dict[str, Any]) -> None:
    from astrolabe.core.component_contracts import esmfold2_request_errors

    errors = esmfold2_request_errors(options, path="evaluator.esmfold2")
    if errors:
        raise ValueError("\n".join(errors))


def _validate_jobs(payload):
    model = payload["model_name"]
    if model not in ESMFOLD2_MODEL_REVISIONS:
        return
    for job in payload["jobs"]:
        _validate_scientific_knobs({"model_name": model, "seed": job.get("seed")})
        for chain in job["chains"]:
            if chain.get("paired_msa"):
                raise ValueError("ESMFold2 does not accept a separate paired MSA")
            a3m = chain.get("unpaired_msa")
            if not a3m:
                continue
            if model == ESMFOLD2_FAST_MODEL:
                raise ValueError(f"{model} is single-sequence only; remove the MSA or select the full model")
            # Biohub pairs any matching taxonomy keys, even in a nominally
            # unpaired file. Never reinterpret unpaired input as a paired MSA.
            for line in a3m.splitlines():
                if line.lstrip().startswith(">") and (key := re.search(r"key=(-?\d+)", line)) and int(key[1]) != -1:
                    raise ValueError("ESMFold2 unpaired_msa contains a native MSA pairing key")


def _sample_confidence(sample, output, index, count):
    def head(name):
        batch = output.get(name)
        if batch is None:
            return None
        if batch.shape[0] != count:
            raise ValueError(f"ESMFold2 {name} sample axis does not match the {count} decoded structures")
        return batch[index]

    pde = getattr(sample, "pde", None)
    return {
        "plddt": _to_python(sample.plddt),
        "plddt_mean": _mean_float(sample.plddt),
        "residue_plddt": _to_python(sample.complex.plddt),
        "complex_plddt": _mean_float(head("complex_plddt")),
        "ptm": _mean_float(sample.ptm),
        "iptm": _mean_float(sample.iptm),
        "pair_chains_iptm": _to_python(getattr(sample, "pair_chains_iptm", None)),
        "pae": _to_python(getattr(sample, "pae", None)),
        # The 3.5.1 decoder does not copy PDE into MolecularComplexResult.
        # Like its coordinates and PAE, output["pde"][i] belongs to sample i.
        "pde": _to_python(pde if pde is not None else head("pde")),
    }


def _core_sample_evidence(samples, prepared, representative_path: Path, *, native_21) -> dict[str, Any]:
    """Retain the coordinates and confidence from each native decoded sample."""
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
        row = {"native_id": f"diffusion:{index}"}
        if index != 0:
            sample_directory.mkdir(parents=True, exist_ok=True)
            structure_path = sample_directory / f"diffusion-{index}_model.cif"
            structure_path.write_text(sample.complex.to_mmcif(), encoding="utf-8")
            row.update(_sample_confidence(sample, prepared.output, index, len(samples)))
        elif not native_21:
            # Keep the historical representative row readable by old consumers.
            row["residue_plddt"] = _to_python(sample.complex.plddt)
            row["pair_chains_iptm"] = _to_python(getattr(sample, "pair_chains_iptm", None))
            pde = getattr(sample, "pde", None)
            if pde is None and prepared.output.get("pde") is not None:
                pde = prepared.output["pde"][index]
            row["pde"] = _to_python(pde)
        row["structure_path"] = str(structure_path)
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
    ESMFold2's native pair_chains_iptm, which uses a global d0.
    """
    import torch

    logits = output.get("pae_logits")
    if logits is None or logits.shape[0] < 1:
        raise ValueError("ESMFold2 chain pTM requires PAE logits")
    # Legacy chain scores describe the representative (first decoded sample).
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


def _protein_inputs(chains: list[dict[str, Any]], *, native_21: bool) -> list[Any]:
    from esm.models.esmfold2 import ProteinInput

    inputs = []
    for chain in chains:
        msa_text = chain.get("unpaired_msa")
        msa = None
        if msa_text:
            if native_21:
                from esm.models.esmfold2 import MSA

                msa = MSA.from_a3m(StringIO(msa_text))
                query = msa.query
            else:
                from Bio import SeqIO
                from esm.utils.msa import MSA
                from esm.utils.parsing import FastaEntry

                records = list(SeqIO.parse(StringIO(msa_text), "fasta"))
                query = str(records[0].seq) if records else None
                msa = MSA([FastaEntry(r.description, str(r.seq)) for r in records])
            if query != chain["sequence"]:
                raise ValueError("ESMFold2 MSA query does not match its chain sequence")
        mods = {}
        if chain.get("ccd_modifications"):
            if native_21:
                from esm.models.esmfold2 import Modification
                from esm.models.esmfold2.conformers import get_ligand_ccd_atoms_with_charges
            else:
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

    @property
    def native_21(self):
        return self.identity["requested_model_name"] in ESMFOLD2_MODEL_REVISIONS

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
        if self.native_21:
            result["model_identity"] = self.identity
            result["model_class"] = f"{type(self.model).__module__}.{type(self.model).__qualname__}"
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
        from astrolabe.runtime.model_execution import EvaluatorStages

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
        from astrolabe.runtime.model_execution import preserve_remote_cuda_state

        request, capture_logs = value
        if request.get("model_identity") != self.identity:
            raise ValueError("ESMFold2 request model settings do not match the loaded model owner")
        if len(request["jobs"]) != 1:
            raise ValueError("ESMFold2 stages require exactly one job per request")
        options = request["fold_kwargs"]
        _validate_scientific_knobs({**options, "model_name": self.identity["requested_model_name"]})
        supported = {"seed", *_FOLD_COUNTS, *ESMFOLD2_FOLD_OVERRIDES}
        if not self.native_21:
            supported.add("early_exit")
        unknown = options.keys() - supported
        if unknown:
            raise ValueError(f"Unsupported Biohub ESMFold2 fold options: {sorted(unknown)}")
        options = _resolve_native_fold_options(options, self.builder.fold, native_21=self.native_21)
        request = {**request, "fold_kwargs": options}
        job = request["jobs"][0]
        _validate_jobs({"model_name": self.identity["requested_model_name"], "jobs": [job]})
        prepared = _PreparedESMFold2(request, None, None, capture_logs)
        with prepared.logs():
            chains = _protein_inputs(job["chains"], native_21=self.native_21)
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
        from astrolabe.runtime.model_execution import preserve_remote_cuda_state

        options = dict(prepared.request["fold_kwargs"])
        seed = options.pop("seed", None)
        if self.native_21:
            from esm.models.esmfold2.processor import _lm_dropout_context

            # This fold argument changes the LM config only for this forward.
            # Passing it as a model kwarg would not implement builder.fold().
            dropout = _lm_dropout_context(self.model, options.pop("lm_dropout"))
        else:
            dropout = nullcontext()
        with prepared.logs(), torch.no_grad():
            with preserve_remote_cuda_state() if seed is not None else nullcontext():
                with (_seed_context(seed) if seed is not None else nullcontext()), dropout:
                    # One complete Biohub forward: ESMC, all recycles, diffusion,
                    # and prediction heads. No decoding, scoring, or D2H here.
                    prepared.output = self.model(**prepared.features, **options)
        return self._pending(prepared, keepalive=prepared)

    def _pending(self, value, *, keepalive):
        """Fence this request's work on the model stream at every boundary."""
        import torch
        from astrolabe.evaluators.inference_pipeline import Pending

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
            samples = decoded if isinstance(decoded, list) else [decoded]
            count = len(samples)
            expected = request["fold_kwargs"]["num_diffusion_samples"]
            if count != expected:
                raise ValueError(f"Biohub decoded {count} samples; expected {expected}")
            directory = Path(request["output_dir"]).expanduser().resolve()
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{job['name']}_model.cif"
            path.write_text(samples[0].complex.to_mmcif(), encoding="utf-8")
            result = {
                "name": job["name"], "structure_path": str(path),
                **_sample_confidence(samples[0], prepared.output if self.native_21 else {}, 0, count),
            }
            result["fold_counts"] = {key: request["fold_kwargs"][key] for key in _FOLD_COUNTS}
            if self.native_21:
                result["fold_kwargs"] = request["fold_kwargs"]
                result["decoded_samples"] = count
                result["representative"] = "diffusion:0"
                result["msa_encoder_enabled"] = self.model.msa_encoder is not None
                result["supplied_msa_chains"] = [c["id"] for c in job["chains"] if c.get("unpaired_msa")]
                result["prepared_msa_rows"] = int(prepared.features["msa"].shape[1])
            result["chain_ptm"] = _chain_ptm_from_logits(prepared.output, prepared.features)
            if job.get("include_sample_evidence") or (self.native_21 and count > 1):
                result["sample_evidence"] = _core_sample_evidence(
                    samples, prepared, path, native_21=self.native_21,
                )
        if prepared.capture_logs:
            result = {"result": result, "stdout": prepared.stdout.getvalue(),
                      "stderr": prepared.stderr.getvalue()}
        # Decode may launch device work unrelated to the exported CPU fields.
        # Retain native outputs and wait for that work before releasing capacity.
        return self._pending(result, keepalive=(prepared, decoded))


def _load_worker(identity, device):
    if identity["requested_model_name"] in ESMFOLD2_MODEL_REVISIONS:
        import esm

        if getattr(esm, "__version__", None) != "3.5.1":
            raise ImportError(f"{identity['requested_model_name']} requires esm v3.5.1, got {esm.__file__}")
        from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model

        ccd_cache = None
        if not identity["ccd_path"]:
            from huggingface_hub import hf_hub_download

            # The two checkpoints bundle ESMC, not CCD. The builder takes
            # a directory containing ccd.pkl (or reads ESMCFOLD_CCD_PATH).
            ccd_file = hf_hub_download(
                **identity["ccd_hub"],
                cache_dir=identity["model_kwargs"].get("cache_dir"),
                local_files_only=identity["model_kwargs"]["local_files_only"],
            )
            ccd_cache = Path(ccd_file).parent
        builder = ESMFold2InputBuilder(ccd_cache=ccd_cache)
        model = EsmFold2Model.from_pretrained(
            identity["model_name"], device=device, **identity["model_kwargs"],
        ).eval()
        model.set_kernel_backend(identity.get("kernel_backend"))
        model.set_chunk_size(identity["chunk_size"])
    else:
        # Historical model + explicit historical ESM/transformers runtime.
        from esm.models.esmfold2 import ESMFold2InputBuilder
        from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

        esmc = identity.get("esmc_snapshot_path")
        if identity["model_name"] in ("biohub/ESMFold2", "biohub/ESMFold2-Fast"):
            warnings.warn(
                "The legacy HF name alone does not pin the original checkpoint. "
                "For 2.0 reproduction use your recorded local model and ESMC snapshots.",
                RuntimeWarning,
            )
        model = _load_esmfold2_model(
            ESMFold2Model, identity["model_name"], identity["model_kwargs"],
            esmc_snapshot_path=Path(esmc) if esmc is not None else None,
        )
        if device != "cpu":
            model = model.to(device)
        if identity.get("kernel_backend") == "fused":
            model.set_kernel_backend("fused")
            model.set_chunk_size(identity["chunk_size"])
        elif identity.get("chunk_size") is not None and hasattr(model, "set_chunk_size"):
            model.set_chunk_size(identity["chunk_size"])
        ccd_cache = identity.get("ccd_cache_dir")
        builder = ESMFold2InputBuilder(ccd_cache=Path(ccd_cache) if ccd_cache is not None else None)
    return _ESMFold2Worker(
        model=model,
        builder=builder,
        identity=identity,
        device=device,
    )


def daemon_factory(settings: dict[str, Any]) -> _ESMFold2Worker:
    from astrolabe.runtime.provider_runtime import esmfold2_exact_variant, validate_staged_esmfold2_provider

    loaded = []
    identity = dict(settings["identity"])
    if (os.environ.get("ESMFOLD2_OPT", "").strip().lower() not in {"", "off"}
            or os.environ.get("ESMFOLD2_OPT_FORCE", "").strip() not in {"", "0"}):
        validate_staged_esmfold2_provider(identity["requested_model_name"], identity)
    request = settings.get("_provider_request") or {}
    uses_kit = request.get("provider") == "anthropic" and request.get("mode") != "off"
    if uses_kit:
        esmfold2_exact_variant(identity["requested_model_name"], request.get("mode"))
    if uses_kit and identity.get("device") == "cpu":
        raise ValueError("ESMFold2 exact requires a supported CUDA device, not an explicit CPU device")

    if identity["requested_model_name"] in ESMFOLD2_MODEL_REVISIONS:
        if identity["ccd_path"]:
            # v3.5.1 snapshots this file setting on conformers module import.
            os.environ["ESMCFOLD_CCD_PATH"] = identity["ccd_path"]
    else:
        _prepend_path(_path_with_optional_src(identity["transformers_repo_path"]))
    _prepend_path(_path_with_optional_src(identity["esm_repo_path"]))

    def loader(raw_settings):
        import torch

        device = identity.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        device_scope = torch.cuda.device(device) if uses_kit and str(device).startswith("cuda:") else nullcontext()
        with device_scope:
            worker = _load_worker(identity, device)
            if uses_kit:
                from esmfold2_opt import stack

                stack.apply_to(worker.model, worker.builder, trigger="astrolabe_staged_worker")
        loaded.append(worker)
        return worker.stages(), {
            "backend": "esmfold2", "device": worker.device,
            "residency": raw_settings.get("residency", "resident_model"), "weights_loaded": True,
        }

    # Arm the allocator policy before the shared load path restores CUDA RNG.
    kernel = DirectKernel(
        settings, loader,
        torch_device=str(identity.get("device") or "auto"), provider_owns_load=uses_kit,
        lifecycle={"backend": "esmfold2", "residency": settings.get("residency", "resident_model"),
                   "weights_loaded": True, "staging": "biohub_prepare_model_decode"},
    )
    worker = loaded[0]
    if uses_kit:
        object.__setattr__(worker, "provider_report", kernel.metadata["execution_provider"])
    object.__setattr__(worker, "_kernel", kernel)
    return worker


def _worker_run(payload: dict[str, Any]) -> dict[str, Any]:
    from astrolabe.runtime.model_daemon import DaemonSpec
    from astrolabe.runtime.provider_runtime import activate_child_provider, prepare_provider_spec

    _validate_jobs(payload)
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
        model_name: str = ESMFOLD2_DEFAULT_MODEL,
        cache_dir: str | None = None,
        device: str | None = None,
        esmc_precision: str = "bf16",
        num_loops: int | None = None,
        num_sampling_steps: int | None = None,
        num_diffusion_samples: int | None = None,
        seed: int | None = None,
        lm_dropout: float | None = None,
        lm_mask_pct: float | None = None,
        msa_max_depth: int | None = None,
        msa_column_mask_rate: float | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        max_inference_sigma: float | None = None,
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
        self.lm_mask_pct = lm_mask_pct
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
        self._cleanup_pending = False
        # Opt-in multi-slot execution; default one worker keeps the original
        # single resident daemon path.
        self._workers_per_gpu = resolve_workers_per_gpu(None)
        self._pool: GpuEvaluatorPool | None = None
        self._pool_lock = threading.Lock()
        self._pool_cleanup_errors: list[BaseException] = []
        self._failed_pool_workers: list[Any] = []

    def _clone(self) -> "ESMFold2Runner":
        clone = type(self)(
            python_bin=self.python_bin,
            esm_repo_path=self.esm_repo_path,
            transformers_repo_path=self.transformers_repo_path,
            model_name=self.model_name,
            cache_dir=self.cache_dir,
            device=self.device,
            esmc_precision=self.esmc_precision,
            num_loops=self.num_loops,
            num_sampling_steps=self.num_sampling_steps,
            num_diffusion_samples=self.num_diffusion_samples,
            seed=self.seed,
            lm_dropout=self.lm_dropout,
            lm_mask_pct=self.lm_mask_pct,
            msa_max_depth=self.msa_max_depth,
            msa_column_mask_rate=self.msa_column_mask_rate,
            noise_scale=self.noise_scale,
            step_scale=self.step_scale,
            max_inference_sigma=self.max_inference_sigma,
            early_exit=self.early_exit,
            chunk_size=self.chunk_size,
            kernel_backend=self.kernel_backend,
            local_files_only=self.local_files_only,
            timeout_seconds=self.timeout_seconds,
            execution_mode=self.execution_mode,
        )
        clone._workers_per_gpu = 1
        return clone

    def _get_pool(self) -> GpuEvaluatorPool:
        pool_lock = getattr(self, "_pool_lock", None)
        with pool_lock if pool_lock is not None else nullcontext():
            if getattr(self, "_cleanup_pending", False):
                raise RuntimeError("ESMFold2 daemon cleanup is unresolved")
            if getattr(self, "_pool", None) is None:
                self._pool = GpuEvaluatorPool(
                    worker_factory=lambda _index, _device: self._clone(),
                    workers_per_gpu=self._workers_per_gpu,
                    backend="esmfold2",
                    lazy_init=True,
                    invoke=lambda worker, request: worker.run(request[0], request[1]),
                    worker_closer=self._close_pool_worker,
                )
            return self._pool

    def _close_pool_worker(self, worker: Any) -> None:
        try:
            worker.shutdown()
        except BaseException as error:
            pool_lock = getattr(self, "_pool_lock", None)
            with pool_lock if pool_lock is not None else nullcontext():
                self._cleanup_pending = True
                errors = getattr(self, "_pool_cleanup_errors", None)
                if errors is None:
                    errors = []
                    self._pool_cleanup_errors = errors
                errors.append(error)
                failed_workers = getattr(self, "_failed_pool_workers", None)
                if failed_workers is None:
                    failed_workers = []
                    self._failed_pool_workers = failed_workers
                if all(existing is not worker for existing in failed_workers):
                    failed_workers.append(worker)
            raise

    def _shutdown_pool(self) -> tuple[list[BaseException], list[BaseException], bool]:
        pool_close_errors: list[BaseException] = []
        pool_worker_errors: list[BaseException] = []
        pool_lock = getattr(self, "_pool_lock", None)

        with pool_lock if pool_lock is not None else nullcontext():
            pool = getattr(self, "_pool", None)
            failed_workers = list(getattr(self, "_failed_pool_workers", None) or ())
            if hasattr(self, "_failed_pool_workers"):
                self._failed_pool_workers = []
            prior_errors = list(getattr(self, "_pool_cleanup_errors", None) or ())
            if hasattr(self, "_pool_cleanup_errors"):
                self._pool_cleanup_errors = []
            untracked_prior_errors = [] if failed_workers else prior_errors
            if pool is not None or failed_workers or untracked_prior_errors:
                self._cleanup_pending = True

        if pool is not None:
            try:
                pool.close(wait=True)
            except BaseException as error:
                pool_close_errors.append(error)
            else:
                with pool_lock if pool_lock is not None else nullcontext():
                    if getattr(self, "_pool", None) is pool:
                        self._pool = None
            with pool_lock if pool_lock is not None else nullcontext():
                new_worker_errors = list(getattr(self, "_pool_cleanup_errors", None) or ())
                if hasattr(self, "_pool_cleanup_errors"):
                    self._pool_cleanup_errors = []
            for error in new_worker_errors:
                if all(error is not existing for existing in pool_close_errors):
                    pool_worker_errors.append(error)

        if untracked_prior_errors:
            pool_worker_errors.extend(untracked_prior_errors)
            with pool_lock if pool_lock is not None else nullcontext():
                existing_errors = getattr(self, "_pool_cleanup_errors", None)
                if existing_errors is None:
                    self._pool_cleanup_errors = list(untracked_prior_errors)
                else:
                    existing_errors.extend(untracked_prior_errors)

        still_failed_workers: list[Any] = []
        for worker in failed_workers:
            try:
                worker.shutdown()
            except BaseException as error:
                still_failed_workers.append(worker)
                pool_worker_errors.append(error)
        if still_failed_workers:
            with pool_lock if pool_lock is not None else nullcontext():
                existing_failed = getattr(self, "_failed_pool_workers", None)
                if existing_failed is None:
                    existing_failed = []
                    self._failed_pool_workers = existing_failed
                for worker in still_failed_workers:
                    if all(item is not worker for item in existing_failed):
                        existing_failed.append(worker)

        with pool_lock if pool_lock is not None else nullcontext():
            pool_unresolved = (
                getattr(self, "_pool", None) is not None
                or bool(getattr(self, "_failed_pool_workers", None))
                or bool(getattr(self, "_pool_cleanup_errors", None))
            )
        return pool_close_errors, pool_worker_errors, pool_unresolved

    @classmethod
    def from_config(cls, config: Any) -> "ESMFold2Runner":
        from astrolabe.core.component_contracts import esmfold2_arguments, normalize_evaluator_options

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
            "lm_mask_pct": self.lm_mask_pct,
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
        from astrolabe.runtime.model_daemon import DaemonSpec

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

        from astrolabe.runtime.model_execution import NativeModelClient

        spec = self._daemon_spec(identity)
        self._daemon = NativeModelClient(
            spec.backend, spec.factory, spec.settings,
            python_bin=spec.python_bin, cwd=spec.cwd, env=spec.env,
            startup_timeout=max(300, self.timeout_seconds or 300),
            request_timeout=self.timeout_seconds,
            shutdown_timeout=30,
            max_pending=4,
            direct_payload=True,
            workers_per_gpu=1,
        )
        self._daemon_settings = identity
        return self._daemon

    def prepare_shared_model(self):
        if self.execution_mode != "daemon":
            return None
        payload = self._payload([], Path("."))
        _validate_scientific_knobs(payload)
        return self._ensure_daemon(_model_identity(payload))

    @property
    def pid(self) -> int | None:
        return self._daemon.pid if self._daemon is not None else None

    def shutdown(self) -> None:
        pool_close_errors, pool_worker_errors, pool_unresolved = self._shutdown_pool()
        daemon_errors: list[BaseException] = []
        daemon = getattr(self, "_daemon", None)
        if daemon is not None:
            self._cleanup_pending = True
            try:
                daemon.shutdown()
            except BaseException as error:
                daemon_errors.append(error)
            else:
                self._daemon = None
                self._daemon_settings = None
        else:
            if hasattr(self, "_daemon_settings"):
                self._daemon_settings = None
        self._cleanup_pending = (
            pool_unresolved
            or bool(daemon_errors)
            or getattr(self, "_daemon", None) is not None
        )
        all_errors = [*pool_close_errors, *pool_worker_errors, *daemon_errors]
        if all_errors:
            if len(all_errors) == 1 and not pool_worker_errors:
                raise all_errors[0]
            details = "; ".join(f"{type(error).__name__}: {error}" for error in all_errors)
            raise RuntimeError(f"ESMFold2 runner cleanup failed: {details}") from all_errors[0]

    def _run_daemon(
        self,
        payload: dict[str, Any],
        identity: dict[str, Any],
        output_json: Path,
        stdout_log: Path,
        stderr_log: Path,
    ) -> dict[str, Any]:
        request = _fold_request(payload, identity)
        if len(payload["jobs"]) == 1:
            job = payload["jobs"][0]
            request["state"] = job["name"]
            request["rng_seed"] = payload["seed"] if payload["seed"] is not None else job.get("seed")
        response = self._ensure_daemon(identity).request(request)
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
        if env.get("ASTROLABE_MODEL_PROVIDERS") or env.get("ESMFOLD2_OPT") or env.get("ESMFOLD2_OPT_FORCE"):
            from astrolabe.runtime.provider_runtime import validate_staged_esmfold2_provider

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
        if getattr(self, "_workers_per_gpu", 1) > 1:
            return self._get_pool().evaluate((jobs, output_dir))
        return self._run_single(jobs, output_dir)

    def _run_single(self, jobs: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
        # Every request owns its input, result, logs and structures.
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        work_dir = Path(mkdtemp(prefix="request-", dir=output_dir))
        payload = self._payload(jobs, work_dir)
        _validate_scientific_knobs(payload)
        _validate_jobs(payload)
        identity = _model_identity(payload)
        input_json = work_dir / "esmfold2_input.json"
        output_json = work_dir / "esmfold2_output.json"
        stdout_log = work_dir / "esmfold2.stdout.log"
        stderr_log = work_dir / "esmfold2.stderr.log"
        input_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

        if self.execution_mode == "subprocess":
            result = self._run_subprocess(
                payload,
                input_json=input_json,
                output_json=output_json,
                stdout_log=stdout_log,
                stderr_log=stderr_log,
            )
        else:
            result = self._run_daemon(
                payload, identity, output_json, stdout_log, stderr_log,
            )
        result["_astrolabe_request"] = {
            "work_dir": str(work_dir),
            "payload_identity": _request_payload_identity(payload),
            "model_identity": identity,
            "job_names": [job["name"] for job in jobs],
        }
        return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
