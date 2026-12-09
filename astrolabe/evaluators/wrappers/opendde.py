from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.folding_input import DnaChain, Ligand, ProteinChain, RnaChain
from astrolabe.evaluators.async_io import get_default_writer, wait_for_path
from astrolabe.evaluators.worker_pool import GpuEvaluatorPool, resolve_workers_per_gpu
from astrolabe.evaluators.x_masking import preserve_unknown_residue_sequence


_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_OPENDDE_REPO = _REPO_ROOT / "vendor" / "opendde"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def _bool_cli(value: Any) -> str:
    return "true" if _as_bool(value) else "false"


def _resolve_path(value: str | os.PathLike[str] | None) -> str | None:
    if value is None:
        return None
    text = os.fspath(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    return os.path.abspath(os.path.expandvars(os.path.expanduser(text)))


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _stage_text(path: Path, text: str, artifact_cache: Any | None) -> Path:
    """Stage read-only input text, reusing byte-identical files across steps."""
    if artifact_cache is None:
        _write_text_atomic(path, text)
        return path
    return artifact_cache.stage_text(path, text)


def _chain_id(chain: Any) -> str:
    return str(getattr(chain, "id", "")).strip()


def _chain_kind(chain: Any) -> str:
    if isinstance(chain, ProteinChain) or type(chain).__name__ == "ProteinChain":
        return "protein"
    if isinstance(chain, DnaChain) or type(chain).__name__ == "DnaChain":
        return "dna"
    if isinstance(chain, RnaChain) or type(chain).__name__ == "RnaChain":
        return "rna"
    if isinstance(chain, Ligand) or type(chain).__name__ == "Ligand":
        return "ligand"
    raise TypeError(f"Unsupported OpenDDE chain type: {type(chain).__name__}")


def _modifications(chain: Any, *, polymer: str) -> list[dict[str, object]]:
    raw = (
        getattr(chain, "ptms", None)
        if polymer == "protein"
        else getattr(chain, "modifications", None)
    )
    if callable(raw):
        raw = raw()
    out: list[dict[str, object]] = []
    for mod, site in raw or []:
        code = str(mod)
        if not code.startswith("CCD_"):
            code = f"CCD_{code}"
        if polymer == "protein":
            out.append({"ptmType": code, "ptmPosition": int(site)})
        else:
            out.append({"modificationType": code, "basePosition": int(site)})
    return out


def _msa_dir(*, oligo_name: str, entity_id: int) -> Path:
    return (
        Path(resolve_runtime_context().runtime_resources.out_dir)
        / "sequences"
        / "opendde_msa"
        / str(oligo_name)
        / str(entity_id)
    )


@dataclass(frozen=True)
class OpenDDEPreparedInput:
    json_path: Path
    output_dir: Path
    job_name: str
    chain_order: list[dict[str, Any]]
    protein_lengths: dict[str, int]


def opendde_json_from_folding_input(
    cplx_input: Any,
    oligo_name: str,
    *,
    job_name: str,
    include_msa_paths: bool = True,
    use_template: bool = False,
    artifact_cache: Any | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    """Convert GH's lightweight folding input to OpenDDE's inference JSON job."""

    job: dict[str, Any] = {
        "name": job_name,
        "modelSeeds": [
            int(s) for s in (getattr(cplx_input, "rng_seeds", None) or [101])
        ],
        "sequences": [],
    }
    chain_id_to_entities: dict[str, list[int]] = defaultdict(list)
    chain_order: list[dict[str, Any]] = []
    protein_lengths: dict[str, int] = {}

    def _single_entity_id(chain_id: str, *, purpose: str) -> int:
        entities = chain_id_to_entities.get(str(chain_id)) or []
        if len(entities) != 1:
            raise ValueError(
                f"OpenDDE {purpose} requires chain {chain_id!r} to map to exactly one entity, "
                f"got {len(entities)} entities {entities!r} in {oligo_name!r}."
            )
        return int(entities[0])

    for chain in getattr(cplx_input, "chains", ()) or ():
        kind = _chain_kind(chain)
        cid = _chain_id(chain)
        if not cid:
            raise ValueError(f"OpenDDE {kind} chain in {oligo_name!r} has an empty id.")
        entity_id = len(job["sequences"]) + 1
        chain_id_to_entities[cid].append(entity_id)
        chain_order.append({"id": cid, "kind": kind, "entity_id": entity_id})

        if kind == "protein":
            sequence = preserve_unknown_residue_sequence(
                str(getattr(chain, "sequence", "")), evaluator="opendde"
            )
            protein_lengths[cid] = len(sequence)
            payload: dict[str, Any] = {
                "sequence": sequence,
                "count": 1,
                "id": [cid],
            }
            mods = _modifications(chain, polymer="protein")
            if mods:
                payload["modifications"] = mods
            if include_msa_paths:
                unpaired = str(getattr(chain, "unpaired_msa", "") or "")
                paired = str(getattr(chain, "paired_msa", "") or "")
                if unpaired.strip():
                    msa_path = (
                        _msa_dir(oligo_name=oligo_name, entity_id=entity_id)
                        / "non_pairing.a3m"
                    )
                    _stage_text(msa_path, unpaired, artifact_cache)
                    payload["unpairedMsaPath"] = str(msa_path)
                if paired.strip():
                    msa_path = (
                        _msa_dir(oligo_name=oligo_name, entity_id=entity_id)
                        / "pairing.a3m"
                    )
                    _stage_text(msa_path, paired, artifact_cache)
                    payload["pairedMsaPath"] = str(msa_path)
            templates = getattr(chain, "templates", None)
            if templates and use_template:
                raise ValueError(
                    "OpenDDE evaluator does not accept inline AF3 Template objects; "
                    "provide OpenDDE templatesPath preprocessing artifacts instead."
                )
            job["sequences"].append({"proteinChain": payload})
            continue

        if kind == "dna":
            payload = {
                "sequence": str(getattr(chain, "sequence", "")),
                "count": 1,
                "id": [cid],
            }
            mods = _modifications(chain, polymer="dna")
            if mods:
                payload["modifications"] = mods
            job["sequences"].append({"dnaSequence": payload})
            continue

        if kind == "rna":
            payload = {
                "sequence": str(getattr(chain, "sequence", "")),
                "count": 1,
                "id": [cid],
            }
            mods = _modifications(chain, polymer="rna")
            if mods:
                payload["modifications"] = mods
            if include_msa_paths:
                unpaired = str(getattr(chain, "unpaired_msa", "") or "")
                if unpaired.strip():
                    msa_path = (
                        _msa_dir(oligo_name=oligo_name, entity_id=entity_id)
                        / "rna_unpaired.a3m"
                    )
                    _stage_text(msa_path, unpaired, artifact_cache)
                    payload["unpairedMsaPath"] = str(msa_path)
            job["sequences"].append({"rnaSequence": payload})
            continue

        if kind == "ligand":
            smiles = getattr(chain, "smiles", None)
            ccd_ids = getattr(chain, "ccd_ids", None)
            if smiles is not None:
                ligand_value = str(smiles)
            elif ccd_ids is not None:
                ids = [str(v).removeprefix("CCD_") for v in ccd_ids]
                if not ids:
                    raise ValueError("OpenDDE ligand ccd_ids is empty.")
                ligand_value = "CCD_" + "_".join(ids)
            else:
                raise ValueError(
                    "OpenDDE ligand chain must have either smiles or ccd_ids."
                )
            job["sequences"].append(
                {
                    "ligand": {
                        "ligand": ligand_value,
                        "count": 1,
                        "id": [cid],
                    }
                }
            )
            continue

    bonded = getattr(cplx_input, "bonded_atom_pairs", None) or []
    if bonded:
        covalent_bonds: list[dict[str, object]] = []
        for atom1, atom2 in bonded:
            c1, r1, a1 = atom1
            c2, r2, a2 = atom2
            covalent_bonds.append(
                {
                    "entity1": _single_entity_id(str(c1), purpose="covalent bond"),
                    "copy1": 1,
                    "position1": int(r1),
                    "atom1": str(a1),
                    "entity2": _single_entity_id(str(c2), purpose="covalent bond"),
                    "copy2": 1,
                    "position2": int(r2),
                    "atom2": str(a2),
                }
            )
        job["covalent_bonds"] = covalent_bonds

    return job, chain_order, protein_lengths


@dataclass
class OpenDDERunner:
    python_bin: str
    repo_path: Path = _DEFAULT_OPENDDE_REPO
    opendde_root_dir: Path | None = None
    model_name: str = "opendde_v1"
    load_checkpoint_path: str | None = None
    num_cycles: int = 10
    num_steps: int = 200
    num_samples: int = 5
    dtype: str = "fp32"
    use_msa: bool = False
    use_template: bool = False
    use_rna_msa: bool = False
    need_atom_confidence: bool = False
    triangle_multiplicative: str = "auto"
    triangle_attention: str = "auto"
    enable_cache: bool = True
    enable_fusion: bool = True
    enable_tf32: bool = True
    deterministic: bool = False
    use_tfg_guidance: bool = False
    kalign_binary_path: str | None = None
    hmmsearch_binary_path: str | None = None
    hmmbuild_binary_path: str | None = None
    seqres_database_path: str | None = None
    nhmmer_binary_path: str | None = None
    hmmalign_binary_path: str | None = None
    hmmbuild_rna_binary_path: str | None = None
    ntrna_database_path: str | None = None
    rfam_database_path: str | None = None
    rna_central_database_path: str | None = None
    nhmmer_n_cpu: int | None = None
    foldcp_mode: str = "single"
    foldcp_size_dp: int = 1
    foldcp_size_cp: int = 1
    foldcp_devices: str = ""
    foldcp_metrics_jsonl: str = ""
    timeout_seconds: float | None = None
    execution_mode: str = "daemon"
    _owned_daemon: Any = field(default=None, init=False, repr=False)
    _owned_settings: Any = field(default=None, init=False, repr=False)
    _daemon_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _workers_per_gpu: int = field(default=0, init=False, repr=False)
    _pool: Any = field(default=None, init=False, repr=False)
    _pool_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _pool_cleanup_errors: list[BaseException] = field(
        default_factory=list, init=False, repr=False
    )
    _failed_pool_workers: list[Any] = field(
        default_factory=list, init=False, repr=False
    )
    _cleanup_pending: bool = field(default=False, init=False, repr=False)
    _cleanup_running: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        # Opt-in single-GPU multi-slot execution (env only; default 1).
        self._workers_per_gpu = resolve_workers_per_gpu(None)

    def _clone(self) -> "OpenDDERunner":
        kwargs = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.init
        }
        clone = type(self)(**kwargs)
        clone._workers_per_gpu = 1
        return clone

    def _get_pool(self) -> GpuEvaluatorPool:
        pool_lock = getattr(self, "_pool_lock", None)
        with pool_lock if pool_lock is not None else nullcontext():
            if getattr(self, "_cleanup_pending", False):
                raise RuntimeError("OpenDDE daemon cleanup is unresolved")
            if getattr(self, "_pool", None) is None:
                self._pool = GpuEvaluatorPool(
                    worker_factory=lambda _index, _device: self._clone(),
                    workers_per_gpu=self._workers_per_gpu,
                    backend="opendde",
                    lazy_init=True,
                    invoke=lambda worker, request: worker.run_inference(
                        input_json=request[0], out_dir=request[1],
                    ),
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
    def from_config(cls, conf: Any) -> "OpenDDERunner":
        from astrolabe.core.component_contracts import opendde_python_path

        def get(name: str, default: Any = None) -> Any:
            if conf is None:
                return default
            if isinstance(conf, Mapping):
                return conf.get(name, default)
            return getattr(conf, name, default)

        python_bin = opendde_python_path(get("python_bin")) or sys.executable
        repo_path = Path(_resolve_path(get("repo_path", _DEFAULT_OPENDDE_REPO)) or _DEFAULT_OPENDDE_REPO)
        opendde_root = _resolve_path(get("opendde_root_dir"))
        return cls(
            python_bin=python_bin,
            repo_path=repo_path,
            opendde_root_dir=Path(opendde_root) if opendde_root else None,
            model_name=str(get("model_name", "opendde_v1")),
            load_checkpoint_path=_resolve_path(get("load_checkpoint_path")),
            num_cycles=int(get("num_cycles", get("cycle", 10))),
            num_steps=int(get("num_steps", get("step", 200))),
            num_samples=int(get("num_samples", get("sample", 5))),
            dtype=str(get("dtype", "fp32")),
            use_msa=_as_bool(get("use_msa", False)),
            use_template=_as_bool(get("use_template", False)),
            use_rna_msa=_as_bool(get("use_rna_msa", False)),
            need_atom_confidence=_as_bool(get("need_atom_confidence", False)),
            triangle_multiplicative=str(get("triangle_multiplicative", get("trimul_kernel", "auto"))),
            triangle_attention=str(get("triangle_attention", get("triatt_kernel", "auto"))),
            enable_cache=_as_bool(get("enable_cache", True)),
            enable_fusion=_as_bool(get("enable_fusion", True)),
            enable_tf32=_as_bool(get("enable_tf32", True)),
            deterministic=_as_bool(get("deterministic", False)),
            use_tfg_guidance=_as_bool(get("use_tfg_guidance", False)),
            kalign_binary_path=_resolve_path(get("kalign_binary_path")),
            hmmsearch_binary_path=_resolve_path(get("hmmsearch_binary_path")),
            hmmbuild_binary_path=_resolve_path(get("hmmbuild_binary_path")),
            seqres_database_path=_resolve_path(get("seqres_database_path")),
            nhmmer_binary_path=_resolve_path(get("nhmmer_binary_path")),
            hmmalign_binary_path=_resolve_path(get("hmmalign_binary_path")),
            hmmbuild_rna_binary_path=_resolve_path(get("hmmbuild_rna_binary_path")),
            ntrna_database_path=_resolve_path(get("ntrna_database_path")),
            rfam_database_path=_resolve_path(get("rfam_database_path")),
            rna_central_database_path=_resolve_path(get("rna_central_database_path")),
            nhmmer_n_cpu=int(get("nhmmer_n_cpu")) if get("nhmmer_n_cpu") is not None else None,
            foldcp_mode=str(get("foldcp_mode", "single")),
            foldcp_size_dp=int(get("foldcp_size_dp", 1)),
            foldcp_size_cp=int(get("foldcp_size_cp", 1)),
            foldcp_devices=str(get("foldcp_devices", "") or ""),
            foldcp_metrics_jsonl=str(get("foldcp_metrics_jsonl", "") or ""),
            timeout_seconds=float(get("timeout_seconds")) if get("timeout_seconds") is not None else None,
            execution_mode=str(get("execution_mode", "daemon")).strip().lower(),
        )

    def _env(self, *, served: bool = False) -> dict[str, str]:
        env = {}
        repo_str = str(_REPO_ROOT) if served else os.pathsep.join((str(self.repo_path), str(_REPO_ROOT)))
        existing = os.environ.get("PYTHONPATH")
        env["PYTHONPATH"] = repo_str if not existing else f"{repo_str}{os.pathsep}{existing}"
        if self.opendde_root_dir is not None:
            env["OPENDDE_ROOT_DIR"] = str(self.opendde_root_dir)
        if served and self.model_name == "opendde_v2":
            env["OPENDDE_KERNEL"] = "0"
        return env

    def _command(self, *, input_json: Path, out_dir: Path) -> list[str]:
        cmd = [
            self.python_bin,
            "-m",
            "astrolabe.evaluators.wrappers.opendde_daemon",
            "pred",
            "-i",
            str(input_json),
            "-o",
            str(out_dir),
            "-n", self.model_name,
            "--cycle", str(self.num_cycles),
            "--step", str(self.num_steps),
            "--sample", str(self.num_samples),
            "--dtype", self.dtype,
            "--use_msa", _bool_cli(self.use_msa),
            "--use_template", _bool_cli(self.use_template),
            "--use_rna_msa", _bool_cli(self.use_rna_msa),
            "--need_atom_confidence", _bool_cli(self.need_atom_confidence),
            "--trimul_kernel", self.triangle_multiplicative,
            "--triatt_kernel", self.triangle_attention,
            "--enable_cache", _bool_cli(self.enable_cache),
            "--enable_fusion", _bool_cli(self.enable_fusion),
            "--enable_tf32", _bool_cli(self.enable_tf32),
            "--deterministic", _bool_cli(self.deterministic),
            "--use_tfg_guidance", _bool_cli(self.use_tfg_guidance),
            "--foldcp_mode", self.foldcp_mode,
            "--foldcp_size_dp", str(self.foldcp_size_dp),
            "--foldcp_size_cp", str(self.foldcp_size_cp),
        ]
        optional = {
            "--load_checkpoint_path": self.load_checkpoint_path,
            "--kalign_binary_path": self.kalign_binary_path,
            "--hmmsearch_binary_path": self.hmmsearch_binary_path,
            "--hmmbuild_binary_path": self.hmmbuild_binary_path,
            "--seqres_database_path": self.seqres_database_path,
            "--nhmmer_binary_path": self.nhmmer_binary_path,
            "--hmmalign_binary_path": self.hmmalign_binary_path,
            "--hmmbuild_rna_binary_path": self.hmmbuild_rna_binary_path,
            "--ntrna_database_path": self.ntrna_database_path,
            "--rfam_database_path": self.rfam_database_path,
            "--rna_central_database_path": self.rna_central_database_path,
            "--nhmmer_n_cpu": self.nhmmer_n_cpu,
            "--foldcp_devices": self.foldcp_devices or None,
            "--foldcp_metrics_jsonl": self.foldcp_metrics_jsonl or None,
        }
        for flag, value in optional.items():
            if value is not None and str(value).strip():
                cmd.extend([flag, str(value)])
        return cmd

    def run_inference(self, *, input_json: Path, out_dir: Path) -> Path:
        if self._workers_per_gpu > 1:
            return self._get_pool().evaluate((input_json, out_dir))
        return self._run_inference_single(input_json=input_json, out_dir=out_dir)

    def _run_inference_single(self, *, input_json: Path, out_dir: Path) -> Path:
        served = self._uses_served_runner()
        if not served and not self.repo_path.exists():
            raise FileNotFoundError(
                f"Vendored OpenDDE repo not found: {self.repo_path}. Initialize vendor/opendde."
            )
        if self.execution_mode not in {"daemon", "subprocess"}:
            raise ValueError(
                "OpenDDE execution_mode must be 'daemon' or 'subprocess', "
                f"got {self.execution_mode!r}."
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dir = Path(tempfile.mkdtemp(prefix="request-", dir=out_dir))
        if self.execution_mode == "subprocess":
            self._run_subprocess(input_json=input_json, out_dir=out_dir)
            return out_dir
        try:
            self._request_daemon(input_json=input_json, out_dir=out_dir)
        except Exception as exc:
            (out_dir / "opendde.stderr.log").write_text(
                f"{type(exc).__name__}: {exc}\n",
                encoding="utf-8",
            )
            raise
        (out_dir / "opendde.stdout.log").write_text(
            "resident worker request completed\n",
            encoding="utf-8",
        )
        (out_dir / "opendde.stderr.log").write_text("", encoding="utf-8")
        return out_dir

    def _uses_served_runner(self) -> bool:
        from astrolabe.runtime.provider_runtime import validate_evaluator_provider

        return bool(validate_evaluator_provider(
            "opendde", {
                **self._daemon_settings(),
                "execution_mode": self.execution_mode,
                "foldcp_metrics_jsonl": self.foldcp_metrics_jsonl,
            },
        ))

    def _run_subprocess(self, *, input_json: Path, out_dir: Path) -> None:
        if os.environ.get("ASTROLABE_RESOURCE_SOCKET") and (
            self.foldcp_size_cp > 1 or self.foldcp_size_dp > 1 or self.foldcp_devices
        ):
            raise ValueError("OpenDDE FoldCP device routing requires explicit multi-device admission")
        return self._run_subprocess_native(input_json=input_json, out_dir=out_dir)

    def _run_subprocess_native(self, *, input_json: Path, out_dir: Path) -> None:
        cmd = self._command(input_json=input_json, out_dir=out_dir)
        result = subprocess.run(
            cmd,
            cwd=str(self.repo_path),
            env={**os.environ, **self._env()},
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
        )
        (out_dir / "opendde.stdout.log").write_text(result.stdout or "", encoding="utf-8")
        (out_dir / "opendde.stderr.log").write_text(result.stderr or "", encoding="utf-8")
        if result.returncode != 0:
            tail = "\n".join((result.stderr or result.stdout or "").splitlines()[-20:])
            raise RuntimeError(
                f"OpenDDE subprocess failed with exit code {result.returncode}. "
                f"See {out_dir / 'opendde.stderr.log'}.\n{tail}"
            )

    def _daemon_settings(self) -> dict[str, object]:
        return {
            "repo_path": str(self.repo_path),
            "opendde_root_dir": (
                str(self.opendde_root_dir) if self.opendde_root_dir is not None else None
            ),
            "model_name": self.model_name,
            "load_checkpoint_path": self.load_checkpoint_path,
            "num_cycles": self.num_cycles,
            "num_steps": self.num_steps,
            "num_samples": self.num_samples,
            "dtype": self.dtype,
            "use_msa": self.use_msa,
            "use_template": self.use_template,
            "use_rna_msa": self.use_rna_msa,
            "need_atom_confidence": self.need_atom_confidence,
            "triangle_multiplicative": self.triangle_multiplicative,
            "triangle_attention": self.triangle_attention,
            "enable_cache": self.enable_cache,
            "enable_fusion": self.enable_fusion,
            "enable_tf32": self.enable_tf32,
            "deterministic": self.deterministic,
            "use_tfg_guidance": self.use_tfg_guidance,
            "kalign_binary_path": self.kalign_binary_path,
            "hmmsearch_binary_path": self.hmmsearch_binary_path,
            "hmmbuild_binary_path": self.hmmbuild_binary_path,
            "seqres_database_path": self.seqres_database_path,
            "nhmmer_binary_path": self.nhmmer_binary_path,
            "hmmalign_binary_path": self.hmmalign_binary_path,
            "hmmbuild_rna_binary_path": self.hmmbuild_rna_binary_path,
            "ntrna_database_path": self.ntrna_database_path,
            "rfam_database_path": self.rfam_database_path,
            "rna_central_database_path": self.rna_central_database_path,
            "nhmmer_n_cpu": self.nhmmer_n_cpu,
            "foldcp_mode": self.foldcp_mode,
            "foldcp_size_dp": self.foldcp_size_dp,
            "foldcp_size_cp": self.foldcp_size_cp,
            "foldcp_devices": self.foldcp_devices,
        }

    def prepare_shared_model(self):
        served = self._uses_served_runner()
        if self.execution_mode != "daemon":
            return None
        from astrolabe.runtime.model_execution import NativeModelClient

        with self._daemon_lock:
            if getattr(self, "_cleanup_pending", False):
                raise RuntimeError("OpenDDE daemon cleanup is unresolved")
            settings = self._daemon_settings()
            factory = "astrolabe.evaluators.wrappers.opendde_daemon:create_handler"
            if served:
                settings.pop("repo_path")
                settings["foldcp_metrics_jsonl"] = (
                    str(Path(self.foldcp_metrics_jsonl).resolve()) if self.foldcp_metrics_jsonl else ""
                )
                factory = "astrolabe.evaluators.wrappers.opendde_daemon:create_served_handler"
            if self._owned_daemon is not None and settings != self._owned_settings:
                raise ValueError("OpenDDE configuration changed after model initialization")
            if self._owned_daemon is None:
                self._owned_daemon = NativeModelClient(
                    backend="opendde",
                    factory=factory,
                    settings=settings,
                    python_bin=self.python_bin,
                    cwd=str(_REPO_ROOT if served else self.repo_path),
                    env=self._env(served=served),
                    startup_timeout=300,
                    request_timeout=self.timeout_seconds,
                    shutdown_timeout=30,
                    max_pending=4,
                    direct_payload=not served,
                    poolable=not served,
                    explicit_seed_only=served,
                    workers_per_gpu=1,
                )
                self._owned_settings = settings
            return self._owned_daemon

    def _request_daemon(self, *, input_json: Path, out_dir: Path) -> None:
        daemon = self.prepare_shared_model()
        daemon.request(
            {
                "input_json": str(input_json.resolve()),
                "out_dir": str(out_dir.resolve()),
                "foldcp_metrics_jsonl": self.foldcp_metrics_jsonl,
            }
        )

    def shutdown(self) -> None:
        pool_close_errors, pool_worker_errors, pool_unresolved = self._shutdown_pool()
        daemon_errors: list[BaseException] = []
        in_progress_error: RuntimeError | None = None
        daemon_lock = getattr(self, "_daemon_lock", None)
        daemon = None
        acquired_cleanup = False
        with daemon_lock if daemon_lock is not None else nullcontext():
            daemon = getattr(self, "_owned_daemon", None)
            if daemon is not None:
                if getattr(self, "_cleanup_running", False):
                    in_progress_error = RuntimeError(
                        "OpenDDE daemon cleanup is already in progress"
                    )
                else:
                    self._cleanup_pending = self._cleanup_running = True
                    acquired_cleanup = True
        if acquired_cleanup and daemon is not None:
            try:
                daemon.shutdown()
            except BaseException as error:
                daemon_errors.append(error)
            else:
                with daemon_lock if daemon_lock is not None else nullcontext():
                    self._owned_daemon = None
                    self._owned_settings = None
            finally:
                with daemon_lock if daemon_lock is not None else nullcontext():
                    self._cleanup_running = False
        with daemon_lock if daemon_lock is not None else nullcontext():
            if in_progress_error is None:
                self._cleanup_pending = (
                    pool_unresolved
                    or bool(daemon_errors)
                    or getattr(self, "_owned_daemon", None) is not None
                )
            elif pool_unresolved:
                self._cleanup_pending = True
        all_errors = [
            *pool_close_errors,
            *pool_worker_errors,
            *daemon_errors,
            *([in_progress_error] if in_progress_error is not None else ()),
        ]
        if all_errors:
            if len(all_errors) == 1 and not pool_worker_errors:
                raise all_errors[0]
            details = "; ".join(f"{type(error).__name__}: {error}" for error in all_errors)
            raise RuntimeError(f"OpenDDE runner cleanup failed: {details}") from all_errors[0]


def write_opendde_input(
    cplx_input: Any,
    *,
    oligo_name: str,
    job_name: str,
    input_dir: Path,
    output_dir: Path,
    include_msa_paths: bool = True,
    use_template: bool = False,
    artifact_cache: Any | None = None,
) -> OpenDDEPreparedInput:
    job, chain_order, protein_lengths = opendde_json_from_folding_input(
        cplx_input,
        oligo_name,
        job_name=job_name,
        include_msa_paths=include_msa_paths,
        use_template=use_template,
        artifact_cache=artifact_cache,
    )
    input_dir.mkdir(parents=True, exist_ok=True)
    json_path = input_dir / f"{job_name}.json"
    _stage_text(json_path, json.dumps([job], indent=2), artifact_cache)
    return OpenDDEPreparedInput(
        json_path=json_path,
        output_dir=output_dir,
        job_name=job_name,
        chain_order=chain_order,
        protein_lengths=protein_lengths,
    )


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"OpenDDE summary JSON must be an object: {path}")
    return data


def _as_float(value: Any, *, field: str) -> float:
    if value is None:
        raise ValueError(f"OpenDDE summary field {field!r} is missing.")
    arr = np.asarray(value, dtype=float)
    if arr.size != 1:
        raise ValueError(f"OpenDDE summary field {field!r} expected scalar, got shape {arr.shape}.")
    return float(arr.reshape(-1)[0])


def _as_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


def collect_opendde_outputs(
    prepared: OpenDDEPreparedInput, *, structures_dir: Path, core: bool = False,
) -> dict[str, Any]:
    summary_paths = sorted(
        prepared.output_dir.glob(f"{prepared.job_name}/seed_*/predictions/{prepared.job_name}_summary_confidence_sample_*.json"),
        key=lambda p: (p.parent.parent.name, p.name),
    )
    if not summary_paths:
        err_paths = sorted((prepared.output_dir / "ERR").glob("*.txt"))
        err_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in err_paths)
        raise FileNotFoundError(
            f"OpenDDE produced no summary confidence files for {prepared.job_name} under {prepared.output_dir}."
            + (f"\n{err_text}" if err_text else "")
        )

    summaries = [_read_json(path) for path in summary_paths]
    structure_paths = [
        path.with_name(path.name.replace("_summary_confidence", "")).with_suffix(".cif")
        for path in summary_paths
    ]
    missing_structures = [str(path) for path in structure_paths if not path.exists()]
    if missing_structures and (not core or not structure_paths[0].is_file()):
        raise FileNotFoundError(
            f"OpenDDE summary exists but structure CIF is missing for {prepared.job_name}: {missing_structures}"
        )

    structures_dir.mkdir(parents=True, exist_ok=True)
    best_structure = structures_dir / f"{prepared.job_name}_model.cif"
    get_default_writer().copy_file(structure_paths[0], best_structure)
    wait_for_path(best_structure)

    plddt = [_as_float(s.get("plddt"), field="plddt") for s in summaries]
    ptm = [_as_float(s.get("ptm"), field="ptm") for s in summaries if s.get("ptm") is not None]
    iptm = [_as_float(s.get("iptm"), field="iptm") for s in summaries if s.get("iptm") is not None]
    gpde = [_as_float(s.get("gpde"), field="gpde") for s in summaries if s.get("gpde") is not None]

    per_proto_scores: dict[str, list[np.ndarray]] = defaultdict(list)
    chain_pair_scores: dict[str, list[np.ndarray]] = {}
    matrix_fields = (
        "chain_pair_iptm",
        "chain_pair_iptm_global",
        "chain_pair_plddt",
        "chain_pair_gpde",
    )
    for field in matrix_fields:
        values = [s.get(field) for s in summaries if s.get(field) is not None]
        if values:
            chain_pair_scores[field] = [_as_array(v) for v in values]

    for summary in summaries:
        chain_plddt = summary.get("chain_plddt")
        if chain_plddt is None:
            continue
        chain_values = list(np.asarray(chain_plddt, dtype=float).reshape(-1))
        for idx, chain_info in enumerate(prepared.chain_order):
            if chain_info["kind"] != "protein":
                continue
            if idx >= len(chain_values):
                raise ValueError(
                    f"OpenDDE chain_plddt has {len(chain_values)} entries but chain index {idx} "
                    f"is needed for {prepared.job_name}."
                )
            cid = str(chain_info["id"])
            length = int(prepared.protein_lengths[cid])
            per_proto_scores[cid].append(np.full(length, chain_values[idx], dtype=float))

    result = {
        "plddt": plddt,
        "ptm": ptm or None,
        "iptm": iptm or None,
        "pde": gpde or None,
        "per_proto_scores": dict(per_proto_scores) or None,
        "chain_pair_scores": chain_pair_scores or None,
        "complex_path": best_structure,
    }

    if core:
        from astrolabe.evaluators.contract import Axis, Metric
        from astrolabe.evaluators.opendde_samples import (
            opendde_sample_metrics,
            opendde_sample_metrics_batch,
        )

        # Parse each native sample's full data once, then compute the expensive
        # atom/token metric translation concurrently across independent samples.
        parsed_full = {}
        for path in structure_paths:
            sample_label = path.stem.removeprefix(f"{prepared.job_name}_sample_")
            full_path = path.with_name(f"{prepared.job_name}_full_data_sample_{sample_label}.json")
            if path.is_file() and full_path.is_file():
                parsed_full[str(path)] = _read_json(full_path)
        eligible = [(path, parsed_full[str(path)]) for path in structure_paths if str(path) in parsed_full]
        batched: dict[str, tuple] = {}
        if eligible:
            try:
                for (path, _), computed in zip(
                    eligible,
                    opendde_sample_metrics_batch(eligible, prepared.chain_order),
                    strict=True,
                ):
                    batched[str(path)] = computed
            except (OSError, KeyError, ValueError):
                # Preserve the per-sample warning/fallback below on batch failure.
                batched = {}

        # Native filenames, not independently filtered score arrays, associate
        # a summary with its particular seed/sample CIF.
        native_samples = []
        for summary, path in zip(summaries, structure_paths, strict=True):
            seed_label = path.parent.parent.name.removeprefix("seed_")
            sample_label = path.stem.removeprefix(f"{prepared.job_name}_sample_")
            if not seed_label.isdecimal() or not sample_label.isdecimal():
                raise ValueError(f"Invalid OpenDDE native seed/sample identity: {path}")
            chain_axis = Axis("chain")
            sample_metrics = ()
            full_path = path.with_name(f"{prepared.job_name}_full_data_sample_{sample_label}.json")
            if path.is_file() and full_path.is_file():
                full = parsed_full.get(str(path)) or _read_json(full_path)
                if str(path) in batched:
                    sample_metrics, chain_axis = batched[str(path)]
                else:
                    try:
                        sample_metrics, chain_axis = opendde_sample_metrics(path, full, prepared.chain_order)
                    except (OSError, KeyError, ValueError) as error:
                        logging.getLogger(__name__).warning("OpenDDE %s sample axes unavailable: %s", path, error)
                        atom_axis, token_axis = Axis("atom"), Axis("token")
                        sample_metrics = tuple(
                            Metric(field, _as_array(full[field]), unit, axes)
                            for field, unit, axes in (
                                ("atom_plddt", "fraction", (atom_axis,)),
                                ("token_pair_pae", "angstrom", (token_axis, token_axis)),
                                ("token_pair_pde", "angstrom", (token_axis, token_axis)),
                            )
                            if full.get(field) is not None
                        )
            metrics = [
                Metric(field, _as_float(summary[field], field=field), unit)
                for field, unit in (("plddt", "percent"), ("ptm", "fraction"),
                                    ("iptm", "fraction"), ("gpde", "angstrom"),
                                    ("ranking_score", "native"))
                if summary.get(field) is not None
            ]
            for field in matrix_fields:
                if summary.get(field) is not None:
                    unit = "angstrom" if field == "chain_pair_gpde" else "fraction"
                    metrics.append(Metric(field, _as_array(summary[field]), unit, (chain_axis, chain_axis)))
            for field in ("chain_plddt", "chain_ptm", "chain_iptm", "chain_gpde"):
                if summary.get(field) is not None:
                    metrics.append(Metric(field, _as_array(summary[field]).reshape(-1),
                                          "angstrom" if field == "chain_gpde" else "fraction", (chain_axis,)))
            metrics.extend(sample_metrics)
            native_samples.append((int(seed_label), f"sample_{sample_label}",
                                   path if path.is_file() else None, tuple(metrics)))
        result["native_samples"] = tuple(native_samples)
    return result
