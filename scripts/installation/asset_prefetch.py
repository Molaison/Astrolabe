#!/usr/bin/env python3
"""Prefetch selected runtime assets into persistent host caches."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Callable, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from astrolabe.utils.asset_download import download_url, sha256_file, validate_file
from astrolabe.config.software_catalog import ESMFOLD2_CCD_REPO, ESMFOLD2_CCD_REVISION
from installation.software_catalog import SOFTWARE, resolve_software


CHAI_COMPONENTS = {
    "feature_embedding.pt": (4_000_000, "58600fb282827ee105b4bf33845c2eb2dce2a7d2ba7582951f76c9290c66c019"),
    "trunk.pt": (500_000_000, "b7a08e104455f76491088a5eeaea9bb95a08168c48969b0b892971346e51ccbc"),
    "diffusion_module.pt": (400_000_000, "bd77cf4095ad6b8a4eae7e390d01d24be1ebd819922ca3f28e8744f9945c9cad"),
    "confidence_head.pt": (40_000_000, "82a4ac9f934fdd0e73870150f508cecbe010c1383234bdadcaa70d57323deb6b"),
    "token_embedder.pt": (5_000_000, "60cada19fd9c77d8298131a00368d162b6bc7d3c836dd36c715db04d21f7bbde"),
    "bond_loss_input_proj.pt": (1_000, "98f3b2e415d11e460a684cdbfc213ca80447308022b1953cc5326ad468948851"),
}
CHAI_CONFORMERS_SHA256 = "f2161256b565bbd84198da8b3e3d3978ae2f179f778d0995cd135c4c0c57c41f"
CHAI_ESM_SHA256 = "074673b97e1c1ff9c3cf949294749dd446ad1c83cee50a466b4841bb4d89c27a"
ESM2_MODEL_NAME = "esm2_t33_650M_UR50D"
ESMIF_MODEL_NAME = "esm_if1_gvp4_t16_142M_UR50"
ESMFOLD_MODEL_NAME = "esmfold_3B_v1"
ESMFOLD_ESM_MODEL_NAME = "esm2_t36_3B_UR50D"
FAIR_ESM_CHECKPOINTS = {
    ESM2_MODEL_NAME: (
        2_604_537_549,
        "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c",
    ),
    f"{ESM2_MODEL_NAME}-contact-regression": (
        3_687,
        "8ffe6edbd4173dc8d45c2cd5cb27d43aad77ec26b4c768200c58ae1f96693575",
    ),
    ESMIF_MODEL_NAME: (
        1_700_450_121,
        "be4ba36edec22a9bfaa4946ff6b2815f1f19d8a3d7e0eada8b796d5a0eae9fd4",
    ),
    ESMFOLD_MODEL_NAME: (
        2_771_653_574,
        "e9a52579027e77d2d2e0a18218e755821f395730e86624cab9413dc117f5ca62",
    ),
    ESMFOLD_ESM_MODEL_NAME: (
        5_678_116_398,
        "7de8b4082ba15891959ab368b77ce3886697af1efb16d3c9e9e7b0c5d3f07500",
    ),
    f"{ESMFOLD_ESM_MODEL_NAME}-contact-regression": (
        6_759,
        "4da500eab246481dc9c8c95bc7b1d02f2803d761c380b0e95186d4a07d0fc84e",
    ),
}
BOLTZ_REVISION = str(SOFTWARE["boltz"].revision)
BOLTZ_SHA256 = {
    "ccd.pkl": "2d3b2f03a3c5665944adba51e33263511e51b21c9cd05d902f9c4b7c1e58d2f4",
    "boltz1_conf.ckpt": "fea245d912c570ec117b2277c2719f312a6fc109c07b6f6ef741690ee775c2f5",
}
HF_REPOS = {
    "dplm": ("airkingbd/dplm_150m", str(SOFTWARE["dplm"].revision)),
    "esmfold2": ("biohub/ESMFold2.1", str(SOFTWARE["esmfold2"].revision)),
}
ESM3_REPO = "EvolutionaryScale/esm3-sm-open-v1"
ESM3_REVISION = str(SOFTWARE["esm3"].revision)
HF_SNAPSHOT_REPOS = {
    **HF_REPOS,
    "esm3": (ESM3_REPO, ESM3_REVISION),
    "esmfold2-ccd": (ESMFOLD2_CCD_REPO, ESMFOLD2_CCD_REVISION),
}
HF_SNAPSHOT_REQUIRED_FILES = {
    "dplm": (
        "config.json",
        "pytorch_model.bin",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.txt",
    ),
    "esmfold2": (
        "config.json",
        "model.safetensors.index.json",
        *(f"model-{index:05d}-of-00006.safetensors" for index in range(1, 7)),
    ),
    "esmfold2-ccd": ("ccd.pkl",),
    "esm3": (
        "data/hyperplanes_8bit_58641.npz",
        "data/uniref90_and_mgnify90_residue_annotations_gt_1k_proteins.csv",
        "data/weights/esm3_function_decoder_v0.pth",
        "data/weights/esm3_sm_open_v1.pth",
        "data/weights/esm3_structure_decoder_v0.pth",
        "data/weights/esm3_structure_encoder_v0.pth",
    ),
}
HF_SNAPSHOT_FILE_SPECS = {
    "dplm": {
        "config.json": (792, "36480be9ea79156026ce374ceb9573e0edde62dfccd22d32b107e4de0fd7f03c"),
        "pytorch_model.bin": (595_359_662, "ea4eaa99536b60ed76f945f71a1a5e604f08447ec3def5104a93ca6001a59961"),
        "special_tokens_map.json": (125, "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1"),
        "tokenizer_config.json": (1_126, "7d849f80e0f87303b55f370737e3475390c61ae55f4326db1de310711bd6c7e6"),
        "vocab.txt": (93, "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03"),
    },
    "esmfold2-ccd": {
        "ccd.pkl": (417_306_584, "9ff44b1927c6b9198e38ffe0928706827a09a350c15530beeeabebfa88038fc5"),
    },
    "esm3": {
        "data/hyperplanes_8bit_58641.npz": (30_026_086, "25e680def9abb366a31bdea8fe26720828c778dce80689294744afdbe341e13e"),
        "data/uniref90_and_mgnify90_residue_annotations_gt_1k_proteins.csv": (109_468, "557a053405eddbdf64f13532eabb4a38aa7a652014185a12406940b7fa61d86d"),
        "data/weights/esm3_function_decoder_v0.pth": (1_299_947_178, "f76d074efcaccfe21365a4fa96f212dadd66798e1e49d809ab7ffbe025d227c9"),
        "data/weights/esm3_sm_open_v1.pth": (2_803_646_068, "5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9"),
        "data/weights/esm3_structure_decoder_v0.pth": (1_237_213_098, "3b726258a44274792b40ce7ea307e10c5da09936368a4ffa2970264d909da65b"),
        "data/weights/esm3_structure_encoder_v0.pth": (62_349_276, "467acbaee703ba3ccde6e75241a912a316952e5ff071355f85c1d33c68704f40"),
    },
    "esmfold2": {
        # Full release git blobs 57fdee6a (config) and 8dbe0f5c (index).
        "config.json": (8_214, "0235e742949fd70bef51ea398a1db4df07e7e45294f45a3f0b0e79d7eb226df2"),
        "model.safetensors.index.json": (245_594, "5e1f94eb5cd4b0ff0bfdeae3dbf64be564ba34352fe6ef3a6ee9830f584134b2"),
        "model-00001-of-00006.safetensors": (4_955_672_788, "14f888b5bce1e52b44865e46344116e11493fecf2ee4d3497d6588b1f80dfebb"),
        "model-00002-of-00006.safetensors": (4_971_194_264, "1af1615f6f6d1b3c0a24a63d9052a0ecad5b3831d1513c1a5fea73870c1bec73"),
        "model-00003-of-00006.safetensors": (4_997_460_576, "357b55ec56192fd01a1cfc39a5260caf2242503ac7c554f614e43c7a469f0ced"),
        "model-00004-of-00006.safetensors": (4_979_069_192, "f065aca1a13308bce41b78f728c28a0a29e3a9db6af531a74a258dbb06f8721b"),
        "model-00005-of-00006.safetensors": (4_934_556_472, "e0c507dce5b2ddb22f77305607b4332506137850c5378e98e9729345264668b7"),
        "model-00006-of-00006.safetensors": (1_481_396_616, "90015eb13bbeab54237b18d6748dbd47f4bfd108fdf45704d66e5c3a93f8df7c"),
    },
}
HF_SNAPSHOT_MANIFEST_DIR = "gh-snapshots"


def _parallel_download(
    jobs: Iterable[tuple[str, Path, int, str | None]],
    *,
    workers: int,
    dry_run: bool,
) -> None:
    work = tuple(jobs)
    if not work:
        return

    def run(job: tuple[str, Path, int, str | None]) -> None:
        url, path, minimum_size, expected_sha256 = job
        download_url(
            url,
            path,
            minimum_size=minimum_size,
            expected_sha256=expected_sha256,
            dry_run=dry_run,
        )

    if workers == 1 or len(work) == 1:
        for job in work:
            run(job)
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as executor:
        tuple(executor.map(run, work))


def _prefetch_boltz(cache: Path, *, workers: int, dry_run: bool) -> None:
    from astrolabe.evaluators.wrappers.boltz import CCD_URL, MODEL_URL

    ccd_url = CCD_URL.replace("/resolve/main/", f"/resolve/{BOLTZ_REVISION}/")
    model_url = MODEL_URL.replace("/resolve/main/", f"/resolve/{BOLTZ_REVISION}/")
    _parallel_download(
        (
            (ccd_url, cache / "ccd.pkl", 300_000_000, BOLTZ_SHA256["ccd.pkl"]),
            (
                model_url,
                cache / "boltz1_conf.ckpt",
                3_000_000_000,
                BOLTZ_SHA256["boltz1_conf.ckpt"],
            ),
        ),
        workers=workers,
        dry_run=dry_run,
    )


def _prefetch_chai(cache: Path, *, workers: int, dry_run: bool) -> None:
    previous = os.environ.get("CHAI_DOWNLOADS_DIR")
    os.environ["CHAI_DOWNLOADS_DIR"] = str(cache)
    try:
        from chai_lab.data.dataset.embeddings.esm import ESM_URL
        from chai_lab.utils.paths import COMPONENT_URL, cached_conformers
    finally:
        if previous is None:
            os.environ.pop("CHAI_DOWNLOADS_DIR", None)
        else:
            os.environ["CHAI_DOWNLOADS_DIR"] = previous

    jobs = [
        (
            cached_conformers.url,
            cache / "conformers_v1.apkl",
            100_000_000,
            CHAI_CONFORMERS_SHA256,
        ),
        (
            ESM_URL,
            cache / "esm" / "traced_sdpa_esm2_t36_3B_UR50D_fp16.pt",
            5_000_000_000,
            CHAI_ESM_SHA256,
        ),
    ]
    jobs.extend(
        (COMPONENT_URL.format(comp_key=name), cache / "models_v2" / name, size, expected)
        for name, (size, expected) in CHAI_COMPONENTS.items()
    )
    _parallel_download(jobs, workers=workers, dry_run=dry_run)


def _fair_esm_language_model_jobs(
    model_name: str, checkpoints: Path
) -> list[tuple[str, Path, int, str | None]]:
    model_url = f"https://dl.fbaipublicfiles.com/fair-esm/models/{model_name}.pt"
    model_size, model_sha256 = FAIR_ESM_CHECKPOINTS[model_name]
    jobs = [
        (model_url, checkpoints / Path(model_url).name, model_size, model_sha256)
    ]
    regression_name = f"{model_name}-contact-regression"
    regression_url = (
        "https://dl.fbaipublicfiles.com/fair-esm/regression/"
        f"{regression_name}.pt"
    )
    regression_size, regression_sha256 = FAIR_ESM_CHECKPOINTS[regression_name]
    jobs.append(
        (
            regression_url,
            checkpoints / Path(regression_url).name,
            regression_size,
            regression_sha256,
        )
    )
    return jobs


def _prefetch_esm2(torch_cache: Path, *, workers: int, dry_run: bool) -> None:
    checkpoints = torch_cache / "hub" / "checkpoints"
    jobs = _fair_esm_language_model_jobs(ESM2_MODEL_NAME, checkpoints)
    _parallel_download(jobs, workers=workers, dry_run=dry_run)


def _prefetch_esmfold(torch_cache: Path, *, workers: int, dry_run: bool) -> None:
    checkpoints = torch_cache / "hub" / "checkpoints"
    fold_url = f"https://dl.fbaipublicfiles.com/fair-esm/models/{ESMFOLD_MODEL_NAME}.pt"
    fold_size, fold_sha256 = FAIR_ESM_CHECKPOINTS[ESMFOLD_MODEL_NAME]
    jobs = [
        (fold_url, checkpoints / Path(fold_url).name, fold_size, fold_sha256),
        *_fair_esm_language_model_jobs(ESMFOLD_ESM_MODEL_NAME, checkpoints),
    ]
    _parallel_download(jobs, workers=workers, dry_run=dry_run)


def _prefetch_fair_esm_model(
    model_name: str,
    torch_cache: Path,
    *,
    dry_run: bool,
) -> None:
    url = f"https://dl.fbaipublicfiles.com/fair-esm/models/{model_name}.pt"
    size, expected_sha256 = FAIR_ESM_CHECKPOINTS[model_name]
    download_url(
        url,
        torch_cache / "hub" / "checkpoints" / Path(url).name,
        minimum_size=size,
        expected_sha256=expected_sha256,
        dry_run=dry_run,
    )


def hf_snapshot_manifest_path(cache: Path, software: str) -> Path:
    return cache / HF_SNAPSHOT_MANIFEST_DIR / f"{software}.json"


def hf_runtime_snapshot_path(cache: Path, software: str) -> Path:
    revision = HF_SNAPSHOT_REPOS[software][1]
    selection = hashlib.sha256(
        "\0".join(HF_SNAPSHOT_REQUIRED_FILES[software]).encode("utf-8")
    ).hexdigest()[:12]
    return cache / HF_SNAPSHOT_MANIFEST_DIR / software / f"{revision}-{selection}"


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        tmp = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def _runtime_snapshot_is_exact(
    runtime_snapshot: Path,
    source_snapshot: Path,
    required_files: tuple[str, ...],
    external: bool = False,
) -> bool:
    if not runtime_snapshot.is_dir():
        return False
    expected_entries = set(required_files)
    for rel_path in required_files:
        parent = Path(rel_path).parent
        while str(parent) != ".":
            expected_entries.add(str(parent))
            parent = parent.parent
    actual_entries = {
        str(path.relative_to(runtime_snapshot)) for path in runtime_snapshot.rglob("*")
    }
    if actual_entries != expected_entries:
        return False
    return all(
        (runtime_snapshot / rel_path).is_file()
        and (external or not (runtime_snapshot / rel_path).is_symlink())
        and os.path.samefile(
            runtime_snapshot / rel_path,
            (source_snapshot / rel_path).resolve(),
        )
        for rel_path in required_files
    )


def _materialize_hf_runtime_snapshot(
    *,
    cache: Path,
    software: str,
    source_snapshot: Path,
    required_files: tuple[str, ...],
    source_cache: Path | None = None,
) -> Path:
    source_cache = source_cache or cache
    runtime_snapshot = hf_runtime_snapshot_path(cache, software)
    hub_root = (source_cache / "hub").resolve()
    try:
        source_snapshot.resolve().relative_to(hub_root)
    except ValueError as exc:
        raise SystemExit(
            f"Hugging Face source snapshot escapes managed Hub cache: {source_snapshot}"
        ) from exc
    if _runtime_snapshot_is_exact(runtime_snapshot, source_snapshot, required_files, external=source_cache != cache):
        return runtime_snapshot

    runtime_snapshot.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(
        tempfile.mkdtemp(
            dir=runtime_snapshot.parent,
            prefix=f".{runtime_snapshot.name}.",
            suffix=".tmp",
        )
    )
    try:
        for rel_path in required_files:
            source = (source_snapshot / rel_path).resolve()
            try:
                source.relative_to(hub_root)
            except ValueError as exc:
                raise SystemExit(
                    f"Hugging Face asset escapes managed Hub cache: {source}"
                ) from exc
            target = temp / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            if source_cache == cache:
                os.link(source, target)
            else:
                # The external cache is read-only, including inode metadata.
                target.symlink_to(source)
        if runtime_snapshot.exists() or runtime_snapshot.is_symlink():
            invalid = runtime_snapshot.with_name(
                f"{runtime_snapshot.name}.invalid.{time.time_ns()}"
            )
            os.replace(runtime_snapshot, invalid)
            print(f"Retained invalid managed HF runtime snapshot at {invalid}")
        os.replace(temp, runtime_snapshot)
        _fsync_directory(runtime_snapshot.parent)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return runtime_snapshot


def _record_hf_snapshot(
    *,
    software: str,
    repo_id: str,
    revision: str,
    cache: Path,
    snapshot: Path,
    source_cache: Path | None = None,
) -> None:
    source_cache = source_cache or cache
    expected_repo_id, expected_revision = HF_SNAPSHOT_REPOS[software]
    if repo_id != expected_repo_id or revision != expected_revision:
        raise SystemExit(
            f"Unexpected Hugging Face identity for {software}: {repo_id}@{revision}; "
            f"expected {expected_repo_id}@{expected_revision}"
        )
    required_files = HF_SNAPSHOT_REQUIRED_FILES[software]
    missing = [
        rel_path
        for rel_path in required_files
        if not (snapshot / rel_path).is_file()
        or (snapshot / rel_path).stat().st_size == 0
    ]
    if missing:
        raise SystemExit(
            f"Incomplete Hugging Face snapshot for {software}: " + ", ".join(missing)
        )
    expected_snapshot = source_cache / "hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    if snapshot != expected_snapshot:
        raise SystemExit(f"Expected pinned source snapshot {expected_snapshot}, received {snapshot}")
    for rel_path in required_files:
        if not (snapshot / rel_path).resolve().is_relative_to((source_cache / "hub").resolve()):
            raise SystemExit(f"Source file outside the declared Hub: {snapshot / rel_path}")
    static_specs = HF_SNAPSHOT_FILE_SPECS.get(software, {})
    files = []
    for rel_path in required_files:
        path = snapshot / rel_path
        expected = static_specs.get(rel_path)
        if expected is None:
            actual_sha256 = sha256_file(path)
        else:
            expected_size, expected_sha256 = expected
            validate_file(
                path,
                minimum_size=expected_size,
                expected_sha256=expected_sha256,
                use_adjacent_stamp=False,
            )
            if path.stat().st_size != expected_size:
                raise SystemExit(
                    f"Hugging Face asset size mismatch for {software}:{rel_path}: "
                    f"{path.stat().st_size}; expected exactly {expected_size}"
                )
            actual_sha256 = expected_sha256
        files.append(
            {
                "path": rel_path,
                "size": path.stat().st_size,
                "sha256": actual_sha256,
            }
        )
    source_files = sorted(
        str(path.relative_to(snapshot))
        for path in snapshot.rglob("*")
        if path.is_file()
    )
    runtime_snapshot = _materialize_hf_runtime_snapshot(
        cache=cache,
        software=software,
        source_snapshot=snapshot,
        required_files=required_files,
        source_cache=source_cache,
    )
    _write_json_atomic(
        hf_snapshot_manifest_path(cache, software),
        {
            "schema_version": 2,
            "software": software,
            "repo_id": repo_id,
            "revision": revision,
            "source_cache": str(source_cache),
            "source_snapshot_relative": str(snapshot.relative_to(source_cache)),
            "runtime_snapshot_relative": str(runtime_snapshot.relative_to(cache)),
            "allow_patterns": list(required_files),
            "required_files": list(required_files),
            "files": files,
            "source_unmanaged_files": sorted(set(source_files) - set(required_files)),
        },
    )


def _prefetch_hf_repo(
    repo_id: str,
    revision: str,
    cache: Path,
    *,
    software: str,
    dry_run: bool,
    source_cache: Path | None = None,
) -> None:
    required_files = HF_SNAPSHOT_REQUIRED_FILES[software]
    if dry_run:
        print(
            f"+ huggingface snapshot {repo_id}@{revision} -> {cache / 'hub'} "
            f"[{','.join(required_files)}]"
        )
        return
    cache = cache.absolute()
    source_cache = (source_cache or cache).absolute()
    lock_dir = cache / HF_SNAPSHOT_MANIFEST_DIR
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f".{software}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        snapshot = source_cache / "hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
        missing = [name for name in required_files if not (snapshot / name).is_file()]
        if missing:
            if source_cache != cache:
                raise SystemExit(f"Incomplete read-only source {snapshot}: {', '.join(missing)}")
            from huggingface_hub import snapshot_download

            snapshot = Path(snapshot_download(repo_id=repo_id, revision=revision, cache_dir=str(cache / "hub"),
                                              allow_patterns=list(required_files)))
        _record_hf_snapshot(software=software, repo_id=repo_id, revision=revision, cache=cache,
                            snapshot=snapshot, source_cache=source_cache)


def _prefetch_esm3(cache: Path, *, dry_run: bool, source_cache: Path | None = None) -> None:
    os.environ["HF_HOME"] = str(cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache / "hub")
    _prefetch_hf_repo(
        ESM3_REPO,
        ESM3_REVISION,
        cache,
        software="esm3", source_cache=source_cache,
        dry_run=dry_run,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--software", action="append", required=True)
    parser.add_argument("--boltz-cache", type=Path)
    parser.add_argument("--chai-cache", type=Path)
    parser.add_argument("--torch-cache", type=Path)
    parser.add_argument("--hf-cache", type=Path)
    parser.add_argument("--hf-source-cache", type=Path, help="Read-only, pinned Hub source; never download missing files.")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.hf_source_cache and (not args.hf_cache or args.hf_cache.resolve().is_relative_to(args.hf_source_cache.resolve())):
        raise SystemExit("--hf-source-cache must be separate from the writable --hf-cache")
    if args.hf_source_cache:
        os.environ.setdefault("GH_ASSET_VALIDATION_CACHE", str(args.hf_cache / ".asset-validation"))
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")
    try:
        selected = set(resolve_software(args.software))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    actions: list[tuple[str, str, Path | None, Callable[[Path], None]]] = [
        (
            "boltz",
            "--boltz-cache",
            args.boltz_cache,
            lambda path: _prefetch_boltz(path, workers=args.jobs, dry_run=args.dry_run),
        ),
        (
            "chai1",
            "--chai-cache",
            args.chai_cache,
            lambda path: _prefetch_chai(path, workers=args.jobs, dry_run=args.dry_run),
        ),
        (
            "esm2",
            "--torch-cache",
            args.torch_cache,
            lambda path: _prefetch_esm2(path, workers=args.jobs, dry_run=args.dry_run),
        ),
        (
            "esm3",
            "--hf-cache",
            args.hf_cache,
            lambda path: _prefetch_esm3(path, dry_run=args.dry_run, source_cache=args.hf_source_cache),
        ),
        (
            "esmif",
            "--torch-cache",
            args.torch_cache,
            lambda path: _prefetch_fair_esm_model(
                ESMIF_MODEL_NAME, path, dry_run=args.dry_run
            ),
        ),
        (
            "esmfold",
            "--torch-cache",
            args.torch_cache,
            lambda path: _prefetch_esmfold(
                path, workers=args.jobs, dry_run=args.dry_run
            ),
        ),
    ]
    for name, option, cache, action in actions:
        if name not in selected:
            continue
        if cache is None:
            raise SystemExit(f"{option} is required for {name}")
        if not args.dry_run:
            cache.mkdir(parents=True, exist_ok=True)
        action(cache)

    if args.hf_cache is not None:
        for name, (repo_id, revision) in HF_REPOS.items():
            if name in selected:
                if not args.dry_run:
                    args.hf_cache.mkdir(parents=True, exist_ok=True)
                _prefetch_hf_repo(
                    repo_id,
                    revision,
                    args.hf_cache,
                    software=name, source_cache=args.hf_source_cache,
                    dry_run=args.dry_run,
                )
                if name == "esmfold2":
                    _prefetch_hf_repo(
                        ESMFOLD2_CCD_REPO,
                        ESMFOLD2_CCD_REVISION,
                        args.hf_cache,
                        software="esmfold2-ccd", source_cache=args.hf_source_cache,
                        dry_run=args.dry_run,
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
