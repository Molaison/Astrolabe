"""Native CPU batch for three independent protein pH descriptors."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback

import yaml

from astrolabe.losses import ph_binding_endpoint as endpoint
from astrolabe.posthoc.ph_batch_report import METRICS, normalized_score, resolve_normalization, write_html
from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_ENV, endpoint_rosetta_seed, parse_ph_window, propka_python_path


CANONICAL = frozenset(endpoint.AA3.values())


def _keys(value, required, optional=(), *, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{label} missing {sorted(missing)}, unknown {sorted(extra)}")


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")
    return value


def _file_reference(value, directory):
    if not isinstance(value, str) or not value or "${" in value:
        raise ValueError(f"Expected a literal path, got {value!r}")
    # Keep the interpreter path through its venv, not the symlink target.
    return str((directory / Path(value).expanduser()).absolute())


def _chains(value):
    if (not isinstance(value, list) or not value
            or any(not isinstance(c, str) or not re.fullmatch(r"[A-Za-z0-9]", c) for c in value)
            or len(value) != len(set(value))):
        raise ValueError("Expected a nonempty list of distinct single-character chain IDs")
    return value


def _aas(sequence):
    return isinstance(sequence, str) and bool(sequence) and set(sequence) <= CANONICAL


def _design(value, binder, batch_seed):
    fields = {"chains", "scope", "temperature", "sweeps", "num_samples", "allowed_aas"}
    if batch_seed is None:
        fields.add("seed")  # Archived manifests retain separate backend seeds.
    elif isinstance(value, dict) and "seed" in value:
        raise ValueError("Remove design.seed when the batch seed is set")
    _keys(value, fields, {"mutable_residues"}, label="design")
    chains = _chains(value["chains"])
    if not set(chains) <= set(binder):
        raise ValueError("Only declared binder chains may be designed")
    scope = value["scope"]
    if scope not in ("explicit_positions", "whole_chains"):
        raise ValueError("design.scope must be explicit_positions or whole_chains")
    if scope == "explicit_positions":
        residues = value.get("mutable_residues")
        if not isinstance(residues, list) or not residues:
            raise ValueError("explicit_positions requires nonempty design.mutable_residues")
        endpoint._mask(residues)
    elif "mutable_residues" in value:
        raise ValueError("whole_chains conflicts with design.mutable_residues")
    seed = _integer(value["seed"], 0, 2**31 - 1, "design.seed") if batch_seed is None else batch_seed
    _integer(value["sweeps"], 1, sys.maxsize, "design.sweeps")
    _integer(value["num_samples"], 1, sys.maxsize, "design.num_samples")
    temperature = value["temperature"]
    if type(temperature) not in (float, int) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("design.temperature must be finite and > 0")
    allowed = value["allowed_aas"]
    if not _aas(allowed) or len(allowed) != len(set(allowed)):
        raise ValueError("design.allowed_aas must list distinct canonical one-letter codes")
    return dict(value, seed=seed)


def _propka_environment(config, directory, *, allow_unconfigured=False):
    if "subprocess_envs" in config:
        _keys(config["subprocess_envs"], {"propka"}, label="subprocess_envs")
        profile = config["subprocess_envs"]["propka"]
        _keys(profile, {"python_bin"}, label="subprocess_envs.propka")
        if "wyman_python" in config:
            raise ValueError("Use subprocess_envs.propka.python_bin instead of legacy wyman_python, not both")
        return _file_reference(profile["python_bin"], directory)
    if "wyman_python" in config:
        return _file_reference(config["wyman_python"], directory)
    if allow_unconfigured and not os.environ.get(PROPKA_PYTHON_ENV):
        return "${oc.env:" + PROPKA_PYTHON_ENV + "}"
    return propka_python_path(check_executable=False)


def _load(path, *, allow_unconfigured=False):
    directory = path.absolute().parent
    config = yaml.safe_load(path.read_text())
    _keys(config, {"schema_version", "proton", "cases"},
          {"normalization", "seed", "subprocess_envs", "wyman_python"},
          label="manifest")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Expected schema_version: 1")
    normalization = resolve_normalization(config.get("normalization"))
    proton = config["proton"]
    _keys(proton, {"python_bin", "repo_path", "checkpoint_path", "hbplus_bin"}, label="proton runtime")
    proton = {key: _file_reference(value, directory) for key, value in proton.items()}
    wyman_python = _propka_environment(config, directory, allow_unconfigured=allow_unconfigured)
    batch_seed = _integer(config["seed"], 1, 2**32 - 1, "seed") if "seed" in config else None
    if not isinstance(config["cases"], list) or not config["cases"]:
        raise ValueError("Expected a nonempty cases list")
    ids = set()
    cases = []
    required = {"id", "structure", "mode", "binder_chains", "target_chains", "ph_window"}
    for original in config["cases"]:
        _keys(original, required, {"local_residues", "local_mask_file", "sequences", "design", "rosetta_seed"}, label="case")
        case = dict(original)
        name = case["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in ids:
            raise ValueError(f"Invalid or duplicate case id: {name!r}")
        ids.add(name)
        case["structure"] = _file_reference(case["structure"], directory)
        if Path(case["structure"]).suffix.lower() not in {".pdb", ".cif", ".mmcif"}:
            raise ValueError(f"{name}: input must be PDB or mmCIF")
        binder = _chains(case["binder_chains"])
        target = _chains(case["target_chains"])
        if set(binder) & set(target):
            raise ValueError(f"{name}: binder and target chain sets overlap")
        if ("local_residues" in case) == ("local_mask_file" in case):
            raise ValueError(f"{name}: choose exactly one of local_residues or local_mask_file")
        if "local_mask_file" in case:
            case["local_mask_file"] = _file_reference(case["local_mask_file"], directory)
        try:
            parse_ph_window(case["ph_window"])
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        if batch_seed is not None:
            if "rosetta_seed" in case:
                raise ValueError(f"{name}: remove rosetta_seed when the batch seed is set")
            case["rosetta_seed"] = endpoint_rosetta_seed(batch_seed)
        else:
            if "rosetta_seed" not in case:
                raise ValueError(f"{name}: set one top-level seed for the batch")
            _integer(case["rosetta_seed"], 0, 2**31 - 1, f"{name}.rosetta_seed")
        mode = case["mode"]
        if mode == "score":
            if "design" in case:
                raise ValueError(f"{name}: design requires mode: design")
            if "sequences" in case:
                sequences = case["sequences"]
                if (not isinstance(sequences, dict) or not sequences or not set(sequences) <= set(binder)
                        or any(not _aas(s) for s in sequences.values())):
                    raise ValueError(f"{name}: sequences must map binder chains to uppercase canonical sequences")
        elif mode == "design" and "sequences" not in case:
            case["design"] = _design(case.get("design"), binder, batch_seed)
        else:
            raise ValueError(f"{name}: use mode: score or mode: design without an input design sequence")
        cases.append(case)
    return dict(schema_version=1, proton=proton, wyman_python=wyman_python, cases=cases,
                normalization=normalization, **({"seed": batch_seed} if batch_seed is not None else {}))


def batch_runtime_requirements(config_path, *, dry_run=False):
    from astrolabe.cli.cli_command_definitions import CommandRequirements

    config = _load(Path(config_path), allow_unconfigured=not dry_run)
    if dry_run:
        return CommandRequirements()
    proton = config["proton"]
    return CommandRequirements(
        software=("proton_pottsmpnn", "propka", "pyrosetta"),
        required_commands={
            "ph-batch.proton.python_bin": proton["python_bin"],
            "ph-batch.proton.hbplus_bin": proton["hbplus_bin"],
            "ph-batch.propka.python_bin": config["wyman_python"],
        },
        required_paths={
            "ph-batch.proton.repo_path": proton["repo_path"],
            "ph-batch.proton.checkpoint_path": proton["checkpoint_path"],
        },
    )


def _mask(case):
    if "local_mask_file" not in case:
        values = case["local_residues"]
    else:
        data = yaml.safe_load(Path(case["local_mask_file"]).read_text())
        values = data["ph_endpoint_input"]["local_residues"]
    if not isinstance(values, list) or not values:
        raise ValueError("Provide a nonempty, explicit scored residue mask")
    return list(endpoint._mask(values))


def _sequences(rows):
    sequences = {}
    for row in rows:
        sequences[row["chain_id"]] = sequences.get(row["chain_id"], "") + row["aa"]
    return sequences


def _write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _prepare(path, request, directory):
    directory.mkdir()
    paths, rows = endpoint._prepare_original(
        path, request["binder_chains"], request["target_chains"], request["local_residues"],
        directory, strict_partition=True)
    return paths["complex"], rows["complex"]


def _worker(kind, request, python, directory, **options):
    directory.mkdir()
    return endpoint._run_worker(dict(request, kind=kind, **options), python, directory)


def _thread(request, sample_root, rows, requested, mutable):
    before = _sequences(rows)
    if set(requested) != set(before) or any(
            not _aas(sequence) or len(sequence) != len(before[chain])
            for chain, sequence in requested.items()):
        raise ValueError("Sequence does not match the input chain inventory/length")
    target = request["target_chains"]
    if any(requested[chain] != before[chain] for chain in target):
        raise ValueError("Target chain sequence differs before threading")
    indices = {chain: iter(sequence) for chain, sequence in requested.items()}
    expected = {r["key"]: next(indices[r["chain_id"]]) for r in rows}
    changes = [r["key"] for r in rows if r["aa"] != expected[r["key"]]]
    if not set(changes) <= set(mutable):
        raise ValueError("Requested edits exceed the permitted positions")
    directory = sample_root / "thread"
    result = _worker("thread", request, sys.executable, directory, thread_residues=expected,
                     rebuild_missing_at=mutable)
    path, final_rows = _prepare(directory / "threaded.pdb", request, sample_root / "construct")
    if [r["key"] for r in final_rows] != list(expected) or _sequences(final_rows) != requested:
        raise ValueError("Threaded coordinates differ from the validated chain sequence or numbering")
    if set(result["changes"]) != set(changes):
        raise ValueError("Rosetta thread receipt disagrees with the requested edits")
    return path, final_rows, result


class _Report:
    """Append a complete metric ledger; diagnostics never masquerade as scores."""

    def __init__(self, root, scores, failures, normalization):
        self.root = root
        self.scores = scores
        self.failures = failures
        self.normalization = normalization
        self.counts = dict.fromkeys(("passed", "partial", "failed", "blocked"), 0)

    def record(self, case, sample, metric, status, *, stage, evidence=None, value=None, error=None):
        location = evidence.relative_to(self.root).as_posix() if evidence is not None else ""
        self.scores.writerow(dict(case_id=case, sample_id=sample, metric=metric, status=status,
                                  score=value, unit=METRICS[metric][1], evidence=location,
                                  normalized_score=normalized_score(value, metric, self.normalization)))
        self.counts[status] += 1
        if status in {"failed", "blocked"}:
            self.failures.write(json.dumps(dict(case_id=case, sample_id=sample, metric=metric, stage=stage,
                                                status=status, error=error, evidence=location)) + "\n")
            self.failures.flush()

    def block(self, case, sample, stage, error, directory):
        evidence = directory / "error.json"
        _write_json(evidence, dict(stage=stage, type=type(error).__name__, error=str(error),
                                  traceback=traceback.format_exc()))
        for metric in METRICS:
            self.record(case, sample, metric, "blocked", stage=stage, evidence=evidence, error=str(error))


def _score(config, request, case, sample, directory, report):
    routes = {
        "proton": ("proton", config["proton"]["python_bin"], {"proton_config": config["proton"]}),
        "wyman": ("wyman", config["wyman_python"], {"ph_window": case["ph_window"]}),
        "fa_elec": ("rosetta", sys.executable, {}),
    }
    for metric, (kind, python, options) in routes.items():
        work = directory / metric
        evidence = work / "result.json"
        try:
            result = _worker(kind, request, python, work, **options)
            if metric == "wyman" and result["status"] == "failed":
                report.record(case["id"], sample, metric, "failed", stage=kind, evidence=evidence,
                              error="Missing or unmatched PROPKA chemical groups; no zero imputation")
            else:
                score = endpoint._finite(result[metric])
                status = result["status"] if metric == "wyman" else "passed"
                report.record(case["id"], sample, metric, status, stage=kind, evidence=evidence, value=score)
        except Exception as error:
            evidence = work / "error.json"
            _write_json(evidence, dict(type=type(error).__name__, error=str(error), traceback=traceback.format_exc()))
            report.record(case["id"], sample, metric, "failed", stage=kind, evidence=evidence, error=str(error))


def _case(config, case, directory, report):
    directory.mkdir()
    design = case.get("design")
    sample_ids = [f"{i:04d}" for i in range(1, (design["num_samples"] if design else 1) + 1)]
    stage = "prepare"
    try:
        request = dict(binder_chains=case["binder_chains"], target_chains=case["target_chains"],
                       seed=case["rosetta_seed"], local_residues=_mask(case))
        request["path"], rows = _prepare(case["structure"], request, directory / "input")
        before = _sequences(rows)
        _write_json(directory / "input.json", dict(case=case, sequence_before=before, residues=rows,
                                                  scored_local_residues=request["local_residues"]))
        if design is not None:
            stage = "design"
            eligible = {r["key"] for r in rows if r["chain_id"] in design["chains"]}
            if not eligible or set(design["chains"]) - before.keys():
                raise ValueError("Design chains have no matching input residues")
            mutable = design.get("mutable_residues", sorted(eligible))
            if set(mutable) - eligible:
                raise ValueError(f"Design mask outside declared binder chains: {sorted(set(mutable) - eligible)}")
            result = _worker("design", request, config["proton"]["python_bin"], directory / "design",
                             proton_config=config["proton"], design=dict(design, mutable_residues=mutable))
            samples = result["samples"]
            if len(samples) != len(sample_ids):
                raise ValueError("Native Proton returned an unexpected sample count")
        else:
            supplied = case.get("sequences", {})
            mutable = [r["key"] for r in rows if r["chain_id"] in supplied]
            samples = [{"sequences": dict(before, **supplied)}]
    except Exception as error:
        for sample in sample_ids:
            out = directory / sample
            out.mkdir()
            report.block(case["id"], sample, stage, error, out)
        return
    for sample, record in zip(sample_ids, samples, strict=True):
        out = directory / sample
        out.mkdir()
        after = record["sequences"]
        try:
            path, output_rows, threading = request["path"], rows, None
            if design is not None or "sequences" in case:
                path, output_rows, threading = _thread(request, out, rows, after, mutable)
            _write_json(out / "construct.json", dict(
                source_structure=case["structure"], scored_pdb=Path(path).relative_to(report.root).as_posix(),
                geometry="rosetta_threaded_not_predicted" if threading is not None else "input_not_relaxed",
                sequence_before=before, sequence_after=_sequences(output_rows), target_preserved=True,
                verified_residue_keys=[r["key"] for r in output_rows], mutable_residues=mutable,
                scored_local_residues=request["local_residues"], threading=threading,
                design_energy=record.get("native_design_energy")))
        except Exception as error:
            report.block(case["id"], sample, "thread", error, out)
            continue
        _score(config, dict(request, path=path), case, sample, out, report)


def run(config_path, out_dir, *, dry_run=False):
    config = _load(Path(config_path))
    if dry_run:
        return dict(config, status="preview")
    from astrolabe.structure_processors.propka_runtime import probe_propka_python

    probe_propka_python(config["wyman_python"])
    root = Path(out_dir).absolute() / "ph_batch"
    root.mkdir(parents=True)
    _write_json(root / "effective_config.json", dict(
        config, astrolabe_source=str(Path(__file__).resolve()),
        python=sys.executable, device="cpu", rosetta_relax_rounds=2,
        proton_checkpoint_sha256=endpoint.CHECKPOINT_SHA256, proton_score_seed=0,
        propka_version="3.5.1"))
    with (
        (root / "scores.csv").open("x", newline="", encoding="utf-8") as stream,
        (root / "failures.jsonl").open("x", encoding="utf-8") as failures,
    ):
        fields = ("case_id", "sample_id", "metric", "status", "score", "unit", "evidence", "normalized_score")
        scores = csv.DictWriter(stream, fieldnames=fields)
        scores.writeheader()
        report = _Report(root, scores, failures, config["normalization"])
        case_root = root / "cases"
        case_root.mkdir()
        for case in config["cases"]:
            _case(config, case, case_root / case["id"], report)
            stream.flush()
    write_html(root, root / "report.html", config["cases"], config["normalization"])
    summary = dict(schema_version=1, status="completed", cases=[case["id"] for case in config["cases"]],
                   metrics=list(METRICS), counts=report.counts, scores="scores.csv", failures="failures.jsonl",
                   report_html="report.html")
    _write_json(root / "summary.json", summary)
    return summary
