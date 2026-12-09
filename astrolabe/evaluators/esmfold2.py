from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import io
import json
import logging
import shutil
from numbers import Integral
from pathlib import Path
from tempfile import mkdtemp
from threading import RLock
from typing import Any

import numpy as np

from astrolabe.core.component_contracts import ESMFOLD2_DEFAULT_MODEL, ESMFOLD2_FAST_MODEL
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.folding_input import ProteinChain
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.async_io import wait_for_path
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.preparation_cache import PreparationCache, preparation_reuse_enabled
from astrolabe.evaluators.contract import (
    Axis,
    CoordinateLabel,
    CoreExecution,
    CoreInputField,
    EvaluatorContract,
    Metric,
    SampleKey,
    SamplePrediction,
    StatePrediction,
    populated_input_fields,
)
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)
from astrolabe.evaluators.wrappers.esmfold2 import ESMFold2Runner
from astrolabe.config.software_catalog import ESMFOLD2_MODEL_REVISIONS


def _as_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _axis(kind, coordinates, size):
    if coordinates is not None and len(coordinates) == size and all(coordinates):
        return Axis(kind, tuple(coordinates))
    return Axis(kind)


def _prepare_cif(source_path, sample_path, artifact_writer=None):
    # Biohub omits occupancy for its single-conformer predictions, but
    # downstream structure readers require it. Keep the native file
    # untouched and preserve every existing CIF value (no float rewrite).
    from Bio.PDB import MMCIFIO
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    cif = MMCIF2Dict(str(source_path))
    if "_atom_site.id" in cif and "_atom_site.occupancy" not in cif:
        cif["_atom_site.occupancy"] = ["1.0"] * len(cif["_atom_site.id"])
        cif_writer = MMCIFIO()
        cif_writer.set_dict(cif)
        buffer = io.StringIO()
        cif_writer.save(buffer)
        text = buffer.getvalue()
    else:
        text = source_path.read_text(encoding="utf-8")
    if artifact_writer is None:
        sample_path.write_text(text, encoding="utf-8")
    else:
        artifact_writer.write_text(sample_path, text)


def _core_prediction(job, path):
    evidence = job.get("sample_evidence")
    if evidence is None:
        # An injected or older runner exposed only a representative, not its
        # decoded sample index, seed or token order.
        evidence = {"samples": [{"native_id": "representative"}], "selected": "representative"}
    token_coordinates = [
        CoordinateLabel(chain_id, residue_index)
        for chain_id, residue_index in evidence.get("token_coordinates") or ()
    ]
    residue_coordinates = [
        CoordinateLabel(chain_id, residue_index)
        for chain_id, residue_index in evidence.get("residue_coordinates") or ()
    ]
    chain_coordinates = {
        kind: [CoordinateLabel(chain_id) if chain_id is not None else None for chain_id in ids]
        for kind, ids in (evidence.get("chain_coordinates") or {}).items()
    }
    samples = []
    selected = None
    for index, row in enumerate(evidence["samples"]):
        is_selected = row["native_id"] == evidence["selected"]
        values = {**job, **row} if is_selected else row
        # A joint diffusion batch uses one RNG scope, not one observed seed
        # per sample. Its shared fold seed is retained in the raw receipt.
        key = SampleKey(row["native_id"], evidence.get("fold_seed") if len(evidence["samples"]) == 1 else None)
        metrics = []
        # plddt_mean averages native tokens; complex_plddt weights atoms.
        for name in ("plddt_mean", "complex_plddt", "ptm", "iptm"):
            if values.get(name) is not None:
                metrics.append(Metric(name, float(values[name]), "fraction"))
        for field, name, unit, coordinates, kind in (
            ("plddt", "plddt", "fraction", token_coordinates, "token"),
            ("residue_plddt", "residue_plddt", "fraction", residue_coordinates, "residue"),
            ("pae", "pae", "angstrom", token_coordinates, "token"),
            ("pde", "pde", "angstrom", token_coordinates, "token"),
            ("chain_ptm", "chain_ptm", "fraction", chain_coordinates.get("chain_ptm"), "chain"),
            ("pair_chains_iptm", "pair_chains_iptm", "fraction", chain_coordinates.get("native"), "chain"),
        ):
            if values.get(field) is not None:
                array = _as_array(values[field])
                axes = tuple(_axis(kind, coordinates, size) for size in array.shape)
                definition = None
                if field == "chain_ptm":
                    definition = "Astrolabe chain-length d0, max row mean on within-chain native PAE logits"
                elif field == "pair_chains_iptm" and "decoded_samples" in job:
                    definition = "Biohub 2.1 global d0; max over rows of axis-1 chain, mean over columns of axis-0 chain"
                metrics.append(Metric(name, array, unit, axes, definition))
        sample_path = path if is_selected else None
        if not is_selected and row.get("structure_path") is not None:
            directory = path.parent / "samples" / path.stem
            directory.mkdir(parents=True, exist_ok=True)
            sample_path = directory / f"diffusion-{index}_model.cif"
            _prepare_cif(Path(row["structure_path"]), sample_path)
        samples.append(SamplePrediction(key, sample_path, tuple(metrics)))
        if is_selected:
            selected = key
    return StatePrediction(job["name"], tuple(samples), selected)


class ESMFold2Evaluator(Evaluator):
    """Evaluator for the independent, natively staged Biohub ESMFold2 model."""

    _staged_evaluation = True
    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.MIXED,
        frozenset({CoreInputField.PROTEIN, CoreInputField.UNPAIRED_MSA, CoreInputField.MODIFICATION}),
    )

    def __init__(
        self,
        *,
        runner: ESMFold2Runner | None = None,
        raw_model_results_dir: str | Path | None = None,
        model_name: str = ESMFOLD2_DEFAULT_MODEL,
        python_bin: str | None = None,
        esm_repo_path: str | None = None,
        transformers_repo_path: str | None = None,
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
        runtime_context: Any | None = None,
    ) -> None:
        self._runtime_context = resolve_runtime_context(runtime_context)
        self._model_name = runner.model_name if isinstance(runner, ESMFold2Runner) else model_name
        self._device = device
        self._evaluation_lock = RLock()
        # Prepared job dicts are invariant across identical static inputs.
        self._preparation_cache = PreparationCache(max_entries=128, max_bytes=16 * 1024 * 1024)
        self.raw_model_results_dir = Path(raw_model_results_dir) if raw_model_results_dir else None
        self.runner = runner or ESMFold2Runner(
            python_bin=python_bin,
            esm_repo_path=esm_repo_path,
            transformers_repo_path=transformers_repo_path,
            model_name=model_name,
            cache_dir=cache_dir,
            device=device,
            esmc_precision=esmc_precision,
            num_loops=num_loops,
            num_sampling_steps=num_sampling_steps,
            num_diffusion_samples=num_diffusion_samples,
            seed=seed,
            lm_dropout=lm_dropout,
            lm_mask_pct=lm_mask_pct,
            msa_max_depth=msa_max_depth,
            msa_column_mask_rate=msa_column_mask_rate,
            noise_scale=noise_scale,
            step_scale=step_scale,
            max_inference_sigma=max_inference_sigma,
            early_exit=early_exit,
            chunk_size=chunk_size,
            kernel_backend=kernel_backend,
            local_files_only=local_files_only,
            timeout_seconds=timeout_seconds,
            execution_mode=execution_mode,
        )
        mode = getattr(self.runner, "execution_mode", None)
        execution = {
            "daemon": CoreExecution.DAEMON,
            "subprocess": CoreExecution.EXTERNAL,
        }.get(mode, CoreExecution.MIXED)
        fields = self.core_contract.inputs
        if self._model_name == ESMFOLD2_FAST_MODEL:
            fields = fields - {CoreInputField.UNPAIRED_MSA}
        self.core_contract = replace(self.core_contract, execution=execution, inputs=fields)

    def preparation_cache_stats(self):
        return {"enabled": preparation_reuse_enabled(), "preparation": self._preparation_cache.stats()}

    def prepare_input(self, inputs, runtime_config, *, core=False):
        native_21 = self._model_name in ESMFOLD2_MODEL_REVISIONS
        jobs = []
        for oligo_name, folding_input in inputs.items():
            if core or native_21:
                if (Path(oligo_name).name != oligo_name or oligo_name in {".", ".."}
                        or "\\" in oligo_name or "\x00" in oligo_name):
                    raise ValueError("ESMFold2 state must be usable as a single file name")
                chains_in = folding_input.chains
                if not chains_in or any(not isinstance(chain, ProteinChain) for chain in chains_in):
                    raise ValueError("ESMFold2 currently supports protein chains only")
                chain_ids = [chain.id for chain in chains_in]
                if not all(chain_ids) or len(set(chain_ids)) != len(chain_ids):
                    raise ValueError("ESMFold2 requires unique physical chain IDs")
                if native_21 and not core:
                    unsupported = populated_input_fields(folding_input) - self.core_contract.inputs
                    if unsupported:
                        fields = ", ".join(sorted(field.value for field in unsupported))
                        raise ValueError(f"{self._model_name} {oligo_name}: unsupported input fields: {fields}")
            else:
                if not all(
                    self._runtime_context.design_state.protomers[chain_id].type == ProtomerTypes.PROTEIN
                    for chain_id in oligo_name
                ):
                    raise ValueError("ESMFold2 currently supports protein chains only")
                chains_in = folding_input.protein_chains
                chain_ids = oligo_name
            chains = []
            for chain_id, chain in zip(chain_ids, chains_in):
                if chain.paired_msa:
                    raise ValueError("ESMFold2 does not accept a separate paired MSA")
                chains.append({"id": chain_id, "sequence": chain.sequence,
                               "unpaired_msa": chain.unpaired_msa})
                if (core or native_21) and chain.ptms:
                    modifications = []
                    positions = set()
                    for ccd, position in chain.ptms:
                        if (not isinstance(ccd, str) or not ccd.strip()
                                or type(position) is not int or not 1 <= position <= len(chain.sequence)
                                or position in positions):
                            raise ValueError(f"ESMFold2 {oligo_name}/{chain_id}: invalid CCD modification {ccd!r}:{position}")
                        modifications.append((ccd.strip(), position - 1))
                        positions.add(position)
                    chains[-1]["ccd_modifications"] = modifications
            job = {"name": oligo_name, "chains": chains}
            if core:
                job["include_sample_evidence"] = True
            seeds = tuple(folding_input.rng_seeds)
            if len(seeds) > 1:
                raise ValueError("ESMFold2 supports one input RNG seed per assembly")
            if seeds:
                # The independent model process does not inherit the caller's
                # RNG state. Carry the standard input seed with its own job.
                if native_21 and (not isinstance(seeds[0], Integral) or isinstance(seeds[0], bool)
                                  or not 0 <= seeds[0] < 2**32):
                    raise ValueError("ESMFold2.1 requires a uint32 fold seed")
                job["seed"] = int(seeds[0])
            jobs.append(job)
        if preparation_reuse_enabled():
            cache_key = json.dumps(jobs, sort_keys=True, default=str)
            cached = self._preparation_cache.get(cache_key)
            if cached is not None:
                return deepcopy(cached)
            self._preparation_cache.put(cache_key, deepcopy(jobs))
        return deepcopy(jobs)

    def _chain_spans(self, oligo_name, core_inputs=None):
        design = self._runtime_context.design_state
        protomers = design.protomers
        if core_inputs is None:
            return [(chain_id, protomers[chain_id].length_for_segments(design.segments))
                    for chain_id in oligo_name]
        fold = core_inputs[oligo_name]
        # Do not infer legacy mapping from arbitrary Core state labels or PTMs.
        return (
            [(proto, len(chain.sequence)) for proto, chain in zip(oligo_name, fold.chains)]
            if fold.name == oligo_name and len(oligo_name) == len(fold.chains)
            and all(proto in protomers for proto in oligo_name)
            and all(not chain.ptms for chain in fold.chains)
            else ()
        )

    def run_function(self, input_feat):
        raw_dir = self.raw_model_results_dir
        if raw_dir is None:
            raw_dir = self._runtime_context.runtime_resources.out_dir / "raw_model_results" / "esmfold2"
        raw_dir.mkdir(parents=True, exist_ok=True)
        result = self.runner.run(input_feat, raw_dir)
        request = result.get("_astrolabe_request") if isinstance(result, dict) else None
        if request is None:
            return result

        expected_names = [job["name"] for job in input_feat]
        observed_names = [job.get("name") for job in result.get("jobs", ())]
        if request.get("job_names") != expected_names or observed_names != expected_names:
            raise ValueError("ESMFold2 result does not match the submitted request jobs")
        work_dir = Path(request["work_dir"]).resolve()
        if work_dir.parent != raw_dir.resolve() or not work_dir.name.startswith("request-"):
            raise ValueError("ESMFold2 result points outside its request directory")
        input_path = work_dir / "esmfold2_input.json"
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        from astrolabe.evaluators.wrappers.esmfold2 import _request_payload_identity

        if _request_payload_identity(payload) != request.get("payload_identity"):
            raise ValueError("ESMFold2 request payload identity does not match its result")
        for filename in (
            "esmfold2_input.json", "esmfold2_output.json",
            "esmfold2.stdout.log", "esmfold2.stderr.log",
        ):
            source = work_dir / filename
            if source.is_file():
                target = raw_dir / filename
                temp_target = target.with_name(f".{target.name}.{work_dir.name}.tmp")
                shutil.copyfile(source, temp_target)
                temp_target.replace(target)
        return result

    def evaluate(self, inputs=None, runtime_config=None):
        with self._evaluation_lock:
            return super().evaluate(inputs, runtime_config)

    def _esmfold2_job_payload(self, job, inputs, *, core, structure_dir, sample_directory):
        """Extract one native job's per-residue scores without writing files."""
        oligo_name = job["name"]
        jobname = f"step_{self._runtime_context.current_run_state.step:03d}_{oligo_name}"
        source_path = Path(job["structure_path"])
        target_path = structure_dir / f"{jobname}_model.cif"
        sample_path = sample_directory / target_path.name if core else target_path
        # One modified residue can comprise many native atom tokens.
        residue_plddt = _as_array(job.get("residue_plddt", job["plddt"]))
        chain_scores = []
        offset = 0
        for chain_id, chain_len in self._chain_spans(oligo_name, inputs if core else None):
            chain_scores.append((chain_id, residue_plddt[offset : offset + chain_len]))
            offset += chain_len
        return {
            "job": job,
            "oligo_name": oligo_name,
            "source_path": source_path,
            "target_path": target_path,
            "sample_path": sample_path,
            "plddt": float(job["plddt_mean"]),
            "ptm": float(job["ptm"]) if job.get("ptm") is not None else None,
            "iptm": float(job["iptm"]) if job.get("iptm") is not None else None,
            "pae": _as_array(job["pae"]) if job.get("pae") is not None else None,
            "pde": _as_array(job["pde"]) if job.get("pde") is not None else None,
            "chain_ptm": _as_array(job["chain_ptm"]) if job.get("chain_ptm") is not None else None,
            "chain_scores": chain_scores,
        }

    def prepare_output(self, output, inputs, runtime_config, *, sample_directory=None):
        core = sample_directory is not None
        names = [job["name"] for job in output["jobs"]]
        structure_dir = structure_directory(self._runtime_context.runtime_resources.out_dir, getattr(self, "alias", None))

        complex_paths = {}
        plddt = {}
        ptm = {}
        iptm = {}
        pae = {}
        pde = {}
        chain_pair_scores = {}
        per_proto_scores = defaultdict(list)
        journal = self._runtime_context.components.evaluation_journal

        # Independent per-job score extraction runs concurrently while input
        # order (and therefore output order) is preserved deterministically.
        payloads = self._parallel_map(
            lambda job: self._esmfold2_job_payload(
                job, inputs, core=core, structure_dir=structure_dir,
                sample_directory=sample_directory,
            ),
            output["jobs"],
        )
        writer = self._artifact_writer()
        for payload in payloads:
            job = payload["job"]
            oligo_name = payload["oligo_name"]
            if "fold_counts" in job:
                if journal is not None:
                    alias = getattr(self, "alias", "esmfold2")
                    journal.esmfold2_fold_counts.setdefault(alias, {})[oligo_name] = dict(job["fold_counts"])
                if self._runtime_context.current_run_state.step == 0:
                    logging.info("ESMFold2 native fold count arguments for %s: %s", oligo_name, job["fold_counts"])
            if core and (device := (job.get("sample_evidence") or {}).get("native_token_device")) is not None:
                logging.info("ESMFold2 Core native token features for %s used %s", oligo_name, device)
            target_path = payload["target_path"]
            _prepare_cif(payload["source_path"], payload["sample_path"], artifact_writer=writer)
            with self._stage_span("write_io"):
                wait_for_path(payload["sample_path"])
                if core:
                    writer.copy_file(payload["sample_path"], target_path)
                    wait_for_path(target_path)
                project_structure(target_path, self._runtime_context.runtime_resources.out_dir, getattr(self, "alias", None))
            complex_paths[oligo_name] = target_path

            plddt[oligo_name] = Scores._maybe_scale_unit_interval_list([payload["plddt"]])
            if payload["ptm"] is not None:
                ptm[oligo_name] = [payload["ptm"]]
            if payload["iptm"] is not None:
                iptm[oligo_name] = [payload["iptm"]]
            if payload["pae"] is not None:
                pae[oligo_name] = [payload["pae"]]
            if payload["pde"] is not None:
                pde[oligo_name] = [payload["pde"]]
            if payload["chain_ptm"] is not None:
                chain_pair_scores[oligo_name] = {"chain_ptm": [payload["chain_ptm"]]}
            for chain_id, chain_values in payload["chain_scores"]:
                per_proto_scores[chain_id].append(chain_values)

        overall_metrics = {"plddt": plddt}
        overall_units = {"plddt": "fraction"} if plddt else {}
        if ptm:
            overall_metrics["ptm"] = ptm
            overall_units["ptm"] = "fraction"
        if iptm:
            overall_metrics["iptm"] = iptm
            overall_units["iptm"] = "fraction"
        pair_metrics = {}
        pair_units = {}
        for metric_name, raw_map in (("pae", pae), ("pde", pde)):
            overall_part = {}
            pair_part = {}
            for oligo, series in raw_map.items():
                ranks = {np.ndim(v) for v in series if v is not None}
                if ranks == {2}:
                    pair_part[oligo] = series
                else:
                    overall_part[oligo] = series
            if overall_part:
                overall_metrics[metric_name] = overall_part
                overall_units[metric_name] = "angstrom"
            if pair_part:
                pair_metrics[metric_name] = pair_part
                pair_units[metric_name] = "angstrom"
        protomer_plddt = {
            proto: Scores._maybe_scale_unit_interval_list(values)
            for proto, values in per_proto_scores.items()
        }
        return Scores(
            names=names,
            overall=OverallScores(
                metrics=overall_metrics,
                units=overall_units,
                chain_pair_metrics=chain_pair_scores or None,
            ),
            per_residue=PerResidueScores(
                protomer_plddt=protomer_plddt,
                units={"plddt": "fraction"} if protomer_plddt else {},
            ),
            residue_pair=ResiduePairScores(
                metrics=pair_metrics,
                units=pair_units,
            ),
            artifacts=ScoreArtifacts(structures=complex_paths),
        )

    def _evaluate_core_projected(self, inputs, runtime_config, *, sample_directory=None):
        # Keep the step paths as legacy projections and copy samples into
        # the Core request's own directory before returning them.
        with self._evaluation_lock:
            with self._stage_span("prepare"):
                prepared = self.prepare_input(inputs, runtime_config, core=True)
            with self._stage_span("infer"):
                output = self.run_function(prepared)
            if sample_directory is None:
                root = structure_directory(self._runtime_context.runtime_resources.out_dir, getattr(self, "alias", None))
                sample_directory = Path(mkdtemp(prefix="core-", dir=root))
            with self._stage_span("postprocess"):
                scores = self.prepare_output(output, inputs, runtime_config, sample_directory=sample_directory)
            return scores, tuple(
                _core_prediction(job, sample_directory / scores.complex_paths[job["name"]].name)
                for job in output["jobs"]
            )

    def _evaluate_core_projected_for_sample_loss(self, inputs, runtime_config, sample_directory, *, conditioned):
        return self._evaluate_core_projected(inputs, runtime_config, sample_directory=sample_directory)
