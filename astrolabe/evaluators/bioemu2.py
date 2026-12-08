"""BioEmu2 evaluator, executed in its own Python environment."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
import pathlib
import subprocess
import tempfile
from threading import RLock

from astrolabe.core.evaluation_conditions import BioEmu2PropagationStart, CoreFeature
from astrolabe.core.folding_input import CoreInput, ProteinChain
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    CompilationStrategy,
    CoreExecution,
    CoreInputField,
    EvaluatorContract,
    Metric,
    SampleKey,
    SamplePrediction,
    StatePrediction,
    UnsupportedCondition,
)
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class _BioEmu2ProjectedInput(CoreInput):
    propagation_start: pathlib.Path


class BioEmu2Evaluator(Evaluator):
    core_contract = EvaluatorContract(
        frozenset({CoreFeature.BIOEMU2_PROPAGATION_START}),
        CoreExecution.DAEMON,
        frozenset({CoreInputField.PROTEIN}),
    )

    def __init__(self, *, output_dir, python_bin, cache_dir, mode="equilibrium",
                 num_samples=1, batch_size=1, sampler="edm", seed=None,
                 initial_cif=None, lag_time_ns=1.0, propagation_steps=1,
                 device="cuda", precision="bf16-mixed", matmul_precision="high",
                 execution_mode="daemon", compile_denoiser=False):
        from astrolabe.config.backend_startup import validate_backend_settings

        errors = validate_backend_settings(
            "evaluator", "bioemu2",
            dict(python_bin=python_bin, cache_dir=cache_dir, mode=mode,
                 num_samples=num_samples, batch_size=batch_size, sampler=sampler,
                 seed=seed, initial_cif=initial_cif, lag_time_ns=lag_time_ns,
                 propagation_steps=propagation_steps, device=device,
                 precision=precision, matmul_precision=matmul_precision,
                 execution_mode=execution_mode, compile_denoiser=compile_denoiser),
            path="evaluator.bioemu2", check_paths=True,
        )
        if errors:
            raise ValueError("\n".join(errors))
        if mode not in {"equilibrium", "structure", "propagation"}:
            raise ValueError("BioEmu2 mode must be equilibrium, structure, or propagation")
        if int(num_samples) < 1 or int(batch_size) < 1 or int(propagation_steps) < 1:
            raise ValueError("num_samples, batch_size and propagation_steps must be positive")
        if mode != "propagation" and initial_cif:
            raise ValueError("initial_cif is supported only in propagation mode")
        self.output_dir = pathlib.Path(output_dir).resolve()
        self.python_bin = str(python_bin)
        self.execution_mode = execution_mode
        self.core_contract = replace(
            self.core_contract,
            execution=CoreExecution.DAEMON if execution_mode == "daemon" else CoreExecution.EXTERNAL,
            compilation=CompilationStrategy.COMPILE if compile_denoiser else None,
        )
        self._client = None
        self._model_lock = RLock()
        self.model_settings = dict(cache_dir=str(pathlib.Path(cache_dir).resolve()), device=device,
                                   precision=precision, matmul_precision=matmul_precision,
                                   compile_denoiser=compile_denoiser)
        self.options = dict(self.model_settings, mode=mode, num_samples=int(num_samples),
                            batch_size=int(batch_size), sampler=sampler, seed=int(seed) if seed is not None else None,
                            initial_cif=str(pathlib.Path(initial_cif).resolve()) if initial_cif else None,
                            lag_time_ns=float(lag_time_ns), propagation_steps=int(propagation_steps))

    def _resident_client(self):
        with self._model_lock:
            if self._client is None:
                from astrolabe.runtime.model_execution import NativeModelClient

                # The old subprocess never advanced the coordinator's random stream.
                self._client = NativeModelClient(
                    "bioemu2", "astrolabe.evaluators.wrappers.bioemu2_worker:daemon_factory",
                    self.model_settings, python_bin=self.python_bin, env={"PYTHONPATH": ""},
                    direct_payload=True,
                )
            return self._client

    def prepare_shared_model(self):
        if self.execution_mode != "daemon":
            raise ValueError("Shared BioEmu2 preparation requires execution_mode='daemon'")
        return self._resident_client()

    def shutdown(self):
        with self._model_lock:
            if self._client is not None:
                self._client.shutdown()
                self._client = None

    def _project_core_condition(self, state, fold, value):
        if not isinstance(value, BioEmu2PropagationStart) or self.options["mode"] != "propagation":
            raise UnsupportedCondition("BioEmu2 propagation starts require mode=propagation")
        reference = value.reference
        path = reference.path.expanduser().resolve(strict=True)
        if (path.suffix.lower() not in {".cif", ".mmcif"}
                or reference.format not in (None, "mmcif") or reference.source_chain is not None
                or reference.source_residue is not None or reference.model_index is not None):
            raise UnsupportedCondition("BioEmu2 propagation takes a complete input-matched mmCIF")
        configured = self.options["initial_cif"]
        if configured is not None and path != pathlib.Path(configured):
            raise ValueError(f"{state}: Core propagation start conflicts with configured initial_cif")
        if isinstance(fold, _BioEmu2ProjectedInput):
            raise ValueError(f"{state}: specify one propagation start")
        return _BioEmu2ProjectedInput(
            **{field.name: getattr(fold, field.name) for field in fields(CoreInput)},
            propagation_start=path,
        )

    def prepare_input(self, inputs, runtime_config):
        requests = {}
        for name, data in inputs.items():
            if not data.chains or any(not isinstance(chain, ProteinChain) for chain in data.chains):
                raise ValueError("BioEmu2 evaluator currently supports protein-only inputs")
            if data.bonded_atom_pairs or data.cyclic_chain_ids or data.cyclic_relative_patches:
                raise ValueError("BioEmu2 evaluator does not support bonded or cyclic inputs")
            chains = []
            for chain in data.chains:
                if chain.ptms:
                    raise ValueError("BioEmu2 evaluator does not support protein modifications")
                if not chain.sequence or not set(chain.sequence) <= set("ACDEFGHIKLMNPQRSTVWY"):
                    raise ValueError("BioEmu2 evaluator requires canonical protein sequences")
                chains.append({"id": chain.id, "sequence": chain.sequence})
            seeds = list(data.rng_seeds or [])
            start = getattr(data, "propagation_start", self.options["initial_cif"])
            if self.options["mode"] == "propagation" and not start:
                raise ValueError(f"BioEmu2 {name}: propagation requires initial_cif or a Core propagation start")
            requests[name] = {
                "chains": chains, "input_seed": int(seeds[0]) if seeds else None,
                "initial_cif": str(start) if start is not None else None,
            }
        return requests

    def run_function(self, input_feat):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        results = {}
        worker = pathlib.Path(__file__).parent / "wrappers" / "bioemu2_worker.py"
        for name, item in input_feat.items():
            directory = pathlib.Path(tempfile.mkdtemp(prefix="sample_", dir=self.output_dir))
            request = {**self.options, "chains": item["chains"], "output_dir": str(directory),
                       "initial_cif": item["initial_cif"]}
            if request["seed"] is None:
                request["seed"] = item["input_seed"]
            request_path = directory / "request.json"
            request_path.write_text(json.dumps(request, indent=2) + "\n")
            log_path = directory / "worker.log"
            if self.execution_mode == "daemon":
                daemon = self._resident_client()
                if daemon.owner.attached and request["seed"] is None:
                    raise ValueError("Shared BioEmu2 requests require an explicit configured or input seed")
                log_path.write_text(f"Resident BioEmu2 worker PID {daemon.pid}\n")
                daemon.request({"operation": "sample", "payload": request})
            else:
                with log_path.open("w") as log:
                    completed = subprocess.run([self.python_bin, str(worker), str(request_path)],
                                               stdout=log, stderr=subprocess.STDOUT, check=False)
                if completed.returncode:
                    raise RuntimeError(f"BioEmu2 failed with exit code {completed.returncode}; see {log_path}")
            results[name] = directory / "representative.cif"
            if not results[name].is_file():
                raise RuntimeError(f"BioEmu2 did not produce {results[name]}; see {log_path}")
        return results

    def prepare_output(self, output, inputs, runtime_config):
        # BioEmu2 does not supply AF-style confidence metrics. Missing keys make
        # confidence-based losses fail rather than inventing pLDDT or pTM.
        names = list(inputs)
        return Scores(
            names=names,
            overall=OverallScores(),
            per_residue=PerResidueScores(metrics={"plddt": {}}),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures=dict(output)),
            availability={
                (metric, name): "unsupported"
                for name in names
                for metric in ("plddt", "ptm", "iptm", "pae", "pde")
            },
        )

    def _evaluate_core_projected(self, inputs, runtime_config):
        scores = self.evaluate(inputs, runtime_config)
        predictions = []
        for state, path in scores.complex_paths.items():
            archive = path.parent
            result = json.loads((archive / "result.json").read_text())
            physicality = json.loads((archive / "physicality.json").read_text())
            frames = {row["frame"]: row["status"] for row in physicality}
            count = result["num_samples"]
            selected_index = result["representative_index"]
            if (len(physicality) != count or set(frames) != set(range(count))
                    or selected_index not in frames):
                raise ValueError("BioEmu2 frame and representative receipts disagree")
            topology = archive / "topology.cif"
            samples = []
            for index in range(count):
                # The worker archives the trajectory as XTC, and independently
                # materializes frame 0 and the representative as CIFs.
                structure = path if index == selected_index else (
                    topology if index == 0 and topology.is_file() else None
                )
                status = frames[index]
                if status == "not_checked":
                    metrics = ()
                elif status in {"passed", "rejected"}:
                    metrics = (Metric("physicality_passed", status == "passed", "boolean"),)
                else:
                    raise ValueError(f"Unknown BioEmu2 physicality status {status!r}")
                # Request/propagation seeds govern an entire trajectory, not
                # independently identified frames; request.json retains them.
                samples.append(SamplePrediction(SampleKey(f"frame:{index}"), structure, metrics))
            predictions.append(StatePrediction(state, tuple(samples), samples[selected_index].key))
        return scores, tuple(predictions)
