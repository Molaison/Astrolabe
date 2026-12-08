"""RNA adapters with explicit per-backend topology capabilities."""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
import importlib
import json
import os
from pathlib import Path
import string
import tempfile
from typing import Any

from astrolabe.core.evaluation_conditions import CoreFeature, CyclicEncoding, RNASecondaryStructure
from astrolabe.core.folding_input import CoreInput, RnaChain
from astrolabe.evaluators.base import Evaluator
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
    UnsupportedCondition,
)


from astrolabe.evaluators.rna_backend_catalog import RNA_BACKENDS, RnaBackend


@dataclass(frozen=True, slots=True, kw_only=True)
class _ProjectedRNAInput(CoreInput):
    topology: str | None = None
    secondary_structure: RNASecondaryStructure | None = None


def _projected_rna_input(fold):
    if isinstance(fold, _ProjectedRNAInput):
        return fold
    return _ProjectedRNAInput(**{field.name: getattr(fold, field.name) for field in fields(CoreInput)})


def _host_only(value: Any) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _host_only(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _host_only(item)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _host_only(getattr(value, field.name))
    elif hasattr(value, "device") and hasattr(value, "detach"):
        if str(value.device) != "cpu":
            raise RuntimeError("RNA execute must complete device-to-host transfer")


def _backend_kernel(settings: dict):
    from astrolabe.runtime import model_execution

    name = settings["backend"]
    spec = RNA_BACKENDS[name]
    device = str(settings.get("device", "cuda:0"))
    native_stages = getattr(model_execution, "EvaluatorStages", None)
    if native_stages is None and os.environ.get("ASTROLABE_RESOURCE_SOCKET"):
        raise RuntimeError(
            "RNA evaluators require the staged model runtime when a resource "
            "broker is active. The legacy runtime cannot admit stages separately."
        )

    def prepare_loader(raw_settings):
        module = importlib.import_module(
            f"astrolabe.evaluators.wrappers.{name}"
        )
        options = {
            key: value for key, value in raw_settings.items()
            if key not in {"_initial_random_state", "_provider_request"}
        }
        return getattr(module, spec.class_name)(options)

    def place_loader(backend):
        backend.place(device)

        def execute(prepared):
            result = backend.execute(prepared)
            _host_only(result)
            return result

        if native_stages is not None:
            infer = native_stages(
                prepare=backend.prepare,
                execute=execute,
                finalize=backend.finalize,
                resource="cpu" if device == "cpu" else "gpu",
                prepare_resource="cpu",
                finalize_resource="cpu",
            )
        else:
            def infer(request):
                return backend.finalize(execute(backend.prepare(request)))

        return infer, {
            "backend": name,
            "device": device,
            "upstream_source": spec.source,
            "adapter_source_revision": spec.revision,
            "experimental_multichain_available": spec.experimental_multichain,
            "stage_contract": (
                "native_cpu_device_cpu" if native_stages is not None
                else "serial_cpu_device_cpu"
            ),
        }

    if native_stages is not None:
        from astrolabe.runtime.loading import StagedLoader

        loader = StagedLoader(prepare_loader, place_loader)
    else:
        def loader(raw_settings):
            return place_loader(prepare_loader(raw_settings))

    return model_execution.kernel_handler(settings, loader, torch_device=device)


class RnaEvaluator(Evaluator):
    """Validate requests before starting an isolated, lazily loaded backend."""

    _staged_evaluation = True
    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.DAEMON, frozenset({CoreInputField.RNA})
    )

    def __init__(self, backend: str, output_dir, settings: dict):
        if backend not in RNA_BACKENDS:
            raise ValueError(f"Unknown RNA backend {backend!r}")
        self.backend = backend
        self.settings = dict(settings)
        self.settings["backend"] = backend
        if backend == "zfold":
            # LM mode reads an SS file for compatibility but only feeds the LM
            # matrix to native inference. Only "both" uses the SS matrix.
            conditions = (
                frozenset({CoreFeature.RNA_SECONDARY_STRUCTURE})
                if self.settings.get("stru_feat_type") == "both" else frozenset()
            )
            self.core_contract = replace(
                self.core_contract, conditions=conditions,
                inputs=self.core_contract.inputs | {CoreInputField.UNPAIRED_MSA},
            )
        elif backend == "rnabpflow":
            self.core_contract = replace(
                self.core_contract, conditions=frozenset({CoreFeature.RNA_SECONDARY_STRUCTURE}),
            )
        elif backend == "numonomer":
            self.core_contract = replace(
                self.core_contract, conditions=frozenset({CoreFeature.CYCLIC_ENCODING}),
            )
        self.multichain_mode = self.settings.setdefault("multichain_mode", "reject")
        if self.multichain_mode not in {"reject", "experimental"}:
            raise ValueError("RNA multichain_mode must be 'reject' or 'experimental'")
        if self.multichain_mode == "experimental" and not RNA_BACKENDS[backend].experimental_multichain:
            raise ValueError(
                f"{backend} has no implemented multichain mode: "
                f"{RNA_BACKENDS[backend].multichain_limitation}"
            )
        self.output_dir = Path(output_dir).resolve()
        self.model_runner = None
        self._client_options = {}
        for key, option in (
            ("execution_python_bin", "python_bin"),
            ("execution_cwd", "cwd"),
            ("execution_env", "env"),
            ("execution_request_timeout", "request_timeout"),
            ("execution_max_frame_bytes", "max_frame_bytes"),
        ):
            if key in self.settings:
                self._client_options[option] = self.settings.pop(key)
        mode = self.settings.pop("execution_mode", "daemon")
        legacy_mode = self.settings.pop("execution", mode)
        if mode != "daemon" or legacy_mode != "daemon":
            raise ValueError("RNA backends require execution_mode=daemon for import isolation")
        device = str(self.settings.setdefault("device", "cuda:0"))
        if device != "cpu" and not (
            device.startswith("cuda:") and device[5:].isdigit()
        ):
            raise ValueError("RNA device must be 'cpu' or an explicit 'cuda:N'")

    def _runner(self):
        if self.model_runner is None:
            from astrolabe.runtime.model_execution import NativeModelClient

            self.model_runner = NativeModelClient(
                self.backend,
                "astrolabe.evaluators.rna:_backend_kernel",
                self.settings,
                max_pending=1,
                **self._client_options,
            )
        return self.model_runner

    def _project_core_condition(self, state, fold, value):
        if isinstance(value, CyclicEncoding) and self.backend == "numonomer":
            if (len(fold.chains) != 1 or tuple(value.chain_ids) != (fold.chains[0].id,)
                    or value.relative_patches):
                raise UnsupportedCondition("NUMonomer circular topology requires one full chain and no offset patches")
            return replace(_projected_rna_input(fold), topology="circular")
        if not isinstance(value, RNASecondaryStructure) or self.backend not in {"rnabpflow", "zfold"}:
            raise UnsupportedCondition("no RNA secondary structure projection is implemented by this backend")
        if getattr(fold, "secondary_structure", None) is not None:
            raise ValueError(f"{state}: supply one RNA secondary structure condition")
        if (tuple(chain.id for chain in fold.chains) != value.chain_ids
                or any(not isinstance(chain, RnaChain) for chain in fold.chains)):
            raise UnsupportedCondition("secondary structure chain order must match the complete RNA input")
        if value.dot_bracket is not None:
            if [len(strand) for strand in value.dot_bracket.split("+")] != [
                len(chain.sequence) for chain in fold.chains
            ]:
                raise ValueError(f"{state}: dot bracket strand lengths differ from RNA sequence lengths")
        for path in value.paths:
            if not path.is_file():
                raise FileNotFoundError(f"{state}: RNA secondary structure file not found: {path}")
        if self.backend == "zfold":
            if len(fold.chains) != 1 or len(value.paths) > 1:
                raise UnsupportedCondition("Zfold requires one RNA chain and one secondary structure source")
            if self.settings.get("ss_path") or self.settings.get("ss_file"):
                raise ValueError(f"{state}: Core secondary structure conflicts with configured Zfold ss_path/ss_file")
        else:
            if any(self.settings.get(key) is not None for key in (
                "conditioning_dot_bracket", "map_paths", "conditioning_path"
            )) or self.settings.get("use_target_dot_bracket"):
                raise ValueError(f"{state}: Core secondary structure conflicts with configured RNAbpFlow conditioning")
            if value.paths and (value.format != "npy" or len(value.paths) > 3):
                raise UnsupportedCondition("RNAbpFlow accepts one to three NPY conditioning maps or inline dot bracket")
        return replace(_projected_rna_input(fold), secondary_structure=value)

    def prepare_input(self, inputs, runtime_config=None):
        if not inputs:
            raise ValueError("RNA evaluation requires at least one input")
        validated = {}
        for name, folding_input in inputs.items():
            chains = folding_input.chains
            if not chains:
                raise ValueError("RNA evaluation requires at least one RNA chain")
            multichain = len(chains) > 1
            if multichain and self.multichain_mode != "experimental":
                spec = RNA_BACKENDS[self.backend]
                detail = (
                    "Set multichain_mode: experimental to opt into a chain-aware "
                    "adaptation of monomer-trained weights; oligomer accuracy is unvalidated."
                    if spec.experimental_multichain else spec.multichain_limitation
                )
                raise ValueError(
                    f"{self.backend} accepts a single RNA chain in this mode, "
                    f"not oligomer {name!r}. {detail}"
                )
            ordered_chains, identifiers = [], set()
            for chain in chains:
                native_rna = (
                    type(chain).__name__ == "RnaChain"
                    and type(chain).__module__ == "alphafold3.common.folding_input"
                )
                if not isinstance(chain, RnaChain) and not native_rna:
                    raise ValueError(f"{self.backend} requires RNA chains only")
                sequence = str(chain.sequence).upper()
                if not sequence or set(sequence) - set("ACGU"):
                    raise ValueError("RNA prediction requires an unmodified A/C/G/U sequence")
                if getattr(chain, "modifications", None):
                    raise ValueError("Modified RNA is not supported by this adapter")
                identifier = str(chain.id)
                if multichain and (
                    len(identifier) != 1 or identifier not in string.ascii_letters + string.digits
                    or identifier in identifiers
                ):
                    raise ValueError("RNA multichain inputs require unique single-character chain IDs")
                identifiers.add(identifier)
                ordered_chains.append({"chain_id": identifier, "sequence": sequence})
            if (
                getattr(folding_input, "bonded_atom_pairs", None)
                or getattr(folding_input, "cyclic_chain_ids", None)
                or getattr(folding_input, "cyclic_relative_patches", None)
            ):
                raise ValueError("RNA adapters currently support linear, unbonded chains")
            seeds = list(folding_input.rng_seeds)
            if len(seeds) != 1:
                raise ValueError("RNA adapters require exactly one input seed per evaluation")
            validated[str(name)] = {
                "name": str(name),
                "seed": int(seeds[0]),
                **({"chains": ordered_chains} if multichain else ordered_chains[0]),
            }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        step = int((runtime_config or {}).get("step", 0))
        for request in validated.values():
            request["output_dir"] = tempfile.mkdtemp(
                prefix=f"step_{step:06d}_", dir=self.output_dir
            )
        return validated

    def run_function(self, input_feat):
        runner = self._runner()
        return {
            name: {"request": request, "prediction": runner.request(request)}
            for name, request in input_feat.items()
        }

    def prepare_output(self, output, inputs, runtime_config=None):
        import numpy as np

        from astrolabe.evaluators.scores import (
            OverallScores,
            PerResidueScores,
            ResiduePairScores,
            ScoreArtifacts,
            Scores,
        )

        structures, confidence, per_proto = {}, {}, {}
        for name, item in output.items():
            request, prediction = item["request"], item["prediction"]
            path = Path(prediction["structure_path"]).resolve()
            root = Path(request["output_dir"]).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"{self.backend} did not produce a request-local structure")
            structures[name] = path
            plddt = prediction.get("plddt")
            if plddt is not None:
                values = np.asarray(plddt, dtype=float)
                chains = request.get("chains", [request])
                lengths = [len(chain["sequence"]) for chain in chains]
                if values.shape != (sum(lengths),) or not np.isfinite(values).all():
                    raise ValueError(f"{self.backend} returned invalid per-residue confidence")
                # Scores stores a full assembly array per sample.
                confidence[name] = [values]
                if len(chains) == 1:
                    per_proto[name] = [values]
                else:
                    # Astrolabe oligomer names encode protomer occurrences (AAB).
                    # Physical chain IDs, in contrast, identify distinct copies.
                    protomers = inputs[name].name
                    if len(protomers) == len(chains):
                        offset = 0
                        for protomer, length in zip(protomers, lengths):
                            per_proto.setdefault(protomer, []).append(values[offset:offset + length])
                            offset += length
            receipt = {
                "backend": self.backend,
                "request": request,
                "owner": self.model_runner.metadata,
                "structure_path": str(path),
                "artifacts": prediction.get("artifacts", {}),
                "metadata": prediction.get("metadata", {}),
                "confidence_available": plddt is not None,
            }
            (root / "astrolabe_prediction.json").write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
        names = list(output)
        scaled_confidence = {
            name: Scores._maybe_scale_unit_interval_list(values)
            for name, values in confidence.items()
        }
        scaled_per_proto = {
            proto: Scores._maybe_scale_unit_interval_list(values)
            for proto, values in per_proto.items()
        }
        availability = {
            (metric, name): "unsupported"
            for name in names
            for metric in ("ptm", "iptm", "pae", "pde")
        }
        for name in names:
            if name not in scaled_confidence:
                availability[("plddt", name)] = "unsupported"
        return Scores(
            names=names,
            overall=OverallScores(),
            per_residue=PerResidueScores(
                metrics={"plddt": scaled_confidence},
                units={"plddt": "fraction"} if (scaled_confidence or scaled_per_proto) else {},
                protomer_plddt=scaled_per_proto or None,
            ),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures=structures),
            availability=availability,
        )

    def _prepare_core_inputs(self, inputs, runtime_config):
        prepared = self.prepare_input(inputs, runtime_config)
        for state, request in prepared.items():
            fold = inputs[state]
            directory = Path(request["output_dir"])
            if getattr(fold, "topology", None) == "circular":
                request["topology"] = "circular"
            if self.backend == "zfold" and fold.chains[0].unpaired_msa:
                if self.settings.get("msa_path"):
                    raise ValueError(f"{state}: Core RNA MSA conflicts with configured Zfold msa_path")
                msa_path = directory / "core.a3m"
                msa_path.write_text(fold.chains[0].unpaired_msa)
                request.update(msa_path=str(msa_path), msa_mode="file")
            secondary = getattr(fold, "secondary_structure", None)
            if secondary is None:
                continue
            if self.backend == "zfold":
                if secondary.dot_bracket is not None:
                    ss_path = directory / "core.dbn"
                    ss_path.write_text(secondary.dot_bracket + "\n")
                    request.update(ss_path=str(ss_path), ss_fmt="dot_bracket")
                else:
                    request.update(
                        ss_path=str(secondary.paths[0].resolve()), ss_fmt=secondary.format
                    )
            elif secondary.dot_bracket is not None:
                request["conditioning_dot_bracket"] = secondary.dot_bracket
            else:
                request["map_paths"] = [str(path.resolve()) for path in secondary.paths]
        return prepared

    def _evaluate_core_projected(self, inputs, runtime_config):
        prepared = self._prepare_core_inputs(inputs, runtime_config)
        output = self.run_function(prepared)
        scores = self.prepare_output(output, inputs, runtime_config)
        predictions = tuple(
            self._core_prediction(name, item, scores) for name, item in output.items()
        )
        return scores, predictions

    def _core_prediction(self, name, item, scores):
        request, prediction = item["request"], item["prediction"]
        path = scores.complex_paths[name]
        metadata = prediction.get("metadata", {})
        if self.backend == "rnabpflow":
            root = Path(request["output_dir"]).resolve()
            sample_paths = prediction["artifacts"]["sample_paths"]
            seeds = metadata["sample_seeds"]
            selected_index = metadata["selected_sample"]
            if (len(sample_paths) != len(seeds)
                    or metadata["samples_per_sequence"] != len(sample_paths)
                    or not 0 <= selected_index < len(sample_paths)
                    or Path(sample_paths[selected_index]).resolve() != path):
                raise ValueError("RNAbpFlow sample and selection receipts disagree")
            samples = []
            for index, (sample_path, seed) in enumerate(zip(sample_paths, seeds)):
                structure = Path(sample_path).resolve()
                if not structure.is_relative_to(root):
                    raise ValueError("RNAbpFlow sample path is not request-local")
                if not structure.is_file() or structure.stat().st_size == 0:
                    structure = None
                samples.append(SamplePrediction(SampleKey(f"Sample_{index}", seed), structure))
            return StatePrediction(name, tuple(samples), samples[selected_index].key)

        metrics = ()
        if self.backend == "numonomer":
            key = SampleKey(f"recycle:{metadata['selected_recycle']}", metadata["seed"])
            if name in scores.plddt:
                labels = tuple(
                    CoordinateLabel(chain["chain_id"], residue_index)
                    for chain in request.get("chains", [request])
                    for residue_index in range(1, len(chain["sequence"]) + 1)
                )
                metrics = (Metric(
                    "plddt", prediction["plddt"], "percent", (Axis("residue", labels),)
                ),)
            elif metadata.get("confidence_prefix"):
                # The adapter explicitly declines to publish this as full
                # length pLDDT. Keep the native, incomplete metric separate.
                metrics = (Metric(
                    "plddt_prefix", metadata["confidence_prefix"], "percent", (Axis("residue"),)
                ),)
        else:
            # DRfold2 and Zfold export one refined/folded result. Their model
            # seeds do not identify the final CPU refinement's random stream.
            key = SampleKey(path.stem)
        return StatePrediction(name, (SamplePrediction(key, path, metrics),), key)

    def shutdown(self):
        if self.model_runner is not None:
            self.model_runner.shutdown()
            self.model_runner = None
