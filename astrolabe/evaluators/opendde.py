from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.evaluation_conditions import CoreFeature, CovalentBond
from astrolabe.core.folding_input import CoreInput, Ligand, ProteinChain, RnaChain
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    CoreExecution, CoreInputField, EvaluatorContract, SampleKey, SamplePrediction,
    StatePrediction, UnsupportedCondition,
)
from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    StaticFileArtifactCache,
    preparation_reuse_enabled,
)
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)
from astrolabe.evaluators.wrappers.opendde import (
    OpenDDEPreparedInput,
    OpenDDERunner,
    collect_opendde_outputs,
    write_opendde_input,
)


class OpenDDEEvaluator(Evaluator):
    _staged_evaluation = True
    core_contract = EvaluatorContract(
        conditions=frozenset({CoreFeature.BOND, CoreFeature.CYCLIC_BOND}),
        execution=CoreExecution.MIXED,
        inputs=frozenset({
            CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA,
            CoreInputField.SMILES, CoreInputField.CCD, CoreInputField.MODIFICATION,
            CoreInputField.UNPAIRED_MSA, CoreInputField.PAIRED_MSA, CoreInputField.LEGACY_BONDS,
        }),
    )

    def _project_core_condition(self, state: str, fold: CoreInput, value) -> CoreInput:
        if not isinstance(value, CovalentBond):
            return super()._project_core_condition(state, fold, value)
        if value.order not in (None, "single"):
            raise UnsupportedCondition("OpenDDE covalent_bonds does not encode an explicit non-single bond order")
        for endpoint in (value.first, value.second):
            chains = [chain for chain in fold.chains if chain.id == endpoint.chain_id]
            if len(chains) != 1:
                raise UnsupportedCondition(f"OpenDDE bond needs one present chain {endpoint.chain_id!r}")
            chain = chains[0]
            size = (1 if chain.smiles else len(chain.ccd_ids or ())) if isinstance(chain, Ligand) else len(chain.sequence)
            if endpoint.residue_index > size:
                raise UnsupportedCondition(f"OpenDDE bond endpoint {endpoint!r} is outside the chain")
        pair = (value.first.as_triple(), value.second.as_triple())
        existing = tuple(fold.bonded_atom_pairs or ())
        if any({tuple(a), tuple(b)} == set(pair) for a, b in existing):
            return fold
        return replace(fold, bonded_atom_pairs=(*existing, pair))

    def _evaluate_core_projected(self, inputs, runtime_config):
        for fold in inputs.values():
            if fold.bonded_atom_pair_meta:
                raise UnsupportedCondition("OpenDDE does not consume legacy bond metadata")
            for chain in fold.chains:
                unpaired = getattr(chain, "unpaired_msa", None)
                paired = getattr(chain, "paired_msa", None)
                if not (unpaired or paired):
                    continue
                protein = isinstance(chain, ProteinChain)
                rna_unpaired = isinstance(chain, RnaChain) and self.model_runner.use_rna_msa and not paired
                if not self.model_runner.use_msa or not (protein or rna_unpaired) or len(chain.sequence) <= 4:
                    raise UnsupportedCondition("OpenDDE skips this chain's MSA with the selected input or runtime flags")
        with self._stage_span("prepare"):
            prepared = self.prepare_input(inputs, runtime_config)
        with self._stage_span("infer"):
            output = self.run_function(prepared)
        with self._stage_span("postprocess"):
            return self.prepare_output(output, inputs, runtime_config, core=True)

    def __init__(self, model_runner: OpenDDERunner, output_dir: Path):
        self.model_runner = model_runner
        self.output_dir = Path(output_dir)
        execution = {"daemon": CoreExecution.DAEMON, "subprocess": CoreExecution.EXTERNAL}.get(
            getattr(model_runner, "execution_mode", None), CoreExecution.MIXED,
        )
        self.core_contract = replace(self.core_contract, execution=execution)
        self._artifact_cache = StaticFileArtifactCache()
        self._preparation_cache = PreparationCache(max_entries=64, max_bytes=8 * 1024 * 1024)

    def preparation_cache_stats(self):
        return {
            "enabled": preparation_reuse_enabled(),
            "artifacts": self._artifact_cache.stats(),
            "preparation": self._preparation_cache.stats(),
        }

    def prepare_input(self, inputs, runtime_config):
        runtime_ctx = resolve_runtime_context()
        step = int(runtime_ctx.current_run_state.step or 0)
        sequence_dir = Path(runtime_ctx.runtime_resources.out_dir) / "sequences" / "opendde"
        prepared: dict[str, OpenDDEPreparedInput] = {}
        include_msa_paths = bool(
            getattr(self.model_runner, "use_msa", False)
            or getattr(self.model_runner, "use_template", False)
            or getattr(self.model_runner, "use_rna_msa", False)
        )
        for oligo_name, cplx_input in inputs.items():
            job_name = f"step_{step:03d}_{oligo_name}"
            prepared[oligo_name] = write_opendde_input(
                cplx_input,
                oligo_name=oligo_name,
                job_name=job_name,
                input_dir=sequence_dir,
                output_dir=self.output_dir,
                include_msa_paths=include_msa_paths,
                use_template=bool(getattr(self.model_runner, "use_template", False)),
                artifact_cache=self._artifact_cache,
            )
        return prepared

    def run_function(self, input_feat):
        result = {}
        for name, prepared in input_feat.items():
            actual_dir = self.model_runner.run_inference(
                input_json=prepared.json_path,
                out_dir=prepared.output_dir,
            )
            result[name] = replace(prepared, output_dir=actual_dir) if actual_dir is not None else prepared
        return result

    def prepare_output(self, output, inputs, runtime_config, *, core=False):
        out_dir = resolve_runtime_context().runtime_resources.out_dir
        structures_dir = structure_directory(out_dir, getattr(self, "alias", None))
        plddt: dict[str, list[Any]] = {}
        ptm: dict[str, list[float]] = {}
        iptm: dict[str, list[float]] = {}
        pde: dict[str, list[float]] = {}
        complex_paths: dict[str, Path] = {}
        per_proto_scores = defaultdict(list)
        chain_pair_scores: dict[str, dict[str, list[Any]]] = {}

        predictions = []
        items = list(output.items())
        # Independent per-oligo native output parsing/translation runs
        # concurrently; the aggregation below preserves the input order.
        collected_outputs = self._parallel_map(
            lambda item: collect_opendde_outputs(item[1], structures_dir=structures_dir, core=core),
            items,
        )
        for (oligo_name, prepared), collected in zip(items, collected_outputs):
            if core:
                samples = tuple(SamplePrediction(SampleKey(native_id, seed), path, metrics)
                                for seed, native_id, path, metrics in collected["native_samples"])
                predictions.append(StatePrediction(oligo_name, samples, samples[0].key))
            project_structure(collected["complex_path"], out_dir, getattr(self, "alias", None))
            plddt[oligo_name] = collected["plddt"]
            if collected["ptm"] is not None:
                ptm[oligo_name] = collected["ptm"]
            if collected["iptm"] is not None:
                iptm[oligo_name] = collected["iptm"]
            if collected["pde"] is not None:
                pde[oligo_name] = collected["pde"]
            complex_paths[oligo_name] = collected["complex_path"]
            for proto, values in (collected["per_proto_scores"] or {}).items():
                per_proto_scores[proto].extend(values)
            if collected["chain_pair_scores"]:
                chain_pair_scores[oligo_name] = collected["chain_pair_scores"]

        overall_metrics: dict[str, dict[str, list[Any]] | None] = {
            "plddt": {
                oligo: Scores._maybe_scale_unit_interval_list(values)
                for oligo, values in plddt.items()
            },
        }
        overall_units: dict[str, str] = {}
        if plddt:
            overall_units["plddt"] = "fraction"
        if ptm:
            overall_metrics["ptm"] = ptm
            overall_units["ptm"] = "fraction"
        if iptm:
            overall_metrics["iptm"] = iptm
            overall_units["iptm"] = "fraction"
        if pde:
            overall_metrics["pde"] = pde
            overall_units["pde"] = "angstrom"
        protomer_plddt = {
            proto: Scores._maybe_scale_unit_interval_list(values)
            for proto, values in per_proto_scores.items()
        }
        scores = Scores(
            names=list(output.keys()),
            overall=OverallScores(
                metrics=overall_metrics,
                units=overall_units,
                chain_pair_metrics=chain_pair_scores or None,
            ),
            per_residue=PerResidueScores(
                protomer_plddt=protomer_plddt or None,
                units={"plddt": "fraction"} if protomer_plddt else {},
            ),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures=complex_paths),
        )
        return (scores, tuple(predictions)) if core else scores
