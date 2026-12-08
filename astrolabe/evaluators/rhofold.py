import atexit
import logging
import os
import shutil
import tempfile
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from astrolabe.core.folding_input import Input, RnaChain

try:
    from alphafold3.common.folding_input import RnaChain as AF3RnaChain
except ModuleNotFoundError:  # pragma: no cover
    AF3RnaChain = None

RnaChainTypes = (RnaChain,) if AF3RnaChain is None else (RnaChain, AF3RnaChain)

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
)
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.utils import shutdown_model_handles
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)
from astrolabe.core.runtime_context import resolve_runtime_context
from rhofold.data.balstn import BLASTN
from rhofold.model.rna_fm.data import get_rna_fm_token
from rhofold.utils import save_ss2ct
from rhofold.utils.alphabet import get_features, get_msa_feature


class RhoFoldEvaluator(Evaluator):
    """
    Evaluator for RhoFold.
    """

    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.MIXED, frozenset({CoreInputField.RNA})
    )

    def __init__(self, model_runner, output_dir, config):
        self.config = config or {}
        daemon = getattr(model_runner, "native_daemon", False)
        parent_device = "cpu" if daemon else config.device
        self.model_runner = model_runner.to(parent_device)
        self.output_dir = Path(output_dir)
        self.core_contract = replace(
            self.core_contract, execution=CoreExecution.DAEMON if daemon else CoreExecution.LOCAL
        )

    def shutdown(self) -> None:
        shutdown_model_handles(self.model_runner)

    def prepare_output(self, output, inputs, runtime_config, *, core=False):
        step = runtime_config.get("step", 0)
        plddt = {}
        complex_paths = {}
        predictions = []
        out_dir = resolve_runtime_context().runtime_resources.out_dir
        structure_dir = structure_directory(out_dir, getattr(self, "alias", None))
        for oligo_name, input in inputs.items():
            oligo_output = output[oligo_name]
            jobname = f"step_{step:03d}_{oligo_name}"
            raw_result_dir = self.output_dir / jobname
            os.makedirs(raw_result_dir, exist_ok=True)

            # Secondary structure, .ct format
            ss_prob_map = torch.sigmoid(oligo_output["ss"][0, 0]).data.cpu().numpy()
            ss_file = raw_result_dir / "ss.ct"
            save_ss2ct(ss_prob_map, input.chains[0].sequence, ss_file, threshold=0.5)

            # Dist prob map & Secondary structure prob map, .npz format
            npz_file = raw_result_dir / "results.npz"
            raw_metrics = {
                "dist_n": torch.softmax(oligo_output["n"].squeeze(0), dim=0).data.cpu().numpy(),
                "dist_p": torch.softmax(oligo_output["p"].squeeze(0), dim=0).data.cpu().numpy(),
                "dist_c": torch.softmax(oligo_output["c4_"].squeeze(0), dim=0).data.cpu().numpy(),
                "ss_prob_map": ss_prob_map,
                "plddt": oligo_output["plddt"][0].data.cpu().numpy(),
            }
            np.savez_compressed(npz_file, **raw_metrics)
            plddt[oligo_name] = oligo_output["plddt"][0].data.cpu().numpy().tolist()
            # Save the prediction
            unrelaxed_model = raw_result_dir / f"{jobname}_model.pdb"

            # The last cords prediction
            node_cords_pred = oligo_output["cord_tns_pred"][-1].squeeze(0)
            export_arguments = {
                "sequence": input.chains[0].sequence,
                "coordinates": node_cords_pred.data.cpu().numpy(),
                "path": unrelaxed_model,
                "chain_id": None,
                "confidence": oligo_output["plddt"][0].data.cpu().numpy(),
            }
            if hasattr(self.model_runner, "export_pdb_file"):
                self.model_runner.export_pdb_file(**export_arguments)
            else:
                self.model_runner.structure_module.converter.export_pdb_file(
                    **export_arguments
                )
            final_model = structure_dir / f"{jobname}_model.pdb"
            original_model = final_model

            # Amber relaxation
            if self.config.relax_steps is not None:
                relax_steps = int(self.config.relax_steps)
                if relax_steps > 0:
                    try:
                        from rhofold.relax.relax import AmberRelaxation
                    except ModuleNotFoundError as exc:
                        raise RuntimeError(
                            "RhoFold relaxation requires OpenMM; install the optional OpenMM "
                            "dependency or set evaluator.rhofold.relax_steps=0."
                        ) from exc
                    amber_relax = AmberRelaxation(
                        max_iterations=relax_steps, logger=logging.getLogger("rhofold")
                    )
                    relaxed_model = raw_result_dir / f"relaxed_{relax_steps}_model.pdb"
                    amber_relax.process(unrelaxed_model, relaxed_model)

                    shutil.copy2(relaxed_model, final_model)
                    original_model = unrelaxed_model
                else:
                    shutil.copy2(unrelaxed_model, final_model)
            else:
                shutil.copy2(unrelaxed_model, final_model)
            project_structure(final_model, out_dir, getattr(self, "alias", None))
            complex_paths[oligo_name] = final_model
            if core:
                chain = input.chains[0]
                labels = tuple(CoordinateLabel(chain.id, i) for i in range(1, len(chain.sequence) + 1))
                metrics = []
                for name, values in raw_metrics.items():
                    # pLDDTHead returns (local [batch, residue], global [batch]).
                    # This adapter runs one chain per native call; the raw NPZ
                    # keeps the original batch dimension for compatibility.
                    if name == "plddt" and values.ndim == 2 and values.shape[0] == 1:
                        values = values[0]
                    axes = tuple(
                        Axis("distance_bin") if name.startswith("dist_") and index == 0
                        else Axis("residue", labels if size == len(labels) else None)
                        for index, size in enumerate(values.shape)
                    )
                    metrics.append(Metric(name, values, "fraction", axes))
                key = SampleKey("prediction")
                # Neural scores refer to the original coordinates, not the
                # potentially Amber-relaxed Scores representative.
                path = original_model if original_model.is_file() else None
                sample = SamplePrediction(key, path, tuple(metrics))
                predictions.append(StatePrediction(oligo_name, (sample,), key))
        names = list(inputs.keys())
        overall_plddt = {}
        per_residue_plddt = {}
        protomer_plddt = {}
        for oligo_name, values in plddt.items():
            series = Scores._maybe_scale_unit_interval_list(
                values if isinstance(values, list) else [values]
            )
            ranks = {np.ndim(value) for value in series if value is not None}
            if ranks == {1}:
                per_residue_plddt[oligo_name] = series
                protomer_plddt[oligo_name] = series
            else:
                overall_plddt[oligo_name] = series
                protomer_plddt[oligo_name] = [np.asarray(series, dtype=float)]
        overall_metrics = {"plddt": overall_plddt} if overall_plddt else {}
        overall_units = {"plddt": "fraction"} if overall_plddt else {}
        per_residue_metrics = {"plddt": per_residue_plddt} if per_residue_plddt or not overall_plddt else {}
        per_residue_units = {"plddt": "fraction"} if (per_residue_plddt or protomer_plddt) else {}
        scores = Scores(
            names=names,
            overall=OverallScores(metrics=overall_metrics, units=overall_units),
            per_residue=PerResidueScores(
                metrics=per_residue_metrics,
                units=per_residue_units,
                protomer_plddt=protomer_plddt or None,
            ),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures=complex_paths),
            availability={
                (metric, name): "unsupported"
                for name in names
                for metric in ("ptm", "iptm", "pae", "pde")
            },
        )
        return (scores, tuple(predictions)) if core else scores

    def _evaluate_core_projected(self, inputs, runtime_config):
        if any(Path(state).name != state or "\\" in state or "\x00" in state for state in inputs):
            raise ValueError("RhoFold Core state must be usable as a single file name")
        prepared = self.prepare_input(inputs, runtime_config)
        output = self.run_function(prepared)
        return self.prepare_output(output, inputs, runtime_config, core=True)

    def prepare_input(self, inputs: dict[str, Input], runtime_config=None):
        result = {}
        step = runtime_config.get("step", 0)
        for oligo_name, input in inputs.items():
            if len(input.chains) > 1:
                raise ValueError(
                    "RhoFold currently only supports single RNA chains, got multiple chains."
                )
            sequence = [
                chain.sequence for chain in input.chains if isinstance(chain, RnaChainTypes)
            ]
            if not sequence:
                raise ValueError(f"RhoFold input {oligo_name!r} does not contain an RNA chain.")

            tmp_file = tempfile.NamedTemporaryFile(
                mode="w", suffix=".a3m", delete=False
            )
            tmp_file.write(f">{oligo_name}\n{sequence[0]}\n")
            tmp_file.flush()
            atexit.register(os.unlink, tmp_file.name)

            # self.get_blast(tmp_file)
            msa_tokens = get_msa_feature(msa_path=tmp_file.name, msa_depth=128)
            rna_fm_tokens = get_rna_fm_token(
                tmp_file.name,
            )

            result[oligo_name] = {
                "seq": sequence[0],
                "tokens": msa_tokens.unsqueeze(0),
                "rna_fm_tokens": rna_fm_tokens.unsqueeze(0),
            }
        return result

    def get_blast(self, input_fas, output_msa_path=None):
        databases = [
            f"{self.config.database_dpath}/rnacentral.fasta",
            f"{self.config.database_dpath}/nt",
        ]
        blast = BLASTN(binary_dpath=self.config.binary_dpath, databases=databases)
        blast.query(
            self.config.input_fas, output_msa_path, logging.getLogger("rhofold")
        )

    def run_function(self, input_feat):
        result = {}
        with torch.no_grad():
            for oligo_name, feat in input_feat.items():
                model_arguments = {
                    "tokens": feat["tokens"].to(self.config.device),
                    "rna_fm_tokens": feat["rna_fm_tokens"].to(self.config.device),
                    "seq": feat["seq"],
                }
                if hasattr(self.model_runner, "forward"):
                    result[oligo_name] = self.model_runner.forward(**model_arguments)
                else:
                    result[oligo_name] = self.model_runner(**model_arguments)[-1]
        return result
