from __future__ import annotations

import glob
import io
import json
import logging
import pathlib
import re
from collections import defaultdict
from dataclasses import replace

import numpy as np
import omegaconf
from Bio import PDB as PDB

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.evaluation_conditions import AtomRef, CoreFeature, CovalentBond, CyclicBond, CyclicEncoding, FocusSites
from astrolabe.core.folding_input import CoreInput, Ligand, ProteinChain
from astrolabe.evaluators.async_io import get_default_writer, parallel_map_ordered, wait_for_path
from astrolabe.evaluators.runtime_stages import local_evaluator_guard
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    Axis, CoreExecution, CoreInputField, EvaluatorContract, Metric, SampleKey,
    SamplePrediction, StatePrediction, UnsupportedCondition,
)
from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    StaticFileArtifactCache,
    preparation_reuse_enabled,
    sha256_bytes,
)
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.utils import shutdown_model_handles
from astrolabe.evaluators.scores import OverallScores, PerResidueScores, ResiduePairScores, ScoreArtifacts, Scores
from astrolabe.evaluators.worker_pool import resolve_workers_per_gpu
from astrolabe.evaluators.wrappers.boltz import Boltz1Runner, cli, from_af3_to_boltz
from astrolabe.losses.structure_cache import load_biopdb_model_copy
from astrolabe.profiling.deep import deep_profile_scope
from astrolabe.profiling.stages import stage_span

if __name__ == "__main__":
    cli()


class _BoltzCorePocket(dict):
    """Projected protein pocket, before assigning Boltz input-chain IDs."""


def _boltz_core_sample(score_path, score, physical_chains):
    stem = score_path.stem
    if not re.fullmatch(r"confidence_.+_model_\d+", stem):
        return None
    native_id = stem.removeprefix("confidence_")
    path = score_path.with_name(f"{native_id}.cif")
    metrics = [
        Metric(field, float(score[field]), "angstrom" if field.endswith("pde") else "fraction")
        for field in ("ptm", "iptm", "ligand_iptm", "protein_iptm",
                      "complex_plddt", "complex_iplddt", "complex_pde", "complex_ipde")
        if field in score
    ]
    if "confidence_score" in score:
        metrics.append(Metric("ranking_score", float(score["confidence_score"]), "native"))
    from astrolabe.evaluators.boltz_samples import boltz1_sample_axis

    token_axis = boltz1_sample_axis(path, physical_chains)
    for field, axes, unit in (("plddt", (token_axis,), "fraction"),
                              ("pae", (token_axis, token_axis), "angstrom"),
                              ("pde", (token_axis, token_axis), "angstrom")):
        array_path = score_path.with_name(f"{field}_{native_id}.npz")
        if array_path.is_file():
            with np.load(array_path, allow_pickle=False) as archive:
                metrics.append(Metric("token_plddt" if field == "plddt" else field, archive[field], unit, axes))
    return SamplePrediction(SampleKey(native_id), path if path.is_file() else None, tuple(metrics))


class BoltzEvaluator(Evaluator):
    core_contract = EvaluatorContract(
        conditions=frozenset({CoreFeature.BOND, CoreFeature.CYCLIC_BOND,
                              CoreFeature.CYCLIC_ENCODING, CoreFeature.FOCUS}),
        execution=CoreExecution.MIXED,
        inputs=frozenset({
            CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA, CoreInputField.MODIFICATION,
            CoreInputField.SMILES, CoreInputField.CCD, CoreInputField.UNPAIRED_MSA,
            CoreInputField.LEGACY_BONDS, CoreInputField.LEGACY_CYCLIC_ENCODING,
        }),
    )

    def _project_core_condition(self, state: str, fold: CoreInput, value) -> CoreInput:
        chains = {chain.id: chain for chain in fold.chains}
        split_ligand = any(chain.smiles is None and len(chain.ccd_ids or ()) > 1 for chain in fold.ligands)
        if len(chains) != len(fold.chains) or split_ligand:
            raise UnsupportedCondition("Boltz constraints need a unique physical-to-native chain mapping")
        if isinstance(value, CovalentBond):
            if isinstance(value, CyclicBond) and value.target_distance is not None:
                raise UnsupportedCondition("Boltz-1 input bonds do not encode a target distance")
            if value.order not in (None, "single"):
                raise UnsupportedCondition("Boltz-1 input bond does not encode bond order other than single")
            for endpoint in (value.first, value.second):
                chain = chains.get(endpoint.chain_id)
                size = 1 if isinstance(chain, Ligand) else len(getattr(chain, "sequence", ""))
                if endpoint.residue_index > size:
                    raise UnsupportedCondition(f"Boltz bond endpoint {endpoint!r} is outside a present chain")
            pair = (value.first.as_triple(), value.second.as_triple())
            existing = tuple(fold.bonded_atom_pairs or ())
            if any({tuple(a), tuple(b)} == set(pair) for a, b in existing):
                return fold
            # The legacy converter normally infers cyclic encoding from an
            # N/C end bond. A typed atom bond requests topology only.
            meta = tuple(fold.bonded_atom_pair_meta or ())
            meta = (meta + (None,) * len(existing))[:len(existing)]
            return replace(fold, bonded_atom_pairs=(*existing, pair),
                           bonded_atom_pair_meta=(*meta, {"is_head_to_tail": (
                               value.is_head_to_tail if isinstance(value, CyclicBond) else False
                           )}))
        if isinstance(value, CyclicEncoding):
            self._validate_cyclic_patches(chains, value.relative_patches)
            patches = (*tuple(fold.cyclic_relative_patches or ()), *value.relative_patches)
            entries = [(patch.chain_id, rel.residue_i, rel.residue_j)
                       for patch in patches for rel in patch.offsets]
            if len(entries) != len(set(entries)):
                raise UnsupportedCondition("Boltz-1 cyclic relative offset would overwrite an existing entry")
            updates = tuple(dict.fromkeys([*(fold.cyclic_chain_ids or ()), *value.chain_ids]))
            if any(not isinstance(chains.get(cid), ProteinChain) for cid in updates):
                raise UnsupportedCondition("Boltz-1 cyclic wrapping requires present protein chains")
            if any(a.sequence == b.sequence and ((a.id in updates) != (b.id in updates))
                   for a in fold.protein_chains for b in fold.protein_chains):
                raise UnsupportedCondition("Boltz native entity grouping cannot assign different cyclic flags to identical sequences")
            return replace(fold, cyclic_chain_ids=updates or None, cyclic_relative_patches=patches or None)
        if isinstance(value, FocusSites):
            if value.max_distance != 6.0:
                raise UnsupportedCondition("Boltz-1 pocket constraints only preserve a 6.0 angstrom maximum")
            if fold.constraint_ir or len(value.partner_chains) != 1:
                raise UnsupportedCondition("Boltz-1 supports only one pocket with one explicit partner chain")
            binder = value.partner_chains[0]
            if binder not in chains:
                raise UnsupportedCondition(f"Boltz-1 pocket partner {binder!r} is absent")
            for site in value.sites:
                chain = chains.get(site.chain_id)
                if (isinstance(site, AtomRef) or not isinstance(chain, ProteinChain)
                        or site.residue_index > len(chain.sequence) or site.chain_id == binder):
                    raise UnsupportedCondition(f"Boltz-1 pocket site {site!r} is not a protein residue outside the binder")
            return replace(fold, constraint_ir=_BoltzCorePocket(
                binder=binder, contacts=tuple((site.chain_id, site.residue_index) for site in value.sites),
            ))
        return super()._project_core_condition(state, fold, value)

    def _validate_cyclic_patches(self, chains, patches):
        if not patches:
            return
        if getattr(self.model_runner, "supports_cyclic_relative_patches", False) is not True:
            raise UnsupportedCondition("Boltz-1 owner does not attest support for explicit relative offsets")
        for patch in patches:
            chain = chains.get(patch.chain_id)
            if not isinstance(chain, ProteinChain) or not patch.offsets or any(
                not (1 <= rel.residue_i <= len(chain.sequence) and 1 <= rel.residue_j <= len(chain.sequence))
                for rel in patch.offsets
            ):
                raise UnsupportedCondition(f"Boltz-1 invalid protein cyclic offsets for {patch.chain_id!r}")

    def _evaluate_core_projected(self, inputs, runtime_config):
        for fold in inputs.values():
            self._validate_cyclic_patches({chain.id: chain for chain in fold.chains}, fold.cyclic_relative_patches)
            if fold.bonded_atom_pair_meta and (
                len(fold.bonded_atom_pair_meta) > len(fold.bonded_atom_pairs or ())
                or any(meta is not None and (not isinstance(meta, dict) or set(meta) - {"is_head_to_tail"})
                       for meta in fold.bonded_atom_pair_meta)
            ):
                raise UnsupportedCondition("Boltz-1 only uses the legacy is_head_to_tail bond metadata")
            for chain in fold.chains:
                if not isinstance(chain, ProteinChain) and (
                    getattr(chain, "unpaired_msa", None) or getattr(chain, "paired_msa", None)
                    or getattr(chain, "modifications", None)
                ):
                    raise UnsupportedCondition("Boltz-1 adapter does not propagate RNA/DNA modifications or MSA")
        output = self.run_function(self.prepare_input(inputs, runtime_config, core=True))
        return self.prepare_output(output, inputs, runtime_config, core=True)

    def __init__(self, model_runner, output_dir):
        self.model_runner = model_runner
        self.output_dir = output_dir
        self._artifact_cache = StaticFileArtifactCache(env_var="ASTROLABE_BOLTZ_PREP_REUSE")
        self._prep_cache = PreparationCache(max_entries=512, max_bytes=16 * 1024 * 1024)
        self._prep_topology = None
        from astrolabe.evaluators.native_daemons import NativeBoltz1Runner

        if isinstance(model_runner, Boltz1Runner):
            execution = CoreExecution.LOCAL
        elif isinstance(model_runner, NativeBoltz1Runner):
            execution = CoreExecution.DAEMON
        else:
            execution = CoreExecution.MIXED
        self.core_contract = replace(self.core_contract, execution=execution)

    def preparation_cache_stats(self) -> dict:
        return {
            "enabled": preparation_reuse_enabled(),
            "artifacts": self._artifact_cache.stats(),
            "preparation": self._prep_cache.stats(),
        }

    def _workers_per_gpu(self) -> int:
        config = getattr(self.model_runner, "config", None)
        raw = config.get("workers_per_gpu") if isinstance(config, dict) else None
        return resolve_workers_per_gpu(raw)

    def _topology_signature(self, inputs, runtime_config) -> tuple:
        chains = []
        for oligo_name, cplx_input in inputs.items():
            for chain in cplx_input.chains:
                chains.append(
                    (
                        oligo_name,
                        str(getattr(chain, "id", "")),
                        type(chain).__name__,
                        len(getattr(chain, "sequence", "") or ""),
                        tuple(getattr(chain, "ccd_ids", ()) or ()),
                        getattr(chain, "smiles", None),
                        tuple(getattr(chain, "ptms", ()) or ()),
                    )
                )
            chains.append(
                (
                    oligo_name,
                    "topology",
                    tuple(getattr(cplx_input, "cyclic_chain_ids", ()) or ()),
                    tuple(getattr(cplx_input, "bonded_atom_pairs", ()) or ()),
                    tuple(getattr(cplx_input, "cyclic_relative_patches", ()) or ()),
                )
            )
        config = getattr(self.model_runner, "config", None)
        try:
            config_key = repr(sorted(config.items())) if isinstance(config, dict) else repr(config)
        except Exception:
            config_key = repr(type(config))
        return (tuple(chains), config_key)

    def _prepare_reuse_scope(self, inputs, runtime_config) -> None:
        signature = self._topology_signature(inputs, runtime_config)
        if signature != self._prep_topology:
            # Length, topology, ligand or configuration changes must never read
            # stale staged inputs or preparation entries.
            self._artifact_cache.clear()
            self._prep_cache.clear()
            self._prep_topology = signature

    def shutdown(self) -> None:
        shutdown_model_handles(self.model_runner)

    @local_evaluator_guard("boltz1", "model_runner")
    def run_function(self, input_feat):
        items = list(input_feat.items())
        requests = [
            (cplx_input["data"], cplx_input["out_dir"], bool(cplx_input.get("core", False)))
            for _, cplx_input in items
        ]
        workers = self._workers_per_gpu()
        use_pool = (
            workers > 1
            and len(items) > 1
            and callable(getattr(self.model_runner, "run_requests", None))
        )
        with deep_profile_scope("evaluator.infer", mode=None):
            with stage_span("evaluator", "queue_wait", alias="boltz"):
                if use_pool:
                    submitted = self.model_runner.run_requests(
                        requests, workers_per_gpu=workers,
                    )
                else:
                    submitted = None
            with stage_span("evaluator", "infer", alias="boltz"):
                if submitted is None:
                    for _, cplx_input in items:
                        run = self.model_runner.run_inference
                        if cplx_input.get("core", False):
                            run = getattr(self.model_runner, "run_core_inference", run)
                        run(cplx_input["data"], cplx_input["out_dir"])
        return input_feat

    def prepare_input(self, inputs, runtime_config, *, core=False):

        runtime_ctx = resolve_runtime_context()
        step = runtime_ctx.current_run_state.step
        result = defaultdict(dict)
        self._prepare_reuse_scope(inputs, runtime_config)

        sequence_dir = runtime_ctx.runtime_resources.out_dir / "sequences"
        sequence_dir.mkdir(parents=True, exist_ok=True)
        runtime_config["chain2input_chain"] = {}
        writer = get_default_writer()
        with stage_span("evaluator", "prepare", alias="boltz", step=step):
            for oligo_name, cplx_input in inputs.items():
                out_dir = self.output_dir / f"step_{step:03d}_{oligo_name}"
                yaml_file = f"step_{step:03d}_{oligo_name}_input.yaml"
                pocket = getattr(cplx_input, "constraint_ir", None)
                core_pocket = pocket if isinstance(pocket, _BoltzCorePocket) else None
                data_input, chain2input_chain = from_af3_to_boltz(
                    cplx_input,
                    core_pocket=core_pocket,
                    remap_cyclic_chain_ids=core,
                    artifact_cache=self._artifact_cache,
                    prep_cache=self._prep_cache,
                )
                runtime_config["chain2input_chain"][oligo_name] = chain2input_chain
                with stage_span("evaluator", "write_io", alias="boltz", step=step):
                    yaml_text = omegaconf.OmegaConf.to_yaml(data_input)
                    writer.write_text(sequence_dir / yaml_file, yaml_text)
                    # featurize_data reads this YAML immediately.
                    wait_for_path(sequence_dir / yaml_file)
                data = self.model_runner.featurize_data(sequence_dir / yaml_file, out_dir)
                result[oligo_name]["out_dir"] = out_dir
                result[oligo_name]["data"] = data
                result[oligo_name]["core"] = core
        input_feat = result
        return result

    def prepare_output(self, output, inputs, runtime_config, *, core=False):
        runtime_ctx = resolve_runtime_context()
        step = runtime_ctx.current_run_state.step
        chain2proto = runtime_config.get("chain2proto") or {}
        out_dir = runtime_ctx.runtime_resources.out_dir
        structure_path = structure_directory(out_dir, getattr(self, "alias", None))
        plddt = {}
        ptm = {}
        iptm = {}
        pde = {}
        complex_paths = {}
        chain_pair_scores = {}
        per_proto_scores = defaultdict(list)

        predictions = []
        with stage_span("evaluator", "postprocess", alias="boltz", step=step):
            for oligo_name, data in output.items():
                chain2input_chain = runtime_config["chain2input_chain"][oligo_name]
                output_dir = data["out_dir"]
                best_model = glob.glob(f"{output_dir}/predictions/*/*_model_0.cif")[0]
                score_paths = sorted(pathlib.Path(path) for path in glob.glob(f"{output_dir}/predictions/*/*_model_*.json"))
                # Independent per-sample confidence files: load concurrently but
                # keep the native sorted order for every downstream metric.
                scores = parallel_map_ordered(
                    lambda path: json.loads(path.read_text()), score_paths
                )
                if core:
                    core_samples = parallel_map_ordered(
                        lambda item: _boltz_core_sample(item[0], item[1], chain2input_chain),
                        list(zip(score_paths, scores, strict=True)),
                    )
                    samples = tuple(sample for sample in core_samples if sample is not None)
                    selected = next((sample.key for sample in samples if sample.structure == pathlib.Path(best_model)), None)
                    if samples:
                        predictions.append(StatePrediction(oligo_name, samples, selected))
                with stage_span("evaluator", "write_io", alias="boltz", step=step):
                    complex_plddt, complex_paths[oligo_name] = self.rechain_structure(
                        best_model, chain2input_chain, oligo_name, step, structure_path
                    )
                    project_structure(complex_paths[oligo_name], out_dir, getattr(self, "alias", None))
                input_obj = inputs[oligo_name]

                idx = 0
                for chain in input_obj.protein_chains:
                    chain_slice = slice(idx, idx + len(chain.sequence))
                    idx += len(chain.sequence)
                    proto = chain2proto.get(chain.id, chain.id)
                    per_proto_scores[proto].append(complex_plddt[chain_slice])

                plddt[oligo_name] = [score["complex_plddt"] for score in scores]
                ptm[oligo_name] = [score["ptm"] for score in scores]
                iptm[oligo_name] = [score["iptm"] for score in scores]
                pde[oligo_name] = [score["complex_pde"] for score in scores]
                chain_pair_scores[oligo_name] = {
                    "chain_pair_iptm": [
                        np.array(
                            [
                                [v2 for v2 in v1.values()]
                                for v1 in score["pair_chains_iptm"].values()
                            ],
                            dtype=float,
                        )
                        for score in scores
                    ],
                    "chain_ptm": [
                        np.array(
                            [value for value in score["chains_ptm"].values()],
                            dtype=float,
                        )
                        for score in scores
                    ],
                }
        std_scores = Scores(
            names=list(inputs.keys()),
            overall=OverallScores(metrics={"plddt": plddt, "ptm": ptm, "iptm": iptm, "pde": pde},
                                  units={"plddt": "fraction", "ptm": "fraction", "iptm": "fraction", "pde": "angstrom"},
                                  chain_pair_metrics=chain_pair_scores),
            per_residue=PerResidueScores(protomer_plddt={
                proto: Scores._maybe_scale_unit_interval_list(values)
                for proto, values in per_proto_scores.items()
            }),
            residue_pair=ResiduePairScores(),
            artifacts=ScoreArtifacts(structures=complex_paths),
            producer=str(getattr(self, "alias", None) or type(self).__name__),
        )
        return (std_scores, tuple(predictions)) if core else std_scores

    def rechain_structure(
        self, best_model, chain2input_chain, oligo_name, step, structure_path
    ):
        # Cached, isolated copy of the parsed mmCIF model: parsing dominates the
        # per-step rechain work and the source file is immutable once predicted.
        model = load_biopdb_model_copy(best_model)
        new_structure = PDB.Model.Model(0)
        for chain in model:
            new_chain = chain.copy()
            if chain.get_id() in chain2input_chain:
                logging.info(
                    f"Rechain {chain.get_id()} to {chain2input_chain[chain.get_id()]}"
                )
                new_chain.id = chain2input_chain[chain.get_id()]

                if new_chain.id in new_structure:
                    for residue in new_chain:
                        new_structure[new_chain.id].insert(0, residue)
                else:
                    new_structure.add(new_chain)
        bfactor = []
        sequence = []
        for residue in new_structure.get_residues():
            if "CA" in residue:
                bfactor.append(residue["CA"].get_bfactor())
                sequence.append(residue.get_resname())

        complex_path = pathlib.Path(
            f"{structure_path}/step_{step:03d}_{oligo_name}_model.cif"
        )
        mmcif_io = PDB.MMCIFIO()
        mmcif_io.set_structure(new_structure)
        buffer = io.StringIO()
        mmcif_io.save(buffer)
        buffer.write('_dummy.title ""\n')
        writer = get_default_writer()
        writer.write_text(complex_path, buffer.getvalue())
        # project_structure reads this CIF immediately afterwards.
        wait_for_path(complex_path)

        return bfactor, complex_path
