from __future__ import annotations

import io
import logging
import os
import shutil
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from threading import RLock
from uuid import uuid4

import numpy as np
import torch

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.cyclization import flatten_cyclic_relative_patches
from astrolabe.evaluators.async_io import get_default_writer, parallel_map_ordered, wait_for_path
from astrolabe.evaluators.preparation_cache import (
    PreparationCache,
    StaticFileArtifactCache,
    preparation_reuse_enabled,
)
from astrolabe.core.evaluation_conditions import (
    AtomRef, BackendConstraint, CoreFeature, CovalentBond, CyclicBond, CyclicEncoding, DistanceConstraint, FocusSites,
    LigandConformers,
)
from astrolabe.core.folding_input import CoreInput, DnaChain, Ligand, ProteinChain, RnaChain
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    Axis, CoreExecution, CoreInputField, EvaluatorContract, Metric, SampleKey,
    SamplePrediction, StatePrediction, UnsupportedCondition,
)
from astrolabe.evaluators.protenix_msa_cache import ProtenixMSAEncodingCache, protenix_msa_encoding_scope
from astrolabe.evaluators.protenix_samples import ProtenixSampleAxes
from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.evaluators.utils import shutdown_model_handles
from astrolabe.evaluators.scores import (
    OverallScores,
    PerResidueScores,
    ResiduePairScores,
    ScoreArtifacts,
    Scores,
)
from astrolabe.evaluators.worker_pool import resolve_workers_per_gpu
from astrolabe.evaluators.wrappers.protenix import (
    DataDumper, ProtenixRunner, protenix_from_dict_to_feature,
    from_af3_to_protenix,
    protenix_static_artifact_scope,
    update_inference_configs,
)
from astrolabe.profiling import event, profiled
from astrolabe.profiling.deep import deep_profile_scope
from astrolabe.profiling.stages import stage_span

_LOG = logging.getLogger(__name__)


class _ProtenixCoreConstraints(dict):
    """Native constraint rows, plus optional Core-only residue-offset transport."""


def _protenix_ligand_reference(ligand, references):
    from rdkit import Chem

    if not isinstance(ligand, Ligand) or not ligand.smiles or ligand.ccd_ids or len(references) != 1:
        raise UnsupportedCondition("Protenix needs one conformer and one explicit SMILES for its ligand")
    reference = references[0]
    format = reference.format or reference.path.suffix.lower().removeprefix(".")
    if (format not in {"sdf", "mol"} or reference.source_chain is not None
            or reference.source_residue is not None or reference.model_index is not None):
        raise UnsupportedCondition("Protenix accepts one complete SDF or MOL conformer without coordinate selection")
    content = reference.path.read_bytes()
    if format == "sdf":
        with Chem.ForwardSDMolSupplier(io.BytesIO(content)) as supplier:
            molecules = list(supplier)
        if len(molecules) != 1:
            raise ValueError("Protenix SDF reference must contain exactly one molecule")
        observed = molecules[0]
    else:
        observed = Chem.MolFromMolBlock(content.decode("utf-8"))
    expected = Chem.MolFromSmiles(ligand.smiles)
    if (observed is None or expected is None or observed.GetNumConformers() != 1
            or not observed.GetConformer().Is3D()
            or not np.isfinite(observed.GetConformer().GetPositions()).all()):
        raise ValueError("Protenix ligand reference must contain finite 3-D coordinates")
    for molecule in (observed, expected):
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
    if Chem.MolToSmiles(expected) != Chem.MolToSmiles(observed):
        raise ValueError("Protenix ligand reference does not match the declared SMILES graph and stereochemistry")
    return format, content.decode("utf-8")


class ProtenixEvaluator(Evaluator):
    _staged_evaluation = True
    core_contract = EvaluatorContract(
        conditions=frozenset({CoreFeature.BOND, CoreFeature.CYCLIC_BOND, CoreFeature.CYCLIC_ENCODING,
                              CoreFeature.FOCUS, CoreFeature.DISTANCE, CoreFeature.LIGAND_CONFORMERS,
                              CoreFeature.PROTENIX_CONSTRAINT}),
        execution=CoreExecution.MIXED,
        inputs=frozenset({
            CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA,
            CoreInputField.SMILES, CoreInputField.CCD, CoreInputField.MODIFICATION,
            CoreInputField.UNPAIRED_MSA, CoreInputField.PAIRED_MSA, CoreInputField.TEMPLATES,
            CoreInputField.LEGACY_BONDS,
        }),
    )

    def _project_core_condition(self, state: str, fold: CoreInput, value) -> CoreInput:
        from astrolabe.core.evaluation_conditions import BackendConstraint
        entity_map = {}
        chains = {}
        index = 1
        for chain in fold.chains:
            if chain.id in chains:
                raise UnsupportedCondition("Protenix conditions require unique physical chain IDs")
            chains[chain.id] = chain
            size = len(chain.ccd_ids or ()) if isinstance(chain, Ligand) and chain.smiles is None else 1
            if size == 1:
                entity_map[chain.id] = index
            index += size

        def endpoint(ref):
            chain = chains.get(ref.chain_id)
            entity = entity_map.get(ref.chain_id)
            size = 1 if isinstance(chain, Ligand) else len(getattr(chain, "sequence", ""))
            if entity is None or ref.residue_index > size:
                raise UnsupportedCondition(f"Protenix cannot map endpoint {ref!r} to one native entity/residue")
            return entity

        outgoing = _ProtenixCoreConstraints(fold.constraint_ir or {})
        references = dict(outgoing.get("ligand_references", {}))
        if isinstance(value, LigandConformers):
            chain_id = value.chain_id
            if (chain_id in references
                    or any(chain_id in (first[0], second[0]) for first, second in fold.bonded_atom_pairs or ())
                    or any(row.get(f"atom{i}") is not None and row.get(f"entity{i}") == entity_map.get(chain_id)
                           for row in outgoing.get("contact", ()) for i in (1, 2))):
                raise UnsupportedCondition("A Protenix FILE ligand needs a single reference and no named atom restraints")
            references[chain_id] = _protenix_ligand_reference(chains.get(chain_id), value.references)
            outgoing["ligand_references"] = references
            return replace(fold, constraint_ir=outgoing)

        if isinstance(value, BackendConstraint):
            if value.backend != "protenix":
                raise UnsupportedCondition("Protenix cannot consume a constraint payload for another backend")
            if not self.use_constraints:
                raise UnsupportedCondition("Protenix native constraints are disabled")
            if any(key in outgoing for key in ("native_constraint", "pocket", "contact")):
                raise UnsupportedCondition("Protenix cannot merge raw native constraints with typed constraints")
            if not isinstance(value.payload, Mapping):
                raise UnsupportedCondition("Protenix native constraint payload must be a mapping")
            outgoing["native_constraint"] = dict(value.payload)
            return replace(fold, constraint_ir=outgoing)

        if isinstance(value, CovalentBond):
            if isinstance(value, CyclicBond) and (value.target_distance is not None or value.is_head_to_tail):
                raise UnsupportedCondition("Protenix legacy bonds do not encode cyclic distance/head-to-tail metadata")
            if value.order not in (None, "single"):
                raise UnsupportedCondition("Protenix covalent_bonds does not encode an explicit non-single bond order")
            if value.first.chain_id in references or value.second.chain_id in references:
                raise UnsupportedCondition("Protenix FILE ligands do not attest named bond endpoints")
            endpoint(value.first)
            endpoint(value.second)
            pair = (value.first.as_triple(), value.second.as_triple())
            existing = tuple(fold.bonded_atom_pairs or ())
            if any({tuple(a), tuple(b)} == set(pair) for a, b in existing):
                return fold
            return replace(fold, bonded_atom_pairs=(*existing, pair))

        if isinstance(value, CyclicEncoding):
            if value.chain_ids:
                raise UnsupportedCondition("Protenix consumes explicit cyclic offsets, not whole-chain cyclic IDs")
            if fold.cyclic_relative_patches or fold.cyclic_chain_ids or "cyclic" in outgoing:
                raise UnsupportedCondition("Protenix cyclic encoding must be supplied once per input")
            patches = []
            for patch in value.relative_patches:
                chain = chains.get(patch.chain_id)
                if not isinstance(chain, ProteinChain) or not patch.offsets:
                    raise UnsupportedCondition("Protenix cyclic offsets require a present protein chain")
                if any(not (1 <= rel.residue_i <= len(chain.sequence) and 1 <= rel.residue_j <= len(chain.sequence))
                       for rel in patch.offsets):
                    raise UnsupportedCondition(f"Protenix cyclic offset is outside chain {patch.chain_id!r}")
                patches.append((entity_map[patch.chain_id], patch.offsets))
            outgoing["cyclic"] = tuple(patches)
            return replace(fold, constraint_ir=outgoing)

        if (not self.use_constraints
                or getattr(self.model_runner.configs, "model_name", None) != "protenix_base_constraint_v0.5.0"):
            raise UnsupportedCondition("Protenix pocket/contact requires the constraint-capable native model preset")
        if "native_constraint" in outgoing:
            raise UnsupportedCondition("Protenix cannot merge raw native constraints with typed pocket/contact")

        if isinstance(value, FocusSites):
            if len(value.partner_chains) != 1 or "pocket" in outgoing:
                raise UnsupportedCondition("Protenix supports one pocket with one explicit partner chain")
            partner = value.partner_chains[0]
            if partner not in entity_map:
                raise UnsupportedCondition(f"Protenix pocket partner {partner!r} does not map to one chain")
            sites = []
            for site in value.sites:
                if isinstance(site, AtomRef) or site.chain_id == partner:
                    raise UnsupportedCondition("Protenix pocket expects residue sites outside the partner chain")
                sites.append({"entity": endpoint(site), "copy": 1, "position": site.residue_index})
            outgoing["pocket"] = {"binder_chain": {"entity": entity_map[partner], "copy": 1},
                                  "contact_residues": sites, "max_distance": value.max_distance}
        elif isinstance(value, DistanceConstraint):
            first, second = value.first, value.second
            if first.chain_id == second.chain_id:
                raise UnsupportedCondition("Protenix contact endpoints must belong to different chains")
            atoms = isinstance(first, AtomRef) and isinstance(second, AtomRef)
            if atoms and (first.chain_id in references or second.chain_id in references):
                raise UnsupportedCondition("Protenix FILE ligands do not attest named distance endpoints")
            if not atoms and (isinstance(first, AtomRef) or isinstance(second, AtomRef)):
                raise UnsupportedCondition("Protenix requires two atom endpoints or two residue endpoints")
            if not atoms and value.lower_angstrom not in (None, 0):
                raise UnsupportedCondition("Protenix residue-level contact drops nonzero lower bounds")
            row = {"entity1": endpoint(first), "copy1": 1, "position1": first.residue_index,
                   "entity2": endpoint(second), "copy2": 1, "position2": second.residue_index,
                   "max_distance": value.upper_angstrom, "min_distance": value.lower_angstrom or 0.0}
            if atoms:
                row.update(atom1=first.atom_name, atom2=second.atom_name)
            contacts = list(outgoing.get("contact", ()))

            def endpoints(contact):
                return frozenset((contact[f"entity{i}"], contact[f"position{i}"], contact.get(f"atom{i}"))
                                 for i in (1, 2))

            if any(endpoints(contact) == endpoints(row) for contact in contacts):
                raise UnsupportedCondition("Protenix would overwrite a distance condition for the same endpoints")
            outgoing["contact"] = [*contacts, row]
        else:
            return super()._project_core_condition(state, fold, value)
        return replace(fold, constraint_ir=outgoing)

    def _evaluate_core_projected(self, inputs, runtime_config):
        configs = self.model_runner.configs
        for fold in inputs.values():
            if fold.bonded_atom_pair_meta:
                raise UnsupportedCondition("Protenix does not consume legacy bond metadata")
            for chain in fold.chains:
                if isinstance(chain, ProteinChain):
                    if (chain.unpaired_msa or chain.paired_msa) and (
                        not getattr(configs, "use_msa", True) or len(chain.sequence) <= 4
                    ):
                        raise UnsupportedCondition("Protenix skips protein MSA when disabled or for length <=4")
                    if chain.templates and not getattr(configs, "use_template", False):
                        raise UnsupportedCondition("Protenix use_template=false would discard supplied templates")
                if isinstance(chain, (RnaChain, DnaChain)):
                    if chain.paired_msa or (chain.unpaired_msa and (
                        isinstance(chain, DnaChain) or not getattr(configs, "use_msa", True)
                        or not getattr(configs, "use_rna_msa", False) or len(chain.sequence) <= 4
                    )):
                        raise UnsupportedCondition("Protenix cannot consume this RNA/DNA MSA with selected settings")
        with self._evaluation_lock:
            output = self.run_function(self.prepare_input(inputs, runtime_config, core=True))
            scores = self.prepare_output(output, inputs, runtime_config)
            return scores, self._core_predictions(output)


    _SUMMARY_VECTOR_FIELDS = (
        "chain_ptm",
        "chain_iptm",
        "chain_plddt",
        "chain_gpde",
    )
    _SUMMARY_MATRIX_FIELDS = (
        "chain_pair_iptm",
        "chain_pair_iptm_global",
        "chain_pair_plddt",
        "chain_pair_gpde",
        "chain_pair_pae_min",
    )

    def __init__(self, model_runner: "ProtenixRunner", *, use_constraints: bool = True):
        self.model_runner = model_runner
        self.use_constraints = bool(use_constraints)
        self._evaluation_lock = RLock()
        self._msa_encodings = ProtenixMSAEncodingCache()
        self._artifact_cache = StaticFileArtifactCache(env_var="ASTROLABE_PROTENIX_PREP_REUSE")
        self._prep_cache = PreparationCache(max_entries=512, max_bytes=32 * 1024 * 1024)
        self._prep_topology = None
        dump_dir = getattr(model_runner.configs, "dump_dir", None)
        self.output_dir = Path(dump_dir) if dump_dir is not None else None
        from astrolabe.evaluators.native_daemons import NativeProtenixRunner

        if isinstance(model_runner, ProtenixRunner):
            execution = CoreExecution.LOCAL
        elif isinstance(model_runner, NativeProtenixRunner):
            execution = CoreExecution.DAEMON
        else:
            execution = CoreExecution.MIXED
        self.core_contract = replace(self.core_contract, execution=execution)

    def preparation_cache_stats(self) -> dict:
        return {
            "enabled": preparation_reuse_enabled(),
            "artifacts": self._artifact_cache.stats(),
            "preparation": self._prep_cache.stats(),
            "msa_encodings": {"entries": len(self._msa_encodings._entries)},
        }

    def _workers_per_gpu(self) -> int:
        return resolve_workers_per_gpu(getattr(self.model_runner.configs, "workers_per_gpu", None))

    def _topology_signature(self, inputs) -> tuple:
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
                    tuple(getattr(cplx_input, "bonded_atom_pairs", ()) or ()),
                    tuple(getattr(cplx_input, "cyclic_chain_ids", ()) or ()),
                    tuple(getattr(cplx_input, "cyclic_relative_patches", ()) or ()),
                    repr(getattr(cplx_input, "constraint_ir", None)),
                )
            )
        configs = getattr(self.model_runner, "configs", None)
        config_key = (
            getattr(configs, "use_template", None),
            getattr(configs, "use_msa", None),
            getattr(configs, "msa_pair_as_unpair", None),
            getattr(configs, "use_rna_msa", None),
        )
        return (tuple(chains), config_key)

    def _prepare_reuse_scope(self, inputs) -> None:
        signature = self._topology_signature(inputs)
        if signature != self._prep_topology:
            self._artifact_cache.clear()
            self._prep_cache.clear()
            self._prep_topology = signature

    def shutdown(self) -> None:
        with self._evaluation_lock:
            self._msa_encodings.clear()
            shutdown_model_handles(self.model_runner)

    def evaluate(self, inputs=None, runtime_config=None, *, observe_output=None):
        with self._evaluation_lock:
            return super().evaluate(inputs, runtime_config, observe_output=observe_output)

    @classmethod
    def _normalize_summary_value(cls, value, *, field_name: str) -> np.ndarray:
        if value is None:
            raise ValueError(f"Protenix summary field {field_name!r} is None.")

        if torch.is_tensor(value):
            return np.asarray(value.detach().cpu().float().numpy(), dtype=float)

        if isinstance(value, np.ndarray):
            return np.asarray(value, dtype=float)

        if isinstance(value, (list, tuple)):
            normalized_items = [
                cls._normalize_summary_value(item, field_name=field_name)
                for item in value
            ]
            return np.asarray(normalized_items, dtype=float)

        if all(hasattr(value, attr) for attr in ("detach", "cpu", "numpy")):
            return np.asarray(value.detach().cpu().numpy(), dtype=float)

        try:
            return np.asarray(value, dtype=float)
        except Exception as exc:
            raise ValueError(
                f"Failed to normalize Protenix summary field {field_name!r} "
                f"from value of type {type(value).__name__}."
            ) from exc

    @classmethod
    def _normalize_summary_scalar(cls, value, *, field_name: str) -> float:
        arr = cls._normalize_summary_value(value, field_name=field_name)
        if arr.size != 1:
            raise ValueError(
                f"Expected scalar Protenix summary field {field_name!r}, got shape {arr.shape}."
            )
        return float(arr.reshape(-1)[0])

    @staticmethod
    def _find_raw_prediction_cif(
        *,
        dump_dir: Path,
        dataset_name: str,
        oligo_name: str,
        seed: int,
        sample_idx: int = 0,
    ) -> Path | None:
        fname = f"{oligo_name}_seed_{seed}_sample_{sample_idx}.cif"
        path = (
            dump_dir
            / dataset_name
            / oligo_name
            / f"seed_{seed}"
            / "predictions"
            / fname
        )
        return path if path.is_file() else None

    @staticmethod
    def _reference_soft_select_enabled() -> bool:
        try:
            state = resolve_runtime_context().initializer_state.reference_selection
        except RuntimeError:
            return False
        config = getattr(state, "config", None)
        return bool(config is not None and getattr(config, "mode", None) == "soft_select")

    @profiled("evaluator.protenix.prepare_input")
    def prepare_input(self, inputs, runtime_config, *, core=False):
        self._prepare_reuse_scope(inputs)
        step = int(resolve_runtime_context().current_run_state.step or 0)
        with stage_span("evaluator", "prepare", alias="protenix", step=step):
            with protenix_static_artifact_scope(self._artifact_cache):
                return self._prepare_input_impl(inputs, runtime_config, core=core)

    def _prepare_input_impl(self, inputs, runtime_config, *, core=False):
        result = {}
        for oligo_name, cplx_input in inputs.items():
            template_proofs = {} if core else None
            projected = getattr(cplx_input, "constraint_ir", None)
            projected = projected if isinstance(projected, _ProtenixCoreConstraints) else {}
            constraints = {field: projected[field] for field in ("pocket", "contact") if field in projected}
            physical_entities = {}
            native_input = from_af3_to_protenix(
                cplx_input,
                oligo_name,
                use_constraints=self.use_constraints,
                core_constraints=constraints or None,
                raw_constraint=projected.get("native_constraint"),
                ligand_references=projected.get("ligand_references"),
                use_native_polymer_modifications=core,
                use_templates=bool(
                    getattr(self.model_runner.configs, "use_template", False)
                ),
                template_proofs=template_proofs,
                physical_chain_entities=physical_entities,
            )
            with protenix_msa_encoding_scope(self._msa_encodings):
                prepared = protenix_from_dict_to_feature(
                    native_input, configs=self.model_runner.configs, template_proofs=template_proofs,
                )
            data, atom_array, stats = prepared
            event(
                "evaluator.protenix.prepared_input",
                assembly=oligo_name,
                physical_chains=list(physical_entities.values()),
                atom_and_token_features_seconds=stats["crop"],
                alignment_and_template_features_seconds=stats["featurizer"],
                final_feature_metadata_seconds=stats["added_feature"],
            )
            data["_astrolabe_physical_entities"] = physical_entities
            cyclic_chain_ids = {
                str(chain_id)
                for chain_id in (getattr(cplx_input, "cyclic_chain_ids", None) or ())
            }
            if cyclic_chain_ids:
                cyclic_asym_ids = [
                    chain_idx
                    for chain_idx, chain in enumerate(cplx_input.chains)
                    if str(getattr(chain, "id", "")) in cyclic_chain_ids
                ]
                if cyclic_asym_ids:
                    data["input_feature_dict"]["cyclic_asym_ids"] = torch.tensor(
                        cyclic_asym_ids, dtype=torch.long
                    )
            chain_map = {
                str(getattr(chain, "id", "")): chain_idx
                for chain_idx, chain in enumerate(cplx_input.chains)
            }
            cyclic_relative_patches = tuple(
                (
                    int(chain_map[chain_id]),
                    int(residue_i),
                    int(residue_j),
                    int(offset),
                )
                for chain_id, residue_i, residue_j, offset in flatten_cyclic_relative_patches(
                    getattr(cplx_input, "cyclic_relative_patches", None)
                )
            )
            if cyclic_relative_patches:
                data["input_feature_dict"]["cyclic_relative_patches"] = torch.tensor(
                    cyclic_relative_patches, dtype=torch.long
                )
            if offsets := projected.get("cyclic"):
                native_patches = []
                for entity, entries in offsets:
                    asym_ids = np.unique(atom_array.asym_id_int[atom_array.label_entity_id == str(entity)])
                    if len(asym_ids) != 1:
                        raise ValueError(f"Protenix entity {entity} has no unique native cyclic chain")
                    native_patches.extend((int(asym_ids[0]), rel.residue_i, rel.residue_j, rel.offset)
                                          for rel in entries)
                data["input_feature_dict"]["cyclic_relative_patches"] = torch.tensor(native_patches, dtype=torch.long)
            if constraints:
                self._validate_native_constraints(constraints, data, atom_array)
            result[oligo_name] = (data, atom_array, stats)
        return result

    @staticmethod
    def _validate_native_constraints(constraints, data, atom_array):
        """Native Protenix logs and skips certain missing contact endpoints."""
        feat = data["input_feature_dict"]
        native = feat["constraint_feature"]
        atom_to_token = np.asarray(feat["atom_to_token_idx"])

        def tokens(entity, position=None, atom=None):
            mask = atom_array.label_entity_id == str(entity)
            if position is not None:
                mask &= atom_array.res_id == position
            if atom is not None:
                mask &= atom_array.atom_name == atom
            return np.unique(atom_to_token[mask])

        for row in constraints.get("contact", ()):
            atoms = "atom1" in row
            left, right = (
                tokens(row[f"entity{i}"], row[f"position{i}"], row.get(f"atom{i}")) for i in (1, 2)
            )
            matrix = np.asarray(native["contact_atom" if atoms else "contact"])
            if not len(left) or not len(right):
                raise ValueError(f"Protenix dropped Core contact with absent endpoints: {row}")
            observed = matrix[np.ix_(left, right)]
            expected = (row["min_distance"], row["max_distance"])
            if not np.any(np.all(np.isclose(observed, expected, atol=1e-6), axis=-1)):
                raise ValueError(f"Protenix did not materialize Core contact bounds: {row}")
        if pocket := constraints.get("pocket"):
            binder = tokens(pocket["binder_chain"]["entity"])
            matrix = np.asarray(native["pocket"])[..., 0]
            for site in pocket["contact_residues"]:
                locations = tokens(site["entity"], site["position"])
                if not np.any(np.isclose(matrix[np.ix_(binder, locations)], pocket["max_distance"])):
                    raise ValueError(f"Protenix did not materialize Core pocket site: {site}")

    def _core_predictions(self, output, *, sample_directory=None):
        config = self.model_runner.configs
        dump_dir = self.output_dir or Path(config.dump_dir)
        dataset = f"step_{int(resolve_runtime_context().current_run_state.step or 0):03d}"
        seed = config.seed
        if sample_directory is None:
            sample_directory = dump_dir / ".core-samples" / uuid4().hex
        sorted_by_score = getattr(
            getattr(self.model_runner, "dumper", None), "sorted_by_ranking_score",
            getattr(config, "sorted_by_ranking_score", True),
        )
        predictions = []
        for state, native in output.items():
            full = native.get("full_data") or ()
            summaries = native.get("summary_confidence") or ()
            ranks = DataDumper.ranker_indices(native, sorted_by_ranking_score=sorted_by_score)
            samples = []
            native_axes = native.get("_astrolabe_sample_axes")
            coordinates = native.get("coordinate")
            for index, (rank, summary) in enumerate(zip(ranks, summaries, strict=True)):
                key = SampleKey(f"sample_{int(rank)}", int(seed))
                path = self._find_raw_prediction_cif(
                    dump_dir=dump_dir, dataset_name=dataset, oligo_name=state, seed=seed, sample_idx=int(rank),
                )
                sample_axes = None
                if native_axes is not None and coordinates is not None and path is not None:
                    try:
                        path = native_axes.take_written_coordinates(
                            path, coordinates[index], sample_directory / state / path.name,
                        )
                    except (OSError, KeyError, ValueError) as error:
                        _LOG.warning("Protenix %s %s coordinates unavailable: %s", state, key, error)
                        path = None
                    else:
                        sample_axes = native_axes
                atom_axis = sample_axes.physical_atoms if sample_axes is not None else Axis("atom")
                token_axis = sample_axes.tokens if sample_axes is not None else Axis("token")
                chain_axis = sample_axes.chains if sample_axes is not None else Axis("chain")
                metrics = []
                for field, unit in (("ptm", "fraction"), ("iptm", "fraction"), ("plddt", "percent"),
                                    ("gpde", "angstrom"), ("ranking_score", "native")):
                    if summary.get(field) is not None:
                        metrics.append(Metric(field, self._normalize_summary_scalar(summary[field], field_name=field), unit))
                for field in self._SUMMARY_VECTOR_FIELDS + self._SUMMARY_MATRIX_FIELDS:
                    if summary.get(field) is not None:
                        axes = (chain_axis,) if field in self._SUMMARY_VECTOR_FIELDS else (chain_axis, chain_axis)
                        unit = ("angstrom" if field.endswith(("gpde", "pae_min")) else
                                "fraction")
                        metrics.append(Metric(field, self._normalize_summary_value(summary[field], field_name=field), unit, axes))
                if index < len(full):
                    sample_full = full[index]
                    if sample_axes is not None:
                        try:
                            sample_axes.validate_full_axes(sample_full)
                        except ValueError as error:
                            _LOG.warning("Protenix %s %s confidence unavailable: %s", state, key, error)
                            samples.append(SamplePrediction(key, path, tuple(metrics)))
                            continue
                    for field, unit, axes in (("atom_plddt", "fraction", (atom_axis,)),
                                              ("token_pair_pae", "angstrom", (token_axis, token_axis)),
                                              ("token_pair_pde", "angstrom", (token_axis, token_axis))):
                        if sample_full.get(field) is not None:
                            metrics.append(Metric(field, self._normalize_summary_value(sample_full[field], field_name=field),
                                                  unit, axes))
                    if sample_axes is not None and sample_full.get("token_has_frame") is not None:
                        frames = self._normalize_summary_value(sample_full["token_has_frame"], field_name="token_has_frame")
                        if frames.shape == (len(token_axis.labels),) and np.isin(frames, (0, 1)).all():
                            metrics.append(Metric("reference_frame_mask", frames.astype(bool), "boolean", (token_axis,)))
                    if sample_axes is not None and sample_full.get("atom_plddt") is not None:
                        residue_plddt = sample_axes.polymer_plddt(sample_full["atom_plddt"])
                        if residue_plddt is not None:
                            metrics.append(residue_plddt)
                samples.append(SamplePrediction(key, path, tuple(metrics)))
            selected = next((sample.key for sample in samples if sample.key.native_id == "sample_0"), None)
            if samples:
                predictions.append(StatePrediction(state, tuple(samples), selected))
        return tuple(predictions)

    def run_function(self, input_feat):
        with self._evaluation_lock:
            with deep_profile_scope("evaluator.infer", mode=None):
                return self._run_predictions(input_feat)

    def _prepare_prediction_item(self, oligo_name, cplx_input, dataset_name):
        data, atom_array, data_error_message = cplx_input
        data = dict(data)
        physical_entities = data.pop("_astrolabe_physical_entities", None)
        sample_axes = None
        if physical_entities:
            try:
                sample_axes = ProtenixSampleAxes.from_features(data, atom_array, physical_entities)
            except (AttributeError, KeyError, ValueError) as error:
                _LOG.warning("Protenix %s physical sample axes unavailable: %s", oligo_name, error)
        new_configs = update_inference_configs(
            self.model_runner.configs, data["N_token"].item()
        )
        if self.output_dir is not None:
            new_configs.dump_dir = str(self.output_dir)
        return {
            "oligo_name": oligo_name,
            "data": data,
            "atom_array": atom_array,
            "sample_axes": sample_axes,
            "atom_to_residue": data["input_feature_dict"]["atom_to_token_idx"],
            "configs": new_configs,
            "dataset_name": dataset_name,
        }

    def _predict_prepared(self, item):
        oligo_name = item["oligo_name"]
        data = item["data"]
        atom_array = item["atom_array"]
        dataset_name = item["dataset_name"]
        new_configs = item["configs"]
        predict_with_configs = getattr(self.model_runner, "predict_with_configs", None)
        if not callable(predict_with_configs):
            raise TypeError(
                "Protenix runner must expose the staged predict_with_configs entry point"
            )
        return predict_with_configs(
            new_configs, data, atom_array=atom_array,
            dataset_name=dataset_name, pdb_id=oligo_name,
            seed=self.model_runner.configs.seed,
            entity_poly_type=data["entity_poly_type"],
            atom_to_residue=item["atom_to_residue"],
            _astrolabe_sample_axes=item["sample_axes"],
        )

    def _run_predictions(self, input_feat):
        step = int(resolve_runtime_context().current_run_state.step or 0)
        dataset_name = f"step_{step:03d}"
        items = [
            self._prepare_prediction_item(oligo_name, cplx_input, dataset_name)
            for oligo_name, cplx_input in input_feat.items()
        ]
        workers = self._workers_per_gpu()
        use_pool = (
            workers > 1
            and len(items) > 1
            and callable(getattr(self.model_runner, "run_requests", None))
            and callable(getattr(self.model_runner, "predict_with_configs", None))
        )
        predictions = None
        with stage_span("evaluator", "queue_wait", alias="protenix", step=step):
            if use_pool:
                requests = [
                    (
                        "predict_with_configs",
                        (item["configs"], item["data"]),
                        {
                            "atom_array": item["atom_array"],
                            "dataset_name": item["dataset_name"],
                            "pdb_id": item["oligo_name"],
                            "seed": self.model_runner.configs.seed,
                            "entity_poly_type": item["data"]["entity_poly_type"],
                            "atom_to_residue": item["atom_to_residue"],
                            "_astrolabe_sample_axes": item["sample_axes"],
                        },
                    )
                    for item in items
                ]
                predictions = self.model_runner.run_requests(
                    requests, workers_per_gpu=workers,
                )
        with stage_span("evaluator", "infer", alias="protenix", step=step):
            if predictions is None:
                predictions = [self._predict_prepared(item) for item in items]
        return {
            item["oligo_name"]: prediction
            for item, prediction in zip(items, predictions, strict=True)
        }

    def prepare_output(self, output, inputs, runtime_config):
        """"""
        step = int(resolve_runtime_context().current_run_state.step or 0)
        with stage_span("evaluator", "postprocess", alias="protenix", step=step):
            return self._prepare_output_impl(output, inputs, runtime_config)

    def _prepare_output_impl(self, output, inputs, runtime_config):
        pae = {}
        pde = {}
        ptm = {}
        iptm = {}
        chain_pair_scores = {}
        complex_paths = {}
        plddt = {}
        per_proto_plddt = defaultdict(list)
        availability: dict[tuple[str, str], str] = {}
        runtime_ctx = resolve_runtime_context()
        step = int(runtime_ctx.current_run_state.step or 0)
        dataset_name = f"step_{step:03d}"
        out_dir = runtime_ctx.runtime_resources.out_dir
        structures_dir = structure_directory(out_dir, getattr(self, "alias", None))
        soft_select_candidates = self._reference_soft_select_enabled()
        candidate_payloads: dict[int, dict[str, dict]] = defaultdict(
            lambda: {
                "plddt": {},
                "ptm": {},
                "pae": {},
                "pde": {},
                "iptm": {},
                "per_proto_scores": defaultdict(list),
                "chain_pair_scores": {},
                "complex_paths": {},
                "availability": {},
            }
        )
        sample_indices_by_oligo: dict[str, set[int]] = {}
        writer = get_default_writer()

        def sample_metrics(prediction: dict, sample_idx: int):
            full_data = prediction.get("full_data") or []
            if sample_idx >= len(full_data):
                return None
            sample_data = full_data[sample_idx]
            summary = prediction.get("summary_confidence") or []
            sample_summary = summary[sample_idx] if sample_idx < len(summary) else None
            sample_ptm = None
            sample_iptm = None
            sample_chain_pair_scores = {}
            if sample_summary:
                if sample_summary.get("ptm") is not None:
                    sample_ptm = self._normalize_summary_scalar(
                        sample_summary["ptm"], field_name="ptm"
                    )
                if sample_summary.get("iptm") is not None:
                    sample_iptm = self._normalize_summary_scalar(
                        sample_summary["iptm"], field_name="iptm"
                    )
                for field_name in self._SUMMARY_VECTOR_FIELDS + self._SUMMARY_MATRIX_FIELDS:
                    if field_name not in sample_summary or sample_summary.get(field_name) is None:
                        continue
                    sample_chain_pair_scores[field_name] = [
                        self._normalize_summary_value(
                            sample_summary.get(field_name), field_name=field_name
                        )
                    ]
            _unique_keys, indices = np.unique(
                prediction["atom_to_residue"].cpu().numpy(), return_index=True
            )
            groups = np.split(
                self._normalize_summary_value(
                    sample_data["atom_plddt"], field_name="atom_plddt"
                ),
                indices,
            )[1:]
            per_residue_plddt = np.array([group.mean() for group in groups])
            return (
                sample_ptm,
                sample_iptm,
                sample_chain_pair_scores,
                per_residue_plddt,
                self._normalize_summary_value(
                    sample_data["token_pair_pae"], field_name="token_pair_pae"
                ),
                self._normalize_summary_value(
                    sample_data["token_pair_pde"], field_name="token_pair_pde"
                ),
            )

        for oligo_name, prediction in output.items():
            seed = self.model_runner.configs.seed
            dump_dir = self.output_dir or Path(self.model_runner.configs.dump_dir)
            jobname = f"step_{step:03d}_{oligo_name}"
            raw_cif = self._find_raw_prediction_cif(
                dump_dir=dump_dir,
                dataset_name=dataset_name,
                oligo_name=oligo_name,
                seed=seed,
                sample_idx=0,
            )
            out_cif = structures_dir / f"{jobname}_model.cif"
            if raw_cif is None:
                raise FileNotFoundError(
                    f"Protenix prediction CIF missing for {dataset_name}/{oligo_name}, "
                    f"seed {seed}, sample 0 under {dump_dir}"
                )
            with stage_span("evaluator", "write_io", alias="protenix", step=step):
                writer.copy_file(raw_cif, out_cif)
                # project_structure and the caller read this CIF immediately.
                wait_for_path(out_cif)
                project_structure(out_cif, out_dir, getattr(self, "alias", None))
            complex_paths[oligo_name] = out_cif

            metrics0 = sample_metrics(prediction, 0)
            if metrics0 is None:
                for metric_name in ("plddt", "ptm", "iptm", "pae", "pde"):
                    availability[(metric_name, oligo_name)] = "missing"
            else:
                (
                    sample_ptm,
                    sample_iptm,
                    sample_chain_pair_scores,
                    per_residue_plddt,
                    sample_pae,
                    sample_pde,
                ) = metrics0
                per_residue_plddt = Scores._maybe_scale_unit_interval_list([per_residue_plddt])[0]
                if sample_ptm is not None:
                    ptm[oligo_name] = [sample_ptm]
                else:
                    availability[("ptm", oligo_name)] = "missing"
                if sample_iptm is not None:
                    iptm[oligo_name] = [sample_iptm]
                else:
                    availability[("iptm", oligo_name)] = "missing"
                if sample_chain_pair_scores:
                    chain_pair_scores[oligo_name] = sample_chain_pair_scores
                pae[oligo_name] = [sample_pae]
                pde[oligo_name] = [sample_pde]
                plddt[oligo_name] = [per_residue_plddt]
                res_idx = 0
                for chain_id, chain in zip(
                    inputs[oligo_name].name, inputs[oligo_name].chains
                ):
                    if isinstance(chain, ProteinChain):
                        per_proto_plddt[chain_id].append(
                            per_residue_plddt[res_idx : res_idx + len(chain.sequence)]
                        )
                        res_idx += len(chain.sequence)

            if not soft_select_candidates:
                continue
            sample_indices_by_oligo[oligo_name] = set()
            sample_count = len(prediction.get("full_data") or [])
            summary = prediction.get("summary_confidence") or []
            sample_count = max(sample_count, len(summary))
            def process_sample(sample_idx: int):
                metrics = sample_metrics(prediction, sample_idx)
                if metrics is None:
                    return None
                raw_sample_cif = self._find_raw_prediction_cif(
                    dump_dir=dump_dir,
                    dataset_name=dataset_name,
                    oligo_name=oligo_name,
                    seed=seed,
                    sample_idx=sample_idx,
                )
                if raw_sample_cif is None:
                    return None
                sample_jobname = f"{jobname}_candidate_{sample_idx:03d}"
                sample_path = structures_dir / f"{sample_jobname}_model.cif"
                writer.copy_file(raw_sample_cif, sample_path)
                return sample_idx, metrics, sample_path

            # Metrics and copies are independent per candidate; parallel_map_ordered
            # preserves candidate order and raises the lowest failing index first.
            records = [
                record
                for record in parallel_map_ordered(process_sample, range(sample_count))
                if record is not None
            ]
            with stage_span("evaluator", "write_io", alias="protenix", step=step):
                for _, _, sample_path in records:
                    wait_for_path(sample_path)
            for sample_idx, metrics, sample_path in records:
                project_structure(sample_path, out_dir, getattr(self, "alias", None))
                (
                    sample_ptm,
                    sample_iptm,
                    sample_chain_pair_scores,
                    per_residue_plddt,
                    sample_pae,
                    sample_pde,
                ) = metrics
                per_residue_plddt = Scores._maybe_scale_unit_interval_list([per_residue_plddt])[0]
                payload = candidate_payloads[sample_idx]
                payload["plddt"][oligo_name] = [per_residue_plddt]
                if sample_ptm is not None:
                    payload["ptm"][oligo_name] = [sample_ptm]
                else:
                    payload["availability"][("ptm", oligo_name)] = "missing"
                if sample_iptm is not None:
                    payload["iptm"][oligo_name] = [sample_iptm]
                else:
                    payload["availability"][("iptm", oligo_name)] = "missing"
                payload["pae"][oligo_name] = [sample_pae]
                payload["pde"][oligo_name] = [sample_pde]
                if sample_chain_pair_scores:
                    payload["chain_pair_scores"][oligo_name] = sample_chain_pair_scores
                payload["complex_paths"][oligo_name] = sample_path
                res_idx = 0
                for chain_id, chain in zip(
                    inputs[oligo_name].name, inputs[oligo_name].chains
                ):
                    if isinstance(chain, ProteinChain):
                        payload["per_proto_scores"][chain_id].append(
                            per_residue_plddt[res_idx : res_idx + len(chain.sequence)]
                        )
                        res_idx += len(chain.sequence)
                sample_indices_by_oligo[oligo_name].add(sample_idx)

        def build_scores(
            *,
            plddt_map,
            ptm_map,
            iptm_map,
            pae_map,
            pde_map,
            protomer_plddt_map,
            chain_pair_map,
            paths_map,
            availability_map,
        ) -> Scores:
            overall_metrics = {}
            overall_units = {}
            pair_metrics = {}
            pair_units = {}
            if ptm_map:
                overall_metrics["ptm"] = ptm_map
                overall_units["ptm"] = "fraction"
            if iptm_map:
                overall_metrics["iptm"] = iptm_map
                overall_units["iptm"] = "fraction"
            for metric_name, raw_map in (("pae", pae_map), ("pde", pde_map)):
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
            protomer_plddt = dict(protomer_plddt_map)
            return Scores(
                names=list(inputs.keys()),
                overall=OverallScores(
                    metrics=overall_metrics,
                    units=overall_units,
                    chain_pair_metrics=chain_pair_map or None,
                ),
                per_residue=PerResidueScores(
                    metrics={"plddt": plddt_map},
                    units={"plddt": "fraction"} if (plddt_map or protomer_plddt) else {},
                    protomer_plddt=protomer_plddt or None,
                ),
                residue_pair=ResiduePairScores(
                    metrics=pair_metrics,
                    units=pair_units,
                ),
                artifacts=ScoreArtifacts(structures=paths_map),
                availability=availability_map,
            )

        scores = build_scores(
            plddt_map=plddt,
            ptm_map=ptm,
            iptm_map=iptm,
            pae_map=pae,
            pde_map=pde,
            protomer_plddt_map=per_proto_plddt,
            chain_pair_map=chain_pair_scores,
            paths_map=complex_paths,
            availability_map=availability,
        )
        if soft_select_candidates and sample_indices_by_oligo:
            common_indices = set.intersection(*sample_indices_by_oligo.values())
            candidates = []
            for sample_idx in sorted(common_indices):
                payload = candidate_payloads[sample_idx]
                candidates.append(
                    build_scores(
                        plddt_map=payload["plddt"],
                        ptm_map=payload["ptm"],
                        iptm_map=payload["iptm"],
                        pae_map=payload["pae"],
                        pde_map=payload["pde"],
                        protomer_plddt_map=payload["per_proto_scores"],
                        chain_pair_map=payload["chain_pair_scores"],
                        paths_map=payload["complex_paths"],
                        availability_map=payload["availability"],
                    )
                )
            if candidates:
                scores.candidate_scores = candidates
        return scores
