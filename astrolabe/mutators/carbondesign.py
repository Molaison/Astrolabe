import logging
import pathlib
import re
import shutil
import uuid
from typing import Any, Dict, List

import torch
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select
from Bio.PDB.Polypeptide import is_aa

from astrolabe.utils.mmcif_ids import int_id_to_str_id
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.scores import Scores
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.capabilities import PROTEIN_ONLY, MutatorCapabilities
from astrolabe.mutators.utils import prepare_exclude_sites, sample_mutations_by_aa_probs
from astrolabe.structure_processors.base import run_nested_predocker_on_scores
from astrolabe.utils.constant import aa_order

CARBON_AA_ORDER = [
    "A",
    "R",
    "N",
    "D",
    "C",
    "Q",
    "E",
    "G",
    "H",
    "I",
    "L",
    "K",
    "M",
    "F",
    "P",
    "S",
    "T",
    "W",
    "Y",
    "V",
]


class _ChainSelect(Select):
    def __init__(self, allowed_chain: str, protein_only=False):
        super().__init__()
        self.allowed_chain = allowed_chain
        self.protein_only = protein_only

    def accept_chain(self, chain):
        return chain.id == self.allowed_chain

    def accept_residue(self, residue):
        return not self.protein_only or residue.id[0] == " "


class CarbonDesignMutator(Mutator):
    name = "CarbonDesign"
    backend_aa_order = CARBON_AA_ORDER
    capabilities = MutatorCapabilities(
        supported_types=PROTEIN_ONLY,
        needs_structure=True,
        outputs_probabilities=True,
        outputs_scores=False,
        supports_transition_blending=True,
        supports_shared_selection_policy=True,
    )

    def __init__(self, sequence_model_runner, position_selector=None, predocker=None):
        self.runner = sequence_model_runner
        self.position_selector = position_selector
        self.predocker = predocker
        self.aa_order = aa_order[:20]
        self._aa_to_column = {aa: idx for idx, aa in enumerate(self.aa_order)}
        self._torch_reorder_index = torch.tensor(
            [self.backend_aa_order.index(aa) for aa in self.aa_order], dtype=torch.long
        )
        self._pdb_parser = PDBParser(QUIET=True)
        self._inputs_root = (
            pathlib.Path(self.runner.output_dir) / "inputs" if self.runner is not None else None
        )

    # ------------------------------- helpers ------------------------------ #
    @staticmethod
    def _sanitize(label: str) -> str:
        sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label))
        return sanitized.strip("_") or "oligo"

    def _renumber_chain(self, chain, *, clear_insertions=False):
        """Use native CarbonDesign's contiguous 1-based protein residue IDs."""
        residues = [residue for residue in chain if residue.id[0] == " "]
        # Vacate original IDs first, including for a chain originally starting at
        # zero, so Bio.PDB's child lookup cannot lose residues on ID collisions.
        temporary_start = min([0] + [residue.id[1] for residue in chain]) - len(residues)
        for index, residue in enumerate(residues):
            residue.id = (" ", temporary_start + index, residue.id[2])
        for index, residue in enumerate(residues, start=1):
            residue.id = (" ", index, " " if clear_insertions else residue.id[2])

    def _write_single_chain(self, structure, chain_id: str, out_path: pathlib.Path, *, proposal=False):
        chain = structure[chain_id]
        self._renumber_chain(chain, clear_insertions=proposal)
        io = PDBIO()
        if proposal:
            # PDB allows only one-character chain IDs; each job is a monomer.
            chain = chain.copy()
            chain.id = "A"
            io.set_structure(chain)
            chain_id = "A"
        else:
            io.set_structure(structure)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        io.save(str(out_path), _ChainSelect(chain_id, protein_only=proposal))

    def _cleanup(self, feature_dict: Dict[str, Any]) -> None:
        cleanup_path = feature_dict.get("cleanup_path")
        if cleanup_path is None:
            return
        shutil.rmtree(cleanup_path, ignore_errors=True)

    # ---------------------------- mutator API ----------------------------- #
    def compute_mutation(self, mutation_input_features: Dict[str, Dict[str, Any]]):
        mutation_output = {}
        for oligo_name, input_feat in mutation_input_features.items():
            proposal = input_feat.get("return_row_identity", False)
            chain_outputs = self.runner.design_sequences(
                data_dir=input_feat["data_dir"],
                name_idx=input_feat["name_idx"],
                **({"return_row_identity": True} if proposal else {}),
            )
            chain_probs: List[torch.Tensor] = []
            chain_masks, residue_ids = [], []
            for chain_meta in input_feat["chain_metadata"]:
                chain_result = chain_outputs.get(chain_meta["name"])
                if chain_result is None:
                    raise RuntimeError(
                        f"Missing CarbonDesign output for chain {chain_meta['name']}"
                    )
                probs = chain_result["sampling_probs"].clone()
                if probs.shape[-1] != len(CARBON_AA_ORDER):
                    raise ValueError(
                        f"Expected {len(CARBON_AA_ORDER)} amino acid logits, "
                        f"got {probs.shape[-1]}"
                    )
                if probs.shape[1] < chain_meta["length"]:
                    raise ValueError(
                        "CarbonDesign output shorter than protomer length for "
                        f"{chain_meta['proto']}: {probs.shape[1]} < {chain_meta['length']}"
                    )
                if proposal:
                    mask = chain_result["native_row_mask"]
                    if probs.shape[1] != chain_meta["length"] or mask.tolist() != chain_meta["expected_row_mask"]:
                        raise ValueError(f"CarbonDesign native residue axis differs for {chain_meta['name']}")
                    chain_masks.append(mask)
                    residue_ids.extend(chain_meta["native_residue_ids"])
                trimmed = probs[:, : chain_meta["length"], :]
                reordered = trimmed.index_select(-1, self._torch_reorder_index)
                chain_probs.append(reordered)

            if not chain_probs:
                continue
            combined = torch.cat(chain_probs, dim=1)
            mutation_output[oligo_name] = {
                "sampling_probs": combined,
                "name": oligo_name,
                "feature_dict": input_feat,
            }
            if proposal:
                mutation_output[oligo_name].update(
                    native_row_mask=torch.cat(chain_masks), native_residue_ids=residue_ids,
                    structure_source=input_feat["structure_source"],
                )
            self._cleanup(input_feat)
        return mutation_output

    def prepare_mutation_input(
        self,
        protomers,
        evaluation_scores: Scores,
        runtime_config: Dict[str, Any],
        *,
        proposal_names=None,
        proposal_cleanup=None,
        predocked=False,
    ):
        # Ordinary output decoding consumes the original Scores, even when a
        # Predocker supplies different coordinates for native preparation.
        selector_scores = (runtime_config or {}).get("mutator_source_scores", evaluation_scores)
        prepare_exclude_sites(
            self.position_selector, selector_scores, protomers,
            runtime_config={**(runtime_config or {}), "record_mutator_selector_scores": False},
            mutator_alias=getattr(self, "alias", self.name),
        )
        inputs_root = self._inputs_root
        if inputs_root is None:
            raw_dir = (runtime_config or {}).get("raw_model_results_dir")
            if raw_dir is None:
                raise ValueError("Nonempty CarbonDesign preparation requires a runner or raw_model_results_dir")
            inputs_root = pathlib.Path(raw_dir) / "CarbonDesign" / "inputs"
        pdb_paths = {k: pathlib.Path(v) for k, v in evaluation_scores.complex_paths.items()}
        if self.predocker is not None and not predocked:
            predocked_scores = run_nested_predocker_on_scores(
                self.predocker,
                evaluation_scores,
            )
            pdb_paths = {
                k: pathlib.Path(v)
                for k, v in predocked_scores.complex_paths.items()
            }

        mutation_input_features: Dict[str, Dict[str, Any]] = {}

        proposal = proposal_names is not None
        for oligo_name in (proposal_names if proposal else evaluation_scores.names):
            sanitized = self._sanitize(oligo_name)
            job_dir = inputs_root / f"{sanitized}_{uuid.uuid4().hex}"
            if proposal_cleanup is not None:
                proposal_cleanup.callback(shutil.rmtree, job_dir, ignore_errors=True)
            structure_path = pdb_paths.get(oligo_name)
            if structure_path is None or not structure_path.exists():
                if proposal:
                    raise ValueError(f"CarbonDesign has no input structure for {oligo_name!r}")
                logging.warning("Skipping %s due to missing structure", oligo_name)
                continue
            parser = self._pdb_parser
            if proposal and structure_path.suffix.lower() in {".cif", ".mmcif"}:
                parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure(
                sanitized, str(structure_path)
            )
            try:
                model = next(structure.get_models())
            except StopIteration:
                logging.warning("No models found in %s; skipping", structure_path)
                continue

            chain_metadata = []
            for chain_index, proto in enumerate(oligo_name):
                if proto not in protomers:
                    continue
                proto_obj = protomers[proto]
                if proto_obj.type != ProtomerTypes.PROTEIN:
                    continue
                chain_id = int_id_to_str_id(chain_index + 1)
                chain_name = f"{sanitized}_{proto}_{chain_id}"
                out_path = job_dir / f"{chain_name}.pdb"
                metadata = {
                    "name": chain_name,
                    "path": out_path,
                    "length": proto_obj.length,
                    "proto": proto,
                }
                if proposal:
                    residues = [residue for residue in model[chain_id] if residue.id[0] == " "]
                    if len(residues) != proto_obj.length:
                        raise ValueError(f"CarbonDesign coordinate rows do not match {oligo_name!r}/{chain_id} ({proto!r})")
                    metadata["native_residue_ids"] = [
                        f"{chain_id}:{residue.id[1]}{residue.id[2].strip()}" for residue in residues
                    ]
                    metadata["expected_row_mask"] = [
                        is_aa(residue, standard=True) and "CA" in residue for residue in residues
                    ]
                self._write_single_chain(model, chain_id, out_path, proposal=proposal)
                chain_metadata.append(metadata)

            if not chain_metadata:
                shutil.rmtree(job_dir, ignore_errors=True)
                continue

            mutation_input_features[oligo_name] = {
                "data_dir": str(job_dir),
                "name_idx": [meta["name"] for meta in chain_metadata],
                "chain_metadata": chain_metadata,
                "cleanup_path": job_dir,
            }
            if proposal:
                mutation_input_features[oligo_name]["return_row_identity"] = True
                mutation_input_features[oligo_name]["structure_source"] = str(structure_path)

        return mutation_input_features

    def prepare_mutation_output(
        self,
        mutation_output,
        protomers,
        evaluation_scores,
        runtime_config,
        *,
        mutation_manager=None,
    ):
        excluded_positions = prepare_exclude_sites(
            self.position_selector,
            evaluation_scores,
            protomers,
            runtime_config=runtime_config,
            mutator_alias=getattr(self, "alias", self.name),
        )

        for oligo_name, oligo_output in mutation_output.items():
            probs = oligo_output["sampling_probs"]
            offset = 0
            for proto in oligo_name:
                if proto not in protomers:
                    continue
                proto_obj = protomers[proto]
                if proto_obj.type != ProtomerTypes.PROTEIN:
                    continue
                proto_len = proto_obj.length
                proto_probs = probs[:, offset : offset + proto_len, :]
                frozen_positions = excluded_positions.get(proto, [])
                for pos in frozen_positions:
                    if pos >= proto_len:
                        continue
                    aa = proto_obj.sequence[pos]
                    aa_idx = self._aa_to_column.get(aa, None)
                    if aa_idx is None:
                        continue
                    proto_probs[:, pos, :] = 0.0
                    proto_probs[:, pos, aa_idx] = 1.0
                offset += proto_len

        sampled = sample_mutations_by_aa_probs(
            evaluation_scores,
            mutation_output,
            self.aa_order,
            self.mutation_weight,
            mutation_alias=getattr(self, "alias", None),
            runtime_config=runtime_config,
            sampling_manager=mutation_manager,
        )
        if mutation_manager is not None:
            edits, budget = sampled
            mutation_manager.add_mutations(edits, budget)
            return budget
