"""Score the exact current generated coordinates, without model inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from astrolabe.core.folding_input import DnaChain, Ligand, ProteinChain, RnaChain
from astrolabe.evaluators.base import Evaluator
from astrolabe.evaluators.contract import (
    CoreExecution,
    CoreInputField,
    EvaluatorContract,
    SampleKey,
    SamplePrediction,
    StatePrediction,
)
from astrolabe.evaluators.scores import ScoreArtifacts, Scores
from astrolabe.mutators.rfd4 import structure_sequences
from astrolabe.mutators.rfd4_types import ChainSpec
from astrolabe.proposal_input_files import observe_proposal_input_file


class GeneratedStructureEvaluator(Evaluator):
    preserves_generated_coordinates = True
    supports_candidate_input_preparation = True
    core_contract = EvaluatorContract(
        frozenset(), CoreExecution.CONTROL,
        frozenset({CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA, CoreInputField.CCD}),
    )

    def __init__(self, *, initial_structures: Mapping[str, str | Path]):
        self.initial_structures = {
            str(assembly): Path(path).expanduser().resolve()
            for assembly, path in initial_structures.items()
        }
        if not self.initial_structures:
            raise ValueError("generated_structure.initial_structures must map assembly to path")

    def evaluate(self, inputs=None, runtime_config=None):
        runtime_config = runtime_config or {}
        step = int(runtime_config.get("step", 0))
        if step < 0:
            raise ValueError("generated_structure requires a nonnegative step")
        paths = {}
        for assembly, folding_input in inputs.items():
            chains = []
            for chain in folding_input.chains:
                if isinstance(chain, ProteinChain) and not chain.ptms:
                    chains.append(ChainSpec(chain.id, chain.id, chain.sequence))
                elif step == 0 and isinstance(chain, (RnaChain, DnaChain)) and not chain.modifications:
                    kind = "rna" if isinstance(chain, RnaChain) else "dna"
                    chains.append(ChainSpec(chain.id, chain.id, chain.sequence, kind))
                elif (isinstance(chain, Ligand) and not chain.smiles
                      and chain.ccd_ids and len(chain.ccd_ids) == 1):
                    chains.append(ChainSpec(chain.id, chain.id, chain.ccd_ids[0], kind="ligand"))
                else:
                    raise ValueError("generated_structure requires canonical polymers or single-CCD ligand chains; RNA/DNA are initial inputs only")
            expected = {chain.chain: chain.sequence for chain in chains}
            if not chains or len(expected) != len(chains) or not any(c.kind != "ligand" for c in chains):
                raise ValueError("generated_structure requires unique chains and at least one polymer")
            if step == 0:
                if assembly not in self.initial_structures:
                    raise ValueError(f"Missing initial generated structure for {assembly}")
                path = self.initial_structures[assembly]
            else:
                record = runtime_config.get("generated_structure_records", {}).get(assembly)
                if record is None:
                    raise ValueError(f"Missing current-step generated structure for {assembly} at step {step}")
                if record["step"] != step:
                    raise ValueError(f"Stale generated structure for {assembly} at step {step}")
                origin_step = record.get("origin_step", step)
                if type(origin_step) is not int or not 1 <= origin_step <= step:
                    raise ValueError(f"Invalid generated structure supply origin for {assembly}")
                index_path = Path(record["index_path"])
                observe_proposal_input_file(index_path)
                index = json.loads(index_path.read_text())
                if (index["assembly"] != assembly
                        or index["attempt"] != record["attempt"]
                        or index["attempt"].partition(":")[0] != str(origin_step)
                        or index["validation"] != "generated_unrefolded"):
                    raise ValueError("Generated structure step/assembly ownership mismatch")
                for key in ("request_digest", "structure_digest"):
                    if index[key] != record[key]:
                        raise ValueError(f"Generated structure {key} mismatch")
                sequences = dict(index["sequences"])
                if len(sequences) != len(index["sequences"]) or sequences != expected:
                    raise ValueError("Generated structure sequence differs from evaluation input")
                path = index_path.parent / "rfd4.generated.cif"
                observe_proposal_input_file(path)
                content = path.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                file_record = index["files"][path.name]
                if (digest != record["structure_digest"]
                        or digest != file_record["sha256"]
                        or len(content) != file_record["size"]):
                    raise ValueError("Generated structure digest mismatch")
            use_author_identifiers = False
            if path.suffix.lower() in {".cif", ".mmcif"}:
                from Bio.PDB.MMCIF2Dict import MMCIF2Dict
                cif = MMCIF2Dict(str(path))
                positions = cif.get("_atom_site.label_seq_id", ())
                use_author_identifiers = bool(positions) and all(value in {".", "?"} for value in positions)
            if structure_sequences(path, tuple(chains), use_author_identifiers=use_author_identifiers) != expected:
                raise ValueError(f"Generated structure sequence differs from evaluation input for {assembly}")
            paths[assembly] = path
        return Scores(names=list(inputs), artifacts=ScoreArtifacts(structures=paths),
                      producer=str(getattr(self, "alias", None) or type(self).__name__))

    def _evaluate_core_projected(self, inputs, runtime_config):
        scores = self.evaluate(inputs, runtime_config)
        step = int(runtime_config.get("step", 0))
        predictions = []
        for assembly, path in scores.artifacts.structures.items():
            native_id = (
                str(runtime_config["generated_structure_records"][assembly]["attempt"])
                if step else "initial"
            )
            key = SampleKey(native_id)
            predictions.append(StatePrediction(assembly, (SamplePrediction(key, path),), key))
        return scores, tuple(predictions)
