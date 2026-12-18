"""Candidate score views that do not invoke a structural predictor."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from astrolabe.evaluators.evaluation_metric_reference import parse_score_expression
from astrolabe.runtime.runtime_usage import selected_losses


SEQUENCE_ONLY_LOSSES = frozenset({
    "net_charge", "hydrophobic_fraction", "max_hydrophobic_patch",
    "cys_count", "conserved_cys_preserved", "unpaired_cys_delta",
    "sequence_residue_fraction", "sequence_region_identity",
    "sequence_edge_region_identity", "rna_ensemble_defect",
    "nupack_ensemble_defect", "rna_structure_probability", "rna_ensemble_free_energy",
})


@dataclass(frozen=True)
class GeneratedStructureSource:
    """Existing explicit imports and current joint publications, without prediction."""

    producer: str
    initial_structures: Mapping[str, str | Path]

    preserves_generated_coordinates = True
    supports_candidate_input_preparation = True

    @property
    def alias(self) -> str:
        return self.producer

    @property
    def candidate_source(self) -> GeneratedStructureSource:
        """Enter the shared source dispatch without an Evaluator wrapper."""
        return self

    def read(self, inputs, runtime_config, *, step):
        if type(step) is not int or step < 0:
            raise ValueError("A structure source requires a nonnegative integer step")
        if step == 0:
            return initial_structure_scores(inputs, self.initial_structures, producer=self.producer)
        return generated_candidate_scores(
            inputs, runtime_config.get("generated_structure_records", {}), step=step, producer=self.producer,
        )


def sequence_candidate_scores(inputs):
    """Expose actual assembly names with no predicted metrics or artifacts."""
    from astrolabe.evaluators.scores import ScoreArtifacts, Scores

    return Scores(names=inputs, artifacts=ScoreArtifacts())


def _structure_input_chains(folding_input, *, initial, declared_chemistry=None):
    from astrolabe.core.folding_input import DnaChain, Ligand, ProteinChain, RnaChain
    from astrolabe.evaluators.contract import CoreInputField, populated_input_fields
    from astrolabe.mutators.rfd4_types import ChainSpec

    if declared_chemistry is not None:
        if not initial:
            raise ValueError("Declared topology is qualified only for explicit initial structures")
        declared_chemistry.verify_input(folding_input)
    for condition in (() if declared_chemistry is not None else folding_input.conditions):
        if condition.required:
            raise ValueError(f"A retained structure cannot execute required prediction condition {condition.feature.value}")
        logging.getLogger(__name__).warning(
            "Skipping optional prediction condition %s while reading a retained structure", condition.feature.value,
        )
    supported = {CoreInputField.PROTEIN, CoreInputField.RNA, CoreInputField.DNA, CoreInputField.CCD}
    if declared_chemistry is not None:
        supported.add(CoreInputField.USER_CCD)
    unsupported = populated_input_fields(folding_input) - supported
    if unsupported:
        fields = ", ".join(sorted(field.value for field in unsupported))
        raise ValueError(f"A retained structure cannot execute prediction input fields: {fields}")
    chains = []
    for chain in folding_input.chains:
        if isinstance(chain, ProteinChain) and not chain.ptms:
            chains.append(ChainSpec(chain.id, chain.id, chain.sequence))
        elif initial and isinstance(chain, (RnaChain, DnaChain)) and not chain.modifications:
            kind = "rna" if isinstance(chain, RnaChain) else "dna"
            chains.append(ChainSpec(chain.id, chain.id, chain.sequence, kind))
        elif isinstance(chain, Ligand) and not chain.smiles and chain.ccd_ids and len(chain.ccd_ids) == 1:
            chains.append(ChainSpec(chain.id, chain.id, chain.ccd_ids[0], kind="ligand"))
        else:
            raise ValueError("Structure sources require canonical polymers or single-CCD ligands; RNA/DNA are initial inputs only")
    if (not chains or len({chain.chain for chain in chains}) != len(chains)
            or not any(chain.kind != "ligand" for chain in chains)):
        raise ValueError("Structure sources require unique chains and at least one polymer")
    return tuple(chains)


def _verify_structure_sequence(path, chains):
    from astrolabe.mutators.rfd4 import structure_sequences

    use_author_identifiers = False
    if path.suffix.lower() in {".cif", ".mmcif"}:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict
        positions = MMCIF2Dict(str(path)).get("_atom_site.label_seq_id", ())
        use_author_identifiers = bool(positions) and all(value in {".", "?"} for value in positions)
    expected = {chain.chain: chain.sequence for chain in chains}
    if structure_sequences(path, chains, use_author_identifiers=use_author_identifiers) != expected:
        raise ValueError("Structure coordinates differ from the bound assembly sequences")


def initial_structure_scores(inputs, initial_structures, *, producer=None):
    """Read an explicit assembly-to-file assignment without claiming a generated sample."""
    from astrolabe.evaluators.evidence import StructureCoordinate
    from astrolabe.evaluators.scores import ScoreArtifact, ScoreArtifacts, ScoreOrigin, Scores, SourceStructure
    from astrolabe.core.proposal_input_files import observe_proposal_input_file

    paths, chemistry = {}, {}
    for assembly, folding_input in inputs.items():
        if assembly not in initial_structures:
            raise ValueError(f"Missing explicit initial structure for {assembly}")
        path = Path(initial_structures[assembly]).expanduser().resolve()
        observe_proposal_input_file(path)
        from astrolabe.config.startup_validation import declared_source_authorization

        authorized = declared_source_authorization(
            producer, assembly, required=bool(folding_input.conditions and folding_input.user_ccd),
        )
        if authorized is not None:
            authorized.verify(path, folding_input)
            chemistry[assembly] = authorized.chemistry
        chains = _structure_input_chains(folding_input, initial=True, declared_chemistry=chemistry.get(assembly))
        # The chemistry owner verifies the full physical chains and atom map.
        # RFD4's own reader continues rejecting its unsupported covalent inputs.
        if assembly not in chemistry:
            _verify_structure_sequence(path, chains)
        paths[assembly] = path
    origins = {assembly: ScoreOrigin(producer=producer, definition="explicit initial structure; no generated sample or prediction")
               for assembly in paths}
    sources = tuple(SourceStructure(ScoreArtifact(assembly, path, producer, None, None),
                                    StructureCoordinate.read(path), "imported", chemistry.get(assembly))
                    for assembly, path in paths.items())
    return Scores(names=inputs, artifacts=ScoreArtifacts(structures=paths, origins=origins, sources=sources), origins=origins)


def generated_candidate_scores(inputs, records, *, step, producer=None):
    """Read only the current candidate's explicitly bound generated publications."""
    from astrolabe.design.generated_structure import read_generated_publication
    from astrolabe.evaluators.contract import SampleKey
    from astrolabe.evaluators.evidence import StructureCoordinate
    from astrolabe.evaluators.scores import ScoreArtifact, ScoreArtifacts, ScoreOrigin, Scores, SourceStructure

    if type(step) is not int or step < 1:
        raise ValueError("Generated candidate sources require a positive step")
    paths, origins, samples = {}, {}, []
    for assembly, folding_input in inputs.items():
        record = records.get(assembly)
        if record is None:
            raise ValueError(f"Missing current-step generated structure for {assembly} at step {step}")
        origin_step = record.get("origin_step", step)
        if record["step"] != step or type(origin_step) is not int or not 1 <= origin_step <= step:
            raise ValueError(f"Stale or invalid generated structure origin for {assembly} at step {step}")
        index, path = read_generated_publication(record["index_path"])
        if (index["assembly"] != assembly or index["attempt"] != record["attempt"]
                or index["attempt"].partition(":")[0] != str(origin_step)):
            raise ValueError("Generated structure step/assembly/attempt ownership mismatch")
        for key in ("request_digest", "structure_digest"):
            if index[key] != record[key]:
                raise ValueError(f"Generated structure {key} differs from its candidate binding")
        chains = _structure_input_chains(folding_input, initial=False)
        expected = {chain.chain: chain.sequence for chain in chains}
        if (dict(index["sequences"]) != expected
                or {(chain["chain"], chain["kind"]) for chain in index["chains"]}
                != {(chain.chain, chain.kind) for chain in chains}):
            raise ValueError("Generated structure sequence/chain identity differs from candidate input")
        _verify_structure_sequence(path, chains)
        paths[assembly] = path
        origins[assembly] = ScoreOrigin(
            producer=producer, request_id=index["request_digest"],
            definition=f"generated_unrefolded; attempt={index['attempt']}; origin_step={origin_step}; step={step}",
        )
        samples.append(ScoreArtifact(assembly, path, producer, index["request_digest"], SampleKey(index["attempt"])))
    sources = tuple(SourceStructure(artifact, StructureCoordinate.read(artifact.path), "generated") for artifact in samples)
    return Scores(names=inputs, artifacts=ScoreArtifacts(structures=paths, samples=tuple(samples), origins=origins, sources=sources),
                  origins=origins)


def validate_sequence_only_stage(stage_name, effective_stage, loss_config) -> list[str]:
    """Check consumers after the stage owner resolves an empty alias selection."""
    from astrolabe.config.loss_metadata import loss_index
    from astrolabe.evaluators.evaluation_metric_reference import loss_reference_aliases, score_expression_names

    stage = {key: value for key, value in effective_stage.items() if key != "_entrance"}
    terms, implicit = selected_losses({"loss": loss_config, "stages": {"default": stage}})
    errors = []
    prefix = f"stages.{stage_name}.evaluator: [] supplies no prediction"
    for alias, term in terms.items():
        kind = term.get("_type", alias)
        if kind not in SEQUENCE_ONLY_LOSSES:
            errors.append(
                f"{prefix}; active Loss {alias!r} ({kind}) has no sequence-only input contract. "
                "Select a real producer for its required structures or model metrics, "
                "or remove it from this stage's active_loss_terms."
            )
    for kind in sorted((implicit & loss_index().keys()) - SEQUENCE_ONLY_LOSSES):
        errors.append(
            f"{prefix}; implicit Loss {kind!r} requires a producer. "
            "Select a real Evaluator or remove this Loss from the stage expressions."
        )
    if stage.get("transition_consistency_gate"):
        errors.append(f"{prefix}; transition_consistency_gate requires structures from a real producer")
    expressions = loss_config.get("expression_terms") or {}
    pending = [stage.get(field) for field in (
        "weighted_score_expression", "acceptance_threshold", "acceptance_gate",
        "early_stopping", "prefix_early_stopping",
    )]
    active = stage.get("active_loss_terms")
    pending.extend(expressions[name] for name in active or () if name in expressions)
    visited = set()
    while pending:
        expression = pending.pop()
        if not isinstance(expression, (str, int, float)) or expression == "":
            continue
        parsed = parse_score_expression(expression)
        loss_aliases = set(loss_config.get("loss_terms") or {}) | set(expressions) | loss_index().keys()
        referenced_losses = loss_reference_aliases(parsed, loss_aliases)
        model_references = [ref for ref in parsed.references
                            if ref.producer_kind == "evaluator" or ref.producer_kind is None
                            and not (ref.metric == "value" and ref.alias in referenced_losses)]
        if model_references:
            references = ", ".join(map(str, model_references))
            errors.append(f"{prefix}; model metric references have no producer: {references}")
        for name in score_expression_names(parsed, loss_aliases) | parsed.loss_attributes | parsed.best_direct_terms:
            if name in expressions and name not in visited:
                visited.add(name)
                pending.append(expressions[name])
    return errors
