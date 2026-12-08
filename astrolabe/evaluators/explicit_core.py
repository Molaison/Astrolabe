"""Explicit Core evaluation and sample delivery for a standalone step 0."""

from dataclasses import asdict, dataclass, replace
from functools import partial
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from astrolabe.core.evaluation_conditions import (
    BioEmu2PropagationStart, Condition, FeatureMask, ResidueRef, RF3GroundTruthConformer,
    RF3ReplaceGroundTruthConformer, RNASecondaryStructure, StructureReference,
)
from astrolabe.evaluators.contract import EvaluationRequest, SampleKey, validate_condition_scope
from astrolabe.runtime.runtime_support import atomic_text_writer


_AF3_SCHEMA = "astrolabe.af3-explicit-core/v1"
_BIOEMU2_SCHEMA = "astrolabe.bioemu2-explicit-core/v1"
_ESMFOLD2_SCHEMA = "astrolabe.esmfold2-explicit-core/v1"
_RNABPFLOW_SCHEMA = "astrolabe.rnabpflow-explicit-core/v1"
_RF3_SCHEMA = "astrolabe.rf3-explicit-core/v1"
_RECEIPT = "core_evaluation.json"


def _feature_mask(spec):
    if not isinstance(spec, dict) or set(spec) - {"feature", "required", "sites", "msa", "templates"}:
        raise ValueError("Invalid explicit_core condition fields")
    if spec.get("feature") != "feature_mask":
        raise ValueError("explicit_core v1 supports only feature_mask conditions")
    sites = spec.get("sites")
    if not isinstance(sites, list) or any(
        not isinstance(site, dict)
        or set(site) != {"chain_id", "residue_index"}
        or not isinstance(site["chain_id"], str)
        for site in sites
    ):
        raise ValueError("explicit_core feature_mask sites require chain_id and 1-based residue_index")
    msa, templates = spec.get("msa"), spec.get("templates")
    if type(msa) is not bool or type(templates) is not bool:
        raise ValueError("explicit_core feature_mask requires boolean msa and templates fields")
    return Condition(
        FeatureMask(tuple(ResidueRef(**site) for site in sites), msa=msa, templates=templates),
        required=spec.get("required", True),
    )


def _bioemu2_start(spec):
    if (not isinstance(spec, dict) or spec.get("feature") != "bioemu2_propagation_start"
            or set(spec) - {"feature", "required", "reference"}):
        raise ValueError("BioEmu2 explicit_core supports bioemu2_propagation_start conditions")
    reference = spec.get("reference")
    if (not isinstance(reference, dict) or set(reference) - {"path", "format"}
            or not isinstance(reference.get("path"), str) or not reference["path"]
            or reference.get("format") not in (None, "mmcif")):
        raise ValueError("BioEmu2 propagation start requires a complete mmCIF reference")
    return Condition(BioEmu2PropagationStart(StructureReference(**reference)), required=spec.get("required", True))


def _rna_secondary_structure(spec):
    if (not isinstance(spec, dict) or spec.get("feature") != RNASecondaryStructure.feature.value
            or set(spec) - {"feature", "required", "chain_ids", "dot_bracket"}):
        raise ValueError("RNAbpFlow explicit_core supports inline RNA_secondary_structure conditions")
    chains, bracket = spec.get("chain_ids"), spec.get("dot_bracket")
    if (not isinstance(chains, list) or not all(isinstance(chain, str) and chain for chain in chains)
            or not isinstance(bracket, str) or not bracket):
        raise ValueError("RNAbpFlow secondary structure requires ordered chain_ids and a dot_bracket string")
    return Condition(RNASecondaryStructure(tuple(chains), dot_bracket=bracket), required=spec.get("required", True))


def _rf3_conformer(spec):
    if (not isinstance(spec, dict) or spec.get("feature") != "groundtruth_conformer"
            or set(spec) - {"feature", "mode", "required", "chain_id", "reference"}):
        raise ValueError("RF3 explicit_core supports groundtruth_conformer conditions")
    mode = spec.get("mode", "add")
    if mode not in ("add", "replace"):
        raise ValueError("RF3 groundtruth_conformer mode must be add or replace")
    chain = spec.get("chain_id")
    reference = spec.get("reference")
    if not isinstance(chain, str) or not chain:
        raise ValueError("RF3 groundtruth_conformer requires a ligand chain_id")
    if (not isinstance(reference, dict)
            or set(reference) - {"path", "format", "source_chain", "source_residue", "model_index"}
            or not isinstance(reference.get("path"), str) or not reference["path"]
            or reference.get("format") not in (None, "pdb", "mmcif")
            or (reference.get("source_chain") is not None
                and not isinstance(reference["source_chain"], str))
            or any(reference.get(key) is not None and type(reference[key]) is not int
                   for key in ("source_residue", "model_index"))):
        raise ValueError("RF3 groundtruth_conformer requires a PDB/mmCIF reference and valid source selectors")
    condition_type = RF3ReplaceGroundTruthConformer if mode == "replace" else RF3GroundTruthConformer
    return Condition(condition_type(chain, StructureReference(**reference)), required=spec.get("required", True))


_PROTOCOLS = {
    _AF3_SCHEMA: ("alphafold3", _feature_mask),
    _BIOEMU2_SCHEMA: ("bioemu2", _bioemu2_start),
    _ESMFOLD2_SCHEMA: ("esmfold2", None),
    _RNABPFLOW_SCHEMA: ("rnabpflow", _rna_secondary_structure),
    _RF3_SCHEMA: ("rf3", _rf3_conformer),
}


def parse_explicit_core(cfg):
    raw = cfg.get("explicit_core")
    if raw is None:
        return None
    if OmegaConf.is_config(raw):
        raw = OmegaConf.to_container(raw, resolve=True, throw_on_missing=True)
    if (not isinstance(raw, dict) or not isinstance(raw.get("schema"), str)
            or raw["schema"] not in _PROTOCOLS
            or set(raw) - {"schema", "rng_seeds", "conditions"}):
        supported = ", ".join(_PROTOCOLS)
        raise ValueError(
            f"explicit_core requires a supported schema ({supported}) with rng_seeds and optional conditions"
        )
    seeds = raw.get("rng_seeds")
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("explicit_core.rng_seeds must be a nonempty ordered list of distinct uint32 seeds")
    conditions = raw.get("conditions", [])
    if not isinstance(conditions, list):
        raise ValueError("explicit_core.conditions must be a list")
    if (cfg.get("steps") != 1 or cfg.get("proposal_only")
            or any(cfg.get(key) is not None for key in ("search", "recovery", "reference_selection"))):
        raise ValueError("explicit_core requires steps: 1 and excludes search, recovery, reference_selection and proposal_only")
    schema = raw["schema"]
    if schema == _BIOEMU2_SCHEMA:
        if len(seeds) != 1:
            raise ValueError("BioEmu2 explicit_core requires exactly one RNG seed")
        if len(conditions) != 1:
            raise ValueError("BioEmu2 explicit_core requires exactly one propagation start")
    if schema == _RNABPFLOW_SCHEMA and (len(seeds) != 1 or len(conditions) != 1):
        raise ValueError("RNAbpFlow explicit_core requires one RNG seed and one secondary structure")
    if schema == _ESMFOLD2_SCHEMA and (len(seeds) != 1 or conditions):
        raise ValueError("ESMFold2 explicit_core requires one RNG seed; declare protein modifications in the sequences")
    if schema == _RF3_SCHEMA and len(seeds) != 1:
        raise ValueError("RF3 explicit_core requires exactly one RNG seed")
    _, parse_condition = _PROTOCOLS[schema]
    return ExplicitCoreEvaluation(schema, tuple(seeds), tuple(parse_condition(spec) for spec in conditions))


@dataclass(frozen=True)
class ExplicitCoreEvaluation:
    schema: str
    rng_seeds: tuple[int, ...]
    conditions: tuple[Condition, ...]

    @property
    def evaluator_kind(self):
        return _PROTOCOLS[self.schema][0]

    def bind_inputs(self, inputs):
        if len(inputs) != 1:
            raise ValueError("explicit_core v1 requires exactly one folding state")
        (state, folding_input), = inputs.items()
        for index, condition in enumerate(self.conditions):
            try:
                validate_condition_scope(folding_input, condition.value)
                if self.schema == _RNABPFLOW_SCHEMA:
                    secondary = condition.value
                    if secondary.chain_ids != tuple(chain.id for chain in folding_input.chains):
                        raise ValueError("secondary structure chain order must match the complete RNA input")
                    bracket = secondary.dot_bracket
                    lengths = [len(chain.sequence) for chain in folding_input.rna_chains]
                    if [len(strand) for strand in bracket.split("+")] != lengths:
                        raise ValueError("dot bracket strand lengths differ from RNA sequence lengths")
                    from astrolabe.evaluators.wrappers.rnabpflow import dot_bracket_pairs

                    dot_bracket_pairs(bracket.replace("+", ""), sum(lengths))
            except ValueError as error:
                raise ValueError(f"explicit_core {state} condition {index}: {error}") from error
        return {
            state: replace(folding_input, rng_seeds=self.rng_seeds, conditions=self.conditions),
        }

    def capture(self, evaluator, output):
        if self.schema == _AF3_SCHEMA:
            from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

            if not isinstance(evaluator, AlphaFold3Evaluator):
                raise ValueError("explicit_core requires an AF3 evaluator")
            num_samples = getattr(evaluator.af3_conf, "num_samples", None)
            if (not evaluator.save_all_samples or type(num_samples) is not int or num_samples < 1
                    or not evaluator.af3_conf.run_inference):
                raise ValueError("explicit_core requires positive num_samples, run_inference and save_all_samples")
            expected = tuple(
                SampleKey(f"sample-{index}", seed)
                for seed in self.rng_seeds for index in range(num_samples)
            )
        elif self.schema == _BIOEMU2_SCHEMA:
            from astrolabe.evaluators.bioemu2 import BioEmu2Evaluator

            if not isinstance(evaluator, BioEmu2Evaluator) or evaluator.options["mode"] != "propagation":
                raise ValueError("BioEmu2 explicit_core requires a BioEmu2 evaluator in propagation mode")
            configured_seed = evaluator.options["seed"]
            if configured_seed is not None and configured_seed != self.rng_seeds[0]:
                raise ValueError("BioEmu2 evaluator seed conflicts with explicit_core.rng_seeds")
            num_samples = evaluator.options["num_samples"]
            expected = tuple(SampleKey(f"frame:{index}") for index in range(num_samples))
        elif self.schema == _RNABPFLOW_SCHEMA:
            from astrolabe.evaluators.rna import RnaEvaluator
            from astrolabe.evaluators.wrappers.rnabpflow import sample_seeds

            if not isinstance(evaluator, RnaEvaluator) or evaluator.backend != "rnabpflow":
                raise ValueError("explicit_core requires an RNAbpFlow evaluator")
            num_samples = evaluator.settings["samples_per_sequence"]
            seeds = sample_seeds(self.rng_seeds[0], num_samples)
            expected = tuple(SampleKey(f"Sample_{index}", seed) for index, seed in enumerate(seeds))
        elif self.schema == _RF3_SCHEMA:
            from astrolabe.core.component_contracts import INFERENCE_FIELDS
            from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator

            if not isinstance(evaluator, RoseTTAFold3Evaluator):
                raise ValueError("explicit_core requires an RF3 evaluator")
            num_samples = evaluator.rf3_conf.get(INFERENCE_FIELDS["rf3"]["samples"])
            if type(num_samples) is not int or num_samples < 1:
                raise ValueError("RF3 explicit_core requires a positive sample count")
            seed, = self.rng_seeds
            configured_seed = evaluator.rf3_conf.get("seed")
            if configured_seed is not None and configured_seed != seed:
                raise ValueError("RF3 evaluator seed conflicts with explicit_core.rng_seeds")
            expected = tuple(SampleKey(f"seed-{seed}_sample-{index}", seed) for index in range(num_samples))
        else:
            from astrolabe.evaluators.esmfold2 import ESMFold2Evaluator

            if not isinstance(evaluator, ESMFold2Evaluator):
                raise ValueError("explicit_core requires an ESMFold2 evaluator")
            num_samples = evaluator.runner.num_diffusion_samples
            if type(num_samples) is not int or num_samples < 1:
                raise ValueError("ESMFold2 explicit_core requires a positive diffusion sample count")
            configured_seed = evaluator.runner.seed
            if configured_seed is not None and configured_seed != self.rng_seeds[0]:
                raise ValueError("ESMFold2 evaluator seed conflicts with explicit_core.rng_seeds")
            sample_seed = self.rng_seeds[0] if num_samples == 1 else None
            expected = tuple(SampleKey(f"diffusion:{index}", sample_seed) for index in range(num_samples))
        return partial(self._evaluate, expected=expected, num_samples=num_samples, output=Path(output))

    def _evaluate(self, evaluator, inputs, runtime_config, *, expected, num_samples, output):
        state, = inputs
        if self.schema == _RF3_SCHEMA:
            runtime_config = {**runtime_config, "seed": self.rng_seeds[0], "rf3_explicit_core": True}
        request = EvaluationRequest(inputs, runtime_config)
        core = evaluator.evaluate_core(request)
        if core.request_id != request.request_id or len(core.predictions) != 1:
            raise ValueError("Core response does not identify the issued request and its one state")
        prediction, = core.predictions
        if (prediction.state != state or tuple(sample.key for sample in prediction.samples) != expected
                or prediction.selected not in expected):
            raise ValueError("Core response does not cover the ordered seed/sample request")
        _publish(core, prediction, self, num_samples, output)
        return core.scores


def _numeric_json(values):
    array = np.asarray(values)
    if array.dtype.kind == "f":
        array = np.where(np.isfinite(array), array, None)
    return array.tolist()


def _copy_sample(source, destination):
    if source.suffix.lower() == ".pdb":
        from Bio.PDB import MMCIFIO, PDBParser

        structure = PDBParser(QUIET=True).get_structure(destination.stem, source)
        writer = MMCIFIO()
        writer.set_structure(structure)
        with atomic_text_writer(destination) as stream:
            writer.save(stream)
        return
    with atomic_text_writer(destination) as stream:
        stream.write(source.read_text(encoding="utf-8"))


def _publish(core, prediction, plan, num_samples, output):
    state = prediction.state
    structures = output / "structures"
    legacy_coordinate = Path(core.scores.complex_paths[state])
    representative = structures / legacy_coordinate.name
    bioemu2 = plan.schema == _BIOEMU2_SCHEMA
    if not legacy_coordinate.is_file() or any(
        (sample.structure is None and (not bioemu2 or sample.key == prediction.selected))
        or (sample.structure is not None and not sample.structure.is_file())
        for sample in prediction.samples
    ):
        raise ValueError("Core did not materialize the required sample coordinates")
    af3 = plan.schema == _AF3_SCHEMA
    if not af3:
        structures.mkdir(parents=True, exist_ok=True)
        representative = structures / f"step_000_{state}_model.cif"
        if legacy_coordinate.resolve() != representative.resolve():
            _copy_sample(legacy_coordinate, representative)
    elif not representative.is_file():
        raise ValueError("AF3 Core did not publish the standard representative")

    provenance_path = output / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    prefix = representative.name.removesuffix("_model.cif")
    rows = []
    for sample in prediction.samples:
        coordinate = representative
        if sample.structure is None:
            coordinate = None
        elif sample.key != prediction.selected:
            sample_name = (f"seed-{sample.key.seed}_{sample.key.native_id}" if af3
                           else sample.key.native_id.replace(":", "-"))
            coordinate = structures / f"{prefix}_{sample_name}_model.cif"
            _copy_sample(sample.structure, coordinate)
        rows.append({
            "key": asdict(sample.key),
            "coordinate": coordinate.relative_to(output).as_posix() if coordinate is not None else None,
            **({"status": "completed"} if af3 else {}),
            "metrics": {
                metric.name: {
                    "unit": metric.unit,
                    "axes": [asdict(axis) for axis in metric.axes],
                    "values": _numeric_json(metric.values),
                }
                for metric in sample.metrics
            },
        })
    receipt_schema = plan.schema.replace("-core/v1", "-core-result/v1")
    receipt = {
        "schema": receipt_schema,
        "request_id": core.request_id,
        "state": state,
        "rng_seeds": plan.rng_seeds,
        "samples_per_seed": num_samples,
        "conditions": [asdict(condition) for condition in core.condition_receipts],
        "selected": asdict(prediction.selected),
        "samples": rows,
    }
    if af3:
        seed = plan.rng_seeds[0]
        receipt["legacy_first_seed"] = {
            "seed": seed,
            "sample_keys": [row["key"] for row in rows if row["key"]["seed"] == seed],
            "plddt_fraction": _numeric_json(core.scores.plddt[state]),
            "ptm": _numeric_json(core.scores.ptm[state]),
            "iptm": _numeric_json(core.scores.iptm[state]),
        }
    with atomic_text_writer(output / _RECEIPT) as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    provenance["core_evaluation"] = {
        "path": _RECEIPT,
        "schema": receipt_schema,
        "request_id": core.request_id,
    }
    with atomic_text_writer(provenance_path) as stream:
        json.dump(provenance, stream, indent=2, sort_keys=True)
        stream.write("\n")
