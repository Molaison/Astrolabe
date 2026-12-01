"""Capture archive-free AF3 Raw for a configured native score envelope."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input
from astrolabe.evaluators.contract import CoreEvaluation, EvaluationRequest
from astrolabe.evaluators.utils import StandardScores

from .native_confidence_prediction import (
    MATRIX_FREE_PREDICTION_RAW_CODEC, MatrixFreePredictionRaw, _PLAN_VERSION,
    _default_plan, _freeze_states, _validate_states,
)
from .native_core_prediction import (
    CORE_CONDITIONS_CODEC, TYPED_FOLDING_INPUT_CODEC, TypedFoldingInputs,
    _load_folding_inputs, store_core_conditions,
)
from .native_prediction import FOLDING_INPUT_CODEC
from .native_scores import NATIVE_STRUCTURE_BYTES_CODEC, _write_exact
from .portable_native_state import _plain_config
from .store import DataStore, JSONCodec
from .types import Blob, key_for


_JSON = JSONCodec()
CONFIGURED_FROZEN_AF3_CODECS = (
    MATRIX_FREE_PREDICTION_RAW_CODEC,
    TYPED_FOLDING_INPUT_CODEC,
    FOLDING_INPUT_CODEC,
    CORE_CONDITIONS_CODEC,
    _JSON,
    NATIVE_STRUCTURE_BYTES_CODEC,
)
FROZEN_AF3_REFERENCE_CODECS = CONFIGURED_FROZEN_AF3_CODECS


def _store_folds(data: DataStore, inputs: Mapping[str, Input]) -> Blob:
    if not inputs:
        raise ValueError("Frozen AF3 requires at least one folding state")
    base = data.put({state: replace(fold, conditions=()) for state, fold in inputs.items()},
                    FOLDING_INPUT_CODEC)
    conditions = store_core_conditions(data, {state: fold.conditions for state, fold in inputs.items()
                                              if fold.conditions})
    return data.put(TypedFoldingInputs(base, conditions), TYPED_FOLDING_INPUT_CODEC)


def _validate_raw(data, raw, folds, plan):
    if (not isinstance(raw.request_id, str) or not raw.request_id
            or raw.plan_version != _PLAN_VERSION
            or raw.plan_identity != key_for((_PLAN_VERSION, plan))):
        raise ValueError("Invalid frozen AF3 request or confidence plan")
    states = _validate_states(data, raw, folds, plan)
    for state in states:
        for sample in state.samples:
            expected = f"seed-{sample.key.seed}_{sample.key.native_id}.cif"
            if sample.coordinates is None or sample.coordinates.relative_path.parts != (expected,):
                raise ValueError(f"{state.state} {sample.key}: missing or invalid frozen AF3 coordinates")
    return replace(raw, states=states)


def read_frozen_af3_raw(
    reference: Blob, data: DataStore, *, request_id: str | None = None,
    inputs: Mapping[str, Input] | None = None, runtime_config: Mapping[str, Any] | None = None,
) -> MatrixFreePredictionRaw:
    """Validate stored folds, plan, sample coverage and every sample CIF.

    Pass the expected request ID to bind this evidence to a dispatch. An
    optional input/config comparison uses the originally issued folds, before
    Core condition projection. The stored attachment bytes support cold reads
    even when the original condition paths are unavailable.
    """
    raw = data.get(reference, MATRIX_FREE_PREDICTION_RAW_CODEC)
    if request_id is not None and raw.request_id != request_id:
        raise ValueError("Frozen AF3 Raw request ID differs from the issued request")
    if inputs is not None and raw.folding != _store_folds(DataStore(), inputs):
        raise ValueError("Frozen AF3 Raw folding inputs differ from the issued request")
    if runtime_config is not None and raw.runtime_config != DataStore().put(_plain_config(runtime_config), _JSON):
        raise ValueError("Frozen AF3 Raw runtime config differs from the issued request")
    folds = _load_folding_inputs(data, raw.folding)
    if not folds or not isinstance(data.get(raw.runtime_config, _JSON), dict):
        raise ValueError("Frozen AF3 Raw requires folding states and a runtime config mapping")
    return _validate_raw(data, raw, folds, _default_plan(folds))


def read_configured_frozen_af3(
    scores: StandardScores, data: DataStore, *, request_id: str | None = None,
) -> MatrixFreePredictionRaw:
    """Read the frozen Raw bound to the original or restored representative scores.

    The score states and representative CIF bytes must match the selected
    sample of each Raw state. Pass the original dispatch ID when available.
    """
    if not isinstance(scores, StandardScores):
        raise TypeError("Configured frozen AF3 evidence requires StandardScores")
    reference = getattr(scores, "frozen_af3_raw", None)
    if not isinstance(reference, Blob):
        raise ValueError("StandardScores requires a frozen_af3_raw Blob")
    raw = read_frozen_af3_raw(reference, data, request_id=request_id)
    states = tuple(state.state for state in raw.states)
    paths = scores.complex_paths
    if tuple(scores.names) != states or not isinstance(paths, Mapping) or set(paths) != set(states):
        raise ValueError("StandardScores states do not match the frozen AF3 Raw states")
    for state in raw.states:
        selected = next(sample for sample in state.samples if sample.key == state.selected)
        expected = data.get(selected.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC)
        try:
            observed = Path(paths[state.state]).read_bytes()
        except (OSError, TypeError) as error:
            raise ValueError(f"{state.state}: representative CIF is unavailable for frozen AF3 Raw") from error
        if observed != expected:
            raise ValueError(f"{state.state}: representative CIF differs from the selected frozen AF3 sample")
    return raw


def _legacy_projection(core, raw, folds, directory, data) -> StandardScores:
    from astrolabe.evaluators.wrappers.alphafold3 import extract_plddt

    plddt, ptm, iptm, paths = {}, {}, {}, {}
    per_proto_plddt = defaultdict(list)
    predictions = {prediction.state: prediction for prediction in core.predictions}
    try:
        protomers, num_tokens = global_config.protomers, global_config.num_tokens
    except RuntimeError:
        protomers, num_tokens = {}, {}
    directory.mkdir(parents=True, exist_ok=True)
    for index, state in enumerate(raw.states):
        name = state.state
        prediction = predictions[name]
        first_seed = prediction.samples[0].key.seed
        plddt[name], ptm[name], iptm[name] = [], [], []
        first_seed_plddt = []
        for sample in prediction.samples:
            if sample.key.seed != first_seed:
                continue
            metrics = {metric.name: metric for metric in sample.metrics}
            atom_plddt = metrics["atom_plddt"]
            labels = atom_plddt.axes[0].labels
            by_chain = extract_plddt(
                (label.chain_id for label in labels),
                (label.residue_index for label in labels),
                atom_plddt.values,
            )
            first_seed_plddt.append(by_chain)
            plddt[name].append(np.array(list(chain.from_iterable(by_chain.values()))) / 100.0)
            ptm[name].append(metrics["ptm"].values)
            iptm[name].append(metrics["iptm"].values)
        chains = folds[name].chains
        if name in num_tokens and len(name) == len(chains) and all(proto in protomers for proto in name):
            for proto, fold_chain in zip(name, chains, strict=True):
                values = [sample.get(fold_chain.id, ()) for sample in first_seed_plddt]
                if any(len(row) != len(fold_chain.sequence) for row in values):
                    raise ValueError(f"AF3 {name} chain {fold_chain.id}: incomplete residue pLDDT")
                per_proto_plddt[proto].append(np.mean(values, axis=0) / 100.0)
        selected = next(sample for sample in state.samples if sample.key == state.selected)
        path = directory / f"state-{index}-model.cif"
        _write_exact(path, data.get(selected.coordinates.content, NATIVE_STRUCTURE_BYTES_CODEC))
        paths[name] = path
    return StandardScores(names=list(folds), plddt=plddt, ptm=ptm, iptm=iptm,
                          per_proto_scores=dict(per_proto_plddt), complex_paths=paths)


def capture_frozen_af3(
    evaluator, inputs: Mapping[str, Input], runtime_config: Mapping[str, Any], *,
    request_id: str, directory: Path, data: DataStore,
) -> StandardScores:
    """Capture AF3 Raw and project legacy scalar/residue scores from one call.

    The dispatch owns ``request_id`` and ``directory``. Selected CIFs remain
    there for native consumers. The caller commits the returned score envelope
    and its referenced Raw closure through the normal durability boundary.
    """
    from astrolabe.evaluators.alphafold3 import AlphaFold3Evaluator

    if not isinstance(evaluator, AlphaFold3Evaluator):
        raise TypeError("Frozen AF3 capture requires an AlphaFold3Evaluator")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("Frozen AF3 capture requires a request ID")
    folding = _store_folds(data, inputs)
    runtime = data.put(_plain_config(runtime_config), _JSON)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="frozen-af3-", dir=directory) as scratch:
        folds = _load_folding_inputs(data, folding, Path(scratch) / "conditions")
        plan = _default_plan(folds)
        coordinates = Path(scratch) / "coordinates"
        coordinates.mkdir()
        request = EvaluationRequest(folds, data.get(runtime, _JSON), request_id)
        core = evaluator.evaluate_core_for_frozen_confidence(request, sample_directory=coordinates)
        if (not isinstance(core, CoreEvaluation) or core.request_id != request_id
                or tuple(core.scores.names) != tuple(folds)):
            raise ValueError("AF3 Core reply does not match the issued request")
        raw = MatrixFreePredictionRaw(request_id, folding, runtime, _PLAN_VERSION,
                                     key_for((_PLAN_VERSION, plan)), _freeze_states(data, folds, plan, core))
        raw = _validate_raw(data, raw, folds, plan)
        scores = _legacy_projection(core, raw, folds, directory / "frozen-af3-structures", data)
    scores.frozen_af3_raw = data.put(raw, MATRIX_FREE_PREDICTION_RAW_CODEC)
    return scores
