from collections.abc import Sequence
import json
import logging
from numbers import Integral
from pathlib import Path

import numpy as np
import sys

from astrolabe.core.binding_site import ChainPositions, parse_chain_positions
from astrolabe.core.chain_resolution import (
    chain_ids_for_oligo,
    resolve_selector_chain_ids,
)
from astrolabe.evaluators.confidence_sidecar import resolve_af3_confidence_path
from astrolabe.evaluators.scores import CONFIDENCE_ALIASES, ScoreOrigin, confidence_scale, same_score_publication
from astrolabe.config.loss_config import resolve_confidence_selectors
from astrolabe.losses.base import (
    loss_registry,
    resolve_loss_runtime_context,
    scoped_score_observations,
)
from astrolabe.losses.sample_confidence import mean_sample_scores, selected_sample_confidence
from astrolabe.losses.utils import pae_residue_aggregation
from astrolabe.selectors.spec import SAMPLE


def _chain_pair_values(eval_result, assembly, metric, *, raw=False):
    """Read chain summaries through the typed overall-score scope."""
    observations = scoped_score_observations(
        eval_result, metric, assembly, scope="overall", chain_summary=True
    )
    if raw:
        return [observation.metric.values for observation in observations]
    values = []
    for observation in observations:
        value = np.asarray(observation.metric.values)
        if metric in {"chain_pair_iptm", "chain_ptm"}:
            value = value * confidence_scale("iptm" if metric.endswith("iptm") else "ptm", observation.metric.unit)
        elif metric.endswith(("pae", "pae_min", "pde", "pde_min", "gpde", "gpde_min")):
            value = value * confidence_scale("pae", observation.metric.unit)
        values.append(value)
    return values


def _selected_confidence(eval_result, metric, selector, *, rank, selector_context):
    from astrolabe.selectors.selection import SelectionContext, Site
    from astrolabe.selectors.utils import select

    context = selector_context
    if context is None:
        context = SelectionContext.from_evaluation(eval_result, resolve_loss_runtime_context().protomers)
    selected = select(selector, context, ligand_atoms=False).sites
    scores = {}
    for name in eval_result.names:
        expected = {
            entry.site(pos) for entry in context.chains
            if entry.complex == name and entry.sequence is not None
            for pos in range(1, len(entry.sequence) + 1)
        }
        selected_sites = selected & expected
        if not selected_sites:
            raise ValueError(f"{metric} selector selected no polymer positions in {name!r}")
        records = eval_result.confidence.read(
            metric, name, scope="per_residue" if rank == 1 else "residue_pair",
        ).require()
        means = []
        for record in records:
            observation = record.metric
            array = np.asarray(observation.values)
            if array.ndim != rank or len(observation.axes) != rank:
                raise ValueError(f"{metric} selector requires rank-{rank} observations for {name!r}")
            indices = []
            for dimension, axis in enumerate(observation.axes):
                if (axis.kind not in {"residue", "token"} or axis.labels is None
                        or len(axis.labels) != array.shape[dimension]):
                    raise ValueError(f"{metric} selector requires a verified residue/token score axis for {name!r}")
                sites = []
                for label in axis.labels:
                    if not isinstance(label.residue_index, Integral) or label.atom_name is not None:
                        raise ValueError(f"{metric} selector: unmapped polymer axis label {label}")
                    sites.append(Site(name, label.chain_id, label.residue_index))
                if len(set(sites)) != len(sites) or not set(sites) <= expected:
                    raise ValueError(f"{metric} selector: ambiguous or unmapped axis for {name!r}")
                if not selected_sites <= set(sites):
                    raise ValueError(f"{metric} selector: selected positions missing from axis {dimension} for {name!r}")
                indices.append(np.flatnonzero([site in selected_sites for site in sites]))
            subset = array[indices[0]] if rank == 1 else array[np.ix_(*indices)]
            means.append(np.mean(subset) * confidence_scale(metric, observation.unit))
        scores[name] = float(np.mean(means))
    return scores


def _pair_confidence(
    eval_result, metric, normalize_factor, selector, selector_mode, left, right,
    selector_context, selector_protomers,
):
    source, specs = resolve_confidence_selectors(
        metric, {"selector_mode": selector_mode, "selector": selector, "left": left, "right": right},
    )
    if source == SAMPLE:
        selectors = (specs["selector"],) * 2 if "selector" in specs else (specs["left"], specs["right"])
        scores = selected_sample_confidence(
            eval_result, metric, selectors,
            protomers=selector_protomers if selector_protomers is not None else resolve_loss_runtime_context().protomers,
        )
        return {name: score / normalize_factor for name, score in scores.items()}
    if specs:
        scores = _selected_confidence(
            eval_result, metric, specs["selector"], rank=2, selector_context=selector_context,
        )
        return {name: score / normalize_factor for name, score in scores.items()}
    return {
        name: eval_result.confidence.mean(metric, name) / normalize_factor
        for name in eval_result.names
    }


@loss_registry.register(description="Mean predicted aligned error (PAE) score",
                        optional_params=["normalize_factor", "selector", "left", "right"],
                        result_scope="object")
def pae(eval_result, normalize_factor=20, selector=None, *, selector_mode=None, left=None, right=None,
        selector_context=None, selector_protomers=None):
    return _pair_confidence(
        eval_result, "pae", normalize_factor, selector, selector_mode, left, right,
        selector_context, selector_protomers,
    )


@loss_registry.register(description="Mean predicted distance error (PDE) score",
                        optional_params=["normalize_factor", "selector", "left", "right"],
                        result_scope="object")
def pde(eval_result, normalize_factor=20, selector=None, *, selector_mode=None, left=None, right=None,
        selector_context=None, selector_protomers=None):
    return _pair_confidence(
        eval_result, "pde", normalize_factor, selector, selector_mode, left, right,
        selector_context, selector_protomers,
    )


@loss_registry.register(description="Mean predicted TM score", result_scope="object", unit="unitless")
def ptm(eval_result):
    """Calculate mean predicted TM score."""
    return {name: eval_result.confidence.mean("ptm", name) for name in eval_result.names}


@loss_registry.register(description="Mean predicted LDDT score normalized to [0,1]",
                        optional_params=["selector"], result_scope="object", unit="fraction")
def plddt(eval_result, selector=None, *, selector_mode=None, selector_context=None, selector_protomers=None):
    """Calculate mean predicted LDDT score."""
    source, specs = resolve_confidence_selectors("plddt", {"selector_mode": selector_mode, "selector": selector})
    if source == SAMPLE:
        return selected_sample_confidence(
            eval_result, "plddt", (specs["selector"],),
            protomers=selector_protomers if selector_protomers is not None else resolve_loss_runtime_context().protomers,
        )
    if specs:
        return _selected_confidence(
            eval_result, "plddt", specs["selector"], rank=1, selector_context=selector_context,
        )
    return {name: eval_result.confidence.mean("plddt", name) for name in eval_result.names}


@loss_registry.register(description="Mean interfacial predicted TM score", result_scope="object", unit="unitless")
def iptm(eval_result):
    """Calculate mean interfacial predicted TM score."""
    return {name: eval_result.confidence.mean("iptm", name) for name in eval_result.names}


def _infer_binder_selector_for_oligo(oligo_name: str, *, runtime_context=None) -> str | None:
    try:
        from astrolabe.core.binding_site import parse_binding_site

        spec = parse_binding_site(
            resolve_loss_runtime_context(runtime_context).input_factory.binding_site,
            oligo_name=oligo_name,
        )
        if spec is not None:
            return str(spec.binder.chain)
    except Exception:
        return None
    return None


def _parse_target_hotspot_target(raw_target) -> ChainPositions:
    if isinstance(raw_target, Sequence) and not isinstance(raw_target, (str, bytes)):
        parsed = [parse_chain_positions(str(item)) for item in raw_target]
        chains = {item.chain for item in parsed}
        if len(chains) != 1:
            raise ValueError(
                f"target_hotspot_plddt.target must use one chain selector, got {sorted(chains)}"
            )
        positions: list[int] = []
        seen: set[int] = set()
        for item in parsed:
            for pos in item.positions:
                if pos not in seen:
                    seen.add(pos)
                    positions.append(pos)
        target = ChainPositions(chain=parsed[0].chain, positions=tuple(positions))
    else:
        target = parse_chain_positions(str(raw_target))
    if not target.positions:
        raise ValueError("target_hotspot_plddt.target requires explicit residue position(s).")
    return target


def _resolve_plddt_arrays_for_selector(eval_result, *, oligo_name: str, selector: str) -> list[np.ndarray]:
    chain_ids = resolve_selector_chain_ids(oligo_name, selector)
    if not chain_ids:
        return []

    publication = eval_result.confidence.read("plddt", oligo_name)
    if ("plddt", oligo_name) in eval_result.availability:
        publication.require()
    origin = eval_result.metric_origin(publication.scope, "plddt", oligo_name)
    ordered_chain_ids = chain_ids_for_oligo(oligo_name)
    chain_slots = {}
    proto_counts = {}
    for chain_id, proto in zip(ordered_chain_ids, str(oligo_name)):
        chain_slots[chain_id] = (proto, proto_counts.get(proto, 0))
        proto_counts[proto] = proto_counts.get(proto, 0) + 1

    # The legacy projection already describes protomer residue positions. An
    # assembly summary or unmapped assembly vector must not suppress it, but a
    # retained projection from another publication cannot repair a newer score.
    resolved = []
    for chain_id in chain_ids:
        proto, occurrence = chain_slots[chain_id]
        records = eval_result.per_residue.protomer_observations("plddt", proto)
        proto_origin = eval_result.protomer_origin("plddt", proto, oligo_name)
        if occurrence >= len(records) or not same_score_publication(origin, proto_origin):
            break
        observation = records[occurrence].metric
        array = np.asarray(observation.values, dtype=float)
        if array.ndim != 1 or not array.size or not np.all(np.isfinite(array)):
            raise ValueError("target_hotspot_plddt requires complete protomer residue observations")
        resolved.append(array * confidence_scale("plddt", observation.unit))
    if len(resolved) == len(chain_ids):
        return resolved

    if publication.observations or ("plddt", oligo_name) in eval_result.availability:
        records = publication.require()
        # Preserve the sole single-chain legacy vector without publishing a
        # residue axis or inferring correspondence among multiple native samples.
        if len(records) == len(ordered_chain_ids) == 1:
            observation = records[0].metric
            array = np.asarray(observation.values)

            def in_current_source(producer, request_id):
                # Native history survives merge. Only identities compatible
                # with the effective metric publication can make it ambiguous.
                # Unknown source fields remain conservative, not proof that
                # historical samples belong to a different publication.
                return ((origin.producer is None or producer is None or producer == origin.producer)
                        and (origin.request_id is None or request_id is None or request_id == origin.request_id))

            native_samples = {(record.producer, record.request_id, record.sample)
                              for owner in eval_result.scopes.values() for record in owner.native
                              if record.subject == oligo_name and record.metric.name in eval_result.confidence.native_names["plddt"]
                              and in_current_source(record.producer, record.request_id)}
            native_samples.update((artifact.producer, artifact.request_id, artifact.sample)
                                  for artifact in eval_result.artifacts.samples if artifact.assembly == oligo_name
                                  and in_current_source(artifact.producer, artifact.request_id))
            if (array.ndim == 1 and all(axis.labels is None and axis.kind in {"unmapped_position", "summary_component"}
                                       for axis in observation.axes)
                    and len(native_samples) <= 1
                    and (origin.publication_id is not None
                         or (origin.producer is not None and origin.request_id is not None))):
                return [array * confidence_scale("plddt", observation.unit)]
        if publication.scope != "per_residue":
            raise ValueError("target_hotspot_plddt requires per-residue confidence, not a scalar summary")
        arrays = []
        for record in records:
            observation = record.metric
            (axis,) = observation.axes
            if axis.kind not in {"residue", "token"} or axis.labels is None:
                raise ValueError("target_hotspot_plddt requires a verified residue/token axis")
            labels = [(label.chain_id, label.residue_index) for label in axis.labels]
            if len(set(labels)) != len(labels) or any(label.atom_name is not None for label in axis.labels):
                raise ValueError("target_hotspot_plddt received ambiguous polymer labels")
            for chain_id in chain_ids:
                positions = sorted(position for chain, position in labels if chain == chain_id and isinstance(position, Integral))
                if not positions or positions != list(range(1, len(positions) + 1)):
                    raise ValueError(f"target_hotspot_plddt requires contiguous labelled positions for chain {chain_id}")
                indices = [labels.index((chain_id, position)) for position in positions]
                arrays.append(np.asarray(observation.values)[indices] * confidence_scale("plddt", observation.unit))
        return arrays

    return []


def _mean_summary_array(
    mats,
    *,
    expected_ndim: int,
    context: str,
) -> np.ndarray:
    averaged = np.mean(np.stack([_to_numpy_float_array(m) for m in mats]), axis=0)
    averaged = np.asarray(averaged, dtype=float)
    while averaged.ndim > expected_ndim and averaged.shape[0] == 1:
        averaged = averaged[0]
    if averaged.ndim != expected_ndim:
        raise ValueError(
            f"{context}: expected {expected_ndim}D summary after averaging, got shape {tuple(averaged.shape)}."
        )
    if not np.all(np.isfinite(averaged)):
        raise ValueError(f"{context}: confidence summaries must be finite.")
    return averaged


def _mean_chain_vector(mats, *, context: str) -> np.ndarray:
    averaged = _mean_summary_array(mats, expected_ndim=1, context=context)
    if averaged.shape[0] < 1:
        raise ValueError(f"{context}: expected at least one chain, got shape {tuple(averaged.shape)}.")
    return averaged


def _mean_chain_pair_matrix(mats, *, context: str) -> np.ndarray:
    averaged = _mean_summary_array(mats, expected_ndim=2, context=context)
    if averaged.shape[0] != averaged.shape[1] or averaged.shape[0] < 2:
        raise ValueError(
            f"{context}: expected square chain-pair matrix with >=2 chains, got shape {tuple(averaged.shape)}."
        )
    return averaged


@loss_registry.register(
    name="binder_iptm",
    description="Binder chain interface pTM (Protenix chain_iptm definition: mean of chain_pair_iptm pairs involving binder chain)",
    optional_params=["binder_chain"],
    supports_oligomer_specific=True,
    result_scope="object", unit="unitless",
)
def binder_iptm(eval_result, binder_chain: str | None = None):
    """
    Compute binder-chain iPTM from complex outputs.

    Definition (aligned to Protenix `chain_iptm`):
      - Let M be the per-chain-pair iPTM matrix (`chain_pair_iptm`) for a complex.
      - binder_iptm = mean_j!=b M[b, j]
        (for 2-chain A/B complex, this equals M[A,B] == M[B,A]).

    Notes:
      - This is a *complex* metric; binder-only single-chain folds do not define an interface.
      - If binder_chain is not provided, we try to infer it from input_factory.binding_site (binder.chain).
    """
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        selector = binder_chain or _infer_binder_selector_for_oligo(oligo_name) or "B"
        mats = _chain_pair_values(eval_result, oligo_name, "chain_pair_iptm")
        if not mats:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")
        averaged = _mean_chain_pair_matrix(
            mats,
            context="binder_iptm.chain_pair_iptm",
        )
        n = int(averaged.shape[0])
        b_indices = _resolve_chain_indices_for_oligo(
            oligo_name,
            str(selector),
            matrix_size=n,
            context="binder_iptm.binder_chain",
        )
        if not b_indices:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")
        by_chain_vals: list[float] = []
        for b_idx in b_indices:
            vals = [float(averaged[b_idx, j]) for j in range(n) if j != b_idx]
            if vals:
                by_chain_vals.append(float(np.mean(vals)))
        if not by_chain_vals:
            raise ValueError(f"Missing selected confidence values for {oligo_name!r}")
        scores[oligo_name] = float(np.mean(by_chain_vals))
    return scores


@loss_registry.register(
    name="chain_pair_iptm",
    description="Mean chain-pair iPTM for the selected chain_a/chain_b pairs",
    required_params=["chain_a", "chain_b"],
    supports_oligomer_specific=True,
    result_scope="object", unit="unitless",
)
def chain_pair_iptm(eval_result, chain_a, chain_b):
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        mats = _chain_pair_values(eval_result, oligo_name, "chain_pair_iptm")
        if not mats:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")
        averaged = _mean_chain_pair_matrix(
            mats,
            context="chain_pair_iptm.chain_pair_iptm",
        )
        pairs = _resolve_chain_pair_indices(
            oligo_name,
            chain_a=chain_a,
            chain_b=chain_b,
            matrix_size=int(averaged.shape[0]),
            context="chain_pair_iptm",
        )
        values = [float(averaged[left, right]) for left, right in pairs]
        if not values:
            raise ValueError(f"Missing selected confidence values for {oligo_name!r}")
        scores[oligo_name] = float(np.mean(values))
    return scores


@loss_registry.register(
    name="binder_ptm",
    description="Binder chain pTM (from per-chain chain_ptm in AF3/Protenix summary_confidence)",
    optional_params=["binder_chain"],
    supports_oligomer_specific=True,
    result_scope="object", unit="unitless",
)
def binder_ptm(eval_result, binder_chain: str | None = None):
    """
    Compute binder-chain pTM from model summary outputs when available.

    This aligns to AF3/Protenix-style `chain_ptm` arrays, where `chain_ptm[i]`
    corresponds to chain i (A=0, B=1, ...).
    """
    scores: dict[str, float] = {}
    for oligo_name in eval_result.names:
        selector = binder_chain or _infer_binder_selector_for_oligo(oligo_name) or "B"
        mats = _chain_pair_values(eval_result, oligo_name, "chain_ptm")
        if not mats:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")
        averaged = _mean_chain_vector(
            mats,
            context="binder_ptm.chain_ptm",
        )
        n = int(averaged.shape[0])
        b_indices = _resolve_chain_indices_for_oligo(
            oligo_name,
            str(selector),
            matrix_size=n,
            context="binder_ptm.binder_chain",
        )
        if not b_indices:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")
        vals = [float(averaged[b_idx]) for b_idx in b_indices if b_idx < n]
        if not vals:
            raise ValueError(f"Missing selected confidence values for {oligo_name!r}")
        scores[oligo_name] = float(np.mean(vals))
    return scores


@loss_registry.register(
    name="target_hotspot_plddt",
    description="Mean residue-level pLDDT over an explicitly configured target hotspot window",
    required_params=["target"],
    supports_oligomer_specific=True,
    result_scope="object", unit="fraction",
)
def target_hotspot_plddt(eval_result, target):
    spec = _parse_target_hotspot_target(target)
    scores: dict[str, float] = {}
    for oligo_name in getattr(eval_result, "names", []):
        arrays = _resolve_plddt_arrays_for_selector(
            eval_result,
            oligo_name=oligo_name,
            selector=str(spec.chain),
        )
        if not arrays:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")

        selected_vals: list[float] = []
        for arr in arrays:
            if arr.ndim != 1:
                arr = np.asarray(arr, dtype=float).reshape(-1)
            missing = [pos for pos in spec.positions if pos <= 0 or pos > len(arr)]
            if missing:
                raise ValueError(
                    f"target_hotspot_plddt.target positions {missing!r} fall outside selector {spec.chain!r} "
                    f"length {len(arr)} for oligo {oligo_name!r}."
                )
            selected_vals.extend(float(arr[pos - 1]) for pos in spec.positions)
        if not selected_vals:
            raise ValueError(f"Missing selected confidence values for {oligo_name!r}")
        scores[oligo_name] = float(np.mean(selected_vals))
    return scores


intra_chain_keys = [
    "intra_contact_lis",
    "intra_iptm",
    "intra_lis",
    "intra_pae_min",
]
cross_chain_keys = [
    "cross_contact_lis",
    "cross_iptm",
    "cross_lis",
    "cross_pae_min",
]


def _chain_pair_matrices(eval_result, oligo_name, metric, *, cross_chain):
    """Require complete square observations before selecting their diagonals."""
    values = _chain_pair_values(eval_result, oligo_name, metric, raw=True)
    matrices = [
        np.asarray(value, dtype=float)
        for value in values
    ]
    if not matrices:
        raise ValueError(f"Missing {metric} observations for {oligo_name!r}")
    shape = matrices[0].shape
    minimum_size = 2 if cross_chain else 1
    if (len(shape) != 2 or shape[0] != shape[1] or shape[0] < minimum_size
            or any(matrix.shape != shape or not np.all(np.isfinite(matrix)) for matrix in matrices)):
        raise ValueError(
            f"{metric} requires finite square chain-pair observations with "
            f"at least {minimum_size} chains for {oligo_name!r}"
        )
    return matrices


# These wrappers forward raw chain summaries without converting producer units;
# their overridable metric key also makes a fixed result unit inappropriate.
for key in intra_chain_keys:
    chain_pair_key = key.replace("intra", "chain_pair")

    @loss_registry.register(
        name=key,
        description=f"Mean intra-chain {key.replace('_', ' ')} score",
        supports_oligomer_specific=True,
        result_scope="object",
    )
    def intra_chain_loss(eval_result, _chain_pair_key=chain_pair_key):
        """Calculate mean intra-chain loss."""
        scores = {}
        for oligo_name in eval_result.names:
            score_mats = _chain_pair_matrices(
                eval_result, oligo_name, _chain_pair_key, cross_chain=False,
            )
            first = score_mats[0]
            mask = np.eye(int(first.shape[0]), dtype=bool)
            scores[oligo_name] = float(
                np.mean([np.asarray(s, dtype=float)[mask] for s in score_mats])
            )
        return scores


for key in cross_chain_keys:
    chain_pair_key = key.replace("cross", "chain_pair")

    @loss_registry.register(
        name=key,
        description=f"Mean cross-chain {key.replace('_', ' ')} score",
        supports_oligomer_specific=True,
        result_scope="object",
    )
    def cross_chain_loss(eval_result, _chain_pair_key=chain_pair_key):
        """Calculate mean cross-chain loss."""
        scores = {}
        for oligo_name in eval_result.names:
            score_mats = _chain_pair_matrices(
                eval_result, oligo_name, _chain_pair_key, cross_chain=True,
            )
            first = score_mats[0]
            mask = ~np.eye(int(first.shape[0]), dtype=bool)
            scores[oligo_name] = float(
                np.mean([np.asarray(s, dtype=float)[mask] for s in score_mats])
            )
        return scores


def _stack_pae_matrices(value) -> list[np.ndarray]:
    if value is None:
        return []
    if isinstance(value, list):
        mats = value
    else:
        mats = [value]
    out: list[np.ndarray] = []
    for m in mats:
        try:
            arr = _to_numpy_float_array(m)
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] >= 2:
            out.append(arr)
    return out


def _maybe_get_runtime_value(name: str, *, runtime_context=None):
    try:
        ctx = resolve_loss_runtime_context(runtime_context)
        if name == "raw_model_results_dir":
            return ctx.runtime_resources.raw_model_results_dir
        if name == "step":
            return ctx.current_run_state.step
        raise KeyError(name)
    except (AttributeError, RuntimeError, KeyError):
        return None


def _load_af3_residue_level_pae_matrices(
    oligo_name: str, *, structure_path=None
) -> list[np.ndarray]:
    if structure_path is None or not Path(structure_path).name.endswith("_model.cif"):
        return []
    raw_model_results_dir = _maybe_get_runtime_value("raw_model_results_dir")
    step_value = _maybe_get_runtime_value("step")
    step_value = 0 if step_value is None else int(step_value)
    identifier = f"step_{step_value:03d}_{oligo_name}"
    confidence_path = resolve_af3_confidence_path(
        structure_path,
        raw_model_results_dir=raw_model_results_dir,
        identifier=identifier,
        oligo_name=oligo_name,
    )
    if confidence_path is None:
        return []

    # Filename discovery alone cannot bind another request's coordinates.
    native_path = confidence_path.with_name(confidence_path.name.removesuffix("_confidences.json") + "_model.cif")
    if (not native_path.is_file() or not Path(structure_path).is_file()
            or native_path.read_bytes() != Path(structure_path).read_bytes()):
        return []

    try:
        with confidence_path.open("r", encoding="utf-8") as handle:
            confidence_finegrain = json.load(handle)
        token_count = len(confidence_finegrain["token_res_ids"])
        if (len(confidence_finegrain["token_chain_ids"]) != token_count
                or np.asarray(confidence_finegrain["pae"]).shape != (token_count, token_count)):
            return []
        pae_residue, residue_labels = pae_residue_aggregation(
            confidence_finegrain["token_res_ids"],
            confidence_finegrain["token_chain_ids"],
            confidence_finegrain["pae"],
        )
    except Exception as exc:
        logging.warning(
            "Failed to load AF3 residue-level PAE from %s for %s: %s",
            confidence_path,
            oligo_name,
            exc,
        )
        return []

    arr = np.asarray(pae_residue, dtype=float)
    if (arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2
            or not np.all(np.isfinite(arr))):
        return []
    physical = _structure_residue_order(structure_path)
    labels = [(str(chain), int(position)) for chain, position in residue_labels]
    if not set(physical) <= set(labels) or arr.shape != (len(labels), len(labels)):
        return []
    indices = [labels.index(label) for label in physical]
    arr = arr[np.ix_(indices, indices)]
    return [arr]


def _resolve_residue_level_pae_matrices(eval_result, *, oligo_name: str) -> list[np.ndarray]:
    publication = eval_result.confidence.read("pae", oligo_name)
    if publication.observations or ("pae", oligo_name) in eval_result.availability:
        records = publication.require()
        if publication.scope != "residue_pair":
            # A current summary can coexist with a full current sidecar. The
            # score and structure must belong to the same publication/request.
            return _current_pae_sidecar(eval_result, oligo_name, publication.scope)
        structure_path = eval_result.artifacts.structures.get(oligo_name)
        matrix_origin = eval_result.metric_origin(publication.scope, "pae", oligo_name)
        coordinate_origin = eval_result.artifacts.origins.get(oligo_name, ScoreOrigin())
        for field in ("producer", "request_id", "publication_id"):
            left, right = getattr(matrix_origin, field), getattr(coordinate_origin, field)
            if left is not None and right is not None and left != right:
                raise ValueError(f"{oligo_name}: matrix and coordinates have conflicting {field}")
        matrices = []
        for record in records:
            observation = record.metric
            matrix = np.asarray(observation.values) * confidence_scale("pae", observation.unit)
            if any(axis.labels is not None for axis in observation.axes):
                # Existing derived losses address physical residues in structure
                # order. Project both declared axes to that order independently.
                if structure_path is None:
                    raise ValueError("Residue PAE consumers require matching structure coordinates")
                physical = _structure_residue_order(structure_path)
                indices = []
                for axis in observation.axes:
                    if axis.kind not in {"residue", "token"} or axis.labels is None:
                        raise ValueError("Residue PAE consumers require two verified residue/token axes")
                    labels = [(label.chain_id, label.residue_index) for label in axis.labels]
                    if len(set(labels)) != len(labels) or any(label.atom_name is not None for label in axis.labels):
                        raise ValueError("Residue PAE consumers received ambiguous polymer labels")
                    by_label = {label: index for index, label in enumerate(labels)}
                    missing = [label for label in physical if label not in by_label]
                    if missing:
                        raise ValueError(
                            f"{oligo_name}: residue PAE axes do not cover the structure: "
                            f"missing {len(missing)} of {len(physical)} physical labels, "
                            f"first missing: {missing[:5]}"
                        )
                    indices.append([by_label[label] for label in physical])
                matrix = matrix[np.ix_(*indices)]
            matrices.extend(_stack_pae_matrices([matrix]))
        return matrices
    return _current_pae_sidecar(eval_result, oligo_name, publication.scope)


def _current_pae_sidecar(eval_result, oligo_name, scope):
    origin = eval_result.metric_origin(scope, "pae", oligo_name)
    structure_origin = eval_result.artifacts.origins.get(oligo_name, ScoreOrigin())
    if not same_score_publication(origin, structure_origin):
        return []
    return _load_af3_residue_level_pae_matrices(
        str(oligo_name), structure_path=eval_result.artifacts.structures.get(oligo_name),
    )


def _to_numpy_float_array(value) -> np.ndarray:
    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(value):
        return np.asarray(value.detach().cpu().float().numpy(), dtype=float)
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=float)
    if isinstance(value, (list, tuple)):
        normalized_items = [_to_numpy_float_array(item) for item in value]
        return np.asarray(normalized_items, dtype=float)
    if all(hasattr(value, attr) for attr in ("detach", "cpu", "numpy")):
        return np.asarray(value.detach().cpu().numpy(), dtype=float)
    return np.asarray(value, dtype=float)


def _structure_residue_order(structure_path):
    from astrolabe.selectors.structure import read_model

    labels = []
    for chain in read_model(structure_path):
        for residue in chain:
            if not any(atom.name == "CA" for atom in residue) and (
                residue.het_flag != "H" or residue.is_water()
            ):
                continue
            if residue.seqid.icode.strip():
                raise ValueError("Residue PAE consumers require explicit mapping for insertion codes")
            labels.append((chain.name, residue.seqid.num))
    if len(set(labels)) != len(labels):
        raise ValueError("Residue PAE consumers require unique physical residue labels")
    return labels


def _chain_residue_indices(structure_path, chain_id: str) -> np.ndarray:
    pdb_idx = _structure_residue_order(structure_path)
    idx = [i for i, (c, _r) in enumerate(pdb_idx) if str(c) == str(chain_id)]
    return np.asarray(idx, dtype=int)


_OTHER_CHAIN_SELECTORS = {
    "other",
    "others",
    "all-except-binder",
    "all_except_binder",
}


def _selector_tokens(selector) -> list[str]:
    if selector is None:
        return []
    if isinstance(selector, str):
        return [
            token.strip()
            for chunk in selector.split(",")
            for token in chunk.split()
            if token.strip()
        ]
    try:
        return [str(item).strip() for item in selector if str(item).strip()]
    except TypeError:
        token = str(selector).strip()
        return [token] if token else []


def _selector_is_others(selector) -> bool:
    return any(token.lower() in _OTHER_CHAIN_SELECTORS for token in _selector_tokens(selector))


def _selector_is_protomer_group(selector) -> bool:
    return any(
        token.lower().startswith("protomer:")
        for token in _selector_tokens(selector)
    )


def _resolve_chain_ids_for_oligo(
    oligo_name: str,
    selector,
    *,
    exclude: Sequence[str] = (),
) -> list[str]:
    """Resolve a possibly grouped selector to ordered, unique chain IDs."""
    ordered = chain_ids_for_oligo(oligo_name)
    excluded = {str(chain_id) for chain_id in exclude}
    selected: list[str] = []
    for token in _selector_tokens(selector):
        if token.lower() in _OTHER_CHAIN_SELECTORS:
            candidates = ordered
        else:
            candidates = resolve_selector_chain_ids(oligo_name, token)
        for chain_id in candidates:
            chain_id = str(chain_id)
            if chain_id not in excluded and chain_id not in selected:
                selected.append(chain_id)
    return selected


def _resolve_chain_pair_ids(
    oligo_name: str,
    *,
    chain_a,
    chain_b,
) -> tuple[list[str], list[str]]:
    selected_a = _resolve_chain_ids_for_oligo(oligo_name, chain_a)
    selected_b = _resolve_chain_ids_for_oligo(
        oligo_name,
        chain_b,
        exclude=selected_a if _selector_is_others(chain_b) else (),
    )
    if _selector_is_others(chain_a):
        selected_a = _resolve_chain_ids_for_oligo(
            oligo_name,
            chain_a,
            exclude=selected_b,
        )
    return selected_a, selected_b


def _resolve_chain_pair_indices(
    oligo_name: str,
    *,
    chain_a,
    chain_b,
    matrix_size: int,
    context: str,
) -> list[tuple[int, int]]:
    """Resolve selectors into directed chain pairs, excluding target self-pairs."""
    selected_a, selected_b = _resolve_chain_pair_ids(
        oligo_name,
        chain_a=chain_a,
        chain_b=chain_b,
    )
    ordered = chain_ids_for_oligo(oligo_name)[:matrix_size]
    chain_index = {chain_id: idx for idx, chain_id in enumerate(ordered)}
    missing = [
        chain_id
        for chain_id in [*selected_a, *selected_b]
        if chain_id not in chain_index
    ]
    if missing:
        raise ValueError(
            f"{context}: selectors {chain_a!r}/{chain_b!r} resolved to chains {missing!r} "
            f"outside matrix size {matrix_size} for oligo {oligo_name!r}."
        )
    return [
        (chain_index[a_id], chain_index[b_id])
        for a_id in selected_a
        for b_id in selected_b
        if a_id != b_id
    ]


def _resolve_chain_indices_for_oligo(
    oligo_name: str,
    selector,
    *,
    matrix_size: int,
    context: str,
) -> list[int]:
    chain_ids = _resolve_chain_ids_for_oligo(oligo_name, selector)
    if not chain_ids:
        return []
    ordered = chain_ids_for_oligo(oligo_name)[:matrix_size]
    chain_index = {cid: idx for idx, cid in enumerate(ordered)}
    resolved = [chain_index[cid] for cid in chain_ids if cid in chain_index]
    if not resolved and chain_ids:
        raise ValueError(
            f"{context}: selector {selector!r} resolved to chains {chain_ids!r} "
            f"outside matrix size {matrix_size} for oligo {oligo_name!r}."
        )
    return resolved


@loss_registry.register(
    result_scope="object", unit="dimensionless", name="ligand_sample_weighted_score",
    description="Mean of valid native RF3 per-sample ligand and backbone composite scores",
    supports_oligomer_specific=True,
)
def ligand_sample_weighted_score(eval_result):
    from pathlib import Path
    from astrolabe.evaluators.ligand_sample_metrics import (
        VALID_METRIC, WEIGHTED_METRIC, is_valid_metric_definition,
    )
    from astrolabe.evaluators.scores import Scores

    evidence = getattr(eval_result, "sample_loss_evidence", {})
    bound_scores = isinstance(eval_result, Scores)
    result = {}
    for assembly in eval_result.names:
        item = evidence.get(assembly)
        if item is None:
            raise ValueError(f"RF3 ligand objective requires native sample evidence for {assembly}")
        prediction = item.prediction
        if prediction.state != assembly:
            raise ValueError(f"RF3 ligand objective received sample evidence for wrong state: {assembly!r}")
        if bound_scores:
            item_input = getattr(item, "input", None)
            if item_input is not None and item_input.oligomer != assembly:
                raise ValueError(f"RF3 ligand objective received input evidence for wrong state: {assembly!r}")
            records_by_sample = {}
            for record in eval_result.overall.native:
                if (record.subject == assembly and record.request_id == item.request_id
                        and record.metric.name in {VALID_METRIC, WEIGHTED_METRIC}):
                    records_by_sample.setdefault(record.sample, []).append(record)
        values = []
        assembly_identity = None
        assembly_definition = None
        seen_samples = set()
        for sample in prediction.samples:
            if sample.key in seen_samples:
                raise ValueError(f"Duplicate RF3 ligand sample {sample.key} for {assembly}")
            seen_samples.add(sample.key)
            if bound_scores:
                if sample.structure is None:
                    raise ValueError(
                        f"RF3 ligand score requires bound sample coordinates for {assembly}/{sample.key}"
                    )
                records = tuple(records_by_sample.get(sample.key, ()))
                identities = {
                    (record.producer_kind, record.producer, record.candidate_id, record.proposal_id)
                    for record in records
                }
                if len(identities) > 1:
                    raise ValueError(f"Ambiguous RF3 ligand sample producer or candidate for {assembly}/{sample.key}")
                if identities:
                    sample_identity = next(iter(identities))
                    if assembly_identity is None:
                        assembly_identity = sample_identity
                    elif sample_identity != assembly_identity:
                        raise ValueError(
                            f"Mixed RF3 ligand sample producer or candidate across samples for {assembly}"
                        )
                sample_path = Path(sample.structure).resolve()
                seen_records = {}
                for record in records:
                    artifact = record.artifact
                    if (artifact is None or artifact.assembly != assembly or artifact.sample != sample.key
                            or artifact.path.resolve() != sample_path):
                        raise ValueError(
                            f"RF3 ligand score is not bound to original sample coordinates for {assembly}/{sample.key}"
                        )
                    name = record.metric.name
                    if name in seen_records:
                        raise ValueError(
                            f"Duplicate RF3 ligand observation {name!r} for {assembly}/{sample.key}"
                        )
                    seen_records[name] = record
                metrics = {
                    name: record.metric for name, record in seen_records.items() if record.status == "present"
                }
            else:
                metrics = {}
                for metric in sample.metrics:
                    if metric.name in {VALID_METRIC, WEIGHTED_METRIC}:
                        if metric.name in metrics:
                            raise ValueError(
                                f"Duplicate RF3 ligand metric {metric.name!r} for {assembly}/{sample.key}"
                            )
                        metrics[metric.name] = metric
            valid = metrics.get(VALID_METRIC)
            if (valid is None or not is_valid_metric_definition(valid.definition)
                    or valid.unit != "boolean" or valid.axes):
                raise ValueError(f"Missing qualified RF3 ligand validity for {assembly}/{sample.key}")
            if assembly_definition is None:
                assembly_definition = valid.definition
            elif valid.definition != assembly_definition:
                raise ValueError(f"Mixed RF3 ligand scoring definition across samples for {assembly}")
            if not valid.values:
                continue
            metric = metrics.get(WEIGHTED_METRIC)
            if (metric is None or metric.definition != assembly_definition or metric.unit != "fraction" or metric.axes
                    or not np.isscalar(metric.values) or not np.isfinite(metric.values)
                    or not 0 <= metric.values <= 1):
                raise ValueError(f"Missing qualified RF3 ligand score for {assembly}/{sample.key}")
            values.append(float(metric.values))
        if not values:
            raise ValueError(f"No valid native RF3 ligand sample for {assembly}")
        result[assembly] = float(np.mean(values))
    return result


def _rf3_sample_metrics_by_sample(eval_result, assembly, names):
    """Ordered native sample metrics for one assembly, bound to original coordinates."""
    from pathlib import Path
    from astrolabe.evaluators.scores import Scores

    evidence = getattr(eval_result, "sample_loss_evidence", {})
    item = evidence.get(assembly)
    if item is None:
        raise ValueError(f"RF3 ligand objective requires native sample evidence for {assembly}")
    prediction = item.prediction
    if prediction.state != assembly:
        raise ValueError(f"RF3 ligand objective received sample evidence for wrong state: {assembly!r}")
    wanted = set(names)
    records_by_sample = {}
    if isinstance(eval_result, Scores):
        item_input = getattr(item, "input", None)
        if item_input is not None and item_input.oligomer != assembly:
            raise ValueError(f"RF3 ligand objective received input evidence for wrong state: {assembly!r}")
        for record in eval_result.overall.native:
            if (record.subject == assembly and record.request_id == item.request_id
                    and record.metric.name in wanted):
                records_by_sample.setdefault(record.sample, []).append(record)
    rows = []
    for sample in prediction.samples:
        if sample.structure is None:
            raise ValueError(f"RF3 ligand score requires bound sample coordinates for {assembly}/{sample.key}")
        if isinstance(eval_result, Scores):
            records = tuple(records_by_sample.get(sample.key, ()))
            identities = {
                (record.producer_kind, record.producer, record.candidate_id, record.proposal_id)
                for record in records
            }
            if len(identities) > 1:
                raise ValueError(f"Ambiguous RF3 ligand sample producer or candidate for {assembly}/{sample.key}")
            sample_path = Path(sample.structure).resolve()
            metrics = {}
            for record in records:
                artifact = record.artifact
                if (artifact is None or artifact.assembly != assembly or artifact.sample != sample.key
                        or artifact.path.resolve() != sample_path):
                    raise ValueError(
                        f"RF3 ligand score is not bound to original sample coordinates for {assembly}/{sample.key}"
                    )
                name = record.metric.name
                if name in metrics:
                    raise ValueError(
                        f"Duplicate RF3 ligand observation {name!r} for {assembly}/{sample.key}"
                    )
                if record.status == "present":
                    metrics[name] = record.metric
        else:
            metrics = {metric.name: metric for metric in sample.metrics if metric.name in wanted}
        rows.append((sample.key, metrics))
    if not rows:
        raise ValueError(f"No native RF3 ligand samples for {assembly}")
    return rows


@loss_registry.register(
    result_scope="object", unit="fraction", name="ligand_sample_pass_fraction",
    description="Fraction of native RF3 samples that are valid and pass every geometry threshold",
    supports_oligomer_specific=True,
)
def ligand_sample_pass_fraction(eval_result):
    from astrolabe.evaluators.ligand_sample_metrics import (
        GEOMETRY_PASS_METRIC, VALID_METRIC, is_valid_metric_definition,
    )

    result = {}
    for assembly in eval_result.names:
        rows = _rf3_sample_metrics_by_sample(
            eval_result, assembly, {VALID_METRIC, GEOMETRY_PASS_METRIC},
        )
        passed = 0
        assembly_definition = None
        for sample_key, metrics in rows:
            valid = metrics.get(VALID_METRIC)
            geometry = metrics.get(GEOMETRY_PASS_METRIC)
            if (valid is None or not is_valid_metric_definition(valid.definition)
                    or valid.unit != "boolean" or valid.axes):
                raise ValueError(f"Missing qualified RF3 ligand validity for {assembly}/{sample_key}")
            if assembly_definition is None:
                assembly_definition = valid.definition
            elif valid.definition != assembly_definition:
                raise ValueError(f"Mixed RF3 ligand scoring definition across samples for {assembly}")
            if geometry is None:
                raise ValueError(
                    f"RF3 ligand pass fraction requires sample geometry thresholds for {assembly}/{sample_key}"
                )
            if geometry.definition != assembly_definition or geometry.unit != "boolean" or geometry.axes:
                raise ValueError(f"Malformed RF3 ligand geometry verdict for {assembly}/{sample_key}")
            if bool(valid.values) and bool(geometry.values):
                passed += 1
        result[assembly] = passed / len(rows)
    return result


def _max_sample_geometry(eval_result, metric_name):
    result = {}
    for assembly in eval_result.names:
        rows = _rf3_sample_metrics_by_sample(eval_result, assembly, {metric_name})
        values = []
        for sample_key, metrics in rows:
            metric = metrics.get(metric_name)
            if metric is None:
                raise ValueError(
                    f"Missing native RF3 ligand geometry {metric_name!r} for {assembly}/{sample_key}"
                )
            if metric.unit != "angstrom" or metric.axes or not np.isscalar(metric.values):
                raise ValueError(f"Malformed RF3 ligand geometry {metric_name!r} for {assembly}/{sample_key}")
            value = float(metric.values)
            if not np.isfinite(value):
                raise ValueError(
                    f"Non-finite native RF3 ligand geometry {metric_name!r} for {assembly}/{sample_key}"
                )
            values.append(value)
        result[assembly] = max(values)
    return result


@loss_registry.register(
    result_scope="object", unit="angstrom", name="ligand_sample_max_protein_backbone_rmsd",
    description="Largest native RF3 sample whole-protein C-alpha RMSD to the scoring reference",
    supports_oligomer_specific=True,
)
def ligand_sample_max_protein_backbone_rmsd(eval_result):
    return _max_sample_geometry(eval_result, "protein_backbone_rmsd")


@loss_registry.register(
    result_scope="object", unit="angstrom", name="ligand_sample_max_region_backbone_rmsd",
    description="Largest native RF3 sample reference-region C-alpha RMSD for one named region",
    required_params=["region"],
    supports_oligomer_specific=True,
)
def ligand_sample_max_region_backbone_rmsd(eval_result, region):
    if not isinstance(region, str) or not region.strip():
        raise ValueError("ligand_sample_max_region_backbone_rmsd requires a nonempty region name")
    return _max_sample_geometry(eval_result, f"{region.strip()}_backbone_rmsd")


def _calc_d0_array(L) -> np.ndarray:
    """IPSAE d0(L) with minimum value 1.0.

    Matches DunbrackLab/IPSAE `calc_d0_array` behavior (incl. max(26, L)).
    """
    L = np.array(L, dtype=float)
    L = np.maximum(26, L)
    return np.maximum(1.0, 1.24 * (L - 15) ** (1.0 / 3.0) - 1.8)


def _ptm_func(pae: np.ndarray, d0: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (pae / d0) ** 2.0)


def _ipsae_directional(
    pae: np.ndarray,
    *,
    chain_a_idx: np.ndarray,
    chain_b_idx: np.ndarray,
    pae_cutoff: float,
) -> float:
    if chain_a_idx.size == 0 or chain_b_idx.size == 0:
        raise ValueError("Pair confidence requires mapped residues in both chains")
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or not np.isfinite(pae).all():
        raise ValueError("Pair confidence requires a finite square PAE matrix")
    if int(np.min(chain_a_idx)) < 0 or int(np.min(chain_b_idx)) < 0:
        raise ValueError("Pair confidence residue indices must be nonnegative")
    if int(np.max(chain_a_idx)) >= pae.shape[0] or int(np.max(chain_b_idx)) >= pae.shape[0]:
        raise ValueError("Pair confidence PAE axes are shorter than the mapped structure")

    pae_sub = pae[np.ix_(chain_a_idx, chain_b_idx)]
    valid = pae_sub < float(pae_cutoff)
    n0res = np.sum(valid, axis=1)
    d0 = _calc_d0_array(n0res)

    # Mean ptm(pae, d0(i)) over valid pairs for each residue i; 0 if no valid pairs.
    scored = _ptm_func(pae_sub, d0[:, None])
    scores_byres = np.where(valid, scored, 0.0)
    denom = np.where(n0res > 0, n0res, 1.0)
    mean_byres = np.sum(scores_byres, axis=1) / denom
    return float(np.max(mean_byres)) if mean_byres.size else 0.0


@loss_registry.register(
    name="ipsae",
    description="ipSAE (DunbrackLab/IPSAE): equal-weight mean of symmetric per-chain-pair ipSAE values",
    required_params=["chain_a", "chain_b"],
    optional_params=["pae_cutoff"],
    supports_oligomer_specific=True,
    result_scope="object", unit="unitless",
)
def ipsae(eval_result, chain_a, chain_b, pae_cutoff: float = 10.0):
    """Compute IPsaE independently for each selected chain pair, then average.

    ``chain_b='others'`` is intentionally a group selector.  It means
    ``(chain_a, B)``, ``(chain_a, C)``, ... and never a concatenated target
    residue block; target-target pairs are therefore excluded.
    """
    scores: dict[str, float] = {}
    complex_paths = eval_result.artifacts.structures or {}

    for oligo_name in eval_result.names:
        mats = _resolve_residue_level_pae_matrices(eval_result, oligo_name=oligo_name)
        if not mats:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")

        structure_path = complex_paths.get(oligo_name)
        if structure_path is None:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")

        selected_a, selected_b = _resolve_chain_pair_ids(
            oligo_name,
            chain_a=chain_a,
            chain_b=chain_b,
        )

        pair_indices = [
            (
                _chain_residue_indices(structure_path, chain_a_id),
                _chain_residue_indices(structure_path, chain_b_id),
            )
            for chain_a_id in selected_a
            for chain_b_id in selected_b
            if chain_a_id != chain_b_id
        ]
        pair_indices = [
            (a_idx, b_idx)
            for a_idx, b_idx in pair_indices
            if a_idx.size and b_idx.size
        ]
        if not pair_indices:
            raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")

        per_matrix_scores: list[float] = []
        for matrix in mats:
            pair_scores: list[float] = []
            for a_idx, b_idx in pair_indices:
                ab = _ipsae_directional(
                    matrix,
                    chain_a_idx=a_idx,
                    chain_b_idx=b_idx,
                    pae_cutoff=pae_cutoff,
                )
                ba = _ipsae_directional(
                    matrix,
                    chain_a_idx=b_idx,
                    chain_b_idx=a_idx,
                    pae_cutoff=pae_cutoff,
                )
                pair_scores.append(float(max(ab, ba)))
            if pair_scores:
                per_matrix_scores.append(float(np.mean(pair_scores)))
        scores[oligo_name] = float(np.mean(per_matrix_scores)) if per_matrix_scores else 0.0
    return scores


def _smooth_direction(block, cutoff):
    """Best reference row, with the cutoff as a fixed half-score distance."""
    if np.any(block < 0):
        raise ValueError("smooth_ipsae requires nonnegative PAE")
    # All partners contribute. Improving one pair cannot dilute existing contacts.
    with np.errstate(over="ignore", under="ignore"):
        pairs = _ptm_func(block.astype(float, copy=False), cutoff)
    # Even a finite PAE/cutoff ratio can square beyond float64 range.
    return float(max(np.finfo(float).tiny, pairs.mean(axis=1).max()))


def _interface_groups(state, chain_a, chain_b, pool_chains):
    left, right = _resolve_chain_pair_ids(state, chain_a=chain_a, chain_b=chain_b)
    if not left or not right:
        raise ValueError(f"ipSAE has no selected chain pairs for {state}")
    if pool_chains:
        if set(left).intersection(right):
            raise ValueError("Pooled ipSAE requires disjoint chain groups")
        for selector in (chain_a, chain_b):
            for token in _selector_tokens(selector):
                if not _selector_is_others(token) and not resolve_selector_chain_ids(state, token):
                    raise ValueError(f"Unknown pooled chain {token!r} in {state}")
        return [(left, right)]
    pairs = [([a], [b]) for a in left for b in right if a != b]
    if not pairs:
        raise ValueError(f"ipSAE has no selected chain pairs for {state}")
    return pairs


def _interface_min(matrix, groups, chains, frames, cutoff, smooth):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("ipSAE requires a finite square PAE matrix")
    values = []
    for left, right in groups:
        for reference, partner in ((left, right), (right, left)):
            if not set(reference).issubset(chains):
                raise ValueError(f"ipSAE missing chain in {reference}")
            rows = np.flatnonzero(np.isin(chains, reference) & frames)
            columns = np.flatnonzero(np.isin(chains, partner))
            if not rows.size or not columns.size:
                raise ValueError(f"ipSAE undefined for {reference} to {partner}")
            if max(rows.max(), columns.max()) >= len(matrix):
                raise ValueError("ipSAE PAE is shorter than the structure")
            if smooth:
                values.append(_smooth_direction(matrix[np.ix_(rows, columns)], cutoff))
            else:
                values.append(_ipsae_directional(matrix, chain_a_idx=rows, chain_b_idx=columns,
                                                  pae_cutoff=cutoff))
    weakest = min(values)
    if smooth:
        # Retain a weakest-direction preference without silencing the other directions.
        return 0.5 * (weakest + float(np.mean(values)))
    return weakest


def _native_token_ipsae_min(sample, state, chain_a, chain_b, cutoff, pool_chains=False, smooth=False):
    """Score both directions on the original PAE axes, filtering reference rows only."""
    pae_metrics = [m for m in sample.metrics if m.name in CONFIDENCE_ALIASES["pae"] and len(m.axes) == 2]
    masks = [m for m in sample.metrics if m.name == "reference_frame_mask"]
    if len(pae_metrics) != 1 or len(masks) != 1:
        raise ValueError(f"native-token ipSAE needs one PAE and one reference frame mask; found {len(pae_metrics)} and {len(masks)}")
    pae, mask = pae_metrics[0], masks[0]
    axis = pae.axes[0]
    if axis.kind != "token" or not axis.labels or pae.axes[1] != axis or mask.axes != (axis,):
        raise ValueError("native-token ipSAE requires matching labelled PAE and frame axes")
    chains = np.array([label.chain_id for label in axis.labels])
    frames = np.asarray(mask.values)
    matrix = np.asarray(pae.values) * confidence_scale("pae", pae.unit)
    if (frames.dtype.kind != "b" or frames.shape != chains.shape
            or matrix.shape != (len(chains), len(chains))):
        raise ValueError("native-token ipSAE requires one frame flag per PAE token")
    groups = _interface_groups(state, chain_a, chain_b, pool_chains)
    return _interface_min(matrix, groups, chains, frames, cutoff, smooth)


def _interface_ipsae(eval_result, chain_a, chain_b, pae_cutoff, pae_level, pool_chains, *, smooth):
    name = "smooth_ipsae" if smooth else "ipsae_min"
    if not isinstance(pool_chains, bool):
        raise ValueError("pool_chains must be a boolean")
    cutoff = float(pae_cutoff)
    if smooth and (not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("smooth_ipsae requires a positive finite pae_cutoff")
    if pae_level == "native_token":
        return mean_sample_scores(
            eval_result, name, protomers=resolve_loss_runtime_context().protomers,
            measure=lambda sample, context, evidence: _native_token_ipsae_min(
                sample, evidence.input.oligomer, chain_a, chain_b, cutoff, pool_chains, smooth,
            ),
        )
    if pae_level != "residue":
        raise ValueError(f"{name} pae_level must be residue or native_token")
    scores = {}
    for state in eval_result.names:
        mats = _resolve_residue_level_pae_matrices(eval_result, oligo_name=state)
        path = (eval_result.artifacts.structures or {}).get(state)
        if not mats or path is None:
            raise ValueError(f"{name} requires PAE and structure for {state}")
        groups = _interface_groups(state, chain_a, chain_b, pool_chains)
        chains = np.array([chain for chain, _ in _structure_residue_order(path)])
        frames = np.ones(len(chains), dtype=bool)
        scores[state] = float(np.mean([
            _interface_min(matrix, groups, chains, frames, cutoff, smooth) for matrix in mats
        ]))
    return scores


@loss_registry.register(
    name="ipsae_min",
    description="Minimum bidirectional ipSAE over chain pairs or two pooled groups",
    required_params=["chain_a", "chain_b"],
    optional_params=["pae_cutoff", "pae_level", "pool_chains"],
    supports_oligomer_specific=True,
    result_scope="object", unit="unitless",
)
def ipsae_min(eval_result, chain_a, chain_b, pae_cutoff=10.0, pae_level="residue", pool_chains=False):
    return _interface_ipsae(eval_result, chain_a, chain_b, pae_cutoff, pae_level, pool_chains, smooth=False)


@loss_registry.register(
    name="smooth_ipsae",
    description="Continuous, elementwise-monotone interface potential over bidirectional PAE",
    required_params=["chain_a", "chain_b"],
    optional_params=["pae_cutoff", "pae_level", "pool_chains"],
    supports_oligomer_specific=True,
    result_scope="object", unit="unitless",
)
def smooth_ipsae(eval_result, chain_a, chain_b, pae_cutoff=10.0, pae_level="residue", pool_chains=False):
    return _interface_ipsae(eval_result, chain_a, chain_b, pae_cutoff, pae_level, pool_chains, smooth=True)


def _pae_min_between_chains(
    pae: np.ndarray, *, chain_a_idx: np.ndarray, chain_b_idx: np.ndarray
) -> float:
    if chain_a_idx.size == 0 or chain_b_idx.size == 0:
        raise ValueError("Pair confidence requires mapped residues in both chains")
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or not np.isfinite(pae).all():
        raise ValueError("Pair confidence requires a finite square PAE matrix")
    if int(np.min(chain_a_idx)) < 0 or int(np.min(chain_b_idx)) < 0:
        raise ValueError("Pair confidence residue indices must be nonnegative")
    if int(np.max(chain_a_idx)) >= pae.shape[0] or int(np.max(chain_b_idx)) >= pae.shape[0]:
        raise ValueError("Pair confidence PAE axes are shorter than the mapped structure")
    sub_ab = pae[np.ix_(chain_a_idx, chain_b_idx)]
    sub_ba = pae[np.ix_(chain_b_idx, chain_a_idx)]
    return float(min(float(np.min(sub_ab)), float(np.min(sub_ba))))


@loss_registry.register(
    name="pae_min",
    description="Minimum cross-chain PAE between chain_a and chain_b; target-group selectors are reduced per chain pair then averaged",
    required_params=["chain_a", "chain_b"],
    supports_oligomer_specific=True,
    result_scope="object",
)
def pae_min(eval_result, chain_a: str, chain_b: str):
    """Compute cross-chain PAE minimum for a specified chain pair.

    Priority:
      1) If evaluator provides `chain_pair_scores[oligo]['chain_pair_pae_min']` (chain-level matrix),
         extract the pair value and return min(M[a,b], M[b,a]).
      2) Fallback to full residue-level PAE matrices under `eval_result.pae[oligo]` using structure
         chain-to-residue indexing from `eval_result.artifacts.structures[oligo]`.
    """
    return {
        name: _pae_min_for_oligo(eval_result, name, chain_a, chain_b)
        for name in eval_result.names
    }


def _pae_min_for_oligo(eval_result, oligo_name: str, chain_a: str, chain_b: str) -> float:
    complex_paths = eval_result.artifacts.structures or {}

    # Preferred: chain-level summary matrix from evaluator outputs.
    mats = _chain_pair_values(eval_result, oligo_name, "chain_pair_pae_min")
    if mats:
        averaged = _mean_chain_pair_matrix(
            mats,
            context="pae_min.chain_pair_pae_min",
        )
        n = int(averaged.shape[0])
        pair_indices = _resolve_chain_pair_indices(
            oligo_name,
            chain_a=chain_a,
            chain_b=chain_b,
            matrix_size=n,
            context="pae_min.chain_pair",
        )
        selected_a_ids, selected_b_ids = _resolve_chain_pair_ids(
            oligo_name,
            chain_a=chain_a,
            chain_b=chain_b,
        )
        pair_values = [
            min(float(averaged[a_idx, b_idx]), float(averaged[b_idx, a_idx]))
            for a_idx, b_idx in pair_indices
        ]
        if pair_values:
            # A multi-chain target is an explicit group and is averaged
            # pairwise.  Preserve the historical protomer-level minimum
            # when only the binder selector expands to multiple copies.
            if (
                len(selected_b_ids) > 1
                or len(selected_a_ids) <= 1
                or not _selector_is_protomer_group(chain_a)
            ):
                return float(np.mean(pair_values))
            return float(min(pair_values))

    # Fallback: compute from full residue-level PAE matrix.
    structure_path = complex_paths.get(oligo_name)
    mats = _resolve_residue_level_pae_matrices(eval_result, oligo_name=oligo_name)
    if not mats or structure_path is None:
        raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")
    selected_a, selected_b = _resolve_chain_pair_ids(
        oligo_name,
        chain_a=chain_a,
        chain_b=chain_b,
    )
    pair_indices = [
        (
            _chain_residue_indices(structure_path, chain_a_id),
            _chain_residue_indices(structure_path, chain_b_id),
        )
        for chain_a_id in selected_a
        for chain_b_id in selected_b
        if chain_a_id != chain_b_id
    ]
    pair_indices = [
        (a_idx, b_idx)
        for a_idx, b_idx in pair_indices
        if a_idx.size and b_idx.size
    ]
    if not pair_indices:
        raise ValueError(f"Missing confidence observations, coordinates or selected chain values for {oligo_name!r}")
    per_matrix_vals: list[float] = []
    for matrix in mats:
        pair_vals = [
            _pae_min_between_chains(
                matrix,
                chain_a_idx=a_idx,
                chain_b_idx=b_idx,
            )
            for a_idx, b_idx in pair_indices
        ]
        if pair_vals:
            if (
                len(selected_b) > 1
                or len(selected_a) <= 1
                or not _selector_is_protomer_group(chain_a)
            ):
                per_matrix_vals.append(float(np.mean(pair_vals)))
            else:
                per_matrix_vals.append(float(min(pair_vals)))
    if not per_matrix_vals:
        raise ValueError(f"Missing selected confidence values for {oligo_name!r}")
    return float(np.mean(per_matrix_vals))


@loss_registry.register(
    name="scaled_pae_min",
    description="Per-chain-pair scaled cross-chain PAE min mapped to [0,1]: max(0, 1 - pae_min/cutoff), then averaged",
    required_params=["chain_a", "chain_b"],
    optional_params=["cutoff"],
    supports_oligomer_specific=True,
    result_scope="object", unit="fraction",
)
def scaled_pae_min(eval_result, chain_a: str, chain_b: str, cutoff: float = 10.0):
    """Return a [0,1] score with scaling applied per target chain pair."""
    cutoff_val = float(cutoff)
    if cutoff_val <= 0:
        cutoff_val = 10.0

    scores: dict[str, float] = {}
    for oligo_name in getattr(eval_result, "names", []):
        selected_a, selected_b = _resolve_chain_pair_ids(
            oligo_name,
            chain_a=chain_a,
            chain_b=chain_b,
        )

        # Applying the clipping after averaging would let a high-PAE target
        # chain disappear into a low-PAE partner.  Scale each chain pair first.
        legacy_protomer_group = (
            len(selected_a) > 1
            and len(selected_b) == 1
            and _selector_is_protomer_group(chain_a)
        )
        if (len(selected_a) > 1 or len(selected_b) > 1) and not legacy_protomer_group:
            pair_raw: list[float] = []
            for binder_id in selected_a:
                for target_id in selected_b:
                    if binder_id == target_id:
                        continue
                    pair_raw.append(_pae_min_for_oligo(eval_result, oligo_name, binder_id, target_id))
            if pair_raw:
                scores[oligo_name] = float(
                    np.mean(
                        [
                            np.clip(1.0 - (value / cutoff_val), 0.0, 1.0)
                            for value in pair_raw
                        ]
                    )
                )
                continue

        raw = _pae_min_for_oligo(eval_result, oligo_name, chain_a, chain_b)
        scores[oligo_name] = float(np.clip(1.0 - (raw / cutoff_val), 0.0, 1.0))
    return scores
