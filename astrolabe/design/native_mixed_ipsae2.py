"""Freeze explicit directional IPSAE2 queries on complete AF3 molecular units."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isclose, isfinite

import numpy as np

from astrolabe.core.folding_input import DnaChain, Ligand, ProteinChain, RnaChain
from astrolabe.evaluators.contract import CoordinateLabel, SampleKey
from astrolabe.losses.ipsae2 import ProteinDirection, mixed_d0, mixed_direction

from .store import DataclassCodec
from .types import Blob, Key, key_for


MIXED_IPSAE2_LOSS = "frozen_af3_mixed_ipsae2"
_METHOD = "ipsae2-0.1.13-explicit-molecular-units"
_NO_MASK = "AF3 Core sample did not publish a verified reference-frame validity mask"
_NO_FRAME = "No valid reference frame"
# IPSAE2 0.1.13 recognizes these single-atom CCDs as ions.
_ION_CCD = frozenset("LI NA K RB CS MG CA SR BA MN FE FE2 FE3 CO NI CU CU1 CU2 ZN CD AL GA HG PB F CL BR IOD I".split())
_POLYMER_TYPES = {ProteinChain: "prot", RnaChain: "nuc", DnaChain: "nuc"}


@dataclass(frozen=True, order=True)
class MolecularSelection:
    chain: str
    start: int | None = None
    end: int | None = None


@dataclass(frozen=True)
class MixedIPSAE2Query:
    state: str
    name: str
    left: tuple[MolecularSelection, ...]
    right: tuple[MolecularSelection, ...]
    quantity: str
    direction: str
    cutoff: float = 10.0


@dataclass(frozen=True)
class MixedDirectionRow:
    state: str
    name: str
    sample: SampleKey
    reference_frames: tuple[CoordinateLabel, ...] | None
    scored_tokens: int
    scored_units: int
    cutoff: float | None
    eligible_protein_units: int | None
    result: ProteinDirection


@dataclass(frozen=True)
class FrozenMixedIPSAE2:
    default_raw: Blob
    method: str
    plan_identity: Key
    plan: tuple[MixedIPSAE2Query, ...]
    rows: tuple[MixedDirectionRow, ...]


MIXED_IPSAE2_CODEC = DataclassCodec(
    FrozenMixedIPSAE2, "astrolabe.design.frozen-af3-mixed-direction-ipsae2/v1",
    nested_types=(MixedIPSAE2Query, MolecularSelection, MixedDirectionRow,
                  ProteinDirection, SampleKey, CoordinateLabel),
)


def _parse_selections(side, name):
    if not isinstance(side, Sequence) or isinstance(side, (str, bytes)) or not side:
        raise ValueError(f"loss {name!r}: each mixed IPSAE2 side requires a nonempty list of selections")
    if any(not isinstance(item, Mapping) or (
        set(item) != {"chain"} and (
            set(item) != {"chain", "start", "end"}
            or type(item["start"]) is not int or type(item["end"]) is not int
        )
    ) for item in side):
        raise ValueError(f"loss {name!r}: each selection requires chain or chain/start/end")
    return tuple(MolecularSelection(**item) for item in side)


def mixed_requests(states, name, *, left, right, quantity, direction, cutoff=10.0):
    left, right = _parse_selections(left, name), _parse_selections(right, name)
    return normalize_mixed_plan(tuple(
        MixedIPSAE2Query(state, name, left, right, quantity, direction, cutoff) for state in states
    ), states)


def normalize_mixed_plan(entries, states):
    plan = {}
    for entry in entries:
        if (type(entry) is not MixedIPSAE2Query or entry.state not in states
                or not isinstance(entry.name, str) or not entry.name.strip()):
            raise ValueError("Mixed IPSAE2 requires a loss alias and an issued folding state")
        address = (entry.state, entry.name)
        if address in plan:
            raise ValueError(f"Duplicate mixed IPSAE2 entry {address!r}")
        if entry.quantity not in ("ipsae", "ipae") or entry.direction not in ("left_to_right", "right_to_left"):
            raise ValueError(f"{address!r}: mixed IPSAE2 requires an explicit direction and quantity ipsae or ipae")
        if type(entry.cutoff) not in (int, float) or not isfinite(entry.cutoff) or entry.cutoff <= 0:
            raise ValueError(f"{address!r}: cutoff must be finite and positive in angstroms")
        used = {}
        sides = []
        for side in (entry.left, entry.right):
            if not side:
                raise ValueError(f"{address!r}: each mixed IPSAE2 side must select at least one molecular unit")
            for selection in side:
                if (type(selection) is not MolecularSelection or not isinstance(selection.chain, str)
                        or not selection.chain.strip()
                        or ((selection.start, selection.end) != (None, None)
                            and (type(selection.start) is not int or type(selection.end) is not int
                                 or not 1 <= selection.start <= selection.end))):
                    raise ValueError(f"{address!r}: expected a physical chain or a 1-based inclusive interval")
                intervals = used.setdefault(selection.chain, [])
                start, end = selection.start or 1, selection.end or float("inf")
                if any(max(start, lo) <= min(end, hi) for lo, hi in intervals):
                    raise ValueError(f"{address!r}: molecular selections overlap on physical chain {selection.chain}")
                intervals.append((start, end))
            sides.append(tuple(sorted(side)))
        plan[address] = replace(entry, left=sides[0], right=sides[1], cutoff=float(entry.cutoff))
    return tuple(plan[address] for address in sorted(plan))


def _selected_residues(fold, side):
    chains = {chain.id: chain for chain in fold.chains}
    selected = {}
    for selection in side:
        chain = chains.get(selection.chain)
        kind = _POLYMER_TYPES.get(type(chain))
        if kind is not None:
            start, end = selection.start or 1, selection.end or len(chain.sequence)
            if not 1 <= start <= end <= len(chain.sequence):
                raise ValueError(f"{selection.chain}: interval lies outside the issued polymer chain")
            modifications = chain.ptms if kind == "prot" else chain.modifications
            modified = {position for _, position in modifications}
            for position in range(start, end + 1):
                selected[CoordinateLabel(chain.id, position)] = (kind, position in modified)
        elif (type(chain) is Ligand and selection.start is None and not chain.smiles
              and chain.ccd_ids and len(chain.ccd_ids) == 1 and chain.ccd_ids[0] not in {"HOH", "WAT", "DOD"}):
            kind = "ion" if chain.ccd_ids[0] in _ION_CCD else "lig"
            selected[CoordinateLabel(chain.id, 1)] = (kind, True)
        else:
            raise ValueError(f"{selection.chain}: expected an issued polymer or a whole single-CCD nonpolymer chain")
    return selected


def _molecular_pair(left, right, fold):
    left, right = (_selected_residues(fold, side) for side in (left, right))
    if all(kind == "ion" for kind, _ in left.values()) and all(kind == "ion" for kind, _ in right.values()):
        raise ValueError("ion-only directions between two ion-only sides are undefined")
    return left, right


def _query_sides(entry, fold):
    left, right = _molecular_pair(entry.left, entry.right, fold)
    return (left, right) if entry.direction == "left_to_right" else (right, left)


def validate_mixed_folds(plan, folds):
    for entry in plan:
        try:
            _query_sides(entry, folds[entry.state])
        except ValueError as error:
            raise ValueError(f"{entry.state}/{entry.name}: {error}") from error


def _sample_axes(pae, atoms, shape):
    if (pae is None or pae.unit != "angstrom" or len(pae.axes) != 2
            or pae.axes[0] != pae.axes[1] or pae.axes[0].kind != "token"):
        raise ValueError("Mixed IPSAE2 requires identical native PAE token axes in angstroms")
    labels = pae.axes[0].labels
    if (not labels or shape != (len(labels), len(labels)) or len(labels) != len(set(labels))
            or any(type(label.residue_index) is not int or label.residue_index <= 0 for label in labels)):
        raise ValueError("Mixed IPSAE2 requires complete, unique native PAE token labels")
    if (atoms is None or atoms.unit != "percent" or len(atoms.axes) != 1 or atoms.axes[0].kind != "atom"
            or not atoms.axes[0].labels):
        raise ValueError("Mixed IPSAE2 requires the native sample atom axis")
    atom_labels = atoms.axes[0].labels
    if len(atom_labels) != len(set(atom_labels)) or any(not atom.atom_name for atom in atom_labels):
        raise ValueError("Mixed IPSAE2 requires unique sample atom labels")
    return labels, atom_labels


def _resolve_selection(selected, labels, atom_labels):
    groups = {}
    for index, label in enumerate(labels):
        site = CoordinateLabel(label.chain_id, label.residue_index)
        if site in selected:
            groups.setdefault(site, []).append(index)
    if groups.keys() != selected.keys():
        raise ValueError("Selected molecular units are missing from the native PAE axes")
    observed = {}
    nonpolymer_chains = {site.chain_id for site, (kind, _) in selected.items() if kind in ("lig", "ion")}
    for atom in atom_labels:
        site = CoordinateLabel(atom.chain_id, atom.residue_index)
        if site in selected:
            observed.setdefault(site, set()).add(atom)
        elif site.chain_id in nonpolymer_chains:
            raise ValueError("A selected nonpolymer chain contains multiple residues")
    units = []
    references = []
    for site, indices in groups.items():
        kind, atom_tokens = selected[site]
        atoms = observed.get(site, set())
        expected = atoms if atom_tokens else {site}
        if not atoms or {labels[index] for index in indices} != expected:
            raise ValueError(f"{site}: selected unit has incomplete or ambiguous native token/atom labels")
        polymer = kind in ("prot", "nuc")
        if not polymer and (len(atoms) == 1) != (kind == "ion"):
            raise ValueError(f"{site}: nonpolymer atom count is inconsistent with its CCD classification")
        if kind != "ion":
            references.extend(indices)
        units.extend([(kind, indices)] if polymer else [(kind, [index]) for index in indices])
    return tuple(sorted(references)), sorted(units, key=lambda unit: unit[1][0])


def _direction_domain(entry, fold, labels, atom_labels):
    reference, scored = _query_sides(entry, fold)
    references, _ = _resolve_selection(reference, labels, atom_labels)
    _, units = _resolve_selection(scored, labels, atom_labels)
    cutoff = entry.cutoff if any(kind in ("prot", "nuc") for kind, _ in units) else None
    columns = sorted(index for _, indices in units for index in indices)
    return references, units, columns, cutoff


def _legacy_token_direction(values, reference_labels, scored):
    """Reproduce the frozen GPCR ipsae(pae_level=native_token) direction."""
    from astrolabe.losses.confidence import _calc_d0_array, _ptm_func

    if not reference_labels:
        return ProteinDirection(None, None, None, None, None, _NO_FRAME), None
    if any(len(columns) != 1 for _, columns in scored):
        raise ValueError("Legacy native-token ipSAE requires one unmerged token per scored unit")
    # cutoff is applied by the caller using strict <, in both directions.
    eligible = np.isfinite(values)
    counts = np.count_nonzero(eligible, axis=1)
    scales = _calc_d0_array(counts)
    scores = np.where(eligible, _ptm_func(values, scales[:, None]), 0.0)
    means = scores.sum(axis=1) / np.maximum(counts, 1)
    best = int(np.argmax(means))
    protein_count = sum(bool(protein and eligible[best, columns[0]]) for protein, columns in scored)
    count = int(counts[best])
    ipae = float(values[best, eligible[best]].mean()) if count else None
    return ProteinDirection(reference_labels[best], float(means[best]), ipae, count, float(scales[best])), protein_count


def _freeze_direction(entry, fold, sample, *, legacy_native=False):
    metrics = {metric.name: metric for metric in sample.metrics}
    pae, atoms = metrics.get("full_pae"), metrics.get("atom_plddt")
    values = np.asarray(pae.values) if pae is not None else None
    labels, atom_labels = _sample_axes(pae, atoms, np.shape(values))
    if values.dtype.kind not in "iuf":
        raise ValueError("Mixed IPSAE2 requires numeric native PAE")
    references, units, columns, cutoff = _direction_domain(entry, fold, labels, atom_labels)
    if legacy_native:
        cutoff = entry.cutoff
    mask = metrics.get("reference_frame_mask")
    frames = None if mask is None else np.asarray(mask.values)
    if mask is None or mask.unit != "boolean" or mask.axes != (pae.axes[0],) or frames.dtype != np.bool_:
        valid = None
        direction = ProteinDirection(None, None, None, None, None, _NO_MASK)
        protein_count = None
    else:
        rows = [index for index in references if frames[index]]
        valid = tuple(labels[index] for index in rows)
        local_columns = {index: offset for offset, index in enumerate(columns)}
        scored = tuple((kind == "prot", [local_columns[index] for index in indices]) for kind, indices in units)
        block = values[np.ix_(rows, columns)]
        if legacy_native:
            if not np.isfinite(block).all() or np.any(block < 0):
                raise ValueError("Legacy native-token ipSAE requires finite nonnegative PAE")
            direction, protein_count = _legacy_token_direction(np.where(block < cutoff, block, np.inf), valid, scored)
        else:
            direction, protein_count = mixed_direction(block, valid, scored, cutoff)
    return MixedDirectionRow(entry.state, entry.name, sample.key, valid, len(columns), len(units),
                             cutoff, protein_count, direction)


def freeze_mixed_ipsae2(reference, plan, folds, core):
    predictions = {state.state: state.samples for state in core.predictions}
    rows = []
    for entry in plan:
        for sample in predictions[entry.state]:
            try:
                rows.append(_freeze_direction(entry, folds[entry.state], sample))
            except ValueError as error:
                raise ValueError(f"{entry.state}/{entry.name} {sample.key}: {error}") from error
    return FrozenMixedIPSAE2(reference, _METHOD, key_for((_METHOD, plan)), plan, tuple(rows))


def _valid_result(row, allowed, protein_units, *, legacy_native=False):
    result, frames, protein_count = row.result, row.reference_frames, row.eligible_protein_units
    if type(result) is not ProteinDirection or (frames is not None and type(frames) is not tuple):
        return False
    if not frames:
        return (result.frame is result.score is result.ipae is result.count is result.d0 is protein_count is None
                and result.missing_reason == (_NO_MASK if frames is None else _NO_FRAME))
    frame_set = set(frames)
    if type(result.count) is not int or type(protein_count) is not int:
        return False
    if legacy_native:
        from astrolabe.losses.confidence import _calc_d0_array

        scale = float(_calc_d0_array([result.count])[0])
    else:
        scale = mixed_d0(protein_count)
    if (frames != tuple(label for label in allowed if label in frame_set) or result.frame not in frame_set
            or result.missing_reason is not None or not 0 <= protein_count <= min(protein_units, result.count)
            or not 0 <= result.count - protein_count <= row.scored_units - protein_units
            or not (type(result.score) is float and isfinite(result.score) and 0 <= result.score <= 1)
            or result.d0 != scale
            or (row.cutoff is None and result.count != row.scored_units)):
        return False
    if result.count == 0:
        return result.score == 0 and result.ipae is None
    return (result.score > 0 and result.ipae is not None and isfinite(result.ipae) and result.ipae >= 0
            and (row.cutoff is None or result.ipae <= row.cutoff
                 or isclose(result.ipae, row.cutoff, rel_tol=1e-12)))


def validate_mixed_ipsae2(frozen, reference, base, folds):
    plan = normalize_mixed_plan(frozen.plan, folds)
    if (frozen.default_raw != reference or frozen.method != _METHOD or not plan
            or plan != frozen.plan or frozen.plan_identity != key_for((_METHOD, plan))):
        raise ValueError("Frozen mixed IPSAE2 does not match its issued plan and AF3 Raw")
    samples = {state.state: state.samples for state in base.states}
    expected = tuple((entry, sample) for entry in plan for sample in samples[entry.state])
    if (any(type(row) is not MixedDirectionRow for row in frozen.rows)
            or tuple((row.state, row.name, row.sample) for row in frozen.rows) != tuple(
                (entry.state, entry.name, sample.key) for entry, sample in expected
            )):
        raise ValueError("Frozen mixed IPSAE2 has missing, duplicate or misordered sample coverage")
    for row, (entry, sample) in zip(frozen.rows, expected, strict=True):
        _validate_direction_row(row, entry, sample, folds[entry.state])


def _validate_direction_row(row, entry, sample, fold, *, legacy_native=False):
    if (type(row) is not MixedDirectionRow
            or (row.state, row.name, row.sample) != (entry.state, entry.name, sample.key)):
        raise ValueError(f"{entry.state}/{entry.name} {sample.key}: invalid frozen mixed IPSAE2 row address")
    pae = sample.domains.get("full_pae")
    atom_domain = sample.domains.get("atom_plddt")
    labels, atoms = _sample_axes(pae, atom_domain, None if pae is None else pae.shape)
    refs, units, columns, cutoff = _direction_domain(entry, fold, labels, atoms)
    if legacy_native:
        cutoff = entry.cutoff
    if (atom_domain.shape != (len(atoms),)
            or (row.scored_tokens, row.scored_units, row.cutoff) != (len(columns), len(units), cutoff)
            or not _valid_result(row, tuple(labels[index] for index in refs),
                                 sum(kind == "prot" for kind, _ in units), legacy_native=legacy_native)):
        raise ValueError(f"{row.state}/{row.name} {row.sample}: invalid frozen mixed IPSAE2 direction proof")
