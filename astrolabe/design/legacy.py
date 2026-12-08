"""Bridge between mutable legacy globals and the unified design contracts.

The legacy scientific state is process-global.  This module therefore exposes
one serialized owner boundary instead of presenting global state as though it
were independently threadable.  Translation deliberately keeps unsupported
legacy chemistry and ambiguous aggregate measurements visible as errors or
explicit legacy records rather than flattening them into invented identities.

This foundational bridge supports forward translation (legacy state to
System/Candidate/Evidence).  It does not claim a lossless inverse from typed
Evidence to a live ``Scores`` instance; that requires an explicit
persisted owner format and remains a separate capability.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import re
import threading
from typing import Any, Literal

from astrolabe.core import global_config
from astrolabe.core.chain_resolution import chain_ids_for_oligo

# Temporary shared owner seam until the main thread moves this lock to a small
# ``design.owner`` module.  Using the Runtime RLock directly prevents lock-order
# inversion between random-state continuation and legacy scientific state.
from .owner import SCIENTIFIC_OWNER as _LEGACY_OWNER
from .reference_codecs import (
    UnsupportedLegacyState,
    _CHEMICAL_CODEC,
    _INDEX_MAP_CODEC,
    _TOPOLOGY_CODEC,
    _blob_record,
    _canonical_metadata,
    _decode_chemical,
)
from .store import DataStore
from .types import (
    Assignment,
    Candidate,
    Chemical,
    EditSpace,
    SegmentPlacement,
    SequenceEntity,
    System,
    key_for,
    make_candidate,
    make_system,
)

_SNAPSHOT_CONSTANTS = frozenset(
    {
        "binding_site",
        "chai_restraints",
        "covalent_bonds",
        "cyclization",
        "dynamic_binding_site",
        "dynamic_binding_site_enabled",
        "enable_pyrosetta",
        "initial_temperature",
        "ligand_resnames",
        "nonstandard_aliases",
        "num_tokens",
        "out_dir",
        "per_residue_scores",
        "protenix_constraint",
        "skip_complex_poses",
        "structure_references",
        "use_metropolis_acceptance",
        "user_ccd",
    }
)


@dataclass(frozen=True)
class LegacyVariable:
    identity: str
    segment_name: str
    aliases: tuple[str, ...]
    kind: Literal["protein", "rna", "dna", "chemical"]


@dataclass(frozen=True)
class LegacyAssembly:
    identity: str
    protomers: tuple[str, ...]
    chains: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class LegacyTranslation:
    """A content-addressed snapshot of the legacy system and its bindings."""

    system: System
    candidate: Candidate
    variables: tuple[LegacyVariable, ...]
    assemblies: tuple[LegacyAssembly, ...]
    state: str


@dataclass(frozen=True)
class _ObjectSnapshot:
    value: Any
    attributes: dict[str, Any]


@dataclass(frozen=True)
class _ManagerSnapshot:
    segments: tuple[tuple[str, Any], ...]
    unique_segments: tuple[tuple[int, Any], ...]
    primary_names: tuple[tuple[int, str], ...]
    pre_update: dict[int, tuple[str, list[Any] | None]] | None


@dataclass(frozen=True)
class _ConstantSnapshot:
    name: str
    initialized: bool
    value: Any


@dataclass(frozen=True)
class LegacyStateSnapshot:
    """Exact in-place snapshot of bridge-owned legacy mutable state."""

    segments: tuple[_ObjectSnapshot, ...]
    protomers: tuple[_ObjectSnapshot, ...]
    manager: _ManagerSnapshot
    constants: tuple[_ConstantSnapshot, ...]
    variables: tuple[tuple[str, Any], ...]
    run_id: str


_RUNTIME_PATHS = {
    "binding_site": ("input_factory", "binding_site"),
    "chai_restraints": ("input_factory", "chai_restraints"),
    "covalent_bonds": ("input_factory", "covalent_bonds"),
    "cyclization": ("input_factory", "cyclization"),
    "dynamic_binding_site": ("current_run_state", "dynamic_binding_site"),
    "dynamic_binding_site_enabled": ("input_factory", "dynamic_binding_site_enabled"),
    "enable_pyrosetta": ("runtime_resources", "enable_pyrosetta"),
    "initial_temperature": ("decision_policy", "initial_temperature"),
    "ligand_resnames": ("input_factory", "ligand_resnames"),
    "nonstandard_aliases": ("nonstandard_residues", "ptm_aliases"),
    "num_tokens": ("current_run_state", "num_tokens"),
    "out_dir": ("runtime_resources", "out_dir"),
    "per_residue_scores": ("input_factory", "per_residue_scores"),
    "protomers": ("design_state", "protomers"),
    "protenix_constraint": ("input_factory", "backend_constraint_ir"),
    "segment_manager": ("design_state", "segment_manager"),
    "segments": ("design_state", "segments"),
    "skip_complex_poses": ("runtime_resources", "skip_complex_poses"),
    "structure_references": ("initializer_state", "structure_references"),
    "use_metropolis_acceptance": ("decision_policy", "use_metropolis_acceptance"),
    "user_ccd": ("nonstandard_residues", "custom_ccd"),
}


def _require_initialized(name: str, default: Any = None) -> Any:
    try:
        owner, attribute = _RUNTIME_PATHS[name]
        return getattr(getattr(global_config, owner), attribute)
    except (KeyError, AttributeError, RuntimeError):
        return default


def _protomerize_assemblies(
    assemblies: Sequence[str] | None,
    protomers: Mapping[str, Any],
) -> tuple[str, ...]:
    if assemblies is None:
        configured = _require_initialized("num_tokens", None)
        if isinstance(configured, Mapping) and configured:
            assemblies = tuple(str(name) for name in configured)
        else:
            assemblies = tuple(str(name) for name in protomers)
    normalized = tuple(str(name) for name in tuple(assemblies or ()))
    if not normalized:
        raise ValueError("at least one legacy assembly/oligomer is required")
    if len(set(normalized)) != len(normalized):
        raise ValueError("legacy assembly names must be unique")
    for name in normalized:
        missing = [protomer for protomer in name if protomer not in protomers]
        if missing:
            raise ValueError(
                f"assembly {name!r} references unknown legacy protomers {missing!r}"
            )
    return normalized


def _segment_type(segment: Any) -> tuple[str, Literal["protein", "rna", "dna", "chemical"]]:
    type_name = getattr(getattr(segment, "type", None), "name", None)
    if type_name == "PROTEIN":
        return "p", "protein"
    if type_name == "RNA":
        return "r", "rna"
    if type_name == "DNA":
        return "d", "dna"
    if type_name in {"SMILES", "CCD"}:
        return str(getattr(segment.type, "value", type_name)), "chemical"
    raise UnsupportedLegacyState(
        f"unsupported legacy segment type {getattr(segment, 'type', None)!r}"
    )


def _chemical_payload(segment: Any) -> dict[str, Any]:
    type_name = getattr(getattr(segment, "type", None), "name", None)
    if type_name not in {"SMILES", "CCD"}:
        raise UnsupportedLegacyState(f"segment is not a supported chemical: {type_name!r}")
    if not isinstance(getattr(segment, "sequence", None), str):
        raise UnsupportedLegacyState(
            "legacy chemical metadata must be an explicit SMILES/CCD string; "
            f"got {type(getattr(segment, 'sequence', None)).__name__}"
        )
    if not segment.sequence:
        raise UnsupportedLegacyState("legacy chemical value cannot be empty")
    return {
        "schema": "astrolabe.legacy.chemical/v1",
        "kind": type_name.lower(),
        "value": segment.sequence,
        "is_fixed": bool(getattr(segment, "is_fixed", True)),
        "initialized_from_random": bool(
            getattr(segment, "initialized_from_random", False)
        ),
    }


def _deduplicated_variables(
    protomers: Mapping[str, Any],
    segments: Mapping[str, Any],
    manager: Any,
) -> tuple[LegacyVariable, ...]:
    first_seen: list[tuple[Any, str]] = []
    seen_ids: set[int] = set()

    def include(name: str) -> None:
        segment = segments.get(name)
        if segment is None:
            raise UnsupportedLegacyState(
                f"configured segment {name!r} is absent from global_config.design_state.segments"
            )
        if id(segment) not in seen_ids:
            seen_ids.add(id(segment))
            first_seen.append((segment, name))

    for protomer in protomers.values():
        for component in getattr(protomer, "components", ()):
            include(str(component))
    for name in segments:
        include(str(name))

    variables: list[LegacyVariable] = []
    used_identities: set[str] = set()
    for segment, first_name in first_seen:
        primary = None
        if manager is not None:
            primary = getattr(manager, "primary_names", {}).get(id(segment))
        identity = str(primary or first_name)
        if identity in used_identities:
            raise UnsupportedLegacyState(
                f"two distinct legacy segments claim variable identity {identity!r}"
            )
        used_identities.add(identity)
        aliases = tuple(
            str(name)
            for name, candidate_segment in segments.items()
            if candidate_segment is segment
        )
        _, kind = _segment_type(segment)
        variables.append(
            LegacyVariable(
                identity=identity,
                segment_name=str(first_name),
                aliases=aliases,
                kind=kind,
            )
        )
    return tuple(variables)


def _validate_variable_topology(protomers, segments, variables, assemblies) -> bool:
    declared = [variable for variable in variables
                if getattr(segments[variable.segment_name], "length_bounds", None) is not None]
    if not declared:
        return False
    if len(declared) != 1 or len(variables) != 2 or len(protomers) != 2:
        raise UnsupportedLegacyState("variable length requires one protein and one fixed single-CCD ligand")
    variable = declared[0]
    segment = segments[variable.segment_name]
    owners = [protomer for protomer in protomers.values()
              for name in protomer.components if segments[name] is segment]
    if (variable.kind != "protein" or segment.is_fixed or segment.ptm_dict
            or len(owners) != 1 or len(owners[0].components) != 1
            or getattr(owners[0], "_locked_positions", ())
            or getattr(owners[0], "_homology", {})
            or not set(segment.sequence) <= set("ACDEFGHIKLMNPQRSTVWY")):
        raise UnsupportedLegacyState("variable length requires one unshared, unlocked, unmodified canonical protein segment without homology")
    ligand = next(item for item in variables if item is not variable)
    ligand_segment = segments[ligand.segment_name]
    if (ligand.kind != "chemical" or getattr(ligand_segment.type, "name", "") != "CCD"
            or not ligand_segment.is_fixed
            or re.fullmatch(r"[A-Za-z0-9]+", ligand_segment.sequence) is None
            or any(len(protomer.components) != 1 for protomer in protomers.values())):
        raise UnsupportedLegacyState("variable length requires a fixed single-CCD ligand target")
    if (len(assemblies) != 1 or len(assemblies[0]) != 2
            or set(assemblies[0]) != set(protomers)):
        raise UnsupportedLegacyState("variable length requires exactly one physical occurrence of protein and ligand")
    if (_require_initialized("covalent_bonds", None)
            or _require_initialized("cyclization", None)):
        raise UnsupportedLegacyState("variable length does not support covalent bonds or cyclization")
    return True


def translate_legacy_state(
    *,
    assemblies: Sequence[str] | None = None,
    state: str = "legacy",
    data: DataStore | None = None,
) -> LegacyTranslation:
    """Translate current shared Segment/Protomer state to System + Candidate."""

    data = data if data is not None else DataStore()
    if not isinstance(state, str) or not state:
        raise ValueError("legacy state label must be a non-empty string")

    protomers = _require_initialized("protomers", None)
    segments = _require_initialized("segments", None)
    manager = _require_initialized("segment_manager", None)
    if not isinstance(protomers, Mapping) or not isinstance(segments, Mapping):
        raise UnsupportedLegacyState(
            "global_config.design_state.protomers and global_config.design_state.segments must be initialized"
        )
    if manager is None:
        raise UnsupportedLegacyState("global_config.design_state.segment_manager must be initialized")

    assembly_names = _protomerize_assemblies(assemblies, protomers)
    variables = _deduplicated_variables(protomers, segments, manager)
    variable_topology = _validate_variable_topology(protomers, segments, variables, assembly_names)
    variable_by_segment_id = {
        id(segments[variable.segment_name]): variable for variable in variables
    }

    assignments: list[Assignment] = []
    domains: list[EditSpace] = []
    for variable in variables:
        segment = segments[variable.segment_name]
        if variable.kind == "chemical":
            graph = data.put(_chemical_payload(segment), _CHEMICAL_CODEC)
            assignments.append(Assignment(variable.identity, Chemical(graph)))
            continue

        modifications = tuple(
            sorted((int(index), str(name)) for index, name in (
                getattr(segment, "ptm_dict", None) or {}
            ).items())
        )
        assignment = Assignment(
            variable.identity,
            SequenceEntity(variable.kind, tuple(str(segment.sequence)), modifications),
        )
        assignments.append(assignment)
        if bool(getattr(segment, "is_fixed", False)) or getattr(segment, "length_bounds", None) is not None:
            domains.append(
                EditSpace(
                    variable=variable.identity,
                    fixed_tokens=(tuple(range(len(assignment.value.tokens)))
                                  if segment.is_fixed else ()),
                    fixed_atoms=(),
                    allowed_values=None,
                    length_bounds=getattr(segment, "length_bounds", None),
                )
            )

    assembly_payloads: list[dict[str, Any]] = []
    occurrences: list[SegmentPlacement] = []
    legacy_assemblies: list[LegacyAssembly] = []
    for assembly_name in assembly_names:
        chain_ids = chain_ids_for_oligo(assembly_name)
        chain_entries: list[dict[str, Any]] = []
        assembly_offset = 0
        assembly_variables = []
        for chain_id, protomer_name in zip(chain_ids, assembly_name):
            protomer = protomers[protomer_name]
            component_entries: list[dict[str, Any]] = []
            protomer_offset = 0
            protomer_variables = []
            for component_index, component_name in enumerate(protomer.components):
                segment = segments[component_name]
                variable = variable_by_segment_id[id(segment)]
                variable_length = (
                    1 if variable.kind == "chemical" else len(segment.sequence)
                )
                index_payload = {
                    "schema": "astrolabe.legacy.index-map/v1",
                    "assembly": assembly_name,
                    "chain": chain_id,
                    "protomer": protomer_name,
                    "component": str(component_name),
                    "component_index": component_index,
                    "variable": variable.identity,
                    "variable_range": [0, variable_length],
                    "protomer_range": [
                        protomer_offset,
                        protomer_offset + variable_length,
                    ],
                    "assembly_range": [
                        assembly_offset,
                        assembly_offset + variable_length,
                    ],
                }
                if getattr(protomer, "type", None).name == "PROTEIN":
                    locked = sorted(
                        int(position)
                        for position in getattr(protomer, "_locked_positions", ())
                        if protomer_offset <= int(position) < protomer_offset + variable_length
                    )
                    index_payload["locked_positions"] = locked
                if variable_topology:
                    index_payload.update({
                        "schema": "astrolabe.legacy.index-map/v2",
                        "variable_range": [0, {"variables": [variable.identity]}],
                        "protomer_range": [{"variables": list(protomer_variables)},
                                           {"variables": protomer_variables + [variable.identity]}],
                        "assembly_range": [{"variables": list(assembly_variables)},
                                           {"variables": assembly_variables + [variable.identity]}],
                    })
                index_map = data.put(index_payload, _INDEX_MAP_CODEC)
                occurrence_identity = key_for(
                    (
                        "astrolabe.design.legacy.occurrence/v1",
                        assembly_name,
                        chain_id,
                        protomer_name,
                        component_index,
                        variable.identity,
                        index_map,
                    )
                )
                occurrence = SegmentPlacement(
                    identity=occurrence_identity,
                    state=state,
                    assembly=assembly_name,
                    chain=chain_id,
                    component=variable.identity,
                    variable=variable.identity,
                    index_map=index_map,
                )
                occurrences.append(occurrence)
                component_entries.append(
                    {
                        "component": str(component_name),
                        "component_index": component_index,
                        "variable": variable.identity,
                        "variable_length": variable_length,
                        "protomer_offset": protomer_offset,
                        "assembly_offset": assembly_offset,
                        "index_map": _blob_record(index_map),
                    }
                )
                if variable_topology:
                    component_entries[-1].update({
                        "variable_length": {"variables": [variable.identity]},
                        "protomer_offset": {"variables": list(protomer_variables)},
                        "assembly_offset": {"variables": list(assembly_variables)},
                    })
                protomer_variables.append(variable.identity)
                assembly_variables.append(variable.identity)
                assembly_offset += variable_length
                protomer_offset += variable_length
            chain_entries.append(
                {
                    "chain": chain_id,
                    "protomer": protomer_name,
                    "components": component_entries,
                }
            )
        assembly_payloads.append(
            {"name": assembly_name, "chains": chain_entries,
             "residue_length": ({"variables": assembly_variables} if variable_topology else assembly_offset)}
        )
        legacy_assemblies.append(
            LegacyAssembly(
                identity=assembly_name,
                protomers=tuple(assembly_name),
                chains=tuple(zip(chain_ids, assembly_name)),
            )
        )

    topology_payload = {
        "schema": "astrolabe.legacy.topology/v1",
        "assemblies": assembly_payloads,
        "protomers": {
            str(name): {
                "type": str(getattr(getattr(protomer, "type", None), "value", "")),
                "components": list(getattr(protomer, "components", ())),
                "locked_positions": sorted(
                    int(position)
                    for position in getattr(protomer, "_locked_positions", ())
                ),
                "mask_mutable_msa": bool(
                    getattr(protomer, "_mask_mutable_msa", True)
                ),
                "homology": _canonical_metadata(
                    getattr(protomer, "_homology", {}),
                    path=f"protomers.{name}.homology",
                    data=data,
                ),
            }
            for name, protomer in protomers.items()
        },
        "covalent_bonds": _canonical_metadata(
            _require_initialized("covalent_bonds", None),
            path="covalent_bonds",
            data=data,
        ),
        "cyclization": _canonical_metadata(
            _require_initialized("cyclization", None),
            path="cyclization",
            data=data,
        ),
        "nonstandard_aliases": _canonical_metadata(
            _require_initialized("nonstandard_aliases", {}),
            path="nonstandard_aliases",
            data=data,
        ),
        "user_ccd": _canonical_metadata(
            _require_initialized("user_ccd", None),
            path="user_ccd",
            data=data,
        ),
        "ligand_resnames": _canonical_metadata(
            _require_initialized("ligand_resnames", None),
            path="ligand_resnames",
            data=data,
        ),
    }
    topology = data.put(topology_payload, _TOPOLOGY_CODEC)
    system = make_system(
        tuple(variable.identity for variable in variables),
        tuple(occurrences),
        topology,
        tuple(domains),
    )
    candidate = make_candidate(system, tuple(assignments))
    return LegacyTranslation(
        system=system,
        candidate=candidate,
        variables=variables,
        assemblies=tuple(legacy_assemblies),
        state=state,
    )


def capture_legacy_candidate(
    *,
    assemblies: Sequence[str] | None = None,
    state: str = "legacy",
    data: DataStore | None = None,
) -> LegacyTranslation:
    return translate_legacy_state(assemblies=assemblies, state=state, data=data)


class LegacyContext:
    """Serialized owner for legacy mutable globals and candidate application."""

    def __init__(self) -> None:
        self.runtime_context = global_config.build_runtime_context()
        self._translations: dict[str, LegacyTranslation] = {}
        self._active = False
        self._owner_thread: int | None = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def owner_thread(self) -> int | None:
        return self._owner_thread

    def capture_candidate(
        self,
        *,
        assemblies: Sequence[str] | None = None,
        state: str = "legacy",
        data: DataStore | None = None,
    ) -> LegacyTranslation:
        with _LEGACY_OWNER:
            self.runtime_context.require_current()
            translation = translate_legacy_state(
                assemblies=assemblies,
                state=state,
                data=data,
            )
            self._translations[translation.system.identity.digest] = translation
            return translation

    def _translation_for(
        self,
        candidate: Candidate,
        translation: LegacyTranslation | None,
    ) -> LegacyTranslation:
        if translation is not None:
            if translation.candidate.system != candidate.system:
                raise ValueError("translation and candidate belong to different systems")
            return translation
        found = self._translations.get(candidate.system.digest)
        if found is None:
            raise ValueError(
                "candidate system is unknown to this LegacyContext; capture it first "
                "or pass the originating translation"
            )
        return found

    def apply_candidate(
        self,
        candidate: Candidate,
        *,
        translation: LegacyTranslation | None = None,
        data: DataStore | None = None,
    ) -> None:
        """Apply a complete candidate atomically, restoring on any exception."""

        with _LEGACY_OWNER:
            found = self._translation_for(candidate, translation)
            active_data = data
            if active_data is None:
                active_data = DataStore()
            snapshot = self.capture_state()
            try:
                self._apply_candidate(candidate, found, active_data)
            except BaseException:
                self.restore_state(snapshot)
                raise

    def _apply_candidate(
        self,
        candidate: Candidate,
        translation: LegacyTranslation,
        data: DataStore,
    ) -> None:
        if candidate.system != translation.system.identity:
            raise ValueError("candidate belongs to a different system")
        if translation.system.edit(translation.candidate, candidate.assignments, data=data) != candidate:
            raise ValueError("candidate identity differs from validated assignments")

        segments = _require_initialized("segments", None)
        protomers = _require_initialized("protomers", None)
        manager = _require_initialized("segment_manager", None)
        if not isinstance(segments, Mapping) or not isinstance(protomers, Mapping):
            raise UnsupportedLegacyState("legacy segment/protomer globals are unavailable")

        variables = {variable.identity: variable for variable in translation.variables}
        old_assignments = {
            assignment.variable: assignment for assignment in translation.candidate.assignments
        }
        new_assignments = {
            assignment.variable: assignment for assignment in candidate.assignments
        }
        domains = {domain.variable: domain for domain in translation.system.domains}
        changed_segments: list[Any] = []

        for variable_id in translation.system.variables:
            new = new_assignments[variable_id]
            variable = variables[variable_id]
            segment = segments[variable.segment_name]
            if (getattr(segment, "length_bounds", None) is None
                    and old_assignments[variable_id].value == new.value
                    and (variable.kind == "chemical"
                         or tuple(str(segment.sequence)) == new.value.tokens)):
                # Fixed-length callers retain their pending mutation when the
                # accepted assignment is already active. A different live
                # assignment must still be restored, including the initial one.
                continue
            if variable.kind == "chemical":
                if not isinstance(new.value, Chemical):
                    raise UnsupportedLegacyState(
                        f"chemical variable {variable_id!r} cannot accept polymer state"
                    )
                payload = _decode_chemical(data, new.value.graph)
                expected_kind = getattr(segment.type, "name", "").lower()
                if payload["kind"] != expected_kind:
                    raise UnsupportedLegacyState(
                        f"variable {variable_id!r} expects {expected_kind!r} chemistry, "
                        f"got {payload['kind']!r}"
                    )
                segment.sequence = payload["value"]
                segment.ptm_dict = {}
                segment.is_fixed = bool(payload.get("is_fixed", True))
            else:
                if not isinstance(new.value, SequenceEntity):
                    raise UnsupportedLegacyState(
                        f"polymer variable {variable_id!r} cannot accept chemical state"
                    )
                segment.sequence = "".join(new.value.tokens)
                segment.ptm_dict = dict(new.value.modifications)
                domain = domains.get(variable_id)
                fixed = () if domain is None else tuple(domain.fixed_tokens)
                if fixed and fixed != tuple(range(len(new.value.tokens))):
                    raise UnsupportedLegacyState(
                        f"legacy segment {variable_id!r} cannot represent partial fixed tokens"
                    )
                segment.is_fixed = bool(fixed)
            segment.probs = None
            segment.scores = None
            segment.mutations = []
            segment.pending_sequence = None
            changed_segments.append(segment)

        if not changed_segments:
            return
        manager._pre_update_snapshot = None
        manager.refresh_protomers()

    def capture_state(self) -> LegacyStateSnapshot:
        """Capture all bridge-owned scientific state for exact in-place restore."""

        with _LEGACY_OWNER:
            self.runtime_context.require_current()
            segments = _require_initialized("segments", {})
            protomers = _require_initialized("protomers", {})
            manager = _require_initialized("segment_manager", None)
            if not isinstance(segments, Mapping) or not isinstance(protomers, Mapping):
                raise UnsupportedLegacyState("legacy segment/protomer globals are unavailable")
            if manager is None:
                raise UnsupportedLegacyState("legacy segment manager is unavailable")

            segment_values: list[Any] = []
            seen: set[int] = set()
            for segment in tuple(segments.values()) + tuple(
                getattr(manager, "unique_segments", {}).values()
            ):
                if id(segment) not in seen:
                    seen.add(id(segment))
                    segment_values.append(segment)

            constants: list[_ConstantSnapshot] = []
            for name in sorted(_SNAPSHOT_CONSTANTS):
                initialized = True
                value = _require_initialized(name)
                try:
                    copied = deepcopy(value)
                except Exception as error:
                    raise UnsupportedLegacyState(
                        f"cannot snapshot legacy constant {name!r}: {error}"
                    ) from error
                constants.append(_ConstantSnapshot(name, initialized, copied))

            variables: list[tuple[str, Any]] = []
            for name in (
                "step", "ignored_complexes", "negative_design_complexes",
                "mutation_num", "pore_bottleneck_activation_index",
            ):
                value = getattr(global_config.current_run_state, name)
                try:
                    copied = deepcopy(value)
                except Exception as error:
                    raise UnsupportedLegacyState(
                        f"cannot snapshot legacy variable {name!r}: {error}"
                    ) from error
                variables.append((name, copied))

            pre_update = getattr(manager, "_pre_update_snapshot", None)
            return LegacyStateSnapshot(
                segments=tuple(
                    self._capture_object(segment, "segment") for segment in segment_values
                ),
                protomers=tuple(
                    self._capture_object(protomer, "protomer")
                    for protomer in protomers.values()
                ),
                manager=_ManagerSnapshot(
                    segments=tuple((str(name), segment) for name, segment in segments.items()),
                    unique_segments=tuple(
                        (int(identity), segment)
                        for identity, segment in getattr(
                            manager, "unique_segments", {}
                        ).items()
                    ),
                    primary_names=tuple(
                        (int(identity), str(name))
                        for identity, name in getattr(
                            manager, "primary_names", {}
                        ).items()
                    ),
                    pre_update=deepcopy(pre_update),
                ),
                constants=tuple(constants),
                variables=tuple(variables),
                run_id=self.runtime_context.run_id,
            )

    @staticmethod
    def _capture_object(value: Any, label: str) -> _ObjectSnapshot:
        try:
            attributes = deepcopy(dict(vars(value)))
        except Exception as error:
            raise UnsupportedLegacyState(
                f"cannot snapshot legacy {label} {type(value).__name__}: {error}"
            ) from error
        return _ObjectSnapshot(value=value, attributes=attributes)

    def restore_state(self, snapshot: LegacyStateSnapshot) -> None:
        """Restore a state captured by :meth:`capture_state`."""

        if not isinstance(snapshot, LegacyStateSnapshot):
            raise TypeError("snapshot must be a LegacyStateSnapshot")
        with _LEGACY_OWNER:
            self.runtime_context.require_current()
            if snapshot.run_id != self.runtime_context.run_id:
                raise UnsupportedLegacyState("snapshot belongs to another run")
            # Materialize the entire restore before the first scientific write.
            # A failing deepcopy/invalid key must not leave half the graph at
            # the old revision and half at the new revision.
            prepared = tuple(
                (item.value, deepcopy(item.attributes))
                for item in snapshot.segments + snapshot.protomers
            )
            pre_update = deepcopy(snapshot.manager.pre_update)
            constants = tuple(
                (item.name, item.initialized, deepcopy(item.value))
                for item in snapshot.constants
            )
            variables = tuple((name, deepcopy(value)) for name, value in snapshot.variables)
            if any(name not in _SNAPSHOT_CONSTANTS for name, _, _ in constants):
                raise UnsupportedLegacyState("snapshot contains unknown runtime constants")
            if any(name not in {
                "step", "ignored_complexes", "negative_design_complexes",
                "mutation_num", "pore_bottleneck_activation_index",
            } for name, _ in variables):
                raise UnsupportedLegacyState("snapshot contains unknown runtime variables")
            segments = _require_initialized("segments", None)
            manager = _require_initialized("segment_manager", None)
            if not isinstance(segments, dict) or manager is None:
                raise UnsupportedLegacyState("snapshot requires its live segment manager")
            if {id(item.value) for item in snapshot.segments} != {
                id(item) for item in manager.unique_segments.values()
            }:
                raise UnsupportedLegacyState("snapshot belongs to another segment graph")
            for target, attributes in prepared:
                target.__dict__.clear()
                target.__dict__.update(attributes)

            if isinstance(segments, dict):
                segments.clear()
                segments.update(snapshot.manager.segments)
            if manager is not None:
                manager.segments.clear()
                manager.segments.update(snapshot.manager.segments)
                manager.unique_segments.clear()
                manager.unique_segments.update(snapshot.manager.unique_segments)
                manager.primary_names.clear()
                manager.primary_names.update(snapshot.manager.primary_names)
                manager._pre_update_snapshot = pre_update

            for name, initialized, value in constants:
                if initialized:
                    owner, attribute = _RUNTIME_PATHS[name]
                    setattr(getattr(global_config, owner), attribute, value)
            for name, value in variables:
                setattr(global_config.current_run_state, name, value)

    @contextmanager
    def activate(
        self,
        candidate: Candidate | None = None,
        *,
        translation: LegacyTranslation | None = None,
        data: DataStore | None = None,
    ):
        """Own serialized legacy state; always restore it on context exit."""

        with _LEGACY_OWNER:
            self.runtime_context.require_current()
            if self._active:
                raise RuntimeError(
                    "LegacyContext does not provide nested or parallel isolation"
                )
            snapshot = self.capture_state()
            self._active = True
            self._owner_thread = threading.get_ident()
            try:
                if candidate is not None:
                    active_data = data if data is not None else DataStore()
                    found = self._translation_for(candidate, translation)
                    self._apply_candidate(candidate, found, active_data)
                yield self
            finally:
                try:
                    self.restore_state(snapshot)
                finally:
                    self._active = False
                    self._owner_thread = None


def candidate_for_mutation(
    translation: LegacyTranslation,
    replacements: Iterable[Assignment],
    *,
    data: DataStore,
) -> Candidate:
    """Build a proposed candidate without mutating globals."""

    return translation.system.edit(
        translation.candidate,
        tuple(replacements),
        data=data,
    )


def restore_native_sequence(sequence: str, protomer, segments) -> None:
    """Restore the unique shared sequence; repeated segment references update once."""
    if (len(protomer.components) == 1
            and getattr(segments[protomer.components[0]], "length_bounds", None) is not None):
        segment = segments[protomer.components[0]]
        segment.clear_mutations()
        segment.stage_sequence(sequence)
        segment.apply_mutations()
        _require_initialized("segment_manager").refresh_protomers()
        return
    offset = 0
    restored = set()
    for name in protomer.components:
        segment = segments[name]
        if id(segment) in restored:
            continue
        restored.add(id(segment))
        length = len(segment.sequence)
        segment.sequence = sequence[offset:offset + length]
        segment.clear_mutations()
        segment.clean_up()
        offset += length


def native_sequence_key(protomer, segments, *, mutated: bool = False) -> str:
    seen = set()
    parts = []
    for name in protomer.components:
        segment = segments[name]
        if id(segment) not in seen:
            parts.append(segment.mutated_sequence if mutated else segment.sequence)
            seen.add(id(segment))
    return "".join(parts)


def finalize_pending_mutations(manager=None) -> None:
    """Commit queued legacy segment mutations before candidate capture."""

    if manager is None:
        from astrolabe.core import global_config

        manager = global_config.design_state.segment_manager
    apply = getattr(manager, "apply_mutations", None)
    if not callable(apply):
        raise RuntimeError("legacy segment manager cannot apply pending mutations")
    apply()



__all__ = [
    "LegacyAssembly",
    "LegacyContext",
    "LegacyStateSnapshot",
    "LegacyTranslation",
    "LegacyVariable",
    "UnsupportedLegacyState",
    "candidate_for_mutation",
    "capture_legacy_candidate",
    "finalize_pending_mutations",
    "native_sequence_key",
    "restore_native_sequence",
    "translate_legacy_state",
]
