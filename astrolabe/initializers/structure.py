from __future__ import annotations

import json
from abc import abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from astrolabe.core.runtime_context import (
    bind_runtime_context,
    resolve_runtime_context,
)
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.initializers.base import Initializer, InitializerResult
from astrolabe.initializers.mapping import (
    ChainMapEntry,
    ResolvedChainMapping,
    load_structure_residues,
    normalize_chain_map,
    resolve_chain_mapping,
)


def to_plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def resolve_structure_path(
    value: Any,
    *,
    field: str,
    runtime_context: Any = None,
) -> Path:
    from astrolabe.config.structure_references import named_structure_path
    return named_structure_path(
        value,
        resolve_runtime_context(runtime_context).initializer_state.named_files,
    )



@dataclass(frozen=True, slots=True)
class PreparedStructure:
    path: Path
    details: dict[str, Any]


class StructureSequenceInitializer(Initializer):
    """Shared structure -> mutator -> initial-sequence implementation."""

    def __init__(
        self,
        *,
        mode: str,
        args: Any,
        mutators: dict[str, Any],
        segment_plan: dict[str, list[tuple[str, slice, list[int]]]],
        mode_config: Any,
        runtime_context: Any = None,
    ):
        self.mode = str(mode)
        self.args = args
        self.segment_plan = segment_plan
        self._runtime_context = resolve_runtime_context(runtime_context)
        self.output_dir = (
            Path(args.out_dir) / "structures" / f"{self.mode}_initializer"
        )

        initializer_cfg = getattr(args, "initializer", None)
        if not (isinstance(initializer_cfg, dict) or OmegaConf.is_dict(initializer_cfg)):
            raise ValueError(
                "Initial construction requires an initializer mapping."
            )
        self.config_path = (
            f"structure_references.{initializer_cfg.get('structure')}"
            if self.mode == "from_mutator" else "initializer.rfd3"
        )
        self.sequence_designer_alias = str(
            initializer_cfg.get("mutator") or ""
        ).strip()
        self.sequence_designer = None
        if self.sequence_designer_alias:
            if self.sequence_designer_alias not in mutators:
                raise ValueError(f"initializer.mutator references unavailable alias {self.sequence_designer_alias!r}")
            self.sequence_designer = mutators[self.sequence_designer_alias]
            capabilities = getattr(self.sequence_designer, "capabilities", None)
            if (not callable(getattr(self.sequence_designer, "design_initial_sequences", None))
                    or not getattr(capabilities, "supports_initialization_from_structure", False)):
                raise ValueError(f"Mutator {self.sequence_designer_alias!r} does not support initialization from structure")
        elif self.mode != "rfd3":
            raise ValueError("from_mutator requires initializer.mutator")

        normalized_mode_config = to_plain(mode_config)
        if not isinstance(normalized_mode_config, dict):
            raise ValueError(
                f"Initial construction requires a mapping at {self.config_path}."
            )
        self.mode_config = dict(normalized_mode_config)
        self.chain_entries = self._normalize_chain_map(self.mode_config.get("chain_map"))
        self.chain_map = {
            chain: entry.protomer for chain, entry in self.chain_entries.items()
        }
        self.allow_partial_mapping = bool(
            self.mode_config.get("allow_partial_mapping", False)
        )
        with bind_runtime_context(self._runtime_context):
            self._validate_segment_plan()

    def _normalize_chain_map(self, raw_value: Any) -> dict[str, ChainMapEntry]:
        raw = to_plain(raw_value)
        try:
            return normalize_chain_map(raw)
        except ValueError as exc:
            raise ValueError(
                f"{self.config_path}.{exc}"
            ) from exc

    def _validate_segment_plan(self) -> None:
        protomers = resolve_runtime_context(self._runtime_context).protomers
        mapped_protomers = set(self.chain_map.values())
        unknown = sorted(mapped_protomers - set(protomers))
        if unknown:
            raise ValueError(
                f"{self.config_path}.chain_map references unknown protomer(s): "
                + ", ".join(unknown)
            )
        nonprotein = sorted(
            protomer_name
            for protomer_name in mapped_protomers
            if protomers[protomer_name].type != ProtomerTypes.PROTEIN
        )
        if nonprotein:
            raise ValueError(
                f"{self.config_path} only supports protein protomers; got: "
                + ", ".join(nonprotein)
            )
        if not mapped_protomers.intersection(self.segment_plan):
            raise ValueError(
                f"{self.config_path}.chain_map must include at least one protomer "
                "with mutable protein positions."
            )

    def _mutable_positions(self, protomer_name: str) -> set[int]:
        return {
            int(position)
            for _segment_name, _segment_slice, positions in self.segment_plan.get(
                protomer_name,
                [],
            )
            for position in positions
        }

    def _resolve_chain_mappings(
        self,
        structure_path: Path,
    ) -> list[ResolvedChainMapping]:
        runtime = resolve_runtime_context(self._runtime_context)
        protomers = runtime.protomers
        segments = runtime.segments
        residues_by_chain = load_structure_residues(structure_path)
        return [
            resolve_chain_mapping(
                entry,
                residues_by_chain=residues_by_chain,
                protomer=protomers[entry.protomer],
                segments=segments,
                context_only=entry.protomer not in self.segment_plan,
            )
            for entry in self.chain_entries.values()
        ]

    def _sequence_design_features(
        self,
        mappings: list[ResolvedChainMapping],
    ) -> dict[str, Any]:
        redesigned: list[str] = []
        chains_to_design: list[str] = []
        refs_by_protomer: dict[str, dict[int, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for mapping in mappings:
            mutable_positions = self._mutable_positions(mapping.protomer)
            mapped_any = False
            for protomer_position, residue_id in zip(
                mapping.protomer_positions,
                mapping.residue_ids,
                strict=True,
            ):
                if protomer_position not in mutable_positions:
                    continue
                redesigned.append(residue_id)
                refs_by_protomer[mapping.protomer][protomer_position].append(residue_id)
                mapped_any = True
            if mapped_any:
                chains_to_design.append(mapping.structure_chain)

        protomers = resolve_runtime_context(self._runtime_context).protomers
        tied_groups: list[list[str]] = []
        for protomer_name, refs_by_position in refs_by_protomer.items():
            protomer = protomers[protomer_name]
            grouped_positions: set[int] = set()
            for group in protomer.tied_positions:
                mutable_group = sorted(
                    {
                        int(position)
                        for position in group
                        if refs_by_position.get(int(position))
                    }
                )
                refs = [
                    residue_id
                    for position in mutable_group
                    for residue_id in refs_by_position[position]
                ]
                if len(refs) > 1:
                    tied_groups.append(refs)
                    grouped_positions.update(mutable_group)
            for position, refs in refs_by_position.items():
                if position not in grouped_positions and len(refs) > 1:
                    tied_groups.append(refs)

        tied_groups = [group for group in tied_groups if len(group) > 1]
        return {
            "chains_to_design": chains_to_design,
            "redesigned_residues": " ".join(redesigned),
            "symmetry_residues": "|".join(
                ",".join(group) for group in tied_groups
            ),
            "symmetry_weights": "|".join(
                ",".join([str(1.0 / len(group))] * len(group))
                for group in tied_groups
            ),
        }

    def _apply_sequences(
        self,
        sequences_by_chain: dict[str, str],
        mappings: list[ResolvedChainMapping],
    ) -> dict[str, str]:
        designed_residues: dict[str, dict[int, list[tuple[str, str]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for mapping in mappings:
            if mapping.context_only:
                continue
            chain = mapping.structure_chain
            if chain not in sequences_by_chain:
                available = ", ".join(sorted(sequences_by_chain)) or "<none>"
                raise ValueError(
                    f"Structure sequence designer output is missing chain {chain!r}. "
                    f"Available chains: {available}."
                )
            sequence = str(sequences_by_chain[chain])
            if len(sequence) != mapping.structure_length:
                raise ValueError(
                    f"Initializer sequence length mismatch for structure chain {chain!r}: "
                    f"expected {mapping.structure_length}; got {len(sequence)}."
                )
            mutable_positions = self._mutable_positions(mapping.protomer)
            for structure_index, protomer_position in zip(
                mapping.structure_indices,
                mapping.protomer_positions,
                strict=True,
            ):
                if protomer_position not in mutable_positions:
                    continue
                designed_residues[mapping.protomer][protomer_position].append(
                    (chain, sequence[structure_index])
                )

        for protomer_name in sorted(set(self.chain_map.values()).intersection(self.segment_plan)):
            expected = self._mutable_positions(protomer_name)
            observed = set(designed_residues[protomer_name])
            missing = sorted(expected - observed)
            if missing and not self.allow_partial_mapping:
                raise ValueError(
                    f"Initializer mapping does not cover mutable position(s) for protomer "
                    f"{protomer_name!r}: "
                    + ", ".join(str(position + 1) for position in missing)
                    + ". Set allow_partial_mapping=true only when retaining the existing "
                    "sequence at unmapped positions is intentional."
                )
            inconsistent_positions = [
                position + 1
                for position, values in designed_residues[protomer_name].items()
                if len({residue for _chain, residue in values}) != 1
            ]
            if inconsistent_positions:
                raise ValueError(
                    f"Initializer tied chains for protomer {protomer_name!r} produced "
                    "different residues at mutable position(s): "
                    + ", ".join(str(position) for position in inconsistent_positions)
                    + "."
                )

        runtime = resolve_runtime_context(self._runtime_context)
        runtime_segments = runtime.segments
        segment_updates: dict[int, tuple[Any, dict[int, str]]] = {}
        initialized_protomers = sorted(designed_residues)
        for protomer_name in initialized_protomers:
            segments = self.segment_plan[protomer_name]
            for segment_name, segment_slice, mutable_positions in segments:
                segment = runtime_segments[segment_name]
                for position in mutable_positions:
                    values = designed_residues[protomer_name].get(int(position))
                    if not values:
                        continue
                    relative_position = int(position - segment_slice.start)
                    designed_residue = values[0][1]
                    if designed_residue not in "ACDEFGHIKLMNPQRSTVWY":
                        raise ValueError(
                            f"Initializer sequence designer produced non-canonical residue "
                            f"{designed_residue!r} at mutable position "
                            f"{protomer_name}{int(position) + 1}."
                        )
                    _segment, updates = segment_updates.setdefault(
                        id(segment),
                        (segment, {}),
                    )
                    previous = updates.get(relative_position)
                    if previous is not None and previous != designed_residue:
                        raise ValueError(
                            f"Initializer sequence design produced inconsistent values for "
                            f"shared segment {segment_name!r} position "
                            f"{relative_position + 1}."
                        )
                    updates[relative_position] = designed_residue

        for segment, updates in segment_updates.values():
            tokens = list(segment.sequence)
            for relative_position, designed_residue in updates.items():
                if relative_position < 0 or relative_position >= len(tokens):
                    raise ValueError(
                        "Initializer segment mapping produced an out-of-range position."
                    )
                tokens[relative_position] = designed_residue
            segment.sequence = "".join(tokens)
            segment.initialized_from_random = False
        return {
            protomer_name: runtime.protomers[protomer_name].sequence
            for protomer_name in initialized_protomers
        }

    @abstractmethod
    def prepare_structure(self) -> PreparedStructure:
        pass

    def apply(self) -> InitializerResult:
        with bind_runtime_context(self._runtime_context) as ctx:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            prepared = self.prepare_structure()
            mappings = self._resolve_chain_mappings(prepared.path)
            design_features = self._sequence_design_features(mappings)
            if self.sequence_designer is not None:
                sequences_by_chain = self.sequence_designer.design_initial_sequences(
                    structure_path=prepared.path, **design_features,
                )
            else:
                # RFD3 native sequence head and coordinates are one generated sample.
                residues = load_structure_residues(prepared.path)
                sequences_by_chain = {chain: "".join(residue.amino_acid for residue in chain_residues)
                                      for chain, chain_residues in residues.items()}
                protomers = ctx.protomers
                for mapping in mappings:
                    protomer = protomers[mapping.protomer]
                    mutable = self._mutable_positions(mapping.protomer)
                    for structure_index, position in zip(mapping.structure_indices, mapping.protomer_positions, strict=True):
                        if position not in mutable and sequences_by_chain[mapping.structure_chain][structure_index] != protomer.sequence[position]:
                            raise ValueError(f"RFD3 changed a fixed/context residue at {mapping.protomer}:{position + 1}; no sequence fallback")
            initialized_sequences = self._apply_sequences(sequences_by_chain, mappings)

            manifest_path = self.output_dir / "initializer_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "mode": self.mode,
                        "sequence_designer": self.sequence_designer_alias,
                        "chain_map": self.chain_map,
                        "resolved_chain_map": [
                            {
                                "structure_chain": mapping.structure_chain,
                                "protomer": mapping.protomer,
                                "structure_residues": list(mapping.residue_ids),
                                "protomer_positions": [
                                    position + 1 for position in mapping.protomer_positions
                                ],
                                "context_only": mapping.context_only,
                            }
                            for mapping in mappings
                        ],
                        "selected_structure": str(prepared.path),
                        "structure": prepared.details,
                        "sequence_design": design_features,
                        "native_mutator_sample_index": 0 if self.sequence_designer is not None else None,
                        "mutable_position_count": len(design_features["redesigned_residues"].split()),
                        "designed_sequences_by_chain": sequences_by_chain,
                        "initialized_sequences": initialized_sequences,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return InitializerResult(
                mode="generator" if self.mode == "rfd3" else "from_mutator",
                sequences=initialized_sequences,
                structure_path=prepared.path,
                manifest_path=manifest_path,
            )


class ExistingStructureInitializer(StructureSequenceInitializer):
    def __init__(self, *, args, mutators, segment_plan, runtime_context: Any = None):
        with bind_runtime_context(runtime_context) as ctx:
            reference = ctx.initializer_state.structure_references.resolve(
                args.initializer.structure
            )
            super().__init__(
                mode="from_mutator",
                args=args,
                mutators=mutators,
                segment_plan=segment_plan,
                mode_config={"chain_map": reference.chain_map},
                runtime_context=ctx,
            )
            self.reference = reference
            self.source_path = reference.mutator_path

    def prepare_structure(self) -> PreparedStructure:
        # Keep the registered source and its author chain/residue identities.
        return PreparedStructure(path=self.source_path, details={
            "reference": self.reference.name, "file": self.reference.file,
            "source": str(self.reference.source_path), "mutator_path": str(self.source_path),
            "chain_map": self.reference.chain_map,
        })
