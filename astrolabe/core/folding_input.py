from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from astrolabe.core.cyclization import CyclicRelativePatch
from astrolabe.core.evaluation_conditions import Condition
from astrolabe.core.identity import ProtomerRef


@dataclass(frozen=True, slots=True, kw_only=True)
class Template:
    """Lightweight template container (AF3-compatible shape, no AF3 deps)."""

    mmcif: str | None
    query_to_template_map: Mapping[int, int]


@dataclass(frozen=True, slots=True, kw_only=True)
class ProteinChain:
    """Lightweight protein chain container.

    Mirrors the subset of AlphaFold3's `ProteinChain` interface used by this repo.
    """

    id: str
    sequence: str
    ptms: Sequence[tuple[str, int]]
    description: str | None = None
    unpaired_msa: str | None = None
    paired_msa: str | None = None
    templates: Sequence[Template] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RnaChain:
    id: str
    sequence: str
    modifications: Sequence[tuple[str, int]]
    unpaired_msa: str | None = None
    paired_msa: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DnaChain:
    id: str
    sequence: str
    modifications: Sequence[tuple[str, int]]
    unpaired_msa: str | None = None
    paired_msa: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Ligand:
    id: str
    smiles: str | None = None
    ccd_ids: Sequence[str] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Input:
    """Lightweight folding input container (AF3-compatible shape, no AF3 deps)."""

    name: str
    chains: Sequence[ProteinChain | RnaChain | DnaChain | Ligand]
    rng_seeds: Sequence[int]
    bonded_atom_pairs: Sequence[Any] | None = None
    cyclic_chain_ids: Sequence[str] | None = None
    cyclic_relative_patches: Sequence[CyclicRelativePatch] | None = None
    bonded_atom_pair_meta: Sequence[Any] | None = None
    user_ccd: str | None = None
    # Backend-neutral transport, interpreted strictly by the selected adapter.
    # Mol-1 accepts the official site/contact/exclusion mapping, not topology.
    constraint_ir: Mapping[str, Any] | None = None
    conditions: tuple[Condition, ...] = ()

    @property
    def protomer_refs(self) -> tuple[ProtomerRef, ...]:
        """Physical molecular copies; native chain labels remain unchanged."""
        return tuple(ProtomerRef(self.name, chain.id) for chain in self.chains)

    @property
    def protein_chains(self) -> list[ProteinChain]:
        return [c for c in self.chains if isinstance(c, ProteinChain)]

    @property
    def rna_chains(self) -> list[RnaChain]:
        return [c for c in self.chains if isinstance(c, RnaChain)]

    @property
    def dna_chains(self) -> list[DnaChain]:
        return [c for c in self.chains if isinstance(c, DnaChain)]

    @property
    def ligands(self) -> list[Ligand]:
        return [c for c in self.chains if isinstance(c, Ligand)]


@dataclass
class InputFactory:
    """Configuration owned by the CoreInput producer, not the run registry."""

    covalent_bonds: tuple[Mapping[str, Any], ...] = ()
    binding_site: Any = None
    cyclization: Any = None
    chai_restraints: Any = None
    backend_constraint_ir: Any = None
    per_residue_scores: Any = None
    channel: Any = None
    ligand_resnames: Any = None
    extra_residue_params: Any = None
    dynamic_binding_site_enabled: bool = False

    def reset_from_task(self, args) -> None:
        self.covalent_bonds = tuple(getattr(args, "covalent_bonds", None) or ())
        self.binding_site = getattr(args, "binding_site", None)
        self.cyclization = getattr(args, "cyclization", None)
        self.chai_restraints = getattr(args, "chai_restraints", None)
        self.backend_constraint_ir = getattr(args, "protenix_constraint", None)
        self.per_residue_scores = getattr(args, "per_residue_scores", None)
        self.channel = getattr(args, "channel", None)
        self.ligand_resnames = getattr(args, "ligand_resnames", None)
        self.extra_residue_params = None
        self.dynamic_binding_site_enabled = bool(getattr(args, "dynamic_binding_site_enabled", False))

    def project_conditions(
        self,
        oligo_name: str,
        protomer_lengths: Mapping[str, int],
        *,
        dynamic_binding_site=None,
    ) -> tuple[Condition, ...]:
        from astrolabe.core.binding_site import parse_binding_site, resolve_pocket_constraint
        from astrolabe.core.chain_resolution import resolve_single_chain_id
        from astrolabe.core.cyclization import (
            derive_cyclic_chain_ids,
            derive_cyclic_relative_patches,
            derive_global_cyclic_relative_patches,
            derive_highfold_cycpoem_relative_patches,
            expand_cyclization_bonds_for_oligo,
            filter_expanded_bonds_for_signal_modes,
            parse_cyclization,
            resolve_cyclization_bond_specs,
            resolve_cyclization_bonds,
        )
        from astrolabe.core.evaluation_conditions import (
            AtomRef,
            BackendConstraint,
            ContactConstraint,
            Condition,
            CovalentBond,
            CyclicBond,
            CyclicEncoding,
            DistanceConstraint,
            FocusSites,
            ResidueRef,
        )

        projected: list[Condition] = []
        if self.backend_constraint_ir is not None:
            projected.append(Condition(BackendConstraint("protenix", self.backend_constraint_ir)))
        if self.chai_restraints is not None:
            projected.append(Condition(BackendConstraint("chai1", self.chai_restraints)))
        cyc_spec = parse_cyclization(self.cyclization)
        if cyc_spec is not None:
            resolved = resolve_cyclization_bonds(cyc_spec, protomer_lengths=dict(protomer_lengths))
            chain_ids = derive_cyclic_chain_ids(
                resolved, oligo_name=oligo_name, protomer_lengths=dict(protomer_lengths),
            ) if resolved else ()
            if cyc_spec.encoding.enabled:
                if cyc_spec.encoding.mode == "highfold_cycpoem":
                    patches = derive_highfold_cycpoem_relative_patches(
                        resolved, oligo_name=oligo_name, protomer_lengths=dict(protomer_lengths),
                    )
                elif cyc_spec.encoding.mode == "global_equivalent":
                    patches = derive_global_cyclic_relative_patches(
                        resolved, oligo_name=oligo_name, protomer_lengths=dict(protomer_lengths),
                    )
                else:
                    patches = derive_cyclic_relative_patches(
                        resolved, oligo_name=oligo_name, protomer_lengths=dict(protomer_lengths),
                        default_offset_window=int(cyc_spec.offset_window or 3),
                    )
                if chain_ids or patches:
                    projected.append(Condition(CyclicEncoding(tuple(chain_ids), tuple(patches))))
            if any(str(getattr(bond, "signal_mode", "both")).lower() in {"bond_only", "both"}
                   for bond in resolved):
                specs = resolve_cyclization_bond_specs(
                    cyc_spec, protomer_lengths=dict(protomer_lengths), require_order_for_generic=True,
                )
                for bond in filter_expanded_bonds_for_signal_modes(
                    expand_cyclization_bonds_for_oligo(specs, oligo_name=oligo_name)
                ):
                    first = AtomRef(bond.atom1[0], bond.atom1[1], bond.atom1[2])
                    second = AtomRef(bond.atom2[0], bond.atom2[1], bond.atom2[2])
                    projected.append(Condition(CyclicBond(
                        first, second, bond.order, bond.target_distance, bond.is_head_to_tail,
                    )))

        for bond in self.covalent_bonds or ():
            if set(bond) - {"atom1", "atom2", "order", "required"}:
                raise ValueError("covalent_bonds has unsupported declaration fields")
            required = bond.get("required", True)
            if type(required) is not bool:
                raise ValueError("covalent_bonds.required must be a boolean")
            atom1, atom2 = dict(bond.get("atom1") or {}), dict(bond.get("atom2") or {})
            endpoints = []
            for atom in (atom1, atom2):
                if set(atom) != {"chain_id", "resseq", "atom_name"}:
                    raise ValueError("Each covalent endpoint needs exactly chain_id, resseq and atom_name")
                if type(atom["resseq"]) is not int or atom["resseq"] < 1:
                    raise ValueError("covalent_bonds resseq must be a positive integer, without coercion")
                if any(not isinstance(atom[key], str) or not atom[key] or atom[key].strip() != atom[key]
                       for key in ("chain_id", "atom_name")):
                    raise ValueError("Covalent chain_id and atom_name must be explicit nonempty strings")
                selector = str(atom.get("chain_id") or "").strip()
                chain_id = resolve_single_chain_id(oligo_name, selector, context="covalent_bonds")
                if chain_id is None:
                    raise ValueError(f"Covalent bond chain selector {selector!r} does not resolve in {oligo_name!r}")
                try:
                    endpoints.append(AtomRef(chain_id, int(atom["resseq"]), str(atom["atom_name"])))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError("Each covalent_bonds endpoint needs chain_id, resseq and atom_name") from error
            if endpoints:
                projected.append(Condition(CovalentBond(endpoints[0], endpoints[1], bond.get("order")), required=required))

        binding_site_cfg = self.binding_site if self.binding_site is not None else dynamic_binding_site
        for binding_site_cfg in (binding_site_cfg,):
            spec = parse_binding_site(binding_site_cfg, oligo_name=oligo_name)
            if spec is None:
                continue
            binder = resolve_single_chain_id(oligo_name, spec.binder.chain, context="binding_site binder")
            target = resolve_single_chain_id(oligo_name, spec.target.chain, context="binding_site target")
            if binder is None or target is None:
                continue
            if spec.mode in {"pocket", "both"}:
                pocket = resolve_pocket_constraint(spec)
                site_chain = binder if pocket.contact_chain == spec.binder.chain else target
                partner = binder if pocket.binder_chain == spec.binder.chain else target
                projected.append(Condition(FocusSites(
                    tuple(ResidueRef(site_chain, pos) for pos in pocket.contact_positions),
                    (partner,), spec.max_distance,
                )))
            if spec.mode in {"contact", "both"}:
                if not spec.binder.positions or not spec.target.positions:
                    continue
                for binder_pos in spec.binder.positions:
                    for target_pos in spec.target.positions:
                        projected.append(Condition(DistanceConstraint(
                            ResidueRef(binder, binder_pos), ResidueRef(target, target_pos),
                            spec.max_distance, spec.min_distance,
                        )))
        return tuple(projected)


# Preserve class identity for existing imports, native payloads and recovery.
CoreInput = Input


def snapshot_folding_inputs(inputs: Mapping[str, Input]) -> dict[str, Input]:
    """Isolate outgoing inputs while retaining their backend-compatible types."""
    return deepcopy(dict(inputs))
