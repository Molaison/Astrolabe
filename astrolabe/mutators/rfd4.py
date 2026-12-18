"""Joint sequence/structure proposals from accepted complexes."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import copy
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import tempfile

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.generation import generator_capabilities
from astrolabe.mutators.state_protocol import (
    ScientificState, digest, fields, natural, file_reference, validate_reference,
)
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.capabilities import MutatorCapabilities, PROTEIN_ONLY
from astrolabe.mutators.rfd4_backend import manifest_settings, record_digest
from astrolabe.mutators.rfd4_types import (
    AtomRef, ChainSpec, ConditionPlan, CovalentLink, GenerationRequest, GenerationResult,
    HBondCondition, ResidueRef, sequence_release_sites,
    NativeCondition,
)
from astrolabe.mutators.utils import prepare_exclude_sites
from astrolabe.evaluators.per_residue_scores import combine_per_proto_mutator_scores
from astrolabe.utils.mmcif_ids import int_id_to_str_id


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _prepared_backend_digest(prepared):
    # Older durable proposals embed the complete backend inventory.
    binding = prepared["backend"]
    if isinstance(binding, Mapping):
        return record_digest(binding)
    if not isinstance(binding, str) or len(binding) != 64 or any(c not in "0123456789abcdef" for c in binding):
        raise ValueError("Invalid frozen RFD4 backend identity")
    return binding


def structure_sequences(path: str | Path, chains: tuple[ChainSpec, ...] = (), *, use_author_identifiers: bool = False, topology: CovalentLink | None = None) -> dict[str, str]:
    """Read canonical polymers and explicitly declared single-CCD ligands."""
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    path = Path(path)
    ligands = {c.chain: c.sequence for c in chains if c.kind == "ligand"}
    nucleic = {c.chain: c.kind for c in chains if c.kind in {"rna", "dna"}}

    def polymer_token(chain, residue):
        kind = nucleic.get(chain)
        if kind == "rna":
            return residue if residue in {"A", "C", "G", "U"} else "?"
        if kind == "dna":
            return residue[1] if residue in {"DA", "DC", "DG", "DT"} else "?"
        token = seq1(residue, undef_code="?")
        return token if token in AMINO_ACIDS else "?"

    if path.suffix.lower() in {".cif", ".mmcif"}:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict
        record = MMCIF2Dict(str(path))
        if any(group == "HETATM" and residue not in {"HOH", "WAT"}
               and ligands.get(chain) != residue
               for group, residue, chain in zip(record.get("_atom_site.group_PDB", ()),
                                                record.get("_atom_site.label_comp_id", ()),
                                                record.get("_atom_site.label_asym_id", ()))):
            raise ValueError("RFD4 does not support nonprotein chemical components")
        if topology is not None:
            topology.verify_conn({k.removeprefix("_struct_conn."): v for k, v in record.items()
                                  if k.startswith("_struct_conn.")})
        elif any(kind in {"covale", "disulf", "modres"}
               for kind in record.get("_struct_conn.conn_type_id", ())):
            raise ValueError("RFD4 does not support covalent or disulfide constraints")
        names = record["_atom_site.label_comp_id"]
        count = len(names)
        chain_ids = record["_atom_site.auth_asym_id"] if use_author_identifiers else record["_atom_site.label_asym_id"]
        positions = record["_atom_site.auth_seq_id"] if use_author_identifiers else record["_atom_site.label_seq_id"]
        if use_author_identifiers and any(value not in {".", "?"} for value in record.get("_atom_site.pdbx_PDB_ins_code", ["?"] * count)):
            raise ValueError("Author-numbered generated structures cannot have insertion codes")
        rows = zip(record["_atom_site.group_PDB"], chain_ids,
                   positions, names,
                   record.get("_atom_site.label_alt_id", ["."] * count),
                   record.get("_atom_site.pdbx_PDB_model_num", ["1"] * count),
                   record.get("_atom_site.auth_seq_id", ["."] * count), strict=True)
        residues, models = {}, set()
        for group, chain, position, name, alternate, model, author_position in rows:
            if name in {"HOH", "WAT"}:
                continue
            if chain in ligands:
                if group != "HETATM" or name != ligands[chain]:
                    raise ValueError("RFD4 ligand chain must contain its declared CCD component only")
                if topology is not None and chain == topology.ligand.chain:
                    effective = author_position if position in {".", "?"} else position
                    if effective != str(topology.ligand.position):
                        raise ValueError("RFD4 covalent ligand residue numbering disagrees with declared topology")
                position, token = author_position, name
            else:
                token = polymer_token(chain, name)
                if group != "ATOM" or token == "?" or position in {".", "?"}:
                    raise ValueError("Structure requires canonical unmodified residues of the declared polymer")
            if alternate not in {".", "?"}:
                raise ValueError("RFD4 requires unambiguous residue/atom identities")
            models.add(model)
            key = (chain, position)
            if key in residues and residues[key] != token:
                raise ValueError("RFD4 has ambiguous physical residue identities")
            residues[key] = token
        if len(models) != 1:
            raise ValueError("RFD4 requires exactly one structural model")
        sequences = {}
        for (chain, _), token in residues.items():
            if chain in ligands and chain in sequences:
                raise ValueError("RFD4 supports exactly one ligand residue per physical chain")
            sequences[chain] = sequences.get(chain, "") + token
        if not set(ligands) <= set(sequences):
            raise ValueError("RFD4 structure is missing a declared ligand chain")
        return sequences
    else:
        if topology is not None:
            raise ValueError("Covalent RFD4 requires an accepted mmCIF with explicit struct_conn")
        if any(line.startswith(("LINK  ", "SSBOND")) for line in path.read_text().splitlines()):
            raise ValueError("RFD4 does not support covalent or disulfide constraints")
        parser = PDBParser(QUIET=True)
    structure = parser.get_structure("accepted", str(path))
    if len(structure) != 1:
        raise ValueError("RFD4 requires exactly one structural model")
    sequences = {}
    for chain in structure[0]:
        residues = [residue for residue in chain if residue.id[0] != "W"]
        if not residues:
            continue
        sequence = ""
        if chain.id in ligands:
            if (len(residues) != 1 or residues[0].resname != ligands[chain.id]
                    or residues[0].id[0] == " " or residues[0].is_disordered()):
                raise ValueError("RFD4 requires one unambiguous declared CCD ligand residue")
            sequences[str(chain.id)] = residues[0].resname
            continue
        for residue in residues:
            token = polymer_token(chain.id, residue.resname)
            if residue.id[0] != " " or token == "?":
                raise ValueError("Structure requires canonical unmodified residues of the declared polymer")
            if residue.is_disordered():
                raise ValueError("RFD4 requires unambiguous residue/atom identities")
            sequence += token
        sequences[str(chain.id)] = sequence
    if not set(ligands) <= set(sequences):
        raise ValueError("RFD4 structure is missing a declared ligand chain")
    return sequences


def _request_from_record(record: dict, structure_path: str, *, expected_mode=None) -> GenerationRequest:
    # Old records had no mode: recover partial/inpaint only from their backend.
    mode = record.get("mode", expected_mode or "partial")
    if ((expected_mode is not None and mode != expected_mode)
            or (mode == "inverse_folding" and "mode" not in record)):
        raise ValueError("RFD4 prepared generation mode differs from backend")

    plan = record["plan"]
    if mode == "inverse_folding" and set(plan) - ConditionPlan.__dataclass_fields__.keys():
        raise ValueError("Unsupported conditions in inverse_folding request")
    return GenerationRequest(
        structure_path=structure_path, assembly=record["assembly"],
        chains=tuple(ChainSpec(**chain) for chain in record["chains"]),
        plan=ConditionPlan(
            released=tuple(ResidueRef(**site) for site in plan["released"]),
            fixed_coordinates=tuple(ResidueRef(**site) for site in plan["fixed_coordinates"]),
            hbonds=tuple(HBondCondition(AtomRef(**item["atom"]), item["role"])
                         for item in plan["hbonds"]),
            excluded_amino_acids=tuple(plan["excluded_amino_acids"]),
            feedback_json=plan["feedback_json"],
            reconstruction=plan.get("reconstruction"),
            fixed_backbone=(tuple(ResidueRef(**s) for s in plan["fixed_backbone"])
                            if plan.get("fixed_backbone") is not None else None),
            fixed_sidechain=tuple(ResidueRef(**s) for s in plan.get("fixed_sidechain", ())),
            conformer_ccd=plan.get("conformer_ccd"),
            movable_ligand_atoms=tuple(AtomRef(**a) for a in plan.get("movable_ligand_atoms", ())),
            conditions=tuple(NativeCondition.from_record(c) for c in plan.get("conditions", ())),
            sequence_release=(tuple(ResidueRef(**site) for site in plan["sequence_release"])
                              if plan.get("sequence_release") is not None else None),
        ), seed=record["seed"], mode=mode, output_kind=record.get("output_kind", "structure"), topology=CovalentLink.from_record(record.get("topology")),
    )


def _sequence_edit_sites(request, sequences):
    """Project a validated native sequence onto the current parent's edit budget.

    A historical request released at most its allocation and needs no projection.
    The planner freezes site priority so replay never consults live policy or RNG.
    """
    planning = json.loads(request.plan.feedback_json).get("planning", {})
    priority = planning.get("sequence_edit_priority")
    budget = planning.get("budget")
    released = request.plan.mutable_sites
    if priority is None and (budget is None or len(released) <= budget):
        return None
    if type(budget) is not int or budget <= 0 or not priority:
        raise ValueError("Invalid frozen RFD4 sequence edit budget or priority")
    ordered = [ResidueRef(**site) for site in priority]
    if len(ordered) != len(released) or set(ordered) != set(released):
        raise ValueError("RFD4 edit priority does not match released sequence sites")
    changed = {
        ResidueRef(chain.chain, i)
        for chain in request.chains if chain.kind == "protein"
        for i, (before, after) in enumerate(zip(chain.sequence, sequences[chain.chain]), 1)
        if before != after
    }
    return set([ref for ref in ordered if ref in changed][:budget])


class RFD4Mutator(Mutator):
    name = "rfd4"
    requires_exclusive_mutation = True
    capabilities = MutatorCapabilities(supported_types=PROTEIN_ONLY, needs_structure=True)

    def __init__(self, *, assembly, binder_chains, target_chains, python_bin,
                 source_dir, model_dir, cache_dir, generation=None,
                 max_fixed_atom_rmsd=None, request_timeout=1800, feedback=None,
                 position_selector=None, mutation_weight=1.0, seed=0, sequence_release=None,
                 fixed_backbone_selector=None, fixed_sidechain_selector=None, conditions=(), movable_ligand_selector=None, ligand_conformer=None,
                 bootstrap_structures=None, structure_source=None):
        from astrolabe.mutators.rfd4_backend import RFD4Backend, validate_generation
        if not isinstance(assembly, str) or not assembly:
            raise ValueError("RFD4 assembly must be explicit")
        self.assembly = assembly
        self.structure_source = structure_source
        self.bootstrap_reference = None
        if bootstrap_structures is not None:
            if not isinstance(bootstrap_structures, Mapping) or set(bootstrap_structures) != {assembly}:
                raise ValueError("RFD4 bootstrap_structures must map its assembly to one coordinate file")
            source = Path(bootstrap_structures[assembly])
            if not source.is_absolute() or not source.is_file():
                raise ValueError("RFD4 bootstrap structure must be an existing absolute file")
            self.bootstrap_reference = file_reference(source)
        self.binder_chains = tuple(str(chain) for chain in binder_chains)
        self.target_chains = tuple(str(chain) for chain in target_chains)
        groups = self.binder_chains + self.target_chains
        if not self.binder_chains or not self.target_chains or len(set(groups)) != len(groups):
            raise ValueError("RFD4 binder_chains and target_chains must be nonempty and disjoint")
        if feedback is not None and not hasattr(feedback, "items"):
            raise TypeError("RFD4 feedback must be an optional mapping")
        self.feedback = dict(feedback or {})
        unknown = set(self.feedback) - {"enabled", "chemistry", "retention", "fixed_plan_path",
                                       "repair_unsatisfied_attempts", "reconstruction"}
        if unknown:
            raise ValueError(f"Unknown RFD4 feedback options: {sorted(unknown)}")
        proposal_feedback = self.feedback.get("repair_unsatisfied_attempts", False)
        if not isinstance(proposal_feedback, bool):
            raise ValueError("repair_unsatisfied_attempts must be boolean")
        if proposal_feedback and (not self.feedback.get("enabled")
                                  or not ((self.feedback.get("retention") or {}).get("local_repair")
                                          or self.feedback.get("reconstruction"))
                                  or self.feedback.get("fixed_plan_path")):
            raise ValueError("Proposal feedback requires enabled local repair without a fixed plan")
        if (generation or {}).get("output_kind") == "sequence_only" and (proposal_feedback or structure_source):
            raise ValueError("sequence_only cannot supply generated coordinates for feedback or structure_source")
        self._failed_hbond_attempts = Counter()
        self._hbond_attempt_history = []
        self._observed_requests = {}
        # The ordinary CLI represents an absent selector with the literal
        # expression "None", while programmatic construction uses Python None.
        if isinstance(position_selector, str) and position_selector.strip() == "None":
            position_selector = None
        self.position_selector = position_selector
        self.mutation_weight = float(mutation_weight)
        if not math.isfinite(self.mutation_weight) or self.mutation_weight < 0:
            raise ValueError("RFD4 mutation_weight must be finite and nonnegative")
        self.seed = int(seed)
        settings = validate_generation(generation)
        self.batch_size = settings.get("batch_size", 1)
        self.excluded_chains = tuple(settings.get("exclude_chains", ()))
        if not set(self.excluded_chains) <= set(self.target_chains):
            raise ValueError("RFD4 can only exclude target chains")
        if (self.batch_size > 1 or self.excluded_chains) and (
                self.feedback.get("enabled") or proposal_feedback or movable_ligand_selector is not None):
            raise ValueError("RFD4 batched/cropped proposals require a fixed ligand and no feedback")
        self.mode = settings["mode"]
        self.output_kind = settings.get("output_kind", "structure")
        self.sequence_release = sequence_release_sites(
            self.mode, sequence_release, self.binder_chains, self.feedback,
        ) or frozenset()
        from .rfd4_selectors import validate_selectors
        validate_selectors(fixed_backbone_selector, fixed_sidechain_selector, conditions, movable_ligand_selector, self.mode, ligand_conformer)
        self.ligand_conformer = ligand_conformer
        self.movable_ligand_selector = movable_ligand_selector
        self.fixed_backbone_selector = fixed_backbone_selector
        self.fixed_sidechain_selector = fixed_sidechain_selector
        self.conditions = list(conditions)
        explicit_geometry = any(s is not None for s in (fixed_backbone_selector, fixed_sidechain_selector, movable_ligand_selector)) or bool(conditions)
        legacy_plan = self.feedback.get("fixed_plan_path") or self.feedback.get("reconstruction")
        self.selector_geometry = explicit_geometry or (not legacy_plan and sequence_release is None and (
            self.mode == "inverse_folding" or not self.feedback.get("enabled") or position_selector is not None))
        if explicit_geometry and (self.feedback.get("fixed_plan_path") or self.feedback.get("reconstruction")):
            raise ValueError("RFD4 coordinate selectors require an indexed dynamic plan")
        if max_fixed_atom_rmsd is None and not self.selector_geometry:
            max_fixed_atom_rmsd = 0.5
        import os
        self.backend = RFD4Backend(
            python_bin=python_bin, source_dir=source_dir, model_dir=model_dir,
            cache_dir=cache_dir, generation=generation,
            peptide_reference=(self.bootstrap_reference if self.mode == "inverse_folding"
                               and os.environ.get("ASTROLABE_RFD4_REPAIR_PEPTIDE_INPUT") == "1" else None),
            max_fixed_atom_rmsd=max_fixed_atom_rmsd, request_timeout=request_timeout,
        )
        if self.feedback.get("reconstruction") is not None:
            from .rfd4_reconstruction import reconstruction_bounds
            reconstruction_bounds(dict(self.feedback["reconstruction"]))
            if (not self.feedback.get("enabled") or self.feedback.get("fixed_plan_path")
                    or self.backend.generation.get("mode") != "inpaint" or position_selector is not None):
                raise ValueError("Variable reconstruction requires dynamic feedback, inpaint and no position selector")

    @property
    def generation_capabilities(self):
        return getattr(
            self.backend,
            "generation_capabilities",
            generator_capabilities("rfd4", role="mutator"),
        )

    def declare_variable_topology(self):
        """Declare the bounded logical variable before the design System exists."""
        config = self.feedback.get("reconstruction")
        if config is None:
            return
        from .rfd4_reconstruction import reconstruction_bounds
        bounds = reconstruction_bounds(dict(config))
        if len(self.binder_chains) != 1 or len(set(self.assembly)) != len(self.assembly):
            raise ValueError("Variable reconstruction requires one nonrepeated protein binder")
        design_state = resolve_runtime_context().design_state
        all_protomers = design_state.protomers
        all_segments = design_state.segments
        uses = Counter(id(all_segments[component])
                       for proto in all_protomers.values() for component in proto.components)
        binder = None
        for index, name in enumerate(self.assembly, 1):
            cid, proto = int_id_to_str_id(index), all_protomers[name]
            if cid in self.binder_chains:
                if (proto.type != ProtomerTypes.PROTEIN or len(proto.components) != 1
                        or proto.ptm_dict or proto.locked_positions or getattr(proto, "_homology", None)
                        or not all(proto.mutable_mask)):
                    raise ValueError("Variable binder must be one fully mutable unmodified segment without homology")
                segment = all_segments[proto.components[0]]
                if uses[id(segment)] != 1 or segment.is_fixed:
                    raise ValueError("Variable binder cannot share a segment or fix sequence positions")
                if not bounds[0] <= len(segment.sequence) <= bounds[1]:
                    raise ValueError("Accepted binder length is outside the declared reconstruction bounds")
                if getattr(segment, "length_bounds", None) not in (None, bounds):
                    raise ValueError("Conflicting variable-length declarations")
                binder = segment
            elif cid not in self.target_chains or proto.type != ProtomerTypes.CCD:
                raise ValueError("Variable reconstruction supports only fixed CCD ligand targets")
        if binder is None:
            raise ValueError("Variable reconstruction binder chain is absent")
        binder.length_bounds = bounds

    def _validate_boundary(self, runtime_config):
        ctx = resolve_runtime_context()
        config = runtime_config or {}
        if config.get("mutator_stack_pre_update") or config.get("updated_sites"):
            raise ValueError("RFD4 cannot run on preupdated or stacked mutations")
        if ctx.design_state.segment_manager._pre_update_snapshot is not None:
            raise ValueError("RFD4 cannot run on preupdated mutations")
        for segment in ctx.design_state.segments.values():
            if segment.mutations or getattr(segment, "pending_sequence", None) is not None:
                raise ValueError("RFD4 cannot run on pending mutation stacks")
        for key in ("aa_bias", "bias_AA", "AA_bias", "enforce_mutation_num",
                    "entropy_cutoff", "transition_consistency_gate_context"):
            if config.get(key):
                raise ValueError(f"RFD4 does not support probability-dependent option {key}")
        diagnostics = config.get("state_conflict_diagnostics")
        if diagnostics and (not hasattr(diagnostics, "get") or diagnostics.get("enabled", False)):
            raise ValueError("RFD4 does not provide probability-based state conflict diagnostics")
        for key in ("covalent_bonds", "cyclization"):
            if getattr(ctx.input_factory, key) and not (key == "covalent_bonds" and self.mode == "inverse_folding"):
                raise ValueError(f"RFD4 does not support {key}")

    def _covalent_link(self, ctx, chains):
        if not ctx.input_factory.covalent_bonds:
            return None
        from astrolabe.core.evaluation_conditions import CovalentBond
        conditions = ctx.input_factory.project_conditions(
            self.assembly, {c.protomer: c.residue_count for c in chains})
        bonds = [c for c in conditions if type(c.value) is CovalentBond]
        if len(bonds) != 1 or not bonds[0].required or bonds[0].value.order not in (None, "single"):
            raise ValueError("RFD4 supports one required protein–ligand single bond")
        ends = [AtomRef(*r.as_triple()) for r in (bonds[0].value.first, bonds[0].value.second)]
        ends.sort(key=lambda r: r.chain not in self.binder_chains)
        topology = CovalentLink(*ends, ctx.nonstandard_residues.custom_ccd)
        topology.validate(chains)
        anchor = topology.protein
        if ResidueRef(anchor.chain, anchor.position) in self.sequence_release:
            raise ValueError("RFD4 sequence_release cannot include a covalent anchor")
        return topology

    def _parent_scores(self, scores, runtime, ctx):
        if self.bootstrap_reference is None and self.structure_source is None:
            return scores
        alias = getattr(self, "alias", None) or self.name
        if self.structure_source not in (None, f"mutator.{alias}.structure"):
            raise ValueError(f"Expected the RFD4 producer reference mutator.{alias}.structure")
        parent = getattr(ctx.components.decisions, "last_accepted", None)
        if parent is None:
            if runtime.get("step", 0) > 1:
                raise ValueError("RFD4 needs the accepted trajectory step to select its parent")
            parent = 0
        if parent == 0 and self.bootstrap_reference is not None:
            path = validate_reference(self.bootstrap_reference)
        elif parent > 0 and self.structure_source:
            from astrolabe.design.generated_structure import read_generated_publication
            record = runtime.get("accepted_generated_structures", {}).get(self.assembly)
            if not record or record["step"] != parent:
                raise ValueError(f"Missing RFD4 publication for accepted step {parent}")
            index, path = read_generated_publication(record["index_path"])
            attempt = index["attempt"].split(":")
            if (index["assembly"] != self.assembly or index["attempt"] != record["attempt"]
                    or attempt[:2] != [str(record.get("origin_step", parent)), alias]
                    or index["structure_digest"] != record["structure_digest"]
                    or index["request_digest"] != record["request_digest"]):
                raise ValueError("Accepted RFD4 structure disagrees with its recorded producer or candidate")
        else:
            return scores
        # The geometry view is local to this proposal. Keep evaluator evidence and
        # the accepted score object intact for scoring, decisions and other mutators.
        view = copy(scores)
        view.artifacts = copy(scores.artifacts)
        view.complex_paths = {**(scores.complex_paths or {}), self.assembly: Path(path)}
        view.complex_poses = None
        return view

    def prepare_generation(self, protomers, evaluation_scores, runtime_config=None, *,
                           allocation=None, proposal_seed=None, protected_positions=None):
        from astrolabe.mutators.rfd4_feedback import analyze_interface, plan_conditions
        self._validate_boundary(runtime_config)
        self.declare_variable_topology()
        ctx = resolve_runtime_context()
        all_protomers = ctx.design_state.protomers
        all_segments = ctx.design_state.segments
        chains = []
        for index, name in enumerate(self.assembly):
            if name not in all_protomers:
                raise ValueError(f"Unknown RFD4 protomer {name!r}")
            proto = all_protomers[name]
            physical_id = int_id_to_str_id(index + 1)
            if proto.type == ProtomerTypes.CCD:
                if (physical_id not in self.target_chains or not proto.sequence
                        or "," in proto.sequence or not proto.sequence.isalnum()):
                    raise ValueError("RFD4 supports one fixed CCD ligand per target chain")
                chains.append(ChainSpec(physical_id, name, proto.sequence, kind="ligand"))
            else:
                if proto.type != ProtomerTypes.PROTEIN or proto.ptm_dict or set(proto.sequence) - AMINO_ACIDS:
                    raise ValueError("RFD4 supports canonical proteins and fixed CCD ligand targets")
                chains.append(ChainSpec(physical_id, name, proto.sequence))
        chains = tuple(chains)
        physical = {chain.chain for chain in chains}
        if set(self.binder_chains + self.target_chains) != physical:
            raise ValueError("RFD4 chain groups must cover the complete physical assembly")
        evaluation_scores = self._parent_scores(evaluation_scores, runtime_config or {}, ctx)
        paths = getattr(evaluation_scores, "complex_paths", {}) or {}
        if self.assembly not in paths:
            raise ValueError("RFD4 requires an accepted evaluator complex for its assembly")
        path = str(paths[self.assembly])
        topology = self._covalent_link(ctx, chains)
        if structure_sequences(path, chains, topology=topology) != {chain.chain: chain.sequence for chain in chains}:
            raise ValueError("RFD4 accepted structure does not match current source sequences")
        if self.excluded_chains:
            excluded = set(self.excluded_chains)
            # Preserve physical IDs across native normalization and sequence handoff.
            if (topology or {c.chain for c in chains[-len(excluded):]} != excluded
                    or any(c.kind != "protein" or any(all_protomers[c.protomer].mutable_mask)
                           for c in chains if c.chain in excluded)):
                raise ValueError("Only trailing fixed protein partner chains may be omitted by RFD4")
            chains = tuple(c for c in chains if c.chain not in excluded)


        uses = Counter(id(all_segments[component])
                       for proto in all_protomers.values() for component in proto.components)
        copies = Counter(chain.protomer for chain in chains)
        for chain in chains:
            if chain.chain not in self.binder_chains or chain.protomer not in protomers:
                continue
            proto = all_protomers[chain.protomer]
            for component, region in zip(proto.components, proto.components_slices):
                segment = all_segments[component]
                if any(proto.mutable_mask[region]) and (uses[id(segment)] > 1 or copies[chain.protomer] > 1):
                    raise ValueError("RFD4 cannot represent mutable shared segments or repeated copies")
        selected = {name: proto for name, proto in protomers.items()
                    if name in copies and any(chain.protomer == name and chain.chain in self.binder_chains
                                              for chain in chains)}
        reconstruction = self.feedback.get("reconstruction")
        excluded = prepare_exclude_sites(
            self.position_selector, evaluation_scores, selected,
            runtime_config={**(runtime_config or {}), "proposal_selector_protomers": all_protomers},
            mutator_alias=getattr(self, "alias", self.name),
            fallback_to_all_mutable_if_selector_empty=False,
        ) if selected and reconstruction is None else {}
        eligible = tuple(ResidueRef(chain.chain, position + 1)
                         for chain in chains if chain.chain in self.binder_chains and chain.protomer in selected
                         for position in range(len(chain.sequence))
                         if selected[chain.protomer].mutable_mask[position]
                         and position not in excluded.get(chain.protomer, ())
                         and position not in (protected_positions or {}).get(chain.protomer, ()))
        if self.selector_geometry:
            from .rfd4_selectors import resolve_conditions
            backbone, sidechain, conditions, mobile = resolve_conditions(
                self.assembly, evaluation_scores, all_protomers, self.fixed_backbone_selector,
                self.fixed_sidechain_selector, self.conditions, self.movable_ligand_selector,
            )
            # Proteina fixes the residue identity when a non-backbone atom is fixed.
            sequences = {c.chain: c.sequence for c in chains}
            locked = {r for r in sidechain if sequences[r.chain][r.position - 1] != "G"}
            if topology is not None:
                anchor = topology.protein
                locked.add(ResidueRef(anchor.chain, anchor.position))
            eligible = tuple(r for r in eligible if r not in locked)
        if self.sequence_release:
            binder_sites = {ResidueRef(c.chain, i) for c in chains if c.chain in self.binder_chains
                            for i in range(1, c.residue_count + 1)}
            if not self.sequence_release <= binder_sites:
                raise ValueError("sequence_release exceeds physical binder length")
            eligible = tuple(site for site in eligible if site in self.sequence_release)
        if reconstruction is None:
            budget = self.n_mutations() if allocation is None else allocation
        else:
            # Explicit topology replacement is a bounded native operation;
            # source residue release count is not a point substitution budget.
            budget = 0 if allocation == 0 else len(eligible)
        if not eligible or budget == 0:
            return None
        combined = (combine_per_proto_mutator_scores(evaluation_scores, runtime_config)
                    if reconstruction is None else None)
        site_scores = None
        if combined is not None:
            site_scores = {}
            for chain in chains:
                if chain.protomer not in selected:
                    continue
                values = combined.get(chain.protomer)
                if values is None or len(values) != len(chain.sequence):
                    raise ValueError("RFD4 named per-residue scores must cover each mutable protomer")
                for position, value in enumerate(values, 1):
                    if not math.isfinite(float(value)):
                        raise ValueError("RFD4 site scores must be finite")
                    site_scores[ResidueRef(chain.chain, position)] = float(value)
        feedback = None
        fixed_plan_path = self.feedback.get("fixed_plan_path")
        if self.feedback.get("enabled", False) and not fixed_plan_path:
            feedback = analyze_interface(path, self.binder_chains, self.target_chains,
                                         **dict(self.feedback.get("chemistry") or {}))
        config = runtime_config or {}
        if "seed" in config:
            base_seed = config["seed"]
        else:
            try:
                base_seed = ctx.current_run_state.seed
            except RuntimeError:
                base_seed = None
            if base_seed is None:
                base_seed = 0
        seed = ((self.seed + int(base_seed) + int(config.get("step", 0))) % 2**32
                if proposal_seed is None else proposal_seed)
        excluded_aa = tuple(sorted(set(ctx.mutation_policy.excluded_amino_acids or ())))
        if set(excluded_aa) - AMINO_ACIDS:
            raise ValueError("RFD4 exclude_AA must contain canonical amino acids")
        policy = dict(self.feedback.get("retention") or {})
        target_context = tuple(c for c in self.target_chains if c not in self.excluded_chains)
        for key, group in (("binder_chains", self.binder_chains), ("target_chains", target_context)):
            if key in policy and set(policy[key]) != set(group):
                raise ValueError("RFD4 retention policy cannot override physical chain groups")
            policy[key] = list(group)
        if fixed_plan_path:
            # Controlled static-condition ablation: identities stay fixed, while
            # coordinates always come from the current accepted parent.
            raw = Path(fixed_plan_path).read_bytes()
            record = json.loads(raw)
            plan = _request_from_record(
                {"plan": record["plan"], "chains": [asdict(c) for c in chains],
                 "assembly": self.assembly, "seed": seed}, path,
            ).plan
            universe = {ResidueRef(c.chain, i) for c in chains
                        for i in range(1, c.residue_count + 1)}
            released, fixed = set(plan.released), set(plan.fixed_coordinates)
            if (len(fixed) != len(plan.fixed_coordinates) or released & fixed
                    or released | fixed != universe
                    or plan.excluded_amino_acids != excluded_aa
                    or any(c.atom.chain not in self.target_chains
                           or ResidueRef(c.atom.chain, c.atom.position) not in fixed
                           or c.role not in {"DONOR", "ACCEPTOR", "BOTH"} for c in plan.hbonds)):
                raise ValueError("Fixed RFD4 plan disagrees with current assembly or conditions")
            report = json.loads(plan.feedback_json)
            report["condition_update"] = {
                "mode": "fixed_initial_identities",
                "plan_sha256": hashlib.sha256(raw).hexdigest(),
                "initial_structure_sha256": record["source_sha256"],
                "coordinates": "current accepted parent, not initial coordinates",
            }
            plan = ConditionPlan(plan.released, plan.fixed_coordinates, plan.hbonds,
                                 plan.excluded_amino_acids,
                                 json.dumps(report, sort_keys=True, allow_nan=False))
        else:
            proposal_feedback = self.feedback.get("repair_unsatisfied_attempts", False)
            if reconstruction is not None:
                from .rfd4_reconstruction import plan_reconstruction
                plan = plan_reconstruction(
                    path, chains, feedback, config=dict(reconstruction), policy=policy,
                    excluded_amino_acids=excluded_aa,
                    failed_hbond_attempts=dict(self._failed_hbond_attempts) if proposal_feedback else None,
                )
            else:
                plan = plan_conditions(chains, eligible, budget, feedback=feedback,
                                       sequence_only=self.output_kind == "sequence_only",
                                       policy=policy,
                                       site_scores=site_scores, seed=seed,
                                       excluded_amino_acids=excluded_aa,
                                       **({"failed_hbond_attempts": dict(self._failed_hbond_attempts)}
                                          if proposal_feedback else {}))
            if proposal_feedback:
                report = json.loads(plan.feedback_json)
                report["proposal_feedback"] = {
                    "rule": "deprioritize chemically unsatisfied attempted targets; not round-number rotation",
                    "failed_hbond_attempts": dict(self._failed_hbond_attempts),
                    "prior_outcomes": list(self._hbond_attempt_history),
                    "acceptance": "diagnose all generated proposals, including those later rejected",
                }
                plan = ConditionPlan(plan.released, plan.fixed_coordinates, plan.hbonds,
                                     plan.excluded_amino_acids,
                                     json.dumps(report, sort_keys=True, allow_nan=False),
                                     plan.reconstruction)
        if not plan.released:
            return None
        if (len(set(plan.released)) != len(plan.released)
                or (self.output_kind != "sequence_only" and len(plan.released) > budget)
                or not set(plan.released) <= set(eligible)):
            raise ValueError("RFD4 condition plan exceeds the eligible mutation budget")
        if self.selector_geometry:
            ligands = tuple(ResidueRef(c.chain, 1) for c in chains if c.kind == "ligand")
            plan = replace(plan, sequence_release=plan.released, released=(), fixed_coordinates=ligands,
                           fixed_backbone=backbone, fixed_sidechain=sidechain, conditions=conditions, movable_ligand_atoms=mobile,
                           conformer_ccd=(ctx.nonstandard_residues.custom_ccd or "") if self.ligand_conformer and mobile else None)
        elif self.mode == "inverse_folding":
            fixed = tuple(ResidueRef(c.chain, i) for c in chains for i in range(1, c.residue_count + 1))
            plan = replace(plan, sequence_release=plan.released, released=(), fixed_coordinates=fixed)
        return GenerationRequest(path, self.assembly, chains, plan, seed, self.mode, topology, self.output_kind)

    def _observe_hbond_attempt(self, request, generated):
        """Carry measured failed-goal evidence, not rejected coordinates, forward."""
        if (not self.feedback.get("repair_unsatisfied_attempts", False)
                or not request.plan.hbonds):
            return
        observation = {
            "plan": asdict(request.plan),
            "assembly": getattr(request, "assembly", None),
            "chains": [asdict(c) for c in getattr(request, "chains", ())],
            "seed": getattr(request, "seed", None),
            "structure_digest": generated.structure_digest,
            "structure_path": generated.structure_path,
            "sequences": getattr(generated, "sequences", ()),
        }
        observation = digest(observation)
        prior = self._observed_requests.get(generated.request_digest)
        if prior is not None:
            if prior != observation:
                raise ValueError("Conflicting RFD4 observed request identity")
            return
        from astrolabe.mutators.rfd4_feedback import analyze_interface
        feedback = analyze_interface(generated.structure_path, self.binder_chains, self.target_chains,
                                     **dict(self.feedback.get("chemistry") or {}))
        atoms = {a.atom: a for a in feedback.polar_atoms}
        outcomes = []
        for condition in request.plan.hbonds:
            atom = atoms.get(condition.atom)
            if atom is None or not atom.source_present or atom.role != condition.role:
                raise ValueError("Generated proposal changed the attempted target's chemical identity")
            key = f"{atom.atom.chain}:{atom.atom.position}:{atom.atom.atom}"
            outcomes.append({
                "atom": asdict(atom.atom), "role": atom.role, "key": key,
                "satisfied": atom.satisfied,
                "qualifying_hbond_count": atom.qualifying_hbond_count,
                "sasa": atom.sasa,
                "nearest_binder_heavy_distance": atom.nearest_other_group_heavy_atom_distance,
            })
        # Build the complete observation off-owner. A later result or history
        # construction failure must not publish counters without its receipt.
        failures = self._failed_hbond_attempts.copy()
        for outcome in outcomes:
            if not outcome["satisfied"]:
                failures[outcome["key"]] += 1
            outcome["failed_attempts_after"] = failures[outcome["key"]]
        history = [*self._hbond_attempt_history, {
            "request_digest": generated.request_digest,
            "observation_identity": observation,
            "generated_structure_path": generated.structure_path,
            "generated_structure_sha256": generated.structure_digest, "outcomes": outcomes,
        }]
        observed = {**self._observed_requests, generated.request_digest: observation}
        self._failed_hbond_attempts, self._hbond_attempt_history, self._observed_requests = (
            failures, history, observed)

    def _state_identity(self, binding):
        # Asset digests/environment are supplied by the durable owner; calling
        return {"binding": binding, "assembly": self.assembly,
                "binder": self.binder_chains, "target": self.target_chains,
                **({"output_kind": self.output_kind} if self.output_kind != "structure" else {}),
                "feedback": self.feedback, "selector": self.position_selector,
                **({"ligand_conformer": self.ligand_conformer} if self.ligand_conformer else {}),
                **({"movable_ligand_selector": self.movable_ligand_selector} if self.movable_ligand_selector is not None else {}),
                "fixed_plan": file_reference(self.feedback["fixed_plan_path"])
                if self.feedback.get("fixed_plan_path") else None,
                "backend": {key: str(getattr(self.backend, key, None)) for key in
                            ("python_bin", "source_dir", "model_dir", "max_fixed_atom_rmsd")},
                **({"sequence_release": [asdict(r) for r in sorted(self.sequence_release)]}
                   if self.sequence_release else {}),
                **({"fixed_backbone_selector": self.fixed_backbone_selector,
                    "fixed_sidechain_selector": self.fixed_sidechain_selector,
                    "conditions": self.conditions} if self.selector_geometry else {}),
                **({"bootstrap": self.bootstrap_reference, "structure_source": self.structure_source}
                   if self.bootstrap_reference or self.structure_source else {}),
                "weight": self.mutation_weight, "seed": self.seed,
                "generation": self.backend.generation}

    def snapshot_state(self, *, binding):
        references = {h["generated_structure_path"]: file_reference(h["generated_structure_path"])
                      for h in self._hbond_attempt_history}
        for h in self._hbond_attempt_history:
            if references[h["generated_structure_path"]]["sha256"] != h["generated_structure_sha256"]:
                raise ValueError("RFD4 observed structure changed")
        return ScientificState.create("rfd4-feedback", self._state_identity(binding), {
            "failures": dict(self._failed_hbond_attempts), "history": self._hbond_attempt_history,
            "observed": self._observed_requests, "references": references})

    def export_state(self):
        return self.snapshot_state(binding={}).to_dict()

    def restore_state(self, state, *, binding=None):
        binding = {} if binding is None else binding
        payload = ScientificState.validate(state, "rfd4-feedback", self._state_identity(binding))
        fields(payload, ("failures", "history", "observed", "references"))
        failures, history, observed, references = (payload[k] for k in
                                                  ("failures", "history", "observed", "references"))
        if (not all(isinstance(v, dict) for v in (failures, observed, references))
                or not isinstance(history, list)):
            raise ValueError("Invalid RFD4 feedback state")
        counts, identities, paths = Counter(), {}, set()
        for row in history:
            fields(row, ("request_digest", "observation_identity", "generated_structure_path",
                         "generated_structure_sha256", "outcomes"))
            rid, path = row["request_digest"], row["generated_structure_path"]
            if (not isinstance(rid, str) or not rid or rid in identities
                    or not isinstance(path, str) or path not in references
                    or references[path]["sha256"] != row["generated_structure_sha256"]
                    or observed.get(rid) != row["observation_identity"]):
                raise ValueError("Invalid RFD4 observation/reference binding")
            identities[rid] = row["observation_identity"]
            paths.add(path)
            if not isinstance(row["outcomes"], list):
                raise ValueError("Invalid RFD4 feedback outcomes")
            for outcome in row["outcomes"]:
                atom = outcome["atom"]
                if (outcome["key"] != f"{atom['chain']}:{atom['position']}:{atom['atom']}"
                        or type(outcome["satisfied"]) is not bool):
                    raise ValueError("Invalid RFD4 failure identity")
                if not outcome["satisfied"]:
                    counts[outcome["key"]] += 1
                if natural(outcome["failed_attempts_after"]) != counts[outcome["key"]]:
                    raise ValueError("Invalid RFD4 failure history")
        if dict(counts) != failures or identities != observed or paths != set(references):
            raise ValueError("Incomplete RFD4 feedback state")
        for ref in references.values():
            validate_reference(ref)
        self._failed_hbond_attempts = Counter(failures)
        self._hbond_attempt_history, self._observed_requests = history, observed

    def prepare_native_mutation(self, protomers, evaluation_scores, runtime_config):
        request = self.prepare_generation(protomers, evaluation_scores, runtime_config)
        request_record = None
        if request is not None:
            request_record = json.loads(json.dumps(asdict(request), allow_nan=False))
            request_record.pop("structure_path")
        return {
            "request": request_record,
            **({"structure_path": request.structure_path} if request and (self.bootstrap_reference or self.structure_source) else {}),
            "input_hex": Path(request.structure_path).read_bytes().hex() if request else None,
            "input_suffix": Path(request.structure_path).suffix.lower() if request else None,
            "backend": record_digest(self.backend.execution_settings()),
            "cache_session": self.backend.cache_session,
        }

    def mutate_prepared(self, prepared, protomers, evaluation_scores, runtime_config):
        self._validate_boundary(runtime_config)
        generation = self.generate_prepared(prepared)
        return self.apply_prepared_generation(generation, resolve_runtime_context().design_state.segment_manager)

    def restore_prepared_request(self, prepared, path, *, manifest_path=None, manifest=None):
        request = _request_from_record(prepared["request"], path, expected_mode=self.mode)
        if request.output_kind != self.output_kind:
            raise ValueError("RFD4 frozen output_kind differs from mutator")
        if request.topology != self._covalent_link(resolve_runtime_context(), request.chains):
            raise ValueError("RFD4 frozen topology no longer matches live declaration/USER_CCD")
        if self.sequence_release and not set(request.plan.mutable_sites) <= self.sequence_release:
            raise ValueError("Prepared sequence_release exceeds configured allowlist")
        if request.mode == "inverse_folding" and (manifest_path is not None or manifest is not None):
            if manifest is None:
                manifest = json.loads(Path(manifest_path).read_bytes())
            record = manifest["request"]
            source_digest = hashlib.sha256(bytes.fromhex(prepared["input_hex"])).hexdigest()
            if (any(record[k] != v for k, v in prepared["request"].items())
                    or record.get("cache_session") != prepared.get("cache_session")
                    or record["source_sha256"] != source_digest
                    or record["model_assets"] != manifest_settings(manifest)["model"]
                    or record_digest(manifest_settings(manifest)) != _prepared_backend_digest(prepared)):
                raise ValueError("RFD4 publication does not belong to the frozen inverse_folding request")
        return request

    def restore_sequence_evidence(self, prepared, evidence_digest, cache_hit):
        """Reopen this frozen request's immutable evidence; never redraw on replay."""
        if self.output_kind != "sequence_only":
            raise ValueError("Sequence evidence cannot serve a structure request")
        backend = self.backend
        if not isinstance(evidence_digest, str) or len(evidence_digest) != 64 or any(
                c not in "0123456789abcdef" for c in evidence_digest):
            raise ValueError("Invalid RFD4 sequence evidence digest")
        root = backend.cache_dir / evidence_digest
        source = root / ("source" + prepared["input_suffix"])
        manifest = json.loads((root / "manifest.json").read_bytes())
        request = self.restore_prepared_request(prepared, str(source), manifest=manifest)
        identity = manifest_settings(manifest)
        return request, backend.read_sequence_evidence(request, identity, evidence_digest, cache_hit, prepared.get("cache_session"))

    def generate_prepared(self, prepared):
        if prepared["request"] is None:
            return None
        expected_digest = _prepared_backend_digest(prepared)
        suffix = prepared["input_suffix"]
        with tempfile.TemporaryDirectory(prefix="astrolabe-rfd4-input-") as directory:
            path = Path(directory) / ("accepted" + suffix)
            path.write_bytes(bytes.fromhex(prepared["input_hex"]))
            request = self.restore_prepared_request(prepared, str(path))
            active_protomers = resolve_runtime_context().design_state.protomers
            for chain in request.chains:
                if active_protomers[chain.protomer].sequence != chain.sequence:
                    raise ValueError("RFD4 prepared source sequence no longer matches working state")
            generate_bound = getattr(self.backend, "generate_bound", None)
            if generate_bound is not None:
                generated = generate_bound(request, expected_digest, cache_session=prepared.get("cache_session"))
            else:
                if record_digest(self.backend.execution_settings()) != expected_digest:
                    raise ValueError("RFD4 assets changed after proposal preparation")
                generated = self.backend.generate(request)
        return request, generated

    def apply_prepared_generation(self, generation, manager):
        if generation is None:
            return None
        request, generated = generation
        result, staged = self._decode_generated(request, generated, segments=manager.segments)
        try:
            for segment, sequence, mutations in staged.values():
                segment.clean_up()
                if request.plan.reconstruction is not None:
                    segment.stage_sequence(sequence)
                else:
                    segment.mutations = mutations
            active_protomers = resolve_runtime_context().design_state.protomers
            for chain in request.chains:
                components = [manager.segments[name] for name in active_protomers[chain.protomer].components]
                proposed = "".join(segment.mutated_sequence for segment in components)
                expected = dict(generated.sequences)[chain.chain]
                if request.output_kind == "sequence_only" and chain.kind == "protein":
                    expected = "".join(staged[id(segment)][1] for segment in components)
                if proposed != expected:
                    raise ValueError("RFD4 pending mutations do not reproduce the decoded proposal")
            self._observe_hbond_attempt(request, generated)
        except Exception:
            for segment, _, _ in staged.values():
                segment.clear_mutations()
            raise
        return result

    def _decode_generated(self, request, generated, *, segments=None):
        """Validate the native artifact and map full assignments without staging."""
        if request.output_kind != self.output_kind:
            raise ValueError("RFD4 native evidence does not match the selected output contract")
        design_state = resolve_runtime_context().design_state
        segments = design_state.segments if segments is None else segments
        generated_sequences = dict(generated.sequences)
        if len(generated_sequences) != len(generated.sequences) or set(generated_sequences) != {chain.chain for chain in request.chains}:
            raise ValueError("RFD4 generated chain mapping is incomplete or duplicated")
        if structure_sequences(generated.structure_path, request.chains, topology=request.topology) != generated_sequences:
            raise ValueError("RFD4 generated coordinates and sequences disagree")
        if hashlib.sha256(Path(generated.structure_path).read_bytes()).hexdigest() != generated.structure_digest:
            raise ValueError("RFD4 generated structure digest mismatch")
        if request.plan.reconstruction is not None:
            from .rfd4_reconstruction import read_motif_lineage
            plan = request.plan.reconstruction
            staged = {}
            for chain in request.chains:
                sequence = generated_sequences[chain.chain]
                if chain.chain == plan["chain"]:
                    if (set(sequence) - AMINO_ACIDS
                            or not plan["length_min"] <= len(sequence) <= plan["length_max"]):
                        raise ValueError("Generated binder violates canonical variable-length bounds")
                    proto = design_state.protomers[chain.protomer]
                    if len(proto.components) != 1:
                        raise ValueError("Variable binder topology changed after preparation")
                    segment = segments[proto.components[0]]
                    staged[id(segment)] = (segment, sequence, [])
                elif sequence != chain.sequence:
                    raise ValueError("Variable reconstruction changed a fixed ligand")
            lineage = read_motif_lineage(generated.structure_path)
            if set(lineage.values()) != {m["id"] for m in plan["motifs"]}:
                raise ValueError("Generated motif lineage differs from requested protection")
            return GenerationResult(request.assembly, request.chains, generated, request.topology), staged
        staged = {}
        released = set(request.plan.mutable_sites)
        selected = (_sequence_edit_sites(request, generated_sequences)
                    if request.output_kind == "sequence_only" else None)
        for chain in request.chains:
            sequence = generated_sequences[chain.chain]
            if chain.kind == "ligand":
                if sequence != chain.sequence:
                    raise ValueError("RFD4 changed a fixed ligand CCD identity")
                continue
            if len(sequence) != len(chain.sequence) or set(sequence) - AMINO_ACIDS:
                raise ValueError("RFD4 output must preserve canonical protein lengths")
            proto = design_state.protomers[chain.protomer]
            for component, region in zip(proto.components, proto.components_slices):
                segment = segments[component]
                mutations = []
                proposed = list(sequence[region])
                for position in range(region.start, region.stop):
                    before, after = chain.sequence[position], sequence[position]
                    if before == after:
                        continue
                    site = ResidueRef(chain.chain, position + 1)
                    if site not in released or not proto.mutable_mask[position]:
                        raise ValueError("RFD4 changed a nonreleased or fixed sequence position")
                    if after in request.plan.excluded_amino_acids:
                        raise ValueError("RFD4 generated an excluded amino acid")
                    # Validate even changes outside the selected subset. Never
                    # mutate the native CIF or publish it for a derived sequence.
                    if selected is not None and site not in selected:
                        proposed[position - region.start] = before
                        continue
                    mutations.append((position - region.start, before, after, 0.0, 0.0))
                if id(segment) in staged and staged[id(segment)][2] != mutations:
                    raise ValueError("RFD4 output couples shared sequence variables inconsistently")
                staged[id(segment)] = (segment, "".join(proposed), mutations)
        # The native CIF remains immutable evidence for the sequence and chemistry
        # checks above. Only structure-mode proposals may publish it as coordinates.
        result = (None if request.output_kind == "sequence_only" else
                  GenerationResult(request.assembly, request.chains, generated, request.topology))
        return result, staged

    def mutate(self, protomer, evaluation_scores=None, runtime_config=None):
        # A synchronous proposal already owns the current parent and plan. Only
        # the durable path needs to serialize and later restore a frozen request.
        if self.batch_size > 1:
            sibling = runtime_config.get("sibling_proposal")
            if not sibling:
                raise ValueError("RFD4 batching requires a per-parent beam proposal cycle")
            first = sibling["ordinal"] // self.batch_size * self.batch_size
            stop = min(first + self.batch_size, sibling["count"])
            run_seed = resolve_runtime_context().current_run_state.seed
            requests = []
            for ordinal in range(first, stop):
                # Stable if another parent is serviced between this parent's siblings.
                identity = (run_seed, self.seed, sibling["generation"], sibling["parent_id"],
                            runtime_config["current_mutator_alias"], ordinal)
                seed = int.from_bytes(hashlib.sha256(json.dumps(identity).encode()).digest()[:4], "big")
                child = self.prepare_generation(protomer, evaluation_scores, runtime_config, proposal_seed=seed)
                if child is None:
                    return None
                requests.append(child)
            index = sibling["ordinal"] - first
            generated = self.backend.generate_sibling(requests, index)
            return self.apply_prepared_generation((requests[index], generated),
                                                  resolve_runtime_context().design_state.segment_manager)
        request = self.prepare_generation(protomer, evaluation_scores, runtime_config)
        if request is None:
            return None
        generated = self.backend.generate(request)
        return self.apply_prepared_generation((request, generated), resolve_runtime_context().design_state.segment_manager)

    def shutdown(self):
        self.backend.shutdown()

    def prepare_mutation_input(self, protomer, evaluation_scores, runtime_config):
        return self.prepare_generation(protomer, evaluation_scores, runtime_config)

    def compute_mutation(self, input_feat):
        raise NotImplementedError("RFD4 uses joint generation, not amino-acid probabilities")

    def prepare_mutation_output(self, mutation_output, protomer, evaluation_scores, runtime_config):
        raise NotImplementedError("RFD4 stages exact generated differences in mutate()")
