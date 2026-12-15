"""Map the native VDMLigand trajectory to the installed vdm-design library."""
from collections import Counter
from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import uuid

import astrolabe
import numpy as np
import vdm_design
from vdm_design import DesignEngine, DesignRequest
from vdm_design.engine import _LigandPool, _read_parent_model

from astrolabe.config.mutator_config import effective_vdm_ligand_interaction_validation
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.design.proposal_rejection import CANDIDATES_EXHAUSTED, ProposalInfeasible
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.capabilities import PROTEIN_ONLY, MutatorCapabilities
from astrolabe.mutators.proton_pottsmpnn import (
    TOKEN_TO_CANONICAL_AA, _mutable_positions, _segment_site, tokens_for_excluded_aas,
)
from astrolabe.mutators.utils import prepare_exclude_sites
from astrolabe.mutators.vdm import _structure_sequences
from astrolabe.mutators.state_protocol import ScientificState
from astrolabe.mutators.vdm_ligand_assets import asset_directory
from astrolabe.mutators.vdm_native_validation import NativeValidationAdapter
from astrolabe.utils.mmcif_ids import int_id_to_str_id

logger = logging.getLogger(__name__)


_ADAPTER_OWNED_CONFIG_KEYS = frozenset({
    "task_config",
    "binder_chains",
    "target_chains",
    "extra_residue_params",
    "covalent_ccd",
    "molfile_to_params",
})


class VdmLigandMutator(DesignEngine, Mutator):
    """Propose ligand-anchored vdM substitutions within the native stage budget."""

    name = "vdm_ligand"
    requires_exclusive_mutation = True
    capabilities = MutatorCapabilities(supported_types=PROTEIN_ONLY, needs_structure=True)

    infeasible = ProposalInfeasible
    state_type = ScientificState

    def __init__(self, *, position_selector=None, multi_site=True, **options):
        self.position_selector = position_selector
        adapter = None
        requested_validation = effective_vdm_ligand_interaction_validation(
            {"multi_site": multi_site, **options}
        )
        if (
            isinstance(requested_validation, Mapping)
            and str(requested_validation.get("mode") or "").strip().lower() == "external"
            and requested_validation.get("command") is None
        ):
            unknown = set(requested_validation) - {"mode", "command", "env", "config", "timeout_seconds"}
            if unknown:
                raise ValueError(f"Unknown interaction_validation fields: {sorted(unknown)}")
            output_dir = options.get("output_dir")
            if output_dir is None:
                raise ValueError("vdm_ligand external validation requires output_dir")
            adapter = NativeValidationAdapter(Path(output_dir).resolve() / "native-validation")
            merged = dict(adapter.settings)
            if requested_validation.get("env") is not None:
                user_env = requested_validation["env"]
                if not isinstance(user_env, Mapping) or any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in user_env.items()
                ):
                    raise ValueError("Invalid interaction_validation env or config")
                merged_env = {**merged["env"], **dict(user_env)}
                if "PYTHONPATH" in user_env:
                    required_roots = [
                        str(Path(astrolabe.__file__).resolve().parent.parent),
                        str(Path(vdm_design.__file__).resolve().parent.parent),
                    ]
                    base_entries = [
                        entry for entry in str(merged["env"].get("PYTHONPATH") or "").split(os.pathsep) if entry
                    ]
                    user_entries = [entry for entry in user_env["PYTHONPATH"].split(os.pathsep) if entry]
                    merged_env["PYTHONPATH"] = os.pathsep.join(
                        dict.fromkeys([*required_roots, *user_entries, *base_entries])
                    )
                merged["env"] = merged_env
            if requested_validation.get("config") is not None:
                user_config = requested_validation["config"]
                if not isinstance(user_config, Mapping):
                    raise ValueError("Invalid interaction_validation env or config")
                forbidden = sorted(_ADAPTER_OWNED_CONFIG_KEYS.intersection(user_config))
                if forbidden:
                    raise ValueError(
                        "vdm_ligand builtin external validation manages task-derived chemistry "
                        f"config keys and forbids overriding: {forbidden}"
                    )
                merged["config"] = {**merged["config"], **dict(user_config)}
            if requested_validation.get("timeout_seconds") is not None:
                merged["timeout_seconds"] = requested_validation["timeout_seconds"]
            options = {**options, "interaction_validation": merged}
        super().__init__(asset_root=asset_directory(), require_index=bool(os.environ.get("VDM_DESIGN_ASSET_ROOT")),
                         multi_site=multi_site, **options)
        self._native_validation_adapter = adapter

    def prepare_mutation_input(self, protomers, evaluation_scores, runtime_config):
        self.last_mutation_telemetry = {}
        budget = self.n_mutations()
        if budget < 1:
            reason = "vdm_ligand_no_eligible_placements" if self.multi_site else CANDIDATES_EXHAUSTED
            raise ProposalInfeasible(reason, "vdm_ligand has no allocated edits.")
        runtime = runtime_config or {}
        ignored = set(runtime.get("ignored_complexes") or ()) | set(runtime.get("negative_design_complexes") or ())
        names = [name for name in evaluation_scores.names if name not in ignored]
        if len(names) != 1:
            raise ValueError("vdm_ligand requires one active complex.")
        name = names[0]
        context = resolve_runtime_context()
        design_state = context.design_state
        all_protomers = design_state.protomers
        all_segments = design_state.segments
        chains = {int_id_to_str_id(i + 1): p for i, p in enumerate(name)}
        proteins = {chain: p for chain, p in chains.items()
                    if all_protomers[p].type == ProtomerTypes.PROTEIN}
        chemicals = {chain: p for chain, p in chains.items()
                     if all_protomers[p].type == ProtomerTypes.CCD}
        if len(proteins) + len(chemicals) != len(chains):
            raise ValueError("vdm_ligand context chains must be proteins or CCD ligands.")
        receptors = {chain: p for chain, p in proteins.items()
                     if p in protomers and np.any(all_protomers[p].mutable_mask)
                     and self.binder_chain in (None, chain)}
        ligands = {chain: p for chain, p in chemicals.items()
                   if self.ligand_chain in (None, chain)}
        if len(receptors) != 1 or len(ligands) != 1:
            raise ValueError("vdm_ligand requires one selected mutable receptor and one selected CCD ligand; "
                             "set binder_chain and ligand_chain when their identities are ambiguous.")
        receptor_chain, receptor = next(iter(receptors.items()))
        ligand_chain, ligand = next(iter(ligands.items()))
        if any(not all_segments[s].is_fixed for p in chains.values() if p != receptor
               for s in all_protomers[p].components):
            raise ValueError("vdm_ligand requires every non-receptor context chain to be fixed.")
        if any(len(all_protomers[p].components) != 1 for p in chemicals.values()):
            raise ValueError("vdm_ligand requires one CCD residue per chemical context chain.")
        ligand_proto = all_protomers[ligand]
        proto = all_protomers[receptor]
        if receptor not in protomers or proto.ptm_dict or any(len(tied) > 1 for tied in proto.tied_positions):
            raise ValueError("vdm_ligand requires a mutable receptor without PTMs or tied positions.")
        active = evaluation_scores.filter_by_oligomer(names)
        excluded = prepare_exclude_sites(
            self.position_selector, active, protomers,
            runtime_config={**(runtime_config or {}), "proposal_selector_protomers": all_protomers},
            mutator_alias=self.alias, fallback_to_all_mutable_if_selector_empty=False,
        )
        positions = _mutable_positions(proto, excluded.get(receptor, [])).nonzero()[0].tolist()
        fixed_ccds = {chain: str(all_protomers[p].sequence) for chain, p in chemicals.items()}
        by_protomer = {p: chain for chain, p in chains.items()}
        lengths = {p: len(all_protomers[p].sequence) if chain in proteins else 1
                   for chain, p in chains.items()}
        bonds = self._covalent_bonds(context, by_protomer, lengths)
        receptor_ends = {(pos, atom) for bond in bonds for chain, pos, atom in bond
                         if chain == receptor_chain}
        protected = {pos for pos, _ in receptor_ends}
        positions = [pos for pos in positions if pos not in protected]
        parent_id = 0
        if self.multi_site:
            if runtime.get("vdm_ranked_proposal") is not None:
                raise ValueError("vdm_ligand.multi_site requires a live serial trajectory or --proposal-only.")
            decisions = context.components.decisions
            parent_id = decisions.last_accepted if decisions is not None else 0
        occurrences = Counter(id(all_segments[s])
                              for p in all_protomers.values() for s in p.components)
        if any(occurrences[id(all_segments[_segment_site(proto, pos)[0]])] != 1
               for pos in positions):
            raise ValueError("vdm_ligand cannot mutate shared or aliased segments.")
        source = active.complex_paths.get(name)
        if not source:
            raise FileNotFoundError("vdm_ligand active complex has no structure.")
        request = DesignRequest(structure=source, receptor_chain=receptor_chain, ligand_chain=ligand_chain,
                                ligand_ccd=str(ligand_proto.sequence), mutable_sites=positions,
                                other_ccds={c: ccd for c, ccd in fixed_ccds.items() if c != ligand_chain},
                                excluded_aas=tuple(TOKEN_TO_CANONICAL_AA[token] for token in
                                    tokens_for_excluded_aas(context.mutation_policy.excluded_amino_acids)
                                    if token in TOKEN_TO_CANONICAL_AA),
                                covalent_bonds=bonds, seed=runtime.get("vdm_ligand_proposal_seed"),
                                edit_budget=budget, assembly=name, run_id=context.run_id,
                                parent_id=parent_id)
        if self._native_validation_adapter is not None:
            self._native_validation_adapter.prepare(context, chains, bonds, source, name, ligand_chain)
        features = self.prepare(request)
        if features["protein_sequences"] != {c: str(all_protomers[p].sequence) for c, p in proteins.items()}:
            raise ValueError("vdm_ligand structure does not match the current complex protein sequences.")
        features.update(receptor=receptor, chain_protomers=chains,
                        ranked=runtime.get("vdm_ranked_proposal"), draw_binding=runtime.get("parent_draw_binding"),
                        batch_reservations=runtime.get("vdm_ligand_batch_reservations"))
        return features

    @staticmethod
    def _covalent_bonds(context, by_protomer, lengths):
        # Like folding Input, configured endpoints use protomer IDs and
        # one-based sequence indices, not the PDB residue numbering.
        bonds = []
        for bond in context.input_factory.covalent_bonds or ():
            ends = (bond["atom1"], bond["atom2"])
            if not all(end["chain_id"] in by_protomer for end in ends):
                continue
            mapped = []
            for end in ends:
                pos = int(end["resseq"]) - 1
                atom = str(end["atom_name"])
                size = lengths[end["chain_id"]]
                if not 0 <= pos < size or not atom:
                    raise ValueError("vdm_ligand invalid covalent endpoint.")
                mapped.append((by_protomer[end["chain_id"]], pos, atom))
            bonds.append(tuple(mapped))
        return bonds

    def compute_mutation(self, features):
        return self.sample(features, self.n_mutations())

    def _compute_combination(self, features, *, warm_only=False):
        return self.sample(features, self.n_mutations(), warm_only=warm_only)

    def warm_parent_draws(self, protomers, scores, runtime):
        features = self.prepare_mutation_input(protomers, scores, runtime)
        self._compute_combination(features, warm_only=True)

    def _queue_placements(self, features, placements, protomers, *, manager):
        proto = protomers[features["receptor"]]
        if (not 1 <= len(placements) <= self.n_mutations()
                or len({p["position"] for p in placements}) != len(placements)
                or str(proto.sequence) != features["sequence"]
                or any(s.mutations or s.pending_sequence is not None
                       for s in manager.unique_segments.values())):
            raise ValueError("vdm_ligand proposal conflicts with the current sequence, budget or mutation queue.")
        mutations = []
        for placement in placements:
            pos, old, new = placement["position"], placement["from"], placement["to"]
            segment_name, site = _segment_site(proto, pos)
            segment = manager.segments[segment_name]
            if (features["positions"].get(placement["residue_number"]) != pos
                    or not proto.mutable_mask[pos] or segment.is_fixed or segment.sequence[site] != old):
                raise ValueError("vdm_ligand proposal conflicts with the current mask or sequence.")
            mutations.append((segment_name, (site, old, new, 0.0, 0.0)))
        manager.add_mutations(mutations, len(mutations))
        if any(mutation not in (manager.segments[name].mutations or ()) for name, mutation in mutations):
            raise ValueError("vdm_ligand segment manager did not retain the proposed substitutions.")

    def prepare_mutation_output(self, mutation_output, protomers, evaluation_scores, runtime_config, *,
                                mutation_manager=None):
        runtime_ctx = resolve_runtime_context()
        manager = runtime_ctx.design_state.segment_manager if mutation_manager is None else mutation_manager
        if self.multi_site:
            features, pool = mutation_output[:2]
            proposal = self.materialize(mutation_output, Path(runtime_ctx.runtime_resources.out_dir) / "structures" /
                                        "vdm_ligand", int(runtime_ctx.current_run_state.step))
            self._queue_placements(features, proposal.edits, protomers, manager=manager)
            reservations = features.get("batch_reservations")
            (pool.seen if reservations is None else reservations).add(proposal.sequence)
            self.last_mutation_telemetry = proposal.evidence
            logger.info("vdm_ligand proposal %s", json.dumps(self.last_mutation_telemetry, allow_nan=False))
            return {"vdm_ligand": self.last_mutation_telemetry}
        features, placement, rank, reused, geometry_seconds = mutation_output
        self._queue_placements(features, [placement], protomers, manager=manager)
        ranked = features["ranked"]
        self.last_mutation_telemetry = {
            "step": int(runtime_ctx.current_run_state.step), "parent_id": ranked[0] if ranked is not None else None,
            "geometry": "reused" if reused else "built", "geometry_seconds": geometry_seconds,
            "receptor_chain": features["receptor_chain"], "ligand_chain": features["ligand_chain"],
            "ligand_ccd": features["ligand_ccd"], "sequence_rank": rank,
            "source_structure": str(features["structure"]), **placement,
        }
        logger.info("vdm_ligand proposal %s", json.dumps(self.last_mutation_telemetry, allow_nan=False))
        return {"vdm_ligand": self.last_mutation_telemetry}

def propose_ligand_batch(request):
    """Bind the retained Designer graft to the same stack contract as protein pairs."""
    from astrolabe.mutators.proposal_contract import AliasProposal, AtomicSample, PlacedResidue, StructureProposal

    mutator, base = request.mutator, request.base
    runtime = {**request.runtime, "vdm_ligand_proposal_seed": request.seed}
    features = mutator.prepare_mutation_input(base.mutable_protomers, request.scores, runtime)
    native = mutator.compute_mutation(features)
    mutator.prepare_mutation_output(native, base.mutable_protomers, request.scores, runtime)
    telemetry = mutator.last_mutation_telemetry
    manager = resolve_runtime_context().design_state.segment_manager
    edits = {(name, pos): after for name, segment in base.segments.items()
             for pos, _before, after, *_ in segment.mutations or ()}
    if len(edits) > request.budget or base.protected.intersection(edits):
        raise ValueError("vdm_ligand proposed edits outside the resolved stage allocation or mask")
    sequences = base.apply(edits)
    assembly = features["oligomer"]
    path = Path(telemetry["preview_path"])
    chain = features["receptor_chain"]
    receptor = features["receptor"]
    placed = tuple(PlacedResidue(receptor, chain, row["position"], row["residue_number"], "", row["to"])
                   for row in telemetry["placements"])
    observed, _, _ = _structure_sequences(
        path, fixed_ccd_chains=features["fixed_ccd_chains"],
        fixed_ccd_atoms=features["fixed_ccd_atoms"],
        require_matching_chain_ids=True,
    )
    expected = {physical: sequences[features["chain_protomers"][physical]]
                for physical in features["protein_sequences"]}
    if observed != expected:
        raise ValueError("vdm_ligand preview does not encode its proposed full complex sequences")
    request_id = uuid.uuid4().hex
    bound = StructureProposal(mutator.alias, assembly, path,
                              {name: sequences[name] for name in dict.fromkeys(assembly)}, request_id, placed)
    replacements = {name: "".join(edits.get((name, pos), aa) for pos, aa in enumerate(base.segment_sequences[name]))
                    for name, _ in edits}
    manager.clear_mutations()
    receipt = {"request_id": request_id, "backend": "vdm_designer", "device": "cpu",
               "seed": request.seed, "receptor": receptor, **telemetry}
    return AliasProposal(mutator.alias, request.budget, requests=(receipt,), structures={assembly: bound.payload()},
                         atomic_samples=(AtomicSample(replacements, {assembly: bound}),))
