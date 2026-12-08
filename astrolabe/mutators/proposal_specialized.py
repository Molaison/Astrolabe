"""Bind specialized native mutators to a single immutable proposal parent."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random

from Bio.PDB import MMCIFParser, PDBParser
import numpy as np

from astrolabe.core.protomer_config_parser import ProtomerTypes, get_aa_order
from astrolabe.mutators.dynamicmpnn import DynamicMPNNMutator
from astrolabe.mutators.na_mpnn import NAMPNNMutator
from astrolabe.mutators.proposal_contract import AliasProposal
from astrolabe.utils.mmcif_ids import int_id_to_str_id


_POLYMERS = {ProtomerTypes.PROTEIN, ProtomerTypes.RNA, ProtomerTypes.DNA}
_PROTEIN_NAMES = dict(zip(
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR MSE".split(),
    "ACDEFGHIKLMNPQRSTVWYM",
))
_NAMES_BY_TYPE = {
    ProtomerTypes.PROTEIN: _PROTEIN_NAMES,
    ProtomerTypes.RNA: dict(zip("ACGU", "ACGU")),
    ProtomerTypes.DNA: dict(zip(("DA", "DC", "DG", "DT"), "ACGT")),
}


def _coordinate_chains(request, assembly, path, types):
    return coordinate_chains(
        assembly, path, types, alias=request.mutator.alias,
        protomers=request.base.protomers, sequences=request.base.sequences,
    )


def coordinate_chains(assembly, path, types, *, alias, protomers, sequences):
    """Read author IDs and parent identities; never replace coordinates/sequence."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        parser = PDBParser(QUIET=True, PERMISSIVE=False)
    elif suffix in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True)
    else:
        raise ValueError(f"{alias!r}: expected a PDB or mmCIF structure")
    models = list(parser.get_structure(assembly, str(path)))
    if len(models) != 1:
        raise ValueError(f"{alias!r}: {assembly!r} must have exactly one coordinate model")
    model = models[0]
    rows = []
    for index, proto in enumerate(assembly):
        kind = protomers[proto].type
        if kind not in types:
            continue
        chain = int_id_to_str_id(index + 1)
        if len(chain) != 1 or not model.has_id(chain):
            raise ValueError(f"{alias!r}: missing one-character author chain {chain!r} for {assembly!r}")
        names = _NAMES_BY_TYPE[kind]
        residues = [(f"{chain}{res.id[1]}{res.id[2].strip()}", names[res.resname.strip()])
                    for res in model[chain] if res.resname.strip() in names]
        if "".join(aa for _, aa in residues) != sequences[proto]:
            raise ValueError(
                f"{alias!r}: coordinates for {assembly!r} author chain "
                f"{chain!r} do not encode the working sequence of {proto!r}"
            )
        rows.extend((chain, proto, position, residue_id, aa)
                    for position, (residue_id, aa) in enumerate(residues))
    return rows


def _prepared_protein(request, helper):
    base, mutator = request.base, request.mutator
    exclusions = {}
    protected = {
        name: [position for position, site in enumerate(base.sites[name]) if site in base.protected]
        for name in base.mutable_protomers
    }
    prepared = helper.prepare_mutation_input(base.mutable_protomers, request.scores, {
        **request.runtime,
        "proposal_site_exclusions": exclusions,
        "proposal_protected_positions": protected,
    })
    entries = {}
    for assembly, features in prepared.items():
        if any(base.protomers[proto].type in _POLYMERS - {ProtomerTypes.PROTEIN} for proto in assembly):
            raise ValueError(f"{mutator.alias!r}: {assembly!r} contains a non-protein polymer")
        if features.get("supplemental_inputs"):
            raise ValueError(f"{mutator.alias!r} cannot fuse supplemental structures into this native proposal")
        if features.get("symmetry_residues"):
            raise ValueError(f"{mutator.alias!r} cannot consume configured native symmetry groups")
        axis = _coordinate_chains(request, assembly, features["pdb_path"], {ProtomerTypes.PROTEIN})
        if axis:
            entries[assembly] = (features, axis)
    return entries, exclusions


def _eligible(base, proto, position, exclusions):
    site = base.sites[proto][position]
    return (site in base.before and site not in base.protected
            and position not in exclusions.get(proto, ()))


def _source(scores, assembly, path):
    return {"source": str(scores.complex_paths[assembly]), "prepared": str(path)}


def _mean_rows(rows):
    return {site: np.mean(values, axis=0) for site, values in rows.items()}


def _project_rows(base, axis, matrix, exclusions):
    """One row per shared site; repeated physical chains do not get extra votes."""
    values = defaultdict(list)
    for (_, proto, position, _, _), row in zip(axis, matrix, strict=True):
        if not _eligible(base, proto, position, exclusions):
            continue
        site = base.sites[proto][position]
        total = row.sum()
        if total > 0:
            values[site].append(row / total)
    return _mean_rows(values)


def _seed(request, *identity):
    return random.Random(f"{request.seed}:{request.draw_index}:{identity!r}").getrandbits(32)


def _dynamic_shared_targets(assemblies, axes, base, exclusions):
    """Find one complete shared canonical chain that covers all editable occurrences."""
    if len(assemblies) != 2:
        raise ValueError("The built-in DynamicMPNN multi-chain backend requires exactly two states")

    def options(assembly):
        chains = defaultdict(list)
        for row in axes[assembly]:
            chains[row[0]].append(row)
        editable_chains = {
            chain for chain, rows in chains.items()
            if any(_eligible(base, proto, position, exclusions) for _, proto, position, _, _ in rows)
        }
        if len(editable_chains) > 1:
            raise ValueError(f"DynamicMPNN {assembly!r} has more than one editable chain")
        return [
            (chain, tuple(base.sites[proto][position] for _, proto, position, _, _ in rows), rows)
            for chain, rows in chains.items() if not editable_chains or chain in editable_chains
        ], bool(editable_chains)

    left, edits_left = options(assemblies[0])
    right, edits_right = options(assemblies[1])
    if not (edits_left or edits_right):
        return None
    aligned_pairs = [
        (a, b) for a in left for b in right if a[1] == b[1]
    ]
    if len(aligned_pairs) != 1:
        raise ValueError("DynamicMPNN needs one unambiguous full shared Segment chain across both states")
    (chain_left, _, rows_left), (chain_right, _, rows_right) = aligned_pairs[0]
    if not any(
        _eligible(base, a[1], a[2], exclusions) and _eligible(base, b[1], b[2], exclusions)
        for a, b in zip(rows_left, rows_right, strict=True)
    ):
        return None
    return {
        name: {"target_chain": chain, "target_residue_ids": [row[3] for row in rows]}
        for name, chain, rows in zip(assemblies, (chain_left, chain_right), (rows_left, rows_right), strict=True)
    }


def _prepare_dynamic(request):
    mutator, base = request.mutator, request.base
    input_owner = mutator.proposal_input_owner
    if input_owner.enforce_mutation_num:
        raise ValueError(f"{mutator.alias!r} does not support native exact-count sampling")
    entries, exclusions = _prepared_protein(request, input_owner)
    prepared, axes = {}, {}
    for assembly, (native, axis) in entries.items():
        if native.get("transmembrane_interface") or native.get("transmembrane_buried"):
            raise ValueError(f"{mutator.alias!r} does not consume membrane labels")
        prepared[assembly] = {
            **native,
            "fixed_residues": " ".join(residue for _, proto, position, residue, _ in axis
                                      if not _eligible(base, proto, position, exclusions)),
        }
        axes[assembly] = axis
    return prepared, axes, exclusions


def _dynamic(request, *, prepared_input=None, seed_for=None, state_outputs=None):
    mutator, base = request.mutator, request.base
    prepared, axes, exclusions = (
        _prepare_dynamic(request) if prepared_input is None else prepared_input
    )
    if not prepared:
        return AliasProposal(mutator.alias, request.budget)

    rows, sampling, receipts = defaultdict(list), {}, []
    targets_seen = {}

    def select_targets(group):
        targets = _dynamic_shared_targets(group, axes, base, exclusions)
        if targets is not None:
            targets_seen[group] = targets
        return targets

    if seed_for is None:
        def seed_for(group):
            return _seed(request, *group)
    for group, output in mutator.compute_grouped_proposals(
        prepared, axes, seed_for=seed_for, targets_for=select_targets,
    ):
        probabilities = output["sampling_probs"]
        alphabet = tuple(output["native_alphabet"])
        target = get_aa_order(ProtomerTypes.PROTEIN)
        if len(alphabet) != len(target) or set(alphabet) != set(target):
            raise ValueError(f"{mutator.alias!r}: DynamicMPNN returned an incompatible alphabet")
        matrix = probabilities.mean(axis=0)[:, [alphabet.index(aa) for aa in target]]
        group_rows = defaultdict(list)
        identity_by_assembly = output["native_axes"]
        if set(identity_by_assembly) != set(group):
            raise ValueError(f"{mutator.alias!r}: DynamicMPNN native state identities do not match the group")
        pairs, eligible_positions = [], []
        targets = targets_seen.get(group)
        for assembly in group:
            axis = axes[assembly]
            native = identity_by_assembly[assembly]
            native_ids = tuple(native["residue_ids"])
            native_input = native["input_sequence"]
            by_id = {residue: (chain, proto, position, residue, aa)
                     for chain, proto, position, residue, aa in axis}
            if len(set(native_ids)) != len(native_ids) or len(matrix) != len(native_ids):
                raise ValueError(f"{mutator.alias!r}: invalid DynamicMPNN native axis length")
            if targets is not None:
                expected_ids = tuple(targets[assembly]["target_residue_ids"])
                if native_ids != expected_ids:
                    raise ValueError(f"{mutator.alias!r}: wrong ordered DynamicMPNN target axis for {assembly!r}")
            elif set(native_ids) != set(by_id):
                raise ValueError(f"{mutator.alias!r}: wrong DynamicMPNN native author IDs for {assembly!r}")
            native_axis = [by_id[residue] for residue in native_ids]
            if native_input != "".join(row[-1] for row in native_axis):
                raise ValueError(f"{mutator.alias!r}: DynamicMPNN native rows do not encode {assembly!r}")
            eligibility = [_eligible(base, proto, position, exclusions)
                           for _, proto, position, _, _ in native_axis]
            pairs.append((assembly, native_axis))
            eligible_positions.append(eligibility)

        if targets is not None:
            selected = [all(pair) for pair in zip(*eligible_positions, strict=True)]
            if output["native_fixed_sites_verified"] != selected.count(False):
                raise ValueError(f"{mutator.alias!r}: DynamicMPNN did not verify the fixed native draws")
            for assembly, axis in pairs:
                expected_designed = [row[3] for row, design in zip(axis, selected, strict=True) if design]
                if identity_by_assembly[assembly]["designed_residue_ids"] != expected_designed:
                    raise ValueError(f"{mutator.alias!r}: DynamicMPNN native fixed-site mask differs from request")
        else:
            paired_sites = []
            for (_, axis), eligibility in zip(pairs, eligible_positions, strict=True):
                paired_sites.append([
                    base.sites[proto][position] if allowed else None
                    for (_, proto, position, _, _), allowed in zip(axis, eligibility, strict=True)
                ])
            if any(len({site for site in linked if site is not None}) > 1
                   for linked in zip(*paired_sites, strict=True)):
                raise ValueError(f"{mutator.alias!r}: DynamicMPNN tied different editable sites in one row")

        for assembly, axis in pairs:
            visible_axis, visible_matrix = axis, matrix
            if targets is not None:
                visible_axis = [row for row, design in zip(axis, selected, strict=True) if design]
                visible_matrix = matrix[selected]
            if state_outputs is not None:
                from astrolabe.mutators.utils import restype_str_to_int

                # Ordinary sampling consumes the physical state layout, then
                # combines occurrences and uses the historical entropy/RNG.
                columns = [alphabet.index(aa) for aa in sorted(target, key=restype_str_to_int.__getitem__)]
                physical = {entry: index for index, entry in enumerate(axes[assembly])}
                rows_by_state = np.zeros((len(probabilities), len(physical), len(columns)),
                                         dtype=probabilities.dtype)
                for native_index, entry in enumerate(axis):
                    if targets is None or selected[native_index]:
                        rows_by_state[:, physical[entry]] = probabilities[:, native_index, columns]
                state_outputs[assembly] = {
                    "sampling_probs": rows_by_state, "feature_dict": prepared[assembly],
                }
            for site, row in _project_rows(base, visible_axis, visible_matrix, exclusions).items():
                group_rows[site].append(row)
        if "proposal_receipt" in output:
            receipts.append(output["proposal_receipt"])
        for site, row in _mean_rows(group_rows).items():
            rows[site].append(row)
        sampling["/".join(group)] = {
            **({"native_fixed_sites_verified": output["native_fixed_sites_verified"]} if targets else {}),
            "value_domain": "grouped_sampling_probabilities",
            "native_probability_planes": len(probabilities),
            "scope": output.get("native_scope", "whole_state_axis"),
            "sample_count": output.get("native_sample_count"),
            "states": identity_by_assembly,
        }
    result = AliasProposal(
        mutator.alias, request.budget, distributions=_mean_rows(rows), requests=tuple(receipts),
        structures={name: _source(request.scores, name, features["pdb_path"])
                    for name, features in prepared.items()},
        entropy_cutoff=mutator.entropy_cutoff, native_sampling=sampling,
    )
    if state_outputs is not None:
        for summary in sampling.values():
            for assembly in summary["states"]:
                state_outputs[assembly]["native_sampling"] = summary
    return result


def prepare_ordinary_dynamic(mutator, scores, runtime):
    """Use the joint model's validated coordinate axes in an ordinary alias."""
    from astrolabe.core.runtime_context import resolve_runtime_context
    from astrolabe.mutators.proposal_batch import _Base
    from astrolabe.mutators.proposal_contract import ProposalRequest

    design_state = resolve_runtime_context().design_state
    base = _Base(design_state.protomers, design_state.segment_manager.sampling_copy())
    request = ProposalRequest(
        mutator, base, scores, runtime, mutator.n_mutations(), 1, 0, None, None,
        int(runtime["step"]), 0,
    )
    return request, _prepare_dynamic(request)


def compute_ordinary_dynamic(prepared):
    request, features = prepared
    state_outputs = {}
    _dynamic(request, prepared_input=features, seed_for=lambda _: random.getrandbits(32),
             state_outputs=state_outputs)
    return state_outputs


def _na(request):
    mutator, base = request.mutator, request.base
    jobs = mutator.prepare_proposal_jobs(
        request, lambda assembly, path, types: _coordinate_chains(request, assembly, path, types)
    )
    rows, structures, sampling = defaultdict(list), {}, {}
    for assembly, job in jobs.items():
        result = mutator.runner.design_sequences(
            structure_path=job["structure_path"],
            job_name=mutator.runner.job_name,
            chains_to_design=job["chains_to_design"],
            fixed_residues=job["fixed_residues"],
            parse_these_chains_only=job["parse_these_chains_only"],
            proposal_seed=_seed(request, assembly) or 1,
        )
        axis = job["axis"]
        probability_bundle = result["probabilities"]
        matrices, ids = mutator.proposal_probability_rows(probability_bundle, axis, base)
        # Keep designed RNA, DNA and protein rows on their separate alphabets.
        state = defaultdict(list)
        for kind, indices, matrix in matrices:
            for site, row in _project_rows(
                base, [axis[index] for index in indices], matrix, job["excluded"]
            ).items():
                if base.site_kind[site] != kind:
                    raise ValueError(f"{mutator.alias!r}: NA-MPNN mapped a row to the wrong polymer")
                state[site].append(row)
        for site, row in _mean_rows(state).items():
            rows[site].append(row)
        structures[assembly] = _source(request.scores, assembly, job["structure_path"])
        sampling[assembly] = {
            "value_domain": "ensemble_mean_specificity_ppm",
            "native_probability_planes": 1,
            "sample_count": len(result["native_fasta_ids"]),
            "native_fasta_ids": result["native_fasta_ids"],
            "native_fasta_path": str(result["fasta_path"]),
            "native_residue_ids": ids,
            "designed_residue_ids": [residue for _, proto, position, residue, _ in axis
                                     if _eligible(base, proto, position, job["excluded"])],
        }
    return AliasProposal(mutator.alias, request.budget, distributions=_mean_rows(rows),
                         structures=structures, native_sampling=sampling)


def propose_specialized(request):
    """Return verified rows from each supported native model."""
    mutator = request.mutator
    if request.budget == 0:
        return AliasProposal(mutator.alias, request.budget)
    if isinstance(mutator, DynamicMPNNMutator):
        return _dynamic(request)
    if isinstance(mutator, NAMPNNMutator):
        return _na(request)
    raise TypeError(f"Unsupported specialized proposal mutator: {type(mutator).__name__}")
