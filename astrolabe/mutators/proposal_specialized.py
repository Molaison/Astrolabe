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
from astrolabe.mutators.proposal_contract import AliasProposal, AtomicSample
from astrolabe.mutators.surfdesign import SurfDesignMutator
from astrolabe.mutators.surfpro import SurfProMutator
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
    """Read author IDs and parent identities; never replace coordinates/sequence."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        parser = PDBParser(QUIET=True, PERMISSIVE=False)
    elif suffix in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True)
    else:
        raise ValueError(f"{request.mutator.alias!r}: expected a PDB or mmCIF structure")
    models = list(parser.get_structure(assembly, str(path)))
    if len(models) != 1:
        raise ValueError(f"{request.mutator.alias!r}: {assembly!r} must have exactly one coordinate model")
    model = models[0]
    base = request.base
    rows = []
    for index, proto in enumerate(assembly):
        kind = base.protomers[proto].type
        if kind not in types:
            continue
        chain = int_id_to_str_id(index + 1)
        if len(chain) != 1 or not model.has_id(chain):
            raise ValueError(f"{request.mutator.alias!r}: missing one-character author chain {chain!r} for {assembly!r}")
        names = _NAMES_BY_TYPE[kind]
        residues = [(f"{chain}{res.id[1]}{res.id[2].strip()}", names[res.resname.strip()])
                    for res in model[chain] if res.resname.strip() in names]
        if "".join(aa for _, aa in residues) != base.sequences[proto]:
            raise ValueError(
                f"{request.mutator.alias!r}: coordinates for {assembly!r} author chain "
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


def _dynamic(request):
    mutator, base = request.mutator, request.base
    if mutator._feature_helper.enforce_mutation_num:
        raise ValueError(f"{mutator.alias!r} does not support native exact-count sampling")
    entries, exclusions = _prepared_protein(request, mutator._feature_helper)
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
    if not prepared:
        return AliasProposal(mutator.alias, request.budget)

    rows, sampling = defaultdict(list), {}
    for group, output in mutator.compute_grouped_proposals(
        prepared, axes, seed_for=lambda group: _seed(request, *group)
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
        paired_rows = []
        for assembly in group:
            axis = axes[assembly]
            native_ids = tuple(identity_by_assembly[assembly]["residue_ids"])
            native_input = identity_by_assembly[assembly]["input_sequence"]
            by_id = {residue: (chain, proto, position, residue, aa)
                     for chain, proto, position, residue, aa in axis}
            if (len(native_ids) != len(axis) or set(native_ids) != set(by_id)
                    or len(matrix) != len(native_ids)
                    or native_input != "".join(by_id[residue][-1] for residue in native_ids)):
                raise ValueError(f"{mutator.alias!r}: DynamicMPNN native rows do not encode {assembly!r}")
            native_axis = [by_id[residue] for residue in native_ids]
            paired_rows.append([
                base.sites[proto][position] if _eligible(base, proto, position, exclusions) else None
                for _, proto, position, _, _ in native_axis
            ])
            for site, row in _project_rows(base, native_axis, matrix, exclusions).items():
                group_rows[site].append(row)
        if any(len({site for site in linked if site is not None}) > 1
               for linked in zip(*paired_rows, strict=True)):
            raise ValueError(f"{mutator.alias!r}: DynamicMPNN tied different editable sites in one row")
        for site, row in _mean_rows(group_rows).items():
            rows[site].append(row)
        sampling["/".join(group)] = {
            "value_domain": "grouped_sampling_probabilities",
            "native_probability_planes": len(probabilities),
            "sample_count": output.get("native_sample_count"),
            "states": identity_by_assembly,
        }
    return AliasProposal(
        mutator.alias, request.budget, distributions=_mean_rows(rows),
        structures={name: _source(request.scores, name, features["pdb_path"])
                    for name, features in prepared.items()},
        entropy_cutoff=mutator.entropy_cutoff, native_sampling=sampling,
    )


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


def _surface_sample(request, axis, chosen, output):
    mutator, base = request.mutator, request.base
    sequence = output["native_sequence"]
    alphabet = set(get_aa_order(ProtomerTypes.PROTEIN))
    if (not isinstance(sequence, str) or len(sequence) != len(axis)
            or set(sequence) - alphabet):
        raise ValueError(f"{mutator.alias!r}: native surface output has the wrong protein sequence axis")
    proposed = {}
    for (_, proto, position, author_id, parent), residue in zip(axis, sequence, strict=True):
        site = base.sites[proto][position]
        if site not in chosen and residue != parent:
            raise ValueError(f"{mutator.alias!r}: surface decoder changed fixed residue {author_id!r}")
        if site in proposed and proposed[site] != residue:
            return None, "native_sequence_disagrees_across_shared_occurrences"
        proposed[site] = residue
    replace = {}
    for (name, position), residue in proposed.items():
        if (name, position) in chosen and residue != base.before[name, position]:
            parent = base.segments[name].sequence
            replace.setdefault(name, list(parent))[position] = residue
    return AtomicSample(
        segment_sequences={name: "".join(value) for name, value in replace.items()},
    ), None


def _surface(request):
    mutator, base = request.mutator, request.base
    if mutator.enforce_mutation_num:
        raise ValueError(f"{mutator.alias!r} can bound eligible sites but cannot force every site to change")
    if mutator.entropy_cutoff is not None:
        raise ValueError(f"{mutator.alias!r} cannot use a point-entropy filter on an atomic sequence")
    entries, exclusions = _prepared_protein(request, mutator)
    atoms, receipts, structures, sampling = [], [], {}, {}
    for assembly, (native, axis) in sorted(entries.items()):
        if native.get("transmembrane_interface") or native.get("transmembrane_buried"):
            raise ValueError(f"{mutator.alias!r} does not consume membrane labels")
        eligible = defaultdict(list)
        for _, proto, position, _, _ in axis:
            eligible[base.sites[proto][position]].append(_eligible(base, proto, position, exclusions))
        available = sorted(site for site, allowed in eligible.items() if all(allowed))
        if not available:
            continue
        structures[assembly] = _source(request.scores, assembly, native["pdb_path"])
        records = sampling.setdefault(assembly, [])
        for draw in range(request.count):
            seed = _seed(request, assembly, draw)
            chosen = set(random.Random(seed).sample(available, min(request.budget, len(available))))
            # SurfPro/SurfDesign lock the renumbered per-chain ordinals, not author IDs.
            fixed = " ".join(f"{chain}{position + 1}" for chain, proto, position, _, _ in axis
                             if base.sites[proto][position] not in chosen)
            output = mutator.runner.design_sequences(
                pdb_path=native["pdb_path"], fixed_residues=fixed,
                proposal_seed=seed, proposal_input={
                    "sequence": "".join(aa for _, _, _, _, aa in axis),
                    "chain_letters": [chain for chain, _, _, _, _ in axis],
                },
            )
            receipts.append(output["proposal_receipt"])
            sample, reason = _surface_sample(request, axis, chosen, output)
            records.append({
                "request_id": receipts[-1]["request_id"],
                "value_domain": "native_joint_sequence",
                "decode_kind": mutator.proposal_decode_kind,
                "native_probability_rows": "conditional_not_composed",
                "sample_count": 1,
                "atomic_index": len(atoms) if sample is not None else None,
                "native_sequence": output["native_sequence"],
                "selected_sites": [[name, position] for name, position in sorted(chosen)],
                "native_residue_ids": [residue for _, _, _, residue, _ in axis],
                "designed_residue_ids": [residue for _, proto, position, residue, _ in axis
                                         if base.sites[proto][position] in chosen],
                "rejected": reason,
            })
            if sample is not None:
                atoms.append(sample)
    return AliasProposal(mutator.alias, request.budget, requests=tuple(receipts),
                         structures=structures, native_sampling=sampling, atomic_samples=tuple(atoms))


def propose_specialized(request):
    """Return raw rows or realized native samples, never independent edits from a joint sample."""
    mutator = request.mutator
    if request.budget == 0:
        return AliasProposal(mutator.alias, request.budget)
    if isinstance(mutator, DynamicMPNNMutator):
        return _dynamic(request)
    if isinstance(mutator, NAMPNNMutator):
        return _na(request)
    if isinstance(mutator, (SurfDesignMutator, SurfProMutator)):
        return _surface(request)
    raise TypeError(f"Unsupported specialized proposal mutator: {type(mutator).__name__}")
