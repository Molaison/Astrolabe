"""Lower typed AF3 conditions before conversion to native folding inputs."""

from dataclasses import dataclass, fields, replace

import numpy as np
from alphafold3.constants import residue_names
from alphafold3.structure import mmcif
from astrolabe.core.cyclization import CyclicRelativePatch, serialize_cyclic_relative_patches
from astrolabe.core.evaluation_conditions import AtomRef, CovalentBond, CyclicEncoding, FeatureMask
from astrolabe.core.folding_input import CoreInput, DnaChain, Ligand, ProteinChain, RnaChain
from astrolabe.evaluators.contract import UnsupportedCondition


@dataclass(frozen=True, slots=True, kw_only=True)
class AF3ProjectedInput(CoreInput):
    feature_masks: tuple[FeatureMask, ...] = ()
    projected_bonds: tuple[tuple[tuple[str, int, str], tuple[str, int, str]], ...] = ()

    @classmethod
    def from_fold(cls, fold):
        if isinstance(fold, cls):
            return fold
        return cls(**{field.name: getattr(fold, field.name) for field in fields(CoreInput)})


def project_condition(fold, value):
    chains = {chain.id: chain for chain in fold.chains}
    if len(chains) != len(fold.chains):
        raise ValueError("AF3 input chain IDs must be unique")

    def get_site(site):
        chain = chains.get(site.chain_id)
        if isinstance(chain, Ligand):
            length = len(chain.ccd_ids or ()) if chain.smiles is None else 1
        else:
            length = len(chain.sequence) if chain is not None else 0
        if site.residue_index > length:
            raise UnsupportedCondition(f"no AF3 input position {site.chain_id}:{site.residue_index}")
        return chain

    if isinstance(value, CovalentBond):
        first, second = value.first, value.second
        ends = (get_site(first), get_site(second))
        ligands = [chain for chain in ends if isinstance(chain, Ligand)]
        if not ligands:
            raise UnsupportedCondition("native AF3 removes polymer–polymer bonds, including peptide ring closures")
        if any(chain.smiles is not None for chain in ligands):
            raise UnsupportedCondition("AF3 explicit bond endpoints require CCD ligand atom names, not SMILES")
        if (first.chain_id, first.residue_index) == (second.chain_id, second.residue_index):
            raise UnsupportedCondition("AF3 takes intra-component chemistry from the CCD, not explicit bond pairs")
        if value.order is not None:
            raise UnsupportedCondition("AF3 bondedAtomPairs has no bond-order field")
        pair = (first.as_triple(), second.as_triple())
        existing = tuple(fold.bonded_atom_pairs or ())
        if not any(frozenset(map(tuple, bond)) == frozenset(pair) for bond in existing):
            existing = (*existing, pair)
        projected = AF3ProjectedInput.from_fold(fold)
        return replace(projected, bonded_atom_pairs=existing,
                       projected_bonds=(*projected.projected_bonds, pair))

    if isinstance(value, CyclicEncoding):
        chain_ids = tuple(dict.fromkeys((*tuple(fold.cyclic_chain_ids or ()), *value.chain_ids)))
        for chain_id in value.chain_ids:
            if not isinstance(chains.get(chain_id), (ProteinChain, RnaChain, DnaChain)):
                raise UnsupportedCondition(f"AF3 cyclic encoding requires a known polymer chain: {chain_id!r}")
        patches = list(fold.cyclic_relative_patches or ())
        existing_offsets = {
            (patch.chain_id, offset.residue_i, offset.residue_j): offset.offset
            for patch in patches for offset in patch.offsets
        }
        for patch in value.relative_patches:
            chain = chains.get(patch.chain_id)
            if not isinstance(chain, (ProteinChain, RnaChain, DnaChain)) or not patch.offsets:
                raise UnsupportedCondition(f"AF3 cyclic relative patch needs polymer positions: {patch.chain_id!r}")
            new_offsets = []
            for offset in patch.offsets:
                if not (1 <= offset.residue_i <= len(chain.sequence)
                        and 1 <= offset.residue_j <= len(chain.sequence)):
                    raise UnsupportedCondition(f"AF3 cyclic relative patch is outside chain {chain.id}")
                key = (chain.id, offset.residue_i, offset.residue_j)
                if key in existing_offsets:
                    if existing_offsets[key] != offset.offset:
                        raise UnsupportedCondition(f"conflicting AF3 relative offsets for {key}")
                else:
                    new_offsets.append(offset)
                    existing_offsets[key] = offset.offset
            if new_offsets:
                patches.append(CyclicRelativePatch(patch.chain_id, tuple(new_offsets)))
        return replace(
            fold,
            cyclic_chain_ids=chain_ids,
            cyclic_relative_patches=tuple(patches),
        )

    if isinstance(value, FeatureMask):
        for site in value.sites:
            chain = get_site(site)
            if not isinstance(chain, (ProteinChain, RnaChain)):
                raise UnsupportedCondition(f"AF3 feature masking requires a protein or RNA chain: {site.chain_id!r}")
            if value.msa and isinstance(chain, RnaChain) and chain.paired_msa:
                raise UnsupportedCondition("native AF3 does not consume a separate RNA paired MSA")
        fold = AF3ProjectedInput.from_fold(fold)
        # Apply after native merge and tokenisation to avoid template sharing
        # across identical entities masking the wrong copy of a homomer.
        return replace(fold, feature_masks=(*fold.feature_masks, value))

    raise UnsupportedCondition(f"no AF3 projection for {type(value).__name__}")


def native_chain_order(fold):
    # WholePdbPipeline calls clean_structure, whose with_sorted_chains uses
    # this native mmCIF ordering before TokenFeatures assigns asym IDs.
    return tuple(sorted((chain.id for chain in fold.chains), key=mmcif.str_id_to_int_id))


def cyclic_settings(fold):
    chain_ids = native_chain_order(fold)
    cyclic_ids = set(fold.cyclic_chain_ids or ())
    if not cyclic_ids.issubset(chain_ids):
        raise UnsupportedCondition(f"unknown AF3 cyclic chain(s): {sorted(cyclic_ids.difference(chain_ids))}")
    return (
        tuple(index for index, chain_id in enumerate(chain_ids, start=1) if chain_id in cyclic_ids),
        serialize_cyclic_relative_patches(fold.cyclic_relative_patches, chain_ids=chain_ids),
    )


def validate_legacy_input(state, fold):
    if fold.bonded_atom_pair_meta:
        raise UnsupportedCondition(f"AF3 {state}: legacy bond metadata is not a native input")
    protein_sequences = {chain.sequence for chain in fold.protein_chains}
    for chain in fold.chains:
        if isinstance(chain, DnaChain) and (chain.unpaired_msa or chain.paired_msa):
            raise UnsupportedCondition(f"AF3 {state}: DNA chain {chain.id} cannot consume an MSA")
        if isinstance(chain, RnaChain) and chain.paired_msa:
            raise UnsupportedCondition(f"AF3 {state}: RNA chain {chain.id} cannot consume a paired MSA")
        if isinstance(chain, ProteinChain) and chain.paired_msa and len(protein_sequences) <= 1:
            raise UnsupportedCondition(f"AF3 {state}: paired MSA requires distinct protein sequences")
        if isinstance(chain, (ProteinChain, RnaChain)) and len(chain.sequence) <= 4 and (
            chain.unpaired_msa or getattr(chain, "templates", None) or chain.paired_msa
        ):
            raise UnsupportedCondition(f"AF3 {state}: native AF3 bypasses homology features for short chain {chain.id}")
        if isinstance(chain, Ligand) and chain.smiles is not None and chain.ccd_ids is not None:
            raise UnsupportedCondition(f"AF3 {state}: ligand {chain.id} must choose SMILES or CCD")
    # Core also accepts consumable legacy pairs but applies the same native
    # restrictions and post-featurisation checks, without adding them twice.
    verified = {
        frozenset(pair) for pair in getattr(fold, "projected_bonds", ())
    }
    for first, second in fold.bonded_atom_pairs or ():
        if frozenset((tuple(first), tuple(second))) not in verified:
            fold = project_condition(fold, CovalentBond(AtomRef(*first), AtomRef(*second)))
    if fold.cyclic_chain_ids or fold.cyclic_relative_patches:
        value = CyclicEncoding(tuple(fold.cyclic_chain_ids or ()), tuple(fold.cyclic_relative_patches or ()))
        # Reproject from an empty legacy value to validate all native sites.
        checked = replace(fold, cyclic_chain_ids=None, cyclic_relative_patches=None)
        fold = project_condition(checked, value)
    return fold


def validate_native_projection(example, requested_bonds, cyclic_chain_order):
    """Check the exact atom pairs and cyclic chain ordering after native cleaning."""
    from alphafold3.model.features import ConvertModelOutput

    output = ConvertModelOutput.from_data_dict(example)
    if cyclic_chain_order and tuple(output.empty_output_struc.chains) != cyclic_chain_order:
        raise ValueError("AF3 native featurisation changed the chain order used by cyclic encoding")
    if not requested_bonds:
        return
    retained_pairs = set()
    for bonds in (output.polymer_ligand_bonds, output.ligand_ligand_bonds):
        if bonds is not None:
            for chains, residues, atoms in zip(bonds.chain_id, bonds.res_id, bonds.atom_name, strict=True):
                retained_pairs.add(frozenset(zip(chains, residues, atoms, strict=True)))
    missing = [pair for pair in requested_bonds if frozenset(pair) not in retained_pairs]
    if missing:
        raise ValueError(f"AF3 native featurisation discarded requested covalent bond(s): {missing!r}")


def apply_feature_masks(example, masks):
    from alphafold3.model.features import ConvertModelOutput

    patched = dict(example)
    layout = ConvertModelOutput.from_data_dict(example).token_atoms_layout
    # Native tokenisation gives every atom of the same token the same source
    # chain and residue ID. The first slot supplies provenance even at PTMs.
    chain_ids = layout.chain_id[:, 0]
    residue_ids = layout.res_id[:, 0]
    valid_tokens = np.asarray(example["seq_mask"], dtype=bool)
    msa_cols = np.zeros_like(valid_tokens)
    template_cols = np.zeros_like(valid_tokens)
    for mask in masks:
        for site in mask.sites:
            position = valid_tokens & (chain_ids == site.chain_id) & (residue_ids == site.residue_index)
            if not np.any(position):
                raise ValueError(f"AF3 native featurisation omitted masked site {site.chain_id}:{site.residue_index}")
            if mask.msa:
                msa_cols |= position
            if mask.templates:
                template_cols |= position

    gap = residue_names.POLYMER_TYPES_ORDER_WITH_UNKNOWN_AND_GAP[residue_names.GAP]
    if msa_cols.any():
        names = ("msa", "msa_mask", "deletion_matrix", "profile", "deletion_mean")
        for name in names:
            patched[name] = np.array(example[name], copy=True)
        active_rows = int(example["num_alignments"])
        query = np.asarray(example["aatype"])[msa_cols]
        patched["msa"][0, msa_cols] = query
        patched["msa"][1:active_rows, msa_cols] = gap
        patched["msa_mask"][1:active_rows, msa_cols] = False
        patched["deletion_matrix"][:active_rows, msa_cols] = 0
        patched["profile"][msa_cols] = 0
        patched["profile"][np.flatnonzero(msa_cols), query] = 1
        patched["deletion_mean"][msa_cols] = 0
    if template_cols.any():
        for name, masked in (
            ("template_aatype", gap), ("template_atom_positions", 0), ("template_atom_mask", False),
        ):
            patched[name] = np.array(example[name], copy=True)
            patched[name][:, template_cols] = masked
    return patched
