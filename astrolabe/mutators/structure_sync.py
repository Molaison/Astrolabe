"""Thread visible protein substitutions into derived Mutator input coordinates."""
from __future__ import annotations

from pathlib import Path
import tempfile

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.chain_resolution import chain_to_protomer
from astrolabe.evaluators.evidence import DerivedStructure, StructureCoordinate
from astrolabe.selectors.structure import UNMEASURED_BFACTOR_REMARK
from astrolabe.structure_processors.delivery import verify_score_structure_inputs


_CANONICAL = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})


def _chain_edits(structure, assembly, protomers, working_sequences, sequence_binding=None):
    import gemmi

    if len(structure) != 1:
        raise ValueError(f"{assembly}: sequence synchronization requires exactly one coordinate model")
    planned = []
    for chain_id, name in chain_to_protomer(assembly).items():
        proto = protomers[name]
        if proto.type.value not in {"p", "r", "d"}:
            continue
        chains = [chain for chain in structure[0] if chain.name == chain_id]
        if len(chains) != 1:
            raise ValueError(f"{assembly}.{chain_id}: no unique chain for sequence synchronization")
        chain = chains[0]
        residues = [residue.clone() for residue in chain if not residue.is_water()]
        target = working_sequences[name]
        sequence = "".join(gemmi.find_tabulated_residue(residue.name).one_letter_code for residue in residues)
        if sequence == target:
            continue
        if proto.type.value != "p":
            raise ValueError(f"{assembly}.{chain_id}: working-sequence synchronization supports canonical protein substitutions only")
        if len(residues) != len(target):
            raise ValueError(f"{assembly}.{chain_id}: cannot synchronize insertions, deletions or missing residues")
        if (any(residue.name not in _CANONICAL for residue in residues)
                or any(letter not in "ACDEFGHIKLMNPQRSTVWY" for letter in target)
                or proto.ptm_dict):
            raise ValueError(f"{assembly}.{chain_id}: sequence synchronization does not support PTM/noncanonical chemistry")
        changes = tuple(index for index, (before, after) in enumerate(zip(sequence, target, strict=True))
                        if before != after)
        if sequence_binding is None:
            raise ValueError(f"{assembly}.{chain_id}: sequence synchronization requires confirmed upstream edit provenance")
        edits = {edit.site: edit for edit in sequence_binding.edits}
        for index in changes:
            site = sequence_binding.protomer_sites[name][index]
            if site in sequence_binding.protected:
                raise ValueError(f"{assembly}.{chain_id}: sequence synchronization would edit a parent fixed or locked residue")
            edit = edits.get(site)
            if edit is None or (edit.before, edit.after) != (sequence[index], target[index]):
                raise ValueError(f"{assembly}.{chain_id}: coordinate change is not a confirmed upstream edit")
            if not proto.mutable_mask[index] and site not in sequence_binding.sampling_locks:
                raise ValueError(f"{assembly}.{chain_id}: sequence synchronization would edit a fixed or locked residue")
        labels = [(residue.seqid.num, residue.seqid.icode) for residue in residues]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{assembly}.{chain_id}: duplicate residue labels prevent reliable synchronization")
        for index, residue in enumerate(residues):
            names = [atom.name for atom in residue]
            if (len(set(names)) != len(names) or any(atom.has_altloc() for atom in residue)
                    or not {"N", "CA", "C", "O"} <= set(names)):
                raise ValueError(f"{assembly}.{chain_id}: alternate atoms or incomplete backbone prevent synchronization")
            if index and not 0.8 < residues[index - 1]["C"][0].pos.dist(residue["N"][0].pos) < 1.8:
                raise ValueError(f"{assembly}.{chain_id}: broken backbone prevents reliable residue mapping")
        planned.append((chain, residues, target, changes))
    if planned:
        factory = resolve_runtime_context().input_factory
        if structure.connections or structure.conect_map or factory.covalent_bonds or factory.cyclization:
            raise ValueError(f"{assembly}: sequence synchronization does not support covalent/disulfide/cyclic constraints")
        sulfurs = [(chain.name, residue.seqid, atom.pos) for chain in structure[0] for residue in chain
                   if residue.name == "CYS" for atom in residue if atom.name == "SG"]
        for chain, residues, _target, changes in planned:
            for index in changes:
                residue = residues[index]
                if residue.name != "CYS" or "SG" not in residue:
                    continue
                sulfur = residue["SG"][0].pos
                if any((name != chain.name or label != residue.seqid) and sulfur.dist(position) < 2.5
                       for name, label, position in sulfurs):
                    raise ValueError(f"{assembly}.{chain.name}: cannot synchronize a disulfide-linked cysteine")
    return planned


def _thread_chain(chain, residues, target, changes, directory):
    import gemmi
    from astrolabe.posthoc.rosetta_direct_channel import load_pose, mutate_pose_with_plan, plan_chain_mutations_to_sequence

    source = gemmi.Structure()
    model = gemmi.Model("1")
    protein = gemmi.Chain("A")
    for index, residue in enumerate(residues, 1):
        copy = residue.clone()
        copy.seqid = gemmi.SeqId(index, " ")
        protein.add_residue(copy)
    model.add_chain(protein)
    source.add_model(model)
    path = directory / "thread-input.pdb"
    source.write_pdb(str(path))
    try:
        pose = load_pose(path)
    except ImportError as error:
        raise RuntimeError("Working-sequence synchronization requires the existing PyRosetta backend") from error
    if pose.total_residue() != len(residues) or pose.sequence() != "".join(
        gemmi.find_tabulated_residue(residue.name).one_letter_code for residue in residues
    ):
        raise ValueError(f"{chain.name}: PyRosetta changed the source residue mapping")
    plan = plan_chain_mutations_to_sequence(pose, chain_id="A", target_sequence=target)
    mutated = mutate_pose_with_plan(pose, plan, preserve_atom_coords=True)
    if mutated.sequence() != target:
        raise ValueError(f"{chain.name}: PyRosetta did not deliver the requested working sequence")
    for index in changes:
        original = residues[index]
        native = mutated.residue(index + 1)
        if str(native.name3()).strip() not in _CANONICAL:
            raise ValueError(f"{chain.name}: PyRosetta delivered unsupported residue chemistry")
        replacement = original.clone()
        replacement.name = str(native.name3()).strip()
        for atom_index in range(len(replacement) - 1, -1, -1):
            del replacement[atom_index]
        for atom_index in range(1, native.natoms() + 1):
            if native.atom_is_hydrogen(atom_index):
                continue
            name = str(native.atom_name(atom_index)).strip()
            if name == "OXT" and name not in original:
                continue
            if name in original:
                atom = original[name][0].clone()
            else:
                coordinates = native.xyz(atom_index)
                atom = gemmi.Atom()
                atom.name = name
                atom.element = gemmi.Element(str(native.atom_type(atom_index).element()).strip())
                atom.pos = gemmi.Position(coordinates.x, coordinates.y, coordinates.z)
                # File-format placeholder for an unmeasured, modeled atom.
                # Never copy a source atom's confidence onto a new side chain.
                atom.b_iso = 0.0
                atom.occ = 1.0
            replacement.add_atom(atom)
        if "OXT" in original and "OXT" not in replacement:
            replacement.add_atom(original["OXT"][0])
        chain_index = next(position for position, residue in enumerate(chain) if residue.seqid == original.seqid)
        replacement.entity_id = chain[chain_index].entity_id
        del chain[chain_index]
        chain.add_residue(replacement, chain_index)


def _update_entity_sequences(structure, edits):
    """Keep mmCIF polymer metadata consistent without changing author labels."""
    import gemmi

    residue_names = {gemmi.find_tabulated_residue(name).one_letter_code: name for name in _CANONICAL}
    for chain, residues, target, _changes in edits:
        subchains = {residue.subchain for residue in residues}
        entities = [entity for entity in structure.entities if subchains.intersection(entity.subchains)]
        if not entities:
            continue
        if len(entities) != 1 or len(subchains) != 1:
            raise ValueError(f"{chain.name}: ambiguous mmCIF polymer entity for sequence synchronization")
        original = entities[0]
        sequence = list(original.full_sequence)
        if not sequence:
            continue
        for residue, letter in zip(residues, target, strict=True):
            index = residue.label_seq
            if index is None or not 1 <= index <= len(sequence) or sequence[index - 1] != residue.name:
                raise ValueError(f"{chain.name}: mmCIF entity sequence cannot be mapped to coordinate residues")
            sequence[index - 1] = residue_names[letter]
        name = f"{original.name}_sync_{chain.name}"
        if any(entity.name == name for entity in structure.entities):
            raise ValueError(f"{chain.name}: derived mmCIF entity identity already exists")
        entity = gemmi.Entity(name)
        entity.entity_type, entity.polymer_type = original.entity_type, original.polymer_type
        entity.full_sequence = sequence
        entity.subchains = list(subchains)
        original.subchains = [subchain for subchain in original.subchains if subchain not in subchains]
        structure.entities.append(entity)
        for residue in chain:
            if residue.subchain in subchains:
                residue.entity_id = name


def synchronize_working_structure_scores(scores, protomers, assemblies, *, working_sequences,
                                        sequence_binding=None, input_role="primary", runtime=None):
    """Use existing input identities; never predict, relax or relabel confidence.

    Newly modeled atoms have an unmeasured B-factor placeholder of zero. The
    returned geometry view retains original evaluation evidence; neither new
    atoms nor all-atom B-factor means constitute confidence for this sequence.
    """
    verify_score_structure_inputs(scores, input_role=input_role)
    if sequence_binding is not None:
        sequence_binding.validate(protomers, working_sequences)
    if not scores.complex_paths:
        return scores
    import gemmi

    plans = []
    for assembly in assemblies:
        path = (scores.complex_paths or {}).get(assembly)
        if path is None:
            continue
        source = StructureCoordinate.read(path)
        structure = gemmi.read_structure(str(path), merge_chain_parts=True)
        edits = _chain_edits(structure, assembly, protomers, working_sequences, sequence_binding)
        if edits:
            plans.append((assembly, Path(path), source, structure, edits))
    if not plans:
        return scores
    root = (runtime or {}).get("raw_model_results_dir") or resolve_runtime_context().runtime_resources.raw_model_results_dir
    if root is None:
        raise ValueError("Working-sequence synchronization requires the run's raw_model_results_dir")
    root = Path(root) / "sequence_sync"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="input-", dir=root))
    result = scores.clone()
    result.complex_paths = dict(scores.complex_paths or {})
    result.complex_poses = None
    derived = {assembly: list(records) for assembly, records in (scores.derived_structures or {}).items()}
    for assembly, path, source, structure, edits in plans:
        _update_entity_sequences(structure, edits)
        with tempfile.TemporaryDirectory(prefix="thread-", dir=directory) as temporary:
            for chain, residues, target, changes in edits:
                _thread_chain(chain, residues, target, changes, Path(temporary))
        suffix = ".pdb" if path.suffix.lower() in {".pdb", ".ent"} else ".cif"
        output = directory / f"{len(derived)}-{assembly}{suffix}"
        if suffix == ".pdb":
            if not any(UNMEASURED_BFACTOR_REMARK in remark for remark in structure.raw_remarks):
                structure.raw_remarks = [*structure.raw_remarks, f"REMARK 999 {UNMEASURED_BFACTOR_REMARK}"]
            structure.write_pdb(str(output))
        else:
            document = structure.make_mmcif_document()
            document.sole_block().init_loop("_database_PDB_remark.", ["id", "text"]).add_row(
                ["999", gemmi.cif.quote(UNMEASURED_BFACTOR_REMARK)],
            )
            document.write_file(str(output))
        check = gemmi.read_structure(str(output), merge_chain_parts=True)
        if _chain_edits(check, assembly, protomers, working_sequences):
            raise ValueError(f"{assembly}: derived coordinates do not encode the working sequence")
        source.verify(path)
        record = DerivedStructure(
            path, output, "working_sequence_sync", assembly=assembly, input_role=input_role,
            status="success", input_coordinate=source, output_coordinate=StructureCoordinate.read(output),
        )
        derived.setdefault(assembly, []).append(record)
        result.complex_paths[assembly] = output
    result.derived_structures = derived
    verify_score_structure_inputs(result, input_role=input_role)
    return result
