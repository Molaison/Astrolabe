"""Native interface-audit loading helpers consumed by the vdM observer.

This module owns source connection checks and the qualified Cys--ligand
projection. It does not register a second public command or search loop.
"""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path


def _source_numbering(path):
    if Path(path).suffix.lower() in {".cif", ".mmcif"}:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        data = MMCIF2Dict(str(path))
        chains, seen = defaultdict(list), defaultdict(set)
        insertions = data.get("_atom_site.pdbx_PDB_ins_code", ["?"] * len(data["_atom_site.id"]))
        for chain, number, insertion in zip(data["_atom_site.label_asym_id"],
                                             data["_atom_site.auth_seq_id"], insertions, strict=True):
            key = (int(number), "" if insertion in {"?", "."} else insertion)
            if key not in seen[chain]:
                seen[chain].add(key)
                chains[chain].append(key)
        return dict(chains)
    from Bio.PDB import PDBParser

    model = PDBParser(QUIET=True, PERMISSIVE=False).get_structure("source", str(path))[0]
    return {chain.id: [(residue.id[1], residue.id[2].strip()) for residue in chain] for chain in model}


def _source_connections(path, target_chains, *, columns=None):
    """Read declared ligand connections in the physical chain namespace."""
    path = Path(path)
    targets = set(target_chains)
    if path.suffix.lower() in {".cif", ".mmcif"}:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        data = columns if columns is not None else MMCIF2Dict(str(path))
        atom_numbering = {}
        for chain, label, atom, author, insertion in zip(
                data["_atom_site.label_asym_id"], data["_atom_site.label_seq_id"],
                data["_atom_site.label_atom_id"], data["_atom_site.auth_seq_id"],
                data.get("_atom_site.pdbx_PDB_ins_code", ["?"] * len(data["_atom_site.id"])), strict=True):
            atom_numbering.setdefault((chain, label, atom), set()).add((int(author), insertion))
        for i, kind in enumerate(data.get("_struct_conn.conn_type_id", ())):
            if not (kind.startswith("covale") or kind == "disulf"):
                continue
            # analyze_interface uses physical label chains for mmCIF, even
            # when several physical copies share the same author chain ID.
            ends = [data[f"_struct_conn.ptnr{partner}_label_asym_id"][i] for partner in (1, 2)]
            if targets.intersection(ends):
                endpoints = []
                for partner, chain in zip((1, 2), ends):
                    insertion = data.get(f"_struct_conn.pdbx_ptnr{partner}_PDB_ins_code", ["?"] *
                                         len(data["_struct_conn.conn_type_id"]))[i]
                    if insertion not in {"?", ".", ""}:
                        raise NotImplementedError("Qualified covalent audit does not support insertion codes")
                    atom = data[f"_struct_conn.ptnr{partner}_label_atom_id"][i]
                    label = data[f"_struct_conn.ptnr{partner}_label_seq_id"][i]
                    numbers = atom_numbering.get((chain, label, atom), set())
                    if len(numbers) != 1:
                        raise ValueError("Covalent connection has no unique source atom endpoint")
                    author, atom_insertion = next(iter(numbers))
                    if atom_insertion not in {"?", ".", ""}:
                        raise NotImplementedError("Qualified covalent audit does not support insertion codes")
                    endpoints.append((chain, author, atom))
                yield frozenset(endpoints)
    else:
        atoms, connections = {}, []
        for line in path.read_text().splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                atoms[int(line[6:11])] = (line[21:22], int(line[22:26]), line[12:16].strip())
            elif line.startswith("LINK  ") and targets.intersection((line[21:22], line[51:52])):
                if line[26:27].strip() or line[56:57].strip():
                    raise NotImplementedError("Qualified covalent audit does not support insertion codes")
                yield frozenset(((line[21:22], int(line[22:26]), line[12:16].strip()),
                                 (line[51:52], int(line[52:56]), line[42:46].strip())))
            elif line.startswith("CONECT"):
                ids = [int(line[j:j + 5]) for j in range(6, len(line), 5) if line[j:j + 5].strip()]
                connections.extend((ids[0], other) for other in ids[1:])
        for first, second in connections:
            a, b = atoms[first], atoms[second]
            if a[:2] != b[:2] and targets.intersection((a[0], b[0])):
                yield frozenset((a, b))


def _check_source_connections(path, target_chains):
    if next(_source_connections(path, target_chains), None) is not None:
        raise ValueError("interface-audit source declares a covalent ligand connection; "
                         "a qualified covalent Pose consumer is required.")


def _bound_feedback(args, config, options):
    from astrolabe.mutators.rfd4_feedback import analyze_pose_interface
    from astrolabe.utils.qualified_covalent_pose import load_qualified_cys_ligand_pose

    bonds = config.get("covalent_bonds") or ()
    numbering = _source_numbering(args.structure)
    if len(bonds) != 1 or set(config.get("seqs", {})) != set(numbering):
        raise NotImplementedError("Qualified audit requires one covalent bond with one physical chain per task protomer")
    endpoints = []
    for key in ("atom1", "atom2"):
        end = bonds[0][key]
        chain, ordinal = end["chain_id"], int(end["resseq"])
        if chain not in numbering or not 1 <= ordinal <= len(numbering[chain]):
            raise ValueError("Covalent task endpoint is outside the physical chain")
        number, insertion = numbering[chain][ordinal - 1]
        if insertion:
            raise NotImplementedError("Qualified covalent audit does not support insertion codes")
        endpoints.append((chain, number, end["atom_name"]))
    protein = [end for end in endpoints if end[0] in args.binder_chains]
    ligand = [end for end in endpoints if end[0] in args.target_chains]
    if len(protein) != 1 or len(ligand) != 1:
        raise ValueError("Qualified covalent bond must connect one binder protein and one target ligand")
    declared = set(_source_connections(args.structure, args.target_chains))
    if declared and declared != {frozenset(endpoints)}:
        raise ValueError("Source covalent connection differs from the task's sequence-mapped endpoints")
    protein, ligand = protein[0], ligand[0]
    loaded = load_qualified_cys_ligand_pose(
        args.structure, ccd_path=args.covalent_ccd, protein_chain=protein[0],
        protein_residue_number=protein[1], protein_atom=protein[2], ligand_chain=ligand[0],
        ligand_residue_number=ligand[1], ligand_atom=ligand[2],
        output_dir=Path(args.output).with_suffix(".covalent"), molfile_to_params=args.molfile_to_params)
    feedback = analyze_pose_interface(loaded.pose, args.binder_chains, args.target_chains,
                                      qualified_covalent=loaded.qualification, **options)
    polar_atoms = tuple(replace(atom, source_present=(atom.atom.chain, atom.atom.position, atom.atom.atom)
                               in loaded.source_atoms) for atom in feedback.polar_atoms)
    return replace(feedback, polar_atoms=polar_atoms, provenance=feedback.provenance + loaded.provenance)
