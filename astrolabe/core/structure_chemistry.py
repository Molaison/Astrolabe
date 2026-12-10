"""Bind declared topology to imported coordinates without inferring bonds."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path


_CANONICAL_PROTEIN_COMPONENTS = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})


@dataclass(frozen=True)
class DeclaredSourceChain:
    chain_id: str
    kind: str
    sequence: str
    residues: tuple[tuple[int, str, str], ...]


@dataclass(frozen=True)
class DeclaredSourceAtom:
    chain_id: str
    residue_index: int
    atom_name: str
    author_number: int
    insertion_code: str
    component: str
    element: str


@dataclass(frozen=True)
class DeclaredSourceBond:
    first: DeclaredSourceAtom
    second: DeclaredSourceAtom
    required: bool
    order: str | None


@dataclass(frozen=True)
class DeclaredSourceAuthorization:
    producer: str
    assembly: str
    path: Path
    coordinate: object
    chemistry: DeclaredStructureChemistry

    def verify(self, path, folding_input):
        from astrolabe.evaluators.evidence import StructureCoordinate

        if Path(path).resolve() != self.path or StructureCoordinate.read(path) != self.coordinate:
            raise ValueError("Declared source coordinates changed after startup authorization")
        self.chemistry.verify_input(folding_input)
        self.chemistry.verify(path)


@dataclass(frozen=True)
class DeclaredStructureChemistry:
    """The task declares connectivity; the file supplies atoms and coordinates.

    Any coordinate-encoded bonds must agree exactly with the declaration.
    USER_CCD retains the original named atoms, internal bonds and leaving atoms.
    """
    chains: tuple[DeclaredSourceChain, ...]
    bonds: tuple[DeclaredSourceBond, ...]
    user_ccd: str

    def verify(self, path):
        if not self.bonds:
            raise ValueError("Declared topology has no retained covalent declarations")
        specifications = tuple((chain.chain_id, chain.kind, chain.sequence) for chain in self.chains)
        chains, atoms, components, encoded = _read_coordinates(path, specifications, self.user_ccd)
        _validate_encoded_bonds(encoded, self.bonds)
        if chains != self.chains:
            raise ValueError("Declared topology no longer binds the complete physical chains")
        for bond in self.bonds:
            if type(bond.required) is not bool or bond.order not in (None, "single"):
                raise ValueError("Unsupported declared covalent condition")
            for atom in (bond.first, bond.second):
                if atoms.get((atom.chain_id, atom.residue_index, atom.atom_name)) != atom:
                    raise ValueError("Declared covalent endpoint no longer binds its coordinate atom")
        _validate_bonds(self.bonds, components)

    def verify_input(self, folding_input):
        specifications, conditions = _input_specifications(folding_input)
        if (specifications != tuple((chain.chain_id, chain.kind, chain.sequence) for chain in self.chains)
                or folding_input.user_ccd != self.user_ccd):
            raise ValueError("Declared topology input chains or USER_CCD changed")
        actual = tuple((value.first.as_triple(), value.second.as_triple(), required, value.order)
                       for value, required in conditions)
        if actual != self.condition_signature():
            raise ValueError("Declared covalent endpoints, required flag, order or ordering changed")

    def condition_signature(self):
        return tuple(((bond.first.chain_id, bond.first.residue_index, bond.first.atom_name),
                      (bond.second.chain_id, bond.second.residue_index, bond.second.atom_name),
                      bond.required, bond.order) for bond in self.bonds)

    def summary(self):
        return {"topology_origin": "explicit task declaration; not a coordinate-file bond observation",
                "projection": "protein backbone and membrane labels; no model bond graph",
                "chains": [asdict(chain) for chain in self.chains],
                "bonds": [asdict(bond) for bond in self.bonds]}


def _input_specifications(fold):
    from astrolabe.core.evaluation_conditions import CovalentBond
    from astrolabe.core.folding_input import Ligand, ProteinChain
    from astrolabe.evaluators.contract import CoreInputField, populated_input_fields, validate_condition_scope

    if not fold.user_ccd or not fold.conditions:
        raise ValueError("Declared topology requires explicit CovalentBond conditions and USER_CCD")
    allowed = {CoreInputField.PROTEIN, CoreInputField.CCD, CoreInputField.USER_CCD}
    if populated_input_fields(fold) - allowed:
        raise ValueError("Declared topology supports only canonical proteins and single-CCD ligands")
    specifications = []
    for chain in fold.chains:
        if isinstance(chain, ProteinChain) and not chain.ptms:
            specifications.append((chain.id, "protein", chain.sequence))
        elif isinstance(chain, Ligand) and not chain.smiles and len(chain.ccd_ids or ()) == 1:
            specifications.append((chain.id, "ligand", chain.ccd_ids[0]))
        else:
            raise ValueError("Declared topology requires unmodified proteins and named CCD ligands")
    if len({row[0] for row in specifications}) != len(specifications):
        raise ValueError("Declared topology requires unique physical chain IDs")
    conditions = []
    for condition in fold.conditions:
        if not condition.required:
            raise ValueError("Declared source projection currently requires required=True; optional declarations are unsupported")
        if type(condition.value) is not CovalentBond or condition.value.order not in (None, "single"):
            raise ValueError("Only explicit CovalentBond with unspecified or single order is supported")
        validate_condition_scope(fold, condition.value)
        conditions.append((condition.value, condition.required))
    return tuple(specifications), tuple(conditions)


def ccd_components(text):
    """Read declared component atoms, leaving flags and internal bonds without inference."""
    import gemmi

    components = {}
    for block in gemmi.cif.read_string(text):
        component = block.find_value("_chem_comp.id")
        if not component or component in components:
            raise ValueError("USER_CCD must contain unique explicit component IDs")
        atoms = {}
        for name, element, leaving in block.find(["_chem_comp_atom.atom_id", "_chem_comp_atom.type_symbol",
                                                  "_chem_comp_atom.pdbx_leaving_atom_flag"]):
            if name in atoms or leaving not in {"N", "Y"}:
                raise ValueError("USER_CCD requires unique atom IDs and explicit leaving-atom flags")
            atoms[name] = (element.upper(), leaving)
        bonds, seen = [], set()
        for first, second, order in block.find(["_chem_comp_bond.atom_id_1",
                                               "_chem_comp_bond.atom_id_2", "_chem_comp_bond.value_order"]):
            key = frozenset((first, second))
            if first == second or first not in atoms or second not in atoms or key in seen:
                raise ValueError("USER_CCD has invalid or duplicate internal bonds")
            if order not in {"SING", "DOUB", "TRIP", "AROM"}:
                raise ValueError("USER_CCD internal bond order is unsupported")
            seen.add(key)
            bonds.append((first, second, order))
        if not atoms or not bonds:
            raise ValueError("USER_CCD needs explicit atoms and internal bonds")
        components[component] = atoms, tuple(bonds)
    return components


def _read_coordinates(path, specifications, user_ccd):
    import gemmi

    components = ccd_components(user_ccd)
    structure = gemmi.read_structure(str(path), merge_chain_parts=False)
    if len(structure) != 1:
        raise ValueError("Declared topology requires exactly one coordinate model")
    if structure.conect_map:
        raise ValueError("PDB CONECT topology requires a verified bond-order reader; declarations cannot override it")
    model = structure[0]
    expected = {row[0]: row for row in specifications}
    if len(model) != len(expected) or {chain.name for chain in model} != set(expected):
        raise ValueError("Coordinate physical chain set differs from the complete declared input")
    chains, atoms = [], {}
    for chain_id, kind, sequence in specifications:
        matches = [chain for chain in model if chain.name == chain_id]
        if len(matches) != 1:
            raise ValueError(f"No unique physical chain {chain_id!r}")
        residues = list(matches[0])
        labels = tuple((residue.seqid.num, residue.seqid.icode.strip(), residue.name) for residue in residues)
        if (len(set((number, code) for number, code, _ in labels)) != len(labels)
                or any(code for _, code, _ in labels)):
            raise ValueError("Ambiguous or insertion-coded residue mapping is unsupported")
        if kind == "protein":
            observed = "".join(gemmi.find_tabulated_residue(residue.name).one_letter_code for residue in residues)
            if observed != sequence or any(residue.name not in _CANONICAL_PROTEIN_COMPONENTS for residue in residues):
                raise ValueError(f"Complete protein sequence does not bind coordinate chain {chain_id}")
        elif (kind != "ligand" or len(residues) != 1 or residues[0].name != sequence
              or sequence not in components):
            raise ValueError(f"Coordinate ligand {chain_id} does not bind its explicit USER_CCD")
        for position, residue in enumerate(residues, 1):
            names = set()
            for atom in residue:
                if atom.name in names or atom.has_altloc() or atom.occ <= 0 or not all(
                        isfinite(value) for value in (atom.pos.x, atom.pos.y, atom.pos.z)):
                    raise ValueError("Declared topology requires unique occupied finite atoms without alternates")
                names.add(atom.name)
                atoms[chain_id, position, atom.name] = DeclaredSourceAtom(
                    chain_id, position, atom.name, residue.seqid.num, residue.seqid.icode.strip(),
                    residue.name, atom.element.name.upper(),
                )
            if kind == "protein" and not {"N", "CA", "C", "O"} <= names:
                raise ValueError("Declared topology requires a complete canonical backbone")
            if kind == "ligand":
                ccd_atoms, _ = components[sequence]
                heavy = {name for name, (element, _) in ccd_atoms.items() if element not in {"H", "D"}}
                actual_heavy = {atom.name for atom in residue if not atom.element.is_hydrogen}
                if actual_heavy != heavy or names - ccd_atoms.keys():
                    raise ValueError("Coordinate ligand heavy atoms differ from the complete CCD atom set")
                if any(atoms[chain_id, position, name].element != ccd_atoms[name][0] for name in names):
                    raise ValueError("Coordinate ligand elements differ from USER_CCD")
        chains.append(DeclaredSourceChain(chain_id, kind, sequence, labels))
    return tuple(chains), atoms, components, _encoded_bonds(path, structure, atoms)


def _encoded_bonds(path, structure, atoms):
    """Resolve mmCIF connection records through Gemmi's physical atom addresses."""
    import gemmi

    if structure.input_format != gemmi.CoorFormat.Mmcif:
        if structure.connections:
            raise ValueError("Encoded covalent topology is qualified only for explicit mmCIF connections")
        return None
    block = gemmi.cif.read_file(str(path)).sole_block()
    if not structure.connections and not len(block.find_mmcif_category("_struct_conn.")):
        return None
    rows = list(block.find(["_struct_conn.id", "_struct_conn.conn_type_id", "_struct_conn.pdbx_value_order"]))
    if not rows or len(rows) != len(structure.connections):
        raise ValueError("Encoded connections require explicit unique identities, types and bond orders")
    identifiers = set()
    for identifier, kind, order in rows:
        if identifier in identifiers or kind.lower() != "covale" or order.lower() != "sing":
            raise ValueError("Encoded connections require unique IDs and explicit covalent single bonds")
        identifiers.add(identifier)
    for partner in (1, 2):
        symmetry = list(block.find_values(f"_struct_conn.ptnr{partner}_symmetry"))
        if symmetry and (len(symmetry) != len(rows) or any(value not in {".", "?", "1_555"} for value in symmetry)):
            raise ValueError("Encoded connections to symmetry-related atoms are unsupported")
    physical = {(atom.chain_id, atom.author_number, atom.insertion_code, atom.component, atom.atom_name): atom
                for atom in atoms.values()}
    encoded = set()
    for connection in structure.connections:
        if connection.name not in identifiers or connection.type != gemmi.ConnectionType.Covale:
            raise ValueError("Encoded connection identity or type differs from its mmCIF record")
        endpoints = []
        for partner in (connection.partner1, connection.partner2):
            key = (partner.chain_name, partner.res_id.seqid.num, partner.res_id.seqid.icode.strip(),
                   partner.res_id.name, partner.atom_name)
            atom = physical.get(key)
            if atom is None or partner.altloc not in {"\x00", " ", ".", "?"}:
                raise ValueError("Encoded covalent endpoint does not bind a unique physical atom")
            endpoints.append((atom.chain_id, atom.residue_index, atom.atom_name))
        edge = frozenset(endpoints)
        if len(edge) != 2 or edge in encoded:
            raise ValueError("Duplicate or self-referential encoded covalent bonds are unsupported")
        encoded.add(edge)
    return encoded


def _validate_encoded_bonds(encoded, bonds):
    if encoded is None:
        return
    declared = {frozenset((atom.chain_id, atom.residue_index, atom.atom_name)
                         for atom in (bond.first, bond.second)) for bond in bonds}
    if encoded != declared:
        raise ValueError("Coordinate-encoded covalent bonds differ from the declared endpoints")


def _validate_bonds(bonds, components):
    if not bonds:
        raise ValueError("Declared topology requires at least one retained bond")
    seen, occupied = set(), set()
    for bond in bonds:
        ends = (bond.first, bond.second)
        protein = [atom for atom in ends if atom.component == "CYS" and atom.atom_name == "SG" and atom.element == "S"]
        ligand = [atom for atom in ends if atom.component in components]
        if len(protein) != 1 or len(ligand) != 1 or protein[0].chain_id == ligand[0].chain_id:
            raise ValueError("Declared source projection supports only CYS SG to a separate CCD ligand")
        target = ligand[0]
        ccd_atoms, internal = components[target.component]
        leaving = [second if first == target.atom_name else first
                   for first, second, order in internal
                   if target.atom_name in {first, second} and order == "SING"
                   and ccd_atoms[second if first == target.atom_name else first] == ("H", "Y")]
        if target.element != "C" or len(leaving) != 1:
            raise ValueError("Declared ligand endpoint needs one explicit single-bonded leaving hydrogen in USER_CCD")
        incident = [order for first, second, order in internal if target.atom_name in {first, second}]
        if any(order == "AROM" for order in incident) or sum(
                {"SING": 1, "DOUB": 2, "TRIP": 3}[order] for order in incident) != 4:
            raise ValueError("Declared ligand endpoint has no supported complete carbon valence in USER_CCD")
        keys = tuple((atom.chain_id, atom.residue_index, atom.atom_name) for atom in ends)
        if frozenset(keys) in seen or any(key in occupied for key in keys):
            raise ValueError("Duplicate or multiply used covalent endpoints are unsupported")
        seen.add(frozenset(keys))
        occupied.update(keys)


def bind_declared_topology(path, folding_input):
    specifications, conditions = _input_specifications(folding_input)
    chains, atoms, components, encoded = _read_coordinates(path, specifications, folding_input.user_ccd)
    bonds = []
    for condition, required in conditions:
        try:
            first, second = (atoms[endpoint.as_triple()] for endpoint in (condition.first, condition.second))
        except KeyError as error:
            raise ValueError(f"Declared covalent endpoint atom is absent: {error.args[0]}") from error
        bonds.append(DeclaredSourceBond(first, second, required, condition.order))
    _validate_bonds(tuple(bonds), components)
    _validate_encoded_bonds(encoded, bonds)
    for bond in bonds:
        for endpoint in (bond.first, bond.second):
            if endpoint.component == "CYS" and (endpoint.chain_id, endpoint.residue_index, "HG") in atoms:
                raise ValueError("Declared cysteine attachment cannot retain its thiol hydrogen in the coordinates")
            if endpoint.component in components:
                ccd_atoms, internal = components[endpoint.component]
                leaving = {second if first == endpoint.atom_name else first
                           for first, second, _order in internal if endpoint.atom_name in {first, second}
                           and ccd_atoms[second if first == endpoint.atom_name else first][1] == "Y"}
                if any((endpoint.chain_id, endpoint.residue_index, name) in atoms for name in leaving):
                    raise ValueError("Declared ligand attachment cannot retain its leaving atom in the coordinates")
    return DeclaredStructureChemistry(chains, tuple(bonds), folding_input.user_ccd)


def verify_declared_source_consumer(scores, mutator, protomers):
    """A qualified projection must preserve the declaration and every endpoint."""
    from astrolabe.core.chain_resolution import chain_to_protomer
    from astrolabe.core.evaluation_conditions import CovalentBond
    from astrolabe.core.runtime_context import resolve_runtime_context

    bindings = [source for source in scores.artifacts.sources if source.chemistry is not None]
    if not bindings:
        return
    if getattr(mutator, "declared_covalent_projection", None) != "protein_backbone_locked_endpoints":
        raise ValueError("This Mutator has no declared covalent source projection contract")
    runtime_ctx = resolve_runtime_context()
    for source in bindings:
        source.verify()
        from astrolabe.config.startup_validation import declared_source_authorization

        authorized = declared_source_authorization(source.artifact.producer, source.artifact.assembly)
        if (source.artifact.path != authorized.path or source.coordinate != authorized.coordinate
                or source.chemistry != authorized.chemistry):
            raise ValueError("Declared source binding differs from its startup authorization")
        if Path(scores.artifacts.structures.get(source.artifact.assembly, "")) != source.artifact.path:
            raise ValueError("Declared source delivery changed without a new chemical binding")
        chemistry = source.chemistry
        if runtime_ctx.nonstandard_residues.custom_ccd != chemistry.user_ccd:
            raise ValueError("Declared source USER_CCD changed before consumption")
        conditions = runtime_ctx.input_factory.project_conditions(
            source.artifact.assembly, {name: len(proto.sequence) for name, proto in protomers.items()},
        )
        actual = tuple((value.value.first.as_triple(), value.value.second.as_triple(), value.required, value.value.order)
                       for value in conditions if type(value.value) is CovalentBond)
        if len(actual) != len(conditions) or actual != chemistry.condition_signature():
            raise ValueError("Declared covalent conditions changed before consumption")
        mapping = chain_to_protomer(source.artifact.assembly)
        for chain in chemistry.chains:
            if str(protomers[mapping[chain.chain_id]].sequence) != chain.sequence:
                raise ValueError("Declared source no longer binds the complete current candidate sequence")


def declared_endpoint_positions(scores, assembly, chain_id):
    positions = set()
    for source in scores.artifacts.sources:
        if source.artifact.assembly == assembly and source.chemistry is not None:
            for bond in source.chemistry.bonds:
                positions.update(atom.residue_index - 1 for atom in (bond.first, bond.second)
                                 if atom.chain_id == chain_id)
    return positions


def persist_declared_source_scores(scores, directory):
    """Publish imported evidence with the existing Scores codec before consumption."""
    from astrolabe.design.native_scores import restore_scores, snapshot_scores
    from astrolabe.design.store import DataStore

    if not any(source.chemistry is not None for source in scores.artifacts.sources):
        return scores, None
    directory = Path(directory)
    data = DataStore(directory)
    reference = snapshot_scores(scores, data)
    data.persist((reference,))
    # Read the durable closure in a fresh store. Original input paths remain
    # authoritative; restoration never manufactures a prediction/sample identity.
    restored = restore_scores(reference, DataStore(directory), directory / "coordinates", preserve_paths=True)
    for source in restored.artifacts.sources:
        source.verify()
    return restored, {"store": str(directory), "codec": reference.codec,
                      "identity": reference.identity.digest,
                      "declarations": [source.chemistry.summary() for source in restored.artifacts.sources
                                       if source.chemistry is not None]}


def validate_declared_source_config(cfg, evaluators, mutators, stages, *, record=None):
    """Read real literal initial inputs during public startup, without model owners.

    This narrow preflight deliberately rejects unresolved sequence construction;
    it does not substitute a sampled or synthetic sequence for a missing input.
    """
    from astrolabe.core.chain_resolution import chain_to_protomer
    from astrolabe.core.folding_input import Input, InputFactory, Ligand, ProteinChain
    from astrolabe.core.nonstandard_residues import build_nonstandard_aliases_and_user_ccd
    from astrolabe.evaluators.aggregation import evaluator_aliases

    sources = {alias: options for alias, kind, _raw, options in evaluators
               if str(kind).lower() == "generated_structure"}
    if not sources:
        return []
    condition_fields = ("covalent_bonds", "binding_site", "chai_restraints",
                        "protenix_constraint", "dynamic_binding_site_enabled")
    # Cyclization can also describe bonds solely for measurement. Match the
    # input projection's per-bond signal modes: a measurement-only bond does
    # not become a prediction condition or require a covalent source binding.
    from astrolabe.core.cyclization import parse_cyclization

    cyclization = parse_cyclization(cfg.get("cyclization"))
    has_cyclic_signal = cyclization is not None and any(
        (bond.signal_mode or cyclization.signal_mode) != "none"
        for bond in cyclization.bonds
    )
    if not has_cyclic_signal and not any(
        cfg.get(field) for field in (*condition_fields, "nonstandard_residues", "user_ccd")
    ):
        return []
    from astrolabe.config.configuration import selects_proposal_only

    if not selects_proposal_only(cfg):
        raise ValueError("Declared covalent source consumption is qualified only for --proposal-only; prediction/search/recovery remain guarded")
    _aliases, user_ccd = build_nonstandard_aliases_and_user_ccd(cfg.get("nonstandard_residues"))
    direct = cfg.get("user_ccd")
    if direct:
        direct = str(direct)
        if not direct.lstrip().startswith("data_") and "\n" not in direct:
            direct = Path(direct).expanduser().read_text()
        user_ccd = f"{user_ccd.rstrip()}\n{direct.strip()}\n" if user_ccd else direct
    factory = InputFactory()
    factory.reset_from_task(cfg)
    if factory.dynamic_binding_site_enabled:
        raise ValueError("Declared sources do not support dynamic prediction conditions")
    if any(value for value in (cfg.get("homologies") or {}).values()):
        raise ValueError("Declared source preflight does not support prediction MSA/template inputs")
    options_by_mutator = {alias: (kind, options) for alias, kind, options in mutators}
    default = stages.get("default") or {}
    reports = []
    for name, stage in stages.items():
        effective = {**default, **{key: value for key, value in stage.items() if value is not None}}
        selected = evaluator_aliases(effective.get("evaluator"))
        active = [alias for alias in selected if alias in sources]
        if not active:
            continue
        if len(selected) != 1:
            raise ValueError("Declared topology requires exactly one explicit initial source")
        for alias in effective.get("mutators") or ():
            kind, options = options_by_mutator[alias]
            guided = str(kind).lower() == "membranempnn" or (
                str(kind).lower() == "mpnn" and options.get("backend") == "membranempnn")
            ligand_vdm = str(kind).lower() == "vdm_ligand" and options.get("multi_site") is True
            qualified = (guided and options.get("membrane_reference")) or ligand_vdm
            if not qualified or options.get("predocker"):
                raise ValueError(
                    "Declared topology source requires guided MembraneMPNN or multi-site "
                    "VDMLigand with locked endpoints, without a Predocker"
                )
        paths = sources[active[0]].get("initial_structures") or {}
        for assembly in effective.get("oligo") or ():
            chains = []
            lengths = {}
            for chain_id, proto in chain_to_protomer(assembly).items():
                sequence = cfg.seqs[proto]
                kind = str(cfg.types.get(proto, "protein")).lower()
                if not isinstance(sequence, str):
                    raise ValueError("Declared source preflight requires the actual complete literal sequences")
                if kind in {"protein", "prot", "p"}:
                    if not sequence or any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in sequence):
                        raise ValueError("Declared source preflight requires canonical complete protein sequences")
                    chains.append(ProteinChain(id=chain_id, sequence=sequence, ptms=()))
                elif kind in {"c", "ccd"}:
                    # Match the canonical fixed-literal segment syntax before CCD binding.
                    sequence = sequence.removeprefix("+")
                    chains.append(Ligand(id=chain_id, ccd_ids=(sequence,)))
                else:
                    raise ValueError("Declared source preflight supports proteins and single CCDs only")
                lengths[proto] = len(sequence)
            fold = Input(name=assembly, chains=tuple(chains), rng_seeds=(int(cfg.seed),),
                         user_ccd=user_ccd, conditions=factory.project_conditions(assembly, lengths))
            if assembly not in paths:
                raise ValueError(f"Missing explicit initial structure for {assembly}")
            from astrolabe.evaluators.evidence import StructureCoordinate

            path = Path(paths[assembly]).expanduser().resolve(strict=True)
            coordinate = StructureCoordinate.read(path)
            binding = bind_declared_topology(path, fold)
            if StructureCoordinate.read(path) != coordinate:
                raise ValueError("Declared source changed while startup was binding its atoms")
            if record is not None:
                record(DeclaredSourceAuthorization(active[0], assembly, path, coordinate, binding))
            endpoints = ", ".join(f"{bond.first.chain_id}:{bond.first.residue_index}:{bond.first.atom_name}--"
                                  f"{bond.second.chain_id}:{bond.second.residue_index}:{bond.second.atom_name} "
                                  f"required={bond.required} order={bond.order!r}" for bond in binding.bonds)
            reports.append(f"Declared source {name}/{assembly}: complete chains/CCD/atoms bound; {endpoints}; "
                           "declared topology and any coordinate-encoded bonds verified; fixed-backbone projection requires locked endpoints")
    return reports
