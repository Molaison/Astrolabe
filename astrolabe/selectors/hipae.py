"""Heavy-atom contacts joined to the PAE of the same residue pair."""

from collections import defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1
import numpy as np
from scipy.spatial import cKDTree

from astrolabe.core.chain_resolution import chain_to_protomer
from astrolabe.evaluators.evidence import PublishedAF3PAE, PublishedResiduePAE
from astrolabe.selectors.base import PositionSelector


@dataclass
class AtomicResidues:
    names: dict
    atoms: dict

    def keys(self, chain):
        keys = sorted(key for key in self.names if key[0] == chain)
        if not keys:
            raise ValueError(f"Structure is missing chain {chain!r}")
        return keys

    def sequence(self, chain):
        return "".join(seq1(self.names[key]) for key in self.keys(chain))


def read_atomic_residues(path, *, contents=None):
    """Use label chain/residue IDs, including non-polymer partner atoms."""
    path = Path(path)
    if contents is not None:
        if path.suffix == ".gz":
            contents = gzip.decompress(contents)
        handle = StringIO(contents.decode("utf-8"))
    names, atoms = {}, defaultdict(list)
    if path.suffix == ".pdb":
        models = list(PDBParser(QUIET=True).get_structure(
            "complex", path if contents is None else handle,
        ))
        if len(models) != 1:
            raise ValueError(f"Expected one model in {path}")
        for chain in models[0]:
            for residue in chain:
                if residue.id[2].strip():
                    raise ValueError(f"Insertion codes require an explicit residue map in {path}")
                key = (chain.id, residue.id[1])
                if key in names:
                    raise ValueError(f"Ambiguous residue {key} in {path}")
                names[key] = residue.resname
                atoms[key].extend((a.name, a.element, a.coord) for a in residue
                                  if a.element.upper() not in {"H", "D"})
    else:
        if contents is None:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt") as source:
                data = MMCIF2Dict(source)
        else:
            data = MMCIF2Dict(handle)
        columns = data["_atom_site.label_asym_id"]
        n = len(columns)

        def column(name, default):
            return data.get(f"_atom_site.{name}", [default] * n)

        if len(set(column("pdbx_PDB_model_num", "1"))) != 1:
            raise ValueError(f"Expected one model in {path}")
        for chain, label, auth, name, atom, element, x, y, z in zip(
            columns, column("label_seq_id", "."), column("auth_seq_id", "."),
            column("label_comp_id", ""), column("label_atom_id", ""),
            column("type_symbol", ""), column("Cartn_x", ""),
            column("Cartn_y", ""), column("Cartn_z", ""), strict=True,
        ):
            key = (chain, int(auth if label in {".", "?"} else label))
            if names.setdefault(key, name) != name:
                raise ValueError(f"Ambiguous residue {key} in {path}")
            if element.upper() not in {"H", "D"}:
                atoms[key].append((atom, element, (float(x), float(y), float(z))))
    return AtomicResidues(names, atoms)


def contact_pairs(structure, binder, partner, cutoff=5.0):
    """Return unique sequence-position pairs and the number of atom clashes."""
    if binder == partner or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("HiPAE requires distinct chains and a positive contact cutoff")

    def coordinates(chain):
        keys = structure.keys(chain)
        position, xyz = [], []
        for i, key in enumerate(keys):
            for _, _, coord in structure.atoms[key]:
                position.append(i)
                xyz.append(coord)
        if not xyz or not np.isfinite(xyz).all():
            raise ValueError(f"Missing or invalid coordinates for chain {chain!r}")
        return np.asarray(position), cKDTree(xyz)

    binder_positions, binder_tree = coordinates(binder)
    partner_positions, partner_tree = coordinates(partner)
    hits = binder_tree.sparse_distance_matrix(partner_tree, max(float(cutoff), 2.0),
                                              output_type="coo_matrix")
    pairs = {(int(binder_positions[i]), int(partner_positions[j]))
             for i, j, distance in zip(hits.row, hits.col, hits.data)
             if distance <= cutoff}
    return sorted(pairs), int(np.count_nonzero(hits.data < 2.0))


def reciprocal_pae(matrix, positions, binder_keys, partner_keys, pairs):
    try:
        i = [positions[binder_keys[a]] for a, _ in pairs]
        j = [positions[partner_keys[b]] for _, b in pairs]
    except KeyError as error:
        raise ValueError(f"Contact residue {error} is missing from the PAE map") from error
    return np.column_stack((matrix[i, j], matrix[j, i]))


def validate_matrix(matrix, keys):
    matrix = np.asarray(matrix, dtype=float)
    if len(keys) != len(set(keys)):
        raise ValueError("PAE residue axis has duplicate labels")
    if matrix.shape != (len(keys), len(keys)):
        raise ValueError(f"PAE matrix shape {matrix.shape} does not match {len(keys)} residue labels")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("PAE must contain finite, nonnegative values")
    return matrix, {key: i for i, key in enumerate(keys)}


def _af3_residue_pae(publication, structure):
    from astrolabe.losses.utils import pae_residue_aggregation

    native_path = publication.native_coordinates.path
    if publication.coordinates != publication.native_coordinates:
        native = read_atomic_residues(native_path, contents=publication.native_coordinates.verified_bytes())
        # AF3 projects the selected coordinates with local ligand names.
        # The residue identities and heavy-atom geometry still have to agree.
        def geometry(residues):
            return {key: [(element, tuple(point)) for _, element, point in residues.atoms[key]]
                    for key in residues.names}

        if geometry(native) != geometry(structure):
            raise ValueError(f"Coordinates do not match the AF3 native model at {native_path}")
    raw = publication.confidence.path
    confidence = json.loads(publication.confidence.verified_bytes())
    if not isinstance(confidence, dict):
        raise ValueError(f"Invalid AF3 confidence document in {raw}")
    residues = confidence.get("token_res_ids")
    chains = confidence.get("token_chain_ids")
    if (not isinstance(residues, list) or not isinstance(chains, list) or not chains
            or len(residues) != len(chains)
            or any(type(number) is not int for number in residues)
            or any(not isinstance(chain, str) or not chain for chain in chains)):
        raise ValueError(f"Missing or invalid native PAE token axes in {raw}")
    token_pae = np.asarray(confidence.get("pae"), dtype=float)
    if (token_pae.shape != (len(chains), len(chains))
            or not np.isfinite(token_pae).all() or np.any(token_pae < 0)):
        raise ValueError(f"Invalid native PAE matrix in {raw}")
    matrix, keys = pae_residue_aggregation(residues, chains, token_pae)
    return matrix, [(chain, int(number)) for chain, number in keys]


def _prediction_pae(scores, oligo, path, *, context=None):
    where = f"HiPAE complex {oligo!r} at {path}"
    records = [r for r in scores.evaluation_records or () if r.input.oligomer == oligo]
    if not records:
        raise ValueError(f"{where}: missing prediction publication for coordinates and PAE axis")
    if len(records) != 1:
        invocations = ", ".join(str(record.invocation_id) for record in records)
        raise ValueError(f"{where}: ambiguous prediction invocations ({invocations})")
    record = records[0]
    where += f" (invocation {record.invocation_id})"
    order = (getattr(scores, "residue_order", None) or {}).get(oligo)
    publication = getattr(record, "pae_publication", None)
    try:
        if not isinstance(publication, (PublishedResiduePAE, PublishedAF3PAE)):
            raise ValueError("Missing verifiable PAE axis bound to the original prediction coordinates")
        if publication.scope != (record.invocation_id, oligo):
            raise ValueError(f"PAE axis belongs to another prediction {publication.scope!r}")
        path = Path(path)
        source = None
        observed_path = path
        if context is not None:
            observed_path = context.structures.get(oligo)
            if observed_path is None:
                raise ValueError("The selection context has no evaluated coordinates for this complex")
            observed_path = Path(observed_path)
            source = context._coordinate_source(oligo)
        contents = source.contents if source is not None else None
        resolved = source.path if source is not None and contents is not None else observed_path.resolve()
        original = record.original_complex_path
        if (original is None or resolved != publication.coordinates.path
                or (Path(original) != observed_path and Path(original).resolve() != resolved)
                or (path != observed_path and path.resolve() != resolved)):
            raise ValueError("Coordinates differ from those published by this prediction")
        if contents is None:
            contents = publication.coordinates.verified_bytes()
        elif sha256(contents).hexdigest() != publication.coordinates.content_digest:
            raise ValueError("Selection context coordinates differ from those published with this PAE")
        structure = read_atomic_residues(path, contents=contents)
        if isinstance(publication, PublishedResiduePAE):
            if order is None:
                raise ValueError("Missing published residue order for PAE")
            records = scores.confidence.read("pae", oligo, scope="residue_pair").require()
            if len(records) != 1 or records[0].metric.unit != "angstrom":
                raise ValueError("Expected one published PAE matrix in angstrom for the explicit axis")
            observed = records[0].metric.values
            keys = tuple(tuple(key) for key in order)
            if any(len(key) != 2 or not isinstance(key[0], str)
                   or not isinstance(key[1], (int, np.integer)) or isinstance(key[1], bool)
                   for key in keys):
                raise ValueError("Invalid PAE residue labels, expected (chain, residue number)")
            if (keys != publication.residue_order or observed is not publication.source_matrix
                    or not np.array_equal(observed, publication.values, equal_nan=True)):
                raise ValueError("Residue axis or matrix differs from this prediction's PAE publication")
            matrix = publication.values
        else:
            if order is not None:
                raise ValueError("Explicit residue order conflicts with the published AF3 token axes")
            matrix, keys = _af3_residue_pae(publication, structure)
        matrix, positions = validate_matrix(matrix, keys)
        if positions.keys() != structure.names.keys():
            missing = sorted(structure.names.keys() - positions.keys())
            unknown = sorted(positions.keys() - structure.names.keys())
            raise ValueError(f"PAE axis does not cover the coordinates, missing {missing[:5]}, unknown {unknown[:5]}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{where}: {error}") from error
    return structure, matrix, positions


def _selected_positions(evaluation_result, protomers, *, binder_chain, partner_chain,
                        contact_cutoff=5.0, pae_cutoff=10.0, oligo=None, region="high", top_k=None,
                        context=None):
    if evaluation_result is None:
        raise ValueError("HiPAE requires an evaluation result with coordinates and PAE")
    if region not in {"high", "low"}:
        raise ValueError("PAE interface region must be 'high' or 'low'")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer")
    if not np.isfinite(pae_cutoff) or pae_cutoff < 0:
        raise ValueError("HiPAE requires a finite nonnegative PAE cutoff")
    names = list(evaluation_result.names)
    if oligo is None and len(names) == 1:
        oligo = names[0]
    if oligo not in names:
        raise ValueError("Specify the evaluated oligo for HiPAE selection")
    chains = chain_to_protomer(oligo)
    if binder_chain not in chains or partner_chain not in chains:
        raise ValueError("HiPAE binder and partner must be physical chains in the evaluated oligo")
    path = evaluation_result.complex_paths.get(oligo)
    if path is None:
        raise ValueError(f"HiPAE requires evaluated coordinates for {oligo!r}")
    structure, matrix, positions = _prediction_pae(evaluation_result, oligo, path, context=context)
    binder_keys = structure.keys(binder_chain)
    binder_proto = chains[binder_chain]
    binder = protomers.get(binder_proto)
    start = binder_keys[0][1]
    if (binder is None or len(binder_keys) != binder.length
            or [number for _, number in binder_keys] != list(range(start, start + binder.length))):
        raise ValueError("HiPAE binder positions do not match the mutable protomer")
    pairs, _ = contact_pairs(structure, binder_chain, partner_chain, contact_cutoff)
    values = reciprocal_pae(matrix, positions, binder_keys, structure.keys(partner_chain), pairs)

    max_contact_pae = {}
    for (pos, _), value in zip(pairs, values.mean(axis=1), strict=True):
        max_contact_pae[pos] = max(value, max_contact_pae.get(pos, value))
    if top_k is None:
        selected = [pos for pos, value in max_contact_pae.items()
                    if (value > pae_cutoff) == (region == "high")]
    else:
        direction = 1 if region == "low" else -1
        selected = sorted((pos for pos in max_contact_pae if binder.mutable_mask[pos]),
                          key=lambda pos: (direction * max_contact_pae[pos], pos))[:top_k]
    return oligo, binder_proto, selected


def hipae_interface(evaluator, *, binder_chain, partner_chain, **options):
    context = evaluator.context
    scores = context.evaluation_result
    oligo, binder_proto, selected = _selected_positions(
        scores, context.protomers, binder_chain=binder_chain, partner_chain=partner_chain, context=context, **options,
    )
    chain = context.by_chain.get((oligo, binder_chain))
    if chain is None or chain.protomer != binder_proto or chain.sequence is None:
        raise ValueError("HiPAE selection context does not match the evaluated binder coordinates")
    return {chain.site(pos + 1) for pos in selected}


class HiPAEInterfacePositionSelector(PositionSelector):
    def __init__(self, evaluation_result, protomers, *, binder_chain, partner_chain, **options):
        _, binder_proto, selected = _selected_positions(
            evaluation_result, protomers, binder_chain=binder_chain, partner_chain=partner_chain, **options,
        )
        sites = {proto: np.zeros(p.length, dtype=bool) for proto, p in protomers.items()}
        sites[binder_proto][selected] = True
        super().__init__(None, sites=sites)
