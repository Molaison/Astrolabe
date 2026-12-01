"""Heavy-atom contacts joined to the PAE of the same residue pair."""

from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1
import numpy as np
from scipy.spatial import cKDTree

from astrolabe.core.chain_resolution import chain_to_protomer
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


def read_atomic_residues(path):
    """Use label chain/residue IDs, including non-polymer partner atoms."""
    path = Path(path)
    names, atoms = {}, defaultdict(list)
    if path.suffix == ".pdb":
        models = list(PDBParser(QUIET=True).get_structure("complex", path))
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
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as handle:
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
    if matrix.shape != (len(keys), len(keys)) or len(keys) != len(set(keys)):
        raise ValueError("PAE shape or residue mapping does not match the complex")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("PAE must contain finite, nonnegative values")
    return matrix, {key: i for i, key in enumerate(keys)}


def _scores_matrix(scores, oligo, path, structure, protomers):
    from astrolabe.evaluators.confidence_sidecar import resolve_af3_confidence_path
    from astrolabe.losses.utils import pae_residue_aggregation

    records = [r for r in scores.evaluation_records or () if r.input.oligomer == oligo]
    if len(records) > 1:
        raise ValueError(f"Multiple predictions for HiPAE complex {oligo!r}")
    path = Path(path)
    if records:
        original = records[0].original_complex_path
        if original is None or Path(original).resolve() != path.resolve():
            raise ValueError("HiPAE requires the original prediction structure for its PAE")
    matrices = (scores.pae or {}).get(oligo, [])
    explicit_order = (getattr(scores, "residue_order", None) or {}).get(oligo)
    if explicit_order is not None:
        if len(matrices) != 1:
            raise ValueError(f"Expected one PAE matrix for HiPAE complex {oligo!r}")
        return validate_matrix(matrices[0], explicit_order)
    raw = resolve_af3_confidence_path(path, oligo_name=oligo) if path.name.endswith("_model.cif") else None
    if raw is not None:
        with raw.open() as handle:
            confidence = json.load(handle)
        residues = confidence["token_res_ids"]
        chains = confidence["token_chain_ids"]
        token_pae = np.asarray(confidence["pae"], dtype=float)
        if (len(residues) != len(chains) or token_pae.shape != (len(chains), len(chains))
                or not np.isfinite(token_pae).all() or np.any(token_pae < 0)):
            raise ValueError(f"Invalid token axes or PAE in {raw}")
        matrix, keys = pae_residue_aggregation(residues, chains, token_pae)
        return validate_matrix(matrix, [(chain, int(number)) for chain, number in keys])
    expected_chains = chain_to_protomer(oligo)
    if list(dict.fromkeys(chain for chain, _ in structure.names)) != list(expected_chains):
        raise ValueError("HiPAE requires a verified structure and PAE chain order")
    keys = []
    evaluated_sequences = {c: seq for c, _, seq in records[0].input.chains} if records else {}
    for chain, proto in expected_chains.items():
        sequence = structure.sequence(chain)
        expected = evaluated_sequences.get(chain)
        if expected is None and proto in protomers:
            expected = protomers[proto].sequence
        if sequence != expected or "X" in sequence:
            raise ValueError(f"HiPAE requires a matching polymer sequence or explicit PAE map for {chain}")
        keys.extend(structure.keys(chain))
    if len(matrices) != 1:
        raise ValueError(f"Expected one PAE matrix for HiPAE complex {oligo!r}")
    return validate_matrix(matrices[0], keys)


def _selected_positions(evaluation_result, protomers, *, binder_chain, partner_chain,
                        contact_cutoff=5.0, pae_cutoff=10.0, oligo=None, region="high", top_k=None):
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
    structure = read_atomic_residues(path)
    binder_keys = structure.keys(binder_chain)
    binder_proto = chains[binder_chain]
    binder = protomers.get(binder_proto)
    start = binder_keys[0][1]
    if (binder is None or len(binder_keys) != binder.length
            or [number for _, number in binder_keys] != list(range(start, start + binder.length))):
        raise ValueError("HiPAE binder positions do not match the mutable protomer")
    matrix, positions = _scores_matrix(evaluation_result, oligo, path, structure, protomers)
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
        scores, context.protomers, binder_chain=binder_chain, partner_chain=partner_chain, **options,
    )
    chain = context.by_chain.get((oligo, binder_chain))
    path = context.structures.get(oligo)
    if (chain is None or chain.protomer != binder_proto or chain.sequence is None
            or path is None or Path(path).resolve() != Path(scores.complex_paths[oligo]).resolve()):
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
