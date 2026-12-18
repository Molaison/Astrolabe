from __future__ import annotations

import itertools
import re

from astrolabe.config.loss_config import parse_region_positions as _parse_region_positions
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.losses.base import loss_registry, resolve_loss_runtime_context


def _parse_included_protomers(
    included_protomers: str,
    *,
    loss_name: str = "sequence_residue_fraction",
    reject_duplicates: bool = False,
) -> list[str]:
    protomer_names = [
        name.strip()
        for name in str(included_protomers).split(",")
        if name.strip()
    ]
    if not protomer_names:
        raise ValueError(
            f"{loss_name} requires at least one included protomer."
        )
    if reject_duplicates and len(set(protomer_names)) != len(protomer_names):
        raise ValueError(f"{loss_name} included_protomers contains duplicates.")
    return protomer_names


def _parse_residue_codes(residues: str) -> set[str]:
    if not isinstance(residues, str):
        raise ValueError("sequence_residue_fraction residues must be a string.")

    normalized = residues.strip().upper()
    if not normalized:
        raise ValueError(
            "sequence_residue_fraction requires at least one residue code."
        )

    if "," not in normalized and not re.search(r"\s", normalized):
        if len(normalized) != 1:
            raise ValueError(
                "sequence_residue_fraction residues must be a single-character code "
                "or a comma/space-separated list of single-character codes."
            )
        tokens = [normalized]
    else:
        tokens = [token for token in re.split(r"[\s,]+", normalized) if token]

    if any(len(token) != 1 or not token.isalpha() for token in tokens):
        raise ValueError(
            f"sequence_residue_fraction received invalid residue codes: {residues!r}"
        )
    return set(tokens)


def _protein_sequence(protomer_name: str, *, loss_name: str, runtime_context=None) -> str:
    protomer = resolve_loss_runtime_context(runtime_context).protomers.get(protomer_name)
    if protomer is None:
        raise ValueError(
            f"{loss_name} unknown protomer: {protomer_name!r}"
        )

    if getattr(protomer, "type", None) is not ProtomerTypes.PROTEIN:
        raise ValueError(
            f"{loss_name} requires a protein protomer, got {protomer_name!r}."
        )

    sequence = getattr(protomer, "mutated_sequence", None)
    if not isinstance(sequence, str) or not sequence.strip():
        raise ValueError(
            f"{loss_name} requires non-empty string mutated_sequence for protomer {protomer_name!r}."
        )

    return sequence.upper()


def _protein_sequence_for_fraction(protomer_name: str) -> str:
    return _protein_sequence(
        protomer_name,
        loss_name="sequence_residue_fraction",
    )


def _parse_directed_edges(edges: str, *, loss_name: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(edges, str):
        raise ValueError(f"{loss_name} edges must be a string.")
    raw = edges.strip()
    if not raw:
        raise ValueError(f"{loss_name} requires at least one directed edge.")

    parsed: list[tuple[str, str]] = []
    for token in re.split(r"[\s,]+", raw):
        if not token:
            continue
        if ">" in token:
            left, right = token.split(">", 1)
        elif ":" in token:
            left, right = token.split(":", 1)
        elif "-" in token:
            left, right = token.split("-", 1)
        else:
            raise ValueError(
                f"{loss_name} received malformed directed edge: {token!r}"
            )
        left = left.strip()
        right = right.strip()
        if not left or not right:
            raise ValueError(
                f"{loss_name} received malformed directed edge: {token!r}"
            )
        parsed.append((left, right))

    if not parsed:
        raise ValueError(f"{loss_name} requires at least one directed edge.")
    return tuple(parsed)


@loss_registry.register(
    required_params=["included_protomers", "residues"],
    optional_params=["positions"],
    result_scope="aggregate",
    unit="fraction",
)
def sequence_residue_fraction(
    eval_result,
    included_protomers: str,
    residues: str,
    positions: str | None = None,
):
    loss_name = "sequence_residue_fraction"
    protomer_names = _parse_included_protomers(included_protomers, loss_name=loss_name)
    residue_codes = _parse_residue_codes(residues)

    protomer_sequences = [
        (protomer_name, _protein_sequence_for_fraction(protomer_name))
        for protomer_name in protomer_names
    ]

    if positions is None:
        total_residues = sum(len(sequence) for _, sequence in protomer_sequences)
        matched_residues = sum(
            residue in residue_codes
            for _, sequence in protomer_sequences
            for residue in sequence
        )
        return matched_residues / total_residues

    shortest_name, shortest_sequence = min(
        protomer_sequences,
        key=lambda item: len(item[1]),
    )
    region_positions = _parse_region_positions(
        positions,
        loss_name=loss_name,
        max_position=len(shortest_sequence),
        protomer_name=shortest_name,
    )

    total_residues = len(region_positions) * len(protomer_sequences)
    matched_residues = sum(
        sequence[pos - 1] in residue_codes
        for _, sequence in protomer_sequences
        for pos in region_positions
    )
    return matched_residues / total_residues


@loss_registry.register(required_params=["included_protomers", "positions"],
                        result_scope="aggregate", unit="fraction")
def sequence_region_identity(
    eval_result,
    included_protomers: str,
    positions: str,
):
    loss_name = "sequence_region_identity"
    protomer_names = _parse_included_protomers(
        included_protomers,
        loss_name=loss_name,
        reject_duplicates=True,
    )
    if len(protomer_names) < 2:
        raise ValueError(f"{loss_name} requires at least two included protomers.")

    sequences = {
        protomer_name: _protein_sequence(protomer_name, loss_name=loss_name)
        for protomer_name in protomer_names
    }

    lengths = {
        protomer_name: len(sequence)
        for protomer_name, sequence in sequences.items()
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{loss_name} requires equal-length protomers: {lengths}")

    sequence_length = next(iter(lengths.values()))
    region_positions = _parse_region_positions(
        positions,
        loss_name=loss_name,
        max_position=sequence_length,
    )

    matches = 0
    total = 0
    for left, right in itertools.combinations(protomer_names, 2):
        left_sequence = sequences[left]
        right_sequence = sequences[right]
        for pos in region_positions:
            matches += left_sequence[pos - 1] == right_sequence[pos - 1]
            total += 1

    return matches / total


@loss_registry.register(required_params=["edges", "m_positions", "n_positions"],
                        result_scope="aggregate", unit="fraction")
def sequence_edge_region_identity(
    eval_result,
    edges: str,
    m_positions: str,
    n_positions: str,
):
    loss_name = "sequence_edge_region_identity"
    directed_edges = _parse_directed_edges(edges, loss_name=loss_name)
    if len(directed_edges) < 2:
        raise ValueError(f"{loss_name} requires at least two directed edges.")
    if len(set(directed_edges)) != len(directed_edges):
        raise ValueError(f"{loss_name} edges contains duplicates.")

    protomer_names = sorted({name for edge in directed_edges for name in edge})
    sequences = {
        protomer_name: _protein_sequence(protomer_name, loss_name=loss_name)
        for protomer_name in protomer_names
    }
    lengths = {
        protomer_name: len(sequence)
        for protomer_name, sequence in sequences.items()
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{loss_name} requires equal-length protomers: {lengths}")

    sequence_length = next(iter(lengths.values()))
    m_region_positions = _parse_region_positions(
        m_positions,
        loss_name=loss_name,
        max_position=sequence_length,
    )
    n_region_positions = _parse_region_positions(
        n_positions,
        loss_name=loss_name,
        max_position=sequence_length,
    )

    edge_barcodes = []
    for src, dst in directed_edges:
        src_sequence = sequences[src]
        dst_sequence = sequences[dst]
        edge_barcodes.append(
            "".join(src_sequence[pos - 1] for pos in m_region_positions)
            + "".join(dst_sequence[pos - 1] for pos in n_region_positions)
        )

    matches = 0
    total = 0
    for left, right in itertools.combinations(edge_barcodes, 2):
        for left_residue, right_residue in zip(left, right, strict=True):
            matches += left_residue == right_residue
            total += 1

    return matches / total


_HYDROPHOBIC = frozenset("AVILMFWY")


def _candidate_sequences(included_protomers, loss_name):
    names = _parse_included_protomers(
        included_protomers, loss_name=loss_name, reject_duplicates=True,
    )
    return [_protein_sequence(name, loss_name=loss_name) for name in names]


@loss_registry.register(required_params=["included_protomers"], optional_params=["ph"],
                        result_scope="aggregate", unit="elementary_charge")
def net_charge(eval_result, included_protomers, ph=7.4):
    """Sum ProtParam charges with separate termini for each selected protein."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    if not 0 <= ph <= 14:
        raise ValueError("net_charge ph must be in [0, 14]")
    return sum(ProteinAnalysis(seq).charge_at_pH(ph)
               for seq in _candidate_sequences(included_protomers, "net_charge"))


@loss_registry.register(required_params=["included_protomers"], result_scope="aggregate", unit="fraction")
def hydrophobic_fraction(eval_result, included_protomers):
    sequences = _candidate_sequences(included_protomers, "hydrophobic_fraction")
    return sum(aa in _HYDROPHOBIC for seq in sequences for aa in seq) / sum(map(len, sequences))


@loss_registry.register(required_params=["included_protomers"], result_scope="aggregate", unit="count")
def max_hydrophobic_patch(eval_result, included_protomers):
    sequences = _candidate_sequences(included_protomers, "max_hydrophobic_patch")
    return max((sum(1 for _ in run) for seq in sequences
                for hydrophobic, run in itertools.groupby(seq, _HYDROPHOBIC.__contains__)
                if hydrophobic), default=0)


@loss_registry.register(required_params=["included_protomers"], result_scope="aggregate", unit="count")
def cys_count(eval_result, included_protomers):
    return sum(seq.count("C") for seq in _candidate_sequences(included_protomers, "cys_count"))


@loss_registry.register(required_params=["included_protomers", "positions"],
                        result_scope="aggregate", unit="fraction")
def conserved_cys_preserved(eval_result, included_protomers, positions):
    """Return 1 only if every specified 1-based reference site is still Cys."""
    sequences = _candidate_sequences(included_protomers, "conserved_cys_preserved")
    sites = _parse_region_positions(positions, loss_name="conserved_cys_preserved",
                                    max_position=min(map(len, sequences)))
    return float(all(seq[site - 1] == "C" for seq in sequences for site in sites))


@loss_registry.register(required_params=["included_protomers", "reference_sequence", "pairs"],
                        result_scope="aggregate", unit="count")
def unpaired_cys_delta(eval_result, included_protomers, reference_sequence, pairs):
    """Compare unpaired counts assuming only intact declared pairs are bonded."""
    from astrolabe.config.loss_config import reference_cys_pairs

    sites = reference_cys_pairs(reference_sequence, pairs)
    baseline = reference_sequence.count("C") - 2 * len(sites)
    delta = 0
    for seq in _candidate_sequences(included_protomers, "unpaired_cys_delta"):
        if len(seq) != len(reference_sequence):
            raise ValueError("unpaired_cys_delta requires reference-length sequences")
        intact = sum(seq[a - 1] == seq[b - 1] == "C" for a, b in sites)
        delta += seq.count("C") - 2 * intact - baseline
    return delta
