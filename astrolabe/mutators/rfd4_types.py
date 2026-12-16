from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class ResidueRef:
    """A physical chain and its one-based residue ordinal, not author numbering."""

    chain: str
    position: int


@dataclass(frozen=True, order=True)
class AtomRef:
    chain: str
    position: int
    atom: str


@dataclass(frozen=True)
class CovalentLink:
    """One required single thioether; the custom CCD is frozen with the parent."""
    protein: AtomRef
    ligand: AtomRef
    user_ccd: str

    @classmethod
    def from_record(cls, record):
        if record is None:
            return None
        return cls(AtomRef(**record["protein"]), AtomRef(**record["ligand"]), record["user_ccd"])

    def validate(self, chains):
        specs = {chain.chain: chain for chain in chains}
        p, l = self.protein, self.ligand
        protein, ligand = specs.get(p.chain), specs.get(l.chain)
        if (not protein or protein.kind != "protein" or type(p.position) is not int
                or not 1 <= p.position <= len(protein.sequence)
                or protein.sequence[p.position - 1] != "C" or p.atom != "SG"
                or sum(chain.kind == "ligand" for chain in chains) != 1
                or not ligand or ligand.kind != "ligand" or ligand.sequence != "ZBV"
                or l.position != 1 or l.atom != "CAB" or not self.user_ccd):
            raise ValueError("RFD4 covalent inverse folding requires a declared Cys SG–ZBV CAB single bond and USER_CCD")

    def verify_conn(self, columns, *, strict_covalent_cif: bool = False):
        """Verify the *recorded* CIF edge, not a distance, inferred bond or task intent."""
        conn_types = [str(v) for v in columns.get("conn_type_id", ())]
        orders = [str(v).lower() for v in columns.get("pdbx_value_order", ())]
        allowed_orders = {"sing"} if strict_covalent_cif else {"sing", "?", "."}
        if conn_types != ["covale"] or len(orders) != 1 or orders[0] not in allowed_orders:
            message = ("RFD4 requires exactly one explicit covale/sing struct_conn" if strict_covalent_cif
                       else "RFD4 requires exactly one explicit covale single/unspecified struct_conn")
            raise ValueError(message)
        observed = set()
        for i in (1, 2):
            prefix = f"ptnr{i}_label_"
            values = []
            for k in ("asym_id", "seq_id", "comp_id", "atom_id"):
                col = list(columns.get(prefix + k, ()))
                if len(col) != 1:
                    raise ValueError(f"RFD4 struct_conn is missing required column {prefix + k}")
                values.append(str(col[0]))
            asym, seq_id, comp, atom = values
            if (not strict_covalent_cif
                    and (asym, comp, atom) == (self.ligand.chain, "ZBV", self.ligand.atom)
                    and seq_id in {".", "?"}):
                auth_seq = list(columns.get(f"ptnr{i}_auth_seq_id", ()))
                if len(auth_seq) != 1 or str(auth_seq[0]) in {".", "?"}:
                    raise ValueError("RFD4 non-polymer covalent endpoint requires auth_seq_id when label_seq_id is absent")
                seq_id = str(auth_seq[0])
            observed.add((asym, seq_id, comp, atom))
            for key, allowed in ((f"ptnr{i}_symmetry", {"1_555", ".", "?"}),
                                 (f"ptnr{i}_transformation_id", {"1", ".", "?"}),
                                 (f"pdbx_ptnr{i}_PDB_ins_code", {".", "?"}),
                                 (f"pdbx_ptnr{i}_label_alt_id", {".", "?"})):
                if key in columns:
                    col = list(columns[key])
                    if len(col) != 1 or str(col[0]) not in allowed:
                        raise ValueError("RFD4 cannot bind symmetry, transformation, insertion-code or alternate covalent endpoints")
        expected = {(r.chain, str(r.position), name, r.atom)
                    for r, name in ((self.protein, "CYS"), (self.ligand, "ZBV"))}
        if observed != expected:
            raise ValueError(f"RFD4 recorded covalent endpoints {observed} differ from {expected}")


@dataclass(frozen=True)
class ChainSpec:
    chain: str
    protomer: str
    sequence: str
    kind: str = "protein"

    @property
    def residue_count(self):
        return len(self.sequence) if self.kind == "protein" else 1


@dataclass(frozen=True)
class HBondCondition:
    atom: AtomRef
    role: str


@dataclass(frozen=True)
class NativeCondition:
    name: str
    value: bool | int | float | str
    residues: tuple[ResidueRef, ...]
    atoms: tuple[AtomRef, ...]

    @classmethod
    def from_record(cls, record):
        return cls(record["name"], record["value"],
                   tuple(ResidueRef(**r) for r in record["residues"]),
                   tuple(AtomRef(**a) for a in record["atoms"]))


@dataclass(frozen=True)
class ConditionPlan:
    released: tuple[ResidueRef, ...]
    fixed_coordinates: tuple[ResidueRef, ...]
    hbonds: tuple[HBondCondition, ...] = ()
    excluded_amino_acids: tuple[str, ...] = ()
    feedback_json: str = "{}"
    reconstruction: dict | None = None
    # Partial/inpaint couple coordinate and sequence release. In inverse
    # folding no coordinate sites are released; sequence has its own mask.
    sequence_release: tuple[ResidueRef, ...] | None = None

    # None identifies historical coupled-coordinate plans during replay.
    fixed_backbone: tuple[ResidueRef, ...] | None = None
    fixed_sidechain: tuple[ResidueRef, ...] = ()
    conditions: tuple[NativeCondition, ...] = ()
    movable_ligand_atoms: tuple[AtomRef, ...] = ()
    # None disables conditioning. An empty CCD document uses the native component library.
    conformer_ccd: str | None = None

    @property
    def mutable_sites(self):
        return self.released if self.sequence_release is None else self.sequence_release


def sequence_release_sites(mode, mask, binder_chains, feedback):
    """Validate the task's explicit allowlist before opening a model or cache."""
    if mode != "inverse_folding":
        if mask is not None:
            raise ValueError("sequence_release requires generation.mode=inverse_folding")
        return None
    if any((feedback or {}).get(key) is not None for key in ("fixed_plan_path", "reconstruction")):
        raise ValueError("inverse_folding does not consume legacy fixed plans or reconstruction")
    if mask is None:
        return None
    if not isinstance(mask, Mapping) or not mask:
        raise ValueError("inverse_folding requires a nonempty sequence_release mapping")
    sites = []
    for chain, positions in mask.items():
        if (chain not in binder_chains or not isinstance(positions, Sequence)
                or isinstance(positions, (str, bytes)) or not positions
                or any(type(i) is not int or i < 1 for i in positions)
                or len(set(positions)) != len(positions)):
            raise ValueError("sequence_release requires unique one-based positions on binder chains")
        sites.extend(ResidueRef(chain, i) for i in positions)
    return frozenset(sites)


@dataclass(frozen=True)
class GenerationRequest:
    structure_path: str
    assembly: str
    chains: tuple[ChainSpec, ...]
    plan: ConditionPlan
    seed: int
    mode: str = "partial"
    topology: CovalentLink | None = None
    output_kind: str = "structure"

    def __post_init__(self):
        if self.output_kind not in {"structure", "sequence_only"}:
            raise ValueError("Unknown RFD4 output kind")
        if self.output_kind == "sequence_only" and (self.mode != "inverse_folding" or self.plan.fixed_backbone is None):
            raise ValueError("sequence_only requires indexed inverse_folding coordinate conditions")
        if self.mode not in {"partial", "inpaint", "inverse_folding"}:
            raise ValueError("Unknown RFD4 request mode")
        if self.topology is not None:
            self.topology.validate(self.chains)
            anchor = self.topology.protein
            if self.mode != "inverse_folding" or ResidueRef(anchor.chain, anchor.position) in self.plan.mutable_sites:
                raise ValueError("Covalent anchor requires inverse_folding with protected sequence")
        mobile = self.plan.movable_ligand_atoms
        if self.plan.conformer_ccd is not None and (not mobile or not isinstance(self.plan.conformer_ccd, str)):
            raise ValueError("CCD conformer conditioning requires movable ligand atoms and a CCD document")
        if mobile:
            ligand_chains = {c.chain for c in self.chains if c.kind == "ligand"}
            if (self.mode != "inverse_folding" or self.plan.fixed_backbone is None or len(set(mobile)) != len(mobile)
                    or any(a.chain not in ligand_chains or a.position != 1 or not a.atom for a in mobile)):
                raise ValueError("Invalid inverse-folding movable ligand atom selection")
        if self.mode != "inverse_folding":
            if self.plan.fixed_backbone is None:
                if self.plan.sequence_release is not None:
                    raise ValueError("Independent sequence release requires coordinate selectors")
                return
        protein = {ResidueRef(c.chain, i) for c in self.chains if c.kind == "protein"
                   for i in range(1, c.residue_count + 1)}
        if self.plan.fixed_backbone is not None:
            ligands = {ResidueRef(c.chain, 1) for c in self.chains if c.kind == "ligand"}
            sequence = self.plan.sequence_release
            masks = (sequence, self.plan.fixed_backbone, self.plan.fixed_sidechain)
            if (not sequence or self.plan.released or self.plan.reconstruction is not None
                    or set(self.plan.fixed_coordinates) != ligands
                    or any(len(mask) != len(set(mask)) or not set(mask) <= protein for mask in masks)):
                raise ValueError("Invalid indexed RFD4 sequence or protein coordinate masks")
            return
        fixed = protein | {ResidueRef(c.chain, 1) for c in self.chains if c.kind == "ligand"}
        sites = self.plan.sequence_release
        if (not sites or self.plan.released or self.plan.reconstruction is not None
                or len(set(sites)) != len(sites) or not set(sites) <= protein
                or len(self.plan.fixed_coordinates) != len(fixed)
                or set(self.plan.fixed_coordinates) != fixed
                or any(type(r.position) is not int for r in (*sites, *self.plan.fixed_coordinates))):
            raise ValueError("inverse_folding requires all backbone/ligand coordinates and an explicit protein sequence_release")


@dataclass(frozen=True)
class GeneratedStructure:
    structure_path: str
    annotated_input_path: str
    manifest_path: str
    sequences: tuple[tuple[str, str], ...]
    request_digest: str
    structure_digest: str
    cache_hit: bool


@dataclass(frozen=True)
class GenerationResult:
    assembly: str
    chains: tuple[ChainSpec, ...]
    generated: GeneratedStructure
    topology: CovalentLink | None = None
