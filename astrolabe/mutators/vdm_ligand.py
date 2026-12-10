"""Sample receptor sidechains against ligand groups with vdM Designer."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import subprocess
import time
import uuid
from collections import Counter, OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from io import StringIO
from itertools import combinations
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.design.proposal_rejection import CANDIDATES_EXHAUSTED, ProposalInfeasible
from astrolabe.mutators.base import Mutator
from astrolabe.mutators.capabilities import PROTEIN_ONLY, MutatorCapabilities
from astrolabe.mutators.proton_pottsmpnn import (
    CANONICAL_AA, TOKEN_TO_CANONICAL_AA, _mutable_positions, _segment_site, tokens_for_excluded_aas,
)
from astrolabe.mutators.utils import prepare_exclude_sites
from astrolabe.mutators.vdm import _structure_sequences
from astrolabe.mutators.vdm_geometry import DEFAULTS as GEOMETRY_DEFAULTS, MAINCHAIN, RADII
from astrolabe.mutators.state_protocol import ScientificState, file_reference, validate_reference
from astrolabe.mutators.vdm_ligand_bank import PlacementBank, WeightedSites
from astrolabe.mutators.vdm_ligand_preview import write_ligand_preview
from astrolabe.utils.mmcif_ids import int_id_to_str_id

logger = logging.getLogger(__name__)
SAMPLER = "vdm_core.sample_vdm_with_anchor_ligand_polars_cg_first"
MOTIF = re.compile(r"Lig-0_key_(\d+)-(\d+)_rmsd_([^_]+)_([^_]+)__(.+)\.pdb")
TARGET = re.compile(r"res_(-?\d+)_([A-Z]{3})")

CLASH_SCALE = GEOMETRY_DEFAULTS["clash_radius_scale"]
HYDROGEN_ELEMENTS = {"H", "D"}
COMBINATION_TRIALS = 128


def _sidechain_elements(aa):
    if aa == "G":
        return {}
    return {"CB": "C", **{name: state[0] for name, state in
                         residue_atom_bond_state.get(aa, {}).items()}}


def _read_parent_model(path):
    # Biopython guesses an element from the name when a source field is
    # missing. That is not safe for arbitrary ligand/parent atom names.
    if path.suffix.lower() in {".cif", ".mmcif"}:
        columns = MMCIF2Dict(str(path))
        elements = columns.get("_atom_site.type_symbol", [])
        if len(elements) != len(columns["_atom_site.id"]):
            raise ValueError(f"vdm_ligand missing parent atom element fields: {path}")
        parser, source = MMCIFParser(QUIET=True), str(path)
    else:
        text = path.read_text()
        elements = [line[76:78] for line in text.splitlines()
                    if line.startswith(("ATOM  ", "HETATM"))]
        parser, source = PDBParser(QUIET=True, PERMISSIVE=False), StringIO(text)
    unsupported = {element.strip().upper() for element in elements} - RADII.keys() - HYDROGEN_ELEMENTS
    if not elements or unsupported:
        raise ValueError(f"vdm_ligand missing or unsupported parent atom elements {sorted(unsupported)!r}: {path}")
    return parser.get_structure("parent", source)[0]


def _bonded_backbone_atoms(aa, atom):
    """Local 1–2 and 1–3 heavy-atom pairs at the sidechain attachment."""
    if atom == "CB":
        return {"N", "CA", "C"}
    if aa == "P" and atom in {"CD", "CG"}:
        return {"N", "CA"}
    if atom in {"CG", "CG1", "CG2", "OG", "OG1", "SG"}:
        return {"CA"}
    return set()


@dataclass
class _LigandPool:
    identity: tuple
    source: Path
    model: object
    placements: PlacementBank | None
    environment: list
    tree: cKDTree
    peptide_predecessors: set
    seen: set = field(default_factory=set)
    bank_reference: dict = field(default_factory=dict)
    build_seconds: float = 0.
    repair_graph: object = None
    repair_metadata: dict = field(default_factory=dict)
    placement_contacts: dict = field(default_factory=dict)
    pair_clashes: dict = field(default_factory=dict)

    @classmethod
    def build(cls, identity, features):
        path = features["structure"]
        model = _read_parent_model(path)
        receptor = features["receptor_chain"]
        residue_positions = features["residue_positions"]
        atom_rows = []
        backbone = {}
        for chain in model:
            for residue in chain.get_unpacked_list():
                aa = seq1(residue.resname)
                pos = (residue_positions.get(residue.id[1])
                       if chain.id == receptor and aa in CANONICAL_AA
                       else None)
                if pos is not None:
                    required = {"N": "N", "CA": "C", "C": "C", "O": "O", **_sidechain_elements(aa)}
                    if required.keys() - residue.child_dict.keys() or any(
                        atom.name in required and atom.element != required[atom.name]
                        for atom in residue.get_unpacked_list()
                    ):
                        raise ValueError(f"vdm_ligand incomplete or mistyped parent residue {chain.id}:{residue.id[1]}")
                for atom in residue.get_unpacked_list():
                    if atom.element in HYDROGEN_ELEMENTS:
                        continue
                    coord = np.asarray(atom.coord, dtype=float)
                    if atom.element not in RADII or coord.shape != (3,) or not np.isfinite(coord).all():
                        raise ValueError(f"vdm_ligand invalid parent heavy atom {chain.id}:{residue.id[1]}:{atom.name}")
                    atom_rows.append((pos, atom.name, chain.id, coord, RADII[atom.element]))
                    if pos is not None and atom.name in {"N", "C"}:
                        backbone.setdefault((pos, atom.name), []).append(coord)
        if features["covalent_receptor_atoms"] - {
            (pos, name) for pos, name, _, _, _ in atom_rows
        }:
            raise ValueError(f"vdm_ligand missing declared receptor covalent endpoint: {path}")
        # Only exempt a preceding carbonyl from Pro CD (CD–N–Cprev) when
        # the parent actually has a peptide bond across that sequence step.
        predecessors = {
            pos for pos in residue_positions.values()
            if (pos, "N") in backbone and (pos - 1, "C") in backbone
            and all(0 < np.linalg.norm(n - c) <= 1.8
                   for n in backbone.get((pos, "N"), ())
                   for c in backbone.get((pos - 1, "C"), ()))
        }
        return cls(identity, path, model, None, atom_rows,
                   cKDTree([row[3] for row in atom_rows]), predecessors)

    def _contacts(self, row):
        # Placements and this parent are immutable for the pool lifetime. Cache
        # geometric contacts, not the decision about which old sites are removed.
        placement, names, coords, radii = row
        key = placement["placement_path"]
        if key not in self.placement_contacts:
            contacts = []
            pos, aa = placement["position"], placement["to"]
            neighbors_by_atom = self.tree.query_ball_point(coords, CLASH_SCALE * (radii + max(RADII.values())))
            for name, coord, radius, neighbors in zip(names, coords, radii, neighbors_by_atom):
                bonded = _bonded_backbone_atoms(aa, name)
                for index in neighbors:
                    other_pos, atom, chain, other_coord, other_radius = self.environment[index]
                    if np.linalg.norm(coord - other_coord) >= CLASH_SCALE * (radius + other_radius):
                        continue
                    if other_pos == pos and (atom not in MAINCHAIN or atom in bonded):
                        continue
                    if (aa == "P" and name == "CD" and other_pos == pos - 1 and atom == "C"
                            and pos in self.peptide_predecessors):
                        continue
                    contacts.append((other_pos, atom, chain))
            self.placement_contacts[key] = contacts
        return self.placement_contacts[key]

    def clash(self, selected, ligand_chain):
        targets = {placement["position"] for placement, _, _, _ in selected}
        displaced = set()
        for row in selected:
            pos = row[0]["position"]
            for other_pos, atom, chain in self._contacts(row):
                if other_pos in targets and atom not in MAINCHAIN:
                    displaced.add((pos, other_pos))
                    continue
                return ("ligand_clash" if chain == ligand_chain else
                        "backbone_clash" if other_pos is not None and atom in MAINCHAIN else
                        "retained_atom_clash"), []
        for first, second in combinations(selected, 2):
            key = tuple(sorted((first[0]["placement_path"], second[0]["placement_path"])))
            if key not in self.pair_clashes:
                _, _, coords, radii = first
                _, _, other, other_radii = second
                thresholds = CLASH_SCALE * (radii[:, None] + other_radii)
                self.pair_clashes[key] = bool(np.any(np.linalg.norm(coords[:, None] - other, axis=-1) < thresholds))
            if self.pair_clashes[key]:
                return "new_sidechain_clash", []
        return None, sorted(displaced)


class VdmLigandMutator(Mutator):
    """Propose ligand-anchored vdM substitutions within the native stage budget."""

    name = "vdm_ligand"
    requires_exclusive_mutation = True
    capabilities = MutatorCapabilities(supported_types=PROTEIN_ONLY, needs_structure=True)

    def __init__(self, *, python_bin, repo_path, database_path, cg_atommap,
                 output_dir, position_selector=None, multi_site=False,
                 binder_chain=None, ligand_chain=None, scan_workers=None,
                 placement_format="pdb", index_cache=None, pocket_repairs=False,
                 pair_library_path=None, fallback_to_all_mutable_if_selector_empty=False,
                 map_sequence_positions_to_pdb_residues=True, local_first=False):
        if type(multi_site) is not bool:
            raise ValueError("vdm_ligand.multi_site must be a boolean.")
        if fallback_to_all_mutable_if_selector_empty is not False:
            raise ValueError("vdm_ligand requires fallback_to_all_mutable_if_selector_empty=false.")
        if map_sequence_positions_to_pdb_residues is not True:
            raise ValueError("vdm_ligand requires map_sequence_positions_to_pdb_residues=true.")
        self.python_bin = Path(python_bin).expanduser().absolute()
        if not self.python_bin.is_file():
            raise ValueError("vdm_ligand python_bin must identify the Designer interpreter")
        self.repo_path = Path(repo_path).expanduser().resolve(strict=True)
        self.database_path = Path(database_path).expanduser().resolve(strict=True)
        self.cg_atommap = Path(cg_atommap).expanduser().resolve(strict=True)
        self.output_dir = Path(output_dir).resolve()
        self.position_selector = position_selector
        self.multi_site = multi_site
        self.declared_covalent_projection = ("protein_backbone_locked_endpoints" if multi_site else None)
        self.binder_chain = binder_chain
        self.ligand_chain = ligand_chain
        if scan_workers is not None and (type(scan_workers) is not int or not 1 <= scan_workers <= 32):
            raise ValueError("vdm_ligand.scan_workers must be an integer in [1, 32].")
        self.scan_workers = scan_workers
        if placement_format not in {"pdb", "manifest"}:
            raise ValueError("vdm_ligand.placement_format must be pdb or manifest.")
        self.placement_format = placement_format
        self.index_cache = (Path(index_cache).expanduser().resolve() if index_cache is not None
                            else self.output_dir / "static-index")
        if type(pocket_repairs) is not bool:
            raise ValueError("vdm_ligand.pocket_repairs must be a boolean.")
        if type(local_first) is not bool or (local_first and not pocket_repairs):
            raise ValueError("local_first must be boolean and requires pocket_repairs=true")
        self.local_first = local_first
        self.pocket_repairs = pocket_repairs
        self.pair_library_path = (Path(pair_library_path).expanduser().resolve(strict=True)
                                  if pair_library_path is not None else None)
        if pocket_repairs and (not multi_site or placement_format != "manifest" or self.pair_library_path is None):
            raise ValueError("pocket_repairs requires multi_site=true, placement_format=manifest and pair_library_path.")
        self.pair_library_reference = (file_reference(self.pair_library_path) if pocket_repairs else None)
        self.parent_placements = OrderedDict()
        self.combination_pool = None
        self._retained = None
        self.map_text = self.cg_atommap.read_text()
        self.groups = json.loads(self.map_text)
        if not isinstance(self.groups, dict) or not self.groups:
            raise ValueError("vdm_ligand requires a nonempty Designer chemical-group JSON map.")
        for key, entry in self.groups.items():
            if (not re.fullmatch(r"\d+_\d+", key) or not isinstance(entry, dict)
                    or not isinstance(entry.get("cg"), str) or not entry["cg"]
                    or not isinstance(entry.get("lgd_sel"), list) or not entry["lgd_sel"]
                    or not all(isinstance(atom, str) and atom for atom in entry["lgd_sel"])):
                raise ValueError(f"Invalid Designer chemical-group map entry {key!r}.")
            if not (self.database_path / entry["cg"]).is_dir():
                raise ValueError(f"vdm_ligand database is missing chemical group {entry['cg']!r}.")

    def prepare_mutation_input(self, protomers, evaluation_scores, runtime_config):
        self.last_mutation_telemetry = {}
        if self.n_mutations() < 1:
            reason = "vdm_ligand_no_eligible_placements" if self.multi_site else CANDIDATES_EXHAUSTED
            raise ProposalInfeasible(reason, "vdm_ligand has no allocated edits.")
        runtime = runtime_config or {}
        ignored = set(runtime.get("ignored_complexes") or ()) | set(runtime.get("negative_design_complexes") or ())
        names = [name for name in evaluation_scores.names if name not in ignored]
        if len(names) != 1 or len(names[0]) != 2:
            raise ValueError("vdm_ligand requires one active complex with one receptor and one CCD ligand.")
        name = names[0]
        context = resolve_runtime_context()
        design_state = context.design_state
        all_protomers = design_state.protomers
        all_segments = design_state.segments
        chains = {all_protomers[p].type: (int_id_to_str_id(i + 1), p)
                  for i, p in enumerate(name)}
        if set(chains) != {ProtomerTypes.PROTEIN, ProtomerTypes.CCD}:
            raise ValueError("vdm_ligand requires one protein receptor and one CCD ligand.")
        receptor_chain, receptor = chains[ProtomerTypes.PROTEIN]
        ligand_chain, ligand = chains[ProtomerTypes.CCD]
        if self.binder_chain not in (None, receptor_chain) or self.ligand_chain not in (None, ligand_chain):
            raise ValueError("Configured vdM binder/ligand chains differ from the evaluated complex")
        ligand_proto = all_protomers[ligand]
        if (len(ligand_proto.components) != 1
                or not all_segments[ligand_proto.components[0]].is_fixed):
            raise ValueError("vdm_ligand requires a fixed CCD ligand.")
        proto = all_protomers[receptor]
        if receptor not in protomers or proto.ptm_dict or any(len(tied) > 1 for tied in proto.tied_positions):
            raise ValueError("vdm_ligand requires a mutable receptor without PTMs or tied positions.")
        active = evaluation_scores.filter_by_oligomer(names)
        excluded = prepare_exclude_sites(
            self.position_selector, active, protomers,
            runtime_config={**(runtime_config or {}), "proposal_selector_protomers": all_protomers},
            mutator_alias=self.alias, fallback_to_all_mutable_if_selector_empty=False,
        )
        positions = _mutable_positions(proto, excluded.get(receptor, [])).nonzero()[0].tolist()
        ligand_atoms = {atom for group in self.groups.values() for atom in group["lgd_sel"]}
        if self.multi_site:
            if runtime.get("vdm_ranked_proposal") is not None:
                raise ValueError("vdm_ligand.multi_site requires a live serial trajectory or --proposal-only.")
            decisions = context.components.decisions
            parent_id = decisions.last_accepted if decisions is not None else 0
            by_protomer = {p: chain_id for chain_id, p in chains.values()}
            bonds = self._covalent_bonds(context, by_protomer, receptor, len(proto.sequence))
            receptor_ends = {(pos, atom) for bond in bonds for chain_id, pos, atom in bond
                             if chain_id == receptor_chain}
            protected = {pos for pos, _ in receptor_ends}
            positions = [pos for pos in positions if pos not in protected]
            ligand_atoms.update(atom for bond in bonds for chain_id, _, atom in bond
                                if chain_id == ligand_chain)
        occurrences = Counter(id(all_segments[s])
                              for p in all_protomers.values() for s in p.components)
        if any(occurrences[id(all_segments[_segment_site(proto, pos)[0]])] != 1
               for pos in positions):
            raise ValueError("vdm_ligand cannot mutate shared or aliased segments.")
        source = active.complex_paths.get(name)
        if not source:
            raise FileNotFoundError("vdm_ligand active complex has no structure.")
        ligand_ccd = str(ligand_proto.sequence)
        custom_ccd = context.nonstandard_residues.custom_ccd if self.pocket_repairs else None
        if self.pocket_repairs and not custom_ccd:
            raise ValueError("pocket_repairs requires explicit ligand CCD chemistry in nonstandard_residues.")
        structure_path = Path(source).resolve(strict=True)
        sequences, numbering, _ = _structure_sequences(
            structure_path, fixed_ccd_chains={ligand_chain: ligand_ccd},
            fixed_ccd_atoms={ligand_chain: ligand_atoms},
            require_matching_chain_ids=True,
        )
        sequence = str(proto.sequence)
        if sequences != {receptor_chain: sequence}:
            raise ValueError("vdm_ligand structure does not match the current receptor sequence.")
        ids = numbering[receptor_chain]
        if any(insertion for _, insertion in ids) or len({number for number, _ in ids}) != len(ids):
            raise ValueError("vdm_ligand Designer output requires unique residue numbers without insertion codes.")
        return {
            "oligomer": name, "structure": structure_path, "sequence": sequence,
            "receptor": receptor, "receptor_chain": receptor_chain, "ligand_chain": ligand_chain,
            "ligand_ccd": ligand_ccd, "positions": {ids[pos][0]: pos for pos in positions},
            "custom_ccd": custom_ccd,
            "excluded_aas": frozenset(TOKEN_TO_CANONICAL_AA[token]
                                     for token in tokens_for_excluded_aas(context.mutation_policy.excluded_amino_acids)
                                     if token in TOKEN_TO_CANONICAL_AA),
            "draw_binding": runtime.get("parent_draw_binding"),
            "ranked": runtime.get("vdm_ranked_proposal"),
            "proposal_seed": runtime.get("vdm_ligand_proposal_seed"),
            "batch_reservations": runtime.get("vdm_ligand_batch_reservations"),
            **({
                "residue_positions": {number: pos for pos, (number, _) in enumerate(ids)},
                "parent_id": parent_id, "run_id": context.run_id,
                "covalent_receptor_atoms": receptor_ends,
                "covalent_bonds": bonds,
            } if self.multi_site else {}),
        }

    @staticmethod
    def _covalent_bonds(context, by_protomer, receptor, length):
        # Like folding Input, configured endpoints use protomer IDs and
        # one-based sequence indices, not the PDB residue numbering.
        bonds = []
        for bond in context.input_factory.covalent_bonds or ():
            ends = (bond["atom1"], bond["atom2"])
            if not all(end["chain_id"] in by_protomer for end in ends):
                continue
            mapped = []
            for end in ends:
                pos = int(end["resseq"]) - 1
                atom = str(end["atom_name"])
                size = length if end["chain_id"] == receptor else 1
                if not 0 <= pos < size or not atom:
                    raise ValueError("vdm_ligand invalid covalent endpoint.")
                mapped.append((by_protomer[end["chain_id"]], pos, atom))
            bonds.append(tuple(mapped))
        return bonds

    def _sample(self, features):
        output = self.output_dir / uuid.uuid4().hex
        output.mkdir(parents=True)
        log = output / "designer.log"
        compact = self.placement_format == "manifest"
        manifest = output / "placements.jsonl"
        arguments = []
        if compact:
            mask = output / "mutable-sites.json"
            mask.write_text(json.dumps([
                {"chain": features["receptor_chain"], "resnum": number}
                for number in sorted(features["positions"])
            ]))
            arguments = ["--mutable_sites_json", str(mask), "--placement_manifest", str(manifest),
                         "--index_cache", str(self.index_cache)]
        env = dict(os.environ, PYTHONPATH=str(self.repo_path), PYTHONDONTWRITEBYTECODE="1")
        with log.open("w") as stream:
            completed = subprocess.run(
                [str(self.python_bin), "-m", SAMPLER,
                 "--input_dir", str(features["structure"]), "--output_dir", str(output),
                 "--vdm_database", str(self.database_path), "--cg_atommap", str(self.cg_atommap),
                 "--protein_chains", features["receptor_chain"], "--ligand_chain", features["ligand_chain"],
                 *arguments,
                 *(["--n_threads", str(self.scan_workers)] if self.scan_workers is not None else []),
                 *(["--defer_clashes"] if self.multi_site else [])],
                env=env, cwd=self.repo_path, stdout=stream, stderr=subprocess.STDOUT, check=False,
            )
        statuses = []
        logged_error = False
        with log.open(errors="replace") as stream:
            for line in stream:
                statuses.extend(re.findall(r" - INFO - Status: (\w+)", line))
                logged_error |= bool(re.search(r" - (?:ERROR|CRITICAL) - ", line))
        if (completed.returncode or logged_error
                or statuses not in (["completed"], ["no_interface_residues"], ["no_eligible_residues"])):
            raise RuntimeError(f"vdm_ligand Designer failed (exit {completed.returncode}). See {log}.")
        if compact:
            from astrolabe.mutators.vdm_ligand_manifest import read_placement_manifest
            if not manifest.is_file():
                raise RuntimeError(f"vdm_ligand Designer did not publish its placement manifest: {manifest}")
            placements = read_placement_manifest(
                manifest, features=features, groups=self.groups, log=log,
                topology=_sidechain_elements, multi_site=self.multi_site, keep_identity=self.pocket_repairs,
            )
        else:
            placements = self._placement_rows(features, output, log)
        if self.multi_site:
            return PlacementBank.write(output / "placements.sqlite", placements)
        return sorted(placements, key=lambda p: (p["ligand_rmsd"], -p["template_c_score"],
                                                 p["position"], p["placement_path"]))

    def _placement_rows(self, features, output, log):
        parser = PDBParser(QUIET=True, PERMISSIVE=False)
        for path in output.glob(f"chain_{features['receptor_chain']}/res_*/Lig-*_key_*.pdb"):
            motif, target = MOTIF.fullmatch(path.name), TARGET.fullmatch(path.parent.name)
            if motif is None or target is None:
                raise ValueError(f"Unrecognized vdM Designer placement path {path}.")
            number, original = int(target[1]), seq1(target[2])
            pos = features.get("residue_positions", features["positions"]).get(number)
            if pos is None:
                continue
            if features["sequence"][pos] != original:
                raise ValueError(f"vdM Designer placement target does not match the receptor at {path}.")
            key = f"{motif[1]}_{motif[2]}"
            ligand_rmsd, c_score = map(float, (motif[3], motif[4]))
            if not (math.isfinite(ligand_rmsd) and math.isfinite(c_score)):
                raise ValueError(f"Non-finite vdM Designer placement score at {path}.")
            model = parser.get_structure("motif", path)[0]
            residue = model["X"][10]
            aa = seq1(residue.resname)
            if (aa not in CANONICAL_AA or aa == original
                    or (not self.multi_site and aa in features["excluded_aas"])):
                continue
            group = self.groups[key]
            placement = {
                "position": pos, "residue_number": number, "from": original, "to": aa,
                "cg": group["cg"], "ligand_atoms": group["lgd_sel"], "cg_map_key": key,
                "ligand_rmsd": ligand_rmsd, "template_c_score": c_score,
                "template": motif[5], "placement_path": str(path), "designer_log": str(log),
            }
            if self.multi_site:
                atoms = [atom for atom in residue.get_unpacked_list()
                         if atom.name not in MAINCHAIN and atom.element not in HYDROGEN_ELEMENTS]
                names = tuple(atom.name for atom in atoms)
                # Designer's PDB element column is a placeholder. Canonical
                # residue topology, not a ligand atom-name guess, defines
                # each required heavy atom and its element.
                expected = _sidechain_elements(aa)
                coords = np.asarray([atom.coord for atom in atoms], dtype=float).reshape(-1, 3)
                if (len(names) != len(expected) or {a.name: a.element for a in atoms} != expected
                        or not np.isfinite(coords).all()):
                    logger.warning("Skipping incomplete or ambiguous Designer sidechain: %s", path)
                    continue
                radii = np.asarray([RADII[expected[name]] for name in names])
                yield placement, names, coords, radii
            else:
                yield placement

    def compute_mutation(self, features):
        if self.multi_site:
            return self._compute_combination(features)
        if not features["positions"]:
            raise ProposalInfeasible(CANDIDATES_EXHAUSTED, "vdm_ligand has no eligible receptor sites.")
        started = time.perf_counter()
        ranked = features["ranked"]
        reused = False
        if self.cg_atommap.read_text() != self.map_text:
            raise ValueError("vdm_ligand chemical-group map changed during the run.")
        if ranked is None:
            placements = self._sample(features)
        else:
            parent_id, width, excluded, sequence_label = ranked
            identity = (hashlib.sha256(features["structure"].read_bytes()).digest(),
                        tuple(features["positions"].items()), tuple(sorted(features["excluded_aas"])))
            cached = self.parent_placements.pop(parent_id, None)
            reused = cached is not None and cached[0] == identity
            placements = cached[1] if reused else self._sample(features)
            self.parent_placements[parent_id] = (identity, placements)
            while len(self.parent_placements) > width:
                self.parent_placements.popitem(last=False)
        sequence = features["sequence"]
        seen = set()
        for placement in placements:
            pos, aa = placement["position"], placement["to"]
            if (pos, aa) in seen:
                continue
            seen.add((pos, aa))
            designed = sequence[:pos] + aa + sequence[pos + 1:]
            if ranked is not None and sequence_label(features["receptor"], designed) in excluded:
                continue
            return features, placement, len(seen), reused, time.perf_counter() - started
        logger.info("vdm_ligand exhausted step=%s parent=%s geometry=%s distinct_substitutions=%d",
                    resolve_runtime_context().current_run_state.step, ranked[0] if ranked is not None else None,
                    "reused" if reused else "built", len(seen))
        raise ProposalInfeasible(CANDIDATES_EXHAUSTED, "vdm_ligand has no unused ligand-anchored substitution.")

    def warm_parent_draws(self, protomers, scores, runtime):
        features = self.prepare_mutation_input(protomers, scores, runtime)
        self._compute_combination(features, warm_only=True)

    def _compute_combination(self, features, *, warm_only=False):
        if self.cg_atommap.read_text() != self.map_text:
            raise ValueError("vdm_ligand chemical-group map changed during the run.")
        budget = self.n_mutations()  # resolve on the controller, never the worker
        identity = (features["parent_id"], features["oligomer"], features["sequence"],
                    str(features["structure"]), file_reference(features["structure"])["sha256"])
        if self.placement_format == "manifest":
            native_mask = [sorted(features["positions"].items()), sorted(features["excluded_aas"])]
            identity += (hashlib.sha256(json.dumps(native_mask).encode()).hexdigest(),)
        if self.pocket_repairs:
            identity += (hashlib.sha256(features["custom_ccd"].encode()).hexdigest(),)
        binding = features.get("draw_binding")
        local_head = False
        if self.local_first:
            from astrolabe.mutators.vdm_ligand_repairs import needs_local_head
            local_head = needs_local_head(identity, self.combination_pool, self._retained,
                                          features.get("batch_reservations"), run_id=features["run_id"])
            if binding is not None and local_head:
                # Do not start a long speculative suffix that must be joined
                # when this head changes the parent or consumes the last step.
                binding = replace(binding, stop=min(binding.stop, binding.step + 1))

        def factory(resources):
            pool, reused = self._geometry(features, identity)
            if self.pocket_repairs:
                from astrolabe.mutators.vdm_ligand_repairs import repair_draw_factory
                return repair_draw_factory(pool, features, self.pair_library_path, budget,
                                           reused=reused, index_cache=self.index_cache / "pairs",
                                           scan_workers=self.scan_workers, local_head=local_head)
            sampler = WeightedSites(pool.placements, features["positions"].keys(), features["excluded_aas"])
            resources.callback(sampler.close)
            cap = min(budget, len(sampler.sites))
            space = sampler.space_size(cap)
            # A worker owns its suffix reservations. Never advance checkpoint
            # state (or touch the Segment manager) until the controller dispatches.
            seen = set(pool.seen)
            seen.update(features.get("batch_reservations") or ())
            sequence = features["sequence"]

            def eligible(seq):
                edits = [(i, aa) for i, aa in enumerate(seq) if aa != sequence[i]]
                return 0 < len(edits) <= cap and all(aa in sampler.identities.get(i, ()) for i, aa in edits)

            seen = {seq for seq in seen if eligible(seq)}

            def draw(seed):
                nonlocal reused
                started = time.perf_counter()
                if not cap:
                    raise ProposalInfeasible("vdm_ligand_no_eligible_placements",
                                             "No eligible placement for this parent and mask.")
                if len(seen) == space:
                    raise ProposalInfeasible(CANDIDATES_EXHAUSTED, "All eligible sequences already drawn.")
                rng = random if seed is None else random.Random(seed)
                rejected = Counter()
                for attempt in range(1, COMBINATION_TRIALS + 1):
                    selected = sampler.draw(rng, rng.randint(1, cap))
                    edited = list(sequence)
                    for placement, *_ in selected:
                        edited[placement["position"]] = placement["to"]
                    designed = "".join(edited)
                    if designed in seen:
                        rejected["duplicate_sequence"] += 1
                        continue
                    reason, displaced = pool.clash(selected, features["ligand_chain"])
                    if reason is not None:
                        rejected[reason] += 1
                        continue
                    seen.add(designed)
                    telemetry = {
                        "geometry": "reused" if reused else "built",
                        "geometry_seconds": pool.build_seconds if not reused else 0.,
                        "draw_seconds": time.perf_counter() - started,
                        "parent_id": features["parent_id"], "source_structure": str(pool.source),
                        "placement_bank": str(pool.placements.path), "draw_seed": seed,
                        "sampling_draws": attempt, "rejected_draws": dict(rejected),
                        "placements_in_pool": sampler.count, "clash_radius_scale": CLASH_SCALE,
                        "displaced_old_sidechain_contacts": [[a+1, b+1] for a,b in displaced],
                    }
                    reused = True
                    return pool, designed, selected, telemetry
                raise ProposalInfeasible("vdm_ligand_sampling_limit",
                                         "No new compatible sequence within this draw's sampling limit.")
            return draw

        if binding is None:
            with ExitStack() as resources:
                result = factory(resources)(features["proposal_seed"])
        else:
            key = (identity, budget, tuple(features["positions"].items()), features["excluded_aas"])
            if local_head:
                key += ("local-head", binding.step)
            if warm_only:
                binding.window.warm(binding, key=key, factory=factory, directory=self.output_dir)
                return
            result = binding.window.claim(binding, key=key, factory=factory, directory=self.output_dir)
        return (features, *result)

    def _geometry(self, features, identity):
        live_id = (features["run_id"], *identity)
        pool = self.combination_pool
        if pool is not None and pool.identity == live_id:
            return pool, True
        started = time.perf_counter()
        pool = _LigandPool.build(live_id, features)
        saved = self._retained
        restored = saved is not None and tuple(saved["identity"]) == identity
        if restored:
            pool.placements = PlacementBank(saved["bank"]["path"])
            pool.bank_reference = saved["bank"]
            pool.seen.update(saved["seen"])
        else:
            pool.placements = self._sample(features)
            pool.bank_reference = file_reference(pool.placements.path)
        pool.build_seconds = time.perf_counter() - started
        # Replacing a coordinate file is not accepting a new sequence.
        previous = self.combination_pool
        if previous is not None and previous.identity[:4] == live_id[:4]:
            pool.seen.update(previous.seen)
        elif saved is not None and tuple(saved["identity"][:3]) == identity[:3]:
            pool.seen.update(saved["seen"])
        self.combination_pool = pool
        self._retained = None
        return pool, restored

    def _state_identity(self, binding):
        return {"binding": binding, "database": str(self.database_path), "groups": self.groups,
                "designer": str(self.repo_path), "multi_site": self.multi_site,
                "placement_format": self.placement_format, "pocket_repairs": self.pocket_repairs,
                **({"local_first": True} if self.local_first else {}),
                "pair_library": self.pair_library_reference}

    def snapshot_state(self, *, binding):
        pool = self.combination_pool
        saved = self._retained if pool is None else {
            "identity": list(pool.identity[1:]), "bank": pool.bank_reference, "seen": sorted(pool.seen),
        }
        return ScientificState.create("ligand-vdm-bank", self._state_identity(binding), {"pool": saved})

    def restore_state(self, state, *, binding):
        saved = ScientificState.validate(state, "ligand-vdm-bank", self._state_identity(binding))["pool"]
        if self.snapshot_state(binding=binding).payload["pool"] == saved:
            return  # live journal readback; the worker owns its speculative suffix
        if saved is not None:
            validate_reference(saved["bank"])
        self.combination_pool = None
        self._retained = saved

    def _queue_placements(self, features, placements, protomers, *, manager):
        proto = protomers[features["receptor"]]
        if (not 1 <= len(placements) <= self.n_mutations()
                or len({p["position"] for p in placements}) != len(placements)
                or str(proto.sequence) != features["sequence"]
                or any(s.mutations or s.pending_sequence is not None
                       for s in manager.unique_segments.values())):
            raise ValueError("vdm_ligand proposal conflicts with the current sequence, budget or mutation queue.")
        mutations = []
        for placement in placements:
            pos, old, new = placement["position"], placement["from"], placement["to"]
            segment_name, site = _segment_site(proto, pos)
            segment = manager.segments[segment_name]
            if (features["positions"].get(placement["residue_number"]) != pos
                    or not proto.mutable_mask[pos] or segment.is_fixed or segment.sequence[site] != old):
                raise ValueError("vdm_ligand proposal conflicts with the current mask or sequence.")
            mutations.append((segment_name, (site, old, new, 0.0, 0.0)))
        manager.add_mutations(mutations, len(mutations))
        if any(mutation not in (manager.segments[name].mutations or ()) for name, mutation in mutations):
            raise ValueError("vdm_ligand segment manager did not retain the proposed substitutions.")

    def prepare_mutation_output(self, mutation_output, protomers, evaluation_scores, runtime_config, *,
                                mutation_manager=None):
        runtime_ctx = resolve_runtime_context()
        manager = runtime_ctx.design_state.segment_manager if mutation_manager is None else mutation_manager
        if self.multi_site:
            features, pool, designed, selected, telemetry = mutation_output
            placements = [row[0] for row in selected if row[0]["from"] != row[0]["to"]]
            suffix = ".pdb" if pool.source.suffix.lower() == ".pdb" else ".cif"
            preview_dir = Path(runtime_ctx.runtime_resources.out_dir) / "structures" / "vdm_ligand"
            preview_dir.mkdir(parents=True, exist_ok=True)
            preview = preview_dir / f"step-{runtime_ctx.current_run_state.step}-{uuid.uuid4().hex}-preview{suffix}"
            telemetry["preview_path"] = write_ligand_preview(
                pool.source, pool.model, features, selected, designed, preview,
            )
            self._queue_placements(features, placements, protomers, manager=manager)
            reservations = features.get("batch_reservations")
            (pool.seen if reservations is None else reservations).add(designed)
            self.last_mutation_telemetry = {
                "step": int(runtime_ctx.current_run_state.step), "mutation_count": len(placements),
                "receptor_chain": features["receptor_chain"], "ligand_chain": features["ligand_chain"],
                "ligand_ccd": features["ligand_ccd"], "placements": placements, **telemetry,
                "placed_rotamers": [row[0] for row in selected],
            }
            logger.info("vdm_ligand proposal %s", json.dumps(self.last_mutation_telemetry, allow_nan=False))
            return {"vdm_ligand": self.last_mutation_telemetry}
        features, placement, rank, reused, geometry_seconds = mutation_output
        self._queue_placements(features, [placement], protomers, manager=manager)
        ranked = features["ranked"]
        self.last_mutation_telemetry = {
            "step": int(runtime_ctx.current_run_state.step), "parent_id": ranked[0] if ranked is not None else None,
            "geometry": "reused" if reused else "built", "geometry_seconds": geometry_seconds,
            "receptor_chain": features["receptor_chain"], "ligand_chain": features["ligand_chain"],
            "ligand_ccd": features["ligand_ccd"], "sequence_rank": rank,
            "source_structure": str(features["structure"]), **placement,
        }
        logger.info("vdm_ligand proposal %s", json.dumps(self.last_mutation_telemetry, allow_nan=False))
        return {"vdm_ligand": self.last_mutation_telemetry}

    def record_dispatched_combination(self, sequence):
        if self.combination_pool is None:
            # Replaying a completed native refill before a geometry reader exists.
            if sequence not in self._retained["seen"]:
                self._retained["seen"].append(sequence)
        else:
            self.combination_pool.seen.add(sequence)


def propose_ligand_batch(request):
    """Bind the retained Designer graft to the same stack contract as protein pairs."""
    from astrolabe.mutators.proposal_contract import AliasProposal, AtomicSample, PlacedResidue, StructureProposal

    mutator, base = request.mutator, request.base
    runtime = {**request.runtime, "vdm_ligand_proposal_seed": request.seed}
    features = mutator.prepare_mutation_input(base.mutable_protomers, request.scores, runtime)
    native = mutator.compute_mutation(features)
    mutator.prepare_mutation_output(native, base.mutable_protomers, request.scores, runtime)
    telemetry = mutator.last_mutation_telemetry
    manager = resolve_runtime_context().design_state.segment_manager
    edits = {(name, pos): after for name, segment in base.segments.items()
             for pos, _before, after, *_ in segment.mutations or ()}
    if len(edits) > request.budget or base.protected.intersection(edits):
        raise ValueError("vdm_ligand proposed edits outside the resolved stage allocation or mask")
    sequences = base.apply(edits)
    assembly = features["oligomer"]
    path = Path(telemetry["preview_path"])
    chain = features["receptor_chain"]
    receptor = features["receptor"]
    ligand = features["ligand_chain"]
    placed = tuple(PlacedResidue(receptor, chain, row["position"], row["residue_number"], "", row["to"])
                   for row in telemetry.get("placed_rotamers", telemetry["placements"]))
    observed, _, _ = _structure_sequences(
        path, fixed_ccd_chains={ligand: features["ligand_ccd"]},
        fixed_ccd_atoms={ligand: {atom for group in mutator.groups.values() for atom in group["lgd_sel"]}},
        require_matching_chain_ids=True,
    )
    if observed != {chain: sequences[receptor]}:
        raise ValueError("vdm_ligand preview does not encode its proposed receptor sequence")
    request_id = uuid.uuid4().hex
    bound = StructureProposal(mutator.alias, assembly, path,
                              {name: sequences[name] for name in dict.fromkeys(assembly)}, request_id, placed)
    replacements = {name: "".join(edits.get((name, pos), aa) for pos, aa in enumerate(base.segment_sequences[name]))
                    for name, _ in edits}
    manager.clear_mutations()
    receipt = {"request_id": request_id, "backend": "vdm_designer", "device": "cpu",
               "seed": request.seed, "receptor": receptor, **telemetry}
    return AliasProposal(mutator.alias, request.budget, requests=(receipt,), structures={assembly: bound.payload()},
                         atomic_samples=(AtomicSample(replacements, {assembly: bound}),))
