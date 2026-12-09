"""Raw local-His binding endpoint descriptors (benchmark revisions 49/50).

Endpoint metrics are (complex - partner_a - partner_b)_P minus the same
quantity in S. The Wyman producer instead integrates the matched
PROPKA proton-uptake difference over an explicit pH window. No composite is applied.
``local_residues`` is an explicit frozen list of PDB keys (e.g. ``A:35`` or
``A:35B`` with insertion code). It defines BOTH the local packing region and,
by intersection with the current sequence, the His S->P centres. Proton can
also compare Asp/Glu charge states explicitly. All other His stay neutral.
Partner chain lists are literal structure chain IDs,
not protomer selectors; multi-chain partners are never flattened.

Numerical readouts, without models or relaxation:
    proton_endpoint_from_npz(proton_dir / 'primary', local_residues)
    rosetta_endpoint_from_poses({'S': poses_s, 'P': poses_p}, scorefxn, local_residues)
    read_saved_rosetta_endpoints({'S': paths_s, 'P': paths_p}, local_residues)
Each pose/path mapping has exactly complex, partner_a, partner_b.

Live API:
    ph_binding_endpoint(eval_result, metric, binder_chains, target_chains,
                        local_residues, seed=0, proton_config=None)
Proton config requires python_bin, repo_path, checkpoint_path, hbplus_bin.
The qualified CPU worker is lazy and isolated; no package installs. Rosetta
uses a fresh native process so options and seed resets do not affect the search
process. Rosetta and fa_elec share one local-relax result per content identity.

Protocol sources (ported, not runtime dependencies):
rev49/02_relax.py:set_state/delete_partner and archived rev27/rosetta_ph.py:
_local_rearrange; rev49/03_proton_score.py reference encoding before encoder;
rev50/03_joint_states.py:enumerate_system float64 changed directed entries.
Proton H is F+directedP, NOT Q=F+2P; learned units are not binding free energy.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback

import numpy as np

if __name__ == "__main__":
    # The isolated worker intentionally has no Astrolabe installation or host
    # PYTHONPATH. Load only the pure endpoint convention from this source tree.
    from runpy import run_path

    TOKENS_BY_RESIDUE = run_path(str(Path(__file__).resolve().parents[1] / "structure_processors" / "ph_protocol.py"))["TOKENS_BY_RESIDUE"]
else:
    from astrolabe.structure_processors.ph_protocol import TOKENS_BY_RESIDUE

SYSTEMS = ("complex", "partner_a", "partner_b")
TOKENS = ("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
          "UNK HIS-P HIS-S HIS-A ASP-P ASP-D ASP-A GLU-P GLU-D GLU-A").split()
AA3 = dict(zip(TOKENS[:20], "ARNDCQEGHILKMFPSTWYV"))
REFERENCE = {"HIS": "HIS-S", "ASP": "ASP-D", "GLU": "GLU-D"}
CHECKPOINT_SHA256 = "a39872250c0b8eb4c0b4cb6472a6edad0d6f6134a50c28b611386e83c592fe7b"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mask(keys):
    _require(not isinstance(keys, (str, bytes)), "local_residues must be an explicit list of chain:residue keys")
    keys = list(keys)
    _require(all(isinstance(k, str) and re.fullmatch(r"[^:\s]+:-?\d+[A-Za-z]?", k) for k in keys),
             "Invalid local_residues key; expected chain:number[insertion_code]")
    _require(len(keys) == len(set(keys)), "Duplicate local_residues keys")
    return tuple(sorted(keys))


def _finite(value):
    value = float(value)
    _require(math.isfinite(value), "Non-finite endpoint score")
    return value


def endpoint_difference(states):
    """Pure strict scalar readout; missing endpoints/systems are errors, not zero."""
    _require(set(states) == {"S", "P"}, "Exactly S and P are required")
    delta = {}
    for state in ("S", "P"):
        _require(set(states[state]) == set(SYSTEMS), "Exactly complex/partner_a/partner_b required")
        c, a, b = (_finite(states[state][s]) for s in SYSTEMS)
        delta[state] = _finite(math.fsum((c, -a, -b)))
    return _finite(delta["P"] - delta["S"])


def proton_table_gap(table, eidx, sequence, rows, token_to_idx, local_residues, *,
                     residue_types=("H",), pair_evidence=False):
    """Joint H(P...P)-H(S...S), promoting entries BEFORE subtraction/reduction.

    ``rows`` must contain key and canonical resname in token order. Masks are
    projected into this context; the three-context API checks global coverage.
    """
    keys = _mask(local_residues)
    _require(token_to_idx == {t: i for i, t in enumerate(TOKENS)}, "Not the benchmark V30 encoding")
    table, eidx, sequence = np.asarray(table), np.asarray(eidx), np.asarray(sequence)
    _require(table.dtype == np.float32 and table.ndim == 4, "Expected original float32 [L,K,30,30] table")
    length, neighbors, v1, v2 = table.shape
    _require(length > 0 and neighbors > 0 and v1 == v2 == 30 and len(rows) == length, "Invalid table dimensions")
    _require(eidx.dtype == sequence.dtype == np.int64 and eidx.shape == (length, neighbors)
             and sequence.shape == (length,), "Invalid S/E_idx dtype or shape")
    _require(np.all((sequence >= 0) & (sequence < 30)) and np.all((eidx >= 0) & (eidx < length)), "Table index out of range")
    _require(np.array_equal(eidx[:, 0], np.arange(length))
             and not np.any(eidx[:, 1:] == np.arange(length)[:, None]), "Invalid self slots")
    for begin in range(0, length, 32):
        _require(np.isfinite(table[begin:begin + 32]).all(), "Non-finite Proton table")
    _require(not np.any(table[:, 0, ~np.eye(30, dtype=bool)]), "Self slot is not diagonal")
    by_key = {r["key"]: i for i, r in enumerate(rows)}
    _require(len(by_key) == length, "Duplicate residue keys in token map")
    for i, row in enumerate(rows):
        name = row["resname"]
        _require(name in AA3 and int(sequence[i]) == token_to_idx[REFERENCE.get(name, name)],
                 f"Canonical/background reference mismatch at {row['key']}")
        _require(row.get("token_index", i) == i and row.get("aa", AA3[name]) == AA3[name], "Token identity/order mismatch")
    positions = [by_key[k] for k in keys if k in by_key and AA3[rows[by_key[k]]["resname"]] in residue_types]
    current = sequence.copy()
    for position in positions:
        residue = AA3[rows[position]["resname"]]
        current[position] = token_to_idx[TOKENS_BY_RESIDUE[residue][1]]
    ii, kk = np.indices(eidx.shape)
    # Every directed entry once, including incoming edges to selected centres.
    affected = np.isin(ii, positions) | np.isin(eidx, positions)
    ii, kk = ii[affected], kk[affected]
    jj = eidx[ii, kk]
    old = table[ii, kk, sequence[ii], sequence[jj]].astype(np.float64)
    new = table[ii, kk, current[ii], current[jj]].astype(np.float64)
    differences = new - old
    gap = _finite(differences.sum(dtype=np.float64))
    if not pair_evidence:
        return gap
    axes = [dict(key=row["key"], aa=AA3[row["resname"]]) for row in rows]
    full_ii = np.arange(length)[:, None]
    high = _finite(table[full_ii, np.arange(neighbors), sequence[:, None], sequence[eidx]].sum(dtype=np.float64))
    return dict(
        gap=gap, high_energy=high, low_energy=_finite(high + gap), axes=axes,
        self_terms=[[int(i), float(value)] for i, j, value in zip(ii, jj, differences, strict=True) if i == j],
        directed_pairs=[[int(i), int(j), float(value)] for i, j, value in zip(ii, jj, differences, strict=True) if i != j],
        centers=[rows[i]["key"] for i in positions],
    )


def _context_identity(rows_by_system, local_residues, *, residue_types=("H",)):
    identities = [{r["key"]: r["resname"] for r in rows_by_system[s]} for s in SYSTEMS]
    _require(all(len(d) == len(rows_by_system[s]) for d, s in zip(identities, SYSTEMS)), "Duplicate context residue keys")
    c, a, b = identities
    _require(c and a and b and not a.keys() & b.keys() and c == {**a, **b}, "Context identity/partner partition mismatch")
    _require(set(local_residues) <= c.keys(), f"Mask keys absent from complex: {sorted(set(local_residues) - c.keys())}")
    return sorted(k for k in local_residues if AA3[c[k]] in residue_types)


def proton_endpoint_from_npz(directory, local_residues):
    """Read original benchmark tables; directory contains the three system dirs."""
    keys, rows_by_system, gaps = _mask(local_residues), {}, {}
    for system in SYSTEMS:
        root = Path(directory) / system
        mapping = json.loads((root / "token_map.json").read_text())
        rows_by_system[system] = mapping["residues"]
        with np.load(root / "raw.npz", allow_pickle=False) as raw:
            gaps[system] = proton_table_gap(raw["etab"], raw["E_idx"], raw["S"],
                                          mapping["residues"], mapping["token_to_idx"], keys)
    centres = _context_identity(rows_by_system, keys)
    return {"proton": _finite(math.fsum((gaps["complex"], -gaps["partner_a"], -gaps["partner_b"]))),
            "system_gaps": gaps, "centres": centres}


def rosetta_endpoint_from_poses(poses, scorefxn, local_residues):
    """Read-only numerical scoring of already installed S/P poses; never relaxes.

    Caller supplies ref2015/e_pH=0 scorefxn and PyRosetta poses. This pure readout
    does not install states, reset RNG, or change global options.
    """
    import pyrosetta

    _require(set(poses) == {"S", "P"} and all(set(p) == set(SYSTEMS) for p in poses.values()), "Incomplete saved pose endpoints")
    _require(float(scorefxn.get_weight(pyrosetta.rosetta.core.scoring.e_pH)) == 0.0, "e_pH must be zero")
    keys = _mask(local_residues)
    for state in ("S", "P"):
        rows = {system: _pose_rows(poses[state][system]) for system in SYSTEMS}
        centres = _context_identity(rows, keys)
        for system in SYSTEMS:
            _require(rows[system] == _pose_rows(poses["S"][system]), "S/P residue inventories or sequences differ")
            for i, row in enumerate(rows[system], 1):
                if row["resname"] == "HIS":
                    expected = "HIS_P" if state == "P" and row["key"] in centres else "HIS"
                    _require(poses[state][system].residue(i).type().base_name() == expected,
                             f"Saved endpoint chemistry mismatch at {state}/{system}/{row['key']}")
    total, electrostatic = {}, {}
    for state in ("S", "P"):
        total[state], electrostatic[state] = {}, {}
        for system in SYSTEMS:
            pose = poses[state][system]
            total[state][system] = _finite(scorefxn(pose))
            electrostatic[state][system] = _finite(pose.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_elec])
    return {"rosetta": endpoint_difference(total), "fa_elec": endpoint_difference(electrostatic),
            "system_scores": {"rosetta": total, "fa_elec": electrostatic}}


def _run_worker(request, python_bin, evidence_dir=None):
    from contextlib import nullcontext
    from astrolabe.structure_processors.propka_runtime import endpoint_worker_env

    kind = request["kind"]
    env = endpoint_worker_env(kind)
    if kind in {"proton", "design"}:
        # These settings belong to the isolated worker, including native
        # feature preparation and its HBPLUS subprocesses.
        env.update(HBPLUS_PATH=str(request["proton_config"]["hbplus_bin"]),
                   EV6_HIS_PROB_THR="0.30", EV6_ACID_PROB_THR="0.06")
    workspace = (tempfile.TemporaryDirectory(prefix="astrolabe-ph-endpoint-")
                 if evidence_dir is None else nullcontext(evidence_dir))
    with workspace as directory:
        root = Path(directory).absolute()
        source = root / "request.json"
        with source.open("x") as stream:
            json.dump(request, stream, allow_nan=False, indent=2)
        proc = subprocess.run([str(python_bin), "-B", str(Path(__file__).resolve()),
                               str(source), str(root / "result.json")],
                              cwd=root, env=env, capture_output=True, text=True)
        if evidence_dir is not None:
            (root / "stdout.log").write_text(proc.stdout)
            (root / "stderr.log").write_text(proc.stderr)
        if proc.returncode:
            path = root / "worker_failure.json"
            diagnostic = json.loads(path.read_text()) if path.is_file() else {}
            detail = diagnostic.get("error") or proc.stderr[-12000:] or proc.stdout[-2000:]
            raise RuntimeError(f"{kind} worker exited {proc.returncode}: {detail}")
        return json.loads((root / "result.json").read_text())


def read_saved_rosetta_endpoints(paths, local_residues):
    """Fresh CPU subprocess reads existing poses; no state install or packing."""
    request = {"kind": "rosetta", "local_residues": _mask(local_residues), "paths": {s: {k: str(Path(p).resolve()) for k, p in v.items()}
                                               for s, v in paths.items()}}
    return _run_worker(request, sys.executable)


def _prepare_original(path, binder_chains, target_chains, local_residues, root, *, strict_partition=False,
                      sequence_context=False):
    # Runs inside the isolated endpoint worker, which intentionally has no
    # Astrolabe installation or shared structure cache. The strict
    # PERMISSIVE=False parser contract is preserved here; the main-process
    # readers apply wait_for_path before binding the source bytes.
    from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Select

    parser = MMCIFParser(QUIET=True) if Path(path).suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True, PERMISSIVE=False)
    structure = parser.get_structure("original", str(path))
    _require(len(structure) == 1, "Endpoint requires exactly one structural model")
    selected = set(binder_chains) | set(target_chains)
    actual = {c.id for c in structure[0]}
    _require(selected <= actual, f"Selected chain missing from structure: {sorted(selected - actual)}")
    if strict_partition:
        _require(actual == selected, f"Chains absent from binder/target partition: {sorted(actual - selected)}")
    rows = []
    for chain in structure[0]:
        if chain.id not in selected:
            continue
        _require(len(chain.id) == 1 and chain.id.strip(), "PDB endpoint worker requires one-character chain IDs")
        for residue in chain:
            name = residue.resname
            _require(name in AA3 and residue.id[0] == " ", f"Noncanonical selected residue: {chain.id}:{residue.id}")
            _require(all(a in residue for a in ("N", "CA", "C", "O")), "Selected residue lacks backbone atoms")
            for atom in residue.get_unpacked_list():
                _require(not atom.altloc.strip(), "Resolve alternate conformers explicitly before endpoint scoring")
                _require(np.isfinite(atom.coord).all() and atom.occupancy is not None
                         and 0 < atom.occupancy <= 1, "Invalid coordinate/occupancy")
            rows.append({"key": f"{chain.id}:{residue.id[1]}{residue.id[2].strip()}", "resname": name,
                         "aa": AA3[name], "chain_id": chain.id})
    if sequence_context:
        _require(rows and set(local_residues) <= {r["key"] for r in rows},
                 "Empty sequence context or local residue key missing from structure")
        rows_by_system = {"complex": rows}
    else:
        rows_by_system = {s: [r for r in rows if s == "complex" or r["chain_id"] in
                             (binder_chains if s == "partner_a" else target_chains)] for s in SYSTEMS}
        _context_identity(rows_by_system, local_residues)
    paths = {}
    for system in rows_by_system:
        chains = {r["chain_id"] for r in rows_by_system[system]}
        class KeepChains(Select):
            def accept_chain(self, chain):
                return chain.id in chains
        path_out = root / f"{system}.pdb"
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(path_out), KeepChains())
        paths[system] = str(path_out)
    return paths, rows_by_system


def _pose_rows(pose):
    info = pose.pdb_info()
    rows = [{"key": f"{info.chain(i)}:{info.number(i)}{info.icode(i).strip()}",
             "resname": next((n for n, aa in AA3.items() if aa == pose.residue(i).name1()), "UNK")}
            for i in range(1, pose.total_residue() + 1)]
    _require(len({r["key"] for r in rows}) == len(rows), "Duplicate pose residue keys")
    _require(all(r["resname"] in AA3 for r in rows), "Noncanonical pose identity")
    return rows


def _set_state(pose, positions, state, ros):
    # rev49 wrapper of rev27: idealize new H, then restore ALL common atoms.
    for pos in positions:
        old = pose.residue(pos)
        coords = {old.atom_name(a).strip(): tuple(old.xyz(a)) for a in range(1, old.natoms() + 1)}
        ros.protocols.simple_moves.MutateResidue(pos, state).apply(pose)
        new = pose.residue(pos)
        for a in range(1, new.nheavyatoms() + 1):
            pose.set_xyz(ros.core.id.AtomID(a, pos), ros.numeric.xyzVector_double_t(*coords[new.atom_name(a).strip()]))
        ros.core.conformation.idealize_hydrogens(pose.conformation().residue(pos), pose.conformation())
        for name, xyz in coords.items():
            if new.has(name):
                pose.set_xyz(ros.core.id.AtomID(new.atom_index(name), pos), ros.numeric.xyzVector_double_t(*xyz))


def _local_rearrange(pose, sf, local, ros):
    # Exact archived rev27 protocol used by frozen rev49/50 (no global repack).
    task = ros.core.pack.task.TaskFactory.create_packer_task(pose)
    task.restrict_to_repacking()
    local = set(local)
    for i in range(1, pose.total_residue() + 1):
        rt = task.nonconst_residue_task(i)
        if i not in local:
            rt.prevent_repacking()
            continue
        base = pose.residue(i).type().base_name()
        keep = ros.utility.vector1_std_string()
        keep.append(base)
        rt.restrict_restypes(keep)
        if pose.residue(i).name1() == "H":
            rt.or_fix_his_tautomer(True)
        rt.or_include_current(True)
        rt.or_ex1(True)
        rt.or_ex2(True)
        _require({x.base_name() for x in rt.allowed_residue_types()} == {base}, "Packing changed allowed chemistry")
    if local:
        ros.protocols.minimization_packing.PackRotamersMover(sf, task).apply(pose)
        mm = ros.core.kinematics.MoveMap()
        mm.set_bb(False)
        mm.set_chi(False)
        mm.set_jump(False)
        for i in local:
            mm.set_chi(i, True)
        minimum = ros.protocols.minimization_packing.MinMover(mm, sf, "lbfgs_armijo_nonmonotone", 0.001, True)
        minimum.max_iter(100)
        minimum.apply(pose)


def _init_endpoint_rosetta(*, ph_mode):
    import pyrosetta
    ros = pyrosetta.rosetta
    _require(not ros.basic.was_init_called(), "Endpoint worker requires a fresh Rosetta process")
    booleans = {"in:no_fconfig": True, "in:ignore_unrecognized_res": False,
                "run:ignore_zero_occupancy": False, "in:file:load_PDB_components": False,
                "in:missing_density_to_jump": True, "in:detect_disulf": True, "in:obey_ssbond": False,
                "packing:no_optH": True, "packing:flip_HNQ": False, "packing:pack_missing_sidechains": False,
                "run:constant_seed": True, "run:interactive": True,
                "pH:pH_mode": ph_mode, "pH:keep_input_protonation_state": ph_mode}
    for name in ("beta", "beta_cart", "beta_jan25", "beta_jan25_cart", "beta_nov16", "beta_nov16_cart",
                 "beta_july15", "beta_july15_cart", "gen_potential"):
        booleans[f"corrections:{name}"] = False
    pyrosetta.init("-score:weights ref2015 -multithreading:total_threads 1 "
                   "-multithreading:interaction_graph_threads 1 -mute all "
                   + " ".join(f"-{k} {str(v).lower()}" for k, v in booleans.items()))
    _require(all(ros.basic.options.get_boolean_option(k) == v for k, v in booleans.items()), "Rosetta flag mismatch")
    return pyrosetta


def _rosetta_worker(request):
    pyrosetta = _init_endpoint_rosetta(ph_mode=True)
    ros = pyrosetta.rosetta
    sf = pyrosetta.create_score_function("ref2015")
    sf.set_weight(ros.core.scoring.e_pH, 0.0)
    if "paths" in request:
        poses = {state: {system: pyrosetta.pose_from_pdb(request["paths"][state][system]) for system in SYSTEMS}
                 for state in ("S", "P")}
        _context_identity({s: _pose_rows(poses["S"][s]) for s in SYSTEMS}, ())
        _require(all(_pose_rows(poses['S'][s]) == _pose_rows(poses['P'][s]) for s in SYSTEMS), "Saved endpoint sequences differ")
        return rosetta_endpoint_from_poses(poses, sf, request["local_residues"])
    root = Path.cwd()
    paths, rows = _prepare_original(request["path"], request["binder_chains"], request["target_chains"], request["local_residues"], root)
    base = pyrosetta.pose_from_pdb(paths["complex"])
    _require(_pose_rows(base) == [{k: r[k] for k in ("key", "resname")} for r in rows["complex"]], "Rosetta import changed identity")
    info = base.pdb_info()
    cysteines = [i for i in range(1, base.total_residue() + 1) if base.residue(i).name1() == "C"]
    for offset, i in enumerate(cysteines):
        for j in cysteines[offset + 1:]:
            if ros.core.conformation.is_disulfide_bond(base.conformation(), i, j):
                _require((info.chain(i) in request['binder_chains']) == (info.chain(j) in request['binder_chains']), "Cross-partner disulfide cannot be separated")
    his = [i for i in range(1, base.total_residue() + 1) if base.residue(i).name1() == "H"]
    _set_state(base, his, "HIS", ros)
    keys = [r["key"] for r in rows["complex"]]
    centres = [i for i in his if keys[i - 1] in request["local_residues"]]
    poses = {}
    for state in ("S", "P"):
        bound = base.clone()
        _set_state(bound, centres, "HIS_P" if state == "P" else "HIS", ros)
        poses[state] = {"complex": bound}
        for system, keep in (("partner_a", request["binder_chains"]), ("partner_b", request["target_chains"])):
            free = bound.clone()  # independent free starts from RAW endpoint bound
            blocks = []
            for i in range(1, free.total_residue() + 1):
                if free.pdb_info().chain(i) not in keep:
                    if blocks and i == blocks[-1][1] + 1:
                        blocks[-1][1] = i
                    else:
                        blocks.append([i, i])
            for first, last in reversed(blocks):
                free.delete_residue_range_slow(first, last)
            poses[state][system] = free
        for system, pose in poses[state].items():
            original_rows = _pose_rows(pose)
            local = [i + 1 for i, r in enumerate(original_rows) if r["key"] in request["local_residues"]]
            frozen = {(i, a): tuple(pose.residue(i).xyz(a)) for i in range(1, pose.total_residue() + 1)
                      for a in range(1, pose.residue(i).natoms() + 1)
                      if i not in local or pose.residue(i).atom_is_backbone(a)}
            types = [pose.residue(i).name() for i in range(1, pose.total_residue() + 1)]
            tree = str(pose.fold_tree())
            ros.numeric.random.rg().set_seed(request["seed"])
            for _ in range(2):
                _local_rearrange(pose, sf, local, ros)
                _require(types == [pose.residue(i).name() for i in range(1, pose.total_residue() + 1)]
                         and original_rows == _pose_rows(pose) and tree == str(pose.fold_tree()), "Relaxation changed identity/chemistry/fold tree")
                _require(all(math.dist(xyz, tuple(pose.residue(i).xyz(a))) <= 1e-6 for (i, a), xyz in frozen.items()), "Relaxation moved fixed atoms")
    result = rosetta_endpoint_from_poses(poses, sf, request["local_residues"])
    result["centres"] = [keys[i - 1] for i in centres]
    result["packing_seed"] = request["seed"]
    result["pyrosetta_version"] = pyrosetta.version()
    return result


def _init_endpoint_proton(cfg):
    repo = Path(cfg["repo_path"])
    sys.path[:0] = [str(repo / "foundry/src"), str(repo / "foundry/models/mpnn/src")]
    import torch
    from mpnn.potts_inference import load_model, _resolve_device
    from mpnn.transforms.feature_aggregation.token_encodings import POTTS_MPNN_V6_TOKEN_ENCODING

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    _require(str(_resolve_device()) == "cpu", "Endpoint Proton must run on CPU")
    checkpoint = Path(cfg["checkpoint_path"])
    _require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() == CHECKPOINT_SHA256, "Not the frozen benchmark checkpoint")
    encoding = POTTS_MPNN_V6_TOKEN_ENCODING.token_to_idx
    _require(encoding == {t: i for i, t in enumerate(TOKENS)}, "Unexpected Proton V30 encoding")
    return load_model(checkpoint, extended_vocab="v6"), encoding


def _proton_features(path, rows, encoding, seed):
    import random
    import torch
    from atomworks.ml.utils.token import get_token_starts
    from mpnn.potts_inference import prepare_potts_input

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch = prepare_potts_input(path, extended_vocab="v6", structure_noise=0.0,
                                deterministic=True, protonation_seed=seed)
    features = batch["network_input"]["input_features"]
    starts = get_token_starts(batch["atom_array"])
    processed = [{"key": f"{a.chain_id}:{a.res_id}{str(a.ins_code).strip()}", "resname": str(a.res_name)}
                 for a in batch["atom_array"][starts]]
    expected = [{k: r[k] for k in ("key", "resname")} for r in rows]
    _require(processed == expected and features["S"].shape == (1, len(expected))
             and bool(features["residue_mask"].all()), "Proton preparation changed residue identity/order/mask")
    native = features["S"][0].detach().cpu().numpy()
    _require([TOKENS[int(t)].split("-")[0] for t in native] == [r["resname"] for r in expected],
             "Native Proton canonical sequence changed")
    sequence = torch.tensor([encoding[REFERENCE.get(r["resname"], r["resname"])] for r in processed],
                            dtype=torch.long)
    features["S"] = sequence[None].clone()
    return features, sequence, processed


def _proton_worker(request):
    import torch

    sequence_context = request.get("scope") == "sequence"
    keys = request["local_residues"] or ()
    paths, rows = _prepare_original(request["path"], request["binder_chains"], request["target_chains"],
                                    keys, Path.cwd(), sequence_context=sequence_context)
    if sequence_context and request["local_residues"] is None:
        keys = [row["key"] for row in rows["complex"]]
    model, encoding = _init_endpoint_proton(request["proton_config"])
    gaps = {}
    for system in paths:
        features, sequence, processed = _proton_features(paths[system], rows[system], encoding, seed=0)
        with torch.inference_mode():
            table, eidx = model.run_potts_encoder(features)
        _require(torch.equal(features['S'], sequence[None]), "Encoder changed reference tokens")
        gaps[system] = proton_table_gap(table[0].cpu().numpy(), eidx[0].cpu().numpy(), sequence.numpy(),
                                        processed, encoding, keys,
                                        residue_types=request.get("residue_types", ("H",)),
                                        pair_evidence=sequence_context)
    if sequence_context:
        return gaps["complex"]
    centres = _context_identity(rows, request["local_residues"], residue_types=request.get("residue_types", ("H",)))
    return {"proton": _finite(math.fsum((gaps['complex'], -gaps['partner_a'], -gaps['partner_b']))),
            "system_gaps": gaps, "centres": centres}


def _proton_design_worker(request):
    import torch

    design = request["design"]
    paths, rows = _prepare_original(request["path"], request["binder_chains"], request["target_chains"],
                                    request["local_residues"], Path.cwd())
    model, encoding = _init_endpoint_proton(request["proton_config"])
    rows = rows["complex"]
    features, reference, _ = _proton_features(paths["complex"], rows, encoding, design["seed"])
    mutable = torch.tensor([r["key"] in design["mutable_residues"] for r in rows], dtype=torch.bool)
    allowed_aas = set(design["allowed_aas"])
    valid = torch.tensor([AA3.get(t.split("-")[0]) in allowed_aas for t in TOKENS])
    # Apply the installed model's native unknown-token exclusions on top of the
    # requested canonical alphabet; keep the model's permitted H/D/E states.
    valid[list(model.unknown_token_indices)] = False
    choices = valid.nonzero(as_tuple=True)[0]
    _require(choices.numel() > 0 and int(mutable.sum()) == len(design["mutable_residues"]),
             "Empty token set or incomplete native design-mask projection")
    torch.manual_seed(design["seed"])
    start = reference.repeat(design["num_samples"], 1)
    start[:, mutable] = choices[torch.randint(choices.numel(), (len(start), int(mutable.sum())))]
    with torch.inference_mode():
        features["designed_residue_mask"] = mutable[None].clone()
        table, edges = model.run_potts_encoder(features)
        _require(torch.equal(features["designed_residue_mask"], mutable[None]),
                 "Proton encoder changed the declared design mask")
        sampled, energies = model.potts_gibbs_optimize(
            table, edges, start, mutable, temperature=design["temperature"],
            max_iters=design["sweeps"], convergence_mode=False, valid_aa_mask=valid)
    _require(sampled.shape == start.shape and torch.equal(sampled[:, ~mutable], start[:, ~mutable])
             and bool(valid[sampled[:, mutable]].all()), "Proton sampler changed fixed positions or produced invalid tokens")
    samples = []
    for initial, sample, energy in zip(start.tolist(), sampled.tolist(), energies.tolist(), strict=True):
        seqs = {chain: "".join(AA3[TOKENS[token].split("-")[0]]
                               for r, token in zip(rows, sample) if r["chain_id"] == chain)
                for chain in request["binder_chains"] + request["target_chains"]}
        samples.append(dict(sequences=seqs, token_initial=[TOKENS[t] for t in initial],
                            token_sampled=[TOKENS[t] for t in sample], native_design_energy=_finite(energy)))
    return dict(samples=samples, native_sampler="PottsMPNN.potts_gibbs_optimize",
                token_order=[r["key"] for r in rows], allowed_tokens=[TOKENS[i] for i in choices.tolist()],
                conditioning="canonical input reference before encoding; random mutable init; fixed Gibbs sweeps")


def _thread_worker(request):
    """Thread on the Rosetta pose, then export only changed/rebuilt sidechains."""
    from Bio.PDB import PDBIO, PDBParser

    pyrosetta = _init_endpoint_rosetta(ph_mode=False)
    ros = pyrosetta.rosetta
    paths, rows = _prepare_original(request["path"], request["binder_chains"], request["target_chains"],
                                    request["local_residues"], Path.cwd())
    source_rows = rows["complex"]
    expected = request["thread_residues"]
    _require(list(expected) == [r["key"] for r in source_rows], "Threading request changed residue order")
    path = paths["complex"]
    parser = PDBParser(QUIET=True, PERMISSIVE=False)
    source = parser.get_structure("source", path)
    source_residues = list(source.get_residues())
    pose = pyrosetta.pose_from_pdb(path)
    _require(_pose_rows(pose) == [{k: r[k] for k in ("key", "resname")} for r in source_rows],
             "Rosetta threading import changed residue inventory/identity")
    inverse = {aa: name for name, aa in AA3.items()}
    ros.numeric.random.rg().set_seed(request["seed"])
    changed = {}
    cysteines = [i for i, r in enumerate(source_rows, 1) if r["aa"] == "C"]
    for i, row in enumerate(source_rows, 1):
        key = row["key"]
        aa = expected[key]
        if aa == row["aa"]:
            continue
        if row["aa"] == "C":
            _require(not any(j != i and ros.core.conformation.is_disulfide_bond(pose.conformation(), i, j)
                             for j in cysteines), f"Threading cannot replace a disulfide-linked residue: {key}")
        mover = ros.protocols.simple_moves.SimpleThreadingMover(aa, i)
        mover.set_pack_neighbors(False)
        mover.set_pack_rounds(0)
        mover.apply(pose)
        changed[key] = {"before": row["aa"], "after": aa}
    final_rows = [dict(key=key, resname=inverse[aa]) for key, aa in expected.items()]
    _require(_pose_rows(pose) == final_rows, "Threading changed a fixed residue or failed to install the requested sequence")
    # Rosetta import can complete atoms. Preserve the original atom records outside
    # the edited sites; at edited sites preserve input N/CA/C/O/OXT exactly.
    # A design may explicitly rebuild missing heavy sidechain atoms at mutable sites.
    with tempfile.TemporaryDirectory() as directory:
        pdb = str(Path(directory) / "threaded.pdb")
        pose.dump_pdb(pdb)
        threaded = parser.get_structure("rosetta", pdb)
    backbone = {"N", "CA", "C", "O", "OXT"}
    rebuild = set(request["rebuild_missing_at"])
    rebuilt = []
    for row, old, new in zip(source_rows, source_residues, threaded.get_residues(), strict=True):
        key = row["key"]
        _require(old.id == new.id and old.parent.id == new.parent.id, f"Threading serialization changed PDB key {key}")
        sidechain = [a for a in new if a.name not in backbone and a.element not in {"H", "D"}]
        if key in changed:
            old.resname = new.resname
            for atom in list(old):
                if atom.name not in backbone:
                    old.detach_child(atom.id)
            for atom in sidechain:
                old.add(atom.copy())
        elif key in rebuild:
            missing = [atom for atom in sidechain if atom.id not in old]
            for atom in missing:
                old.add(atom.copy())
            if missing:
                rebuilt.append({"residue": key, "atoms": [a.name for a in missing]})
    writer = PDBIO()
    writer.set_structure(source)
    writer.save("threaded.pdb")
    return dict(changes=changed, rebuilt_missing_sidechains=rebuilt,
                protocol="Rosetta SimpleThreadingMover, no packing, original backbone and unedited atom records",
                pyrosetta_version=pyrosetta.version())


# Ported from the frozen R70 endpoint producer. The optimization cache and
# proposal scheduler are not part of this standalone posthoc calculation.
def _wyman_group_identity(group):
    """Immutable chemical identity, also valid for AVR's generic Group copies.

    Atom serials change on partner extraction; pKas, labels and iteration order
    are not identities. In particular, terminal GLU CD and OXT are distinct COO.
    """
    atom = group.atom
    return (str(atom.chain_id), int(atom.res_num), str(atom.icode).strip(),
            str(group.type), str(atom.res_name).strip(), str(atom.name).strip(),
            str(atom.element).strip(), str(atom.terminal or "sidechain"))


def _wyman_group_index(groups, context):
    indexed, duplicates = {}, {}
    for group in groups:
        identity = tuple(group["group_identity"])
        if identity in indexed:
            duplicates.setdefault(identity, [indexed[identity]]).append(group)
        else:
            indexed[identity] = group
    if duplicates:
        diagnostics = dict(context=context, collisions=[
            dict(group_identity=identity, groups=values) for identity, values in sorted(duplicates.items())])
        error = ValueError("Duplicate exact PROPKA chemical-group identity: "
                           + json.dumps(diagnostics, sort_keys=True, allow_nan=False))
        error.endpoint_diagnostics = diagnostics
        raise error
    return indexed


def _wyman_result(systems, residues, ph_window):
    c = _wyman_group_index(systems["complex"]["groups"], "complex")
    free_groups = systems["partner_a"]["groups"] + systems["partner_b"]["groups"]
    f = _wyman_group_index(free_groups, "free")
    matched = c.keys() & f.keys()
    low, high = ph_window
    ln10 = math.log(10.0)
    def integral(pka):
        return float((np.logaddexp(0., ln10*(pka-low)) - np.logaddexp(0., ln10*(pka-high)))/ln10)
    sites = [dict(key=c[key]["key"], group_type=c[key]["group_type"], group_identity=key,
                  pka_complex=c[key]["pka"], pka_free=f[key]["pka"],
                  contribution=integral(f[key]["pka"])-integral(c[key]["pka"]),
                  coupled_complex=c[key]["coupled_non_covalent_labels"],
                  coupled_free=f[key]["coupled_non_covalent_labels"]) for key in sorted(matched)]
    expected_type = {"D": "COO", "E": "COO", "H": "HIS", "K": "LYS", "R": "ARG", "C": "CYS", "Y": "TYR"}
    wanted = {(r["key"], expected_type[r["aa"]]) for r in residues["complex"]
              if r["aa"] in expected_type and r["key"] not in systems["complex"]["disulfides"]}
    # A matched terminal carboxyl cannot stand in for a missing D/E sidechain.
    sidechains = {(c[key]["key"], c[key]["group_type"]) for key in matched if key[-1] == "sidechain"}
    missing = sorted(wanted - sidechains)
    chains = {}
    for row in residues["complex"]:
        chains.setdefault(row["chain_id"], []).append(row["key"])
    expected_termini = {(keys[0], "N+", "N+") for keys in chains.values()}
    expected_termini |= {(keys[-1], "COO", "C-") for keys in chains.values()}
    termini = {(c[key]["key"], c[key]["group_type"], key[-1]) for key in matched}
    missing_termini = sorted(expected_termini - termini)
    warnings = {s: value["warnings"] for s, value in systems.items() if value["warnings"]}
    incomplete = bool(missing or missing_termini or c.keys() != f.keys())
    return dict(wyman=None if incomplete else _finite(math.fsum(site["contribution"] for site in sites)),
                status="failed" if incomplete else "partial" if warnings else "passed",
                missing_expected_sidechains=missing, missing_expected_termini=missing_termini,
                only_complex=sorted({(c[k]["key"], c[k]["group_type"]) for k in c.keys()-f.keys()}),
                only_free=sorted({(f[k]["key"], f[k]["group_type"]) for k in f.keys()-c.keys()}),
                only_complex_identities=sorted(c.keys()-f.keys()), only_free_identities=sorted(f.keys()-c.keys()),
                warnings=warnings, sites=sites, systems=systems, ph_window=[low, high],
                protocol="unrelaxed_heavy_atoms_independent_partners_PROPKA3.5.1_HH",
                formula="-integral_low^high(nH_complex-nH_free)dpH")


def _propka_run():
    from propka import run
    from importlib.metadata import version

    __import__("Bio.PDB")  # Worker also needs the structure parser when preparing the three systems.
    _require(version("propka") == "3.5.1", "Expected qualified PROPKA 3.5.1")
    return run


def _wyman_worker(request):
    """rev49 PROPKA/HH interface on explicitly UNRELAXED AF3 geometry."""
    import contextlib
    import logging

    propka_run = _propka_run()
    root = Path.cwd()
    paths, residues = _prepare_original(request["path"], request["binder_chains"],
                                        request["target_chains"], request["local_residues"], root)
    systems = {}
    system = None
    try:
        for system in SYSTEMS:
            path = Path(paths[system])
            # Same heavy-atom preparation as rev49; preserve all geometry, residue
            # identities and termini. No Rosetta, packing or minimization.
            lines = []
            for line in path.read_text().splitlines():
                if line.startswith(("ATOM  ", "HETATM")):
                    if line[76:78].strip() in ("H", "D") or line[12:16].strip().lstrip("0123456789").startswith("H"):
                        continue
                    lines.append(line[:54] + "  1.00" + line[60:])
                elif line.startswith(("TER", "END")):
                    lines.append(line)
            path.write_text("\n".join(lines) + "\n")
            output = root / system
            output.mkdir()
            logfile = output / "propka.log"
            with logfile.open("w") as handle, contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
                handler = logging.StreamHandler(handle)
                logging.getLogger().addHandler(handler)
                try:
                    os.chdir(output)
                    mol = propka_run.single(str(path), write_pka=True)
                finally:
                    os.chdir(root)
                    logging.getLogger().removeHandler(handler)
            groups, disulfides = [], []
            for g in mol.conformations["AVR"].groups:
                key = f"{g.atom.chain_id}:{g.atom.res_num}{str(getattr(g.atom, 'icode', '')).strip()}"
                if g.atom.cysteine_bridge:
                    disulfides.append(key)
                if g.titratable:
                    groups.append(dict(key=key, group_type=g.type, group_identity=_wyman_group_identity(g),
                                       anchor_atom=dict(name=g.atom.name, resname=g.atom.res_name,
                                                        terminal=g.atom.terminal, serial=g.atom.numb,
                                                        element=g.atom.element), pka=_finite(g.pka_value),
                                       model_pka=_finite(g.model_pka), buried=float(g.buried), label=g.label,
                                       coupled_non_covalent_labels=[a.label for a in g.non_covalently_coupled_groups]))
            log = logfile.read_text()
            systems[system] = dict(groups=groups, disulfides=sorted(set(disulfides)), log=log,
                                   warnings=[line for line in log.splitlines() if any(
                                       word in line for word in ("Missing atoms", "failed protonation", "has only"))])
        return _wyman_result(systems, residues, request["ph_window"])
    except Exception as error:
        diagnostics = dict(detail=getattr(error, "endpoint_diagnostics", {}), systems={
            name: dict(groups=value["groups"], disulfides=value["disulfides"],
                       log=value["log"][-12000:], log_chars=len(value["log"]),
                       warnings=value["warnings"])
            for name, value in systems.items()})
        logfile = root / system / "propka.log" if system else None
        if logfile is not None and logfile.exists():
            with logfile.open("rb") as handle:
                handle.seek(max(0, logfile.stat().st_size - 12000))
                diagnostics["last_log"] = dict(system=system, tail=handle.read().decode("utf-8", errors="replace"))
        error.endpoint_diagnostics = diagnostics
        raise


@lru_cache(maxsize=8)
def _live_cached(request_json, source_sha256):
    from astrolabe.evaluators.async_io import wait_for_path

    request = json.loads(request_json)
    wait_for_path(request["path"])
    _require(hashlib.sha256(Path(request['path']).read_bytes()).hexdigest() == source_sha256, "Source changed before scoring")
    if request["kind"] == "proton":
        python_bin = request["proton_config"]["python_bin"]
    elif request["kind"] == "wyman":
        python_bin = request["wyman_python"]
    else:
        python_bin = sys.executable
    result = _run_worker(request, python_bin)
    _require(hashlib.sha256(Path(request['path']).read_bytes()).hexdigest() == source_sha256, "Source changed while scoring")
    return json.dumps(result, allow_nan=False)



if __name__ == "__main__":
    if sys.argv[1:] == ["--check-propka"]:
        _propka_run()
        raise SystemExit(0)
    request = json.loads(Path(sys.argv[1]).read_text())
    workers = {"proton": _proton_worker, "rosetta": _rosetta_worker, "wyman": _wyman_worker,
               "design": _proton_design_worker, "thread": _thread_worker}
    output = Path(sys.argv[2])
    try:
        result = workers[request["kind"]](request)
        output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    except Exception as error:
        output.with_name("worker_failure.json").write_text(json.dumps(dict(
            error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(),
            diagnostics=getattr(error, "endpoint_diagnostics", {})), allow_nan=False, indent=2) + "\n")
        raise
    raise SystemExit(0)

from astrolabe.losses.base import loss_registry
from astrolabe.evaluators.pair_scores import PairScoreObservation, PairScoreRegistry


def _proton_runtime(proton_config):
    _require(proton_config is not None, "proton_config is required for live Proton")
    cfg = dict(proton_config)
    _require(set(cfg) == {"python_bin", "repo_path", "checkpoint_path", "hbplus_bin"},
             "proton_config requires exactly python_bin/repo_path/checkpoint_path/hbplus_bin")
    # Preserve the virtualenv entry path instead of resolving its symlink.
    cfg = {key: str(Path(value).expanduser().absolute() if key == "python_bin"
                    else Path(value).expanduser().resolve(strict=True)) for key, value in cfg.items()}
    _require(Path(cfg["python_bin"]).is_file(), "Proton python_bin does not exist")
    return cfg


def _validated_proton_residues(residues):
    _require(isinstance(residues, (list, tuple)) and residues
             and all(isinstance(residue, str) and residue in TOKENS_BY_RESIDUE for residue in residues),
             "residue_types must select H, D or E")
    return sorted(set(residues))


def _scored_centers(selector, context, assembly, chains):
    from astrolabe.structure_processors.ph_protocol import select_protein_residues

    if context is None:
        raise ValueError("A centre Selector requires the current evaluated structure and physical chain context")
    selected = select_protein_residues(selector, context, assembly)
    keys = [f"{chain.name}:{number}{insertion}" for chain, _, number, insertion, identity in selected
            if chain.name in chains and identity in TOKENS_BY_RESIDUE]
    if not keys:
        raise ValueError(f"{assembly}: centre Selector found no H/D/E on the declared chains")
    return _mask(keys)


def _proton_sequence(path, *, chains, proton_config, local_residues=None, residue_types=("H",)):
    _require(not isinstance(chains, str) and chains and all(isinstance(c, str) and len(c) == 1 and c.strip()
                                                           for c in chains) and len(set(chains)) == len(chains),
             "Proton sequence scoring requires distinct physical chain IDs")
    keys = None if local_residues is None else _mask(local_residues)
    from astrolabe.evaluators.async_io import wait_for_path

    wait_for_path(path)
    path = Path(path).resolve(strict=True)
    request = dict(kind="proton", scope="sequence", path=str(path), binder_chains=list(chains),
                   target_chains=[], local_residues=keys, residue_types=_validated_proton_residues(residue_types),
                   proton_config=_proton_runtime(proton_config))
    return json.loads(_live_cached(json.dumps(request, sort_keys=True, allow_nan=False),
                                   hashlib.sha256(path.read_bytes()).hexdigest()))


@PairScoreRegistry.register("proton_state_gap")
def _proton_pair_scores(path, **options):
    response = _proton_sequence(path, **options)
    return PairScoreObservation(
        residues=tuple((row["key"], row["aa"]) for row in response["axes"]),
        pairs=tuple((i, j, _finite(delta)) for i, j, delta in response["directed_pairs"]),
        units="model_energy",
    )


@loss_registry.register(
    name="proton_state_gap",
    description="Proton low-minus-high model energy on one fixed sequence context, without partner subtraction",
    required_params=["chains", "proton_config"],
    optional_params=["local_residues", "residue_types", "selector"],
    supports_oligomer_specific=True,
    result_scope="object",
    unit="model_energy",
    thread_safe=False,
)
def proton_state_gap(eval_result, chains, proton_config, local_residues=None, residue_types=("H",),
                     selector=None, selector_context=None):
    if selector is not None and local_residues is not None:
        raise ValueError("Use either selector or local_residues for a Proton state gap")
    return {name: _finite(_proton_sequence(
        eval_result.artifacts.structures[name], chains=chains, proton_config=proton_config,
        local_residues=(_scored_centers(selector, selector_context, name, chains)
                        if selector is not None else local_residues),
        residue_types=residue_types,
    )["gap"]) for name in eval_result.names}


@loss_registry.register(
    name="ph_binding_endpoint",
    description="Raw local-His endpoint binding difference P-S or a PROPKA/Wyman pH-window integral",
    required_params=["metric", "binder_chains", "target_chains"],
    optional_params=["seed", "proton_config", "wyman_python", "ph_window", "residue_types", "local_residues", "selector"],
    supports_oligomer_specific=True,
    result_scope="object",
    thread_safe=False,
    # The metric selects Rosetta scores, learned energies or a Wyman integral.
)
def ph_binding_endpoint(eval_result, metric, binder_chains, target_chains, local_residues=None,
                        seed=0, proton_config=None, wyman_python=None, ph_window=None, residue_types=None,
                        selector=None, selector_context=None):
    """Native raw producer; return {oligomer_name: finite scalar} for LossEngine."""
    _require(metric in {"proton", "rosetta", "fa_elec", "wyman"},
             "metric must be proton, rosetta, fa_elec, or wyman")
    _require(not isinstance(binder_chains, str) and not isinstance(target_chains, str), "Use explicit chain lists")
    binder, target = list(binder_chains), list(target_chains)
    _require(binder and target and all(isinstance(c, str) and len(c) == 1 and c.strip() for c in binder + target)
             and len(set(binder + target)) == len(binder + target), "Partner chains must be nonempty, unique and disjoint")
    _require((selector is None) != (local_residues is None), "Supply exactly one of local_residues or selector")
    fixed_keys = _mask(local_residues) if selector is None else None
    from astrolabe.structure_processors.ph_protocol import endpoint_rosetta_seed, parse_ph_window, propka_python_path

    seed = endpoint_rosetta_seed(seed)
    cfg = None
    wyman = {}
    if metric == "wyman":
        wyman = {"wyman_python": propka_python_path(wyman_python), "ph_window": parse_ph_window(ph_window)}
    elif wyman_python is not None or ph_window is not None:
        raise ValueError("wyman_python and ph_window apply only to the Wyman metric")
    if metric == 'proton':
        cfg = _proton_runtime(proton_config)
    proton = {}
    if residue_types is not None:
        _require(metric == "proton", "residue_types applies only to the Proton endpoint metric")
        proton = {"residue_types": _validated_proton_residues(residue_types)}
    result = {}
    for name in eval_result.names:
        keys = (fixed_keys if selector is None else
                _scored_centers(selector, selector_context, name, set(binder + target)))
        from astrolabe.evaluators.async_io import wait_for_path

        structure_path = eval_result.artifacts.structures[name]
        wait_for_path(structure_path)
        path = Path(structure_path).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        kind = metric if metric in {"proton", "wyman"} else "rosetta"
        request = dict(kind=kind, path=str(path),
                       binder_chains=binder, target_chains=target, local_residues=keys,
                       seed=seed, proton_config=cfg, **wyman, **proton)
        request_json = json.dumps(request, sort_keys=True, allow_nan=False)
        values = json.loads(_live_cached(request_json, digest))
        if kind == "wyman" and values["status"] == "failed":
            raise ValueError(f"{name}: Wyman lacks matching PROPKA groups; no zero imputation")
        if kind == "wyman" and values["status"] == "partial":
            logging.getLogger(__name__).warning("Wyman for %s includes PROPKA warnings: %s", name, values["warnings"])
        result[name] = _finite(values[metric])
    return result
