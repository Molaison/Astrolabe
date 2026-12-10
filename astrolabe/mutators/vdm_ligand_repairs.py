"""Bind pocket diagnostics and motif composition to a frozen ligand-vdM parent."""
from __future__ import annotations

from contextlib import closing
import json
import time

from astrolabe.mutators.pocket_repair_search import RepairGraph


def _chemical_context(pool, features):
    ligand = next(residue for residue in pool.model[features["ligand_chain"]]
                  if residue.resname == features["ligand_ccd"])
    numbers = {pos: number for number, pos in features["residue_positions"].items()}
    bonds = []
    for bond in features["covalent_bonds"]:
        ends = [{"chain_id": chain, "resseq": (numbers[pos] if chain == features["receptor_chain"]
                                                else ligand.id[1]), "atom_name": atom}
                for chain, pos, atom in bond]
        bonds.append(dict(zip(("atom1", "atom2"), ends)))
    return dict(ligand_selection=(features["ligand_chain"], ligand.id[1], features["ligand_ccd"]),
                ligand_ccd=features["custom_ccd"], covalent_bonds=bonds)


def _ligand_placements(bank):
    with closing(bank.connect()) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(placements)")}
        order = "pos,sampling_key,path" if "sampling_key" in columns else "pos,path"
        for (atoms,) in connection.execute("SELECT atoms FROM placements ORDER BY " + order):
            placement, names, coords, _ = json.loads(atoms)
            placement = {**placement, "residue_type": placement["to"]}
            yield dict(placement=placement, atom_names=names, coordinates=coords)


def prepare_repair_graph(pool, features, library_path, *, index_cache=None, scan_workers=None):
    if pool.repair_graph is not None:
        return pool.repair_graph
    from astrolabe.mutators.pocket_repairs import build_repair_nodes
    from astrolabe.mutators.pocket_targets import diagnose_pocket, write_diagnosis

    started = time.perf_counter()
    diagnosis = diagnose_pocket(structure_path=pool.source, **_chemical_context(pool, features))
    destination = pool.placements.path.parent / "pocket-targets.json"
    write_diagnosis(diagnosis, destination)
    inventory = build_repair_nodes(
        structure_path=pool.source, binder_chain=features["receptor_chain"],
        mutable_positions=sorted(features["positions"].values()), diagnosis=diagnosis,
        library_path=library_path, protected_positions=sorted({pos for pos, _ in features["covalent_receptor_atoms"]}),
        ligand_placements=_ligand_placements(pool.placements), max_candidates=None,
        index_cache=index_cache, scan_workers=scan_workers,
    )
    nodes = [node for node in inventory["nodes"]
             if node["residue_type"] not in features["excluded_aas"]
             or node["residue_type"] == features["sequence"][node["position"]]]
    pool.repair_graph = RepairGraph(nodes, features["sequence"], features["positions"],
                                  clash=pool.clash, ligand_chain=features["ligand_chain"])
    pool.repair_metadata = {
        "parent_pocket_diagnosis": str(destination), "parent_pocket_targets": diagnosis["targets"],
        "repair_inventory": inventory["statistics"],
        "repair_phase_times": inventory["phase_times_cumulative_seconds"],
        "repair_pair_timings": [
            {"first_position": entry["first_site"]["position"],
             "options": entry["returned_options"], "index_load_seconds": entry["static_index_load_seconds"],
             "cache_origin": entry["index_cache_origin"],
             "statistics": entry["statistics"]}
            for entry in inventory["pair_searches"]
        ],
        "repair_inventory_exhausted": inventory["search_exhausted"],
        "excluded_identity_nodes": len(inventory["nodes"]) - len(nodes),
        "repair_preparation_seconds": time.perf_counter() - started,
    }
    pool.build_seconds += pool.repair_metadata["repair_preparation_seconds"]
    return pool.repair_graph


def repair_draw_factory(pool, features, library_path, budget, *, reused, index_cache=None, scan_workers=None):
    graph = prepare_repair_graph(pool, features, library_path, index_cache=index_cache, scan_workers=scan_workers)
    # Speculative reservations stay on this worker until controller dispatch.
    seen = set(pool.seen) | set(features.get("batch_reservations") or ())

    def draw(seed):
        nonlocal reused
        started = time.perf_counter()
        choice = graph.draw(seed, budget=budget, seen=seen)
        seen.add(choice.sequence)
        telemetry = {
            "geometry": "reused" if reused else "built",
            "geometry_seconds": 0. if reused else pool.build_seconds,
            "draw_seconds": time.perf_counter() - started, "draw_seed": seed,
            "parent_id": features["parent_id"], "source_structure": str(pool.source),
            "placement_bank": str(pool.placements.path), **pool.repair_metadata, **choice.telemetry,
            "target_geometry_status": "proposal support; full preview and RF3 per-sample diagnosis required",
        }
        reused = True
        return pool, choice.sequence, choice.selected, telemetry
    return draw
