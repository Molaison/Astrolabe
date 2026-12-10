"""Bounded local motif composition within the existing mutation budget.

Nodes are fixed-backbone rotamers. Hard compatibility and partner obligations
prune the local graph; target coverage and C_score are selection heuristics.
The Trial still owns RNG seeds, sequence deduplication and acceptance.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random

import numpy as np

from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.mutators.vdm_geometry import RADII, DEFAULTS


MAX_GRAPH_VISITS = 8192
MAX_REPAIR_SITES = 4


@dataclass
class RepairChoice:
    sequence: str
    selected: list
    telemetry: dict


class RepairGraph:
    """Sparse compatibility cache and forward checking over natural motifs."""

    def __init__(self, nodes, sequence, positions, *, clash, ligand_chain):
        self.sequence = sequence
        self.positions = dict(positions)
        self.clash = clash
        self.ligand_chain = ligand_chain
        self.nodes = {}
        self.rows = {}
        self.sites = {}
        self.compatibility = {}
        self.target_sets = {}
        self.voxel_sets = {}
        self.edit_cost = {}
        self.geometry_cost = {}
        self.scale = DEFAULTS["clash_radius_scale"]
        for node in nodes:
            identifier, pos = node["node_id"], node["position"]
            if identifier in self.nodes:
                raise ValueError(f"Duplicate pocket repair node: {identifier}")
            if (self.positions.get(node["residue_number"]) != pos
                    or sequence[pos] != node["original_residue_type"]):
                raise ValueError("Pocket repair node escapes the current parent/mutable mask")
            aa = node["residue_type"]
            if aa not in "ACDEFGHIKLMNPQRSTVWY":
                raise ValueError("Pocket repair node has an unsupported amino acid")
            coordinates = node["coordinates"]
            names = tuple(sorted(coordinates))
            coords = np.asarray([coordinates[name] for name in names], dtype=float).reshape(-1, 3)
            radii = np.asarray([RADII[node["elements"][name]] for name in names])
            if not np.isfinite(coords).all():
                raise ValueError("Pocket repair node has nonfinite coordinates")
            source = node.get("source") or {}
            native_score = (source.get("template_c_score", source.get("placement", {}).get("template_c_score"))
                            if isinstance(source, dict) else None)
            if native_score is not None and not math.isfinite(native_score):
                raise ValueError("Pocket repair node has a nonfinite C_score")
            placement = {
                "position": pos, "residue_number": node["residue_number"],
                "from": sequence[pos], "to": aa, "placement_id": identifier,
                "placement_path": "repair-node:" + identifier, "source": source,
                "repair_action": node["action"], "target_ids": node.get("target_ids", []),
                "removed_target_ids": node.get("removed_target_ids", []),
                "template_c_score": native_score,
            }
            self.nodes[identifier] = node
            self.rows[identifier] = (placement, names, coords, radii)
            self.sites.setdefault(pos, []).append(identifier)
            self.target_sets[identifier] = frozenset(node.get("target_ids", ())) | frozenset(node.get("removed_target_ids", ()))
            self.voxel_sets[identifier] = frozenset(node.get("geometry", {}).get("filled_voxel_ids", ()))
            self.edit_cost[identifier] = int(aa != sequence[pos])
            self.geometry_cost[identifier] = int(node["action"] != "keep")
        self.active = self._arc_consistent()
        self.targets = {}
        for identifier in sorted(self.active):
            for target in sorted(self._targets(identifier)):
                self.targets.setdefault(target, []).append(identifier)

    def _targets(self, identifier):
        return self.target_sets[identifier]

    def _compatible(self, left, right):
        if left == right:
            return True
        key = (left, right) if left < right else (right, left)
        previous = self.compatibility.get(key)
        if previous is None:
            a, b = self.rows[left], self.rows[right]
            compatible = a[0]["position"] != b[0]["position"]
            if compatible and len(a[2]) and len(b[2]):
                distance2 = np.sum((a[2][:, None] - b[2]) ** 2, axis=-1)
                thresholds = self.scale * (a[3][:, None] + b[3])
                compatible = not np.any(distance2 < thresholds ** 2)
            self.compatibility[key] = bool(compatible)
            return bool(compatible)
        return previous

    def _site_support(self, site, active):
        return [key for key in sorted(self.sites.get(site, ())) if key in active
                and self.nodes[key]["action"] != "keep"]

    def _arc_consistent(self):
        active = set(self.nodes)
        while True:
            unsupported = set()
            for identifier in sorted(active):
                node = self.nodes[identifier]
                domains = [set(group) & active for group in node.get("required_partner_sets", ())]
                domains.extend(self._site_support(site, active)
                               for site in node.get("conditional_replacements", ()))
                if any(not any(key != identifier and self._compatible(identifier, key)
                               for key in sorted(domain)) for domain in domains):
                    unsupported.add(identifier)
            if not unsupported:
                return active
            active -= unsupported

    def _edits(self, selected):
        return sum(self.edit_cost[key] for key in selected.values())

    def _geometry_sites(self, selected):
        return sum(self.geometry_cost[key] for key in selected.values())

    def _viable(self, candidates, selected, budget):
        result = []
        edits = self._edits(selected)
        geometry_sites = self._geometry_sites(selected)
        for key in sorted(set(candidates) & self.active):
            node = self.nodes[key]
            pos = node["position"]
            if pos in selected:
                continue
            if (edits + self.edit_cost[key] > budget
                    or geometry_sites + self.geometry_cost[key] > MAX_REPAIR_SITES
                    or not all(self._compatible(key, previous) for previous in selected.values())):
                continue
            result.append(key)
        return result

    def _obligations(self, selected, goal, covered):
        installed = set(selected.values())
        domains = []
        if goal not in covered:
            domains.append(self.targets.get(goal, ()))
        for identifier in sorted(installed):
            node = self.nodes[identifier]
            for partners in node.get("required_partner_sets", ()):
                if not (installed - {identifier}).intersection(partners):
                    domains.append(partners)
            for site in node.get("conditional_replacements", ()):
                if site not in selected or self.nodes[selected[site]]["action"] == "keep":
                    domains.append(self._site_support(site, self.active))
        return domains

    def _weighted_order(self, domain, rng):
        scores = {key: self.rows[key][0]["template_c_score"] for key in domain}
        top = max((value for value in scores.values() if value is not None), default=0.)
        def key(identifier):
            score = scores[identifier]
            # Uniform for motifs without a comparable Designer C_score.
            weight = 1. if score is None else math.exp(max(-30., score - top))
            return -math.log(max(rng.random(), 1e-300)) / weight
        return sorted(domain, key=key)

    def draw(self, seed, *, budget, seen):
        if not budget or not self.targets:
            raise ProposalInfeasible("vdm_ligand_no_eligible_repairs", "No supported target repair in the current mask")
        rng = random.Random(seed)
        visited, terminal, rejected = set(), {}, Counter()
        visits, limited = 0, False
        goal_limit, goal_limited = MAX_GRAPH_VISITS, False
        goals = sorted(sorted(self.targets), key=lambda target: (len(self.targets[target]), rng.random(), target))

        def expand(selected, goal, covered, occupied_voxels):
            nonlocal visits, limited, goal_limited
            signature = (goal, tuple(sorted(selected.values())))
            if signature in visited:
                return
            if visits >= goal_limit:
                limited = True
                goal_limited = True
                return
            visited.add(signature)
            visits += 1
            obligations = self._obligations(selected, goal, covered)
            if obligations:
                domains = [self._viable(domain, selected, budget) for domain in obligations]
                if any(not domain for domain in domains):
                    rejected["mandatory_partner_without_support"] += 1
                    return
                domain = min(domains, key=len)
            else:
                designed = list(self.sequence)
                for pos, identifier in selected.items():
                    designed[pos] = self.nodes[identifier]["residue_type"]
                designed = "".join(designed)
                if designed != self.sequence and designed not in seen:
                    rank = (len(covered), len(occupied_voxels), -len(selected))
                    previous = terminal.get(designed)
                    ordered = sorted(selected.values())
                    if (previous is None or rank > previous[0]
                            or (rank == previous[0] and ordered < previous[1])):
                        rows = [self.rows[key] for key in selected.values()]
                        reason, displaced = self.clash(rows, self.ligand_chain)
                        if reason is None:
                            terminal[designed] = (rank, ordered, covered,
                                                  occupied_voxels, displaced)
                        else:
                            rejected[reason] += 1
                    else:
                        rejected["geometry_ranked_below_valid_same_sequence"] += 1
                elif designed in seen:
                    rejected["duplicate_sequence"] += 1
                # Compose additional independent repairs up to the live budget.
                if self._geometry_sites(selected) >= MAX_REPAIR_SITES:
                    return
                domain = self._viable(
                    (key for key in self.active if not self.target_sets[key].issubset(covered)
                     or not self.voxel_sets[key].issubset(occupied_voxels)),
                    selected, budget)
            for identifier in self._weighted_order(domain, rng):
                pos = self.nodes[identifier]["position"]
                selected[pos] = identifier
                voxels = self.voxel_sets[identifier]
                expand(selected, goal, covered | self._targets(identifier),
                       occupied_voxels | voxels)
                del selected[pos]
                if goal_limited:
                    break

        for goal_index, goal in enumerate(goals):
            # Reserve work for each supported target; a large rare-target
            # domain must not consume every draw before other repairs enter.
            goal_limit = visits + max(1, (MAX_GRAPH_VISITS - visits) // (len(goals) - goal_index))
            goal_limited = False
            expand({}, goal, set(), set())
            if visits >= MAX_GRAPH_VISITS:
                limited |= goal_index + 1 < len(goals)
                break
        if not terminal:
            reason = ("vdm_ligand_sampling_limit" if limited else "vdm_ligand_repair_space_exhausted")
            raise ProposalInfeasible(reason, "No unseen compatible sequence in the explored target repair graph")
        # Keep local-geometry variants until the sequence boundary above. A draw
        # remains one proposal; this is not best-of-N evaluator acceptance.
        desired = rng.randint(1, budget)
        choices = [seq for seq in terminal if sum(a != b for a, b in zip(seq, self.sequence)) == desired]
        if not choices:
            choices = list(terminal)
        choices = sorted(choices)
        weights = [sum(self.rows[key][0]["template_c_score"] or 0.
                       for key in terminal[seq][1]) for seq in choices]
        top = max(weights)
        designed = rng.choices(choices, weights=[math.exp(max(-30., value - top)) for value in weights])[0]
        _, identifiers, covered, occupied_voxels, displaced = terminal[designed]
        selected = [self.rows[key] for key in identifiers]
        telemetry = {
            "repair_nodes": len(self.nodes), "arc_consistent_nodes": len(self.active),
            "repair_graph_visits": visits, "repair_graph_limit": MAX_GRAPH_VISITS,
            "geometry_sites": sum(self.geometry_cost[key] for key in identifiers),
            "geometry_site_limit": MAX_REPAIR_SITES,
            "repair_graph_exhausted": not limited, "unique_supported_sequences": len(terminal),
            "target_ids_supported": sorted(covered), "rejected_draws": dict(rejected),
            "target_ids_with_feasible_sequences": sorted(set().union(*(value[2] for value in terminal.values()))),
            "occupied_original_void_voxels": len(occupied_voxels),
            "compatibility_pairs_checked": len(self.compatibility),
            "displaced_old_sidechain_contacts": [[a + 1, b + 1] for a, b in displaced],
            "selection_protocol": "target-support-forward-checking-v1",
            "native_motif_weight": "exp(sum of available Designer C_score); other nodes uniform",
            "same_sequence_geometry_rule": "most supported targets, then most occupied original void voxels, then fewest placed sites, within explored graph",
        }
        return RepairChoice(designed, selected, telemetry)
