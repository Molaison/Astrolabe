"""Geometric controls for motif composition, distinct from the real TMP15 run."""
import unittest
from unittest.mock import patch
from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.mutators.pocket_repair_search import RepairGraph


def node(identifier, position, *, targets=(), partners=(), replace=(), x=None,
         old="G", new="A", action="partner"):
    return dict(node_id=identifier, position=position, chain="A", residue_number=position + 1,
                original_residue_type=old, residue_type=new,
                coordinates={} if new == "G" else {"CB": [position * 10. if x is None else x, 0., 0.]},
                elements={} if new == "G" else {"CB": "C"}, action=action,
                target_ids=list(targets), removed_target_ids=[], required_partner_sets=list(partners),
                conditional_replacements=list(replace), source={}, geometry={})


def graph(nodes, sequence="GGG", clash=None):
    return RepairGraph(nodes, sequence, {i + 1: i for i in range(len(sequence))},
                       clash=clash or (lambda *_: (None, [])), ligand_chain="B")


class RepairGraphControls(unittest.TestCase):
    def test_same_identity_repacks_cannot_exceed_four_geometry_sites(self):
        nodes = [node('repack'+str(i), i, old='A', new='A', action='repack',
                      targets=['cavity:net_filling']) for i in range(5)]
        nodes += [node('edit', 5, targets=['repair'])]
        for i, record in enumerate(nodes):
            record['geometry']['filled_voxel_ids'] = [i]
        choice = graph(nodes, sequence='AAAAAG').draw(3, budget=1, seen=set())
        self.assertEqual(choice.sequence, 'AAAAAA')
        self.assertEqual(choice.telemetry['geometry_sites'], 4)
        self.assertEqual(len(choice.selected), 4)

    def test_bounded_work_retains_candidates_for_different_targets(self):
        nodes = [node('a'+str(i), i, targets=['one']) for i in range(2)]
        nodes += [node('b'+str(i), i+2, targets=['two']) for i in range(2)]
        with patch('astrolabe.mutators.pocket_repair_search.MAX_GRAPH_VISITS', 4):
            choice = graph(nodes, sequence='GGGG').draw(3, budget=1, seen=set())
        self.assertEqual(choice.telemetry['target_ids_with_feasible_sequences'], ['one', 'two'])
        self.assertFalse(choice.telemetry['repair_graph_exhausted'])

    def test_a_node_cannot_satisfy_its_own_partner_obligation(self):
        nodes = [node("centre", 0, targets=["repair"], partners=[["centre", "right"]]),
                 node("right", 1)]
        with self.assertRaises(ProposalInfeasible):
            graph(nodes).draw(3, budget=1, seen=set())
        self.assertEqual(graph(nodes).draw(3, budget=2, seen=set()).sequence, "AAG")

    def test_distinct_void_regions_allow_four_site_composition(self):
        nodes = [node(str(i), i, targets=["cavity:net_filling"]) for i in range(4)]
        for i, record in enumerate(nodes):
            record["geometry"]["filled_voxel_ids"] = [i]
        choice = graph(nodes, sequence="GGGG").draw(3, budget=4, seen=set())
        self.assertEqual(choice.telemetry["unique_supported_sequences"], 15)
        self.assertTrue(choice.telemetry["repair_graph_exhausted"])

    def test_exact_partner_and_mutation_budget(self):
        nodes = [node("centre", 0, targets=["B:1:NA"], partners=[["right"]]),
                 node("wrong", 1), node("right", 1, partners=[["centre"]], x=12.)]
        candidate = graph(nodes).draw(3, budget=2, seen=set())
        self.assertEqual({row[0]["placement_id"] for row in candidate.selected}, {"centre", "right"})
        with self.assertRaises(ProposalInfeasible):
            graph(nodes).draw(3, budget=1, seen=set())

    def test_reciprocal_old_sidechain_displacement(self):
        nodes = [node("swap-a", 0, targets=["repair"], replace=[1]),
                 node("swap-b", 1, replace=[0])]
        self.assertEqual(graph(nodes).draw(4, budget=2, seen=set()).sequence, "AAG")

    def test_new_sidechain_collision_rejects_partner(self):
        search = graph([node("centre", 0, targets=["repair"], partners=[["overlap"]]),
                        node("overlap", 1, x=.1)])
        self.assertNotIn("centre", search.active)
        with self.assertRaises(ProposalInfeasible):
            search.draw(4, budget=2, seen=set())

    def test_shared_centre_supports_two_partners(self):
        nodes = [node("centre", 0, targets=["ligand", "protein"], partners=[["one"], ["two"]]),
                 node("one", 1), node("two", 2)]
        choice = graph(nodes).draw(8, budget=3, seen=set())
        self.assertEqual(choice.sequence, "AAA")
        self.assertEqual(len(choice.selected), 3)
        self.assertEqual(choice.telemetry["target_ids_supported"], ["ligand", "protein"])

    def test_keep_does_not_consume_sequence_budget(self):
        nodes = [node("keep", 0, new="G", action="keep"),
                 node("edit", 1, targets=["repair"], partners=[["keep"]])]
        choice = graph(nodes).draw(4, budget=1, seen=set())
        self.assertEqual(choice.sequence, "GAG")
        self.assertEqual(len(choice.selected), 2)

    def test_parent_or_ligand_clash_rejects_complete_assignment(self):
        search = graph([node("hit", 0, targets=["repair"])],
                       clash=lambda *_: ("ligand_clash", []))
        with self.assertRaises(ProposalInfeasible):
            search.draw(5, budget=1, seen=set())

    def test_geometry_variants_are_compared_before_sequence_deduplication(self):
        nodes = [node("one-target", 0, targets=["t1"]),
                 node("two-targets", 0, targets=["t1", "t2"], x=.1)]
        choice = graph(nodes).draw(2, budget=1, seen=set())
        self.assertEqual(choice.selected[0][0]["placement_id"], "two-targets")
        with self.assertRaises(ProposalInfeasible):
            graph(nodes).draw(2, budget=1, seen={choice.sequence})

    def test_reconstruction_replays_from_seed_and_dispatched_sequences(self):
        nodes = [node("one", 0, targets=["t1"]), node("two", 1, targets=["t2"])]
        a = graph(nodes).draw(7, budget=2, seen={"AAG"})
        b = graph(nodes).draw(7, budget=2, seen={"AAG"})
        self.assertEqual(a.sequence, b.sequence)
        self.assertEqual([r[0]["placement_id"] for r in a.selected],
                         [r[0]["placement_id"] for r in b.selected])

    def test_mutable_mask_is_a_hard_boundary(self):
        with self.assertRaises(ValueError):
            RepairGraph([node("outside", 1, targets=["repair"])], "GGG", {1: 0},
                        clash=lambda *_: (None, []), ligand_chain="B")
