"""Deterministic admission of a local head before the complete pair graph."""
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from astrolabe.design.proposal_rejection import ProposalInfeasible
from astrolabe.mutators import vdm_ligand_repairs as repairs


@dataclass
class Pool:
    identity: tuple = ('run', 'parent', 'AB', 'AA', 'file')
    seen: set = field(default_factory=set)
    repair_graph: object = None
    repair_metadata: dict = field(default_factory=dict)
    build_seconds: float = 2.
    source = Path('parent.cif')
    placements = SimpleNamespace(path=Path('bank'))


class LocalHead(unittest.TestCase):
    def test_one_head_per_sequence_history_across_resume_and_parent_change(self):
        pool = Pool()
        parent = pool.identity[1:]
        self.assertTrue(repairs.needs_local_head(parent, pool, None, set(), run_id='run'))
        self.assertFalse(repairs.needs_local_head(parent, pool, None, {'WA'}, run_id='run'))
        pool.seen.add('WA')
        self.assertTrue(repairs.needs_local_head(parent, pool, None, (), run_id='new'))
        saved = dict(identity=list(parent), seen=['WA'])
        for live, retained in ((pool, None), (None, saved)):
            self.assertFalse(repairs.needs_local_head(parent, live, retained, (), run_id='run'))
            self.assertFalse(repairs.needs_local_head(parent[:3]+('other.cif',), live, retained, (), run_id='run'))
            self.assertTrue(repairs.needs_local_head(('next', 'AB', 'WA'), live, retained, (), run_id='run'))

    def exercise(self, reason=None):
        pool = Pool()
        trace = []
        def prepare(target, features, path, **kw):
            def draw(seed, *, budget, seen):
                trace.append((path, seed, budget, set(seen)))
                if path is None and reason:
                    if isinstance(reason, Exception):
                        raise reason
                    raise ProposalInfeasible(reason, 'test')
                return SimpleNamespace(sequence='WA' if path is None else 'FA', selected=[], telemetry={})
            target.repair_graph = SimpleNamespace(draw=draw)
            target.repair_metadata = {'repair_preparation_seconds': 3.}
            target.build_seconds += 3.
            return target.repair_graph

        with patch.object(repairs, 'prepare_repair_graph', side_effect=prepare):
            params = pool, dict(parent_id='parent'), 'pairs', 1
            first = repairs.repair_draw_factory(*params, reused=False, local_head=True)(13)
            self.assertIs(first[0], pool)
            self.assertFalse(pool.seen)
            if not reason:
                self.assertIsNone(pool.repair_graph)
                self.assertEqual(first[-1]['repair_scope'], 'local')
                pool.seen.add(first[1])
                follow = repairs.repair_draw_factory(*params, reused=True)(14)
                self.assertEqual(follow[-1]['repair_scope'], 'full')
                self.assertEqual(follow[-1]['geometry_seconds'], 3.)
            else:
                self.assertEqual(first[-1]['local_empty_reason'], reason)
                self.assertEqual(first[-1]['repair_scope'], 'full')
        return trace

    def test_staged_history(self):
        self.assertEqual(self.exercise(), [(None, 13, 1, set()), ('pairs', 14, 1, {'WA'})])

    def test_proven_local_exhaustion_preserves_seed_and_budget(self):
        for reason in ('vdm_ligand_no_eligible_repairs', 'vdm_ligand_repair_space_exhausted'):
            self.assertEqual(self.exercise(reason), [(None, 13, 1, set()), ('pairs', 13, 1, set())])

    def test_attempt_limits_and_unknown_errors_propagate(self):
        with self.assertRaises(ProposalInfeasible) as ctx:
            self.exercise('vdm_ligand_sampling_limit')
        self.assertEqual(ctx.exception.reason, 'vdm_ligand_sampling_limit')
        with self.assertRaisesRegex(RuntimeError, 'unknown request'):
            self.exercise(RuntimeError('unknown request'))
