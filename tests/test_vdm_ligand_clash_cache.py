"""Geometric controls for parent-bound contact reuse and conditional removal."""
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial import cKDTree

from astrolabe.mutators.vdm_ligand import _LigandPool


def pool(other_x=10.):
    atoms = [(0, 'CB', 'A', np.array([0., 0., 0.]), 1.7),
             (1, 'CB', 'A', np.array([other_x, 0., 0.]), 1.7),
             (None, 'CAB', 'B', np.array([20., 0., 0.]), 1.7),
             (2, 'O', 'A', np.array([30., 0., 0.]), 1.52)]
    return _LigandPool(('geometry-control',), Path('/unused-control'), None, None,
                       atoms, cKDTree([r[3] for r in atoms]), set())


def row(name, position, xyz=None):
    placement = dict(position=position, to='G' if xyz is None else 'A', placement_path=name)
    return (placement, () if xyz is None else ('CB',),
            np.array([] if xyz is None else [xyz], float).reshape(-1, 3),
            np.array([] if xyz is None else [1.7]))


class ParentContactCacheControls(unittest.TestCase):
    def test_cached_contacts_do_not_cache_conditional_acceptance(self):
        geometry = pool()
        invading = row('invading', 0, [10., 0., 0.])
        replacement = row('removed', 1)
        self.assertEqual(geometry.clash([invading], 'B')[0], 'retained_atom_clash')
        self.assertEqual(geometry.clash([invading, replacement], 'B'), (None, [(0, 1)]))
        self.assertEqual(geometry.clash([invading], 'B')[0], 'retained_atom_clash')

    def test_fixed_backbone_and_ligand_are_never_removed(self):
        geometry = pool()
        self.assertEqual(geometry.clash([row('backbone', 0, [30., 0., 0.]), row('gly', 2)], 'B')[0],
                         'backbone_clash')
        self.assertEqual(geometry.clash([row('ligand', 0, [20., 0., 0.])], 'B')[0], 'ligand_clash')

    def test_pair_cache_keeps_distinct_rotamers_separate(self):
        geometry = pool()
        first = row('left', 0, [8., 5., 0.])
        overlap = row('overlap', 1, [8., 5., 0.])
        clear = row('clear', 1, [14., 5., 0.])
        self.assertEqual(geometry.clash([first], 'B')[0], None)
        self.assertEqual(geometry.clash([overlap], 'B')[0], None)
        self.assertEqual(geometry.clash([first, overlap], 'B')[0], 'new_sidechain_clash')
        self.assertEqual(geometry.clash([first, clear], 'B')[0], None)

    def test_a_new_parent_gets_new_contact_geometry(self):
        candidate = row('same-source-label', 0, [10., 0., 0.])
        self.assertEqual(pool().clash([candidate], 'B')[0], 'retained_atom_clash')
        self.assertEqual(pool(other_x=40.).clash([candidate], 'B')[0], None)


if __name__ == '__main__':
    unittest.main()
