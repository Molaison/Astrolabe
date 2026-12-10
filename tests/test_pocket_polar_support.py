"""Directional support equivalence, with optional real TMP15 replay."""
import json
import os
from pathlib import Path
import time
import unittest

from scipy.spatial import cKDTree

from astrolabe.mutators.pocket_polar_support import PolarSupportIndex
from astrolabe.mutators.pocket_targets import geometric_hbonds


def compare(nodes, polar, queries):
    bank = [(key, atom) for key, atoms in polar.items() for atom in atoms.values()]
    tree = cKDTree([a['coordinates'] for _, a in bank])
    started = time.monotonic()
    reference = []
    calls = 0
    for key, atom in queries:
        partners = set()
        for j in tree.query_ball_point(atom['coordinates'], 3.5):
            other, record = bank[j]
            if nodes[other]['position'] != nodes[key]['position']:
                calls += 1
                if geometric_hbonds([atom, record])[0]:
                    partners.add(other)
        reference.append(sorted(partners))
    scalar = time.monotonic()-started
    started = time.monotonic()
    index = PolarSupportIndex(nodes, polar)
    candidate = [index.partners(atom, nodes[key]['position']) for key, atom in queries]
    indexed = time.monotonic()-started
    if reference != candidate:
        raise AssertionError([(i, a, b) for i, (a, b) in enumerate(zip(reference, candidate)) if a != b][:2])
    return dict(queries=len(queries), polar_atoms=len(bank), old_pair_calls=calls,
                supported=sum(map(len, reference)), scalar_seconds=scalar,
                indexed_seconds_including_build=indexed, partner_sets_equal=True)


class PolarIndexControls(unittest.TestCase):
    def test_cutoffs_and_exclusions(self):
        donor = dict(id='A:1:NZ', coordinates=[0., 0., 0.], roles=['donor'],
                     hydrogens=[[1., 0., 0.], [0., 1., 0.]], heavy_neighbors=[[-1., 0., 0.]])
        records = [donor]
        for i, (x, y) in enumerate([(3.5, 0.), (3.500000001, 0.), (0., 3.2), (3.1, 0.)]):
            records.append(dict(id=f'A:{i+2}:O', coordinates=[x, y, 0.], roles=['acceptor'],
                                hydrogens=[], heavy_neighbors=[[x, y, 1.]],
                                excluded_partner_ids=[donor['id']] if i==3 else []))
        nodes = {i:dict(position=i) for i in range(len(records))}
        polar = {i:{r['id']:r} for i,r in enumerate(records)}
        result = compare(nodes, polar, list(enumerate(records)))
        self.assertEqual(result['supported'], 4)

    def test_no_possible_partner(self):
        self.assertEqual(PolarSupportIndex({}, {}).partners(
            dict(roles=['donor'], hydrogens=[[1., 0., 0.]], coordinates=[0., 0., 0.]), 0), [])

    def test_real_rotamers(self):
        path = os.environ.get('ASTROLABE_POLAR_SUPPORT_REPLAY')
        if not path:
            self.skipTest('Needs the recorded native TMP15 natural pair options')
        from astrolabe.mutators.pocket_node_geometry import sidechain_polar_atoms
        from astrolabe.mutators.vdm_geometry import read_structure
        spec = json.loads(Path(path).read_text())
        _, residues, _ = read_structure(spec['structure'], 'A')
        options = json.loads(Path(spec['options']).read_text())
        nodes, polar = {}, {}
        for option in options[::max(1,len(options)//100)]:
            for side in option['placed_sidechains']:
                key = str(len(nodes))
                pos = side['position_zero_based']
                atoms = sidechain_polar_atoms(side['residue_type'],side['coordinates'],residues[pos],'A',pos)
                nodes[key] = dict(position=pos)
                polar[key] = {a['id']:a for a in atoms}
        queries = [(k,a) for k,v in polar.items() for a in v.values()]
        result = compare(nodes, polar, queries)
        self.assertGreater(result['supported'], 0)
        Path(spec['output']).write_text(json.dumps(dict(result, inputs=spec, rotamers=len(nodes)), indent=2)+'\n')
