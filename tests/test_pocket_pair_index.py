"""Conservative pair pruning on real native motif coordinates."""
import json
from pathlib import Path
import unittest
import numpy as np
from astrolabe.mutators.pocket_pair_index import PairDistanceIndex, TargetedPairIndex
from astrolabe.mutators.vdm_geometry_legacy import fit


class PairIndexControls(unittest.TestCase):
    def test_index_preserves_exact_six_anchor_feasible_set(self):
        pairs=json.loads((Path(__file__).parent/'fixtures/pocket_pair_geometry.json').read_text())['pairs']
        index=PairDistanceIndex(dict(enumerate(pairs)))
        rng=np.random.default_rng(20274993)
        for _,_,anchors,_ in index.records:
            rotation,_,_=np.linalg.svd(rng.normal(size=(3,3)))
            if np.linalg.det(rotation)<0:
                rotation[:,2]*=-1
            targets=[anchors@rotation+[4.,-7.,11.],anchors+rng.normal(scale=.25,size=(6,3))]
            for target in targets:
                expected={(record[0],record[1]) for record in index.records if fit(record[2],target)[2]<=1.}
                candidates=index.query(target,1.)
                actual={(record[0],record[1]) for record in candidates if fit(record[2],target)[2]<=1.}
                self.assertTrue(expected)
                self.assertEqual(actual,expected)
                # The range query is a superset; exact Kabsch retains authority.
                self.assertLessEqual(expected,{(record[0],record[1]) for record in candidates})

    def test_sparse_target_masks_keep_all_roles_and_reversed_assignments(self):
        source = json.loads((Path(__file__).parent/'fixtures/pocket_pair_geometry.json').read_text())['pairs']
        index = PairDistanceIndex({i: source[0] for i in range(256)})
        atom = np.flatnonzero(index.polar_roles[0])[0]
        anchor = index.anchors[0]
        # Query exactly at a real polar atom. A distant first hydrogen
        # cannot exclude the reachable second one.
        from astrolabe.mutators import vdm_geometry as g
        coords = []
        for role in index.records[0][1]:
            unit = source[0][role]
            names = set(g.HYDROGEN_PARENT.get(unit['aa'], {}).values()) | set(g.ACCEPTORS.get(unit['aa'], ()))
            coords.extend(unit['sidechain'][name] for name in sorted(names) if name in unit['sidechain'])
        point = np.asarray(coords[atom])
        targets = [dict(coordinates=point, roles=['donor'], hydrogens=[point+200., point]),
                   dict(coordinates=point, roles=['acceptor'])]
        cached = TargetedPairIndex(index, targets, ())
        for anchors in (anchor, anchor[[3, 4, 5, 0, 1, 2]]):
            for flags in ((True, False), (False, True), (True, True), (False, False)):
                raw = index.query_fits(anchors, .1, target_atoms=targets, mutable_endpoints=flags)
                result = cached.query_fits(anchors, .1, mutable_endpoints=flags)
                self.assertEqual(raw['counts']['index_target_candidates'],
                                 result['counts']['index_target_candidates'])
                self.assertEqual([(x[0][0], x[0][1], x[1]) for x in raw['fits']],
                                 [(x[0][0], x[0][1], x[1]) for x in result['fits']])
                if all(flags):
                    self.assertGreaterEqual(len(result['fits']), 256)
                    self.assertGreater(result['counts']['index_endpoint_mask_hits'], 0)
        self.assertEqual(len(cached._site_masks), 2)

    def test_unreachable_separation_is_rejected(self):
        pairs=json.loads((Path(__file__).parent/'fixtures/pocket_pair_geometry.json').read_text())['pairs']
        index=PairDistanceIndex(dict(enumerate(pairs)))
        target=index.records[0][2].copy()
        target[3:]+=100.
        self.assertEqual(index.query(target,1.),[])


class RealPocketIndexReplay(unittest.TestCase):
    def test_real_frozen_domain_matches_direct_geometry(self):
        import os
        import itertools
        import hashlib
        from astrolabe.mutators.vdm_geometry_legacy import read_structure
        spec_path=os.environ.get('ASTROLABE_POCKET_INDEX_REPLAY')
        if not spec_path:
            self.skipTest('Explicit real-library/domain replay config was not supplied')
        spec=json.loads(Path(spec_path).read_text())
        library=Path(spec['library'])
        pairs=json.loads(library.read_text())['pairs']
        index=PairDistanceIndex(dict(enumerate(pairs)))
        _,residues,_=read_structure(spec['structure'],spec['chain'])
        mobiles=np.array([r[2] for r in index.records])
        centered=mobiles-mobiles.mean(1,keepdims=True)
        domain=feasible=queried=0
        for first,second in itertools.combinations(spec['positions'],2):
            if abs(first-second)<3:
                continue
            target=np.array([residues[p][a].coord for p in (first,second) for a in ('N','CA','C')])
            tc=target-target.mean(0)
            u,_,vt=np.linalg.svd(np.einsum('nki,kj->nij',centered,tc))
            d=np.ones((len(mobiles),3));d[:,2]=np.linalg.det(u@vt)
            rotations=(u*d[:,None,:])@vt
            rmsd=np.sqrt(np.mean(np.sum((centered@rotations-tc)**2,axis=2),axis=1))
            expected={(index.records[i][0],index.records[i][1]) for i in np.flatnonzero(rmsd<=1.)}
            candidates=index.query(target,1.)
            actual={(r[0],r[1]) for r in candidates if fit(r[2],target)[2]<=1.}
            self.assertEqual(expected,actual,(first,second))
            domain+=1;feasible+=len(expected);queried+=len(candidates)
        report=dict(library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            structure_sha256=hashlib.sha256(Path(spec['structure']).read_bytes()).hexdigest(),
            library_pairs=len(pairs),ordered_library_records=len(index.records),real_site_pairs=domain,
            direct_geometric_candidates=domain*len(index.records),index_candidates=queried,
            feasible_candidates=feasible,missed_feasible=0,exact_set_mismatches=0,
            max_backbone_rmsd_A=1.,bound='each of nine distance differences <= sqrt(12)*1 A',
            scope='declared real-library subset and full frozen mutable site-pair domain; geometric pruning only')
        Path(spec['output']).write_text(json.dumps(report,indent=2)+'\n')


class BatchPairControls(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).parent/'fixtures/pocket_pair_geometry.json'
        self.pairs = dict(enumerate(json.loads(self.path.read_text())['pairs']))
        self.index = PairDistanceIndex(self.pairs)

    def test_roles_are_superset_of_final_rdkit_chemistry(self):
        from astrolabe.mutators import vdm_geometry as g
        from astrolabe.mutators.pocket_node_geometry import _residue_template
        for aa in g.SIDECHAINS:
            mol, roles = _residue_template(aa)
            for i, expected in roles.items():
                info = mol.GetAtomWithIdx(i).GetPDBResidueInfo()
                name = info.GetName().strip()
                if info.GetResidueNumber() != 2 or name in g.MAINCHAIN:
                    continue
                actual = set()
                if name in g.HYDROGEN_PARENT.get(aa, {}).values():
                    actual.add('donor')
                if name in g.ACCEPTORS.get(aa, ()):
                    actual.add('acceptor')
                self.assertLessEqual(expected, actual, (aa, name))

    def test_exact_batch_fit_and_attachment_match_scalar_native_predicates(self):
        from types import SimpleNamespace
        from astrolabe.mutators import vdm_geometry as g
        rng = np.random.default_rng(20274993)
        for _, _, reference, _ in self.index.records:
            for sigma in (0., .15, .45):
                anchors = reference+rng.normal(scale=sigma, size=(6, 3))
                pure = self.index.query_fits(anchors, 1.)
                limits = dict(max_ca_cb_length_delta=.25,
                              max_ca_cb_angle_delta_degrees=20., template_endpoints=(True, True))
                expected = []
                for record, rmsd, rotation, translation in pure['fits']:
                    sr, st, error = fit(record[2], anchors)
                    np.testing.assert_allclose(rotation, sr, atol=1e-12)
                    np.testing.assert_allclose(translation, st, atol=1e-12)
                    self.assertAlmostEqual(rmsd, error, places=12)
                    okay = True
                    details = []
                    for end, role in enumerate(record[1]):
                        unit = self.pairs[record[0]][role]
                        residue = {a: SimpleNamespace(coord=anchors[3*end+i]) for i, a in enumerate(g.BACKBONE)}
                        coords = {a: np.asarray(x)@rotation+translation for a, x in unit['sidechain'].items()}
                        attachment = g._attachment(residue, unit, coords)
                        details.append(attachment)
                        okay &= g._attachment_ok(attachment, limits)
                    if okay:
                        expected.append((record[0], record[1]))
                    # Exact scalar thresholds are inclusive; the early vector
                    # gate must retain boundary fits, despite roundoff order.
                    boundary = dict(limits)
                    boundary['max_ca_cb_length_delta'] = max(d['ca_cb_length_delta_A'] for d in details)
                    boundary['max_ca_cb_angle_delta_degrees'] = max(max(d['angle_delta_degrees'].values()) for d in details)
                    found = self.index.query_fits(anchors, 1., attachment_limits=boundary)['fits']
                    self.assertIn((record[0], record[1]), [(r[0][0], r[0][1]) for r in found])
                actual = self.index.query_fits(anchors, 1., attachment_limits=limits)['fits']
                self.assertEqual(expected, [(r[0][0], r[0][1]) for r in actual])

    def test_target_removal_cannot_be_pruned_using_old_atom_coordinates(self):
        target = dict(roles=['acceptor'], coordinates=[1e6]*3, hydrogens=[])
        anchors = self.index.records[0][2]
        self.assertFalse(self.index.query_fits(anchors, 1., target_atoms=[target])['fits'])
        actual = self.index.query_fits(anchors, 1., target_atoms=[target],
            removal_targets={('A', 3)}, site_keys=(('A', 3), ('A', 8)))['fits']
        expected = self.index.query_fits(anchors, 1.)['fits']
        self.assertEqual([(r[0][0],r[0][1]) for r in actual], [(r[0][0],r[0][1]) for r in expected])

    def test_target_bound_keeps_complementary_distance_and_hydrogen_boundary(self):
        from astrolabe.mutators import vdm_geometry as g
        for record in self.index.records:
            pair_id, roles, anchors, _ = record
            for end, role in enumerate(roles):
                unit = self.pairs[pair_id][role]
                for atom in g.ACCEPTORS.get(unit['aa'], ()):
                    xyz = np.asarray(unit['sidechain'][atom])
                    target = dict(roles=['donor'], coordinates=xyz+[3.5, 0., 0.],
                                  hydrogens=[xyz+[2.6, 0., 0.]])
                    flags = [False, False]; flags[end] = True
                    matches = self.index.query_fits(anchors, 1., target_atoms=[target], mutable_endpoints=flags)['fits']
                    self.assertIn((pair_id, roles), [(r[0][0], r[0][1]) for r in matches])

    def test_explicit_cache_cross_process_identity_and_corruption(self):
        import os, subprocess, sys, tempfile
        from astrolabe.mutators.pocket_pair_index import pair_index, _load_pair_index
        with tempfile.TemporaryDirectory() as tmp:
            library, cache = Path(tmp)/'library.json', Path(tmp)/'cache'
            payload = json.loads(self.path.read_text())
            payload['pairs'][0]['source']['cache_test_tag'] = 'AAAA'
            library.write_text(json.dumps(payload))
            first, index, _ = pair_index(library, cache)
            self.assertEqual(index.cache_origin, 'validated_source')
            code = ('import json,sys; from astrolabe.mutators.pocket_pair_index import pair_index; '
                    's,i,t=pair_index(sys.argv[1],sys.argv[2]); '
                    'print(json.dumps([s[1],i.cache_origin,len(i.records)]))')
            result = subprocess.run([sys.executable, '-c', code, str(library), str(cache)],
                                    check=True, capture_output=True, text=True)
            digest, mode, rows = json.loads(result.stdout)
            self.assertEqual((digest, mode, rows), (first[1], 'disk_hit', len(index.records)))
            old_stat = library.stat()
            library.write_text(library.read_text().replace('AAAA', 'BBBB'))
            os.utime(library, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
            self.assertEqual(library.stat().st_size, old_stat.st_size)
            second, updated, _ = pair_index(library, cache)
            self.assertNotEqual(first[1], second[1])
            self.assertEqual(updated.cache_origin, 'validated_source')
            _load_pair_index.cache_clear()
            manifests = [p for p in cache.iterdir() if p.is_dir() and (p/'manifest.json').is_file()]
            current = next(p for p in manifests if json.loads((p/'manifest.json').read_text())['source']['sha256'] == second[1])
            with open(current/'anchors.npy', 'r+b') as stream:
                stream.seek(-1, 2); value = stream.read(1); stream.seek(-1, 2)
                stream.write(bytes([value[0]^1]))
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                pair_index(library, cache)
        _load_pair_index.cache_clear()


class RotationBoundTests(unittest.TestCase):
    def test_proper_rotation_bound_rejects_only_above_svd_limit(self):
        rng = np.random.default_rng(632)
        for rank in (1, 2, 3):
            # Include mirror images, singular covariance and near-equality.
            tc = rng.normal(size=(6, 3))
            tc[:, rank:] = 0.
            tc -= tc.mean(0)
            xc = rng.normal(size=(1024, 6, 3))
            xc[0] = tc
            xc[1] = tc * [-1., 1., 1.]
            xc -= xc.mean(1, keepdims=True)
            m = np.einsum('nki,kj->nij', xc, tc)
            u, _, vt = np.linalg.svd(m)
            u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
            rmsd = np.sqrt(np.mean(np.sum((xc @ (u @ vt)-tc)**2, axis=2), axis=1))
            for limit in (1e-8, .1, 1., 1.5, 2., np.nextafter(rmsd, np.inf)):
                possible = PairDistanceIndex._rotation_possible(xc, tc, m, limit)
                self.assertTrue(np.all(possible[rmsd <= limit]))
            self.assertTrue(np.any(~PairDistanceIndex._rotation_possible(xc, tc, m, .1)))



class RealTargetPredicateReplay(unittest.TestCase):
    def test_real_target_and_attachment_domain_matches_direct_search(self):
        import hashlib,itertools,os,time
        from astrolabe.mutators import vdm_geometry as g
        from astrolabe.mutators.pocket_node_geometry import sidechain_polar_atoms
        from astrolabe.mutators.pocket_targets import geometric_hbonds
        spec_path = os.environ.get('ASTROLABE_POCKET_TARGET_REPLAY')
        if not spec_path:
            self.skipTest('Explicit real target-predicate replay config was not supplied')
        started = time.monotonic()
        spec = json.loads(Path(spec_path).read_text())
        diagnosis = json.loads(Path(spec['diagnosis']).read_text())
        targets = [a for a in diagnosis['atoms'] if a['id'] in diagnosis['targets']]
        target_ids = set(diagnosis['targets'])
        removal_targets = {tuple(key) for key in spec['removal_targets']}
        pairs = dict(enumerate(json.loads(Path(spec['library']).read_text())['pairs']))
        index = PairDistanceIndex(pairs)
        targeted = TargetedPairIndex(index, targets, removal_targets)
        _, residues, _ = g.read_structure(spec['structure'], spec['chain'])
        mobile = np.asarray([r[2] for r in index.records])
        xc = mobile-mobile.mean(1, keepdims=True)
        limits = dict(max_ca_cb_length_delta=.25, max_ca_cb_angle_delta_degrees=20.,
                      template_endpoints=(True, True))
        counts = dict(position_pairs=0, direct_fits=0, indexed_fits=0,
                      directional_contacts=0, directional_contacts_before_attachment=0, removal_feasible=0, final_feasible=0)
        direct_contact_ids = set()
        def accepts(record, rotation, translation, positions, removed, count=False):
            polar = []
            attachment_valid = True
            for position, role in zip(positions, record[1]):
                unit = pairs[record[0]][role]
                coords = {a: np.asarray(x)@rotation+translation for a,x in unit['sidechain'].items()}
                attachment_valid &= g._attachment_ok(g._attachment(residues[position], unit, coords), limits)
                if not removed:
                    polar.extend(sidechain_polar_atoms(unit['aa'], coords, residues[position], spec['chain'], position))
            if removed:
                if count and attachment_valid: counts['removal_feasible'] += 1
                return attachment_valid
            new_ids = {a['id'] for a in polar}
            contacts, _ = geometric_hbonds(targets+polar)
            useful = any((c['donor'] in target_ids and c['acceptor'] in new_ids) or
                         (c['acceptor'] in target_ids and c['donor'] in new_ids) for c in contacts)
            if count and useful:
                counts['directional_contacts_before_attachment'] += 1
                direct_contact_ids.add((record[0], record[1]))
                if attachment_valid: counts['directional_contacts'] += 1
            return useful and attachment_valid
        for positions in itertools.combinations(spec['positions'], 2):
            if abs(positions[0]-positions[1]) < 3:
                continue
            direct_contact_ids.clear()
            anchors = np.asarray([residues[p][a].coord for p in positions for a in g.BACKBONE], float)
            keys = tuple((spec['chain'], p) for p in positions)
            removed = bool(set(keys) & removal_targets)
            tc = anchors-anchors.mean(0)
            u, _, vt = np.linalg.svd(np.einsum('nki,kj->nij', xc, tc))
            d = np.ones((len(mobile),3)); d[:,2] = np.linalg.det(u@vt)
            rotations = (u*d[:,None,:])@vt
            rmsd = np.sqrt(np.mean(np.sum((xc@rotations-tc)**2,axis=2),axis=1))
            good = np.flatnonzero(rmsd <= 1.)
            expected = set()
            for i in good:
                record = index.records[i]
                translation = anchors.mean(0)-mobile[i].mean(0)@rotations[i]
                if accepts(record, rotations[i], translation, positions, removed, True):
                    expected.add((record[0],record[1]))
            raw = index.query(anchors, 1., site_keys=keys, target_atoms=targets, removal_targets=removal_targets)
            self.assertLessEqual(direct_contact_ids, {(r[0],r[1]) for r in raw}, positions)
            cached = targeted.query(anchors, 1., site_keys=keys)
            self.assertEqual([(r[0],r[1]) for r in raw], [(r[0],r[1]) for r in cached], positions)
            result = targeted.query_fits(anchors, 1., site_keys=keys, attachment_limits=limits)
            actual = {(r[0],r[1]) for r,_,rotation,translation in result['fits']
                      if accepts(r,rotation,translation,positions,removed)}
            self.assertEqual(actual, expected, positions)
            counts['position_pairs'] += 1
            counts['direct_fits'] += len(good)
            counts['indexed_fits'] += len(result['fits'])
            counts['final_feasible'] += len(actual)
        self.assertGreater(counts['direct_fits'], 0)
        self.assertGreater(counts['final_feasible'], 0)
        report = dict(counts, library_pairs=len(pairs), ordered_library_records=len(index.records),
            library_sha256=hashlib.sha256(Path(spec['library']).read_bytes()).hexdigest(),
            structure_sha256=hashlib.sha256(Path(spec['structure']).read_bytes()).hexdigest(),
            target_ids=sorted(target_ids), thresholds=dict(rmsd=1., **limits),
            exact_final_predicate_sets_equal=True, direct_directional_contacts_retained=True,
            cached_raw_candidate_sets_equal=True, endpoint_masks_built=len(targeted._site_masks),
            seconds=time.monotonic()-started)
        Path(spec['output']).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    unittest.main()
