"""Conservative pair pruning on real native motif coordinates."""
import json
from pathlib import Path
import unittest
import numpy as np
from astrolabe.mutators.pocket_pair_index import PairDistanceIndex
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

    def test_unreachable_separation_is_rejected(self):
        pairs=json.loads((Path(__file__).parent/'fixtures/pocket_pair_geometry.json').read_text())['pairs']
        index=PairDistanceIndex(dict(enumerate(pairs)))
        target=index.records[0][2].copy()
        target[3:]+=100.
        self.assertEqual(index.query(target,1.),[])


if __name__=='__main__':
    unittest.main()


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
