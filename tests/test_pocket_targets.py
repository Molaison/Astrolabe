"""Geometric controls, kept separate from the real TMP15 diagnostic evidence."""
import unittest
import numpy as np
from astrolabe.mutators.pocket_targets import atom_sasa, geometric_hbonds, compare_diagnoses


class PocketGeometryControls(unittest.TestCase):
    def atoms(self):
        donor=dict(id='A:1:N',chain='A',residue_number=1,insertion_code='',roles=['donor'],
            coordinates=[0.,0.,0.],hydrogens=[[1.,0.,0.]],heavy_neighbors=[[-1.,0.,0.]],excluded_partner_ids=[])
        acceptor=dict(id='A:5:O',chain='A',residue_number=5,insertion_code='',roles=['acceptor'],
            coordinates=[2.8,0.,0.],hydrogens=[],heavy_neighbors=[[3.8,0.,0.]],excluded_partner_ids=[])
        return donor,acceptor

    def test_distance_contact_does_not_prove_directional_hbond(self):
        donor,acceptor=self.atoms()
        self.assertEqual(len(geometric_hbonds([donor,acceptor])[0]),1)
        donor['hydrogens']=[[-1.,0.,0.]]
        bonds,potential=geometric_hbonds([donor,acceptor])
        self.assertEqual(bonds,[])
        self.assertEqual(len(potential),1)

    def test_covalent_neighbors_are_excluded_but_not_all_same_residue_pairs(self):
        donor,acceptor=self.atoms()
        acceptor.update(id='A:1:OD1',residue_number=1)
        self.assertEqual(len(geometric_hbonds([donor,acceptor])[0]),1)
        donor['excluded_partner_ids']=['A:1:OD1']
        self.assertEqual(geometric_hbonds([donor,acceptor]),([],[]))

    def test_all_complex_heavy_atoms_occlude_sasa(self):
        oxygen=dict(element='O',coordinates=[0.,0.,0.])
        expected=4*np.pi*(1.52+1.4)**2
        self.assertAlmostEqual(atom_sasa([oxygen])[0],expected)
        blocker=dict(element='C',coordinates=[0.,0.,0.])
        self.assertEqual(atom_sasa([oxygen,blocker])[0],0.)

    def test_polar_removal_is_reported_separately_from_repair(self):
        parent=dict(atoms=[dict(id='A:1:OG',residue_name='SER',roles=['donor'],geometric_bun=True)],
            targets=['A:1:OG'],hydrogen_bonds=[],cavities={'volume_A3':5.},protocol={'interpretation':'test'})
        child=dict(atoms=[],targets=[],hydrogen_bonds=[],cavities={'volume_A3':8.},protocol=parent['protocol'])
        delta=compare_diagnoses(parent,child)
        self.assertEqual(delta['repaired_original_targets'],[])
        self.assertEqual(delta['removed_original_targets'],['A:1:OG'])
        self.assertEqual(delta['cavity_volume_change_A3'],3.)


if __name__=='__main__':
    unittest.main()
