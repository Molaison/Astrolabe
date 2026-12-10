"""Geometric controls, kept separate from the real TMP15 diagnostic evidence."""
import unittest
import numpy as np
from astrolabe.mutators.pocket_chemistry import covalent_geometry_evidence
from astrolabe.mutators.pocket_targets import atom_sasa, geometric_hbonds, compare_diagnoses, _boundary_connection_classes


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

    def test_new_buns_include_atoms_outside_original_pocket_scope(self):
        parent=dict(atoms=[],targets=[],hydrogen_bonds=[],cavities={'volume_A3':5.},protocol={'interpretation':'test'})
        child=dict(parent,atoms=[dict(id='A:77:ND2',residue_name='ASN',roles=['donor'],geometric_bun=True)])
        delta=compare_diagnoses(parent,child)
        self.assertEqual(delta['new_geometric_buns'],['A:77:ND2'])
        self.assertEqual(delta['new_pocket_geometric_buns'],[])

    def test_backbone_partner_survives_residue_identity_change(self):
        atoms=[dict(id='A:1:N',residue_name='SER',group='protein_backbone',element='N',roles=['donor'],geometric_bun=False),
               dict(id='A:5:O',residue_name='ALA',group='protein_backbone',element='O',roles=['acceptor'],geometric_bun=False)]
        bond=dict(donor='A:1:N',acceptor='A:5:O')
        parent=dict(atoms=atoms,targets=[],hydrogen_bonds=[bond],cavities={'volume_A3':5.},protocol={'interpretation':'test'})
        child=dict(parent,atoms=[dict(atoms[0],residue_name='THR'),atoms[1]])
        delta=compare_diagnoses(parent,child)
        self.assertEqual(delta['removed_polar_atoms'],[])
        self.assertEqual(delta['lost_old_hydrogen_bonds'],[])

    def test_sidechain_chemical_replacement_separates_retained_geometry(self):
        atoms=[dict(id='A:1:NZ',residue_name='LYS',group='protein_sidechain',roles=['donor'],geometric_bun=False),
               dict(id='A:5:OD1',residue_name='ASP',group='protein_sidechain',roles=['acceptor'],geometric_bun=False)]
        edge=('A:1:NZ','A:5:OD1')
        parent=dict(atoms=atoms,targets=[],hydrogen_bonds=[dict(donor=edge[0],acceptor=edge[1])],
            cavities={'volume_A3':5.},protocol={'interpretation':'test'})
        child=dict(parent,atoms=[atoms[0],dict(atoms[1],residue_name='ASN')])
        delta=compare_diagnoses(parent,child)
        self.assertEqual(delta['lost_geometric_hydrogen_bonds'],[])
        self.assertEqual(delta['retained_geometry_replaced_chemical_contacts'],[edge])
        self.assertEqual(delta['lost_old_hydrogen_bonds'],[edge])

    def test_membrane_depth_does_not_override_water_channel_connectivity(self):
        grid=np.zeros((5,5,5),dtype=bool)
        grid[2,2,:]=True
        points=np.stack(np.meshgrid(np.arange(5),np.arange(5),np.arange(5),indexing='ij'),axis=-1).reshape(-1,3)
        mask=np.zeros_like(grid);mask[2,2,2]=True
        frame=dict(origin=[2.,2.,2.],normal=[0.,0.,1.],half_width_A=.5)
        classes,_=_boundary_connection_classes(grid,points,mask.ravel(),frame)
        self.assertEqual(classes.tolist(),['open_water_boundary_only'])
        grid[:,2,2]=True
        classes,_=_boundary_connection_classes(grid,points,mask.ravel(),frame)
        self.assertEqual(classes.tolist(),['open_both_boundaries'])
        grid[:]=False;grid[:,2,2]=True
        classes,_=_boundary_connection_classes(grid,points,mask.ravel(),frame)
        self.assertEqual(classes.tolist(),['open_membrane_boundary_only'])

    def test_declared_covalent_topology_does_not_validate_geometry(self):
        def report(distance):
            atoms=[dict(id='A:13:SG',element='S',coordinates=[0.,0.,0.]),
                   dict(id='B:1:CAB',element='C',coordinates=[distance,0.,0.])]
            return covalent_geometry_evidence(atoms,[('A:13:SG','B:1:CAB')])[0]
        for distance in (1.18,7.817):
            record=report(distance)
            self.assertEqual(record['screen_status'],'gross_distance_outlier')
            self.assertFalse(record['geometry_validated'])
            self.assertAlmostEqual(record['distance_A'],distance)
        ordinary=report(1.955)
        self.assertTrue(ordinary['radius_screen_pass'])
        self.assertFalse(ordinary['geometry_validated'])

    def test_voxel_protocol_change_prevents_unqualified_comparison(self):
        parent=dict(atoms=[],targets=[],hydrogen_bonds=[],protocol={'interpretation':'test'},
            cavities={'volume_A3':5.,'spacing_A':.6})
        child=dict(parent,cavities={'volume_A3':4.,'spacing_A':1.2})
        delta=compare_diagnoses(parent,child)
        self.assertFalse(delta['protocol_unchanged'])
        self.assertFalse(delta['cavity_grid_unchanged'])

    def test_json_and_in_memory_metadata_compare_by_value(self):
        parent=dict(atoms=[],targets=[],hydrogen_bonds=[],protocol={'interpretation':'test'},
            chemistry={'covalent_bonds':[['A:13:SG','B:1:CAB']]},
            cavities={'volume_A3':5.,'grid_shape':[5,6,7]})
        child=dict(parent,chemistry={'covalent_bonds':[('A:13:SG','B:1:CAB')]},
            cavities={'volume_A3':5.,'grid_shape':(5,6,7)})
        delta=compare_diagnoses(parent,child)
        self.assertTrue(delta['protocol_unchanged'])
        self.assertTrue(delta['cavity_grid_unchanged'])

    def test_reference_membrane_method_survives_coordinate_frame_change(self):
        frame=dict(origin=[0.,0.,0.],normal=[0.,0.,1.],half_width_A=17.,
            reference_sha256='reference',protocol='full-chain CA fit',source_sha256='parent')
        parent=dict(atoms=[],targets=[],hydrogen_bonds=[],protocol={'interpretation':'test'},structure_sha256='parent',
            cavities={'volume_A3':5.,'membrane':frame})
        moved=dict(frame,origin=[10.,0.,0.],normal=[1.,0.,0.],source_sha256='candidate')
        child=dict(parent,structure_sha256='candidate',cavities={'volume_A3':5.,'membrane':moved})
        delta=compare_diagnoses(parent,child)
        self.assertTrue(delta['protocol_unchanged'])
        self.assertFalse(delta['membrane_frame_unchanged'])
        self.assertEqual(delta['membrane_frame_source_binding'],{'parent':True,'candidate':True})
        del moved['reference_sha256']
        self.assertFalse(compare_diagnoses(parent,child)['protocol_unchanged'])


if __name__=='__main__':
    unittest.main()
