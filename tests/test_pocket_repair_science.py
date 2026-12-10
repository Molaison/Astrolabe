"""Scientific geometry controls; optional frozen-parent replay is explicit."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from Bio.PDB.Atom import Atom
from Bio.SeqUtils import seq1
from astrolabe.mutators.pocket_node_geometry import PocketEnvironment, sidechain_polar_atoms
from astrolabe.mutators.pocket_targets import atom_sasa
from astrolabe.mutators import vdm_geometry as geometry


class FixedBurialControls(unittest.TestCase):
    def environment(self, variable_blockers):
        structure=Structure('burial_control')
        model=Model(0)
        structure.add(model)
        chain=Chain('A')
        model.add(chain)
        for index in range(2):
            residue=Residue((' ',index+1,' '),'ALA','')
            chain.add(residue)
            for j,name in enumerate(('N','CA','C','O')):
                residue.add(Atom(name,np.array([50.+10*index,j*1.5,0.]),0.,1.,' ',f'{name:>4}',j,element=name[0]))
        blockers=[np.eye(3)[axis]*sign*2.4 for axis in range(3) for sign in (-1,1)]
        if variable_blockers:
            residue=chain.child_list[1]
        else:
            fixed=Chain('B')
            model.add(fixed)
            residue=Residue(('H_CTL',1,' '),'CTL','')
            fixed.add(residue)
        for i,xyz in enumerate(blockers):
            name=f'X{i}'
            residue.add(Atom(name,xyz,0.,1.,' ',f'{name:>4}',20+i,element='C'))
        atom=dict(id='A:1:OG',atom_name='OG',element='O',coordinates=[0.,0.,0.],
                  roles=['acceptor'],position_one_based=1,chain='A',group='protein_sidechain')
        report=dict(atoms=[atom],targets=[],cavities={},
                    protocol=dict(sphere_points=960,sasa_probe_radius_A=1.4,buried_sasa_A2=.5))
        return PocketEnvironment(model,'A',[0,1],report),atom,blockers

    def test_immutable_occluders_prove_burial(self):
        environment,atom,_=self.environment(False)
        result=environment.fixed_buried_obligations({'OG':[0.,0.,0.]},[atom])
        self.assertEqual([r['atom_id'] for r in result],['A:1:OG'])
        self.assertEqual(result[0]['sasa_upper_bound_A2'],0.)

    def test_mutable_occluders_do_not_prove_burial(self):
        environment,atom,blockers=self.environment(True)
        self.assertEqual(environment.fixed_buried_obligations({'OG':[0.,0.,0.]},[atom]),[])
        actual=[atom]+[dict(element='C',coordinates=x) for x in blockers]
        self.assertEqual(atom_sasa(actual)[0],0.)


class MainchainTargetControls(unittest.TestCase):
    def test_sidechain_change_keeps_backbone_target_and_can_support_a_mainchain_partner(self):
        unit=json.loads((Path(__file__).parent/'fixtures/pocket_pair_geometry.json').read_text())['pairs'][0]['first']
        model=Model(0)
        chain=Chain('A');model.add(chain)
        residue=Residue((' ',1,' '),'ALA','');chain.add(residue)
        for i,(name,xyz) in enumerate(dict(unit['backbone'],CB=unit['sidechain']['CB']).items()):
            residue.add(Atom(name,np.array(xyz),0.,1.,' ',f'{name:>4}',i,element=name[0]))
        polar=sidechain_polar_atoms('K',unit['sidechain'],residue,'A',0)
        donor=next(a for a in polar if a['atom_name']=='NZ')
        direction=np.array(donor['hydrogens'][0])-donor['coordinates']
        direction/=np.linalg.norm(direction)
        oxygen=np.array(donor['coordinates'])+2.8*direction
        partner=dict(id='B:1:O',chain='B',residue_number=1,insertion_code='',position_one_based=1,
            residue_name='ALA',group='protein_backbone',atom_name='O',element='O',roles=['acceptor'],
            coordinates=oxygen.tolist(),hydrogens=[],heavy_neighbors=[(oxygen+1.2*direction).tolist()],excluded_partner_ids=[])
        own=dict(partner,id='A:1:O',chain='A',coordinates=unit['backbone']['O'],heavy_neighbors=[unit['backbone']['C']])
        diagnosis=dict(atoms=[own,partner],targets=[own['id'],partner['id']],cavities={},
            protocol=dict(sphere_points=960,sasa_probe_radius_A=1.4,buried_sasa_A2=.5))
        evidence=PocketEnvironment(model,'A',[0],diagnosis).evidence(0,'K',unit['sidechain'])
        self.assertEqual(evidence['removed_target_ids'],[])
        self.assertIn('B:1:O',evidence['target_ids'])
        self.assertTrue(any(b['donor']=='A:1:NZ' and b['acceptor']=='B:1:O' for b in evidence['direct_hydrogen_bonds']))


class FrozenParentRepairReplay(unittest.TestCase):
    def test_keep_keeps_parent_precision_but_repack_writes_new_geometry(self):
        from astrolabe.mutators.vdm_ligand_preview import write_ligand_preview
        import tempfile
        path = os.environ.get('ASTROLABE_POCKET_REPAIR_REPLAY')
        if not path:
            self.skipTest('Explicit frozen-parent replay configuration was not supplied')
        config = json.loads(Path(path).read_text())
        src = Path(json.loads(Path(config['diagnosis']).read_text())['structure'])
        model, residues, seq = geometry.read_structure(src, 'A')
        features = dict(receptor_chain='A', ligand_chain='B', ligand_ccd='ZBV',
                        residue_positions={r.id[1]: i for i, r in enumerate(residues)},
                        covalent_bonds=[(('A', 12, 'SG'), ('B', 0, 'CAB'))])
        pos = 111
        ser = residues[pos]
        self.assertEqual(seq[pos], 'S')
        names = ('CB', 'OG')
        coords = np.array([ser[n].coord.copy() for n in names])
        placement = dict(position=pos, residue_number=ser.id[1], to='S', repair_action='keep')
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'test.cif'
            selected = [(placement, names, coords, None)]
            write_ligand_preview(src, model, features, selected, seq, out)
            _, copy, _ = geometry.read_structure(out, 'A')
            for n in names:
                np.testing.assert_array_equal(copy[pos][n].coord, ser[n].coord)
                self.assertEqual(copy[pos][n].serial_number, ser[n].serial_number)
            placement['to'] = 'A'
            with self.assertRaisesRegex(ValueError, 'KEEP'):
                write_ligand_preview(src, model, features, selected, seq, out)
            placement.update(to='S', repair_action='repack')
            coords[1, 0] += 0.1
            write_ligand_preview(src, model, features, selected, seq, out)
            _, copy, _ = geometry.read_structure(out, 'A')
            np.testing.assert_allclose(copy[pos]['OG'].coord, coords[1], atol=0.00051)

    def test_real_depolarization_preserves_fixed_heavy_atoms_and_reports_delta(self):
        path=os.environ.get('ASTROLABE_POCKET_REPAIR_REPLAY')
        if not path:
            self.skipTest('Explicit frozen-parent replay configuration was not supplied')
        config=json.loads(Path(path).read_text())
        report=json.loads(Path(config['diagnosis']).read_text())
        node_report=json.loads(Path(config['nodes']).read_text())
        nodes=node_report['nodes']
        self.assertEqual(sum(n['action']=='keep' for n in nodes),55)
        self.assertFalse({7,12,14,15}.intersection(n['position'] for n in nodes))
        node=next(n for n in nodes if n['action']=='depolarize' and n['position']==111 and n['residue_type']=='A')
        model,residues,sequence=geometry.read_structure(report['structure'],'A')
        sequence2=sequence[:111]+'A'+sequence[112:]
        placed=dict(chain='A',position_zero_based=111,residue_type='A',
                    sidechain_policy='template',coordinates=node['coordinates'])
        other={c.id:''.join(seq1(r.resname) for r in c if r.id[0]==' ') for c in model if c.id!='A'}
        result=dict(status='proposed',designed_sequence=sequence2,metadata=dict(
            structure_sha256=report['structure_sha256'],binder_chain='A',
            original_binder_sequence=sequence,target_sequences_before=other,placed_sidechains=[placed]))
        prefix=Path(config['output_prefix'])
        preview=prefix.with_suffix('.cif')
        geometry.write_preview(report['structure'],result,preview)
        candidate,_,_=geometry.read_structure(preview,'A')
        changed=set()
        for chain in model:
            for residue in chain:
                for atom in residue:
                    if chain.id=='A' and residue.id==residues[111].id and atom.name not in geometry.MAINCHAIN:
                        continue
                    observed=candidate[chain.id][residue.id][atom.name].coord
                    if not np.array_equal(observed,atom.coord):
                        changed.add((chain.id,residue.id,atom.name))
        self.assertEqual(changed,set())
        output=prefix.with_suffix('.json')
        command=[sys.executable,'-m','astrolabe','design','pocket-diagnose','--structure',str(preview),
                 '--ligand','B','1','ZBV','--ccd',config['ccd'],'--covalent-bonds',config['covalent_config'],
                 '--compare',config['diagnosis'],'--output',str(output)]
        if config.get('membrane_frame'):
            command.extend(['--membrane-frame',config['membrane_frame']])
        completed=subprocess.run(command,text=True,capture_output=True)
        prefix.with_suffix('.log').write_text(completed.stdout+completed.stderr)
        self.assertEqual(completed.returncode,0,completed.stderr[-2000:])
        diagnosed=json.loads(output.read_text())
        cavities=diagnosed['cavities']
        self.assertAlmostEqual(sum(cavities['enclosed_component_volumes_A3']),
            cavities['class_volumes_A3'].get('enclosed',0.),places=9)
        self.assertEqual(sum(len(c['voxel_ids']) for c in cavities['enclosed_component_details']),
            cavities['class_counts'].get('enclosed',0))
        delta=diagnosed['comparison']
        self.assertTrue(delta['protocol_unchanged'])
        self.assertTrue(delta['cavity_grid_unchanged'])
        self.assertEqual(delta['removed_original_targets'],['A:112:OG'])
        self.assertNotIn('A:112:OG',delta['repaired_original_targets'])
        self.assertEqual(delta['new_geometric_buns'],[])
        self.assertGreater(delta['cavity_volume_change_A3'],0.)
        evidence=dict(parent_sha256=report['structure_sha256'],node_id=node['node_id'],
                      preview=str(preview),fixed_heavy_atom_changes=0,comparison=delta)
        prefix.with_suffix('.evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')


if __name__=='__main__':
    unittest.main()
