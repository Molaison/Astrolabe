"""Native pair geometry controls for lazy sequence projection and reference budgets."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from Bio.PDB import PDBIO
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from Bio.PDB.Atom import Atom
from Bio.SeqUtils import seq3
from astrolabe.mutators.vdm_geometry import propose_pair, propose_pair_inventory


class NativePairContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        fixture = json.loads((Path(__file__).parent / 'fixtures/pocket_pair_geometry.json').read_text())
        self.pair = fixture['pairs'][0]
        self.library = self.root / 'library.json'
        self.library.write_text(json.dumps(dict(schema_version=2, pairs=[self.pair])))

    def parent(self, aa):
        structure = Structure('native_pair')
        model = Model(0)
        structure.add(model)
        for chain_id, role in [('A', 'first'), ('B', 'second')]:
            chain = Chain(chain_id)
            model.add(chain)
            unit = self.pair[role]
            identity = aa if chain_id == 'A' else unit['aa']
            residue = Residue((' ', 1, ' '), seq3(identity).upper(), '')
            chain.add(residue)
            coords = dict(unit['backbone'])
            coords.update(unit['sidechain'] if identity == unit['aa'] else {'CB': unit['sidechain']['CB']})
            for serial, (name, xyz) in enumerate(coords.items(), 1):
                residue.add(Atom(name, np.asarray(xyz, float), 20., 1., ' ', f'{name:>4}', serial, element=name[0]))
        path = self.root / ('parent_' + aa + '.pdb')
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(path))
        return path

    def arguments(self, parent_aa='A', reference='A', total=1):
        return dict(structure_path=self.parent(parent_aa), binder_chain='A', binder_sequence=parent_aa,
                    mutable_positions=[0], library_path=self.library, reference_sequence=reference,
                    max_total_mutations=total, max_edits=1, parameters={'pair_types':'all'},
                    sites=[dict(chain='A',position=1,residue_type=None,sequence='mutable',sidechain='template'),
                           dict(chain='B',position=1,residue_type=None,sequence='fixed',sidechain='fixed')])

    def test_native_fixed_partner_proposal(self):
        result = propose_pair(**self.arguments())
        self.assertEqual(result['status'], 'proposed')
        self.assertEqual(result['designed_sequence'], 'K')
        self.assertEqual(result['metadata']['total_mutations'], 1)
        self.assertEqual(len(result['metadata']['edits']), 1)
        self.assertTrue(result['metadata']['fixed_site_identities_unchanged'])
        fixed = result['metadata']['placed_sidechains'][1]
        self.assertLess(fixed['max_original_atom_displacement_A'], 1e-8)

    def test_reference_restoration_with_zero_remaining_budget(self):
        result = propose_pair(**self.arguments(reference='K', total=0))
        self.assertEqual(result['status'], 'proposed')
        self.assertEqual(result['designed_sequence'], 'K')
        self.assertEqual(result['metadata']['total_mutations'], 0)

    def test_reference_budget_rejects_new_mutation(self):
        self.assertEqual(propose_pair(**self.arguments(total=0))['status'], 'no_match')

    def test_inventory_retains_same_identity_geometry(self):
        result = propose_pair_inventory(**self.arguments(parent_aa='K',reference='K',total=0), include_bank=True)
        self.assertEqual(result['status'], 'proposed')
        self.assertEqual(result['designed_sequence'], 'K')
        self.assertEqual(result['metadata']['edits'], [])
        self.assertTrue(result['candidate_bank'])

if __name__ == '__main__':
    unittest.main()
