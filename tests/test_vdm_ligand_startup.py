"""Reject unsupported vdM chemistry and mask settings before model dispatch."""
import unittest

from astrolabe.config.backend_startup import validate_backend_settings


def options(**updates):
    return dict(python_bin='/python', repo_path='/designer', database_path='/database',
                cg_atommap='/ligand.json', output_dir='/output', **updates)


def errors(settings):
    return validate_backend_settings('mutator', 'vdm_ligand', settings,
                                     path='mutator.vdm', check_paths=False)


class VdmStartupControls(unittest.TestCase):
    def test_local_head_requires_repair_and_explicit_boolean(self):
        self.assertTrue(errors(options(local_first=True)))
        valid = options(pocket_repairs=True, multi_site=True, placement_format='manifest',
                        pair_library_path='/pairs.json', local_first=True)
        self.assertFalse(errors(valid))
        self.assertTrue(errors(dict(valid, local_first="true")))

    def test_legacy_and_indexed_inputs_have_explicit_mask_semantics(self):
        for settings in (options(), options(multi_site=True, placement_format='manifest',
                         fallback_to_all_mutable_if_selector_empty=False,
                         map_sequence_positions_to_pdb_residues=True)):
            with self.subTest(settings=settings):
                self.assertEqual(errors(settings), [])

    def test_mask_expansion_and_unmapped_numbering_are_rejected(self):
        for field, wrong in (('fallback_to_all_mutable_if_selector_empty', True),
                             ('map_sequence_positions_to_pdb_residues', False)):
            with self.subTest(field=field):
                self.assertTrue(any(field in message for message in errors(options(**{field: wrong}))))

    def test_repair_requires_multisite_manifest_and_explicit_pair_source(self):
        valid = options(pocket_repairs=True, multi_site=True, placement_format='manifest',
                        pair_library_path='/pairs.json')
        self.assertEqual(errors(valid), [])
        for field in ('multi_site', 'placement_format', 'pair_library_path'):
            changed = valid.copy()
            changed.pop(field)
            with self.subTest(field=field):
                self.assertTrue(errors(changed))

    def test_booleans_and_worker_counts_keep_their_declared_types(self):
        for field, wrong in (('multi_site', 'true'), ('pocket_repairs', 1),
                             ('fallback_to_all_mutable_if_selector_empty', 0),
                             ('map_sequence_positions_to_pdb_residues', 1),
                             ('scan_workers', True), ('scan_workers', 33)):
            with self.subTest(field=field, value=wrong):
                self.assertTrue(any(field in message for message in errors(options(**{field: wrong}))))


if __name__ == '__main__':
    unittest.main()
