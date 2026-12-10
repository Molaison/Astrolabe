"""Behavioral checks for declared CCD/covalent sources at the public startup boundary.

These tests bind real coordinate and CCD records. They do not construct a model,
substitute evaluator scores, or monkeypatch the chemical validation.
"""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, InputFactory, Ligand, ProteinChain
from astrolabe.core.structure_chemistry import validate_declared_source_config


CCD = """data_LIG
_chem_comp.id LIG
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_leaving_atom_flag
CAB C N
C2 C N
H1 H Y
H2 H N
H3 H N
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
CAB C2 SING
CAB H1 SING
CAB H2 SING
CAB H3 SING
#
"""


def atom_line(serial, name, component, chain, x, y, element):
    record = "ATOM" if chain == "A" else "HETATM"
    return (f"{record:<6}{serial:5d} {name:^4} {component:>3} {chain}{1:4d}    "
            f"{x:8.3f}{y:8.3f}{0.:8.3f}{1.:6.2f}{20.:6.2f}          {element:>2}\n")


class DeclaredVdmSourceTests(unittest.TestCase):
    def setUp(self):
        global_config.reset()
        self.tmp = tempfile.TemporaryDirectory(prefix="vdm-declared-source-")
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(global_config.reset)
        self.path = Path(self.tmp.name) / "source.pdb"
        self.rows = [
            ("N", "CYS", "A", 0., 0., "N"),
            ("CA", "CYS", "A", 1., 0., "C"),
            ("C", "CYS", "A", 2., 0., "C"),
            ("O", "CYS", "A", 3., 0., "O"),
            ("CB", "CYS", "A", 1., 1.5, "C"),
            ("SG", "CYS", "A", 1., 3., "S"),
            ("CAB", "LIG", "B", 2.8, 3., "C"),
            ("C2", "LIG", "B", 4.2, 3., "C"),
        ]
        self.write_source()
        self.cfg = OmegaConf.create({
            "proposal_only": True,
            "seqs": {"A": "C", "B": "LIG"},
            "types": {"A": "protein", "B": "c"},
            "seed": 20274993,
            "user_ccd": CCD,
            "covalent_bonds": [{
                "atom1": {"chain_id": "A", "resseq": 1, "atom_name": "SG"},
                "atom2": {"chain_id": "B", "resseq": 1, "atom_name": "CAB"},
            }],
        })

    def write_source(self):
        self.path.write_text("".join(atom_line(i, *row)
                                     for i, row in enumerate(self.rows, 1)) + "END\n")

    def preflight(self, *, kind="vdm_ligand", options=None, cfg=None, records=None):
        return validate_declared_source_config(
            self.cfg if cfg is None else cfg,
            [("Frozen", "generated_structure", {},
              {"initial_structures": {"AB": str(self.path)}})],
            [("VDMLigand", kind, {"multi_site": True} if options is None else options)],
            {"default": {"evaluator": "Frozen", "mutators": ["VDMLigand"], "oligo": ["AB"]}},
            record=None if records is None else records.append,
        )

    def folding_input(self):
        factory = InputFactory()
        factory.reset_from_task(self.cfg)
        return Input(
            name="AB",
            chains=(ProteinChain(id="A", sequence="C", ptms=()),
                    Ligand(id="B", ccd_ids=("LIG",))),
            rng_seeds=(20274993,), user_ccd=CCD,
            conditions=factory.project_conditions("AB", {"A": 1, "B": 1}),
        )

    def test_multisite_vdm_binds_real_atoms_ccd_and_endpoints(self):
        records = []
        reports = self.preflight(records=records)
        self.assertEqual(len(reports), 1)
        self.assertEqual(len(records), 1)
        chemistry = records[0].chemistry
        self.assertEqual(chemistry.condition_signature(),
                         ((("A", 1, "SG"), ("B", 1, "CAB"), True, None),))
        records[0].verify(self.path, self.folding_input())

    def test_single_site_missing_or_non_boolean_opt_in_is_rejected(self):
        for options in ({}, {"multi_site": False}, {"multi_site": "true"}, {"multi_site": 1}):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, "multi-site VDMLigand"):
                    self.preflight(options=options)

    def test_predocker_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "without a Predocker"):
            self.preflight(options={"multi_site": True, "predocker": {"backend": "anything"}})

    def test_unqualified_mutator_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "multi-site VDMLigand"):
            self.preflight(kind="mpnn", options={"backend": "ligandmpnn"})

    def test_guided_membranempnn_control_still_binds(self):
        self.assertEqual(len(self.preflight(
            kind="mpnn", options={"backend": "membranempnn", "membrane_reference": "source"}
        )), 1)

    def test_missing_membrane_reference_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "guided MembraneMPNN"):
            self.preflight(kind="mpnn", options={"backend": "membranempnn"})

    def test_search_instead_of_proposal_only_is_still_rejected(self):
        self.cfg.proposal_only = False
        with self.assertRaisesRegex(ValueError, "qualified only for --proposal-only"):
            self.preflight()

    def test_protein_sequence_mismatch_is_rejected(self):
        self.cfg.seqs.A = "AC"
        with self.assertRaisesRegex(ValueError, "Complete protein sequence"):
            self.preflight()

    def test_missing_backbone_atom_is_rejected(self):
        self.rows = [row for row in self.rows if row[0] != "O"]
        self.write_source()
        with self.assertRaisesRegex(ValueError, "complete canonical backbone"):
            self.preflight()

    def test_missing_covalent_endpoint_is_rejected(self):
        self.rows = [row for row in self.rows if row[0] != "SG"]
        self.write_source()
        with self.assertRaisesRegex(ValueError, "endpoint atom is absent"):
            self.preflight()

    def test_incomplete_ligand_heavy_atom_set_is_rejected(self):
        self.rows = [row for row in self.rows if row[0] != "C2"]
        self.write_source()
        with self.assertRaisesRegex(ValueError, "heavy atoms differ"):
            self.preflight()

    def test_missing_ccd_leaving_atom_flag_is_rejected(self):
        self.cfg.user_ccd = CCD.replace("H1 H Y", "H1 H N")
        with self.assertRaisesRegex(ValueError, "leaving hydrogen"):
            self.preflight()

    def test_retained_leaving_hydrogen_is_rejected(self):
        self.rows.append(("H1", "LIG", "B", 2.8, 4., "H"))
        self.write_source()
        with self.assertRaisesRegex(ValueError, "cannot retain its leaving atom"):
            self.preflight()

    def test_source_coordinate_change_invalidates_authorization(self):
        records = []
        self.preflight(records=records)
        self.rows[0] = ("N", "CYS", "A", 0.125, 0., "N")
        self.write_source()
        with self.assertRaisesRegex(ValueError, "coordinates changed"):
            records[0].verify(self.path, self.folding_input())

    def test_changed_ccd_invalidates_authorization(self):
        records = []
        self.preflight(records=records)
        changed = replace(self.folding_input(), user_ccd=CCD + "\n# changed declaration\n")
        with self.assertRaisesRegex(ValueError, "USER_CCD changed"):
            records[0].verify(self.path, changed)

    def encoded_source(self, *, endpoint="CAB", order="sing", kind="covale",
                       extra=False, duplicate_id=False, symmetry="1_555"):
        import gemmi
        structure = gemmi.read_structure(str(self.path))
        structure.setup_entities()
        structure.assign_label_seq_id()
        document = structure.make_mmcif_document()
        block = document.sole_block()
        fields = ("label_asym_id", "label_comp_id", "label_seq_id", "label_atom_id",
                  "auth_asym_id", "auth_seq_id")
        atoms = [list(row) for row in block.find(["_atom_site." + field for field in fields])]
        def address(chain, name):
            return next(row for row in atoms if row[4] == chain and row[3] == name)
        columns = ["id", "conn_type_id", "pdbx_value_order"]
        for number in (1, 2):
            columns.extend(f"ptnr{number}_" + field for field in fields)
        columns.extend(("ptnr1_symmetry", "ptnr2_symmetry"))
        loop = block.init_loop("_struct_conn.", columns)
        loop.add_row(["c1", kind, order, *address("A", "SG"), *address("B", endpoint),
                      symmetry, symmetry])
        if extra or duplicate_id:
            loop.add_row(["c1" if duplicate_id else "c2", "covale", "sing",
                          *address("A", "CB"), *address("B", "C2"), "1_555", "1_555"])
        self.path = Path(self.tmp.name) / "source.cif"
        document.write_file(str(self.path))

    def test_matching_encoded_single_bond_is_verified_without_removal(self):
        self.encoded_source()
        original = self.path.read_bytes()
        records = []
        self.assertEqual(len(self.preflight(records=records)), 1)
        records[0].verify(self.path, self.folding_input())
        self.assertEqual(self.path.read_bytes(), original)

    def test_encoded_endpoint_mismatch_is_rejected(self):
        self.encoded_source(endpoint="C2")
        with self.assertRaisesRegex(ValueError, "differ from the declared endpoints"):
            self.preflight()

    def test_extra_encoded_bond_is_rejected(self):
        self.encoded_source(extra=True)
        with self.assertRaisesRegex(ValueError, "differ from the declared endpoints"):
            self.preflight()

    def test_duplicate_encoded_identity_is_rejected(self):
        self.encoded_source(duplicate_id=True)
        with self.assertRaisesRegex(ValueError, "unique IDs"):
            self.preflight()

    def test_non_single_or_unknown_encoded_order_is_rejected(self):
        for order in ("doub", "?"):
            with self.subTest(order=order):
                self.path = Path(self.tmp.name) / "source.pdb"
                self.encoded_source(order=order)
                with self.assertRaisesRegex(ValueError, "explicit covalent single bonds"):
                    self.preflight()

    def test_non_covalent_connection_type_is_rejected(self):
        self.encoded_source(kind="metalc")
        with self.assertRaisesRegex(ValueError, "explicit covalent single bonds"):
            self.preflight()

    def test_symmetry_connection_is_rejected(self):
        self.encoded_source(symmetry="2_555")
        with self.assertRaisesRegex(ValueError, "symmetry-related atoms"):
            self.preflight()

    def test_unparsed_nonempty_connection_table_is_rejected(self):
        # Gemmi returns zero connections when a required category column is absent.
        # Those explicit but malformed records must not become declaration-only input.
        for tag in ("id", "conn_type_id", "ptnr1_label_atom_id"):
            with self.subTest(missing_tag=tag):
                self.path = Path(self.tmp.name) / "source.pdb"
                self.encoded_source()
                text = self.path.read_text().replace(
                    f"_struct_conn.{tag}\n", f"_struct_conn.missing_{tag}\n")
                self.path.write_text(text)
                with self.assertRaisesRegex(ValueError, "explicit unique identities"):
                    self.preflight()

    def test_pdb_conect_remains_rejected_without_an_order_reader(self):
        text = self.path.read_text().replace("END\n", "CONECT    6    7\nEND\n")
        self.path.write_text(text)
        with self.assertRaisesRegex(ValueError, "PDB CONECT topology"):
            self.preflight()

    def test_fixed_ccd_literal_uses_same_physical_component(self):
        self.cfg.seqs.B = "+LIG"
        records = []
        self.assertEqual(len(self.preflight(records=records)), 1)
        self.assertEqual(records[0].chemistry.chains[1].sequence, "LIG")
        records[0].verify(self.path, self.folding_input())

    def test_repeated_fixed_marker_does_not_become_a_valid_ccd(self):
        self.cfg.seqs.B = "++LIG"
        with self.assertRaisesRegex(ValueError, "does not bind its explicit USER_CCD"):
            self.preflight()


if __name__ == "__main__":
    unittest.main()
