from __future__ import annotations

import json
import io
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure
from omegaconf import OmegaConf
from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, Ligand, ProteinChain, Template
from astrolabe.evaluators.rf3 import (
    RoseTTAFold3Evaluator,
    _chemical_component_atom_names_from_cif,
)
from astrolabe.evaluators.wrappers.rf3 import (
    RF3RunnerRequest,
    RF3RunnerResponse,
    RF3RunnerService,
    rf3_setup,
)


def _protein_chain(
    *,
    chain_id: str = "A",
    sequence: str = "ACDE",
    unpaired_msa: str = "",
    templates: list[Template] | None = None,
) -> ProteinChain:
    return ProteinChain(
        id=chain_id,
        sequence=sequence,
        ptms=[],
        unpaired_msa=unpaired_msa,
        paired_msa="",
        templates=templates or [],
    )


def _write_protein_pdb(path: Path, *, chain_id: str, resnames: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    serial = 1
    x = 0.0
    atom_specs = [
        ("N", "N"),
        ("CA", "C"),
        ("C", "C"),
        ("O", "O"),
        ("CB", "C"),
    ]
    for resseq, resname in enumerate(resnames, start=1):
        for atom_name, element in atom_specs:
            if resname == "GLY" and atom_name == "CB":
                continue
            x += 1.0
            lines.append(
                f"ATOM  {serial:5d} {atom_name:<4} {resname:>3} {chain_id}{resseq:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00          {element:>2}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _single_chain_mmcif_text(path: Path) -> str:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("template", str(path))
    out = io.StringIO()
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(out)
    return out.getvalue()


def _write_ligand_pdb(
    path: Path,
    *,
    chain_id: str,
    resname: str,
    resseq: int,
    atoms: list[tuple[str, float, float, float, str]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for serial, (atom_name, x, y, z, element) in enumerate(atoms, start=1):
        lines.append(
            f"HETATM{serial:5d} {atom_name:<4} {resname:>3} {chain_id}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2}"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_ligand_cif(
    path: Path,
    *,
    chain_id: str,
    resname: str,
    resseq: int,
    atoms: list[tuple[str, float, float, float, str]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    structure = Structure("ligand")
    model = Model(0)
    chain = Chain(chain_id)
    residue = Residue((f"H_{resname}", resseq, " "), resname, "")
    for serial, (atom_name, x, y, z, element) in enumerate(atoms, start=1):
        residue.add(
            Atom(
                atom_name,
                np.array([x, y, z], dtype=float),
                20.0,
                1.0,
                " ",
                atom_name,
                serial,
                element=element,
            )
        )
    chain.add(residue)
    model.add(chain)
    structure.add(model)
    writer = MMCIFIO()
    writer.set_structure(structure)
    writer.save(str(path))
    return path


def _write_component_cif(path: Path, *, component_id: str = "R13SB") -> Path:
    path.write_text(
        f"""data_{component_id}
#
_chem_comp.id {component_id}
_chem_comp.name '13-cis-retinal covalent-ready'
_chem_comp.type 'NON-POLYMER'
_chem_comp.formula 'C20H28'
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp.pdbx_synonyms ?
_chem_comp.formula_weight 268.444
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
{component_id} C1 C 0 0.0 0.0 0.0
{component_id} C15 C 0 1.0 0.0 0.0
{component_id} H1 H 0 0.0 1.0 0.0
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
{component_id} C1 C15 SING N
{component_id} C1 H1 SING N
#
""",
        encoding="utf-8",
    )
    return path


def _ligand_atom_names(path: Path, *, chain_id: str, resname: str) -> list[str]:
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    structure = parser.get_structure("ligand", str(path))
    atom_names: list[str] = []
    for model in structure:
        for chain in model:
            if str(chain.id).strip() != chain_id:
                continue
            for residue in chain:
                if str(residue.get_resname()).strip() != resname:
                    continue
                atom_names.extend(str(atom.get_name()).strip() for atom in residue.get_atoms())
    return atom_names




def test_rf3_prepare_input_materializes_templated_protein_as_structure_start(
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    global_config.input_factory.channel = None
    global_config.current_run_state.step = 4

    protein_template_pdb = _write_protein_pdb(
        tmp_path / "protein_template.pdb",
        chain_id="A",
        resnames=["ALA", "ALA", "ALA", "ALA"],
    )
    source_path = _write_ligand_pdb(
        tmp_path / "channel_input.pdb",
        chain_id="L",
        resname="R13",
        resseq=101,
        atoms=[
            ("C1", 14.5, 11.2, 10.0, "C"),
            ("C2", 15.5, 11.2, 10.0, "C"),
        ],
    )
    protein_template = Template(
        mmcif=_single_chain_mmcif_text(protein_template_pdb),
        query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3},
    )

    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create(
            {
                "fixed_ligands": {
                    "B": {
                        "source": "structure_residue",
                        "structure_path": str(source_path),
                        "residue": {
                            "chain_id": "L",
                            "resname": "R13",
                            "resseq": 101,
                            "icode": "",
                        },
                    }
                },
                "template_selection": ["B/R13/1/*"],
                "ground_truth_conformer_selection": ["B/R13/1/*"],
            }
        ),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[
                _protein_chain(
                    sequence="GYSF",
                    unpaired_msa=">query\nGYSF\n",
                    templates=[protein_template],
                ),
                Ligand(id="B", ccd_ids=["R13"]),
            ],
            rng_seeds=[7],
            bonded_atom_pairs=[(("A", 2, "CA"), ("B", 1, "C1"))],
        )
    }

    prepared = evaluator.prepare_input(inputs, runtime_config={"step": 4})
    request = prepared["AB"]
    payload = json.loads(request.prepared_input_path.read_text(encoding="utf-8"))
    protein_component = payload["components"][0]

    assert set(protein_component) == {"path", "msa_paths"}
    assert protein_component["path"].endswith("step_004_AB__A_protein_template.pdb")
    assert protein_component["msa_paths"] == {"A": protein_component["msa_paths"]["A"]}
    assert Path(protein_component["msa_paths"]["A"]).is_file()
    protein_template_text = Path(protein_component["path"]).read_text(encoding="utf-8")
    assert " GLY A   1" in protein_template_text
    assert " TYR A   2" in protein_template_text
    assert " SER A   3" in protein_template_text
    assert " PHE A   4" in protein_template_text
    assert " ALA A" not in protein_template_text
    assert payload["components"][1]["path"].endswith("step_004_AB__B_conformer.cif")
    assert payload["bonds"] == [["A/TYR/2/CA", "B/R13/1/C1"]]
    assert payload["template_selection"] == ["B/R13/1/*", "A"]
    assert payload["ground_truth_conformer_selection"] == ["B/R13/1/*"]
    assert request.template_selection == ["B/R13/1/*", "A"]
    assert request.ground_truth_conformer_selection == ["B/R13/1/*"]


def test_rf3_prepare_input_uses_structure_residue_even_when_generated_standalone_exists(
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    global_config.input_factory.channel = None
    global_config.current_run_state.step = 0

    source_path = _write_ligand_pdb(
        tmp_path / "channel_input.pdb",
        chain_id="B",
        resname="R13",
        resseq=1,
        atoms=[
            ("C1", 1.0, 2.0, 3.0, "C"),
            ("C2", 2.0, 2.0, 3.0, "C"),
        ],
    )
    standalone_path = _write_ligand_pdb(
        tmp_path / "raw_model_results" / "R13_0001.pdb",
        chain_id="X",
        resname="R13",
        resseq=1,
        atoms=[
            ("C1", 1.0, 2.0, 3.0, "C"),
            ("C2", 2.0, 2.0, 3.0, "C"),
            ("O1", 3.0, 2.0, 3.0, "O"),
        ],
    )
    assert standalone_path.exists()

    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create(
            {
                "fixed_ligands": {
                    "B": {
                        "source": "structure_residue",
                        "structure_path": str(source_path),
                        "residue": {
                            "chain_id": "B",
                            "resname": "R13",
                            "resseq": 1,
                            "icode": "",
                        },
                    }
                }
            }
        ),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[_protein_chain(sequence="ACDE"), Ligand(id="B", ccd_ids=["R13"])],
            rng_seeds=[7],
            bonded_atom_pairs=[(("A", 1, "N"), ("B", 1, "C1"))],
        )
    }

    prepared = evaluator.prepare_input(inputs, runtime_config={"step": 0})
    request = prepared["AB"]
    payload = json.loads(request.prepared_input_path.read_text(encoding="utf-8"))
    conformer_path = Path(payload["components"][1]["path"])

    assert conformer_path.exists()
    assert standalone_path.exists()
    assert _ligand_atom_names(conformer_path, chain_id="B", resname="R13") == ["C1", "C2"]
    assert request.rf3_overrides["add_missing_atoms"] is False


def test_rf3_prepare_input_uses_override_component_cif_name_for_bonds_and_selection(
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    global_config.input_factory.channel = None
    global_config.current_run_state.step = 0

    component_path = _write_component_cif(tmp_path / "R13SB.cif")
    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create(
            {
                "fixed_ligands": {
                    "B": {
                        "source": "override",
                        "path": str(component_path),
                        "ccd_id": "R13SB",
                    }
                },
                "template_selection": ["B/R13SB/1/*"],
                "ground_truth_conformer_selection": ["B/R13SB/1/*"],
            }
        ),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[_protein_chain(sequence="ACDE"), Ligand(id="B", ccd_ids=["R13"])],
            rng_seeds=[7],
            bonded_atom_pairs=[(("A", 1, "N"), ("B", 1, "C15"))],
        )
    }

    prepared = evaluator.prepare_input(inputs, runtime_config={"step": 0})
    request = prepared["AB"]
    payload = json.loads(request.prepared_input_path.read_text(encoding="utf-8"))

    assert payload["components"][1] == {"path": str(component_path.resolve())}
    assert payload["bonds"] == [["A/ALA/1/N", "B/R13SB/1/C15"]]
    assert payload["template_selection"] == ["B/R13SB/1/*"]
    assert payload["ground_truth_conformer_selection"] == ["B/R13SB/1/*"]
    assert request.rf3_overrides["add_missing_atoms"] is False






def test_rf3_prepare_output_uses_structure_residue_atom_set_for_structure_residue_fixed_ligand(
    monkeypatch,
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path

    reference_path = _write_ligand_pdb(
        tmp_path / "reference.pdb",
        chain_id="B",
        resname="R13",
        resseq=1,
        atoms=[
            ("C1", 1.0, 2.0, 3.0, "C"),
            ("C2", 2.0, 2.0, 3.0, "C"),
        ],
    )
    standalone_path = _write_ligand_pdb(
        tmp_path / "raw_model_results" / "R13_0001.pdb",
        chain_id="X",
        resname="R13",
        resseq=1,
        atoms=[
            ("C1", 1.0, 2.0, 3.0, "C"),
            ("C2", 2.0, 2.0, 3.0, "C"),
            ("O1", 3.0, 2.0, 3.0, "O"),
        ],
    )
    assert standalone_path.exists()

    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create(
            {
                "fixed_ligands": {
                    "B": {
                        "source": "structure_residue",
                        "structure_path": str(reference_path),
                        "residue": {
                            "chain_id": "B",
                            "resname": "R13",
                            "resseq": 1,
                            "icode": "",
                        },
                    }
                }
            }
        ),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[_protein_chain(sequence="ACDE"), Ligand(id="B", ccd_ids=["R13"])],
            rng_seeds=[7],
        )
    }
    raw_output_dir = tmp_path / "raw_model_results" / "rf3" / "step_000_AB"
    raw_output_dir.mkdir(parents=True)
    raw_structure_path = _write_ligand_pdb(
        raw_output_dir / "step_000_AB_model.pdb",
        chain_id="B",
        resname="R13",
        resseq=1,
        atoms=[
            ("C1", 1.0, 2.0, 3.0, "C"),
            ("C2", 2.0, 2.0, 3.0, "C"),
            ("O1", 3.0, 2.0, 3.0, "O"),
        ],
    )
    summary_path = raw_output_dir / "step_000_AB_summary_confidences.json"
    summary_path.write_text(
        json.dumps({"overall_plddt": 91.2, "ptm": 0.61, "iptm": 0.72}),
        encoding="utf-8",
    )

    response = RF3RunnerResponse(
        status="success",
        request_id="step_000_AB",
        output_dir=raw_output_dir,
        predicted_structure_path=raw_structure_path,
        summary_confidence_path=summary_path,
        summary_confidences={"overall_plddt": 91.2, "ptm": 0.61, "iptm": 0.72},
        confidences_path=raw_output_dir / "step_000_AB_confidences.json",
        ranking_scores_path=raw_output_dir / "step_000_AB_ranking_scores.csv",
        error=None,
    )

    monkeypatch.setattr(
        "astrolabe.evaluators.rf3._extract_per_residue_plddt_from_structure",
        lambda structure_path: {
            "overall": np.array([0.91, 0.87, 0.83, 0.8], dtype=float),
            "by_chain": {
                "A": np.array([0.91, 0.87, 0.83, 0.8], dtype=float),
            },
        },
    )

    scores = evaluator.prepare_output({"AB": response}, inputs, runtime_config={})

    canonical_path = tmp_path / "structures" / "step_000_AB_model.pdb"
    assert _ligand_atom_names(raw_structure_path, chain_id="B", resname="R13") == ["C1", "C2"]
    assert _ligand_atom_names(canonical_path, chain_id="B", resname="R13") == ["C1", "C2"]
    assert scores.complex_paths["AB"] == canonical_path


def test_rf3_prepare_output_trims_component_cif_and_renames_for_rosetta(
    monkeypatch,
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path

    component_path = _write_component_cif(tmp_path / "R13SB.cif")
    evaluator = RoseTTAFold3Evaluator(
        model_runner=object(),
        output_dir=tmp_path / "raw_model_results" / "rf3",
        rf3_conf=OmegaConf.create(
            {
                "fixed_ligands": {
                    "B": {
                        "source": "override",
                        "path": str(component_path),
                        "ccd_id": "R13SB",
                        "output_resname": "R13",
                    }
                }
            }
        ),
    )
    inputs = {
        "AB": Input(
            name="AB",
            chains=[_protein_chain(sequence="ACDE"), Ligand(id="B", ccd_ids=["R13"])],
            rng_seeds=[7],
        )
    }
    raw_output_dir = tmp_path / "raw_model_results" / "rf3" / "step_000_AB"
    raw_output_dir.mkdir(parents=True)
    raw_structure_path = _write_ligand_cif(
        raw_output_dir / "step_000_AB_model.cif",
        chain_id="B",
        resname="R13SB",
        resseq=1,
        atoms=[
            ("C1", 1.0, 2.0, 3.0, "C"),
            ("C15", 2.0, 2.0, 3.0, "C"),
            ("O1", 3.0, 2.0, 3.0, "O"),
        ],
    )
    summary_path = raw_output_dir / "step_000_AB_summary_confidences.json"
    summary_path.write_text(
        json.dumps({"overall_plddt": 91.2, "ptm": 0.61, "iptm": 0.72}),
        encoding="utf-8",
    )

    response = RF3RunnerResponse(
        status="success",
        request_id="step_000_AB",
        output_dir=raw_output_dir,
        predicted_structure_path=raw_structure_path,
        summary_confidence_path=summary_path,
        summary_confidences={"overall_plddt": 91.2, "ptm": 0.61, "iptm": 0.72},
        confidences_path=raw_output_dir / "step_000_AB_confidences.json",
        ranking_scores_path=raw_output_dir / "step_000_AB_ranking_scores.csv",
        error=None,
    )

    monkeypatch.setattr(
        "astrolabe.evaluators.rf3._extract_per_residue_plddt_from_structure",
        lambda structure_path: {
            "overall": np.array([0.91, 0.87, 0.83, 0.8], dtype=float),
            "by_chain": {
                "A": np.array([0.91, 0.87, 0.83, 0.8], dtype=float),
            },
        },
    )

    scores = evaluator.prepare_output({"AB": response}, inputs, runtime_config={})

    canonical_path = tmp_path / "structures" / "step_000_AB_model.cif"
    assert _ligand_atom_names(raw_structure_path, chain_id="B", resname="R13") == ["C1", "C15"]
    assert _ligand_atom_names(raw_structure_path, chain_id="B", resname="R13SB") == []
    assert _ligand_atom_names(canonical_path, chain_id="B", resname="R13") == ["C1", "C15"]
    assert _ligand_atom_names(canonical_path, chain_id="B", resname="R13SB") == []
    assert scores.complex_paths["AB"] == canonical_path


@pytest.mark.parametrize(("override", "bonded", "error"), [
    (None, True, None),
    (["B/ZBV/1/*"], True, None),
    (["A"], True, "ground_truth_conformer_selection"),
    (None, False, "covalent topology"),
])
def test_rf3_prepare_custom_ccd(tmp_path, override, bonded, error):
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    definition = """data_ZBV
_chem_comp.id ZBV
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.charge
ZBV CAB C N 0
ZBV O1 O N 0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
ZBV CAB O1 SING
"""
    conformer = tmp_path / "ZBV_conformer.cif"
    conformer.write_text(definition + """loop_
_atom_site.label_asym_id
_atom_site.label_comp_id
_atom_site.label_seq_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
B ZBV 1 CAB C 0 0 0
B ZBV 1 O1 O 1.4 0 0
""")
    config = {"fixed_ligands": {"B": {"source": "override", "ccd_id": "ZBV", "path": str(conformer)}}}
    if override is not None:
        config["ground_truth_conformer_selection"] = override
    evaluator = RoseTTAFold3Evaluator(model_runner=object(), output_dir=tmp_path / "rf3",
                                      rf3_conf=OmegaConf.create(config))
    fold = Input(name="AB", chains=[_protein_chain(sequence="A" * 12 + "C"),
                                    Ligand(id="B", ccd_ids=["ZBV"])],
                 rng_seeds=[7], user_ccd=definition,
                 bonded_atom_pairs=[(("A", 13, "SG"), ("B", 1, "CAB"))] if bonded else [])
    if error:
        with pytest.raises(ValueError, match=error):
            evaluator.prepare_input({"AB": fold}, runtime_config={"step": 0})
        return
    request = evaluator.prepare_input({"AB": fold}, runtime_config={"step": 0})["AB"]
    assert isinstance(request, RF3RunnerRequest)
    assert request.prepared_input_path.name.endswith("__input.json")
    payload = json.loads(request.prepared_input_path.read_text())
    assert payload["bonds"] == [["A/CYS/13/SG", "B/ZBV/1/CAB"]]
    assert "B/ZBV/1/*" in payload["ground_truth_conformer_selection"]
    assert request.ground_truth_conformer_selection == payload["ground_truth_conformer_selection"]
    assert "sample_scoring" not in payload
    assert "sample_scoring" not in request.rf3_overrides
