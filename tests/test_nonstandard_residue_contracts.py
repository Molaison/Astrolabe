from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, Ligand, ProteinChain
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.evaluators.wrappers.boltz import from_af3_to_boltz
from astrolabe.evaluators.wrappers.protenix import from_af3_to_protenix
from astrolabe.utils.base import construct_standard_input


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "nonstandard_residue_cases.yaml"


@dataclass
class _ProtomerStub:
    sequence: str
    mutated_sequence: str
    type: ProtomerTypes = ProtomerTypes.PROTEIN
    ptm_dict: dict[int, str] = field(default_factory=dict)
    homology: dict[str, object] = field(default_factory=dict)


def _fixture_cases() -> dict[str, object]:
    payload = OmegaConf.to_container(OmegaConf.load(FIXTURE_PATH), resolve=True)
    assert isinstance(payload, dict)
    cases = payload.get("cases")
    assert isinstance(cases, dict)
    return cases


def _reset_for_construct(
    *,
    cyclization: dict | None,
    protomers: dict[str, _ProtomerStub],
) -> None:
    global_config.reset()
    global_config.design_state.protomers = protomers
    global_config.nonstandard_residues.custom_ccd = "data_TEST"
    global_config.input_factory.cyclization = cyclization


def _tuple_bonds(raw_bonds):
    return [
        ((str(a[0]), int(a[1]), str(a[2])), (str(b[0]), int(b[1]), str(b[2])))
        for a, b in raw_bonds
    ]




def test_backend_wrappers_preserve_ptm_ccd_ligand_and_covalent_contracts(
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.runtime_resources.out_dir = tmp_path
    global_config.input_factory.binding_site = None
    global_config.input_factory.backend_constraint_ir = None

    inp = Input(
        name="AL",
        chains=[
            ProteinChain(
                id="A",
                sequence="ASAA",
                ptms=[("AS5", 2)],
                unpaired_msa="",
                paired_msa="",
                templates=[],
            ),
            Ligand(id="L", ccd_ids=["MLU"]),
        ],
        rng_seeds=[0],
        bonded_atom_pairs=[(("A", 2, "OG"), ("L", 1, "C1"))],
        user_ccd="data_AS5",
    )

    protenix = from_af3_to_protenix(inp, "AL", use_constraints=False)
    protein_entry = protenix["sequences"][0]["proteinChain"]
    ligand_entry = protenix["sequences"][1]["ligand"]
    assert protein_entry["modifications"] == [
        {"ptmType": "CCD_AS5", "ptmPosition": 2}
    ]
    assert ligand_entry["ligand"] == "CCD_MLU"
    assert protenix["covalent_bonds"][0]["atom1"] == "OG"
    assert protenix["covalent_bonds"][0]["atom2"] == "C1"

    boltz, _chain_map = from_af3_to_boltz(inp)
    assert boltz["sequences"][0]["protein"]["modifications"] == [
        {"position": 2, "ccd": "AS5"}
    ]
    assert boltz["sequences"][1]["ligand"]["ccd"] == "MLU"
    assert boltz["constraints"] == [
        {"bond": {"atom1": ["A", 2, "OG"], "atom2": ["B", 1, "C1"]}}
    ]
