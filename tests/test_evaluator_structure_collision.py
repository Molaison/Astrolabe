from pathlib import Path
from types import SimpleNamespace

from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.posthoc.io_utils import index_structures


def test_same_step_aliases_keep_outputs_after_root_projection_changes(tmp_path: Path):
    """CPU doubles for two writers publishing the same canonical PDB name."""
    name = "step_003_AB_model.pdb"
    af2 = structure_directory(tmp_path, "AF2/one") / name
    esm = structure_directory(tmp_path, "ESM fold") / name
    root = tmp_path / "structures" / name

    af2.write_text("AF2\n")
    assert project_structure(af2, tmp_path, "AF2/one") == af2
    esm.write_text("ESMFOLD\n")
    assert project_structure(esm, tmp_path, "ESM fold") == esm

    assert af2 == tmp_path / "structures/evaluators/alias-AF2%2Fone" / name
    assert esm == tmp_path / "structures/evaluators/alias-ESM%20fold" / name
    assert af2.read_text() == "AF2\n"
    assert esm.read_text() == "ESMFOLD\n"
    assert root.read_text() == "ESMFOLD\n"
    assert root.stat().st_ino not in {af2.stat().st_ino, esm.stat().st_ino}
    assert index_structures(tmp_path / "structures")[(3, "AB")] == root

    project_structure(af2, tmp_path, "AF2/one")
    assert root.read_text() == "AF2\n"
    assert esm.read_text() == "ESMFOLD\n"


def test_esmfold_aliases_keep_distinct_score_paths(tmp_path: Path):
    import torch

    from astrolabe.core import global_config
    from astrolabe.core.protomer_config_parser import ProtomerTypes
    from astrolabe.evaluators.esmfold import ESMFoldEvaluator

    class NativeOutput:
        _client = object()

        def __init__(self, label):
            self.label = label

        def infer_with_outputs(self, sequences):
            assert sequences == ["A:B"]
            output = {
                "chain_index": torch.tensor([[0, 1]]),
                "plddt": torch.full((1, 2, 1), 80.0),
                "mean_plddt": torch.tensor([80.0]),
                "ptm": torch.tensor([0.7]),
                "predicted_aligned_error": torch.zeros((1, 2, 2)),
            }
            return {"output": output, "residue_plddt": None, "pdbs": [f"REMARK {self.label}\nEND\n"]}

    global_config.reset()
    global_config.init_const("out_dir", tmp_path)
    global_config.init_const("protomers", {
        name: SimpleNamespace(type=ProtomerTypes.PROTEIN, length=1) for name in "AB"
    })
    global_config.set_variable("step", 3)
    try:
        paths = []
        for label in ("ESM/one", "ESM two"):
            evaluator = ESMFoldEvaluator(model=NativeOutput(label))
            evaluator.alias = label
            paths.append(evaluator.run_function({"AB": "A:B"}).complex_paths["AB"])

        root = tmp_path / "structures/step_003_AB_model.pdb"
        assert paths[0].read_text() == "REMARK ESM/one\nEND\n"
        assert paths[1].read_text() == root.read_text() == "REMARK ESM two\nEND\n"
        assert [path.parent.name for path in paths] == ["alias-ESM%2Fone", "alias-ESM%20two"]
        assert index_structures(root.parent)[(3, "AB")] == root
    finally:
        global_config.reset()
