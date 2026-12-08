from pathlib import Path
from types import SimpleNamespace

from astrolabe.evaluators.structure_output import project_structure, structure_directory
from astrolabe.posthoc.io_utils import index_structures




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
    global_config.runtime_resources.out_dir = tmp_path
    global_config.design_state.protomers = {
        name: SimpleNamespace(type=ProtomerTypes.PROTEIN, length=1) for name in "AB"
    }
    global_config.current_run_state.step = 3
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
