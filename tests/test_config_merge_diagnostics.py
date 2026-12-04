from omegaconf import OmegaConf
import pytest

from astrolabe.config_merge import merge_configs


@pytest.mark.parametrize("layers", [
    ({"data": {"msa": {}}}, {"data": []}),
    ({"data": {"msa": {}}}, {"other": 1}, {"data": []}),
    ({"data": []}, {"data": {"msa": {}}}),
])
def test_container_mismatch_names_actual_field(layers):
    with pytest.raises(ValueError, match=r"evaluator\.alias\.data: cannot merge"):
        merge_configs(*(OmegaConf.create(layer) for layer in layers), path="evaluator.alias")
