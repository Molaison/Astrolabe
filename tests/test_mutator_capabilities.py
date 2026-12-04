from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import ProtomerTypes
from astrolabe.mutators.base import Mutator, build_mutators
from astrolabe.mutators.capabilities import (
    PROTEIN_ONLY,
    MutatorCapabilities,
)
from astrolabe.mutators.registry import register_mutator_factory


class _ProteinOnlyMutator(Mutator):
    capabilities = MutatorCapabilities(supported_types=PROTEIN_ONLY)

    def compute_mutation(self, input_feat):
        return input_feat

    def prepare_mutation_input(self, protomer, evaluation_scores, runtime_config):
        return {}

    def prepare_mutation_output(
        self, mutation_output, protomer, evaluation_scores, runtime_config
    ):
        return protomer


@register_mutator_factory("cap_test_protein_only")
def _factory(term_conf, *, alias, mutator_conf, raw_model_results_dir):
    return _ProteinOnlyMutator()


def test_build_mutators_rejects_incompatible_protomer_types(tmp_path: Path) -> None:
    global_config.reset()
    global_config.init_const(
        "protomers",
        {"R": SimpleNamespace(type=ProtomerTypes.RNA)},
    )
    mutator_conf = OmegaConf.create(
        {
            "mutator_terms": {"M1": {"_type": "cap_test_protein_only"}},
        }
    )

    with pytest.raises(ValueError, match="does not support any configured protomer"):
        build_mutators(mutator_conf, tmp_path)

    global_config.reset()


def test_build_mutators_allows_mixed_configs_with_supported_intersection(
    tmp_path: Path,
) -> None:
    global_config.reset()
    global_config.init_const(
        "protomers",
        {
            "A": SimpleNamespace(type=ProtomerTypes.PROTEIN),
            "L": SimpleNamespace(type=ProtomerTypes.CCD),
        },
    )
    mutator_conf = OmegaConf.create(
        {
            "mutator_terms": {"M1": {"_type": "cap_test_protein_only"}},
        }
    )

    built = build_mutators(mutator_conf, tmp_path)

    assert "M1" in built
    global_config.reset()
