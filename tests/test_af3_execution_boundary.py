"""Actual AF3 wrapper functions with synthetic devices; no model inference."""
import pytest
from omegaconf import OmegaConf


@pytest.fixture
def wrapper():
    pytest.importorskip("alphafold3")
    from astrolabe.evaluators.wrappers import alphafold3
    return alphafold3


@pytest.mark.parametrize("unavailable", [False, True])
def test_explicit_device_unavailable_fails_before_constructing_model(wrapper, monkeypatch, unavailable):
    def devices(**kwargs):
        if unavailable:
            raise RuntimeError("no GPU")
        return [object()]

    monkeypatch.setattr(wrapper.jax, "local_devices", devices)
    monkeypatch.setattr(wrapper, "_configure_refstructure_env", lambda _: None)
    monkeypatch.setattr(wrapper, "_configure_msa_env", lambda _: None)
    with pytest.raises((RuntimeError, ValueError), match="Configured AF3 device"):
        wrapper.alphafold3_setup(OmegaConf.create({"gpu_device": 2}))
