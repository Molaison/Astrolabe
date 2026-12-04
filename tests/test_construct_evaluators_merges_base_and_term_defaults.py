from __future__ import annotations

from types import SimpleNamespace

from astrolabe.evaluators.esmfold import (
    _adapt_esmfold_state_dict_for_openfold,
    _load_esmfold_model_class,
)


def test_esmfold2_adapts_openfold_point_projection_state_keys() -> None:
    q_weight = object()
    q_bias = object()
    kv_weight = object()
    kv_bias = object()
    state = {
        "trunk.structure_module.ipa.linear_q_points.weight": q_weight,
        "trunk.structure_module.ipa.linear_q_points.bias": q_bias,
        "trunk.structure_module.ipa.linear_kv_points.weight": kv_weight,
        "trunk.structure_module.ipa.linear_kv_points.bias": kv_bias,
    }

    adapted = _adapt_esmfold_state_dict_for_openfold(state)

    assert adapted["trunk.structure_module.ipa.linear_q_points.linear.weight"] is q_weight
    assert adapted["trunk.structure_module.ipa.linear_q_points.linear.bias"] is q_bias
    assert adapted["trunk.structure_module.ipa.linear_kv_points.linear.weight"] is kv_weight
    assert adapted["trunk.structure_module.ipa.linear_kv_points.linear.bias"] is kv_bias


def test_esmfold_model_class_retries_renamed_package_after_vendor_paths(
    monkeypatch,
) -> None:
    sentinel = object()
    calls = 0

    def fake_import_module(name: str):
        nonlocal calls
        assert name == "esm2.esmfold.v1.esmfold"
        calls += 1
        if calls == 1:
            raise ImportError("openfold path is not active yet")
        return SimpleNamespace(ESMFold=sentinel)

    monkeypatch.setattr(
        "astrolabe.evaluators.esmfold.importlib.import_module",
        fake_import_module,
    )
    assert _load_esmfold_model_class() is sentinel
    assert calls == 2
