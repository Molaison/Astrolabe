"""Scientific-stream and real completion tests for the common kernel port."""
import random

import pytest

from astrolabe.model_execution import (
    KernelStages, capture_random_state, kernel_handler, model_kernel_context,
)


def test_failed_prepare_does_not_run_execute_or_finalize_and_advances_rng():
    random.seed(41)
    state = capture_random_state()
    expected = random.random()
    calls = []

    def prepare(value):
        assert random.random() == expected
        raise ValueError("invalid input")

    handler = kernel_handler({}, lambda settings: (
        KernelStages(prepare, lambda value: calls.append("execute"),
                     lambda value: calls.append("finalize")), {}
    ))
    response = handler({"operation": "infer", "payload": {},
                        "random_state": state})
    assert not response["ok"]
    assert response["error_type"] == "ValueError"
    assert response["random_state"] != state
    assert not calls
    assert response["runtime"]["lifecycle"]["failures"] == 1


def test_unknown_resource_fails_before_backend_execution():
    handler = kernel_handler({}, lambda settings: (
        KernelStages(lambda value: value, lambda value: pytest.fail("ran"),
                     resource="unlimited"), {}
    ))
    response = handler({"operation": "infer", "payload": {},
                        "random_state": capture_random_state()})
    assert not response["ok"] and "Unknown kernel resource" in response["error"]


def test_resource_profile_cannot_change_scientific_loader_settings():
    received = []

    def loader(settings):
        received.append(settings)
        return lambda payload: payload, {}

    with model_kernel_context("fixture", "current-model"):
        with pytest.raises(ValueError, match="different exact model"):
            kernel_handler({"_runtime_profile": {"identity": "other"}}, loader)
        handler = kernel_handler({
            "scientific_setting": 19,
            "_runtime_profile": {
                "identity": "current-model", "resident_bytes": 7,
                "scratch_bytes": 11, "concurrency_certified": True,
            },
        }, loader)
    assert received == [{"scientific_setting": 19}]
    assert handler({"operation": "describe"})["metadata"]["runtime_lifecycle"][
        "resource_profile"]["resident_bytes"] == 7
