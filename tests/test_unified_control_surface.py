from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import pytest

from astrolabe.cli.app import Astrolabe
from astrolabe.design.composition import ControlRun
from astrolabe.design.types import key_for
from astrolabe.runtime.model_execution import capture_random_state


@dataclass(frozen=True)
class _CounterState:
    completed: int = 0


@dataclass(frozen=True)
class _CounterRequest:
    pass


@dataclass(frozen=True)
class _CounterEvent:
    completed: int


@dataclass(frozen=True)
class _CounterSelection:
    completed: int


class _CounterPolicy:
    request_type = _CounterRequest
    result_type = _CounterEvent

    def ask(self, state: _CounterState) -> _CounterRequest:
        if self.finished(state):
            raise ValueError("finished policy cannot ask")
        return _CounterRequest()

    def tell(
        self,
        state: _CounterState,
        event: _CounterEvent,
    ) -> _CounterState:
        if event.completed != state.completed + 1:
            raise ValueError("control event is out of order")
        return _CounterState(event.completed)

    def finished(self, state: _CounterState) -> bool:
        return state.completed >= 1

    def selected(self, state: _CounterState) -> _CounterSelection:
        return _CounterSelection(state.completed)


class _CounterTrial:
    def __init__(self) -> None:
        self.requests: list[_CounterRequest] = []

    def perform(self, request: _CounterRequest) -> _CounterEvent:
        self.requests.append(request)
        return _CounterEvent(1)


class _RngDrawingPolicy(_CounterPolicy):
    def ask(self, state: _CounterState) -> _CounterRequest:
        random.random()
        np.random.random()
        return super().ask(state)


def test_process_lifetime_policy_rng_draw_is_rejected_and_restored() -> None:
    random.seed(17)
    np.random.seed(23)
    before = capture_random_state()
    trial = _CounterTrial()

    with pytest.raises(
        ValueError,
        match="Control policy transitions must be pure",
    ):
        Astrolabe(
            ControlRun(
                policy=_RngDrawingPolicy(),
                trial=trial,
                initial_state=_CounterState(),
                runtime=None,
            )
        ).run()

    assert key_for(capture_random_state()) == key_for(before)
    assert trial.requests == []
