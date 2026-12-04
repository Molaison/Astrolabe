from dataclasses import dataclass

import pytest

from astrolabe.design.operations import (
    Components,
    _Prepared,
    operation,
)
from astrolabe.design.runtime import Runtime
from astrolabe.design.types import Dependency, History, key_for, manifest


@dataclass(frozen=True)
class Input:
    value: int


def test_preparation_cannot_draw_rng_before_issue():
    import random
    def prepare(request):
        random.random()
        return _Prepared(request, manifest((Dependency("input", key_for(request)),)), (), "")
    component = operation("x", Input, Input, lambda x: x, version="1", prepare=prepare)
    parts = Components({"x": component})
    with Runtime(parts) as runtime:
        runtime.preflight(parts.requirements(("x",)))
        with runtime.bind("work", History(key_for(()), ())):
            before = random.getstate()
            with pytest.raises(ValueError, match="preparation consumed RNG"):
                runtime.call("prepare", component, Input(1))
            assert random.getstate() == before
            assert runtime.attempts() == ()


def test_preparation_cannot_change_its_declared_accounting_boundary():
    component = operation("x", Input, Input, lambda x: x, version="1",
        prepare=lambda request: _Prepared(request, manifest(()), (), "prediction"))
    with pytest.raises(ValueError, match="accounting boundary"):
        component.prepare(Input(1))
