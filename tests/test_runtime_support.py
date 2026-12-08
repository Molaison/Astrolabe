from __future__ import annotations

import csv
import os
import pytest

from astrolabe.runtime.runtime_support import ResourceOwner, atomic_text_writer, ordered_cpu_overlap


def test_resource_owner_deduplicates_identity_and_continues_after_failure(caplog):
    calls = []

    class Resource:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def __eq__(self, other):
            return True

        __hash__ = None

        def shutdown(self):
            calls.append(self.name)
            if self.fail:
                raise RuntimeError("cleanup failed")

        def close(self):
            pytest.fail("shutdown takes precedence")

    class CloseOnly:
        def close(self):
            calls.append("close")

    owner = ResourceOwner()
    first, second, third = Resource("first", True), Resource("second"), CloseOnly()
    for obj, label in [(first, "first"), (first, "alias"), (second, "second"), (third, "third"), (None, "none")]:
        owner.add(obj, label)
    owner.close()
    owner.close()
    assert calls == ["first", "second", "close"]
    assert "cleanup failed" in caplog.text
