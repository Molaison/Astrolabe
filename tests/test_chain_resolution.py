from __future__ import annotations

import pytest

from astrolabe.core.chain_resolution import resolve_single_chain_id


def test_resolve_single_chain_rejects_ambiguous_explicit_protomer_selector() -> None:
    with pytest.raises(ValueError, match="matches multiple chains"):
        _ = resolve_single_chain_id("AAB", "protomer:A", context="unit-test")
