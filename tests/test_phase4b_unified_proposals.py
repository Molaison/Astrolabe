"""Phase 4B (T4.2) tests for the unified proposal engine in proposal_batch."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import random

import numpy as np
import pytest

from astrolabe.core.protomer_config_parser import ProtomerTypes, Segment
from astrolabe.core.runtime_context import resolve_runtime_context
from astrolabe.runtime.model_daemon import RequestOutcomeUnknown, _load_factory
from astrolabe.mutators import proposal_batch
from astrolabe.mutators.proposal_batch import (
    TRAJECTORY_PROPOSAL_PROTOCOL,
    OrdinaryMutationProposals,
    OrdinaryProposalBinding,
    OrdinaryProposalComputation,
    PreparedOrdinaryProposal,
    ProposalDaemonPool,
    TrajectoryProposalSupply,
    _CPU_FACTORY,
    _TRAJECTORY_CPU_FACTORY,
    mcmc_daemon_factory,
    run_proposal_batch,
    sample_trajectory_proposal,
    trajectory_cpu_daemon_factory,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_trajectory_proposal_module_deleted_and_unimportable() -> None:
    deleted_path = REPO_ROOT / "astrolabe" / "mutators" / "trajectory_proposal.py"
    assert not deleted_path.exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("astrolabe.mutators.trajectory_proposal")


def test_no_production_imports_of_deleted_trajectory_proposal_module() -> None:
    prod_files = [*sorted((REPO_ROOT / "astrolabe").rglob("*.py")), REPO_ROOT / "run.py"]
    offenders: list[str] = []
    for path in prod_files:
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "astrolabe.mutators.trajectory_proposal":
                        offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "astrolabe.mutators.trajectory_proposal":
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
                elif node.module == "astrolabe.mutators" and any(
                    alias.name == "trajectory_proposal" for alias in node.names
                ):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == []


def test_unified_proposal_engine_exports_and_factory_dotted_paths() -> None:
    expected_symbols = (
        OrdinaryMutationProposals,
        OrdinaryProposalBinding,
        PreparedOrdinaryProposal,
        OrdinaryProposalComputation,
        ProposalDaemonPool,
        TrajectoryProposalSupply,
        run_proposal_batch,
        mcmc_daemon_factory,
        sample_trajectory_proposal,
        trajectory_cpu_daemon_factory,
    )
    for symbol in expected_symbols:
        assert symbol.__module__ == "astrolabe.mutators.proposal_batch"

    assert _TRAJECTORY_CPU_FACTORY == "astrolabe.mutators.proposal_batch:trajectory_cpu_daemon_factory"
    assert _CPU_FACTORY == "astrolabe.mutators.proposal_batch:mcmc_daemon_factory"
    assert _load_factory(_TRAJECTORY_CPU_FACTORY) is trajectory_cpu_daemon_factory
    assert _load_factory(_CPU_FACTORY) is mcmc_daemon_factory


def test_trajectory_cpu_daemon_factory_executes_mcmc_and_xmix_with_rng_parity() -> None:
    handler = _load_factory(_TRAJECTORY_CPU_FACTORY)({})
    described = handler({"operation": "describe"})
    assert described["ok"] is True
    assert described["metadata"]["device"] == "cpu"
    assert described["metadata"]["proposal_protocol"] == TRAJECTORY_PROPOSAL_PROTOCOL
    assert described["metadata"]["explicit_seed_only"] is True

    # MCMC policy: private RNG advances identically to direct Segment sampling and preserves tie order.
    seg_a = Segment("ACDE", {}, False, ProtomerTypes.PROTEIN)
    probs_a = np.full((4, 20), 0.05)
    seg_a.add_probs(probs_a)
    seg_b = Segment("FGHI", {}, False, ProtomerTypes.PROTEIN)
    seg_b.add_probs(probs_a.copy())

    rng_ref = np.random.RandomState(12345)
    initial_state = rng_ref.get_state()

    envelope = handler({
        "operation": "infer",
        "random_state": described["random_state"],
        "payload": {
            "protocol": TRAJECTORY_PROPOSAL_PROTOCOL,
            "request_id": "req-mcmc-1",
            "alias": "random_sub",
            "policy": "mcmc",
            "random_state": initial_state,
            "segments": (("seg_a", seg_a), ("seg_b", seg_b)),
        },
    })
    assert envelope["ok"] is True
    reply = envelope["result"]

    expected_raw = [
        (name, mut)
        for name, seg in (("seg_a", seg_a), ("seg_b", seg_b))
        for mut in seg.sample_mutations(rng=rng_ref)
    ]
    expected_sorted = sorted(expected_raw, key=lambda item: item[1][-1])

    assert reply["request_id"] == "req-mcmc-1"
    assert reply["alias"] == "random_sub"
    assert reply["policy"] == "mcmc"
    assert reply["result"] == expected_sorted
    assert np.array_equal(reply["random_state"][1], rng_ref.get_state()[1])
    assert reply["random_state"][2:] == rng_ref.get_state()[2:]

    # XMix policy: python Random state advances identically.
    py_ref = random.Random(6789)
    py_state = py_ref.getstate()
    features = {
        "P": {
            "sequence": "ACDEF",
            "sampled_positions": [0, 2, 4],
            "eligible_count": 5,
            "requested_count": 3,
        }
    }
    xmix_reply = sample_trajectory_proposal({
        "protocol": TRAJECTORY_PROPOSAL_PROTOCOL,
        "request_id": "req-xmix-1",
        "alias": "xmix",
        "policy": "xmix",
        "random_state": py_state,
        "features": features,
        "x_fraction": 0.5,
        "residue_set": ("A", "G", "S"),
    })
    from astrolabe.mutators.x_mix import XMixMutator

    expected_xmix = XMixMutator._sample_sequences(features, 0.5, ("A", "G", "S"), py_ref)
    assert xmix_reply["request_id"] == "req-xmix-1"
    assert xmix_reply["alias"] == "xmix"
    assert xmix_reply["policy"] == "xmix"
    assert xmix_reply["result"] == expected_xmix
    sequences, _telemetry = xmix_reply["result"]
    assert len(sequences["P"]["sampled_sequence"]) == 5
    assert xmix_reply["random_state"] == py_ref.getstate()


def test_sample_trajectory_proposal_rejects_invalid_protocol_and_policy() -> None:
    with pytest.raises(ValueError, match="Unsupported ordinary trajectory Mutator protocol"):
        sample_trajectory_proposal({"protocol": "wrong/0", "policy": "mcmc"})

    with pytest.raises(ValueError, match="Unknown ordinary trajectory proposal policy"):
        sample_trajectory_proposal({
            "protocol": TRAJECTORY_PROPOSAL_PROTOCOL,
            "request_id": "r1",
            "alias": "a",
            "policy": "unknown_policy",
        })


def test_ordinary_mutation_proposals_verifies_reply_and_uses_daemon_pool(monkeypatch) -> None:
    created: list[tuple[tuple, dict]] = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            created.append((args, kwargs))
            self.replies: list[object] = []

        def request(self, payload):
            if self.replies:
                return self.replies.pop(0)
            return sample_trajectory_proposal(payload)

    added_resources: list[tuple[object, str]] = []

    class FakeResourceOwner:
        def add(self, resource, label):
            added_resources.append((resource, label))

    monkeypatch.setattr(proposal_batch, "NativeModelClient", FakeClient)
    monkeypatch.setattr(resolve_runtime_context().components, "resource_owner", FakeResourceOwner())

    pool = ProposalDaemonPool()
    proposals = OrdinaryMutationProposals(daemons=pool)

    seg = Segment("ACDE", {}, False, ProtomerTypes.PROTEIN)
    seg.add_probs(np.full((4, 20), 0.05))
    state = np.random.RandomState(7).get_state()

    result = proposals._request(
        "random_sub", "mcmc", {"segments": (("seg", seg),)}, random_state=state,
    )
    assert len(result.output) == 4
    assert len(created) == 1
    args, kwargs = created[0]
    assert args[:2] == ("mcmc_proposal", _TRAJECTORY_CPU_FACTORY)
    assert kwargs["explicit_seed_only"] is True
    assert added_resources[0][1] == "mutator.ordinary_cpu_proposals"

    # Tampered reply (wrong alias / missing random_state) must raise RequestOutcomeUnknown.
    proposals.cpu_client.replies.append({
        "request_id": "wrong",
        "alias": "random_sub",
        "policy": "mcmc",
        "result": [],
        "random_state": state,
    })
    with pytest.raises(RequestOutcomeUnknown, match="Unverified ordinary Mutator reply"):
        proposals._request("random_sub", "mcmc", {"segments": (("seg", seg),)}, random_state=state)

    proposals.cpu_client.replies.append({
        "request_id": "missing-keys",
        "alias": "random_sub",
        "policy": "mcmc",
    })
    with pytest.raises(RequestOutcomeUnknown, match="Unverified ordinary Mutator reply"):
        proposals._request("random_sub", "mcmc", {"segments": (("seg", seg),)}, random_state=state)
