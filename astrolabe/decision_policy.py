"""Acceptance policy owned by the decision domain."""
from dataclasses import dataclass


@dataclass
class DecisionPolicy:
    use_metropolis_acceptance: bool = False
    initial_temperature: float | None = None
