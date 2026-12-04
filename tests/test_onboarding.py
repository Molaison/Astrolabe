from __future__ import annotations

from pathlib import Path
import pytest

from astrolabe import onboarding


def test_licenses_are_reported_and_never_accepted_automatically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = onboarding.build_plan(profile="all")

    assert "pyrosetta-license" in plan.required_licenses
    assert "ananas-academic" in plan.required_licenses
    assert "rosetta-license" in plan.required_licenses
    assert "esm3-noncommercial" in plan.required_licenses
    assert "esmfold2-aup" in plan.required_licenses
    assert plan.accepted_licenses == ()
    assert set(plan.required_licenses) == set(plan.missing_licenses)

    with pytest.raises(onboarding.OnboardingError, match="Unknown license"):
        onboarding.build_plan(accept_licenses=("not-a-license",))

    actual_plan = onboarding.build_plan(software=("pyrosetta",), dry_run=False)
    monkeypatch.setattr(
        onboarding.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("installer must not start before consent"),
    )
    with pytest.raises(onboarding.OnboardingError, match="pyrosetta-license"):
        onboarding.run_setup(actual_plan)


def test_af3_plan_requires_an_explicit_weights_path(tmp_path: Path) -> None:
    plan = onboarding.build_plan(profile="af3")
    assert plan.af3_weights is None
    assert any("--af3-weights" in warning for warning in plan.warnings)

    with pytest.raises(onboarding.OnboardingError, match="--af3-weights"):
        onboarding.run_setup(plan)

    missing = tmp_path / "missing"
    with pytest.raises(onboarding.OnboardingError, match="does not exist"):
        onboarding.build_plan(profile="af3", af3_weights=missing)
