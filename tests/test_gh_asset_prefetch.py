from __future__ import annotations

from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from installation import asset_prefetch as gh_asset_prefetch


def test_hf_snapshot_recorder_rejects_wrong_catalog_identity(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Unexpected Hugging Face identity"):
        gh_asset_prefetch._record_hf_snapshot(
            software="dplm",
            repo_id="airkingbd/dplm_150m",
            revision="wrong-revision",
            cache=tmp_path,
            snapshot=tmp_path / "source",
        )


def test_hf_runtime_snapshot_rejects_source_outside_hub_cache(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="escapes managed Hub cache"):
        gh_asset_prefetch._materialize_hf_runtime_snapshot(
            cache=tmp_path / "hf",
            software="dplm",
            source_snapshot=tmp_path / "outside",
            required_files=gh_asset_prefetch.HF_SNAPSHOT_REQUIRED_FILES["dplm"],
        )
