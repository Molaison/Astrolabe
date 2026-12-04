from __future__ import annotations

import pytest


def test_rapidock_predocker_split_complex_chains_preserves_original_exception(tmp_path) -> None:
    from astrolabe.structure_processors.peptide_docker import PeptideDockingError, RAPiDockPeptideDockingProcessor

    predocker = RAPiDockPeptideDockingProcessor.__new__(RAPiDockPeptideDockingProcessor)
    missing_file = tmp_path / "missing.pdb"

    with pytest.raises(PeptideDockingError) as excinfo:
        predocker._split_complex_chains(str(missing_file))  # type: ignore[attr-defined]

    assert excinfo.value.__cause__ is not None
