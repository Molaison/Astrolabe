from __future__ import annotations

import pathlib

import pytest

from astrolabe.antibody_framework_presets import (
    build_framework_binder_seq_from_structure,
)


def _append_ala_chain(
    *,
    lines: list[str],
    serial_start: int,
    chain_id: str,
    start_res: int,
    end_res: int,
    x0: float,
) -> tuple[int, float]:
    serial = serial_start
    x = x0
    for res_i in range(start_res, end_res + 1):
        x += 1.0
        lines.append(
            f"ATOM  {serial:5d}  CA  ALA {chain_id}{res_i:4d}    "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           C"
        )
        serial += 1
    lines.append("TER")
    return serial, x


def _write_framework_pdb(
    path: pathlib.Path,
    *,
    include_h: bool = True,
    include_l: bool = False,
) -> pathlib.Path:
    lines: list[str] = []
    serial = 1
    x = 0.0
    if include_h:
        # Covers H1/H2/H3 Chothia windows (26-32, 52-56, 95-102).
        serial, x = _append_ala_chain(
            lines=lines,
            serial_start=serial,
            chain_id="H",
            start_res=20,
            end_res=110,
            x0=x,
        )
    if include_l:
        # Covers L1/L2/L3 Chothia windows (24-34, 50-56, 89-97).
        serial, x = _append_ala_chain(
            lines=lines,
            serial_start=serial,
            chain_id="L",
            start_res=20,
            end_res=100,
            x0=x,
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_build_framework_from_structure_scfv_auto_and_partial_overrides(tmp_path):
    pdb_path = _write_framework_pdb(tmp_path / "scfv.pdb", include_h=True, include_l=True)
    seq = build_framework_binder_seq_from_structure(structure=str(pdb_path))
    assert "GGGGSGGGGSGGGGS" in seq
    assert " 11-11 " in f" {seq} "
    assert " 9-9 " in f" {seq} "

    seq2 = build_framework_binder_seq_from_structure(
        structure=str(pdb_path),
        cdr_lengths={"H1": "9-9", "L3": "12"},
    )
    assert " 9-9 " in f" {seq2} "
    assert " 12-12 " in f" {seq2} "


def test_build_framework_from_structure_scfv_requires_both_chains(tmp_path):
    pdb_path = _write_framework_pdb(tmp_path / "h_only.pdb", include_h=True, include_l=False)
    with pytest.raises(ValueError, match="requires both --framework-heavy-chain and --framework-light-chain"):
        build_framework_binder_seq_from_structure(
            structure=str(pdb_path),
            kind="scfv",
            heavy_chain="H",
        )


def test_build_framework_from_structure_rejects_wrong_cdr_labels(tmp_path):
    pdb_path = _write_framework_pdb(tmp_path / "h_only_bad_label.pdb", include_h=True, include_l=False)
    with pytest.raises(ValueError, match="Unsupported CDR labels"):
        build_framework_binder_seq_from_structure(
            structure=str(pdb_path),
            kind="vhh",
            heavy_chain="H",
            cdr_lengths={"L1": "8-8"},
        )
