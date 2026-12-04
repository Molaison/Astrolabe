from __future__ import annotations

import pathlib

import pytest
from omegaconf import OmegaConf

import astrolabe.cli as cli
from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.core.msa_utils import parse_a3m_sequences, parse_homology_arg
from astrolabe.antibody_framework_presets import (
    build_framework_layout_from_structure,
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
        serial, x = _append_ala_chain(
            lines=lines,
            serial_start=serial,
            chain_id="H",
            start_res=20,
            end_res=110,
            x0=x,
        )
    if include_l:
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


def _init_protomer_globals() -> None:
    global_config.reset()
    global_config.init_const("segments", {})
    global_config.init_const("named_files", {})
    global_config.init_const("predefined_statement", {})
    global_config.init_const("exclude_AA", [])
    global_config.init_const("segment_manager", SegmentManager())
    global_config.init_const("nonstandard_aliases", {})
    global_config.init_const("user_ccd", None)


def test_parse_homology_arg_stretches_antibody_framework_spec_file_with_relative_msa_paths(
    tmp_path: pathlib.Path,
):
    unpaired_path = tmp_path / "toy_framework_unpaired.a3m"
    paired_path = tmp_path / "toy_framework_paired.a3m"
    unpaired_path.write_text(
        ">query\nAA--BB---CC\n>hit1\nAA--BB---CC\n",
        encoding="utf-8",
    )
    paired_path.write_text(
        ">query\nAA--BB---CC\n>hit1\nAA--BB---CC\n",
        encoding="utf-8",
    )
    spec_path = tmp_path / "toy_framework_paths.yaml"
    spec_path.write_text(
        "\n".join(
            [
                "unpairedMsa: toy_framework_unpaired.a3m",
                "pairedMsa: toy_framework_paired.a3m",
                "templates:",
                "  - mmcif: data_test",
                "    queryIndices: [0, 1, 4, 5, 9, 10]",
                "    templateIndices: [30, 31, 34, 35, 39, 40]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    spec = OmegaConf.create(
        {
            "_type": "antibody_framework_homology",
            "framework_name": "toy_framework",
            "layout": {
                "fixed_segments": ["AA", "BB", "CC"],
                "loop_order": ["H1", "H2"],
                "source_loop_lengths": {"H1": 2, "H2": 3},
            },
            "source": str(spec_path),
        }
    )

    result = parse_homology_arg(
        "AAQQQBBRCC",
        [0, 1, 5, 6, 8, 9],
        spec,
    )

    unpaired = parse_a3m_sequences(result["unpairedMsa"])
    paired = parse_a3m_sequences(result["pairedMsa"])
    assert unpaired[0][1] == "AAQQQBBRCC"
    assert unpaired[1][1] == "AA---BB-CC"
    assert paired[0][1] == "AAQQQBBRCC"
    assert paired[1][1] == "AA---BB-CC"
    assert result["templates"][0].query_to_template_map == {
        0: 30,
        1: 31,
        5: 34,
        6: 35,
        8: 39,
        9: 40,
    }


def test_parse_homology_arg_rejects_antibody_framework_source_mismatch():
    spec = OmegaConf.create(
        {
            "_type": "antibody_framework_homology",
            "framework_name": "toy_framework",
            "layout": {
                "fixed_segments": ["AA", "BB", "CC"],
                "loop_order": ["H1", "H2"],
                "source_loop_lengths": {"H1": 2, "H2": 3},
            },
            "source": {
                "unpairedMsa": ">query\nAX--BB---CC\n>hit1\nAX--BB---CC\n",
            },
        }
    )

    with pytest.raises(ValueError, match="fixed framework segment"):
        parse_homology_arg(
            "AAQQQBBRCC",
            [0, 1, 5, 6, 8, 9],
            spec,
        )


def test_prepare_framework_homology_payload_explicit_a3m_overrides_structure_templates(
    tmp_path: pathlib.Path,
):
    framework_pdb = _write_framework_pdb(tmp_path / "framework_only_h.pdb", include_h=True)
    binder_seq, framework_layout = build_framework_layout_from_structure(
        structure=str(framework_pdb),
        kind="vhh",
        heavy_chain="H",
        cdr_lengths={"H1": "10-10"},
    )
    source_query_len = sum(len(seg) for seg in framework_layout["fixed_segments"]) + sum(
        int(v) for v in framework_layout["source_loop_lengths"].values()
    )
    homology_a3m = tmp_path / "framework_external.a3m"
    homology_a3m.write_text(
        ">query\n" + ("A" * source_query_len) + "\n>hit1\n" + ("A" * source_query_len) + "\n",
        encoding="utf-8",
    )
    homology_cfg = cli._prepare_framework_homology_payload(
        binder_seq=binder_seq,
        framework_layout=framework_layout,
        framework_homology_source=str(homology_a3m),
    )

    assert sorted(homology_cfg.keys()) == ["unpairedMsa"]
    msa = parse_a3m_sequences(homology_cfg["unpairedMsa"])

    _init_protomer_globals()
    protomer = Protomer("A", binder_seq, "protein", homology_cfg)
    homology = protomer.homology

    assert len(msa[0][1]) == protomer.length
    assert len(msa[1][1]) == protomer.length
    assert "unpairedMsa" in homology
    assert "templates" not in homology
