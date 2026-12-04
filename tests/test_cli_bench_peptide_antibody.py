from __future__ import annotations

import pathlib
import shutil

import pytest

import astrolabe.cli as cli


CONFIG_DIR = pathlib.Path(cli.__file__).resolve().parents[1] / "config"


@pytest.fixture(autouse=True)
def _patch_default_config_dir(tmp_path: pathlib.Path, monkeypatch) -> None:
    config_dir = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, config_dir, ignore=shutil.ignore_patterns("__pycache__"))
    (config_dir / "env").mkdir(exist_ok=True)
    (config_dir / "env" / "env_local.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_default_config_dir", lambda: config_dir)


def _run(argv: list[str]) -> int:
    parser = cli._build_parser()
    ns = parser.parse_args(argv)
    handler = getattr(ns, "_handler", None)
    assert handler is not None
    return int(handler(ns))


def _write_ala_pdb(path: pathlib.Path, chain_lengths: dict[str, int]) -> pathlib.Path:
    lines: list[str] = []
    serial = 1
    x = 0.0
    for chain_id, length in chain_lengths.items():
        for res_i in range(1, int(length) + 1):
            x += 1.0
            lines.append(
                f"ATOM  {serial:5d}  CA  ALA {chain_id}{res_i:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           C"
            )
            serial += 1
        lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_cli_design_aptamer_rejects_protein_initial_binder_seq():
    with pytest.raises(ValueError, match="AUGC"):
        _run(
            [
                "design",
                "aptamer",
                "--task-name",
                "t_apt_bad",
                "--out-dir",
                "outputs",
                "--initial-binder-seq",
                "ACDEF",
                "--target-seq",
                "ACDEFGHIK",
                "--dry-run",
            ]
        )


def test_cli_refine_ligand_pocket_requires_complete_reference_triplet(tmp_path):
    structure = _write_ala_pdb(tmp_path / "complex.pdb", {"A": 5})

    with pytest.raises(
        ValueError,
        match="--reference-structure, --reference-chain, and --reference-pocket must be provided together",
    ):
        _run(
            [
                "refine",
                "ligand-pocket",
                "--task-name",
                "t_lig_pocket_bad",
                "--out-dir",
                "outputs",
                "--structure",
                str(structure),
                "--protein-chain",
                "A",
                "--ligand",
                "PLP",
                "--reference-structure",
                str(structure),
                "--dry-run",
            ]
        )


def test_cli_refine_ligand_pocket_retarget_scoring_requires_reference_pocket(tmp_path):
    structure = _write_ala_pdb(tmp_path / "complex.pdb", {"A": 5})

    with pytest.raises(ValueError, match="--scoring-mode retarget requires"):
        _run(
            [
                "refine",
                "ligand-pocket",
                "--task-name",
                "t_lig_pocket_retarget_bad",
                "--out-dir",
                "outputs",
                "--structure",
                str(structure),
                "--protein-chain",
                "A",
                "--ligand",
                "PLP",
                "--scoring-mode",
                "retarget",
                "--dry-run",
            ]
        )


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--framework", "vhh__boltzgen_7eow"],
        ["--framework-pdb", "dummy.pdb"],
    ],
)
def test_cli_design_antibody_framework_mutual_exclusive(extra_args):
    with pytest.raises(
        ValueError, match="Use only one of: --binder-seq, --framework, --framework-pdb"
    ):
        _run(
            [
                "design",
                "antibody",
                "--task-name",
                "t_ab_fw_bad",
                "--out-dir",
                "outputs",
                "--binder-seq",
                "+AAAA 3-3 +BBBB",
                *extra_args,
                "--target-seq",
                "ACDEFGHIK",
                "--dry-run",
            ]
        )


def test_cli_design_antibody_cdr_lengths_requires_framework():
    with pytest.raises(ValueError, match="--cdr-lengths requires --framework or --framework-pdb"):
        _run(
            [
                "design",
                "antibody",
                "--task-name",
                "t_ab_cdr_bad",
                "--out-dir",
                "outputs",
                "--cdr-lengths",
                "H1:7-7",
                "--target-seq",
                "ACDEFGHIK",
                "--dry-run",
            ]
        )


def test_cli_design_antibody_cdr_lengths_not_allowed_with_binder_seq():
    with pytest.raises(ValueError, match="--cdr-lengths cannot be used with --binder-seq"):
        _run(
            [
                "design",
                "antibody",
                "--task-name",
                "t_ab_cdr_with_binder_seq",
                "--out-dir",
                "outputs",
                "--binder-seq",
                "+AAAA 3-3 +BBBB",
                "--cdr-lengths",
                "H1:7-7",
                "--target-seq",
                "ACDEFGHIK",
                "--dry-run",
            ]
        )
