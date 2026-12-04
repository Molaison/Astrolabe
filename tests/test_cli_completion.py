from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from astrolabe.posthoc.db import open_db, upsert_records


def _seed_db(db_path: Path, records: list[dict]) -> None:
    conn = open_db(db_path)
    try:
        upsert_records(conn, records)
    finally:
        conn.close()


def _write_completion_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "scores.sqlite"
    structure = tmp_path / "outputs" / "task_a" / "001_run" / "structures" / "step_000_AB_model.cif"
    structure.parent.mkdir(parents=True, exist_ok=True)
    structure.write_text("data\n", encoding="utf-8")
    _seed_db(
        db_path,
        [
            {
                "run_dir": tmp_path / "outputs" / "task_a" / "001_run",
                "task": "task_a",
                "run": "001_run",
                "step": 0,
                "oligo": "AB",
                "structure_path": structure,
                "metrics": {
                    "weighted_score": 1.2,
                    "iptm": 0.81,
                    "AB.iptm": 0.81,
                    "A.iptm": 0.76,
                    "binder_ptm": 0.72,
                    "A.hotspot_target_global": 0.5,
                    "AB.binding_site_allowed_min_dist": 1.0,
                },
                "scores_mtime_ns": 1,
                "scores_size": 10,
            }
        ],
    )
    return db_path


def test_bash_completion_script_round_trip_for_filter_out_db_option() -> None:
    bash = shutil.which("bash")
    assert bash is not None
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
source <(astrolabe completion bash)
COMP_WORDS=(astrolabe posthoc filter --out)
COMP_CWORD=3
_astrolabe_completion
printf '%s\\n' "${{COMPREPLY[@]}}"
"""
    res = subprocess.run([bash, "-lc", program], check=True, text=True, capture_output=True)
    assert "--out-db" in res.stdout


def test_zsh_completion_script_round_trip_for_filter_out_db_option() -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "$arg"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
source <(astrolabe completion zsh)
words=(astrolabe posthoc filter --out)
CURRENT=4
PREFIX='--out'
SUFFIX=''
_astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert "--out-db" in res.stdout


def test_bash_completion_script_round_trip_for_filter_expr(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    assert bash is not None
    db_path = _write_completion_db(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
source <(astrolabe completion bash)
COMP_WORDS=(astrolabe posthoc filter --db "{db_path}" --expr 'weighted_score > AB.i')
COMP_CWORD=6
_astrolabe_completion
printf '%s\\n' "${{COMPREPLY[@]}}"
"""
    res = subprocess.run([bash, "-lc", program], check=True, text=True, capture_output=True)
    assert "weighted_score > AB.iptm" in res.stdout


def test_zsh_completion_script_round_trip_for_filter_expr(tmp_path: Path) -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    db_path = _write_completion_db(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "${{IPREFIX-}}${{arg}}"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
    source <(astrolabe completion zsh)
    words=(astrolabe posthoc filter --db "{db_path}" --expr 'weighted_score > AB.i')
    CURRENT=7
    PREFIX='weighted_score > AB.i'
    SUFFIX=''
_astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert "weighted_score > AB.iptm" in res.stdout


def test_zsh_completion_init_script_registers_without_manual_compinit() -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
source <(astrolabe completion zsh --init)
whence -w compdef
print SEP
(( $+functions[_astrolabe_completion] )) && print HAS_FUNC || print NO_FUNC
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert "compdef: function" in res.stdout
    assert "HAS_FUNC" in res.stdout


def test_zsh_completion_script_uses_design_child_subcommands_not_root_commands(
    tmp_path: Path,
) -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    repo_root = Path(__file__).resolve().parents[1]
    marker = tmp_path / "python_complete_called.txt"
    program = f"""
set -euo pipefail
function astrolabe() {{
  if [[ "$1" == completion && "$2" == zsh ]]; then
    "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
    return
  fi
  if [[ "$1" == completion && "$2" == complete ]]; then
    print CALLED >> "{marker}"
    "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
    return
  fi
  return 0
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "${{IPREFIX-}}${{arg}}"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
source <(astrolabe completion zsh)
words=(astrolabe design '')
CURRENT=3
PREFIX=''
SUFFIX=''
_astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert not marker.exists()
    assert "protein-binder" in res.stdout
    assert "run" not in res.stdout


def test_zsh_completion_script_uses_prefix_for_midword_filter_expr(tmp_path: Path) -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    db_path = _write_completion_db(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "${{IPREFIX-}}${{arg}}"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
source <(astrolabe completion zsh)
words=(astrolabe posthoc filter --db "{db_path}" --expr '(max(iptm) - iptm  ) < 0.2')
CURRENT=7
PREFIX='(max(iptm) - iptm  '
SUFFIX=') < 0.2'
_astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert "(max(iptm) - iptm  AB.iptm" in res.stdout


def test_zsh_completion_script_handles_full_expr_word_without_complete_in_word(
    tmp_path: Path,
) -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    db_path = _write_completion_db(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "${{IPREFIX-}}${{arg}}"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
source <(astrolabe completion zsh)
words=(astrolabe posthoc filter --filter-expr '  > 0' --db "{db_path}")
CURRENT=5
PREFIX='  > 0'
IPREFIX=''
SUFFIX=''
ISUFFIX=''
_astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert "  iptm > 0" in res.stdout


def test_zsh_completion_script_visible_candidates_do_not_duplicate_iprefix_after_open_paren(
    tmp_path: Path,
) -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    db_path = _write_completion_db(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "${{IPREFIX-}}${{arg}}"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
source <(astrolabe completion zsh)
words=(astrolabe posthoc filter --filter-expr '' --db "{db_path}")
CURRENT=5
PREFIX=''
IPREFIX='('
SUFFIX=' +A.hotspot_target_global + AB.binding_site_allowed_min_dist ) > 0'
ISUFFIX=''
_astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert "(A.hotspot_target_global" in res.stdout
    assert "((A.hotspot_target_global" not in res.stdout


def test_zsh_completion_script_visible_candidates_do_not_duplicate_iprefix_after_plus(
    tmp_path: Path,
) -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    db_path = _write_completion_db(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    program = f"""
set -euo pipefail
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "${{IPREFIX-}}${{arg}}"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
source <(astrolabe completion zsh)
words=(astrolabe posthoc filter --filter-expr '' --db "{db_path}")
CURRENT=5
PREFIX=''
IPREFIX='( +A.hotspot_target_global + AB.binding_site_allowed_min_dist+'
SUFFIX=' ) > 0'
    ISUFFIX=''
    _astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    needle = "( +A.hotspot_target_global + AB.binding_site_allowed_min_dist+AB.iptm"
    assert needle in res.stdout
    assert (
        "( +A.hotspot_target_global + AB.binding_site_allowed_min_dist+"
        "( +A.hotspot_target_global + AB.binding_site_allowed_min_dist+AB.iptm"
    ) not in res.stdout


def test_zsh_completion_script_completes_config_dir_value_after_subcommand(
    tmp_path: Path,
) -> None:
    zsh = shutil.which("zsh")
    assert zsh is not None
    repo_root = Path(__file__).resolve().parents[1]
    (tmp_path / "configs").mkdir()
    program = f"""
set -euo pipefail
cd "{tmp_path}"
function astrolabe() {{
  "{sys.executable}" -c "import sys; sys.path.insert(0, '{repo_root}/vendor'); sys.path.insert(0, '{repo_root}'); from astrolabe.cli import main; main(sys.argv[1:])" "$@"
}}
function compdef() {{ :; }}
function compadd() {{
  local emit=0
  local arg
  for arg in "$@"; do
    if [[ "$emit" == 1 ]]; then
      print -- "$arg"
      continue
    fi
    if [[ "$arg" == -- ]]; then
      emit=1
    fi
  done
}}
source <(astrolabe completion zsh)
words=(astrolabe design protein-binder --config-dir conf)
CURRENT=5
PREFIX='conf'
SUFFIX=''
_astrolabe_completion
"""
    res = subprocess.run([zsh, "-lc", program], check=True, text=True, capture_output=True)
    assert "configs/" in res.stdout
