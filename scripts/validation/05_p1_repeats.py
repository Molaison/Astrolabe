"""Exercise repeat planning through the CLI and CPU output dispatch, without models."""
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run_cli(*options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, "-B", "-m", "astrolabe.cli", "run",
            "-t", "paper/rna_oligomer_4", *options,
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )


def preview(*options: str, mode="--explain", count=("repeats=2",)):
    return run_cli(mode, *options, *count, "out_dir=preview")


def check_seeds():
    for option in ("+repeat_plan.seeds=[17,18]", "--seed=17"):
        result = preview(option)
        planned = re.findall(r"Repeat (\d+/\d+) uses seed=(\d+),", result.stdout)
        if result.returncode or planned != [("1/2", "17"), ("2/2", "18")]:
            raise SystemExit(f"{option}: unexpected repeats {planned}: {result.stderr}")
        print(f"{option}: planned 17, 18")

    for value in ('"17"', "17", "{1:17,2:18}"):
        result = preview(f"+repeat_plan.seeds={value}")
        if result.returncode != 2 or "repeat_plan.seeds" not in result.stderr:
            raise SystemExit(
                f"repeat_plan.seeds={value}: expected configuration error, "
                f"got exit {result.returncode}: {result.stderr}"
            )
        print(f"repeat_plan.seeds={value}: rejected before execution")


def isolated_outputs(rows, base, seed):
    assert len(rows) == 2, rows
    batch = rows[0][1].parent
    assert batch.parent == base and batch.name.startswith("batch_"), rows
    assert rows == [(seed, batch / "repeat_001"), (seed + 1, batch / "repeat_002")], rows


def check_preview():
    def rows(result, text):
        assert result.returncode == 0, result.stderr
        return [(int(seed), Path(path)) for seed, path in re.findall(
            r'Repeat \d+/\d+ uses seed=(\d+), output base="([^"]+)"', text,
        )]

    original = preview()
    assert rows(original, original.stdout) == [
        (51102, Path("preview/001_seed_51102")), (51103, Path("preview/002_seed_51103")),
    ]
    explicit = preview("--repeats", "2", "repeat_plan.output=null", count=())
    isolated_outputs(rows(explicit, explicit.stdout), Path("preview"), 51102)
    configured = preview("repeat_plan.output=null")
    isolated_outputs(rows(configured, configured.stdout), Path("preview"), 51102)
    with TemporaryDirectory(prefix="beam-config-") as work:
        config = Path(work) / "runs.yaml"
        config.write_text("repeats: 2\nrepeat_plan:\n  output: null\n")
        dry = preview("--standalone", str(config), mode="--dry-run", count=())
        isolated_outputs(rows(dry, dry.stderr), Path("preview"), 51102)
        assert "repeats: 2" in dry.stdout


def check_conflicts():
    for count in (("--repeats", "2"), ("repeats=2",)):
        result = preview(*count, "repeat_plan.output=same", count=())
        assert result.returncode == 2 and "separate output directory" in result.stderr, (
            count, result.returncode, result.stderr,
        )
    with TemporaryDirectory(prefix="beam-conflict-") as work:
        result = run_cli("repeats=2", f"out_dir={work}", "repeat_plan.output=same",
                         "+search.prepare_only=true")
        assert result.returncode == 2 and "separate output directory" in result.stderr, result.stderr
        assert not (Path(work) / "same").exists()


def check_execution():
    from astrolabe.cli.main import with_command_run_config
    from run import _run_repeats_owned

    def dispatch(task, base, *options):
        rows = []

        def receive(config, repeat):
            assert config.seed == repeat.seed and Path(config.out_dir) == repeat.output
            rows.append((config.seed, repeat.output))
            if config.search is not None and not config.search.get("resume"):
                repeat.output.mkdir(parents=True, exist_ok=False)
            return True

        with_command_run_config(
            ["run", "-t", task, f"out_dir={base}", *options],
            lambda cfg: _run_repeats_owned(cfg, hooks={"dispatch_selected_search": receive}),
        )
        return rows

    with TemporaryDirectory(prefix="beam-output-") as work:
        rna = "paper/rna_oligomer_4"
        base = Path(work)
        plain = dispatch(rna, base, "repeats=2", "search=null", "repeat_plan.output=null")
        assert plain == [(51102, base), (51103, base)], plain
        resume = dispatch(rna, base, "+search.resume=true", "repeat_plan.output=null")
        assert resume == [(51102, base)], resume
        (base / "2").symlink_to(base / "1" / "nested")
        try:
            dispatch(rna, base, "repeats=2", 'repeat_plan.output="{repeat}"')
        except ValueError as error:
            assert "cannot be nested" in str(error), error
        else:
            raise AssertionError("accepted nested repeat outputs")
        assert not (base / "1").exists()
        outputs = dispatch(rna, base / "rna", "repeats=2", "repeat_plan.output=null")
        isolated_outputs(outputs, base / "rna", 51102)
        outputs = dispatch("binder_interface_beam", base / "protein", "repeats=2")
        isolated_outputs(outputs, base / "protein", 10079)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O so that all repeat checks execute")
    check_seeds()
    failed = False
    for check in (check_preview, check_conflicts, check_execution):
        try:
            check()
        except Exception as error:
            failed = True
            print(f"FAIL {check.__name__}: {type(error).__name__}: {error}")
        else:
            print(f"PASS {check.__name__}")
    sys.exit(int(failed))
