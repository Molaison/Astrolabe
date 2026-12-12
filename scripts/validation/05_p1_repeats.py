"""Check repeat seed planning through the CLI without starting models."""
from pathlib import Path
import re
import subprocess
import sys


def preview(*options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, "-B", "-m", "astrolabe.cli", "run",
            "-t", "paper/rna_oligomer_4", "--explain", *options,
            "repeats=2", "out_dir=preview",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        timeout=60,
    )


def main() -> None:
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


if __name__ == "__main__":
    main()
