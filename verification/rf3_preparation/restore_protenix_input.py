"""Materialize the historical Protenix #21 alignments from the recorded recipe."""

import argparse
from pathlib import Path
from random import Random


def alignment(sequence, seed):
    rng = Random(seed)
    lines = [">query", sequence]
    for index in range(300):
        row = list(sequence)
        for column in rng.sample(range(len(row)), 4):
            row[column] = rng.choice("ACDEFGHIKLMNPQRSTVWY-")
        if index % 5 == 0:
            row.insert(2, "a")
        lines.extend((f">species_{index} OX={100 + index}", "".join(row)))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # A was used by both the historical GPU single-chain run and the CPU pair.
    # B is the historical CPU replay's fixed second chain.
    for chain, sequence, seed in [
        ("A", "ACDEFGHIKLMNPQRSTVWY", 1),
        ("B", "GGGYTFLQNK", 3),
    ]:
        lines = alignment(sequence, seed)
        path = args.output / f"protenix-historical-{chain}.a3m"
        path.write_text("\n".join(lines) + "\n")

        # This one-row control is a new input for the cache-invalidation arm.
        original = lines[-1]
        for residue in "ACDEFGHIKLMNPQRSTVWY":
            replacement = residue + original[1:]
            if replacement != original and replacement not in lines[1::2]:
                break
        lines[-1] = replacement
        path.with_stem(f"{path.stem}-replacement").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
