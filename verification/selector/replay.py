"""Display occurrence sets from the public Selector API on the model fixtures."""

import platform
from pathlib import Path

import gemmi
import numpy

from astrolabe.selectors.selection import AtomName, Chain, SegmentSpan, SelectionContext, Site
from astrolabe.selectors.utils import select


IDENTITIES = ("complex", "chain", "segment")
FIXTURES = Path(__file__).resolve().parent


def labels(sites):
    return sorted(
        f"{site.complex}.{site.chain}.{site.position.name}"
        if isinstance(site.position, AtomName)
        else f"{site.complex}.{site.chain}{site.position}"
        for site in sites
    )


def show(expression, context, reversed_context):
    for identity in IDENTITIES:
        original = labels(select(expression, context, identity=identity).sites)
        reversed_order = labels(select(expression, reversed_context, identity=identity).sites)
        print(f"{identity:7} {expression} -> {original}; reversed input -> {reversed_order}")


def main():
    print(f"Python {platform.python_version()}, NumPy {numpy.__version__}, Gemmi {gemmi.__version__}")
    print(f"select source: {select.__code__.co_filename}")

    spans_a = (SegmentSpan("APrefix", 1, 1), SegmentSpan("Shared", 2, 2))
    polymer = (
        Chain("AB", "A", "A", "AC", spans_a),
        Chain("AC", "A", "A", "AC", spans_a),
        Chain("AB", "B", "B", "CA", (SegmentSpan("Shared", 1, 1), SegmentSpan("BSuffix", 2, 2))),
        Chain("AC", "C", "C", "AC", (SegmentSpan("CPrefix", 1, 1), SegmentSpan("CSuffix", 2, 2))),
    )
    forward = SelectionContext(polymer)
    reverse = SelectionContext(polymer[::-1])
    print("\nPolymer: AB.A2 and AC.A2 share a design-chain position; AB.B1 shares their Segment offset.")
    x = 'positions(2, chain="A", complex="AB")'
    y = 'positions(2, chain="A", complex="AC")'
    for operator in ("&", "|", "-", "^"):
        show(f"{x} {operator} {y}", forward, reverse)
    show(f"~{x}", forward, reverse)
    physical_left = select(x, forward, identity="complex").sites
    physical_right = select(y, forward, identity="complex").sites
    print(f"Wrong order: intersect physical leaves first -> {labels(physical_left & physical_right)}")
    show(f'{x} & positions(1, chain="B", complex="AB")', forward, reverse)
    show(f'{x} & positions(2, chain="C", complex="AC")', forward, reverse)

    ligand = (Chain("AB", "L", "L", None), Chain("AC", "L", "L", None), Chain("AC", "M", "M", None))
    paths = {name: FIXTURES / f"{name}.pdb" for name in ("AB", "AC")}
    atom_ids = {
        Site("AB", "L", AtomName(1, "", "LIG", "O1")): "reference-O",
        Site("AC", "L", AtomName(1, "", "LIG", "OX")): "reference-O",
        Site("AC", "M", AtomName(1, "", "LIG", "OX")): "reference-O",
    }
    oxygen = 'ligand_atoms(names="O1", complex="AB", chain="L")'
    carbon = 'ligand_atoms(names="C1", complex="AB", chain="L")'
    print("\nLigand: different O names mapped, same-named C1 atoms unmapped.")
    with_map = SelectionContext(ligand, paths, atom_ids)
    with_map_reversed = SelectionContext(
        ligand[::-1], dict(reversed(paths.items())), dict(reversed(atom_ids.items()))
    )
    show(oxygen, with_map, with_map_reversed)
    show(carbon, with_map, with_map_reversed)
    print("\nSame ligand coordinates with no map.")
    show(oxygen, SelectionContext(ligand, paths),
         SelectionContext(ligand[::-1], dict(reversed(paths.items()))))


if __name__ == "__main__":
    main()
