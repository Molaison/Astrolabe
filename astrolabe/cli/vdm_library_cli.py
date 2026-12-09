"""CLI options shared by Astrolabe and the native COMBS library builder."""

from pathlib import Path


def add_arguments(parser, *, register_leaf=None):
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('build', aliases=['extract'], help="Build one all-family library from COMBS and source PDBs")
    prepare.add_argument('--database', required=True, type=Path)
    prepare.add_argument('--originals', required=True, action='append', type=Path)
    prepare.add_argument('--output', required=True, type=Path)
    prepare.add_argument('--inventory', required=True, type=Path)
    prepare.add_argument('--workers', default=1, type=int)
    check = commands.add_parser('inspect', help="Show which residue-pair families a scan would load")
    check.add_argument('library', type=Path)
    check.add_argument('--pair-types', nargs='+', metavar='PAIR', help="Unordered pairs such as H-K D-R (default: all)")
    missing = commands.add_parser('missing-originals')
    missing.add_argument('--database', required=True, type=Path)
    missing.add_argument('--originals', required=True, type=Path)
    missing.add_argument('--output', required=True, type=Path)
    if register_leaf is not None:
        for leaf in (prepare, check, missing):
            register_leaf(leaf)
    return parser
