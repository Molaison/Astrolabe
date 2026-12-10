"""Canonical CLI for atom-resolved, explicitly qualified pocket diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def add_arguments(parser):
    parser.add_argument('--structure', required=True, type=Path, help='Bound complex PDB/mmCIF; coordinates are never used to infer bonds.')
    parser.add_argument('--ligand', required=True, nargs=3, metavar=('CHAIN','RESIDUE','CCD'), help='One ligand, e.g. B 1 ZBV.')
    parser.add_argument('--ccd', required=True, type=Path, help='Original ligand CCD including charges, bonds and leaving atoms.')
    parser.add_argument('--covalent-bonds', type=Path, help='JSON list of atom1/atom2 bonds, or run config containing covalent_bonds.')
    parser.add_argument('--output', required=True, type=Path, help='JSON report; atom TSV and voxel NPZ are written beside it.')
    parser.add_argument('--compare', type=Path, help='Parent JSON report; include target repair/removal and new-defect delta.')
    parser.add_argument('--membrane-frame', type=Path, help='JSON origin, normal and half_width_A in the input coordinate frame.')
    parser.add_argument('--buried-sasa', type=float, default=.5, metavar='A2', help='Bound heavy-atom SASA burial ceiling (default .5 A²).')
    parser.add_argument('--voxel-spacing', type=float, default=.6, metavar='A', help='Pocket probe-center voxel spacing (default .6 A).')
    parser.set_defaults(_cuda_preinitialize=False)
    return parser


def run(namespace):
    from astrolabe.mutators.pocket_targets import diagnose_pocket, write_diagnosis, compare_diagnoses
    bonds = []
    if namespace.covalent_bonds:
        declared = json.loads(namespace.covalent_bonds.read_text())
        bonds = declared.get('covalent_bonds', []) if isinstance(declared, dict) else declared
    membrane = json.loads(namespace.membrane_frame.read_text()) if namespace.membrane_frame else None
    chain, number, name = namespace.ligand
    report = diagnose_pocket(structure_path=namespace.structure,
        ligand_selection=(chain,int(number),name), ligand_ccd=namespace.ccd,
        covalent_bonds=bonds, buried_sasa_A2=namespace.buried_sasa,
        voxel_spacing_A=namespace.voxel_spacing, membrane=membrane,
        progress=lambda stage,seconds: print(f'pocket-diagnose {stage}: {seconds:.3f} s', file=sys.stderr, flush=True))
    if namespace.compare:
        report['comparison'] = compare_diagnoses(json.loads(namespace.compare.read_text()), report)
    serialized = write_diagnosis(report, namespace.output)
    print(json.dumps(dict(output=str(namespace.output), counts=serialized['counts'],
        cavity_volumes_A3=serialized['cavities']['class_volumes_A3'],
        interpretation=serialized['protocol']['interpretation'], wall_seconds=serialized['wall_seconds']), indent=2))
    return 0
