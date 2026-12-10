"""Replay this task's declared reference-frame transfer for another model.

This prepares a coordinate-bound diagnostic input. Pocket diagnosis itself uses
the public `astrolabe design pocket-diagnose` entry. It is not a design runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from astrolabe.core.repeat_symmetry import (
    apply_transform, kabsch_transform, load_structure, protein_residues,
)
from astrolabe.selectors.membrane import reference_membrane_depths


def transfer(structure, protocol_path):
    structure, protocol_path = Path(structure).resolve(), Path(protocol_path).resolve()
    protocol = json.loads(protocol_path.read_text())
    if protocol['protocol'] != 'full-chain CA fit used by reference_membrane_depths':
        raise ValueError('Expected the recorded full-chain membrane-frame protocol')
    reference = Path(protocol['reference'])
    if hashlib.sha256(reference.read_bytes()).hexdigest() != protocol['reference_sha256']:
        raise ValueError('Declared membrane reference has changed')
    chain, reference_chain = protocol['current_chain'], protocol['reference_chain']
    depths = reference_membrane_depths(structure, reference, chain=chain, reference_chain=reference_chain)
    current = protein_residues(load_structure(structure), chain)
    original = protein_residues(load_structure(reference), reference_chain)
    source = np.asarray([r['CA'].coord for r in current], float)
    target = np.asarray([r['CA'].coord for r in original], float)
    rotation, translation = kabsch_transform(source, target)
    normal, origin = rotation[:, 2], -translation @ rotation.T
    residual = apply_transform(source, rotation, translation) - target
    return dict(protocol, source=str(structure), source_sha256=hashlib.sha256(structure.read_bytes()).hexdigest(),
                normal=normal.tolist(), origin=origin.tolist(), rotation=rotation.tolist(),
                translation=translation.tolist(), paired_CA=len(current),
                CA_fit_rmsd_A=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
                existing_selector_max_depth_difference_A=float(np.max(np.abs((source-origin)@normal-depths))),
                frame_protocol_source=str(protocol_path),
                frame_protocol_source_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('structure', type=Path)
    parser.add_argument('frame_protocol', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = transfer(args.structure, args.frame_protocol)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output), paired_CA=report['paired_CA'],
                         CA_fit_rmsd_A=report['CA_fit_rmsd_A'])))
