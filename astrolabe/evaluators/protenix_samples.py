"""Bind Protenix output to native feature identities and the written sample."""

from dataclasses import dataclass
from io import StringIO

import numpy as np

from astrolabe.evaluators.contract import Axis, CoordinateLabel, Metric


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    return np.asarray(value)


@dataclass(frozen=True)
class ProtenixSampleAxes:
    native_atoms: tuple[CoordinateLabel, ...]
    physical_atoms: Axis
    tokens: Axis
    chains: Axis
    atom_to_token: np.ndarray
    token_asym: np.ndarray
    polymer_chains: frozenset[str]
    chain_names: dict[str, str]

    @classmethod
    def from_features(cls, data, atoms, physical_entities):
        features = data["input_feature_dict"]
        atom_to_token = _array(features["atom_to_token_idx"])
        token_asym = _array(features["asym_id"])
        token_position = _array(features["residue_index"])
        if (atom_to_token.shape != (len(atoms),)
                or not np.array_equal(np.unique(atom_to_token), np.arange(len(token_asym)))
                or not np.array_equal(atoms.asym_id_int, token_asym[atom_to_token])
                or not np.array_equal(atoms.res_id, token_position[atom_to_token])):
            raise ValueError("Protenix atom assignment disagrees with native token features")

        polymer_entities = data["entity_poly_type"]
        native_atoms = []
        physical_atoms = []
        token_labels = {}
        chain_names = {}
        chains_by_asym = {}
        for token, native, entity, asym, position, atom in zip(
            atom_to_token, atoms.chain_id, atoms.label_entity_id, atoms.asym_id_int,
            atoms.res_id, atoms.atom_name, strict=True,
        ):
            physical = physical_entities.get(str(entity))
            if not physical:
                raise ValueError(f"Protenix entity {entity} has no single physical chain")
            if (chain_names.setdefault(str(native), physical) != physical
                    or chains_by_asym.setdefault(int(asym), physical) != physical):
                raise ValueError(f"Protenix asym {asym} maps to multiple physical chains")
            native_atoms.append(CoordinateLabel(str(native), int(position), str(atom)))
            physical_atoms.append(CoordinateLabel(physical, int(position), str(atom)))
            token_label = CoordinateLabel(
                physical, int(position), None if entity in polymer_entities else str(atom),
            )
            if token_labels.setdefault(int(token), token_label) != token_label:
                raise ValueError(f"Protenix token {token} spans incompatible atom identities")
        if len(set(native_atoms)) != len(native_atoms) or len(set(physical_atoms)) != len(physical_atoms):
            raise ValueError("Protenix native or physical atom labels are ambiguous")
        if len(set(chain_names.values())) != len(chain_names):
            raise ValueError("Protenix native chains do not map one-to-one to physical chains")
        return cls(
            tuple(native_atoms), Axis("atom", tuple(physical_atoms)),
            Axis("token", tuple(token_labels[i] for i in range(len(token_asym)))),
            Axis("chain", tuple(CoordinateLabel(chains_by_asym[i]) for i in np.unique(token_asym))),
            atom_to_token, token_asym,
            frozenset(physical_entities[entity] for entity in polymer_entities),
            chain_names,
        )

    def take_written_coordinates(self, path, coordinates, target):
        """Check the rank file using atom IDs and the coordinates passed to DataDumper."""
        from Bio.PDB import MMCIFIO
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        content = path.read_bytes()
        cif = MMCIF2Dict(StringIO(content.decode("utf-8")))
        labels = tuple(
            CoordinateLabel(chain, int(position), atom) for chain, position, atom in zip(
                cif["_atom_site.auth_asym_id"], cif["_atom_site.auth_seq_id"],
                cif["_atom_site.label_atom_id"], strict=True,
            )
        )
        xyz = np.asarray([cif[f"_atom_site.Cartn_{axis}"] for axis in "xyz"], dtype=float).T
        observed = dict(zip(labels, xyz, strict=True))
        expected = _array(coordinates)
        if (len(labels) != len(observed) or observed.keys() != set(self.native_atoms)
                or expected.shape != (len(observed), 3)
                or not np.allclose(
                    [observed[label] for label in self.native_atoms], expected, atol=0.00051, rtol=0,
                )):
            raise ValueError(f"Protenix CIF does not match this sample's native atom coordinates: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if all(native == physical for native, physical in self.chain_names.items()):
            target.write_bytes(content)
            return target
        for field, values in cif.items():
            if field.endswith("_asym_id") or field == "_struct_asym.id":
                cif[field] = [self.chain_names.get(value, value) for value in values]
            elif field == "_entity_poly.pdbx_strand_id":
                cif[field] = [
                    ",".join(self.chain_names.get(name, name) for name in strands.split(","))
                    for strands in values
                ]
        writer = MMCIFIO()
        writer.set_dict(cif)
        writer.save(str(target))
        return target

    def validate_full_axes(self, full):
        for field, expected in (
            ("atom_to_token_idx", self.atom_to_token), ("token_asym_id", self.token_asym),
        ):
            if field in full and not np.array_equal(_array(full[field]), expected):
                raise ValueError(f"Protenix confidence {field} disagrees with the prepared sample axes")

    def polymer_plddt(self, values):
        values = _array(values)
        if values.shape != (len(self.native_atoms),):
            raise ValueError("Protenix pLDDT does not match the native atom axis")
        groups = {}
        for atom, value in zip(self.physical_atoms.labels, values, strict=True):
            if atom.chain_id in self.polymer_chains:
                label = CoordinateLabel(atom.chain_id, atom.residue_index)
                groups.setdefault(label, []).append(value)
        if groups:
            return Metric(
                "residue_plddt", np.asarray([np.mean(row) for row in groups.values()]),
                "fraction", (Axis("residue", tuple(groups)),),
            )
        return None
