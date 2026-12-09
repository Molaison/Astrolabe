"""Bind Protenix output to native feature identities and the written sample."""

from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from types import MappingProxyType

import numpy as np

from astrolabe.evaluators.async_io import (
    AsyncArtifactWriter,
    _atomic_write_bytes,
    get_default_writer,
    parallel_map_ordered,
)
from astrolabe.evaluators.contract import Axis, CoordinateLabel, Metric
from astrolabe.losses.structure_cache import get_or_compute as _cache_get_or_compute


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    return np.asarray(value)


def _load_protenix_cif_atoms(path):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    def _parse(resolved):
        content = resolved.read_bytes()
        cif = MMCIF2Dict(StringIO(content.decode("utf-8")))
        labels = tuple(
            CoordinateLabel(chain, int(position), atom)
            for chain, position, atom in zip(
                cif["_atom_site.auth_asym_id"],
                cif["_atom_site.auth_seq_id"],
                cif["_atom_site.label_atom_id"],
                strict=True,
            )
        )
        xyz = np.asarray(
            [cif[f"_atom_site.Cartn_{axis}"] for axis in "xyz"],
            dtype=float,
        ).T
        xyz.flags.writeable = False
        observed_idx = {}
        duplicate = False
        for idx, label in enumerate(labels):
            if label in observed_idx:
                duplicate = True
            observed_idx[label] = idx
        return content, labels, xyz, MappingProxyType(observed_idx), duplicate

    return _cache_get_or_compute(path, "protenix_cif_atoms", _parse, freeze=False)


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
    _polymer_residue_axis: Axis | None = field(init=False, repr=False, compare=False)
    _polymer_residue_indices: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)
    _identity_chains: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        groups = {}
        for idx, atom in enumerate(self.physical_atoms.labels or ()):
            if atom.chain_id in self.polymer_chains:
                label = CoordinateLabel(atom.chain_id, atom.residue_index)
                groups.setdefault(label, []).append(idx)
        if groups:
            axis = Axis("residue", tuple(groups))
            indices = []
            for row in groups.values():
                arr = np.asarray(row, dtype=np.intp)
                arr.flags.writeable = False
                indices.append(arr)
            object.__setattr__(self, "_polymer_residue_axis", axis)
            object.__setattr__(self, "_polymer_residue_indices", tuple(indices))
        else:
            object.__setattr__(self, "_polymer_residue_axis", None)
            object.__setattr__(self, "_polymer_residue_indices", ())
        object.__setattr__(
            self,
            "_identity_chains",
            all(native == physical for native, physical in self.chain_names.items()),
        )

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

    def _prepare_written_coordinates_bytes(self, path, coordinates):
        from Bio.PDB import MMCIFIO
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        content, labels, xyz, observed_idx, duplicate = _load_protenix_cif_atoms(path)
        expected = _array(coordinates)
        if (duplicate or len(labels) != len(observed_idx)
                or observed_idx.keys() != set(self.native_atoms)
                or expected.shape != (len(observed_idx), 3)):
            raise ValueError(f"Protenix CIF does not match this sample's native atom coordinates: {path}")
        order = np.asarray([observed_idx[label] for label in self.native_atoms], dtype=np.intp)
        if not np.allclose(xyz[order], expected, atol=0.00051, rtol=0):
            raise ValueError(f"Protenix CIF does not match this sample's native atom coordinates: {path}")
        if self._identity_chains:
            return content
        cif = MMCIF2Dict(StringIO(content.decode("utf-8")))
        for field_name, values in cif.items():
            if field_name.endswith("_asym_id") or field_name == "_struct_asym.id":
                cif[field_name] = [self.chain_names.get(value, value) for value in values]
            elif field_name == "_entity_poly.pdbx_strand_id":
                cif[field_name] = [
                    ",".join(self.chain_names.get(name, name) for name in strands.split(","))
                    for strands in values
                ]
        writer = MMCIFIO()
        writer.set_dict(cif)
        buffer = StringIO()
        writer.save(buffer)
        return buffer.getvalue().encode("utf-8")

    def take_written_coordinates(
        self,
        path,
        coordinates,
        target,
        *,
        writer: AsyncArtifactWriter | None = None,
        wait: bool = True,
    ):
        """Check the rank file using atom IDs and the coordinates passed to DataDumper."""
        target_path = Path(target)
        payload = self._prepare_written_coordinates_bytes(path, coordinates)
        active_writer = get_default_writer() if writer is None else writer
        active_writer.write_bytes(target_path, payload, mkdir=True)
        if wait:
            active_writer.wait(target_path)
        return target_path

    def take_written_coordinates_batch(
        self,
        items,
        *,
        writer: AsyncArtifactWriter | None = None,
        wait: bool = True,
        max_workers: int | None = None,
    ):
        """Verify and write multiple Protenix sample CIFs concurrently in input order."""
        use_async_writer = writer is not None or not wait
        active_writer = (get_default_writer() if writer is None else writer) if use_async_writer else None

        def _prepare(item):
            src_path, coordinates, target = item
            target_path = Path(target)
            payload = self._prepare_written_coordinates_bytes(src_path, coordinates)
            if not use_async_writer:
                _atomic_write_bytes(target_path, payload, mkdir=True)
            return target_path, payload

        prepared = parallel_map_ordered(
            _prepare,
            items,
            max_workers=max_workers,
            preserve_context=False,
        )
        targets = tuple(target_path for target_path, _ in prepared)
        if use_async_writer:
            for target_path, payload in prepared:
                active_writer.write_bytes(target_path, payload, mkdir=True)
            if wait:
                active_writer.wait_all(targets)
        return targets

    def validate_full_axes(self, full):
        for field_name, expected in (
            ("atom_to_token_idx", self.atom_to_token), ("token_asym_id", self.token_asym),
        ):
            if field_name in full and not np.array_equal(_array(full[field_name]), expected):
                raise ValueError(f"Protenix confidence {field_name} disagrees with the prepared sample axes")

    def polymer_plddt(self, values):
        values = _array(values)
        if values.shape != (len(self.native_atoms),):
            raise ValueError("Protenix pLDDT does not match the native atom axis")
        if self._polymer_residue_axis is None:
            return None
        return Metric(
            "residue_plddt",
            np.asarray([np.mean(values[idx]) for idx in self._polymer_residue_indices]),
            "fraction",
            (self._polymer_residue_axis,),
        )
