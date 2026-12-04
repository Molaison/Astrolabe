"""The native Rosetta side-chain repack hook as a fixed-coordinate operation."""
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from astrolabe.design.operations import operation
from astrolabe.design.owner import SCIENTIFIC_OWNER
from astrolabe.design.types import ArtifactBank, Dependency, TransformRequest, key_for
from astrolabe.structure_processors.base import StructureProcessorRegistry
from astrolabe.structure_processors.typed_coordinates import (
    BYTES, JSON, PROCESSED_COORDINATES, ProcessedCoordinates, artifact_for,
    coordinate_bytes, coordinates, object_schema,
)
from .rosetta_minimize import _minimize_path


ROSETTA_MINIMIZE = "rosetta_minimize"


def _package_version():
    try:
        return version("pyrosetta")
    except PackageNotFoundError:
        return None


def require_rosetta():
    if _package_version() is None:
        raise ValueError("Selected rosetta_minimize transform requires the PyRosetta runtime")


def rosetta_minimize(*, alias, options, context):
    effective = {"mode": "repack", "only_if_energy_above": None, "relax_repeats": 5,
                 "cartesian": False, **options}

    def repack(request):
        require_rosetta()
        data = context.data
        source = request.artifact
        if source.candidate != context.initial.identity or source.occurrences != context.system.occurrences:
            raise ValueError("Rosetta repack requires coordinates of the fixed archive candidate")
        structure = coordinates(data, source)
        suffix = {"Pdb": ".pdb", "Mmcif": ".cif"}.get(structure.input_format.name)
        if suffix is None:
            raise ValueError("Rosetta repack requires a PDB or mmCIF input")
        with TemporaryDirectory(prefix="astrolabe-rosetta-repack-") as directory, SCIENTIFIC_OWNER:
            path = Path(directory) / f"input{suffix}"
            path.write_bytes(coordinate_bytes(data, source))
            chosen, native = _minimize_path(path, Path(directory) / "repacked.pdb", **effective)
            coordinate_blob = data.put(chosen.read_bytes(), BYTES)
        report = {"mode": native["mode"], "status": "applied" if native["ran"] else "threshold_skipped",
                  "energy_before": native["energy_before"], "energy_after": native["energy_after"],
                  "units": "Rosetta energy units",
                  "pyrosetta_distribution": _package_version()}
        if not all(isfinite(report[key]) for key in ("energy_before", "energy_after")):
            raise ValueError("Native Rosetta repack returned a nonfinite energy")
        record = data.put(ProcessedCoordinates(coordinate_blob, data.put(report, JSON)), PROCESSED_COORDINATES)
        artifact = artifact_for(candidate=source.candidate, occurrences=source.occurrences,
                                sample=source.sample, content=record, parents=(source.identity,),
                                dependencies=(Dependency("processor", producer),
                                              Dependency("coordinate-bytes", coordinate_blob.identity)))
        # Validate that the native writer preserved the full physical layout
        # and fixed sequence before releasing coordinates to a consumer.
        coordinates(data, artifact)
        return ArtifactBank((artifact,))

    adapter = operation(alias, TransformRequest, ArtifactBank, repack, version="1", options=effective,
        schema=object_schema({"mode": {"const": "repack"}, "only_if_energy_above": {"type": ["number", "null"]},
                              "relax_repeats": {"type": "integer", "minimum": 1},
                              "cartesian": {"const": False}}),
        model_identity=key_for(("PyRosetta", _package_version())),
        reference_codecs=(BYTES, JSON, PROCESSED_COORDINATES))
    producer = adapter.descriptor.identity
    # The native packer uses the live Rosetta RNG and installation database.
    # Runtime has no portable proof for either under the existing hook protocol.
    adapter.resume_assets_verified = False
    adapter.startup_check = require_rosetta
    adapter.artifact_count = 1
    return adapter


StructureProcessorRegistry.register_operation(ROSETTA_MINIMIZE, rosetta_minimize)
