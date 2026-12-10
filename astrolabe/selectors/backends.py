"""Import-free Selector dispatch choices used by execution and preflight."""

from dataclasses import dataclass

from astrolabe.selectors.coordinate_modes import interface_mode


@dataclass(frozen=True)
class SelectorBackend:
    name: str
    imports: tuple[str, ...] = ()
    conditional_software: tuple[str, ...] = ()


SEQUENCE = SelectorBackend("sequence")
EVALUATION_SCORES = SelectorBackend("evaluation_scores")
HIPAE = SelectorBackend("evaluation_scores", ("Bio", "scipy"))
PAIR_SCORE = SelectorBackend("native", ("Bio",))
ROSETTA = SelectorBackend("rosetta", ("pyrosetta",))
NATIVE_COORDINATES = SelectorBackend("native", ("gemmi",))
NATIVE_DISTANCES = SelectorBackend("native", ("gemmi", "scipy"))
BIOTITE = SelectorBackend("biotite", ("gemmi", "biotite"))
TMOL = SelectorBackend("tmol", ("gemmi", "biotite", "tmol"))
ANARCII = SelectorBackend("anarcii", ("anarcii",))
ABNUMBER = SelectorBackend("abnumber", ("abnumber",))
MEMBRANE_OUTER = SelectorBackend("native", ("Bio",))
HOLE = SelectorBackend("hole", ("Bio",), conditional_software=("hole",))


def interface_backend(mode, backend):
    mode = interface_mode(mode)
    if backend == "rosetta" or (backend is None and mode == "rosetta"):
        return ROSETTA
    if mode == "buried_sasa":
        if backend not in {None, "biotite"}:
            raise ValueError("buried_sasa interface supports backend='biotite' or 'rosetta'")
        return BIOTITE
    if backend not in {None, "native"} or mode not in {"heavy_atom", "ca", "sidechain_heavy"}:
        raise ValueError(f"Unsupported interface backend/mode combination: {backend!r}/{mode!r}")
    return NATIVE_DISTANCES


def surface_backend(backend):
    if backend == "rosetta":
        return ROSETTA
    if backend not in {None, "biotite"}:
        raise ValueError(f"Unknown surface backend {backend!r}")
    return BIOTITE


def bfactor_backend(backend, sequence_flank=None):
    if sequence_flank is not None and (type(sequence_flank) is not int or sequence_flank not in (0, 1)):
        raise ValueError("bfactor sequence_flank must be 0 or 1 residue per side")
    if backend == "rosetta":
        if sequence_flank == 0:
            raise ValueError("Historical Rosetta BFactorSelector always includes one flanking residue per side")
        return ROSETTA
    if backend != "native":
        raise ValueError(f"Unknown bfactor backend {backend!r}")
    return NATIVE_COORDINATES


def cdr_backend(backend):
    if backend == "rosetta":
        return ROSETTA
    if backend == "anarcii":
        return ANARCII
    if backend == "abnumber":
        return ABNUMBER
    raise ValueError(f"Unknown cdr backend {backend!r}")


def buried_unsat_backend(backend):
    if backend != "rosetta":
        raise ValueError("No qualified native buried_unsat provider yet; historical replay requires backend='rosetta'")
    return ROSETTA


def interface_energy_backend(backend):
    if backend != "tmol":
        raise ValueError(f"Unsupported interface_energy backend {backend!r}")
    return TMOL


def membrane_provider(region, backend):
    if region == "outer":
        name, expected_backend = "membrane_outer_surface", "native"
    elif region == "pore":
        name, expected_backend = "hole_surface", "hole"
    else:
        raise ValueError("membrane region must be 'outer' or 'pore'")
    if backend is not None and backend != expected_backend:
        raise ValueError(f"membrane(region={region!r}) uses backend={expected_backend!r}")
    return name


def membrane_backend(region, backend):
    return MEMBRANE_OUTER if membrane_provider(region, backend) == "membrane_outer_surface" else HOLE
