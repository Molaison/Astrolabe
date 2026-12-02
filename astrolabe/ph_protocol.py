"""Shared task intent for a two-endpoint pH comparison."""

from dataclasses import dataclass
import os
from pathlib import Path


# The first token is the higher-pH proxy, the second the lower-pH proxy.
TOKENS_BY_RESIDUE = {
    "H": ("HIS-S", "HIS-P"),
    "D": ("ASP-D", "ASP-P"),
    "E": ("GLU-D", "GLU-P"),
}
PREFERENCE_SIGN = {"acid-off": 1, "acid-on": -1}
PROPKA_PYTHON_ENV = "GH_PROPKA_PYTHON"
PROPKA_PYTHON_KEY = "subprocess_envs.propka.python_bin"
PROPKA_PYTHON_REFERENCE = "${" + PROPKA_PYTHON_KEY + "}"


def propka_python_path(value=None, *, check_executable=True):
    """Resolve the selected external interpreter without dereferencing a venv symlink."""
    if value is None:
        value = os.environ.get(PROPKA_PYTHON_ENV)
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str) or not value.strip() or "${" in value:
        raise ValueError(f"Set {PROPKA_PYTHON_KEY} or {PROPKA_PYTHON_ENV} to a PROPKA 3.5.1 Python interpreter")
    path = Path(value).expanduser().absolute()
    if check_executable and (not path.is_file() or not os.access(path, os.X_OK)):
        raise ValueError(f"{PROPKA_PYTHON_KEY}: not an executable interpreter: {path}")
    return str(path)


def endpoint_rosetta_seed(seed):
    """Keep archived int31 seeds; project the rest of the run's uint32 range to positive int31."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("pH endpoint seed must be an integer in [0, 2**32)")
    max_int31 = 2**31 - 1
    return seed if seed <= max_int31 else 1 + (seed - 1) % max_int31


def parse_ph_window(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(
        type(endpoint) not in (int, float) or not 0 <= endpoint <= 14
        for endpoint in value
    ) or not value[0] < value[1]:
        raise ValueError("ph_window must be two ascending numeric endpoints in [0, 14]")
    return tuple(map(float, value))


@dataclass(frozen=True)
class PhEndpoints:
    ph_window: tuple[float, float]
    direction: str

    @classmethod
    def parse(cls, window, direction):
        if not isinstance(direction, str) or direction not in PREFERENCE_SIGN:
            raise ValueError("direction must be acid-on or acid-off")
        return cls(parse_ph_window(window), direction)

    @property
    def preference_sign(self):
        return PREFERENCE_SIGN[self.direction]

    def proton_tokens(self, residues):
        if not isinstance(residues, list) or not residues or any(
            not isinstance(residue, str) or residue not in TOKENS_BY_RESIDUE for residue in residues
        ) or len(set(residues)) != len(residues):
            raise ValueError("Proton center_residues must be a unique, nonempty list of H, D or E")
        offsets = (0, 1) if self.direction == "acid-off" else (1, 0)
        states = {residue: tuple(TOKENS_BY_RESIDUE[residue][index] for index in offsets)
                  for residue in residues}
        return {aa: target for aa, (target, _) in states.items()}, {
            target: [contrast] for target, contrast in states.values()
        }


def select_protein_residues(selector, context, assembly):
    """Bind occurrence-aware Selector sites to author residue keys on their structure."""
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.SeqUtils import seq1
    from astrolabe.selectors.utils import select

    sites = sorted((site for site in select(selector, context, identity="complex", ligand_atoms=False).sites
                    if site.complex == assembly), key=lambda site: (site.chain, site.position))
    path = Path(context.structures[assembly])
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    models = list(parser.get_structure("center_selector", path))
    if len(models) != 1:
        raise ValueError("pH centre Selector requires exactly one structural model")
    result = []
    for chain_name in sorted({site.chain for site in sites}):
        chain = context.by_chain[assembly, chain_name]
        if chain.polymer_type != "p" or chain_name not in models[0]:
            raise ValueError("pH centre Selector requires a physical protein chain from the structure")
        residues = [r for r in models[0][chain_name] if r.id[0] == " "]
        if "".join(seq1(r.resname) for r in residues) != chain.sequence:
            raise ValueError("pH centre Selector chain sequence does not match the author structure")
        for site in (site for site in sites if site.chain == chain_name):
            residue = residues[site.position - 1]
            result.append((chain, site.position - 1, residue.id[1], residue.id[2].strip(), seq1(residue.resname)))
    return result
