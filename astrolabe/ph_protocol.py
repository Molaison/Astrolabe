"""Shared task intent for a two-endpoint pH comparison."""

from dataclasses import dataclass


# The first token is the higher-pH proxy, the second the lower-pH proxy.
TOKENS_BY_RESIDUE = {
    "H": ("HIS-S", "HIS-P"),
    "D": ("ASP-D", "ASP-P"),
    "E": ("GLU-D", "GLU-P"),
}
PREFERENCE_SIGN = {"acid-off": 1, "acid-on": -1}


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
