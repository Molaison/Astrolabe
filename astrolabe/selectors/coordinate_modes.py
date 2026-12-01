"""Names shared by legacy and native interface analysis."""


_ALIASES = {
    **dict.fromkeys(("heavy", "atom", "all_atom", "heavyatom"), "heavy_atom"),
    **dict.fromkeys(("buried", "buried_surface", "buried_surface_area", "delta_sasa"), "buried_sasa"),
    **dict.fromkeys(("pyrosetta", "legacy"), "rosetta"),
    **dict.fromkeys(("ca_ca", "c_alpha", "calpha"), "ca"),
    **dict.fromkeys(("sc", "sidechain", "side_chain", "sidechain_heavy_atom", "sidechain_heavy_atoms"), "sidechain_heavy"),
    **dict.fromkeys(("relative_sasa", "rel_sasa"), "sasa"),
}


def interface_mode(mode):
    normalized = str(mode).strip().lower().replace("-", "_")
    return _ALIASES.get(normalized, normalized)
