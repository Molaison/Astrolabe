"""Task input and cross-reference checks without model/runtime construction."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import re

from astrolabe.core.binding_site import parse_binding_site
from astrolabe.core.chain_resolution import chain_to_protomer, resolve_selector_chain_ids
from astrolabe.config.loss_config import loss_oligomers


_TYPE_ALIASES = {
    "p": "p", "prot": "p", "protein": "p", "r": "r", "rna": "r",
    "d": "d", "dna": "d", "s": "s", "smiles": "s", "c": "c", "ccd": "c",
}
_ALPHABETS = {"p": "ACDEFGHIKLMNPQRSTVWY?X", "r": "ACGU?", "d": "ACGT?"}


@dataclass
class SegmentInventory:
    # Like Protomer.initialize, each new binding replaces the previous alias.
    # None denotes a type or length that a pending input has yet to determine.
    by_alias: dict[str, tuple[str | None, int | None]] = field(default_factory=dict)
    pending_kinds: set[str] = field(default_factory=set)
    mutable_cys: dict[str, list[int]] = field(default_factory=dict)


def _unresolved(value):
    return type(value) is object or isinstance(value, str) and ("${" in value or value == "???")


def _contains_unresolved(value):
    if isinstance(value, Mapping):
        return any(_contains_unresolved(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_unresolved(v) for v in value)
    return _unresolved(value)


def sequence_inventory(seqs, types, files, *, check_paths, fail):
    """Return known length upper bounds and segment aliases; never sample RNG.

    Unknown lengths stay unknown. Structure sequences use the exact lightweight
    parser used by Protomer. Atom geometry and chemistry remain runtime checks.
    """
    from astrolabe.core.sequence_ranges import parse_random_length_range, parse_ranges
    from astrolabe.core.structure_parser import create_structure_parser

    bounds, segments, structures = {}, SegmentInventory(), {}

    for proto, value in types.items():
        if not _unresolved(value) and (not isinstance(value, str) or value.lower() not in _TYPE_ALIASES):
            fail(f"types.{proto}", "expected a supported protomer type (protein/RNA/DNA/SMILES/CCD)")

    def structure(alias, *, preview_sequence=False):
        filename = files.get(alias)
        if (not check_paths and not preview_sequence) or not isinstance(filename, str) or _unresolved(filename):
            return None
        if alias not in structures:
            try:
                if not check_paths and not Path(filename).is_file():
                    return None
                structures[alias] = create_structure_parser(filename).parse()
                if check_paths and not structures[alias]:
                    fail(f"named_files.{alias}", "structure contains no readable residues")
            except (OSError, ValueError, TypeError, UnicodeError, EOFError) as exc:
                if check_paths:
                    fail(f"named_files.{alias}", f"cannot read structure: {exc}")
                structures[alias] = {}
        return structures[alias]

    cys_by_alias = {}

    def segment_length(token, kind, path, cysteines):
        if kind not in _ALPHABETS:
            return None  # A pending type or a chemical literal has no residue bound here.
        token = token.removeprefix("+")
        clean = token.replace("+", "").split(":", 1)[0]
        binding = segments.by_alias.get(clean)
        if binding is not None and binding[0] in {None, kind}:
            cysteines.extend(cys_by_alias.get(clean, ()))
            return binding[1]
        if clean and binding is None and kind in segments.pending_kinds:
            return None  # A pending earlier statement could supply this alias.
        if token and set(token) <= set("0123456789-+"):
            return parse_random_length_range(token)[1]
        if clean in files:
            if kind != "p":
                raise ValueError("structure-backed segments support only protein protomers")
            if ":" not in token or not token.split(":", 1)[1]:
                raise ValueError("file segment requires alias:chain or alias:chain-range")
            ranges = parse_ranges(token.split(":", 1)[1])
            data = structure(clean, preview_sequence=True)
            if not data:
                return None
            length = 0
            for chain, indices in ranges.items():
                if chain not in data:
                    if not check_paths:
                        return None
                    fail(path, f"structure {clean!r} has no chain {chain!r}")
                    continue
                available, sequence = data[chain]
                missing = set(indices) - set(available)
                if missing:
                    if not check_paths:
                        return None
                    fail(path, f"residues {sorted(missing)} not found in structure {clean!r} chain {chain!r}")
                if not missing:
                    if indices:
                        by_number = dict(zip(available, sequence))
                        selected = (by_number[i] for i in indices)
                    else:
                        selected = sequence
                    cysteines.extend(length + i for i, aa in enumerate(selected) if aa == "C")
                length += len(indices) if indices else len(sequence)
            # Optional preview reads must not tighten normal validation bounds.
            return length if check_paths else None
        if ":" in token:
            raise ValueError(f"undefined named-file alias {clean!r}")
        literal = re.sub(r"[\[\(].+?[\]\)]", "?", clean)
        if literal and all(base in _ALPHABETS[kind] for base in literal):
            if kind == "p":
                cysteines.extend(i for i, aa in enumerate(literal) if aa == "C")
            return len(literal)
        raise ValueError("invalid sequence segment; expected literal, min-max, named-file or earlier segment alias")

    for proto, statement in seqs.items():
        path = f"seqs.{proto}"
        if not isinstance(proto, str) or re.fullmatch(r"[A-Za-z+]", proto) is None:
            fail(path, "expected a single A-Z/a-z/+ protomer identifier")
        value = types.get(proto, "p")
        kind = _TYPE_ALIASES.get(value.lower()) if isinstance(value, str) else None
        if _unresolved(statement):
            if kind != "s":
                segments.pending_kinds.update({kind} if kind else _TYPE_ALIASES.values())
                # An unknown statement can rebind any earlier explicit alias.
                segments.by_alias = dict.fromkeys(segments.by_alias, (None, None))
            continue
        if not isinstance(statement, str) or not statement.strip():
            fail(path, "expected a non-empty sequence statement string")
            continue
        total = 0
        for i, token in enumerate(statement.split(), 1):
            aliases = []
            if kind != "s":
                token, *aliases = token.split("@")
            cysteines = []
            try:
                length = segment_length(token, kind, path, cysteines)
            except (ValueError, TypeError) as exc:
                fail(path, str(exc))
                length = None
            if token.startswith("+"):
                cysteines.clear()
            if total is not None and cysteines:
                segments.mutable_cys.setdefault(proto, []).extend(total + i for i in cysteines)
            for alias in (f"{proto}_{i}", *aliases):
                if alias:
                    segments.by_alias[alias] = (kind, length)
                    cys_by_alias[alias] = cysteines
            total = total + length if total is not None and length is not None else None
        bounds[proto] = total
    return bounds, segments, structure


def unlocked_cys_warnings(inventory, cyclization):
    """Report possible pairs, not a claim about S-S geometry or dynamic selectors."""
    from astrolabe.core.cyclization import derive_locked_positions, parse_cyclization, resolve_cyclization_bonds

    segments = inventory.get("segments")
    if not segments or not segments.mutable_cys:
        return
    locked = {}
    if cyclization:
        if _contains_unresolved(cyclization):
            return
        try:
            spec = parse_cyclization(cyclization)
            if spec:
                bonds = resolve_cyclization_bonds(spec, protomer_lengths=inventory["sequence_bounds"])
                locked = derive_locked_positions(bonds)
        except (ValueError, TypeError, KeyError):
            # Only the runtime owner can resolve locks on unknown sequence lengths.
            return
    for proto, sites in segments.mutable_cys.items():
        mutable = [i + 1 for i in sites if i not in locked.get(proto, ())]
        if len(mutable) >= 2:
            yield (f"seqs.{proto}: unlocked Cys positions {mutable} may include a conserved "
                   "disulfide pair. Fix the Cys segments with +C or add a "
                   "conserved_cys_preserved acceptance_gate. Pairing is not inferred.")


def validate_references(values, *, check_paths, fail):
    """Only validate fields supplied by task_startup, not inactive model defaults."""
    seqs = values.get("seqs") or {}
    types = values.get("types") or {}
    files = values.get("named_files") or {}
    if not all(isinstance(v, Mapping) for v in (seqs, types, files)):
        return
    bounds, segments, structure = sequence_inventory(
        seqs, types, files, check_paths=check_paths, fail=fail)
    stages = values.get("stages") or {}
    oligos = set()
    if isinstance(stages, Mapping):
        for stage in stages.values():
            if isinstance(stage, Mapping):
                entries = stage.get("oligo")
                if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
                    continue
                for oligo in entries:
                    if isinstance(oligo, str) and re.fullmatch(r"[-~]?[A-Za-z+]+", oligo):
                        oligos.add(oligo.lstrip("-~"))

    def site_check(raw_site, path, targets):
        if not isinstance(raw_site, Mapping):
            fail(path, "expected a binder/target mapping")
            return
        if _contains_unresolved(raw_site):
            return
        try:
            spec = parse_binding_site(raw_site)
        except (ValueError, TypeError, IndexError, AttributeError) as exc:
            fail(path, str(exc))
            return
        if spec is None:
            return
        for field, selected in (("binder", spec.binder), ("target", spec.target)):
            for oligo in targets:
                chains = resolve_selector_chain_ids(oligo, selected.chain)
                if not chains:
                    fail(f"{path}.{field}", f"selector {selected.chain!r} matches no chain/protomer in {oligo!r}")
                for chain in chains:
                    proto = chain_to_protomer(oligo)[chain]
                    maximum = bounds.get(proto)
                    if maximum is not None and any(p > maximum for p in selected.positions):
                        fail(f"{path}.{field}", f"residue position exceeds sequence length upper bound {maximum} for {oligo}:{chain}")

    site = values.get("binding_site")
    if site is not None and not _unresolved(site):
        if not isinstance(site, Mapping):
            fail("binding_site", "expected a mapping")
        elif "binder" in site or "target" in site:
            site_check(site, "binding_site", oligos)
        else:
            # Partial maps are valid: a complex can deliberately have no site.
            for oligo, config in site.items():
                if oligos and oligo not in oligos:
                    continue  # Unselected per-complex settings are not consumed.
                elif config is not None:
                    site_check(config, f"binding_site.{oligo}", [oligo])

    references = values.get("structure_references") or {}
    for name, ref in references.items():
        if not isinstance(ref, Mapping) or _contains_unresolved(ref):
            continue
        path = f"structure_references.{name}"
        alias = ref.get("file")
        mapping = ref.get("chain_map") or {}
        if "seqs" in values and set(mapping.values()) - seqs.keys():
            fail(path, "references unknown protomers")
        if alias not in files:
            fail(path + ".file", f"undefined named-file alias {alias!r}")
            continue
        data = structure(alias)
        if data is not None:
            for chain, proto in mapping.items():
                if chain not in data:
                    fail(path + ".chain_map", f"reference has no chain {chain!r}")
                elif bounds.get(proto) is not None and len(data[chain][1]) != bounds[proto]:
                    fail(path, f"reference chain {chain!r} length differs from protomer {proto!r} length")

    ligand = values.get("ligand_resnames")
    if ligand is not None and not _unresolved(ligand):
        if not isinstance(ligand, Mapping):
            fail("ligand_resnames", "expected a residue-name mapping")
        elif any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                 for k, v in ligand.items()):
            fail("ligand_resnames", "expected non-empty string keys and residue names")
    return oligos, segments if "seqs" in values else None, bounds if "seqs" in values else None


def validate_loss_references(options, *, path, oligos, segments, fail):
    field = "_for" if "_for" in options else "oligomer_specific"
    try:
        targets = loss_oligomers(options)
    except ValueError as exc:
        fail(f"{path}.{field}", str(exc))
    else:
        if targets and oligos and set(targets) - oligos:
            fail(f"{path}.{field}", f"unknown stage oligomers {sorted(set(targets) - oligos)}")
    # These consumers use segment aliases, not complex-chain selectors.
    if options.get("_type") not in {"hotspot_dsasa", "hotspot_dsasa_fraction", "hotspot_contact_support"}:
        return
    expression = options.get("select_expression")
    if not isinstance(expression, str) or _unresolved(expression):
        return
    for piece in expression.split(";"):
        alias, _, indices = piece.strip().partition(":")
        if not alias:
            continue
        if segments is not None and alias not in segments.by_alias and not segments.pending_kinds:
            fail(path + ".select_expression", f"unknown segment alias {alias!r}")
            continue
        maximum = segments.by_alias.get(alias, (None, None))[1] if segments else None
        indices, _, weight = indices.partition("@")
        if weight:
            try:
                if not math.isfinite(float(weight)):
                    raise ValueError()
            except ValueError:
                fail(path + ".select_expression", "expected a finite selector weight")
        if indices in {"", "all"}:
            continue
        for item in indices.split(","):
            match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
            if not match:
                fail(path + ".select_expression", f"invalid residue range {item!r}")
                continue
            lo, hi = int(match[1]), int(match[2] or match[1])
            if lo < 1 or hi < lo or maximum is not None and hi > maximum:
                fail(path + ".select_expression", f"residue range {item!r} outside segment {alias!r}")
