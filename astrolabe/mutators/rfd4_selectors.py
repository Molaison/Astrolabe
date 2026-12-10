"""Bind RFD4 condition selectors to physical occurrences in one accepted parent."""
from collections.abc import Mapping, Sequence
from math import isfinite

from astrolabe.selectors.selection import AtomName, SelectionContext
from astrolabe.selectors.spec import resolve_selector_spec
from astrolabe.selectors.utils import select
from .rfd4_types import AtomRef, NativeCondition, ResidueRef


def validate_selectors(backbone, sidechain, conditions, movable_ligand=None, mode=None, ligand_conformer=None):
    if ligand_conformer is not None and (ligand_conformer != "ccd" or movable_ligand is None):
        raise ValueError("ligand_conformer requires ccd and a movable_ligand_selector")
    if movable_ligand is not None and mode != "inverse_folding":
        raise ValueError("movable_ligand_selector requires generation.mode=inverse_folding")
    selectors = [s for s in (backbone, sidechain, movable_ligand) if s is not None]
    if not isinstance(conditions, Sequence) or isinstance(conditions, (str, bytes)):
        raise ValueError("RFD4 conditions must be a list of name, selector and value mappings")
    for rule in conditions:
        required = {"name", "selector", "value"}
        if not isinstance(rule, Mapping) or not required <= rule.keys() or set(rule) - required - {"atoms"}:
            raise ValueError("RFD4 condition requires name, selector, value and optionally atoms")
        if not isinstance(rule["name"], str) or not rule["name"].startswith("C_"):
            raise ValueError("Use the native RFD4 C_ condition name")
        value = rule["value"]
        if type(value) not in (str, bool, int, float) or isinstance(value, float) and not isfinite(value):
            raise ValueError("RFD4 condition value must be a finite scalar")
        if "atoms" in rule:
            atoms = rule["atoms"]
            if (not isinstance(atoms, Sequence) or isinstance(atoms, str) or not atoms
                    or any(not isinstance(a, str) or not a.strip() for a in atoms)):
                raise ValueError("RFD4 condition atoms must be a nonempty list of protein atom names")
        selectors.append(rule["selector"])
    for selector in selectors:
        spec = resolve_selector_spec(selector, default_identity="chain")
        if spec.source not in (None, "evaluation"):
            raise ValueError("RFD4 conditions must select from the accepted mutator input")


def resolve_conditions(assembly, scores, protomers, backbone, sidechain, rules, movable_ligand=None):
    if backbone is None and sidechain is None and not rules and movable_ligand is None:
        return (), (), (), ()
    accepted = SelectionContext.from_evaluation(scores, protomers, include_unobserved=True)
    context = SelectionContext(tuple(c for c in accepted.chains if c.complex == assembly),
                               {assembly: accepted.structures[assembly]}, evaluation_result=scores,
                               protomers=protomers, runtime_context=accepted.runtime_context)

    def sites(selector, *, atoms):
        identity = None if isinstance(selector, Mapping) else "chain"
        selected = select(selector, context, identity=identity, ligand_atoms=atoms)
        return (s for s in selected.sites if s.complex == assembly)

    def residues(selector):
        if selector is None:
            return ()
        return tuple(sorted(ResidueRef(s.chain, s.position) for s in sites(selector, atoms=False)))

    conditions = []
    for rule in rules:
        whole, named = set(), set()
        for site in sites(rule["selector"], atoms=True):
            if isinstance(site.position, AtomName):
                if "atoms" in rule:
                    raise ValueError("Use ligand_atoms(names=...) to address ligand atoms directly")
                named.add(AtomRef(site.chain, 1, site.position.name))
            elif "atoms" in rule:
                named.update(AtomRef(site.chain, site.position, a) for a in rule["atoms"])
            else:
                whole.add(ResidueRef(site.chain, site.position))
        conditions.append(NativeCondition(rule["name"], rule["value"], tuple(sorted(whole)), tuple(sorted(named))))
    mobile = set()
    if movable_ligand is not None:
        for site in sites(movable_ligand, atoms=True):
            if not isinstance(site.position, AtomName):
                raise ValueError("movable_ligand_selector must select ligand atoms")
            mobile.add(AtomRef(site.chain, 1, site.position.name))
    return residues(backbone), residues(sidechain), tuple(conditions), tuple(sorted(mobile))
