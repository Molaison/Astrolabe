"""Compose the pH binder preset into the ordinary Astrolabe run configuration."""

from pathlib import Path
import math
import re

from omegaconf import OmegaConf, open_dict
import yaml

from astrolabe.ph_protocol import PhEndpoints


_PLACEMENT_ALIAS = "ph_placement"
_PROTON_ALIAS = "ph_redesign"
_SCORE_ALIASES = ("ph_rosetta_elec", "ph_proton_gap", "ph_wyman")


def _fields(value, path, *, required=(), optional=()):
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{path}: expected a mapping with string keys")
    missing = set(required) - value.keys()
    unknown = value.keys() - {*required, *optional}
    if missing or unknown:
        raise ValueError(f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return value


def _chain(value):
    return isinstance(value, str) and re.fullmatch("[A-Z]", value) is not None


def _relative_file(value, directory, label, *, executable=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: expected a file path")
    path = directory / Path(value).expanduser()
    return str(path.absolute() if executable else path.resolve())


def load_protocol(path):
    path = Path(path).expanduser().resolve(strict=True)
    raw = _fields(yaml.safe_load(path.read_text()), "pH binder protocol",
                  required=("stage", "binder_chain"),
                  optional=("ph_window", "direction", "placement", "proton", "scoring", "mutator_weights"))
    placement = raw.get("placement")
    if isinstance(placement, dict):
        for key in ("library_path", "python_bin", "repo_path", "database_path", "cg_atommap"):
            if key in placement:
                placement[key] = _relative_file(placement[key], path.parent, f"placement.{key}",
                                                executable=key == "python_bin")
    scoring = raw.get("scoring")
    if isinstance(scoring, dict) and "wyman_python" in scoring:
        scoring["wyman_python"] = _relative_file(scoring["wyman_python"], path.parent, "scoring.wyman_python",
                                                  executable=True)
    return raw


def _placement(raw, binder, endpoints):
    options = ("mode", "anchor", "anchor_type", "library_path", "partner_types",
               "position_selector", "pair_count", "scan_workers")
    raw = _fields(raw, "placement", optional=options)
    mode = raw.get("mode", "target")
    if mode not in ("core", "target"):
        raise ValueError("placement.mode must be core, target, or ligand; nucleic-acid anchors are not supported")
    partner_types = raw.get("partner_types")
    if partner_types is None:
        if mode == "core" or (endpoints is not None and endpoints.direction == "acid-off"):
            partner_types = ["H", "K", "R"]
        else:
            partner_types = ["D", "E"] if endpoints is not None else ["H", "K", "R", "D", "E"]
    if not isinstance(partner_types, list) or not partner_types or any(
        not isinstance(aa, str) or aa not in {"H", "K", "R", "D", "E"} for aa in partner_types
    ) or len(set(partner_types)) != len(partner_types):
        raise ValueError("placement.partner_types must be a unique, nonempty list of H, K, R, D or E")
    if mode == "core" and not set(partner_types) <= {"H", "K", "R"}:
        raise ValueError("core placement uses His-H/K/R pairs")
    result = {"_type": "vdm_pair", "binder_chain": binder, "partner_types": partner_types,
              "pair_count": raw.get("pair_count", 1),
              "parameters": {"scan_workers": raw.get("scan_workers", 1)}}
    if "library_path" in raw:
        result["library_path"] = raw["library_path"]
    if mode == "core":
        if "anchor" in raw or "anchor_type" in raw:
            raise ValueError("core placement does not take a target anchor")
        result["position_selector"] = raw.get(
            "position_selector", "not surface() and not interface(interface_distance=4.5)")
    else:
        anchor = raw.get("anchor")
        if not isinstance(anchor, str) or not re.fullmatch(r"[A-Z](?::[1-9][0-9]*)?|binding_site", anchor):
            raise ValueError("target placement requires a protein anchor: chain, chain:position or binding_site; "
                             "use placement.mode: ligand for a CCD ligand")
        if anchor.split(":", 1)[0] == binder:
            raise ValueError("target placement anchor cannot be on the binder chain")
        result["anchor"] = anchor
        if "anchor_type" in raw:
            result["anchor_residue"] = raw["anchor_type"]
        if "position_selector" in raw:
            result["position_selector"] = raw["position_selector"]
    for name, value in (("pair_count", result["pair_count"]), ("scan_workers", result["parameters"]["scan_workers"])):
        if type(value) is not int or value < 1:
            raise ValueError(f"placement.{name} must be a positive integer")
    if result["parameters"]["scan_workers"] > 32:
        raise ValueError("placement.scan_workers must be at most 32")
    if mode == "target" and ":" in result["anchor"] and result["pair_count"] != 1:
        raise ValueError("a single target residue can anchor only one disjoint pair")
    return result


def _ligand_placement(raw, binder):
    assets = ("python_bin", "repo_path", "database_path", "cg_atommap")
    raw = _fields(raw, "placement", required=("mode", "anchor", *assets),
                  optional=("position_selector", "scan_workers"))
    if not _chain(raw["anchor"]) or raw["anchor"] == binder:
        raise ValueError("ligand placement requires a fixed CCD anchor chain distinct from binder_chain")
    workers = raw.get("scan_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("placement.scan_workers must be an integer in [1, 32]")
    return dict(_type="vdm_ligand", binder_chain=binder, ligand_chain=raw["anchor"],
                multi_site=True, position_selector=raw.get("position_selector"), scan_workers=workers,
                **{name: raw[name] for name in assets})


def _proton(raw, binder, endpoints, *, placed):
    raw = _fields(raw, "proton", optional=("center_residues", "position_selector", "placement_centers", "device"))
    default_residues = ["H"] if not placed or endpoints.direction == "acid-off" else ["H", "D", "E"]
    target, contrast = endpoints.proton_tokens(raw.get("center_residues", default_residues))
    use_placed = raw.get("placement_centers", placed)
    if not isinstance(use_placed, bool) or (use_placed and not placed):
        raise ValueError("proton.placement_centers requires a placement producer")
    result = {"_type": "proton_pottsmpnn", "binder_chain": binder,
              "criteria": {"dep_map": contrast, "selective": True}}
    if placed:
        result["preserve_placed_residues"] = True
    if use_placed:
        result["placement_center_tokens"] = target
    else:
        # Upstream interprets this as the exact composition of one placement.
        result["criteria"]["center_types"] = list(target.values())
    for key in ("position_selector", "device"):
        if key in raw:
            result[key] = raw[key]
    return result


def _scoring(raw, binder, endpoints, assemblies):
    raw = _fields(raw, "scoring", required=("target_chains", "local_residues", "wyman_python"),
                  optional=("rosetta_seed", "proton_scope", "proton_residue_types"))
    target = raw["target_chains"]
    if not isinstance(target, list) or not target or any(not _chain(chain) or chain == binder for chain in target) or len(set(target)) != len(target):
        raise ValueError("scoring.target_chains must be unique, physical A-Z chains distinct from the binder")
    local = raw["local_residues"]
    if not isinstance(local, list) or not local or any(
        not isinstance(site, str) or not re.fullmatch(r"[A-Z]:-?\d+[A-Za-z]?", site)
        or site.split(":", 1)[0] not in {binder, *target} for site in local
    ) or len(set(local)) != len(local):
        raise ValueError("scoring.local_residues must contain unique chain:PDB-number keys on the declared partners")
    seed = raw.get("rosetta_seed", 0)
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("scoring.rosetta_seed must be an integer in [0, 2**31)")
    runtime = {
        name: "${mutator.ProtonPottsMPNN." + name + "}"
        for name in ("python_bin", "repo_path", "checkpoint_path", "hbplus_bin")
    }
    common = dict(binder_chains=[binder], target_chains=target, local_residues=local,
                  oligomer_specific=assemblies)
    rosetta, proton, wyman = _SCORE_ALIASES
    proton_scope = raw.get("proton_scope", "binding")
    residue_types = raw.get("proton_residue_types", ["H"])
    endpoints.proton_tokens(residue_types)
    if proton_scope == "binding":
        proton_term = dict(common, _type="ph_binding_endpoint", metric="proton", proton_config=runtime,
                           residue_types=residue_types)
    elif proton_scope == "sequence":
        proton_term = dict(_type="proton_state_gap", chains=[binder, *target], local_residues=local,
                           proton_config=runtime, residue_types=residue_types, oligomer_specific=assemblies)
    else:
        raise ValueError("scoring.proton_scope must be binding or sequence")
    return {
        rosetta: dict(common, _type="ph_binding_endpoint", metric="fa_elec", seed=seed),
        proton: proton_term,
        wyman: dict(common, _type="ph_binding_endpoint", metric="wyman", ph_window=list(endpoints.ph_window),
                    wyman_python=raw["wyman_python"]),
    }


def apply_protocol(cfg, protocol, *, proposal_only=False):
    phase_fields = {"ph_window", "direction"} & protocol.keys()
    if phase_fields and len(phase_fields) != 2:
        raise ValueError("ph_window and direction must be supplied together")
    endpoints = PhEndpoints.parse(protocol["ph_window"], protocol["direction"]) if phase_fields else None
    binder = protocol["binder_chain"]
    if not _chain(binder):
        raise ValueError("binder_chain must be a physical A-Z chain")
    stage_name = protocol["stage"]
    stages = cfg.get("stages") or {}
    if not isinstance(stage_name, str) or stage_name not in stages:
        raise ValueError("stage must name an existing run stage")
    if proposal_only and stage_name != "default":
        raise ValueError("--proposal-only operates on the default stage; choose stage: default")
    stage = stages[stage_name]
    default_stage = stages.get("default") or {}
    assemblies = stage.get("oligo") or default_stage.get("oligo")
    if isinstance(assemblies, str):
        assemblies = [assemblies]
    if not assemblies or len(assemblies) != 1:
        raise ValueError("the pH binder preset requires one assembly in the selected stage")

    placement = protocol.get("placement")
    proton = protocol.get("proton", {})
    scoring = protocol.get("scoring")
    ligand_placement = isinstance(placement, dict) and placement.get("mode") == "ligand"
    if ligand_placement and (proton is not False or scoring is not None):
        raise ValueError("ligand placement requires proton: false and no protein pH scoring; "
                         "do not drop the ligand from the evaluation context")
    if endpoints is None and (proton is not False or scoring is not None):
        raise ValueError("Proton redesign and pH scoring require ph_window and direction")
    terms = {}
    if placement is not None:
        terms[_PLACEMENT_ALIAS] = (_ligand_placement(placement, binder) if ligand_placement
                                   else _placement(placement, binder, endpoints))
    if proton is not False:
        terms[_PROTON_ALIAS] = _proton(proton, binder, endpoints, placed=placement is not None)
    if not terms:
        raise ValueError("enable at least one of placement or proton")
    weights = protocol.get("mutator_weights", [1.0] * len(terms))
    if not isinstance(weights, list) or len(weights) != len(terms) or any(
        type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0 for weight in weights
    ):
        raise ValueError("mutator_weights must supply one positive weight per enabled step, in placement → Proton order")
    if cfg.get("mutator", {}).get("proposal_batch") is not None:
        raise ValueError("the pH binder preset owns mutator.proposal_batch; do not configure it twice")
    if cfg.get("search") is not None or cfg.get("recovery") is not None:
        raise ValueError("the pH binder preset uses ordinary Trial; search and durable recovery are not supported")
    existing = cfg.mutator.get("mutator_terms") or {}
    if set(existing) & terms.keys():
        raise ValueError("the pH binder preset's mutator aliases are already defined")
    batch = {"mode": "stack", "count": 1}
    if len(terms) == 2:
        batch["structure_refs"] = {_PROTON_ALIAS: f".{_PLACEMENT_ALIAS}.structure"}

    scores = _scoring(scoring, binder, endpoints, list(assemblies)) if scoring is not None else {}
    if set(scores) & set(cfg.loss.get("loss_terms") or {}):
        raise ValueError("the pH binder preset's score aliases are already defined")
    expressions = {f"{name}_preference": f"{endpoints.preference_sign} * {name}" for name in scores}
    if set(expressions) & set(cfg.loss.get("expression_terms") or {}):
        raise ValueError("the pH binder preset's preference aliases are already defined")
    # Proposal-only does not need to initialize score runtimes for a candidate it never evaluates.
    with open_dict(cfg):
        if endpoints is not None:
            OmegaConf.update(cfg, "ph_protocol", {
                "ph_window": list(endpoints.ph_window), "direction": endpoints.direction,
            }, force_add=True)
        OmegaConf.update(cfg, "mutator.mutator_terms", terms, merge=True, force_add=True)
        OmegaConf.update(cfg, "mutator.proposal_batch", batch, force_add=True)
        with open_dict(stage):
            stage.mutators = list(terms)
            stage.mutator_weights = weights
            active = stage.get("active_loss_terms")
            if active is None:
                active = default_stage.get("active_loss_terms")
            if scores and not proposal_only and active is not None:
                stage.active_loss_terms = list(dict.fromkeys([*active, *scores]))
        if scores and not proposal_only:
            OmegaConf.update(cfg, "loss.loss_terms", scores, merge=True, force_add=True)
            OmegaConf.update(cfg, "loss.expression_terms", expressions, merge=True, force_add=True)
