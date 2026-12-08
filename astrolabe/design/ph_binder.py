"""Compose the pH binder preset into the ordinary Astrolabe run configuration."""

from pathlib import Path
import math
import re

from omegaconf import OmegaConf, open_dict
import yaml

from astrolabe.structure_processors.ph_protocol import PROPKA_PYTHON_REFERENCE, PhEndpoints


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
    return raw


def _placement(raw, binder, endpoints):
    options = ("mode", "anchor", "anchor_type", "repack_anchor", "library_path", "pair_types", "partner_types",
               "position_selector", "pair_count", "scan_workers", "inventory_limit", "sample_count")
    raw = _fields(raw, "placement", optional=options)
    mode = raw.get("mode", "interface")
    if mode == "target":
        mode = "interface"  # Saved protocols use this name.
    if mode not in ("core", "interface"):
        raise ValueError("placement.mode must be core, interface, or ligand; nucleic-acid anchors are not supported")
    from astrolabe.mutators.vdm_geometry import normalize_pair_types

    if "pair_types" in raw and "partner_types" in raw:
        raise ValueError("Use placement.pair_types instead of the legacy placement.partner_types")
    if "pair_types" in raw:
        pair_types = raw["pair_types"]
    elif "partner_types" in raw:
        legacy = raw["partner_types"]
        if (not isinstance(legacy, list) or not legacy
                or any(aa not in ("H", "K", "R", "D", "E") for aa in legacy)
                or len(set(legacy)) != len(legacy)):
            raise ValueError("Legacy partner_types must contain H, K, R, D or E")
        pair_types = None
    elif mode == "core" or (endpoints is not None and endpoints.direction == "acid-off"):
        pair_types = ["H-H", "H-K", "H-R"]
    elif endpoints is not None:
        pair_types = ["D-H", "E-H"]
    else:
        pair_types = "all"
    pair_selection = ({"partner_types": raw["partner_types"]} if "partner_types" in raw
                      else {"pair_types": normalize_pair_types(pair_types)})
    result = {"_type": "vdm_pair", "binder_chain": binder, **pair_selection,
              "pair_count": raw.get("pair_count", 1),
              "parameters": {"scan_workers": raw.get("scan_workers", 1)}}
    if "library_path" in raw:
        result["library_path"] = raw["library_path"]
    if mode == "core":
        if {"anchor", "anchor_type", "repack_anchor"} & raw.keys():
            raise ValueError("core placement does not take a target anchor")
        result["position_selector"] = raw.get(
            "position_selector", "not surface() and not interface(interface_distance=4.5)")
    else:
        anchor = raw.get("anchor")
        if not isinstance(anchor, str) or not re.fullmatch(r"[A-Z](?::[1-9][0-9]*)?|binding_site", anchor):
            raise ValueError("interface placement requires a protein anchor: chain, chain:position or binding_site; "
                             "use placement.mode: ligand for a CCD ligand")
        if anchor.split(":", 1)[0] == binder:
            raise ValueError("target placement anchor cannot be on the binder chain")
        result["anchor"] = anchor
        # Existing saved protocols may opt into this old identity filter.
        # Without it, the observed target identity and the pair allowlist
        # determine valid orientations (including His on the fixed chain).
        if "anchor_type" in raw:
            result["anchor_residue"] = raw["anchor_type"]
        if "repack_anchor" in raw:
            if type(raw["repack_anchor"]) is not bool:
                raise ValueError("placement.repack_anchor must be true or false")
            result["repack_anchor"] = raw["repack_anchor"]
        if "position_selector" in raw:
            result["position_selector"] = raw["position_selector"]
    for name, value in (("pair_count", result["pair_count"]), ("scan_workers", result["parameters"]["scan_workers"])):
        if type(value) is not int or value < 1:
            raise ValueError(f"placement.{name} must be a positive integer")
    if result["parameters"]["scan_workers"] > 32:
        raise ValueError("placement.scan_workers must be at most 32")
    if "inventory_limit" in raw:
        limit = raw["inventory_limit"]
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("placement.inventory_limit must be an integer in [1, 256]")
        if result["pair_count"] != 1:
            raise ValueError("placement.inventory_limit requires pair_count: 1")
        result["parameters"]["inventory_limit"] = limit
    if "sample_count" in raw:
        if ("inventory_limit" in raw or result["pair_count"] != 1
                or type(raw["sample_count"]) is not int or not 1 <= raw["sample_count"] <= 256):
            raise ValueError("placement.sample_count must be in [1, 256] and requires pair_count: 1 without inventory_limit")
        result["parameters"]["sample_bank"] = True
    if mode == "interface" and ":" in result["anchor"] and result["pair_count"] != 1:
        raise ValueError("a single target residue can anchor only one disjoint pair")
    return result


def _ligand_placement(raw, binder):
    assets = ("python_bin", "repo_path", "database_path", "cg_atommap")
    raw = _fields(raw, "placement", required=("mode", "anchor", *assets),
                  optional=("position_selector", "scan_workers", "sample_count"))
    if not _chain(raw["anchor"]) or raw["anchor"] == binder:
        raise ValueError("ligand placement requires a fixed CCD anchor chain distinct from binder_chain")
    workers = raw.get("scan_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("placement.scan_workers must be an integer in [1, 32]")
    return dict(_type="vdm_ligand", binder_chain=binder, ligand_chain=raw["anchor"],
                multi_site=True, position_selector=raw.get("position_selector"), scan_workers=workers,
                **{name: raw[name] for name in assets})


def _proton(raw, binder, endpoints, *, placed):
    raw = _fields(raw, "proton", optional=("centers", "center_residues", "position_selector",
                                          "placement_centers", "device", "criteria"))
    default_residues = ["H"] if not placed or endpoints.direction == "acid-off" else ["H", "D", "E"]
    if "centers" in raw:
        if {"center_residues", "placement_centers"} & raw.keys():
            raise ValueError("proton.centers cannot be combined with legacy center_residues or placement_centers")
        centers = _fields(raw["centers"], "proton.centers", required=("source",),
                          optional=("residues", "composition", "selector"))
        source = centers["source"]
        if source not in ("native", "placement", "selector"):
            raise ValueError("proton.centers.source must be native, placement or selector")
        if ("selector" in centers) != (source == "selector"):
            raise ValueError("proton.centers.selector is required only for source: selector")
        if "composition" in centers and (source != "native" or "residues" in centers):
            raise ValueError("proton.centers.composition applies only to native placement and replaces residues")
        if "composition" in centers:
            composition = centers["composition"]
            if not isinstance(composition, list) or not composition or not all(isinstance(aa, str) for aa in composition):
                raise ValueError("proton.centers.composition must be a nonempty list")
            residues = list(dict.fromkeys(composition))
        else:
            default = ["H", "D", "E"] if source in ("placement", "selector") else ["H"]
            composition = residues = centers.get("residues", default)
    else:
        use_placed = raw.get("placement_centers", placed)
        if not isinstance(use_placed, bool):
            raise ValueError("legacy proton.placement_centers must be boolean")
        source = "placement" if use_placed else "native"
        composition = residues = raw.get("center_residues", default_residues)
        centers = {}
    if source == "placement" and not placed:
        raise ValueError("proton.centers.source: placement requires a placement producer")
    target, contrast = endpoints.proton_tokens(residues)
    criteria = _fields(raw.get("criteria", {}), "proton.criteria", optional=(
        "combined_lambda", "temperature", "block_size", "infill_scope", "neighbour_k",
        "placement_by", "placement_region", "samples_per_site",
    ))
    for field in ("combined_lambda", "temperature"):
        if field not in criteria:
            continue
        value = criteria[field]
        if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                or (field == "combined_lambda" and value > 1)):
            raise ValueError(f"proton.criteria.{field} has an invalid value")
    for field in ("block_size", "neighbour_k", "samples_per_site"):
        if field not in criteria:
            continue
        value = criteria[field]
        if type(value) is not int or value < (0 if field == "neighbour_k" else 1):
            raise ValueError(f"proton.criteria.{field} has an invalid integer count")
    if criteria.get("infill_scope", "neighbourhood") not in ("neighbourhood", "chain"):
        raise ValueError("proton.criteria.infill_scope must be neighbourhood or chain")
    if criteria.get("placement_by", "scan_potts") not in ("scan_potts", "scan_mpnn", "random"):
        raise ValueError("proton.criteria.placement_by must be scan_potts, scan_mpnn or random")
    if "placement_region" in criteria:
        region = criteria["placement_region"]
        if not isinstance(region, list) or not region or any(
            item not in ("core", "surface", "interface", "all") for item in region
        ):
            raise ValueError("proton.criteria.placement_region must be a nonempty list of core/surface/interface/all")
    if source != "native" and {"placement_by", "placement_region"} & criteria.keys():
        raise ValueError("placement_by and placement_region apply to native centre placement")
    # The native global readout is always low-minus-high pH and does not
    # follow the centre target/contrast direction. Keep it report-only here.
    result = {"_type": "proton_pottsmpnn", "binder_chain": binder, "require_joint_two_state": True,
              "criteria": {**criteria, "dep_map": contrast, "selective": True, "global_weight": 0.0}}
    if placed:
        result["preserve_placed_residues"] = True
    if source == "placement":
        result["placement_center_tokens"] = target
    elif source == "selector":
        from astrolabe.selectors.spec import resolve_selector_spec

        spec = resolve_selector_spec(centers["selector"], default_identity="complex")
        if spec.identity != "complex" or spec.source is not None:
            raise ValueError("Proton centre Selector binds physical sites on the current structure (identity: complex)")
        result.update(center_selector=spec.expression, selector_center_tokens=target)
    else:
        result["criteria"]["center_types"] = [target[aa] for aa in composition]
    for key in ("position_selector", "device"):
        if key in raw:
            result[key] = raw[key]
    return result


def _scoring(raw, binder, endpoints, assemblies):
    if isinstance(raw, dict):
        migrations = []
        if "wyman_python" in raw:
            migrations.append("Move scoring.wyman_python to subprocess_envs.propka.python_bin or GH_PROPKA_PYTHON")
        if "rosetta_seed" in raw:
            migrations.append("Remove scoring.rosetta_seed; endpoint packing uses the task seed (or --seed)")
        if migrations:
            raise ValueError("; ".join(migrations))
    raw = _fields(raw, "scoring", required=("target_chains",),
                  optional=("local_residues", "center_selector", "proton_scope", "proton_residue_types"))
    if ("local_residues" in raw) == ("center_selector" in raw):
        raise ValueError("scoring requires exactly one of local_residues and center_selector")
    target = raw["target_chains"]
    if not isinstance(target, list) or not target or any(not _chain(chain) or chain == binder for chain in target) or len(set(target)) != len(target):
        raise ValueError("scoring.target_chains must be unique, physical A-Z chains distinct from the binder")
    local = raw.get("local_residues")
    if "local_residues" in raw and (not isinstance(local, list) or not local or any(
        not isinstance(site, str) or not re.fullmatch(r"[A-Z]:-?\d+[A-Za-z]?", site)
        or site.split(":", 1)[0] not in {binder, *target} for site in local
    ) or len(set(local)) != len(local)):
        raise ValueError("scoring.local_residues must contain unique chain:PDB-number keys on the declared partners")
    if "center_selector" in raw:
        from astrolabe.selectors.spec import resolve_selector_spec

        spec = resolve_selector_spec(raw["center_selector"], default_identity="complex")
        if spec.identity != "complex" or spec.source is not None:
            raise ValueError("scoring.center_selector requires physical sites on the current structure")
        region = {"selector": {"identity": "complex", "expression": spec.expression}}
    else:
        region = {"local_residues": local}
    runtime = {
        name: "${mutator.ProtonPottsMPNN." + name + "}"
        for name in ("python_bin", "repo_path", "checkpoint_path", "hbplus_bin")
    }
    common = dict(binder_chains=[binder], target_chains=target, oligomer_specific=assemblies, **region)
    rosetta, proton, wyman = _SCORE_ALIASES
    proton_scope = raw.get("proton_scope", "binding")
    residue_types = raw.get("proton_residue_types", ["H"])
    endpoints.proton_tokens(residue_types)
    if proton_scope == "binding":
        proton_term = dict(common, _type="ph_binding_endpoint", metric="proton", proton_config=runtime,
                           residue_types=residue_types)
    elif proton_scope == "sequence":
        proton_term = dict(_type="proton_state_gap", chains=[binder, *target],
                           proton_config=runtime, residue_types=residue_types, oligomer_specific=assemblies, **region)
    else:
        raise ValueError("scoring.proton_scope must be binding or sequence")
    return {
        rosetta: dict(common, _type="ph_binding_endpoint", metric="fa_elec", seed="${seed}"),
        proton: proton_term,
        wyman: dict(common, _type="ph_binding_endpoint", metric="wyman", ph_window=list(endpoints.ph_window),
                    wyman_python=PROPKA_PYTHON_REFERENCE),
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
    if (isinstance(placement, dict) and "inventory_limit" in placement
            and (proton is not False or not proposal_only)):
        raise ValueError("placement.inventory_limit requires proton: false and --proposal-only")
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
    weights = protocol.get("mutator_weights")
    if "mutator_weights" in protocol and (not isinstance(weights, list) or len(weights) != len(terms) or any(
        type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0 for weight in weights
    )):
        raise ValueError("mutator_weights must supply one positive weight per enabled step, in placement → Proton order")
    configured_batch = cfg.get("mutator", {}).get("proposal_batch")
    if configured_batch is not None:
        if (not OmegaConf.is_dict(configured_batch) or not configured_batch
                or set(configured_batch) - {"count", "dispatch_count"}):
            raise ValueError("the pH binder preset accepts count and dispatch_count in mutator.proposal_batch")
        if "count" in configured_batch and placement is not None and "sample_count" in placement:
            raise ValueError("choose either mutator.proposal_batch.count or placement.sample_count")
    if cfg.get("search") is not None or cfg.get("recovery") is not None:
        raise ValueError("the pH binder preset uses ordinary Trial; search and durable recovery are not supported")
    existing = cfg.mutator.get("mutator_terms") or {}
    if set(existing) & terms.keys():
        raise ValueError("the pH binder preset's mutator aliases are already defined")
    count = placement.get("sample_count", 1) if placement is not None else 1
    batch = {"mode": "stack", "count": count}
    if configured_batch is not None:
        batch.update(configured_batch)
    if len(terms) == 2:
        batch["structure_refs"] = {_PROTON_ALIAS: f".{_PLACEMENT_ALIAS}.structure"}
        if weights is None:
            batch["selection"] = "remaining"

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
