"""Validate compact Designer placements at the native mutator boundary.

The manifest is a reference to immutable placement records, not a collection
of PDB files. Sidechains are materialized only by the existing preview owner.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from Bio.SeqUtils import seq1

from astrolabe.mutators.vdm_geometry import RADII


def read_placement_manifest(path, *, features, groups, log, topology,
                            multi_site, keep_identity=False):
    """Yield the same validated placement rows as the legacy PDB reader."""
    parent_digest = hashlib.sha256(features["structure"].read_bytes()).hexdigest()
    seen = set()
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            where = f"{path}:{line_number}"
            if row.get("schema_version") != 1:
                raise ValueError(f"Unsupported Designer placement schema at {where}")
            identifier = row.get("placement_id")
            if (not isinstance(identifier, str) or len(identifier) != 64
                    or any(c not in "0123456789abcdef" for c in identifier)):
                raise ValueError(f"Invalid Designer placement ID at {where}")
            if identifier in seen:
                raise ValueError(f"Duplicate Designer placement ID at {where}")
            seen.add(identifier)
            if row.get("parent_sha256") != parent_digest:
                raise ValueError(f"Designer placement has a different parent at {where}")
            number = row.get("resnum")
            if type(number) is not int or row.get("chain") != features["receptor_chain"]:
                raise ValueError(f"Designer placement has invalid target identity at {where}")
            # This is a consumer-side fence in addition to native query masking.
            if number not in features["positions"]:
                raise ValueError(f"Designer placement escapes the resolved mutable mask at {where}")
            pos = features["positions"][number]
            original = features["sequence"][pos]
            if seq1(row.get("original_resname", "")) != original:
                raise ValueError(f"Designer placement target differs from parent at {where}")
            aa = seq1(row.get("resname", ""))
            if aa not in "ACDEFGHIKLMNPQRSTVWY":
                raise ValueError(f"Designer placement has unsupported residue identity at {where}")
            cg_id = row.get("cg_id")
            if (not isinstance(cg_id, list) or len(cg_id) != 2
                    or any(type(v) is not int or v < 0 for v in cg_id)):
                raise ValueError(f"Designer placement has invalid chemical-group identity at {where}")
            key = "_".join(map(str, cg_id))
            group = groups.get(key)
            if group is None or row.get("cg_name") != group["cg"]:
                raise ValueError(f"Designer placement chemical-group map differs at {where}")
            values = [row.get(k) for k in ("ligand_rmsd", "C_score", "template_c_score")]
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
                raise ValueError(f"Designer placement has a nonfinite score at {where}")
            rmsd, raw_score, score = values
            if rmsd < 0 or not math.isclose(score, round(raw_score, 2), abs_tol=1e-10):
                raise ValueError(f"Designer placement score convention differs at {where}")
            names, elements = row.get("atom_names"), row.get("elements")
            expected = topology(aa)
            if (not isinstance(names, list) or not isinstance(elements, list)
                    or len(names) != len(set(names)) or len(names) != len(elements)
                    or dict(zip(names, elements)) != expected):
                raise ValueError(f"Designer placement has incomplete sidechain topology at {where}")
            coords = np.asarray(row.get("coords"), dtype=float)
            if not names and coords.shape == (0,):
                coords = coords.reshape(0, 3)
            if coords.shape != (len(names), 3) or not np.isfinite(coords).all():
                raise ValueError(f"Designer placement has invalid atom coordinates at {where}")
            if ((aa in features["excluded_aas"] and not multi_site)
                    or (aa == original and not keep_identity)):
                continue
            placement = {
                "position": pos, "residue_number": number, "from": original, "to": aa,
                "cg": group["cg"], "ligand_atoms": group["lgd_sel"], "cg_map_key": key,
                "ligand_rmsd": rmsd, "template_c_score": score, "raw_c_score": raw_score,
                "template": row.get("rotamer"), "placement_id": identifier,
                "placement_path": f"{path}#{identifier}", "source_manifest": str(path),
                "source": row.get("source"), "designer_log": str(log),
            }
            label = "_".join(str(row["rotamer"][field]) for field in ("CG", "rota", "probe_name"))
            placement["sampling_key"] = (
                f"chain_{row['chain']}/res_{number}_{row['original_resname']}/"
                f"Lig-0_key_{cg_id[0]}-{cg_id[1]}_rmsd_{round(rmsd, 2)}_{score}__{label}.pdb"
            )
            if multi_site:
                yield placement, tuple(names), coords, np.asarray([RADII[e] for e in elements])
            else:
                yield placement
