"""Derive the vdM observer from the current Astrolabe task and native runtime.

The generated files are internal, immutable chemistry inputs. Chain membership
and covalent endpoints are projected from the same typed owners used by the
mutator. Mutable sequences remain the responsibility of the joint structure.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import astrolabe
import vdm_design
from astrolabe.core.protomer_config_parser import ProtomerTypes
from vdm_design.interaction_client import configuration


def _freeze(path, contents):
    path = Path(path)
    data = contents.encode() if isinstance(contents, str) else contents
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Native vdM task chemistry changed within the run: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return str(path.resolve())


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


class NativeValidationAdapter:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.route = None
        # This command is stable before prepare/restore; request-time inputs are
        # materialized from the active task before the first native observation.
        self.settings = configuration({
            "command": [sys.executable, "-m", "vdm_design.native_worker", "--config",
                        str(self.directory / "native-config.json"), "--work-dir",
                        str(self.directory / "native-work")],
            "env": {"PYTHONPATH": os.pathsep.join([
                str(Path(astrolabe.__file__).resolve().parent.parent),
                str(Path(vdm_design.__file__).resolve().parent.parent),
                os.environ.get("PYTHONPATH", ""),
            ])},
            "config": {}, "timeout_seconds": 120.0,
        })

    def prepare(self, context, chains, bonds, source, assembly, ligand_chain):
        protomers = context.design_state.protomers
        proteins = [c for c, p in chains.items() if protomers[p].type == ProtomerTypes.PROTEIN]
        chemicals = [c for c, p in chains.items() if protomers[p].type == ProtomerTypes.CCD]
        ccds = {c: str(protomers[chains[c]].sequence).lstrip("+") for c in chemicals}
        mapped = [{"atom1": {"chain_id": a[0], "resseq": a[1] + 1, "atom_name": a[2]},
                   "atom2": {"chain_id": b[0], "resseq": b[1] + 1, "atom_name": b[2]}}
                  for a, b in bonds]
        # interface_audit consumes only seqs.keys() and covalent_bonds here.
        # Null values express membership without binding a mutable sequence to
        # the native protocol identity across accepted trajectory steps.
        projection = {"schema": "astrolabe.vdm_task_chemistry.v1",
                      "seqs": dict.fromkeys(chains), "physical_chain_protomers": chains,
                      "ccd_ids": ccds, "covalent_bonds": mapped}
        custom_ccd = context.nonstandard_residues.custom_ccd
        route = _json({"task": projection, "ligand_chain": ligand_chain,
                       "custom_ccd_sha256": hashlib.sha256((custom_ccd or "").encode()).hexdigest()})
        if self.route is not None:
            if route != self.route:
                raise ValueError("Native vdM validation cannot change physical task chemistry within a trajectory")
            return
        config = {"task_config": _freeze(self.directory / "task-chemistry.json", _json(projection)),
                  "binder_chains": proteins, "target_chains": chemicals,
                  "extra_residue_params": [], "hbond_energy_cutoff": 0.0,
                  "interface_distance": 5.0, "buried_sasa_cutoff": 1.0, "sasa_probe_radius": 1.4}
        resources = context.runtime_resources
        if bonds:
            if len(bonds) != 1 or len(chemicals) != 1:
                raise NotImplementedError("Qualified native vdM audit currently requires one covalent ligand bond")
            if not custom_ccd or not resources.molfile_to_params:
                raise ValueError("Covalent vdM validation requires the task's authoritative CCD and native parameterizer")
            import gemmi
            code = ccds[ligand_chain]
            blocks = [b for b in gemmi.cif.read_string(custom_ccd)
                      if b.find_value("_chem_comp.id").strip("'\"") == code]
            if len(blocks) != 1:
                raise ValueError(f"Task CCD does not uniquely define covalent ligand {code}")
            config["covalent_ccd"] = _freeze(self.directory / (code + ".cif"), blocks[0].as_string())
            config["molfile_to_params"] = str(Path(resources.molfile_to_params).resolve(strict=True))
        else:
            raw_directories = {Path(resources.out_dir) / "raw_model_results"}
            if resources.raw_model_results_dir:
                raw_directories.add(Path(resources.raw_model_results_dir))
            params = sorted({path for raw in raw_directories for path in raw.glob("*.params")})
            names = {line.split()[1] for path in params for line in path.read_text().splitlines()
                     if line.startswith("NAME ") and len(line.split()) >= 2}
            if not set(ccds.values()) <= names:
                # This existing owner reuses explicit params and generates CCD
                # params when a job did not otherwise need PyRosetta scoring.
                from astrolabe.utils.extra_residues import setup_extra_residues
                setup_extra_residues(structure_files={assembly: source})
                params = sorted({path for raw in raw_directories for path in raw.glob("*.params")})
            config["extra_residue_params"] = sorted({
                _freeze(self.directory / "params" / path.name, path.read_bytes()) for path in params})
        _freeze(self.directory / "native-config.json", _json(config))
        self.route = route
