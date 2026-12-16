"""Project structure and mask identities to the resident, native NeMO worker."""
from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.PDB.Chain import Chain

from astrolabe.runtime.model_execution import record_native_proposal_receipt
from astrolabe.mutators.nemo_assets import ALPHABET, option_errors, runtime_layout, sampling_temperatures
from astrolabe.runtime.stdio_daemon import json_line_request, positive_timeout, stop_owned_stdio_process
from astrolabe.utils.constant import restype_1to3


def _write_backbone(source, chain_id, destination, parent):
    parser = MMCIFParser if source.suffix.lower() in {".cif", ".mmcif"} else PDBParser
    model = next(parser(QUIET=True).get_structure("NeMO", source).get_models())
    if chain_id not in model:
        raise ValueError(f"NeMO chain {chain_id!r} is absent from {source}")
    if not parent or set(parent) - set(ALPHABET[:-1]):
        raise ValueError("NeMO parent must be a nonempty canonical amino-acid sequence")
    chain = Chain("A")
    sites = []
    for residue in model[chain_id]:
        hetero, number, insertion = residue.id
        if hetero != " ":
            continue
        site = f"{chain_id}{number}{insertion.strip()}"
        if not all(atom in residue for atom in ("N", "CA", "C", "O")):
            raise ValueError(f"NeMO needs N, CA, C and O at {site} in {source}")
        if len(sites) >= len(parent):
            raise ValueError(
                f"NeMO coordinate chain {chain_id!r} has more residues than its parent sequence"
            )
        sites.append(site)
        normalized = residue.copy()
        normalized.id = (" ", len(sites), " ")
        normalized.resname = restype_1to3[parent[len(sites) - 1]]
        for atom_name in [atom.id for atom in normalized if atom.id not in {"N", "CA", "C", "O"}]:
            normalized.detach_child(atom_name)
        chain.add(normalized)
    if len(sites) != len(parent):
        raise ValueError(
            f"NeMO coordinate chain {chain_id!r} has {len(sites)} residues, "
            f"but its parent has {len(parent)}"
        )
    writer = PDBIO()
    writer.set_structure(chain)
    writer.save(str(destination))
    return sites


class NeMORunner:
    def __init__(self, options, *, output_dir):
        errors = option_errors(options)
        if errors:
            raise ValueError("NeMO settings:\n- " + "\n- ".join(errors))
        self.source, self.dependencies = runtime_layout(options["runtime_dir"])
        self.python = Path(options["python_bin"]).expanduser().resolve(strict=True)
        self.checkpoint = Path(options["checkpoint"]).expanduser().resolve(strict=True)
        if not self.python.is_file() or not os.access(self.python, os.X_OK) or not self.checkpoint.is_file():
            raise ValueError("NeMO needs an executable python_bin and a checkpoint file")
        self.output_dir = Path(output_dir).resolve()
        self.seed = options["seed"]
        if self.seed is None:
            raise ValueError("NeMO needs the effective Astrolabe repeat seed")
        self.device = options["device"]
        self.tag = options["membrane_protein"]
        self.omit = options["omit_AAs"]
        self.temperatures = sampling_temperatures(options["temperature"])
        self.samples_per_temperature = options["number_of_batches"]
        self.startup_timeout = positive_timeout(options["startup_timeout"], default=600)
        self.request_timeout = positive_timeout(options["request_timeout"], default=300)
        self.proc = None
        self.closed = False
        self.metadata = None

    def _start(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        spec = self.output_dir / "worker.json"
        spec.write_text(json.dumps({
            "source": str(self.source), "checkpoint": str(self.checkpoint),
            "device": self.device, "seed": self.seed,
        }, indent=2) + "\n")
        worker = Path(__file__).with_name("nemo_worker.py")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (self.source, *self.dependencies))),
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONHOME", None)
        log_path = self.output_dir / "worker.log"
        with log_path.open("a") as log:
            self.proc = subprocess.Popen(
                [str(self.python), "-u", str(worker), str(spec)],
                cwd=self.source, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                start_new_session=True,
            )
        try:
            metadata = json_line_request(self.proc, {"id": "ready", "type": "describe"},
                                         timeout=self.startup_timeout)
            if (metadata.get("type") != "ready" or metadata.get("model_load_count") != 1
                    or metadata.get("pid") != self.proc.pid
                    or metadata.get("device") != ("cuda:0" if self.device == "cuda" else "cpu")):
                raise RuntimeError(f"unexpected resident worker identity: {metadata}")
        except Exception as error:
            raise RuntimeError(f"NeMO failed to initialize; see {log_path}: {error}") from error
        self.metadata = metadata

    def design_sequences(self, features):
        if self.closed:
            raise RuntimeError("NeMO worker is closed; its last request must not be replayed")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        request_dir = Path(mkdtemp(prefix="request-", dir=self.output_dir))
        source = Path(features["source"]).resolve(strict=True)
        backbone = request_dir / "backbone.pdb"
        sites = _write_backbone(source, features["chain"], backbone, features["parent"])
        selected = set(features["editable"])
        fixed = [index + 1 for index in range(len(sites)) if index not in selected]
        fixed_json = request_dir / "fixed.jsonl"
        fixed_json.write_text(json.dumps({"backbone": {"A": fixed}}) + "\n")
        artifact = request_dir / "samples.npz"
        request = {
            "id": uuid.uuid4().hex, "type": "infer", "pdb_path": str(backbone),
            "fixed_positions_jsonl": str(fixed_json), "artifact": str(artifact),
            "parent": features["parent"], "membrane_protein": self.tag,
            "omit_AAs": self.omit, "temperatures": self.temperatures,
            "samples_per_temperature": self.samples_per_temperature,
        }
        receipt = {
            "backend": "nemo", "request_id": request["id"], "parent_path": str(source),
            "original_residue_ids": sites, "fixed_positions_1_based": fixed, "seed": self.seed,
            "membrane_protein": self.tag, "omit_AAs": self.omit, "temperatures": self.temperatures,
            "samples_per_temperature": self.samples_per_temperature, "batch_size": 1,
            "ProteinMPNN_encoder": True, "using_membrane_tag": True,
            "weight_path": str(self.checkpoint), "native_source": str(self.source),
            "python_bin": str(self.python), "stage_allocation": features["budget"],
            "native_artifact": str(artifact), "request_path": str(request_dir / "request.json"),
        }
        (request_dir / "request.json").write_text(json.dumps(receipt, indent=2) + "\n")
        try:
            if self.proc is None:
                self._start()
            result = json_line_request(self.proc, request, timeout=self.request_timeout)
            if (result.get("type") != "result" or result.get("pid") != self.metadata["pid"]
                    or result.get("membrane_protein") != self.tag
                    or result.get("request_count") != self.metadata.get("request_count", 0) + 1):
                raise ValueError("NeMO response does not match the resident model and requested membrane tag")
            samples, probabilities = self._read_batch(artifact, features, selected)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f"NeMO worker cleanup failed: {cleanup_error!r}")
            raise
        receipt.update({
            key: self.metadata.get(key) for key in (
                "pid", "device", "gpu_uuid", "model_load_count", "native_python", "native_torch",
            )
        })
        self.metadata["request_count"] = result["request_count"]
        receipt.update(request_count=result["request_count"], native_samples=len(samples))
        (request_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        record_native_proposal_receipt(receipt)
        return samples, probabilities, receipt

    def _read_batch(self, artifact, features, selected):
        parent = np.asarray([ALPHABET.index(letter) for letter in features["parent"]])
        editable = np.asarray([index in selected for index in range(len(parent))])
        expected_temperatures = np.repeat(self.temperatures, self.samples_per_temperature)
        shape = (len(expected_temperatures), len(parent))
        with np.load(artifact, allow_pickle=False) as data:
            samples, probs = data["S"], data["probs"]
            if (samples.shape != shape or samples.dtype.kind not in "iu"
                    or probs.shape != (*shape, len(ALPHABET))
                    or not np.array_equal(data["mask"], editable[None, :])
                    or not np.array_equal(data["temperatures"], expected_temperatures)
                    or not np.array_equal(data["parent"], parent[None, :])
                    or np.any(samples < 0) or np.any(samples >= len(ALPHABET) - 1)
                    or not np.all(samples[:, ~editable] == parent[~editable])
                    or not np.isfinite(probs).all() or np.any(probs < 0)
                    or not np.allclose(probs[:, editable, :].sum(axis=-1), 1, atol=1e-6)
                    or np.any(probs[:, ~editable, :])):
                raise ValueError(f"Unexpected native sequence, mask or probability layout in {artifact}")
            omitted = [ALPHABET.index(letter) for letter in self.omit]
            if np.isin(samples[:, editable], omitted).any() or probs[:, editable, :][:, :, omitted].any():
                raise ValueError(f"Native NeMO sample violates omit_AAs in {artifact}")
        return samples, probs

    def close(self):
        self.closed = True
        if self.proc is not None:
            stop_owned_stdio_process(self.proc)
            self.proc = None
