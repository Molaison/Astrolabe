"""Isolated native RFD4 generation and immutable, content-addressed results."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import uuid

from astrolabe.core.generation import NativeGenerator
from astrolabe.mutators.rfd4_types import GeneratedStructure, GenerationRequest, ResidueRef
from astrolabe.mutators.wrappers.rfd4_peptide_input import peptide_reference_snapshot_name

_PROTOCOL = "astrolabe-rfd4-native-v2"
_WORKER = Path(__file__).parent / "wrappers" / "rfd4_worker.py"
_REPO = Path(__file__).resolve().parents[2]
_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_LATENT_SAMPLING_MODES = frozenset({"vf_tsr", "vf", "sc"})
_LATENT_SC_NOISE_MODES = frozenset({"vf_tsr", "sc"})
_FLOAT32_MAX = 3.4028234663852886e38
_LATENT_SAMPLING_PARAMS = (
    ("latent_sampling_mode", "sampling_mode"),
    ("latent_sc_scale_noise", "sc_scale_noise"),
    ("latent_tsr_k", "tsr_k"),
    ("latent_tsr_sigma", "tsr_sigma"),
)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def record_digest(record):
    return hashlib.sha256(_json(record)).hexdigest()


def manifest_settings(manifest):
    # Completed v1 evidence can still be replayed from its recorded inventory.
    return manifest["backend_config"] if "backend_config" in manifest else manifest["fingerprint"]


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu_request(python_bin, source_dir, operation, payload, *, env, timeout=1800):
    result = subprocess.run([str(python_bin), str(_WORKER), operation],
                            input=_json(payload), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env, cwd=source_dir, timeout=timeout)
    lines = result.stdout.decode(errors="replace").splitlines()
    replies = [line.removeprefix("RFD4_RESULT=") for line in lines
               if line.startswith("RFD4_RESULT=")]
    if result.returncode or len(replies) != 1:
        raise RuntimeError(f"RFD4 CPU {operation} failed ({result.returncode}): "
                           f"{result.stderr.decode(errors='replace')[-6000:]}")
    return json.loads(replies[0])


def native_interaction_metrics(structure_path, *, python_bin, source_dir):
    """Read native interaction counts on CPU, with no model, cache or fingerprint."""
    source_dir = Path(source_dir).resolve()
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join((str(_REPO), str(source_dir / "src"), str(source_dir))),
           "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1",
           "TOKENIZERS_PARALLELISM": "false", "CLUSTER": "local", "PROJECT_ROOT": str(source_dir)}
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONUSERBASE", None)
    return _cpu_request(Path(python_bin).absolute(), source_dir, "interaction_metrics",
                        {"structure_path": str(Path(structure_path).resolve())}, env=env)


def validate_generation(generation=None):
    """Resolve the deliberately small supported native inference interface."""
    if generation is not None and not isinstance(generation, Mapping):
        raise ValueError("generation must be a mapping")
    supplied = dict(generation or {})
    allowed = {"mode", "output_kind", "batch_size", "exclude_chains", "nsteps", "partial_t_backbone", "partial_t_latent",
               "partial_trajectory_fraction_steps", "couple_partial_t", "recycle_strategy", "precision",
               "latent_sampling_mode", "latent_sc_scale_noise", "latent_tsr_k", "latent_tsr_sigma"}
    unknown = set(supplied) - allowed
    if unknown:
        raise ValueError(f"Unknown RFD4 generation settings: {sorted(unknown)}")
    partial_keys = {"partial_t_backbone", "partial_t_latent", "partial_trajectory_fraction_steps"}
    mode = supplied.pop("mode", "partial" if partial_keys & supplied.keys() else "inpaint")
    output_kind = supplied.get("output_kind", "structure")
    if output_kind not in ("structure", "sequence_only") or (output_kind == "sequence_only" and mode != "inverse_folding"):
        raise ValueError("generation.output_kind must be structure, or sequence_only for inverse_folding")
    size = supplied.get("batch_size", 1)
    excluded = supplied.get("exclude_chains", [])
    if type(size) is not int or not 1 <= size <= 64:
        raise ValueError("RFD4 generation.batch_size must be an integer in [1, 64]")
    if (not isinstance(excluded, (tuple, list)) or
            any(not isinstance(c, str) or not c for c in excluded) or len(set(excluded)) != len(excluded)):
        raise ValueError("RFD4 generation.exclude_chains must list unique physical chain IDs")
    if (excluded or size > 1) and output_kind != "sequence_only":
        raise ValueError("RFD4 chain exclusion and batching require sequence_only inverse folding")
    if mode not in ("partial", "inpaint", "inverse_folding"):
        raise ValueError("generation mode must be partial, inpaint or inverse_folding")
    if mode != "partial" and (partial_keys | {"couple_partial_t"}) & supplied.keys():
        raise ValueError(f"{mode} mode does not accept partial diffusion settings")
    values = dict(supplied)
    fraction = "partial_trajectory_fraction_steps" in supplied
    if fraction and {"partial_t_backbone", "partial_t_latent"} & supplied.keys():
        raise ValueError("Trajectory fraction and modality start times are mutually exclusive")
    values["mode"] = mode
    if mode == "partial":
        times = len({"partial_t_backbone", "partial_t_latent"}.intersection(supplied))
        coupled = supplied.get("couple_partial_t", False)
        if type(coupled) is not bool or coupled != (times == 1) or not (times or fraction):
            raise ValueError("partial requires a trajectory fraction, two start times, or one time with couple_partial_t=true")
    if "nsteps" in values and (type(values["nsteps"]) is not int or values["nsteps"] < 1):
        raise ValueError("nsteps must be a positive integer")
    strategies = {f"{level}/{shape}" for level in ("low", "medium", "high")
                  for shape in ("flat", "front_loaded", "midpeak")}
    strategies.update({"thinking_low", "thinking_medium", "thinking_high"})
    if "recycle_strategy" in values and values["recycle_strategy"] not in strategies:
        raise ValueError("Unsupported native recycle_strategy")
    if "precision" in values and values["precision"] not in {"bf16-mixed", "16-mixed", "32-true"}:
        raise ValueError("precision must be bf16-mixed, 16-mixed, or 32-true")
    for key in ("partial_t_backbone", "partial_t_latent", "partial_trajectory_fraction_steps"):
        if key not in values:
            continue
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        upper_ok = value <= 1 if key.endswith("fraction_steps") else value < 1
        if not 0 < value or not upper_ok:
            raise ValueError(f"Invalid native partial diffusion value for {key}")
        if key.endswith("fraction_steps") and "nsteps" in values and round(value * values["nsteps"]) < 1:
            raise ValueError("Trajectory fraction must select at least one native interval")
    if "latent_sampling_mode" in values:
        sampling_mode = values["latent_sampling_mode"]
        if not isinstance(sampling_mode, str) or sampling_mode not in _LATENT_SAMPLING_MODES:
            raise ValueError("latent_sampling_mode must be vf_tsr, vf, or sc")
        if sampling_mode != "vf_tsr" and ({"latent_tsr_k", "latent_tsr_sigma"} & values.keys()):
            raise ValueError("latent_tsr_k and latent_tsr_sigma require latent_sampling_mode='vf_tsr'")
        if sampling_mode not in _LATENT_SC_NOISE_MODES and "latent_sc_scale_noise" in values:
            raise ValueError("latent_sc_scale_noise requires latent_sampling_mode in {'vf_tsr', 'sc'}")
    for key, strict_positive in (("latent_sc_scale_noise", False), ("latent_tsr_k", True), ("latent_tsr_sigma", True)):
        if key not in values:
            continue
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a finite number")
        try:
            numeric = float(value)
        except OverflowError as error:
            raise ValueError(f"{key} must be a finite number") from error
        if not math.isfinite(numeric):
            raise ValueError(f"{key} must be a finite number")
        if (strict_positive and numeric <= 0.0) or (not strict_positive and numeric < 0.0):
            raise ValueError(f"{key} must be {'> 0' if strict_positive else '>= 0'}")
        if key == "latent_tsr_sigma" and not (numeric * numeric <= _FLOAT32_MAX):
            raise ValueError("latent_tsr_sigma**2 must be finite in float32")
        values[key] = 0.0 if numeric == 0.0 else numeric
    return values


def _check_latent_sampling(identity, native_run):
    generation = identity.get("generation", {})
    requested = {target: generation[key] for key, target in _LATENT_SAMPLING_PARAMS if key in generation}
    if not requested:
        return
    if not isinstance(native_run, Mapping):
        raise ValueError("RFD4 native run provenance must be a mapping")
    node = native_run.get("effective_config")
    for field in ("generation", "model", "local_latents", "simulation_step_params"):
        if not isinstance(node, Mapping) or field not in node:
            raise ValueError("RFD4 effective_config is missing generation.model.local_latents.simulation_step_params")
        node = node[field]
    if not isinstance(node, Mapping):
        raise ValueError("RFD4 effective_config generation.model.local_latents.simulation_step_params must be a mapping")
    for target, expected in requested.items():
        if target not in node:
            raise ValueError(f"RFD4 effective_config is missing latent sampling parameter: {target}")
        actual = node[target]
        if target == "sampling_mode":
            ok = isinstance(actual, str) and actual == expected
        elif isinstance(actual, bool) or not isinstance(actual, (int, float)):
            ok = False
        else:
            try:
                actual_f = float(actual)
            except OverflowError:
                ok = False
            else:
                expected_f = float(expected)
                if not math.isfinite(actual_f):
                    ok = False
                elif actual_f == 0.0 or expected_f == 0.0:
                    ok = actual_f == expected_f
                else:
                    ok = math.isclose(actual_f, expected_f, rel_tol=1e-9, abs_tol=0.0)
        if not ok:
            raise ValueError(f"RFD4 effective_config latent sampling {target} mismatch: expected {expected!r}, got {actual!r}")
    actual_mode = node.get("sampling_mode")
    if ("tsr_k" in requested or "tsr_sigma" in requested) and actual_mode != "vf_tsr":
        raise ValueError("RFD4 effective_config applied latent TSR parameters outside vf_tsr sampling_mode")
    if "sc_scale_noise" in requested and (not isinstance(actual_mode, str) or actual_mode not in _LATENT_SC_NOISE_MODES):
        raise ValueError("RFD4 effective_config requires vf_tsr or sc sampling_mode for latent_sc_scale_noise")


def _check_native_run(record, identity, native_run, *, require_provenance=False):
    if not isinstance(native_run, Mapping):
        raise ValueError("RFD4 native run provenance must be a mapping")
    config = native_run.get("effective_config")
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("RFD4 native run effective_config must be a mapping")
    expected_seed = record.get("native_batch", {}).get("seed", record["seed"])
    if require_provenance or config:
        if not config:
            raise ValueError("RFD4 native run provenance is missing effective_config")
        actual_seed = config.get("seed")
        if (native_run.get("mode") != record["mode"]
                or isinstance(actual_seed, bool)
                or actual_seed != expected_seed):
            raise ValueError("RFD4 native run provenance does not match request mode or seed")
    elif "mode" in native_run and native_run.get("mode") != record["mode"]:
        raise ValueError("RFD4 native run provenance does not match request mode")
    _check_latent_sampling(identity, native_run)
    _check_inverse_run(record, identity, native_run)


def _check_inverse_run(record, identity, native_run):
    if record["mode"] != "inverse_folding":
        return
    if record.get("output_kind") == "sequence_only" and native_run.get("structure_status") != "sequence_evidence_only":
        raise ValueError("RFD4 did not attest a sequence-only native run")
    config = native_run.get("effective_config", {})
    args = config.get("generation", {}).get("args", {})
    batch = record.get("native_batch")
    if batch and (config.get("batch_size") != batch["size"] or
                  native_run.get("resident", {}).get("batch_widths") != [batch["size"]]):
        raise ValueError("RFD4 native batch width differs from the prepared request")
    if (record.get("model_assets") != identity["model"]
            or native_run.get("mode") != record["mode"]
            or config.get("seed") != record.get("native_batch", {}).get("seed", record["seed"])
            or config.get("hf_ckpt_path") != identity["model_dir"]
            or args.get("inverse_folding") is not True
            or args.get("inverse_folding_method") != "resampled_forward_marginal"
            or args.get("couple_partial_t") or any(args.get(k) is not None for k in (
                "partial_t_backbone", "partial_t_latent", "partial_trajectory_fraction_steps"))):
        raise ValueError("RFD4 inverse_folding native run does not match its request and model assets")


class RFD4Backend(NativeGenerator[GenerationRequest, GeneratedStructure]):
    generation_backend = "rfd4"
    generation_request_type = GenerationRequest

    def __init__(self, *, python_bin, source_dir, model_dir, cache_dir, generation=None,
                 max_fixed_atom_rmsd=0.5, request_timeout=1800, peptide_reference=None):
        self.python_bin = str(Path(python_bin).absolute())
        self.source_dir = Path(source_dir).resolve()
        self.model_dir = Path(model_dir).resolve()
        if peptide_reference is not None:
            peptide_reference_snapshot_name(peptide_reference)
        self.peptide_reference = dict(peptide_reference) if peptide_reference is not None else None
        self.cache_dir = Path(cache_dir).resolve()
        self.generation = validate_generation(generation)
        self.max_fixed_atom_rmsd = None if max_fixed_atom_rmsd is None else float(max_fixed_atom_rmsd)
        if self.generation.get("output_kind") == "sequence_only" and self.max_fixed_atom_rmsd is not None:
            raise ValueError("sequence_only requires max_fixed_atom_rmsd: null (record_only)")
        self.request_timeout = float(request_timeout)
        if self.max_fixed_atom_rmsd is not None and (not math.isfinite(self.max_fixed_atom_rmsd) or self.max_fixed_atom_rmsd < 0):
            raise ValueError("max_fixed_atom_rmsd must be finite and nonnegative")
        if not math.isfinite(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError("request_timeout must be finite and positive")
        if not Path(self.python_bin).is_file():
            raise FileNotFoundError(self.python_bin)
        for path in (self.source_dir / "src/rfproteina/generate.py",
                     self.source_dir / "configs/inference.yaml",
                     self.model_dir / "model.safetensors", self.model_dir / "config.json"):
            if not path.is_file():
                raise FileNotFoundError(path)
        self._client = None
        self._client_identity = None
        self._release_client = None
        # Separate new executions without inspecting mutable installations. Frozen
        # requests carry this namespace across transfer and recovery.
        self.cache_session = uuid.uuid4().hex
        self._mutex = threading.RLock()

    @property
    def structure_status(self):
        return ("sequence_evidence_only" if self.generation.get("output_kind") == "sequence_only"
                else "generated_unrefolded")

    @property
    def generation_capabilities(self):
        capabilities = super().generation_capabilities
        if self.generation.get("output_kind") == "sequence_only":
            return replace(capabilities, kind="sequence", native_products=("sequence",))
        return capabilities

    def _env(self):
        triton_cache = self.cache_dir / ".compiler" / "triton"
        inductor_cache = self.cache_dir / ".compiler" / "torchinductor"
        for path in (triton_cache, inductor_cache):
            path.mkdir(parents=True, exist_ok=True)
        return {"PYTHONPATH": os.pathsep.join((str(_REPO), str(self.source_dir / "src"),
                                               str(self.source_dir))),
                "TRITON_CACHE_DIR": str(triton_cache),
                "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
                "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                "PYTHONNOUSERSITE": "1", "PYTHONHOME": "", "PYTHONUSERBASE": "",
                "CLUSTER": "local", "PROJECT_ROOT": str(self.source_dir)}

    def _cpu(self, operation, payload):
        env = {**os.environ, **self._env(), "CUDA_VISIBLE_DEVICES": ""}
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONUSERBASE", None)
        return _cpu_request(self.python_bin, self.source_dir, operation, payload,
                            env=env, timeout=self.request_timeout)

    def execution_settings(self):
        return {"protocol": _PROTOCOL, "backend": "native", "python_bin": self.python_bin,
                "source_dir": str(self.source_dir), "model_dir": str(self.model_dir),
                "model": {"directory": str(self.model_dir)}, "generation": dict(self.generation),
                "max_fixed_atom_rmsd_angstrom": self.max_fixed_atom_rmsd,
                "structure_status": self.structure_status}

    def _request(self, request):
        if type(request.seed) is not int or not 0 <= request.seed < 2**32:
            raise ValueError("RFD4 seed must be an integer in [0, 2**32)")
        if request.output_kind != self.generation.get("output_kind", "structure"):
            raise ValueError("RFD4 request output_kind differs from the backend")
        if request.mode != self.generation["mode"]:
            raise ValueError("RFD4 request mode disagrees with backend generation.mode")
        chains = request.chains
        if not chains or len({c.chain for c in chains}) != len(chains):
            raise ValueError("Physical chains must be nonempty and unique")
        for chain in chains:
            if not chain.chain or not chain.protomer or not isinstance(chain.sequence, str) or not chain.sequence:
                raise ValueError("Physical chains require a nonempty chain, protomer and sequence/CCD")
            if chain.kind not in {"protein", "ligand"}:
                raise ValueError("Chain kind must be protein or ligand")
            if chain.kind == "protein" and set(chain.sequence) - _AA:
                raise ValueError("Only canonical protein chain sequences are supported")
            if chain.kind == "ligand" and not re.fullmatch(r"[A-Z0-9][A-Z0-9_:+.\-]*", chain.sequence):
                raise ValueError("A ligand sequence must be one explicit uppercase CCD identifier")
        valid = {(c.chain, i) for c in chains for i in range(1, c.residue_count + 1)}
        if any(type(r.position) is not int for r in
               (*request.plan.released, *request.plan.fixed_coordinates)):
            raise ValueError("Residue ordinals must be integers")
        released = {(r.chain, r.position) for r in request.plan.released}
        fixed = {(r.chain, r.position) for r in request.plan.fixed_coordinates}
        if not released <= valid or not fixed <= valid:
            raise ValueError("Plan references must be one-based ordinals within physical chains")
        ligand_chains = {c.chain for c in chains if c.kind == "ligand"}
        reconstruction = request.plan.reconstruction
        if reconstruction is not None:
            from .rfd4_reconstruction import reconstruction_bounds
            if set(reconstruction) != {"chain", "length_min", "length_max", "motifs"}:
                raise ValueError("Invalid variable reconstruction request fields")
            lower, upper = reconstruction_bounds({k: reconstruction[k] for k in ("length_min", "length_max")})
            proteins = [c for c in chains if c.kind == "protein"]
            if (self.generation.get("mode") != "inpaint" or len(proteins) != 1
                    or not ligand_chains or reconstruction["chain"] != proteins[0].chain
                    or not lower <= len(proteins[0].sequence) <= upper):
                raise ValueError("Variable reconstruction requires bounded full-noise binder and fixed ligands")
            if (released != {(proteins[0].chain, i) for i in range(1, proteins[0].residue_count + 1)}
                    or fixed != {(c, 1) for c in ligand_chains}):
                raise ValueError("Reconstruction must release the whole scaffold and fix only ligand residues")
            motifs = reconstruction["motifs"]
            ids, sites = set(), set()
            if not isinstance(motifs, (tuple, list)) or len(motifs) >= lower:
                raise ValueError("Invalid motif count for reconstruction bounds")
            for motif in motifs:
                if set(motif) != {"id", "source", "atoms"}:
                    raise ValueError("Invalid motif record fields")
                site = (motif["source"]["chain"], motif["source"]["position"])
                names = motif["atoms"]
                if (not isinstance(motif["id"], str) or not motif["id"] or motif["id"] in ids
                        or site not in released or site in sites or type(site[1]) is not int
                        or not names or len(set(names)) != len(names)
                        or any(not isinstance(n, str) or not n.strip() or n == "OXT" for n in names)):
                    raise ValueError("Motifs require unique source sites, IDs and represented atom names")
                ids.add(motif["id"])
                sites.add(site)
        if any(chain in ligand_chains for chain, _ in released):
            raise ValueError("Ligand residues must never be released")
        if released & fixed:
            raise ValueError("Released residues cannot have all-heavy fixed coordinates")
        if len(released) != len(request.plan.released) or len(fixed) != len(request.plan.fixed_coordinates):
            raise ValueError("Duplicate residue references in condition plan")
        mutable = {(r.chain, r.position) for r in request.plan.mutable_sites}
        stable = fixed | {(chain, 1) for chain in ligand_chains}
        fixed_backbone = set(request.plan.fixed_backbone or ())
        fixed_sidechain = set(request.plan.fixed_sidechain)
        for hbond in request.plan.hbonds:
            site = (hbond.atom.chain, hbond.atom.position)
            geometry = fixed_backbone if hbond.atom.atom in {"N", "CA", "C", "O"} else fixed_sidechain
            fixed_atom = site in stable or ResidueRef(*site) in geometry
            if type(hbond.atom.position) is not int or not fixed_atom or site in mutable or hbond.role not in {"DONOR", "ACCEPTOR", "BOTH"}:
                raise ValueError("C_HB requires a stable atom with fixed identity and coordinates and its own role")
        if set(request.plan.excluded_amino_acids) - _AA or len(set(request.plan.excluded_amino_acids)) == 20:
            raise ValueError("Invalid forbidden canonical amino acids")
        for chain in chains:
            tied = [c for c in chains if c.protomer == chain.protomer]
            if len(tied) > 1 and any((c.kind, c.sequence) != (chain.kind, chain.sequence) for c in tied):
                raise ValueError("Copies of one protomer disagree in kind or sequence/CCD")
            if len(tied) > 1 and any(c == chain.chain for c, _ in mutable):
                raise ValueError("Tied mutable physical copies are not supported natively")
        feedback = json.loads(request.plan.feedback_json)
        _json(feedback)
        path = Path(request.structure_path)
        suffix = path.suffix.lower()
        if suffix not in {".pdb", ".cif", ".mmcif"}:
            raise ValueError("RFD4 input must be uncompressed PDB or CIF")
        data = path.read_bytes()
        record = asdict(request)
        record.pop("structure_path")
        if self.generation.get("exclude_chains"):
            record["excluded_chains"] = list(self.generation["exclude_chains"])
        if request.plan.conformer_ccd is None:
            record["plan"].pop("conformer_ccd")
        if not request.plan.movable_ligand_atoms:
            record["plan"].pop("movable_ligand_atoms")
        record.update(source_file="source" + suffix, source_sha256=hashlib.sha256(data).hexdigest())
        if self.peptide_reference is not None:
            record["peptide_reference"] = self.peptide_reference
        return json.loads(_json(record)), data

    def read_sequence_evidence(self, request, identity, digest, cache_hit, cache_session=None):
        if request.output_kind != "sequence_only" or identity["generation"] != self.generation:
            raise ValueError("Invalid sequence_only replay contract")
        record, _ = self._request(request)
        record["model_assets"] = identity["model"]
        key = "fingerprint"  # v1 evidence
        if cache_session is not None:
            record["cache_session"] = cache_session
            key = "backend_config"
        if record_digest({"request": record, key: identity}) != digest:
            raise ValueError("RFD4 sequence evidence belongs to a different request")
        return self._read(self.cache_dir / digest, record, identity, digest, cache_hit=cache_hit)

    def _read(self, root, record, identity, digest, *, cache_hit):
        try:
            manifest = json.loads((root / "manifest.json").read_text())
            if (manifest["request_digest"] != digest or manifest["request"] != record
                    or manifest_settings(manifest) != identity
                    or manifest["structure_status"] != self.structure_status):
                raise ValueError("Cache scientific identity mismatch")
            _check_native_run(record, identity, manifest["native_run"])
            expected = {record["source_file"], "request.json", "annotated_input.cif", "generated.cif"}
            snapshot_name = (peptide_reference_snapshot_name(record["peptide_reference"])
                             if "peptide_reference" in record and record["peptide_reference"] is not None else None)
            actual_keys = set(manifest["checksums"])
            if actual_keys != expected and (snapshot_name is None or actual_keys != (expected | {snapshot_name})):
                raise ValueError("Incomplete cache artifact inventory")
            for name, checksum in manifest["checksums"].items():
                artifact = root / name
                if artifact.is_symlink():
                    raise ValueError(f"Cache artifact must not be a symlink: {name}")
                if not artifact.is_file():
                    raise ValueError(f"Cache artifact must be a regular file: {name}")
                if _sha(artifact) != checksum:
                    raise ValueError(f"Cache checksum mismatch: {name}")
            manifest_snapshot = (snapshot_name
                                 if snapshot_name is not None and snapshot_name in manifest["checksums"] else None)
            if manifest_snapshot is not None:
                if manifest["checksums"][manifest_snapshot] != record["peptide_reference"]["sha256"]:
                    raise ValueError("Cache peptide reference content identity mismatch")
            if _sha(root / record["source_file"]) != record["source_sha256"]:
                raise ValueError("Cache source content identity mismatch")
            if json.loads((root / "request.json").read_text()) != record:
                raise ValueError("Cache request mismatch")
            validation = self._cpu("validate", {
                "root": str(root),
                "request": record,
                "max_fixed_atom_rmsd": self.max_fixed_atom_rmsd,
                "peptide_reference_snapshot": manifest_snapshot,
            })
            if validation != manifest["validation"]:
                raise ValueError("Cache semantic validation mismatch")
            return GeneratedStructure(str(root / "generated.cif"), str(root / "annotated_input.cif"),
                                      str(root / "manifest.json"),
                                      tuple(tuple(x) for x in validation["sequences"]), digest,
                                      manifest["checksums"]["generated.cif"], cache_hit)
        except Exception as error:
            raise RuntimeError(f"Invalid RFD4 cache entry preserved at {root}: {error}") from error

    def _open_client(self, identity_digest):
        from astrolabe.runtime.model_execution import NativeModelClient, acquire_repeat_client, register_model_owner

        settings = {"source_dir": str(self.source_dir), "model_dir": str(self.model_dir),
                    "generation": self.generation}
        env = self._env()
        key = (identity_digest, self.python_bin, tuple(sorted(env.items())),
               self.request_timeout, os.environ.get("ASTROLABE_RESOURCE_SOCKET"),
               os.environ.get("ASTROLABE_RESIDENT_MODEL_REGISTRY"))

        def create():
            return NativeModelClient(
                "rfd4", "astrolabe.mutators.wrappers.rfd4_worker:create_handler", settings,
                python_bin=self.python_bin, cwd=str(self.source_dir), env=env,
                request_timeout=self.request_timeout, startup_timeout=self.request_timeout)

        self._client, self._release_client = acquire_repeat_client("rfd4", key, create)
        self._client_identity = identity_digest
        register_model_owner(self)

    def _generate_native(self, request: GenerationRequest) -> GeneratedStructure:
        return self.generate_bound(request, None)

    def generate_bound(self, request: GenerationRequest, expected_digest: str | None, *, cache_session=None) -> GeneratedStructure:
        """Bind the frozen request to its configured backend and evidence namespace."""
        return self.generate_sibling((request,), 0, expected_digest, cache_session=cache_session)

    def generate_sibling(self, requests, selected, expected_digest=None, *, cache_session=None):
        """Single publication boundary for all children sampled by one model call."""
        size = len(requests)
        if not 0 <= selected < size <= self.generation.get("batch_size", 1):
            raise ValueError("Invalid RFD4 sibling request")
        if size > 1 and any(r.mode != "inverse_folding" or r.output_kind != "sequence_only"
                             or r.topology or r.plan.movable_ligand_atoms for r in requests):
            raise ValueError("RFD4 batching requires noncovalent fixed-ligand sequence proposals")
        members = [self._request(r) for r in requests]
        with self._mutex:
            identity = self.execution_settings()
            identity_digest = record_digest(identity)
            if expected_digest is not None and identity_digest != expected_digest:
                raise ValueError("RFD4 backend configuration differs from the prepared request")
            digests = []
            for record, _ in members:
                record["cache_session"] = cache_session or self.cache_session
                record["model_assets"] = identity["model"]
                digests.append(record_digest({"request": record, "backend_config": identity}))
            group = digests[0] if size == 1 else record_digest(digests)
            if size > 1:
                if len({record["source_sha256"] for record, _ in members}) != 1:
                    raise ValueError("RFD4 sibling batch mixes parent coordinates")
                for i, (record, _) in enumerate(members):
                    record["native_batch"] = dict(group=group, size=size, index=i, seed=requests[0].seed)
                    digests[i] = record_digest({"request": record, "backend_config": identity})
            locations = [Path(".") if size == 1 else Path(f"member_{i:03}") for i in range(size)]
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            root = self.cache_dir / group
            with (self.cache_dir / (group + ".lock")).open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if root.exists():
                    return self._read(root / locations[selected], members[selected][0], identity,
                                      digests[selected], cache_hit=True)
                staging = Path(tempfile.mkdtemp(prefix=f".{group}.", dir=self.cache_dir))
                payloads = []
                for location, (record, source) in zip(locations, members):
                    child = staging / location
                    child.mkdir(exist_ok=True)
                    (child / record["source_file"]).write_bytes(source)
                    (child / "request.json").write_bytes(_json(record))
                    payloads.append(dict(root=str(child), request=record, max_fixed_atom_rmsd=self.max_fixed_atom_rmsd))
                if self._client is not None and self._client_identity != identity_digest:
                    raise RuntimeError("RFD4 configuration changed under a resident model; shut it down before reuse")
                if self._client is None:
                    self._open_client(identity_digest)
                payload = dict(payloads[0], root=str(staging))
                if size > 1:
                    payload["members"] = payloads
                result = self._client.request(payload)
                validations = result["member_validations"]
                if len(validations) != size:
                    raise RuntimeError("Incomplete RFD4 batch validation receipt")
                outputs = []
                for i, (record, _) in enumerate(members):
                    child = staging / locations[i]
                    _check_native_run(record, identity, result["provenance"], require_provenance=True)
                    files = [record["source_file"], "request.json", "annotated_input.cif", "generated.cif"]
                    snapshot_name = None
                    if "peptide_reference" in record and record["peptide_reference"] is not None:
                        snapshot_name = peptide_reference_snapshot_name(record["peptide_reference"])
                        snapshot_path = child / snapshot_name
                        if snapshot_path.is_symlink() or snapshot_path.exists():
                            files.append(snapshot_name)
                    for name in files:
                        artifact = child / name
                        if artifact.is_symlink():
                            raise RuntimeError(f"RFD4 cache artifact must not be a symlink: {name}")
                        if not artifact.is_file():
                            raise RuntimeError(f"RFD4 cache artifact must be a regular file: {name}")
                    checksums = {name: _sha(child / name) for name in files}
                    if snapshot_name is not None and snapshot_name in checksums:
                        if checksums[snapshot_name] != record["peptide_reference"]["sha256"]:
                            raise RuntimeError("RFD4 peptide reference snapshot checksum mismatch")
                    manifest = {"request_digest": digests[i], "request": record, "backend_config": identity,
                                "structure_status": self.structure_status, "validation": validations[i],
                                "checksums": checksums, "native_run": result["provenance"]}
                    (child / "manifest.json").write_bytes(_json(manifest))
                    final = root / locations[i]
                    outputs.append(GeneratedStructure(str(final / "generated.cif"), str(final / "annotated_input.cif"),
                                       str(final / "manifest.json"), tuple(tuple(x) for x in validations[i]["sequences"]),
                                       digests[i], checksums["generated.cif"], False))
                for path in staging.rglob("*"):
                    if path.is_file():
                        with path.open("rb") as stream:
                            os.fsync(stream.fileno())
                for path in [p for p in staging.rglob("*") if p.is_dir()] + [staging]:
                    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                os.rename(staging, root)
                fd = os.open(self.cache_dir, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                return outputs[selected]

    def generate_proposal(self, request):
        """Return the accepted native transport receipt, or an explicit cache replay."""
        from astrolabe.mutators.native_daemons import proposal_daemon_receipt

        with self._mutex:
            generated = self.generate(request)
            if generated.cache_hit:
                receipt = {"request_id": generated.request_digest}
            else:
                receipt = proposal_daemon_receipt(self._client)
            return generated, {
                **receipt, "backend": "rfd4", "seed": request.seed,
                "mode": request.mode, "generation_digest": generated.request_digest,
                "cache_hit": generated.cache_hit,
            }

    def shutdown(self):
        with self._mutex:
            if self._client is not None:
                if self._release_client is None:
                    self._client.shutdown()
                else:
                    self._release_client()
                    self._release_client = None
                self._client = None
                self._client_identity = None
