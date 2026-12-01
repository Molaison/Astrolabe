"""Resident two-state adapter for DynamicMPNN's pinned multi-chain evaluation path."""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np


FACTORY = "astrolabe.mutators.wrappers.dynamicmpnn_multichain:create_backend"
UPSTREAM_REVISION = "1f3e326c0f4d275ee8b3918e4726e19d3eef6c3f"
CHECKPOINT_NAME = "multi_chain_reload.ckpt"


def create_backend(settings):
    """Load the explicitly selected checkpoint in the requested native interpreter."""
    repo = Path(settings.get("repo_path") or "").expanduser().resolve()
    if not (repo / "src/dynamicmpnn/eval/sampling.py").is_file():
        raise ValueError("DynamicMPNN multi-chain requires repo_path to its pinned upstream checkout")
    version = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True, capture_output=True, check=True,
    ).stdout.strip()
    if version != UPSTREAM_REVISION:
        raise ValueError(f"DynamicMPNN multi-chain requires upstream {UPSTREAM_REVISION}; found {version}")
    if subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "src/dynamicmpnn"],
        check=False,
    ).returncode != 0:
        raise ValueError("DynamicMPNN multi-chain requires an unmodified upstream source tree")
    checkpoint = Path(settings.get("checkpoint") or "").expanduser()
    if not checkpoint.is_absolute():
        checkpoint = repo / checkpoint
    checkpoint = checkpoint.resolve()
    if checkpoint.name != CHECKPOINT_NAME or not checkpoint.is_file():
        raise ValueError(f"DynamicMPNN multi-chain requires the explicit {CHECKPOINT_NAME} file")
    device = settings.get("torch_device")
    if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
        raise ValueError("DynamicMPNN multi-chain requires an explicit torch_device (cpu or cuda[:index])")
    temperature = float(settings["temperature"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("DynamicMPNN multi-chain requires a finite positive temperature")
    # Pinned sample_v3 clamps logits to +/-10000 after applying logit_bias.
    # Require competing fixed-site classes to underflow to zero even after
    # division by sampling temperature, rather than accepting approximate locks.
    logits_limit = 10000.0 / temperature
    if logits_limit > np.finfo(np.float32).max / 2:
        raise ValueError("DynamicMPNN temperature is too low for finite native sampling logits")
    if np.exp(np.float32(-2 * logits_limit)) != 0:
        raise ValueError("DynamicMPNN temperature is too high for exact fixed-site sampling")

    source = repo / "src"
    sys.path.insert(0, str(source))
    import torch
    import dynamicmpnn
    from dynamicmpnn.eval.sampling import _checkpoint_config, _create_featuriser, _load_model_for_sampling
    from omegaconf import OmegaConf

    if not Path(dynamicmpnn.__file__).resolve().is_relative_to(source):
        raise RuntimeError("DynamicMPNN import did not resolve to the configured upstream checkout")
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
    checkpoint_config = _checkpoint_config(metadata)
    del metadata
    if (checkpoint_config.model.pooling_strategy != "all_chains_equal"
            or checkpoint_config.features.representation != "ca"
            or checkpoint_config.model.out_dim != 20):
        raise ValueError("DynamicMPNN checkpoint does not use the expected C-alpha multi-chain architecture")
    featurise = _create_featuriser(checkpoint_config.features)
    config = OmegaConf.create({"model": {"temperature": temperature}})
    # Native loader applies upstream module migration and strict weight loading.
    # num_samples only changes how many times the resident network decodes.
    model = _load_model_for_sampling(checkpoint, config, num_samples=1).to(device)
    return MultiChainBackend(torch, model, featurise, checkpoint, device, temperature)


def _axis(chain):
    return tuple(f"{chain.chain_id}{number}{insertion}"
                 for number, insertion in zip(
                     chain.residue_numbers, chain.residue_insertions, strict=True))


class MultiChainBackend:
    def __init__(self, torch, model, featurise, checkpoint, device, temperature):
        self.torch = torch
        self.model = model
        self.featurise = featurise
        self.checkpoint = checkpoint
        self.device = device
        self.temperature = temperature

    def _prepare(self, manifest):
        from dynamicmpnn.eval.inputs import parse_structure, resolve_inputs
        from dynamicmpnn.eval.types import AlignmentSpec, EvaluationRequest, StateInput
        from dynamicmpnn.types import BASE_AMINO_ACIDS, FILL_VALUE

        proposal = manifest.get("proposal")
        if not proposal or len(proposal["states"]) != 2:
            raise ValueError("DynamicMPNN multi-chain requires two unified proposal states")
        if manifest.get("redesigned_residues_multi") or manifest.get("chain_ids"):
            raise ValueError("DynamicMPNN multi-chain uses only its verified shared-target mask")
        states = tuple(proposal["states"].items())
        state_paths = [state["pdb_path"] for _, state in states]
        if manifest["pdb_paths"] != state_paths or len({Path(path).resolve() for path in state_paths}) != 2:
            raise ValueError("DynamicMPNN requires two distinct structures in manifest state order")
        fixed_by_path = manifest["fixed_residues_multi"]
        if set(fixed_by_path) != set(state_paths):
            raise ValueError("DynamicMPNN fixed-residue input must identify both states")
        state_inputs, axes, fixed_positions = [], {}, set()
        parent = None
        for index, (name, state) in enumerate(states, start=1):
            state_input = StateInput(
                f"state{index}", Path(state["pdb_path"]), state["target_chain"],
            )
            parsed = parse_structure(state_input.name, state_input.pdb_path, state_input.chain_id)
            chains = (parsed.target_chain, *parsed.context_chains)
            actual_by_id = {}
            for chain in chains:
                chain_axis = _axis(chain)
                actual_by_id.update(zip(chain_axis, chain.sequence, strict=True))
                if (set(chain.sequence) - set(BASE_AMINO_ACIDS)
                        or not np.isfinite(chain.coords).all()
                        or (chain.coords == FILL_VALUE).any()):
                    raise ValueError(f"DynamicMPNN {name!r} needs canonical proteins with complete N/CA/C")
                if len(chain_axis) != len(set(chain_axis)):
                    raise ValueError(f"DynamicMPNN {name!r} has duplicate native author residue IDs")
            expected_ids = tuple(state["residue_ids"])
            if (len(expected_ids) != len(actual_by_id) or set(expected_ids) != actual_by_id.keys()
                    or "".join(actual_by_id[r] for r in expected_ids) != state["input_sequence"]):
                raise ValueError(f"DynamicMPNN {name!r} native axes do not match the working coordinate input")
            target = parsed.target_chain
            target_ids = _axis(target)
            if tuple(state["target_residue_ids"]) != target_ids:
                raise ValueError(f"DynamicMPNN {name!r} does not have the requested ordered target author axis")
            if parent is None:
                parent = target.sequence
            elif parent != target.sequence:
                raise ValueError("DynamicMPNN conformers do not encode the same full target parent sequence")
            fixed = set(fixed_by_path[state["pdb_path"]])
            target_id_set = set(target_ids)
            if not fixed <= actual_by_id.keys() or not (actual_by_id.keys() - target_id_set) <= fixed:
                raise ValueError(f"DynamicMPNN {name!r} context chains must be fixed")
            fixed_positions.update(position for position, residue in enumerate(target_ids) if residue in fixed)
            state_inputs.append(state_input)
            axes[name] = {"residue_ids": target_ids, "input_sequence": target.sequence}

        count = int(manifest["num_samples"])
        if count <= 0:
            raise ValueError("DynamicMPNN num_samples must be positive")
        request = EvaluationRequest(
            model_ref=str(self.checkpoint), resolved_model_path=self.checkpoint,
            num_samples=count, device=self.device, sampling_mode="multi", refold_mode="multi",
            targets=tuple(state_inputs), alignment=AlignmentSpec("", "", 0, (), (), (), (), (), (), ()),
            decoys=None, af3_evaluate=False, af3_executable=None, af3_script=None,
            af3_model_dir=None, af3_db_dir=None, af3_env_script=None, af3_env={},
            af3_model_seeds=(), output_dir=Path(manifest["out_dir"]),
        )
        bundle = resolve_inputs(request)
        for name, state in zip(axes, bundle.targets, strict=True):
            if (state.template_indices != tuple(range(len(parent)))
                    or state.aligned_sequence != parent
                    or _axis(state) != axes[name]["residue_ids"]):
                raise ValueError("DynamicMPNN upstream changed the full shared-target alignment")
            axes[name]["designed_residue_ids"] = [
                residue for i, residue in enumerate(axes[name]["residue_ids"]) if i not in fixed_positions
            ]
        return bundle, axes, parent, tuple(sorted(fixed_positions))

    def infer(self, *, manifest, features):
        # No caller RNG state is consumed; this backend uses only request-local seed.
        seed = manifest["proposal"]["seed"] if manifest.get("proposal") else None
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("DynamicMPNN requires an explicit unsigned 32-bit proposal seed")
        torch = self.torch
        from dynamicmpnn.types import BASE_AMINO_ACIDS
        from torch_geometric.data import Batch

        bundle, axes, parent, fixed = self._prepare(manifest)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        alphabet = tuple(BASE_AMINO_ACIDS)
        parent_tokens = torch.tensor([alphabet.index(aa) for aa in parent])
        length = len(parent)
        with torch.inference_mode():
            graph = self.featurise(bundle.multi_state_data, pdb_code="astrolabe_two_state")
            if graph is None or not torch.equal(graph.seq.cpu(), parent_tokens):
                raise ValueError("DynamicMPNN featurizer did not preserve the target parent sequence")
            # The native featurizer flattens state blocks with one homomer ID per
            # aligned target chain. Match both blocks to their source C-alpha rows.
            for state_number, state in enumerate(bundle.targets):
                rows = graph.homo_idx == state_number
                expected_coords = torch.as_tensor(state.coords[:, 1], dtype=graph.coords.dtype)
                coordinates = graph.coords[rows].cpu().reshape(-1, 3)
                if (coordinates.shape != expected_coords.shape
                        or not torch.equal(coordinates, expected_coords)):
                    raise ValueError("DynamicMPNN featurizer did not preserve the per-state target order")
            batch = Batch.from_data_list([graph]).to(self.device)
            count = bundle.request.num_samples
            self.model.n_samples = count
            if fixed:
                # The native sampling path applies the bias before Categorical
                # and before embedding the sampled residue into later positions.
                bias = torch.zeros((length, len(alphabet)), device=self.device)
                bias[list(fixed), :] = -torch.inf
                bias[list(fixed), parent_tokens[list(fixed)].to(self.device)] = torch.inf
            else:
                bias = None
            samples, logits, indices, batch_ids = self.model.sample(
                batch, logit_bias=bias, return_logits=True,
            )
            if (samples.shape != (count, length) or logits.shape != (count, length, len(alphabet))
                    or indices.tolist() != list(range(length)) or batch_ids.tolist() != [0] * length
                    or not torch.isfinite(logits).all()):
                raise ValueError("DynamicMPNN returned invalid probabilities or different pooled axes")
            if fixed and not torch.all(samples[:, list(fixed)].cpu() == parent_tokens[list(fixed)]):
                raise ValueError("DynamicMPNN native decoder changed a fixed target residue")
            centered = logits.float() - logits.float().amax(dim=-1, keepdim=True)
            probabilities = torch.softmax(centered / self.temperature, dim=-1).cpu()
            if fixed and not torch.all(
                probabilities[:, list(fixed), parent_tokens[list(fixed)]] == 1
            ):
                raise ValueError("DynamicMPNN fixed target probabilities were not exactly one-hot")
        return {
            "sampling_probs": probabilities.numpy(),
            "native_alphabet": alphabet,
            "native_axes": axes,
            "native_scope": "shared_target_chain",
            "native_sample_count": count,
            "native_fixed_sites_verified": len(fixed),
        }
