"""Native NeMO worker. Runs under the site's Python (including Python 3.8)."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import traceback


ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


def _resource_client():
    if not os.environ.get("ASTROLABE_RESOURCE_SOCKET"):
        return None
    # The broker client is Python 3.8 compatible; the Astrolabe application
    # package is not. Import the same client without importing the application.
    directory = Path(__file__).resolve().parents[2] / "runtime"
    spec = importlib.util.spec_from_file_location(
        "_astrolabe_nemo_runtime", directory / "__init__.py",
        submodule_search_locations=[str(directory)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.ResourceClient.from_env()


def _pin_gpu(allocated_uuid):
    """Old PyTorch does not accept GPU UUID masks; expose the same PCI device."""
    first_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    requested = allocated_uuid or (first_visible if first_visible.startswith("GPU-") else None)
    if requested is None:
        return None
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    ).stdout
    devices = []
    for line in output.splitlines():
        uuid, pci = (part.strip() for part in line.split(","))
        address = tuple(int(part, 16) for part in pci.replace(".", ":").split(":"))
        devices.append((address, uuid))
    devices.sort()
    if len({address for address, _ in devices}) != len(devices):
        raise RuntimeError("NeMO cannot bind an ambiguous NVIDIA PCI inventory")
    matches = [(index, uuid) for index, (_, uuid) in enumerate(devices) if uuid.startswith(requested)]
    if len(matches) != 1:
        raise RuntimeError(f"NeMO cannot map GPU allocation {requested!r}")
    index, uuid = matches[0]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
    return uuid


class NeMO:
    def __init__(self, spec):
        import numpy as np
        import torch
        from nemo import nemo_multimer
        from protein_mpnn_utils import parse_PDB, tied_featurize
        import nemo
        import protein_mpnn_utils

        source = Path(spec["source"]).resolve()
        if any(Path(module.__file__).resolve().parent != source for module in (nemo, protein_mpnn_utils)):
            raise RuntimeError("NeMO imported a model or featurizer outside the configured source directory")
        self.np, self.torch = np, torch
        self.parse_PDB, self.tied_featurize = parse_PDB, tied_featurize
        if spec["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Allocated GPU is not visible to the configured NeMO Python; no CPU fallback")
        self.device = torch.device("cuda:0" if spec["device"] == "cuda" else "cpu")
        self.native_torch = str(torch.__version__)
        torch.manual_seed(spec["seed"])
        random.seed(spec["seed"])
        np.random.seed(spec["seed"])
        checkpoint = torch.load(spec["checkpoint"], map_location=self.device)
        self.model = nemo_multimer(
            device=self.device, num_tags=4, k_neighbors=48, num_encoder_layers=3, num_decoder_layers=3,
            cctop=True, proteinmpnn_cb=False, using_membrane_tag=True,
            ProteinMPNN_decoder=True, ProteinMPNN_encoder=True,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        # Native main() seeds *before* model construction. Save the post-construction
        # stream so request #1 starts from that exact boundary, then persist the
        # advanced stream after each request instead of rewinding on request #2+.
        self._save_rng_state()

    def _save_rng_state(self):
        self.cpu_rng = self.torch.get_rng_state().clone()
        self.cuda_rng = (
            self.torch.cuda.get_rng_state(self.device).clone()
            if self.device.type == "cuda"
            else None
        )
        self.python_rng = random.getstate()
        self.numpy_rng = self.np.random.get_state()

    def _restore_rng_state(self):
        self.torch.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            self.torch.cuda.set_rng_state(self.cuda_rng, self.device)
        random.setstate(self.python_rng)
        self.np.random.set_state(self.numpy_rng)

    def sample(self, request):
        np, torch = self.np, self.torch
        self._restore_rng_state()
        structure, = self.parse_PDB(request["pdb_path"])
        name = structure["name"]
        fixed = json.loads(Path(request["fixed_positions_jsonl"]).read_text())
        features = self.tied_featurize(
            [structure], self.device, {name: (["A"], [])},
            fixed, None, None, None, None,
        )
        (xyz, sequence, mask, _, chain_mask, chain_encoding, chain_order, _, _, _,
         position_mask, omissions, residue_index, _, _, pssm_coef, pssm_bias,
         pssm_log_odds, residue_bias, _) = features
        editable = mask * chain_mask * position_mask
        parent = "".join(ALPHABET[index] for index in sequence[0].cpu().tolist())
        expected = np.asarray([[index + 1 not in fixed[name]["A"] for index in range(len(parent))]])
        if parent != request["parent"] or chain_order != [["A"]] or not np.array_equal(
            editable.cpu().numpy(), expected,
        ):
            raise ValueError("Native NeMO featurization disagrees with the parent sequence or fixed-position JSONL")
        # This is a [batch] label, broadcast by the upstream model across the
        # whole input. The design mask remains a separate native input.
        tag = torch.full((sequence.shape[0],), request["membrane_protein"], device=self.device, dtype=torch.long)
        omitted = np.array([letter in request["omit_AAs"] for letter in ALPHABET], dtype=np.float32)
        global_bias = np.zeros(len(ALPHABET))
        generated, probabilities, log_probabilities, temperatures = [], [], [], []
        with torch.no_grad():
            # Upstream scores the parent before drawing, advancing its decoding RNG.
            self.model(
                xyz, sequence, mask, chain_M=chain_mask * position_mask, device=self.device,
                permutation_decoder=True, residue_idx=residue_index, chain_encoding_all=chain_encoding,
                membrane_tag=tag,
            )
            for temperature in request["temperatures"]:
                for _ in range(request["samples_per_temperature"]):
                    sampled = self.model.sample(
                        xyz, torch.randn(chain_mask.shape, device=self.device), sequence,
                        chain_mask, chain_encoding, residue_index, mask=mask, temperature=temperature,
                        omit_AAs_np=omitted, bias_AAs_np=global_bias, chain_M_pos=position_mask,
                        omit_AA_mask=omissions, pssm_coef=pssm_coef, pssm_bias=pssm_bias, pssm_multi=0,
                        pssm_log_odds_flag=False, pssm_log_odds_mask=(pssm_log_odds > 0).float(),
                        pssm_bias_flag=False, bias_by_res=residue_bias, membrane_tag=tag,
                    )
                    log_probs, _, _ = self.model(
                        xyz, sampled["S"], mask, chain_M=chain_mask * position_mask, device=self.device,
                        permutation_decoder=True, residue_idx=residue_index,
                        chain_encoding_all=chain_encoding, use_input_decoding_order=True,
                        decoding_order=sampled["decoding_order"], membrane_tag=tag,
                    )
                    generated.append(sampled["S"].cpu().numpy())
                    probabilities.append(sampled["probs"].cpu().numpy())
                    log_probabilities.append(log_probs.cpu().numpy())
                    temperatures.append(temperature)
        target = Path(request["artifact"])
        temporary = target.with_suffix(".tmp.npz")
        np.savez(
            temporary, S=np.concatenate(generated), probs=np.concatenate(probabilities),
            log_probs=np.concatenate(log_probabilities), mask=editable.cpu().numpy(),
            parent=sequence.cpu().numpy(), temperatures=np.array(temperatures),
        )
        os.replace(temporary, target)
        self._save_rng_state()

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    output = sys.stdout
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    client = _resource_client() if spec["device"] == "cuda" else None
    pid = os.getpid()
    identity = spec["checkpoint"]

    def operation(phase, gpu=None):
        if client is None:
            return contextlib.nullcontext()
        return client.lease(backend="nemo", identity=identity, phase=phase, device=gpu, visible_devices=visible)

    with contextlib.redirect_stdout(sys.stderr):
        with operation("load") as lease:
            gpu = _pin_gpu(lease.device if lease else None) if spec["device"] == "cuda" else None
            engine = NeMO(spec)
            engine.synchronize()
            if client is not None:
                # device=None transfers the same PID's active load lease, not
                # the translated CUDA mask in the scientific interpreter.
                client.register_model(f"nemo:{pid}", metadata={"backend": "nemo", "identity": identity})
        count = 0
        for line in sys.stdin:
            request = json.loads(line)
            try:
                if request["type"] == "describe":
                    response = {
                        "type": "ready", "model_load_count": 1, "device": str(engine.device),
                        "gpu_uuid": gpu, "native_python": sys.version.split()[0], "native_torch": engine.native_torch,
                    }
                elif request["type"] == "infer":
                    with operation("infer", gpu):
                        engine.sample(request)
                        engine.synchronize()
                    count += 1
                    response = {
                        "type": "result", "request_count": count, "membrane_protein": request["membrane_protein"],
                    }
                else:
                    raise ValueError("Unsupported NeMO worker request")
            except Exception as error:
                traceback.print_exc()
                response = {"type": "error", "message": str(error)}
            print(json.dumps({"id": request["id"], "pid": pid, **response}), file=output, flush=True)
            if response["type"] == "error":
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
