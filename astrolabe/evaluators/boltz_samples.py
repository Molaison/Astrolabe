"""Collect token identity alongside the Boltz-1 writer's native rank files."""

from hashlib import sha256
import json
import logging

import numpy as np
import torch
from boltz.data import const
from boltz.data.tokenize.boltz import BoltzTokenizer
from boltz.data.types import Input, Structure
from boltz.data.write.writer import BoltzWriter

from astrolabe.evaluators.contract import Axis, CoordinateLabel


_LOG = logging.getLogger(__name__)


def _identity_sidecar(path):
    return path.parent / ".core-identities" / f"{path.stem}.json"


def _native_members(path):
    yield "coordinates", path
    for metric in ("plddt", "pae", "pde"):
        data = path.with_name(f"{metric}_{path.stem}.npz")
        if data.is_file():
            yield metric, data


def _token_labels(structure, record, batch):
    # The native dataset tokenizes this exact processed Structure before the
    # featurizer emits residue_index, asym_id and token_index to the model.
    tokens = BoltzTokenizer().tokenize(Input(structure, {}, record)).tokens
    mask = batch["token_pad_mask"][0].detach().cpu().numpy().astype(bool)
    for feature, native in (
        ("token_index", "token_idx"), ("asym_id", "asym_id"), ("residue_index", "res_idx"),
    ):
        observed = batch[feature][0].detach().cpu().numpy()[mask]
        if not np.array_equal(observed, tokens[native]):
            raise ValueError(f"Boltz-1 processed token identity differs from the inference feature {feature}")
    if not mask.all():
        raise ValueError("Boltz-1 confidence axes contain padded tokens")
    names = {int(row["asym_id"]): str(row["name"]) for row in structure.chains[structure.mask]}
    labels = []
    for token in tokens:
        chain = names[int(token["asym_id"])]
        position = int(token["res_idx"]) + 1  # native mmCIF writer seq_id
        atom_name = None
        if token["mol_type"] == const.chain_type_ids["NONPOLYMER"]:
            if token["atom_num"] != 1:
                raise ValueError("Boltz-1 non-polymer token has no unique native atom")
            encoded = structure.atoms[int(token["atom_idx"])]["name"]
            atom_name = "".join(chr(code + 32) for code in encoded if code)
        labels.append((chain, position, atom_name))
    return labels


class Boltz1SampleWriter(BoltzWriter):
    """Observe a native batch after the normal Boltz-1 writer succeeds."""

    def write_on_batch_end(
        self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx,
    ):
        super().write_on_batch_end(
            trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx,
        )
        if prediction["exception"]:
            return
        try:
            (record,) = batch["record"]  # native V1 inference uses batch size one
            structure = Structure.load(self.data_dir / f"{record.id}.npz")
            labels = _token_labels(structure, record, batch)
            indices = torch.argsort(prediction["confidence_score"], descending=True)
            for rank, _ in enumerate(indices):
                path = self.output_dir / record.id / f"{record.id}_model_{rank}.cif"
                members = {name: sha256(member.read_bytes()).hexdigest() for name, member in _native_members(path)}
                sidecar = _identity_sidecar(path)
                sidecar.parent.mkdir(exist_ok=True)
                sidecar.write_text(json.dumps({"token_labels": labels, "members": members}), encoding="utf-8")
        except (AttributeError, KeyError, OSError, ValueError) as error:
            _LOG.warning("Boltz-1 sample axes unavailable: %s", error)


def boltz1_sample_axis(path, physical_chains):
    sidecar = _identity_sidecar(path)
    if not sidecar.is_file():
        return Axis("token")
    identity = json.loads(sidecar.read_text(encoding="utf-8"))
    observed = {name: sha256(member.read_bytes()).hexdigest() for name, member in _native_members(path)}
    if observed != identity["members"]:
        raise ValueError(f"Boltz-1 rank files differ from their native writer receipt: {path}")
    labels = tuple(CoordinateLabel(physical_chains[chain], position, atom)
                   for chain, position, atom in identity["token_labels"])
    if any(chain != physical_chains[chain] for chain, _, _ in identity["token_labels"]):
        raise ValueError("Boltz-1 Core artifact requires native CIF physical chain IDs")
    return Axis("token", labels)
