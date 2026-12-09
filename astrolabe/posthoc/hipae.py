"""Screen scored starts, propose a paired ProteinMPNN batch, and compare refolds."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import subprocess

import numpy as np

from astrolabe.evaluators.evidence import PublishedPAEFile
from astrolabe.selectors.hipae import (
    contact_pairs, read_atomic_residues, reciprocal_pae, validate_matrix,
)

ARMS = ("hipae", "unrestricted")
SLOTS = 6
MAX_DRAWS = 128


def _arms(args):
    if getattr(args, "lopae_only", False):
        return ("lopae",)
    return ARMS + ("lopae",) if args.with_lopae else ARMS


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass
class Prediction:
    structure: object
    matrix: np.ndarray
    positions: dict
    binder: str
    partner: str
    coordinate_source: PublishedPAEFile | None = field(default=None, repr=False, compare=False, kw_only=True)

    @classmethod
    def read(cls, row, *, cif=None, pae=None, chains=None):
        path = Path(cif or row["cif"])
        resolved_path = path.resolve(strict=True)
        contents = resolved_path.read_bytes()
        coordinate_source = PublishedPAEFile.from_bytes(resolved_path, contents)
        structure = read_atomic_residues(path, contents=contents)
        chains = chains or row["chains"]
        ids = [chain["id"] for chain in chains]
        if list(dict.fromkeys(key[0] for key in structure.names)) != ids:
            raise ValueError("CIF chain order differs from the prediction input")
        keys, lengths = [], []
        for chain in chains:
            residues = structure.keys(chain["id"])
            start = residues[0][1]
            sequence = structure.sequence(chain["id"])
            if sequence != chain["sequence"] or len(residues) != len(sequence):
                raise ValueError(f'CIF sequence mismatch on chain {chain["id"]}')
            if [key[1] for key in residues] != list(range(start, start + len(residues))):
                raise ValueError(f'Noncontiguous CIF residue numbering on chain {chain["id"]}')
            if any(not {"N", "CA", "C", "O"} <= {a[0] for a in structure.atoms[key]}
                   for key in residues):
                raise ValueError(f'Missing backbone atoms on chain {chain["id"]}')
            keys.extend(residues)
            lengths.append(len(residues))
        with np.load(pae or row["pae"], allow_pickle=False) as scores:
            asym = scores["asym_id"].reshape(-1)
            boundaries = np.flatnonzero(asym[1:] != asym[:-1]) + 1
            if (len(asym) != len(keys) or len(set(asym.tolist())) != len(ids)
                    or not np.array_equal(boundaries, np.cumsum(lengths)[:-1])):
                raise ValueError("PAE token chain boundaries differ from the input")
            matrix, positions = validate_matrix(scores["pae"], keys)
        return cls(structure, matrix, positions, row["binder"], row["partner"],
                   coordinate_source=coordinate_source)

    def contacts(self):
        return contact_pairs(self.structure, self.binder, self.partner)

    def pae(self, pairs):
        return reciprocal_pae(self.matrix, self.positions,
                              self.structure.keys(self.binder), self.structure.keys(self.partner), pairs)

    def ipsae(self):
        from astrolabe.losses.confidence import _ipsae_directional

        binder, partner = [
            np.array([self.positions[key] for key in self.structure.keys(chain)])
            for chain in (self.binder, self.partner)
        ]
        result = {}
        for name, left, right in (("binder_to_target", binder, partner),
                                  ("target_to_binder", partner, binder)):
            result[name] = _ipsae_directional(self.matrix, chain_a_idx=left, chain_b_idx=right,
                                               pae_cutoff=10.0)
        return result


def _mutable_positions(row, sequence):
    if not row.get("numbering"):
        return set(range(len(sequence)))
    matches = [record for record in read_jsonl(row["numbering"]) if record["id"] == row["id"]]
    if len(matches) != 1 or matches[0]["source_framework_validation"] != "PASS":
        raise ValueError("Missing accepted RFD4 framework identity")
    mutable = set()
    start = 0
    segments = matches[0]["designed_segments"]
    for region in ("CDR1", "CDR2", "CDR3"):
        segment = segments[region]
        if not segment or sequence.count(segment) != 1:
            raise ValueError(f"Ambiguous RFD4 designed segment {region}")
        begin = sequence.index(segment, start)
        start = begin + len(segment)
        mutable.update(range(begin, start))
    if len(sequence) - len(mutable) != 83:
        raise ValueError("RFD4 VHH framework does not contain the expected 83 fixed residues")
    return mutable


def screen(args):
    accepted, audit = [], []
    seen = defaultdict(set)
    counts = Counter()
    for row in sorted(read_jsonl(args.manifest), key=lambda r: (r["target"], r["ipsae"], r["id"])):
        target = row["target"]
        if counts[target] >= args.per_target:
            continue
        try:
            prediction = Prediction.read(row)
            sequence = prediction.structure.sequence(row["binder"])
            if set(sequence) == {"A"} or sequence in seen[target]:
                raise ValueError("All-alanine or duplicate accepted binder sequence")
            mutable = _mutable_positions(row, sequence)
            contact, clashes = prediction.contacts()
            hotspots_hit = set(row["hotspots"]) & {j + 1 for _, j in contact}
            directional = prediction.pae(contact)
            hipae = [pair for pair, value in zip(contact, directional.mean(axis=1)) if value > 10.0]
            sites = {i for i, _ in hipae} & mutable
            observation = {
                "id": row["id"], "target": target, "ipsae": row["ipsae"],
                "contacts": len(contact), "hotspots_hit": sorted(hotspots_hit), "clashes": clashes,
                "hipae_contacts": len(hipae), "selected_positions": len(sites),
            }
            if not hotspots_hit or clashes or len(sites) < 2:
                audit.append(dict(observation, status="geometry_or_mask"))
                continue
            accepted.append(dict(row, mutable_positions=sorted(mutable), selected_positions=sorted(sites),
                                 contact_pairs=contact, hipae_pairs=hipae, hotspots_hit=sorted(hotspots_hit),
                                 root_hipae_mean=float(prediction.pae(hipae).mean()),
                                 root_ipsae=prediction.ipsae()))
            audit.append(dict(observation, status="selected"))
            counts[target] += 1
            seen[target].add(sequence)
        except (OSError, ValueError, KeyError) as error:
            audit.append({"id": row["id"], "target": target, "status": "invalid", "error": str(error)})
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "starts.jsonl", accepted)
    write_jsonl(output / "screen.jsonl", audit)
    print(json.dumps(dict(counts)))
    return 0


def _write_mpnn_pdb(prediction, chains, output):
    serial = 1
    with output.open("w") as handle:
        for chain in chains:
            for i, key in enumerate(prediction.structure.keys(chain["id"]), 1):
                emitted = set()
                for atom, element, (x, y, z) in prediction.structure.atoms[key]:
                    if atom in emitted:
                        raise ValueError(f"Multiple conformers in ProteinMPNN input at {key}")
                    emitted.add(atom)
                    name = prediction.structure.names[key]
                    handle.write(f"ATOM  {serial:5d} {atom:^4s} {name:>3s} {chain['id']}{i:4d}    "
                                 f"{x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{0:6.2f}          {element:>2s}\n")
                    serial += 1
            handle.write("TER\n")
        handle.write("END\n")


def _initialize_protomers(row, out, cfg, *, runtime_context=None):
    from astrolabe.cli.app import _load_run_module
    from astrolabe.core.runtime_context import (
        bind_runtime_context,
        resolve_runtime_context,
    )
    from omegaconf import open_dict

    run_module = _load_run_module()
    ctx = resolve_runtime_context(runtime_context)
    with open_dict(cfg):
        cfg.out_dir = str(out)
        cfg.raw_model_results_dir = str(out)
        cfg.seqs = {c["id"]: ("" if c["id"] == row["binder"] else "+") + c["sequence"]
                    for c in row["chains"]}
        cfg.types = {c["id"]: "protein" for c in row["chains"]}
        cfg.homologies = {}
    with bind_runtime_context(ctx):
        run_module.initialize_global_config(cfg)
        run_module.setup_protomers(cfg)
        proto = ctx.design_state.protomers[row["binder"]]
        proto.add_locked_positions(set(range(proto.length)) - set(row["mutable_positions"]))
        if set(np.flatnonzero(proto.mutable_mask)) != set(row["mutable_positions"]):
            raise ValueError("Effective binder lock mask differs from the start manifest")
        if ctx.design_state.protomers[row["partner"]].mutable_mask.any():
            raise ValueError("Target mask is mutable")
    return ctx


def _sampling_settings(args):
    if args.temperature is not None and (not np.isfinite(args.temperature) or args.temperature <= 0):
        raise ValueError("--temperature must be finite and positive")
    if args.temperature is None and args.ligand_side_chain_context is None:
        return None
    return {
        "model": "ligand_mpnn" if args.ligand_side_chain_context is not None else "protein_mpnn",
        "side_chain_context": args.ligand_side_chain_context,
        "fixed_temperature": args.temperature,
    }


def _proposal_model_type(sampling):
    return sampling["model"] if sampling else "protein_mpnn"


def proposal_runtime_requirements(args):
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException
    from astrolabe.cli.cli_command_definitions import CommandRequirements
    from astrolabe.config.configuration import load_composed_config

    cfg = load_composed_config(args.config_yaml)
    runner = cfg.mutator.LigandMPNN
    field = f"checkpoint_{_proposal_model_type(_sampling_settings(args))}"
    try:
        checkpoint = runner[field]
    except OmegaConfBaseException:
        checkpoint = OmegaConf.to_container(runner, resolve=False)[field]
    return CommandRequirements(
        software=("ligandmpnn",),
        required_paths={f"propose-proteinmpnn.{field}": str(checkpoint)},
    )


def _previous_states(starts, args, arms):
    path, round_number = args.parents, args.round
    max_mutations, lopae_top_k = args.max_mutations, args.lopae_top_k
    if max_mutations is not None and max_mutations < 1:
        raise ValueError("--max-mutations must be positive")
    if lopae_top_k is not None and (lopae_top_k < 1 or "lopae" not in arms):
        raise ValueError("--lopae-top-k requires a positive count and a LoPAE arm")
    if args.fill_refold_budget and max_mutations is None:
        raise ValueError("--fill-refold-budget requires --max-mutations")
    if round_number < 1 or (path is None) != (round_number == 1):
        raise ValueError("Specify --parents for rounds after the first")
    sampling = _sampling_settings(args)
    if path is None:
        return {}
    previous = read_jsonl(path)
    if (len(previous) != len(starts) or {row["id"] for row in previous} != set(starts)
            or any(not row["complete"] or row["round"] != round_number - 1
                   or set(row["accepted"]) != set(arms)
                   or row.get("max_mutations") != max_mutations
                   or row.get("fill_refold_budget", False) != args.fill_refold_budget
                   or row.get("sampling") != sampling
                   or row.get("lopae_top_k") != lopae_top_k for row in previous)):
        raise ValueError("Previous round must contain a complete result with the same run conditions "
                         "for every start")
    return {row["id"]: row["accepted"] for row in previous}


def _parent_input(start, parent):
    if not parent or parent["task"] is None:
        return start
    chains = [dict(chain, sequence=parent["sequence"] if chain["id"] == start["binder"]
                   else chain["sequence"]) for chain in start["chains"]]
    return dict(start, chains=chains, cif=parent["cif"], pae=parent["pae"])


def _proposal_task(row, *, legacy=False):
    prefix = f'r{row["round"]:02d}_' if row.get("round", 1) > 1 else ""
    arm = row["arm"]
    if row.get("lopae_top_k") is not None:
        arm = f'{arm}_top{row["lopae_top_k"]}'
    if row.get("fill_refold_budget") and not legacy:
        arm += "_filled"
    sampling = row.get("sampling")
    if sampling and sampling["side_chain_context"] is not None:
        arm += f'_ligand_sc_{sampling["side_chain_context"]}'
    return f'{prefix}{row["id"]}_{arm}_{row["slot"]:02d}'


def _selection_scores(prediction, row, oligo, *, round_number, arm, parent_task):
    from astrolabe.evaluators.evidence import InputObservation, attach_evaluation_records
    from astrolabe.evaluators.scores import (
        OverallScores,
        PerResidueScores,
        ResiduePairScores,
        ScoreArtifacts,
        Scores,
    )

    scores = Scores(
        names=[oligo],
        overall=OverallScores(),
        per_residue=PerResidueScores(metrics={"plddt": {}}),
        residue_pair=ResiduePairScores(
            metrics={"pae": {oligo: [prediction.matrix]}},
            units={"pae": "angstrom"},
        ),
        artifacts=ScoreArtifacts(structures={oligo: Path(row["cif"])}),
    )
    scores.residue_order = {oligo: tuple(prediction.positions)}
    chains = tuple((chain["id"], "ProteinChain", chain["sequence"]) for chain in row["chains"])
    attach_evaluation_records(
        scores, (InputObservation(oligo, chains, ()),),
        invocation_id=f"posthoc:{row['id']}:round-{round_number}:{arm}:{parent_task or 'root'}",
        step=round_number, committed_stage=None, execution_stage=None, backend_alias="posthoc-refold",
        publish_hipae_pae=True,
    )
    record, = scores.evaluation_records
    if record.pae_publication is None or record.pae_publication.coordinates != prediction.coordinate_source:
        raise ValueError(f"Could not bind the refold PAE axis to coordinates for {record.invocation_id} at {row['cif']}")
    return scores


def propose(args):
    import torch

    from astrolabe.cli.argparser import set_random_seeds
    from astrolabe.config.configuration import load_composed_config
    from astrolabe.evaluators.scores import (
        OverallScores,
        PerResidueScores,
        ResiduePairScores,
        ScoreArtifacts,
        Scores,
    )
    from astrolabe.mutators.proteinmpnn import ProteinMPNNMutator
    from astrolabe.mutators.wrappers.ligandmpnn_run import LigandMPNN
    from astrolabe.selectors.utils import construct_position_selector

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise ValueError("Run this proposal batch with CUDA_VISIBLE_DEVICES empty")
    if args.max_draws is not None and (not args.fill_refold_budget or args.max_draws < SLOTS):
        raise ValueError("--max-draws requires a filled budget and at least six draws")
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = load_composed_config(args.config_yaml)
    sampling = _sampling_settings(args)
    runner_cfg = cfg.mutator.LigandMPNN
    runner_cfg.model_type = _proposal_model_type(sampling)
    runner_cfg.temperature = args.temperature if args.temperature is not None else 0.1
    if args.ligand_side_chain_context is not None:
        runner_cfg.ligand_mpnn_use_side_chain_context = int(args.ligand_side_chain_context == "on")
    runner_cfg.seed = 10079
    runner_cfg.out_folder = str(output / "native")
    runner = LigandMPNN(runner_cfg)
    if sampling:
        print(json.dumps({"sampling": sampling, "checkpoint": runner.checkpoint_path,
                          "atom_context": runner.ligand_mpnn_use_atom_context,
                          "side_chain_context": runner.ligand_mpnn_use_side_chain_context,
                          "temperature": runner.temperature}), flush=True)
    mutator = ProteinMPNNMutator(runner, fallback_to_all_mutable_if_selector_empty=False,
                                 enforce_mutation_num=True,
                                 enforce_mutation_distribution="sampling_probs")
    mutator.mutation_weight = 1.0
    all_rows = []
    starts = {row["id"]: row for row in read_jsonl(args.manifest)}
    arms = _arms(args)
    previous = _previous_states(starts, args, arms)
    try:
        for row in starts.values():
            if args.only_id and row["id"] not in args.only_id:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]):
                raise ValueError("Candidate IDs must be safe file names")
            case_dir = output / row["id"]
            case_dir.mkdir(exist_ok=True)
            receipt = case_dir / "proposals.jsonl"
            if receipt.exists():
                existing = read_jsonl(receipt)
                expected_slots = {(arm, slot) for arm in arms for slot in range(SLOTS)}
                if len(existing) != len(expected_slots) or {
                    (record["arm"], record["slot"]) for record in existing
                } != expected_slots or any(
                    record["id"] != row["id"] or record.get("round", 1) != args.round
                    or record.get("max_mutations") != args.max_mutations
                    or record.get("fill_refold_budget", False) != args.fill_refold_budget
                    or record.get("sampling") != sampling
                    or record.get("lopae_top_k") != (args.lopae_top_k if record["arm"] == "lopae" else None)
                    or record.get("parent_task") != (previous.get(row["id"], {})
                                                      .get(record["arm"], {}).get("task"))
                    for record in existing
                ):
                    raise ValueError(f"Invalid completed proposal record {receipt}")
                all_rows.extend(existing)
                continue
            binder, partner = row["binder"], row["partner"]
            oligo = "".join(chain["id"] for chain in row["chains"])
            if oligo != "AB":
                raise ValueError("The ProteinMPNN proposal CLI takes one A/B protein pair")
            rows = []
            for arm in arms:
                parent = previous.get(row["id"], {}).get(arm, {})
                parent_input = _parent_input(row, parent)
                prediction = Prediction.read(parent_input)
                selection_scores = _selection_scores(
                    prediction, parent_input, oligo, round_number=args.round,
                    arm=arm, parent_task=parent.get("task"),
                )
                pdb_path = case_dir / f"{arm}.pdb"
                _write_mpnn_pdb(prediction, parent_input["chains"], pdb_path)
                scores = Scores(
                    names=[oligo],
                    overall=OverallScores(),
                    per_residue=PerResidueScores(metrics={"plddt": {}}),
                    residue_pair=ResiduePairScores(
                        metrics={"pae": {oligo: [prediction.matrix]}},
                        units={"pae": "angstrom"},
                    ),
                    artifacts=ScoreArtifacts(structures={oligo: pdb_path}),
                )
                before = prediction.structure.sequence(binder)
                seen = set()
                region = "low" if arm == "lopae" else "high"
                top_k = args.lopae_top_k if arm == "lopae" else None
                expression = None
                if arm != "unrestricted":
                    expression = (f"hipae_interface(binder_chain={binder!r}, "
                                  f"partner_chain={partner!r}, region={region!r}"
                                  + (f", top_k={top_k})" if top_k is not None else ")"))
                from astrolabe.core.runtime_context import isolated_runtime_context

                with isolated_runtime_context() as selection_ctx:
                    runtime_context = _initialize_protomers(
                        parent_input, case_dir, cfg, runtime_context=selection_ctx
                    )
                    allowed = runtime_context.design_state.protomers[binder].mutable_mask
                    selected = set(np.flatnonzero(construct_position_selector(
                        expression, selection_scores, runtime_context.design_state.protomers,
                    )[binder] & allowed).tolist())
                    if args.round == 1 and arm in ARMS:
                        expect = set(row["selected_positions" if arm == "hipae" else "mutable_positions"])
                        if expect != selected:
                            raise ValueError(f"Actual {arm} mask differs from screened mask for {row['id']}")
                    fallback_cutoff = None
                    if args.fill_refold_budget and not selected and arm != "unrestricted":
                        for cutoff in (5.0, 8.0, 12.0):
                            ranked_expression = (f"hipae_interface(binder_chain={binder!r}, "
                                                 f"partner_chain={partner!r}, region={region!r}, "
                                                 f"top_k={top_k or 5}, contact_cutoff={cutoff})")
                            ranked = construct_position_selector(ranked_expression, selection_scores, runtime_context.design_state.protomers)
                            selected = set(np.flatnonzero(ranked[binder] & allowed).tolist())
                            if selected:
                                fallback_cutoff = cutoff
                                break
                        if not selected:
                            raise ValueError(f"No mutable {arm} interface sites within 12 Å for {row['id']}")
                if args.max_mutations is None:
                    mutation_count = 2 if len(selected) >= 2 else 0
                else:
                    mutation_count = min(args.max_mutations, len(selected))
                missing = []
                arm_rows = []
                draw_limit = (args.max_draws or MAX_DRAWS) if args.fill_refold_budget else SLOTS
                for draw in range(draw_limit):
                    temperature = 0.1
                    if draw < SLOTS:
                        slot = draw
                        seed = 10079 + (args.round - 1) * SLOTS + slot
                    else:
                        if not missing:
                            break
                        slot = missing[0]
                        if draw < MAX_DRAWS:
                            seed = 20079 + (args.round - 1) * MAX_DRAWS + draw
                        else:
                            seed = 100_000_000 + (draw - MAX_DRAWS) * 10_000 + args.round
                        if draw >= 84:
                            temperature = 1.0
                        elif draw >= 52:
                            temperature = 0.4
                        elif draw >= 24:
                            temperature = 0.2
                    if args.temperature is not None:
                        temperature = args.temperature
                    with isolated_runtime_context() as draw_ctx:
                        runtime_context = _initialize_protomers(
                            parent_input, case_dir, cfg, runtime_context=draw_ctx
                        )
                        runtime_context.current_run_state.step = slot
                        record = {"id": row["id"], "target": row["target"], "arm": arm, "slot": slot,
                                  "round": args.round, "seed": seed, "parent_task": parent.get("task"),
                                  "selected_positions": sorted(i + 1 for i in selected)}
                        if args.max_mutations is not None:
                            record.update(max_mutations=args.max_mutations, requested_mutations=mutation_count)
                        if top_k is not None:
                            record["lopae_top_k"] = top_k
                        if args.fill_refold_budget:
                            record.update(fill_refold_budget=True, draw=draw, temperature=temperature,
                                          fallback_contact_cutoff_A=fallback_cutoff)
                        if sampling:
                            record.update(sampling=sampling, temperature=temperature)
                        if not mutation_count:
                            if args.fill_refold_budget:
                                raise ValueError(f"No eligible {arm} mutations for {row['id']}")
                            arm_rows.append(dict(record, status="insufficient_sites"))
                            continue
                        # Apply the native selector mask measured on the unrounded
                        # prediction before the ProteinMPNN PDB projection.
                        runtime_context.current_run_state.mutation_num = mutation_count
                        if arm != "unrestricted":
                            runtime_context.design_state.protomers[binder].add_locked_positions(set(row["mutable_positions"]) - selected)
                        if set(np.flatnonzero(runtime_context.design_state.protomers[binder].mutable_mask)) != selected:
                            raise ValueError(f"ProteinMPNN mask disagrees for {row['id']} {arm}")
                        set_random_seeds(seed)
                        runner.seed = seed
                        runner.temperature = temperature
                        try:
                            mutator.mutate(runtime_context.design_state.protomers, scores, {})
                            mutator.finalize_pending_mutations()
                            after = runtime_context.design_state.protomers[binder].mutated_sequence
                            changes = [i for i, (left, right) in enumerate(zip(before, after, strict=True))
                                       if left != right]
                            if len(changes) != mutation_count or not set(changes) <= selected:
                                raise ValueError("Proposal violated mutation count or mask")
                            if runtime_context.design_state.protomers[partner].mutated_sequence != prediction.structure.sequence(partner):
                                raise ValueError("Proposal changed the fixed target")
                            status = "duplicate" if after in seen else "ok"
                            seen.add(after)
                            if args.fill_refold_budget:
                                if status == "duplicate":
                                    if draw < SLOTS:
                                        missing.append(slot)
                                    continue
                                if draw >= SLOTS:
                                    missing.pop(0)
                            arm_rows.append(dict(record, status=status, sequence=after,
                                                 mutations=[f"{before[i]}{i+1}{after[i]}" for i in changes]))
                        except (RuntimeError, ValueError) as error:
                            if args.fill_refold_budget:
                                raise
                            arm_rows.append(dict(record, status="failed", error=str(error)))
                if missing:
                    write_jsonl(case_dir / f"{arm}-shortfall-{draw_limit}.jsonl", arm_rows)
                    raise ValueError(f"{row['id']} {arm} still missing slots {missing} after {draw_limit} draws")
                rows.extend(sorted(arm_rows, key=lambda record: record["slot"]))
            write_jsonl(receipt, rows)
            all_rows.extend(rows)
            print(row["id"], Counter((r["arm"], r["status"]) for r in rows), flush=True)
    finally:
        mutator.shutdown()
    write_jsonl(output / "proposals.jsonl", all_rows)
    return 0


def requests(args):
    starts = {row["id"]: row for row in read_jsonl(args.manifest)}
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    prior_requests = {}
    prior_inputs = {}
    for path in args.reuse_requests:
        for prior in read_jsonl(path):
            if prior["task"] in prior_requests:
                raise ValueError(f"Ambiguous prior request for {prior['task']}")
            prior_requests[prior["task"]] = prior
    for row in read_jsonl(args.proposals):
        if row["status"] != "ok":
            continue
        start = starts[row["id"]]
        chains = [dict(chain, sequence=row["sequence"] if chain["id"] == start["binder"]
                       else chain["sequence"]) for chain in start["chains"]]
        task = _proposal_task(row)
        native = {"id": task, "sequences": [
            {"id": chain["id"], "type": "protein", "sequence": chain["sequence"],
             "msa": start["msa"] if chain["id"] == start["partner"] else None}
            for chain in chains
        ], "seeds": [0]}
        prior = prior_requests.get(_proposal_task(row, legacy=True))
        if (prior and row.get("fill_refold_budget") and prior["seed"] == row["seed"]
                and prior.get("max_mutations") == row.get("max_mutations")
                and prior["chains"] == chains):
            input_path = prior["input"]
            if input_path not in prior_inputs:
                prior_inputs[input_path] = {item["id"]: item
                                            for item in json.loads(Path(input_path).read_text())}
            if prior_inputs[input_path].get(prior["task"]) == dict(native, id=prior["task"]):
                all_rows.append(dict(row, task=task, chains=chains, input=input_path,
                                     reused_task=prior["task"]))
                continue
        if args.batch_size:
            all_rows.append(dict(row, task=task, chains=chains, native=native))
            continue
        target_dir = output / start["target"]
        target_dir.mkdir(exist_ok=True)
        path = target_dir / f"{task}.json"
        content = json.dumps([native]) + "\n"
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Request identity already bound to a different input: {path}")
        path.write_text(content)
        all_rows.append(dict(row, task=task, chains=chains, input=str(path)))
    if args.batch_size:
        if args.batch_size < 1:
            raise ValueError("Batch size must be positive")
        by_target = defaultdict(list)
        for row in all_rows:
            if "native" in row:
                by_target[row["target"]].append(row)
        for target, rows in by_target.items():
            target_dir = output / target
            target_dir.mkdir(exist_ok=True)
            for offset in range(0, len(rows), args.batch_size):
                batch = rows[offset:offset + args.batch_size]
                path = target_dir / f"{target}_{offset:03d}.json"
                content = json.dumps([row["native"] for row in batch]) + "\n"
                if path.exists() and path.read_text() != content:
                    raise ValueError(f"Batch identity already bound to a different input: {path}")
                path.write_text(content)
                for row in batch:
                    del row["native"]
                    row["input"] = str(path)
    write_jsonl(output / "requests.jsonl", all_rows)
    return 0


def _catalog_path(root, relative):
    relative = Path(relative)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
        raise ValueError(f"Uplift catalog path leaves its run directory: {relative}")
    return path


def _uplift_catalog(run):
    command = ["uplift", "catalog", str(run), "--format", "json"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError as error:
        raise ValueError("compare-hipae needs the uplift CLI on PATH") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Cannot read Uplift catalog for {run}: {error.stderr.strip()}") from error
    catalog = json.loads(result.stdout)
    if (catalog.get("schema") != "uplift.catalog.v1"
            or catalog.get("method") not in {"esmfold2", "esmfold2-kit"}
            or not catalog.get("coordinate_support")):
        raise ValueError(f"Expected an ESMFold2 coordinate catalog for {run}")
    return catalog


def _uplift_predictions(runs, required_host=None):
    predictions = {}
    for run in runs:
        root = Path(run).resolve()
        for delivery in _uplift_catalog(root)["tasks"]:
            if delivery["state"] != "delivered":
                continue
            manifest = _catalog_path(root, delivery["provenance_path"])
            # The catalog lists artifacts, not the exact native argv or host.
            proof = json.loads(manifest.read_text())
            if required_host is not None and proof["host"] != required_host:
                continue
            if (proof["method"] not in {"esmfold2", "esmfold2-kit"}
                    or proof["task_id"] != delivery["id"] or proof["attempt_id"] != delivery["attempt_id"]):
                raise ValueError(f"Provenance does not match the ESMFold2 delivery in {manifest}")
            expected = {
                "--variant": "full_msa", "--mode": "exact", "--seeds": "0",
                "--num_loops": "3", "--num_sampling_steps": "50",
                "--num_diffusion_samples": "1", "--remove_insertions": "false",
                "--det": "0", "--n_gpu": "1",
            }
            commands = [command["argv"] for command in proof["native_commands"]]
            if not commands or any(not set(expected.items()) <= set(zip(argv, argv[1:]))
                                   for argv in commands):
                raise ValueError(f"Native command differs from the exact refold contract in {manifest}")
            coordinates = {}
            tables = set()
            for coordinate in delivery["coordinates"]:
                artifacts = coordinate.get("artifacts", {})
                table = artifacts.get("scores_table", {})
                pae = artifacts.get("pae", {})
                if not all(item.get("available") for item in (coordinate, table, pae)):
                    raise ValueError(f"Incomplete ESMFold2 delivery in {manifest}")
                cif_path = _catalog_path(root, coordinate["path"])
                if cif_path.name in coordinates:
                    raise ValueError(f"Duplicate ESMFold2 coordinate in {manifest}: {cif_path.name}")
                coordinates[cif_path.name] = cif_path, _catalog_path(root, pae["path"])
                tables.add(_catalog_path(root, table["path"]))
            if len(tables) != 1:
                raise ValueError(f"Missing native ESMFold2 prediction table in {manifest}")
            for row in read_jsonl(next(iter(tables))):
                task = row["complex_id"]
                cif_name = f"{task}__full__s0_x0.cif"
                if row["status"] != "ok" or row["pred_file"] != cif_name or row["mode"] != "opt7x":
                    raise ValueError(f"Unexpected ESMFold2 row for {task}")
                cif, pae = coordinates.pop(cif_name, (None, None))
                if cif is None or pae != cif.with_name(cif.stem + "_pae.npz") or task in predictions:
                    raise ValueError(f"Missing or ambiguous ESMFold2 result for {task}")
                predictions[task] = dict(task=task, cif=str(cif), pae=str(pae), native=row,
                                         host=proof["host"], provenance=str(manifest))
            if coordinates:
                raise ValueError(f"ESMFold2 prediction table does not cover all coordinates in {manifest}")
    return predictions


def compare(args):
    starts = {row["id"]: row for row in read_jsonl(args.manifest)}
    records = read_jsonl(args.proposals)
    arms = _arms(args)
    if args.lopae_proposals:
        if arms != ARMS + ("lopae",):
            raise ValueError("--lopae-proposals requires a three-arm comparison")
        low_records = read_jsonl(args.lopae_proposals)
        if any(row["arm"] != "lopae" for row in low_records):
            raise ValueError("--lopae-proposals must contain only LoPAE rows")
        records = [row for row in records if row["arm"] != "lopae"] + low_records
    previous = _previous_states(starts, args, arms)
    sampling = _sampling_settings(args)
    outputs = _uplift_predictions(args.fold_run, args.required_host)
    requests = {}
    if args.requests:
        request_rows = read_jsonl(args.requests)
        requests = {row["task"]: row for row in request_rows}
        if (len(requests) != len(request_rows)
                or set(requests) != {_proposal_task(row) for row in records if row["status"] == "ok"}):
            raise ValueError("Native requests do not cover the successful proposal rows")
    slots = Counter((row["id"], row["arm"], row["slot"]) for row in records)
    if set(slots) != {(start_id, arm, slot) for start_id in starts
                      for arm in arms for slot in range(SLOTS)} or set(slots.values()) != {1}:
        raise ValueError("Expected six unique proposal slots for each start and arm")
    if args.fill_refold_budget:
        unique = {(row["id"], row["arm"], row["sequence"]) for row in records if row["status"] == "ok"}
        if len(unique) != len(records):
            raise ValueError("Each filled budget requires six distinct successful sequences")
    roots = {start_id: Prediction.read(start) for start_id, start in starts.items()}
    root_pair_pae = {start_id: roots[start_id].pae(start["hipae_pairs"])
                     for start_id, start in starts.items()}
    scores, by_parent = [], defaultdict(list)
    incomplete = set()
    for row in records:
        old = previous.get(row["id"], {}).get(row["arm"], {})
        if (row.get("round", 1) != args.round or row.get("parent_task") != old.get("task")
                or row.get("max_mutations") != args.max_mutations
                or row.get("fill_refold_budget", False) != args.fill_refold_budget
                or row.get("sampling") != sampling
                or (args.temperature is not None and row["temperature"] != args.temperature)
                or row.get("lopae_top_k") != (args.lopae_top_k if row["arm"] == "lopae" else None)):
            raise ValueError(f"Proposal does not match its round, parent or settings: {_proposal_task(row)}")
        score = dict(row)
        if row["status"] != "ok":
            if row["status"] not in {"duplicate", "insufficient_sites"}:
                incomplete.add(row["id"])
            scores.append(score)
            continue
        start = starts[row["id"]]
        task = _proposal_task(row)
        request = requests.get(task, {})
        if request and any(request[key] != value for key, value in row.items()):
            raise ValueError(f"Native request differs from proposal {task}")
        reused_task = request.get("reused_task")
        delivered = outputs.get(reused_task or task)
        if delivered is None:
            scores.append(dict(score, status="missing_refold"))
            incomplete.add(row["id"])
            continue
        try:
            chains = [dict(chain, sequence=row["sequence"] if chain["id"] == start["binder"]
                           else chain["sequence"]) for chain in start["chains"]]
            native = delivered["native"]
            expected_depth = [start["msa_depth"] if c["id"] == start["partner"] else 0 for c in chains]
            if (native["seed"], native["sample_index"], native["msa_depths"], native["n_tokens"]) != (
                0, 0, expected_depth, sum(len(c["sequence"]) for c in chains),
            ):
                raise ValueError("Refold contract differs from the matched prediction request")
            prediction = Prediction.read(start, cif=delivered["cif"], pae=delivered["pae"],
                                         chains=chains)
            pairs, clashes = prediction.contacts()
            contact_set = set(pairs)
            fixed_pairs = start["hipae_pairs"]
            refold_pae = prediction.pae(fixed_pairs)
            value = float(refold_pae.mean())
            mutated_positions = {int(mutation[1:-1]) for mutation in row["mutations"]}
            original_pairs = [
                {"binder_position": i + 1, "target_position": j + 1,
                 "root_pae": before.tolist(), "refold_pae": after.tolist(),
                 "still_in_contact": (i, j) in contact_set}
                for (i, j), before, after in zip(
                    fixed_pairs, root_pair_pae[row["id"]], refold_pae, strict=True,
                )
            ]
            changed_site_pairs = [pair for pair in original_pairs
                                  if pair["binder_position"] in mutated_positions]
            original_hotspots = set(start["hotspots_hit"])
            retained_hotspots = original_hotspots & {j + 1 for _, j in pairs}
            keeps_hotspots = retained_hotspots == original_hotspots
            eligible = keeps_hotspots and clashes == 0
            retention = len(contact_set & set(map(tuple, start["contact_pairs"]))) / len(start["contact_pairs"])
            score.update(task=task, cif=delivered["cif"], pae=delivered["pae"],
                         fixed_hipae_mean=value, pae_reduction=start["root_hipae_mean"] - value,
                         original_hipae_pairs=original_pairs,
                         retained_hipae_fraction=sum(pair["still_in_contact"] for pair in original_pairs)
                         / len(original_pairs),
                         mutated_hipae_pairs=changed_site_pairs,
                         retained_contact_fraction=retention, hotspots_retained=keeps_hotspots,
                         retained_hotspot_positions=sorted(retained_hotspots),
                         atom_clashes=clashes, eligible=eligible, ipsae=prediction.ipsae(),
                         native=native, host=delivered["host"], provenance=delivered["provenance"])
            if reused_task:
                score["reused_task"] = reused_task
            if eligible:
                by_parent[(row["id"], row["arm"])].append(score)
        except (ValueError, OSError, KeyError) as error:
            score.update(status="invalid_refold", error=str(error))
            incomplete.add(row["id"])
        scores.append(score)
    summary, by_target = [], defaultdict(list)
    for start in starts.values():
        start_id = start["id"]
        root_ipsae = roots[start_id].ipsae()
        root_state = {
            "task": None, "cif": start["cif"], "pae": start["pae"],
            "sequence": roots[start_id].structure.sequence(start["binder"]),
            "fixed_hipae_mean": start["root_hipae_mean"], "pae_reduction": 0.0,
            "retained_hipae_fraction": 1.0, "retained_contact_fraction": 1.0, "ipsae": root_ipsae,
            "original_hipae_pairs": [
                {"binder_position": i + 1, "target_position": j + 1,
                 "root_pae": value.tolist(), "refold_pae": value.tolist(), "still_in_contact": True}
                for (i, j), value in zip(start["hipae_pairs"], root_pair_pae[start_id], strict=True)
            ],
        }
        paired = {
            "id": start_id, "target": start["target"], "round": args.round,
            "root_hipae_mean": start["root_hipae_mean"], "root_ipsae": root_ipsae,
            "root_cif": start["cif"], "root_pae": start["pae"],
            "hipae_contact_pairs": len(start["hipae_pairs"]),
            "hipae_mutable_positions": len(start["selected_positions"]),
        }
        paired["complete"] = start_id not in incomplete
        paired["counts"] = {}
        paired["accepted"] = {}
        paired["advanced"] = {}
        if args.max_mutations is not None:
            paired["max_mutations"] = args.max_mutations
        if args.lopae_top_k is not None:
            paired["lopae_top_k"] = args.lopae_top_k
        if args.fill_refold_budget:
            paired["fill_refold_budget"] = True
        if sampling:
            paired["sampling"] = sampling
        for arm in arms:
            results = [score for score in scores if score["id"] == start_id and score["arm"] == arm]
            paired["counts"][arm] = {
                "proposals": len(results),
                "duplicates": sum(score["status"] == "duplicate" for score in results),
                "insufficient_sites": sum(score["status"] == "insufficient_sites" for score in results),
                "scored": sum("eligible" in score for score in results),
                "eligible": sum(score.get("eligible", False) for score in results),
            }
            if args.fill_refold_budget:
                paired["counts"][arm].update(
                    draws=max(score["draw"] for score in results) + 1,
                    empty_masks=int(results[0]["fallback_contact_cutoff_A"] is not None),
                    raised_temperature=int(any(score["temperature"] > (args.temperature or 0.1)
                                               for score in results)),
                    reused=sum("reused_task" in score for score in results),
                )
            parent = previous.get(start_id, {}).get(arm, root_state)
            best = min(by_parent[(start_id, arm)], key=lambda r: (-r["pae_reduction"], r["slot"]),
                       default=None)
            advanced = best is not None and best["pae_reduction"] > parent["pae_reduction"]
            paired["advanced"][arm] = advanced
            paired["accepted"][arm] = best if advanced else parent
            paired[arm] = paired["accepted"][arm] if paired["accepted"][arm]["task"] else None
        if "hipae" in arms:
            paired["delta"] = _pae_advantage(paired, "hipae", "unrestricted")
        if paired["complete"]:
            by_target[start["target"]].append(paired)
        summary.append(paired)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "refold_scores.jsonl", scores)
    write_jsonl(output / "paired.jsonl", summary)
    with (output / "targets.csv").open("w", newline="") as handle:
        if "lopae" in arms:
            metrics = [_round_metrics(args.round, target, entries, arms)
                       for target, entries in sorted(by_target.items())]
            if metrics:
                writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
                writer.writeheader()
                writer.writerows(metrics)
            return 1 if incomplete and (args.required_host or args.round > 1) else 0
        writer = csv.writer(handle)
        writer.writerow(["target", "n", "wins", "ties", "losses", "median_pae_advantage_A",
                         "hipae_median_pae_reduction_A", "unrestricted_median_pae_reduction_A",
                         "hipae_median_original_hipae_contact_retention",
                         "unrestricted_median_original_hipae_contact_retention"])
        for target, entries in sorted(by_target.items()):
            deltas = [_pae_advantage(entry, "hipae", "unrestricted") for entry in entries]
            per_arm = [[entry["accepted"][arm] for entry in entries] for arm in ARMS]
            writer.writerow([target, len(deltas), sum(d > 0 for d in deltas),
                             sum(d == 0 for d in deltas), sum(d < 0 for d in deltas), median(deltas),
                             *(median(item["pae_reduction"] for item in arm) for arm in per_arm),
                             *(median(item["retained_hipae_fraction"] for item in arm) for arm in per_arm)])
    return 1 if incomplete and (args.required_host or args.round > 1) else 0


def summarize_rounds(args):
    if args.rounds < 1:
        raise ValueError("The number of rounds must be positive")
    arms = _arms(args)
    starts = {row["id"]: row for row in read_jsonl(args.manifest)}
    targets = sorted({row["target"] for row in starts.values()})
    target_ids = {target: {start_id for start_id, start in starts.items() if start["target"] == target}
                  for target in targets}
    directory = Path(args.rounds_dir)
    summary, trajectories = [], []
    earlier = {}
    budgets = set()
    for round_number in range(1, args.rounds + 1):
        round_entries = []
        for target in targets:
            result = directory / f"round-{round_number:02d}" / target / "scored" / "paired.jsonl"
            entries = read_jsonl(result)
            if (len(entries) != len(target_ids[target])
                    or {entry["id"] for entry in entries} != target_ids[target]
                    or any(not entry["complete"] or entry["round"] != round_number for entry in entries)):
                raise ValueError(f"Incomplete paired trajectory in {result}")
            for entry in entries:
                if set(entry["accepted"]) != set(arms):
                    raise ValueError(f"Unexpected comparison arms in {result}")
                budgets.add((entry.get("max_mutations"), entry.get("lopae_top_k"),
                             entry.get("fill_refold_budget", False),
                             json.dumps(entry.get("sampling"), sort_keys=True)))
                for arm in arms:
                    counts = entry["counts"][arm]
                    if (counts["proposals"] != SLOTS
                            or counts["scored"] + counts["duplicates"] + counts["insufficient_sites"] != SLOTS):
                        raise ValueError(f"Incomplete proposal allocation in {result}")
                    if entry.get("fill_refold_budget") and counts["scored"] != SLOTS:
                        raise ValueError(f"The actual refold budget was not filled in {result}")
                    previous = earlier.get((entry["id"], arm))
                    current = entry["accepted"][arm]
                    reduction = current["pae_reduction"]
                    if type(reduction) not in (int, float) or not isfinite(reduction):
                        raise ValueError(f"Invalid accepted PAE reduction for {entry['id']!r}, {arm} in {result}")
                    prior_reduction = previous["pae_reduction"] if previous else 0.0
                    if entry["advanced"][arm]:
                        expected_parent = previous["task"] if previous else None
                        if (current.get("parent_task") != expected_parent
                                or reduction <= prior_reduction):
                            raise ValueError(f"Accepted child does not improve its recorded parent in {result}")
                    elif (previous is None and current["task"] is not None) or (
                            previous is not None and current != previous):
                        raise ValueError(f"Recorded state changed without accepting a child in {result}")
                    earlier[(entry["id"], arm)] = current
                if "hipae" in arms and "delta" in entry:
                    cached = entry["delta"]
                    expected = _pae_advantage(entry, "hipae", "unrestricted")
                    if type(cached) not in (int, float) or cached != expected:
                        raise ValueError(f"Conflicting cached delta for {entry['id']!r} in {result}: "
                                         f"{cached!r}, expected {expected!r} from accepted PAE reductions")
            round_entries.extend(entries)
            summary.append(_round_metrics(round_number, target, entries, arms))
        trajectories.extend(round_entries)
        summary.append(_round_metrics(round_number, "all", round_entries, arms))
    if len(budgets) != 1:
        raise ValueError("Mutation cap or LoPAE rank cutoff changed between starts or rounds")
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "trajectories.jsonl", trajectories)
    with (output / "rounds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return 0


def _pae_advantage(entry, left_arm, right_arm):
    accepted = entry["accepted"]
    return accepted[left_arm]["pae_reduction"] - accepted[right_arm]["pae_reduction"]


def _round_metrics(round_number, target, entries, arms):
    summary = {"round": round_number, "target": target, "n": len(entries)}
    if "hipae" in arms:
        deltas = [_pae_advantage(entry, "hipae", "unrestricted") for entry in entries]
        summary.update(wins=sum(delta > 0 for delta in deltas), ties=sum(delta == 0 for delta in deltas),
                       losses=sum(delta < 0 for delta in deltas), median_pae_advantage_A=median(deltas))
    if entries[0].get("max_mutations") is not None:
        summary["max_mutations"] = entries[0]["max_mutations"]
    if entries[0].get("lopae_top_k") is not None:
        summary["lopae_top_k"] = entries[0]["lopae_top_k"]
    if entries[0].get("sampling"):
        summary.update(entries[0]["sampling"])
    if "lopae" in arms and "hipae" in arms:
        for arm in ("hipae", "unrestricted"):
            low_minus_other = [_pae_advantage(entry, "lopae", arm) for entry in entries]
            prefix = f"lopae_vs_{arm}"
            summary[f"{prefix}_wins"] = sum(delta > 0 for delta in low_minus_other)
            summary[f"{prefix}_ties"] = sum(delta == 0 for delta in low_minus_other)
            summary[f"{prefix}_losses"] = sum(delta < 0 for delta in low_minus_other)
            summary[f"{prefix}_median_pae_advantage_A"] = median(low_minus_other)
    for arm in arms:
        states = [entry["accepted"][arm] for entry in entries]
        summary[f"{arm}_median_pae_reduction_A"] = median(state["pae_reduction"] for state in states)
        summary[f"{arm}_median_original_hipae_contact_retention"] = median(
            state["retained_hipae_fraction"] for state in states
        )
        summary[f"{arm}_median_original_hipae_pairs_retained_and_improved"] = median(
            sum(pair["still_in_contact"] and sum(pair["refold_pae"]) < sum(pair["root_pae"])
                for pair in state["original_hipae_pairs"]) / len(state["original_hipae_pairs"])
            for state in states
        )
        summary[f"{arm}_advanced"] = sum(entry["advanced"][arm] for entry in entries)
        for key in ("proposals", "duplicates", "insufficient_sites", "scored", "eligible"):
            summary[f"{arm}_{key}"] = sum(entry["counts"][arm][key] for entry in entries)
        if entries[0].get("fill_refold_budget"):
            for key in ("draws", "empty_masks", "raised_temperature", "reused"):
                summary[f"{arm}_{key}"] = sum(entry["counts"][arm][key] for entry in entries)
    return summary
