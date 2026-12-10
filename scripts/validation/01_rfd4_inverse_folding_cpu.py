"""CPU integration canary. See docs/rfd4_codesign.md for the two environments.

Use the real tmp15 input, configuration, model directory, AtomWorks and
Proteina Hydra config. Replace weight loading and inference only: the emitted
CIF is an edited fixture, not a model prediction.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def rejects(reason, call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except ValueError as error:
        if reason not in str(error):
            raise
    else:
        raise AssertionError(f"Expected rejection: {reason}")


def native(settings, payload):
    from atomworks.ml.conditions import C_CRD, C_SEQ
    import gemmi
    import numpy as np
    from rfproteina.proteina import Proteina
    from rfproteina.search.vanilla import resolve_inverse_folding_method
    from rfproteina.utils.structure_export import write_generated_structure_cif
    from astrolabe.mutators.wrappers import rfd4_worker as worker

    root = Path(payload["root"])
    req = payload["request"]
    aa = worker._annotated(root / "annotated_input.cif")
    protein = aa.chain_id == "A"
    ca = protein & (aa.atom_name == "CA")
    released = set(np.asarray(aa.res_id)[ca & ~C_SEQ.mask(aa)].tolist())
    assert len(released) == 55 and released == {x["position"] for x in req["plan"]["sequence_release"]}
    assert np.count_nonzero(ca & C_SEQ.mask(aa)) == 183
    assert np.count_nonzero(ca & C_CRD.mask(aa)) == 238
    assert np.array_equal(C_CRD.mask(aa), ~protein | np.isin(aa.atom_name, ["N", "CA", "C", "O"]))
    assert np.all(C_SEQ.mask(aa)[~protein]) and np.count_nonzero(~protein) == 43

    # Exercise independent masks and native scalar authoring on the normalized parent.
    from rfproteina.conditions import C_HB, HBondEnum, SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN
    variant = payload["selector_variant"]
    variant_dir = root / "selector-variant"
    variant_dir.mkdir()
    (variant_dir / req["source_file"]).write_bytes((root / req["source_file"]).read_bytes())
    worker.prepare({"root": str(variant_dir), "request": variant})
    conditioned = worker._annotated(variant_dir / "annotated_input.cif")
    protein = conditioned.chain_id == "A"
    bb = np.isin(conditioned.atom_name, ["N", "CA", "C", "O"])
    coordinate_mask = ~protein | (protein & (conditioned.res_id == 1) & ~bb)
    assert np.array_equal(C_CRD.mask(conditioned), coordinate_mask)
    assert np.all(C_SEQ.mask(conditioned)[protein & (conditioned.res_id == 1)])
    hb = C_HB.annotation(conditioned)
    assert set(conditioned.atom_name[(~protein) & (hb == HBondEnum.ACCEPTOR)]) == {"OB", "OC"}
    assert np.array_equal(hb == HBondEnum.DONOR, protein & (conditioned.res_id == 1) & (conditioned.atom_name == "N"))
    mutable = ~C_SEQ.mask(conditioned)
    for token, expected in (("CYS", 0.0), ("ALA", 0.25)):
        values = SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN[token].annotation(conditioned, default="generate")
        assert np.allclose(values[mutable], expected)
    assert np.isnan(SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN["PHE"].annotation(conditioned, default="generate")[mutable]).all()

    def sample(cfg, model):
        assert cfg.seed == req["seed"] and cfg.inputs == str(root / "annotated_input.cif")
        assert resolve_inverse_folding_method(cfg.generation.args) == "resampled_forward_marginal"
        assert cfg.generation.args.partial_t_backbone is None and cfg.generation.args.partial_t_latent is None
        output = Path(cfg.out_dir) / "inference_samples/mock_generated.cif"
        output.parent.mkdir(parents=True)
        # Use an actual legal substitution (site 5 LEU -> ALA); do not
        # introduce movement, output side-chain stubs, or synthetic scores.
        doc = gemmi.cif.read(str(root / req["source_file"]))
        table = doc.sole_block().find_mmcif_category("_atom_site.")
        for i in reversed(range(len(table))):
            row = table[i]
            if row["_atom_site.auth_asym_id"] == "A" and row["_atom_site.auth_seq_id"] == "5":
                if row["_atom_site.auth_atom_id"] not in {"N", "CA", "C", "O", "CB"}:
                    del table[i]
                else:
                    for k in ("label_comp_id", "auth_comp_id"):
                        row["_atom_site." + k] = "ALA"
        fixture = root / "edited-fixture.cif"
        doc.write_file(str(fixture))
        write_generated_structure_cif(worker._annotated(fixture), output)

    with patch.object(Proteina, "from_pretrained", return_value=object()) as loader, \
            patch("rfproteina.generate.run_generation", side_effect=sample):
        infer, _ = worker._load(settings)
        loader.assert_called_once_with(settings["model_dir"], local_files_only=True)
        rejects("mode differs", infer, {**payload, "request": {**req, "mode": "partial"}})
        result = infer(payload)
    for mode in ("partial", "inpaint"):
        generation = dict(settings["generation"], mode=mode)
        if mode == "partial":
            generation.update(partial_t_backbone=0.8, partial_t_latent=0.8)
        args = worker._compose({**settings, "generation": generation}).generation.args
        assert not args.inverse_folding and args.partial_t_backbone == (0.8 if mode == "partial" else None)
    checked = dict(payload, max_fixed_atom_rmsd=0.001)
    # Directly exercise the same validate operation as initial/cache readback.
    # Each negative control differs from the accepted fixture in just one respect.
    bad = root / "generated.cif"
    cases = [("CA", "A", "5", "Cartn_x", "50.0", "exceeds engineering gate"),
             ("OB", "B", "1", "Cartn_x", "50.0", "exceeds engineering gate"),
             ("CA", "A", "1", "label_asym_id", "X", "chain mapping")]
    for atom, chain, pos, col, value, error in cases:
        doc = gemmi.cif.read(result["structure_path"])
        table = doc.sole_block().find_mmcif_category("_atom_site.")
        row, = [r for r in table if (r["_atom_site.auth_atom_id"], r["_atom_site.auth_asym_id"],
                                     r["_atom_site.auth_seq_id"]) == (atom, chain, pos)]
        row["_atom_site." + col] = value
        doc.write_file(str(bad))
        rejects(error, worker.validate, checked)
        if col == "Cartn_x":
            measured = worker.validate(dict(checked, max_fixed_atom_rmsd=None))
            assert measured["fixed_atom_gate"] == "record_only" and measured["fixed_atom_max_displacement_angstrom"] > 0.001
    doc = gemmi.cif.read(result["structure_path"])
    doc.sole_block().init_loop("_chem_comp_bond.", [
        "comp_id", "atom_id_1", "atom_id_2", "pdbx_stereo_config",
    ]).add_row(["BLA", "CHA", "C4A", "E"])
    doc.write_file(str(bad))
    rejects("stereochemistry override", worker.validate, checked)
    # A valid canonical change outside the mask must fail on identity, not chemistry.
    changed = dict(req, plan={**req["plan"], "sequence_release": [
        x for x in req["plan"]["sequence_release"] if x["position"] != 5]})
    bad.write_bytes(Path(result["structure_path"]).read_bytes())
    rejects("changed a fixed identity", protected_output, worker, checked, changed)
    return result


def protected_output(worker, checked, changed):
    alternate = {**checked, "request": changed}
    try:
        worker.prepare(alternate)
        worker.validate(alternate)
    finally:
        worker.prepare(checked)


def journal_replay(cfg, mut, prepared, scores, original, directory):
    """Use the ordinary trajectory's real proposal call, close and reopen its store."""
    from types import SimpleNamespace
    from astrolabe.cli.argparser import parse_arguments
    from astrolabe.core.runtime_context import resolve_runtime_context
    from astrolabe.design.legacy import LegacyContext
    from astrolabe.design.trajectory_recovery import DurableTrajectory, TrajectoryRecoveryPolicy
    from astrolabe.design.types import History, key_for
    from astrolabe.mutators.proposal_batch import OrdinaryProposalBinding, OrdinaryProposalComputation

    args = parse_arguments(cfg, existing_run_dir=Path(directory), persist_config=False)
    resolve_runtime_context().runtime_resources.out_dir = directory
    binding = OrdinaryProposalBinding(1, "default", 0, 0, "rfd4", "rfd4", "proposal",
                                      tuple((c.protomer, c.sequence) for c in original[0].chains), (), None)
    for resume in (False, True):
        owner = DurableTrajectory(args, None, TrajectoryRecoveryPolicy("durable", resume))
        try:
            owner._ordinals = {}
            owner.stages = SimpleNamespace(all_oligos=("AB",))
            owner.context = LegacyContext()
            owner.system = owner.context.capture_candidate(assemblies=("AB",), data=owner.data).system
            def produce():
                if resume:
                    raise AssertionError("Cold replay issued a new sample")
                return OrdinaryProposalComputation(original, ())
            owner.runtime.preflight(owner.requirements)
            with owner.runtime.bind("canary", History(key_for(()), ())):
                result = owner.ordinary_proposal(binding, prepared, scores, mut, produce)
            request, generated = result.output
            assert request == mut.restore_prepared_request(prepared, str(scores.complex_paths["AB"]))
            assert generated.sequences == original[1].sequences
        finally:
            owner.close()
    return result.output


def run():
    from astrolabe.config.startup_validation import validate_startup_config
    from astrolabe.config.component_config import merge_component_config
    from astrolabe.config.config_merge import merge_configs
    from astrolabe.config.hydra_compose import _apply_override_config_file, _compose_hydra_config
    from astrolabe.core import global_config
    from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
    from astrolabe.evaluators.scores import ScoreArtifacts, Scores
    from astrolabe.mutators.rfd4 import RFD4Mutator, structure_sequences
    from astrolabe.mutators.rfd4_backend import validate_generation
    from astrolabe.mutators.rfd4_types import ChainSpec, sequence_release_sites
    from omegaconf import OmegaConf, open_dict

    # The case supplies an accepted coordinate source, not an evaluator prediction.
    source = Path(os.environ["ASTROLABE_RFD4_CANARY_INPUT"]).resolve()
    seq = structure_sequences(source, (ChainSpec("B", "B", "BLA", kind="ligand"),))
    base = _compose_hydra_config(config_dir=ROOT / "config", config_name="base", overrides=[])
    case = OmegaConf.create({
        "task_name": "tmp15_if_cpu", "out_dir": tempfile.gettempdir(), "ananas_path": None, "seed": 17, "exclude_AA": [], "skip_complex_poses": True,
        "types": {"A": "p", "B": "c"}, "seqs": {"A": seq["A"], "B": "+BLA"},
        "evaluator": {"enabled_aliases": ["parent"], "evaluator_terms": {
            "parent": {"_type": "generated_structure", "initial_structures": {"AB": str(source)}}}},
        "loss": {"loss_terms": {"fraction": {"_type": "sequence_residue_fraction",
                                             "included_protomers": "A", "residues": "A"}}},
        "stages": {"default": {"oligo": ["AB"], "evaluator": "parent", "weighted_score_expression": "fraction"}},
    })
    with open_dict(base):
        cfg = merge_configs(base, case)
    with open_dict(cfg):
        cfg = _apply_override_config_file(cfg, ROOT / "examples/01_rfd4_inverse_folding.overlay.yaml")
    validate_startup_config(cfg, require_inputs=True)
    options = OmegaConf.to_container(merge_component_config(cfg.mutator, ("rfd4",),
                                                            cfg.mutator.mutator_terms.rfd4), resolve=True)
    options.pop("_type")
    global_config.reset()
    state = global_config.design_state
    state.segment_manager = SegmentManager()
    for name in cfg.seqs:
        state.protomers[name] = Protomer(name, cfg.seqs[name], cfg.types[name])
    state.mutable_protomers["A"] = state.protomers["A"]
    global_config.current_run_state.mutation_num = cfg.stages.default.mutation_num
    global_config.mutation_policy.excluded_amino_acids = list(cfg.exclude_AA)
    scores = Scores(names=["AB"], artifacts=ScoreArtifacts(structures={"AB": source}))

    with tempfile.TemporaryDirectory(prefix="rfd4-canary-") as directory:
        options["cache_dir"] = directory
        mut = RFD4Mutator(**options)
        partial = RFD4Mutator(**{**options, "generation": {"mode": "partial", "partial_t_backbone": 0.8, "partial_t_latent": 0.8}})
        old = partial.prepare_generation(state.mutable_protomers, scores, {}, allocation=2)
        assert old.mode == "partial" and len(old.plan.mutable_sites) == 2
        assert partial.backend.generation["partial_t_backbone"] == 0.8
        assert validate_generation({"mode": "inpaint"})["mode"] == "inpaint"
        rejects("partial diffusion settings", validate_generation,
                {"mode": "inverse_folding", "partial_t_latent": 0.5})
        rejects("sequence_release", sequence_release_sites, "inverse_folding", {"B": [1]}, ["A"], {})
        prepared = json.loads(json.dumps(mut.prepare_native_mutation(state.mutable_protomers, scores,
                                                                      {"seed": cfg.seed})))
        restored = mut.restore_prepared_request(prepared, str(source))
        assert restored.seed == cfg.seed and restored.mode == "inverse_folding"
        assert len(restored.plan.mutable_sites) == 55 and len(restored.plan.fixed_backbone) == 238 and len(restored.plan.fixed_coordinates) == 1
        assert prepared["backend"]["model"]["model.safetensors"]
        bad = {**prepared, "request": {**prepared["request"], "mode": "partial"}}
        rejects("mode differs", mut.restore_prepared_request, bad, str(source))

        pocket = "interface(interface_distance=6, source='polymer', partner='ligand', side='source', backend='native')"
        variant = RFD4Mutator(**{**options, "position_selector": pocket, "fixed_backbone_selector": None,
                                 "fixed_sidechain_selector": "positions(1,chain='A')", "conditions": [
            {"name": "C_HB", "selector": "ligand_atoms(chain='B',names=['OB','OC'])", "value": "ACCEPTOR"},
            {"name": "C_HB", "selector": "positions(1,chain='A')", "atoms": ["N"], "value": "DONOR"},
            {"name": "C_SEQ_PROB_ALA", "selector": pocket, "value": 0.25},
        ]})
        global_config.mutation_policy.excluded_amino_acids = ["C"]
        dynamic = variant.prepare_generation(state.mutable_protomers, scores, {}, allocation=238)
        variant_record, _ = variant.backend._request(dynamic)
        global_config.mutation_policy.excluded_amino_acids = list(cfg.exclude_AA)
        assert len(dynamic.plan.mutable_sites) > 0 and not dynamic.plan.fixed_backbone
        import gemmi
        displaced = Path(directory) / "displaced-parent.cif"
        doc = gemmi.cif.read(str(source))
        for row in doc.sole_block().find_mmcif_category("_atom_site."):
            if row["_atom_site.label_asym_id"] == "B":
                row["_atom_site.Cartn_x"] = str(float(row["_atom_site.Cartn_x"]) + 100)
        doc.write_file(str(displaced))
        from astrolabe.mutators.utils import EmptyMutationSelection
        moved_scores = Scores(names=["AB"], artifacts=ScoreArtifacts(structures={"AB": displaced}))
        try:
            variant.prepare_generation(state.mutable_protomers, moved_scores, {}, allocation=238)
        except EmptyMutationSelection:
            pass
        else:
            raise AssertionError("Moved parent ligand must empty the 6 Å interface selector")

        class CpuClient:
            def __init__(self, name, factory, settings, **kw):
                assert factory == "astrolabe.mutators.wrappers.rfd4_worker:create_handler"
                self.settings, self.kw = settings, kw

            def request(self, payload):
                # Stand in for GPU transport only; the resident loader and
                # infer closure execute inside their installed native interpreter.
                env = {**os.environ, **self.kw["env"], "CUDA_VISIBLE_DEVICES": ""}
                proc = subprocess.run([self.kw["python_bin"], __file__, "--native"],
                                      cwd=self.kw["cwd"], env=env, check=True, text=True,
                                      input=json.dumps([self.settings, {**payload, "selector_variant": variant_record}]), stdout=subprocess.PIPE)
                return json.loads(proc.stdout.splitlines()[-1])

        with patch("astrolabe.runtime.model_execution.NativeModelClient", CpuClient):
            original = mut.generate_prepared(prepared)
            recovered = mut.generate_prepared(prepared)
        assert not original[1].cache_hit and recovered[1].cache_hit
        replay = journal_replay(cfg, mut, prepared, scores, original, directory)
        result = mut.apply_prepared_generation(replay, state.segment_manager)
        expected = list(cfg.seqs.A)
        expected[4] = "A"
        assert dict(result.generated.sequences) == {"A": "".join(expected), "B": "BLA"}
        manifest = json.loads(Path(result.generated.manifest_path).read_text())
        assert manifest["native_run"]["mode"] == "inverse_folding"
        assert manifest["validation"]["fixed_atom_max_displacement_angstrom"] == 0
        assert manifest["backend_config"]["model_dir"] == str(mut.backend.model_dir)
        assert manifest["request"]["cache_session"] == prepared["cache_session"]
        # Use an actual published proposal to exercise bootstrap -> accepted -> rejected.
        from types import SimpleNamespace
        from astrolabe.core.runtime_context import resolve_runtime_context
        from astrolabe.design.generated_structure import publish_generated_structure
        from astrolabe.design.native_mutation import finalize_mutation_stack
        source_mutator = RFD4Mutator(**options, bootstrap_structures={"AB": str(source)},
                                    structure_source="mutator.rfd4.structure")
        ctx = resolve_runtime_context()
        accepted = SimpleNamespace(last_accepted=0)
        ctx.components.decisions = accepted
        runtime = {"step": 1}
        assert source_mutator._parent_scores(scores, runtime, ctx).complex_paths["AB"] == source
        index = publish_generated_structure(result, Path(directory) / "parents", attempt="1:rfd4")
        publication = {"step": 1, "attempt": "1:rfd4", "index_path": str(index),
                       "request_digest": result.generated.request_digest,
                       "structure_digest": result.generated.structure_digest}
        runtime["generated_structure_records"] = {"AB": publication}
        finalize_mutation_stack(runtime, accepted=True)
        accepted.last_accepted = 1
        runtime.update(step=2, generated_structure_records={})
        finalize_mutation_stack(runtime, accepted=False)
        parent = source_mutator._parent_scores(scores, runtime, ctx)
        assert parent.complex_paths["AB"] == index.parent / "rfd4.generated.cif"
        assert scores.complex_paths["AB"] == source
        print("PASS tmp15: A 238 fixed backbones / 183 protected / 55 sequence-release; BLA 43 fixed atoms;"
              " seed 17; prepared JSON, native config, cache and cold journal replay, substitution and rejection controls")


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        sys.exit("Set CUDA_VISIBLE_DEVICES='' for the CPU canary")
    if sys.argv[1:] == ["--native"]:
        print(json.dumps(native(*json.load(sys.stdin))))
    else:
        run()
