"""CPU contract for TMP15-RF3Pocket.v1. Usage: script RESOLVED_YAML RETAINED_CIF EMPTY_OUT.

The production RF3 daemon runs its normal request parser. Only the weight-bearing
engine is replaced: inspect its native AtomArray and replay a retained CIF for
output-format validation. No inference, scoring comparison, or scheduler.
"""
import json
import os
from pathlib import Path
import shutil
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


class InspectAndReplay:
    def __init__(self, native):
        self.sampling = [native.transform_overrides["n_recycles"],
                         native.overrides["model"]["net"]["inference_sampler"]["num_timesteps"],
                         native.transform_overrides["diffusion_batch_size"]]
        self.seed = native.seed

    def run(self, inputs, out_dir, *, add_missing_atoms, **kwargs):
        from biotite.structure import BondType
        from biotite.structure.io.pdbx import CIFFile

        atoms = inputs.atom_array
        request = json.loads((out_dir / f"{inputs.example_id}__input.json").read_text())
        component = CIFFile.read(request["components"][1]["path"]).block
        atom_table = component["chem_comp_atom"]
        heavy = {name: elem for name, elem in zip(atom_table["atom_id"].as_array(),
                                                   atom_table["type_symbol"].as_array(), strict=True)
                 if elem != "H"}
        leaving = atom_table["pdbx_leaving_atom_flag"].as_array() == "Y"
        require(atom_table["atom_id"].as_array()[leaving].tolist() == ["HLNK"]
                and atom_table["type_symbol"].as_array()[leaving].tolist() == ["H"],
                "Worker component lost the declared ZBV leaving hydrogen")
        ligand = atoms[atoms.chain_id == "B"]
        require(len(heavy) == len(ligand) == 43 and set(ligand.res_name) == {"ZBV"}
                and dict(zip(ligand.atom_name, ligand.element, strict=True)) == heavy,
                "Native worker did not bind the 43 ZBV heavy atoms")

        table = component["chem_comp_bond"]
        edges = {}
        for a, b, order, aromatic in zip(*(table[k].as_array() for k in (
                "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag")), strict=True):
            if a in heavy and b in heavy:
                kind = {"SING": "SINGLE", "DOUB": "DOUBLE"}[order]
                edges[frozenset((a, b))] = BondType[("AROMATIC_" if aromatic == "Y" else "") + kind]
        observed = {frozenset((ligand.atom_name[i], ligand.atom_name[j])): k
                    for i, j, k in ligand.bonds.as_array()}
        require(observed == edges and len(edges) == 46, "Worker ZBV internal bond graph differs from CCD")

        def label(i):
            return f"{atoms.chain_id[i]}/{atoms.res_name[i]}/{atoms.res_id[i]}/{atoms.atom_name[i]}"

        links = [(sorted([label(i), label(j)]), int(k)) for i, j, k in atoms.bonds.as_array()
                 if atoms.chain_id[i] != atoms.chain_id[j]]
        require(links == [(["A/CYS/13/SG", "B/ZBV/1/CAB"], BondType.SINGLE)], "Wrong native interchain bond")
        require(self.sampling == [10, 50, 5] and self.seed == 20274993 and not add_missing_atoms, "Worker settings changed")
        proof = dict(ccd_leaving_atom="HLNK", native_heavy_atoms=len(heavy), internal_bonds=len(edges), interchain_bonds=links,
                     sampling=self.sampling, seed=self.seed, native_json=request["name"], add_missing_atoms=add_missing_atoms)
        (Path(os.environ["RF3_CCD_PREFLIGHT_OUT"]) / "worker.json").write_text(json.dumps(proof))
        shutil.copyfile(os.environ["RF3_CCD_REPLAY_CIF"], out_dir / f"{inputs.example_id}_model.cif")
        # No synthetic numerical fields. Only exercise the selected-coordinate reader.
        (out_dir / f"{inputs.example_id}_summary_confidences.json").write_text("{}")


def inspection_daemon():
    from astrolabe.evaluators.wrappers import rf3_daemon

    def loader(repo_path):
        # Insert the configured vendor paths by the production import route.
        native_cls = load_vendor(repo_path)
        # Exercise the real vendor constructor; never call initialize() (torch.load).
        return lambda **settings: InspectAndReplay(native_cls(**settings))

    load_vendor = rf3_daemon._load_rf3_inference_engine
    rf3_daemon._load_rf3_inference_engine = loader
    return rf3_daemon.main()


def rejects(label, message, action):
    try:
        action()
    except ValueError as exc:
        require(message in str(exc), f"{label}: unexpected refusal {exc}")
        print(f"PASS {label}: {exc}")
    else:
        raise RuntimeError(f"{label}: invalid input accepted")


def preflight(resolved, retained, out):
    from copy import deepcopy
    from dataclasses import replace

    import gemmi
    from omegaconf import OmegaConf
    from astrolabe.config.component_config import merge_component_config
    from astrolabe.evaluators.contract import EvaluationRequest
    from astrolabe.evaluators.rf3 import RoseTTAFold3Evaluator
    from astrolabe.evaluators.wrappers.rf3 import RF3RunnerService
    from astrolabe.runtime.pipeline_setup import prepare_pipeline_state, prepare_pipeline_math

    out.mkdir(parents=True, exist_ok=False)
    cfg = OmegaConf.load(resolved)
    cfg.out_dir = str(out)
    cfg.raw_model_results_dir = str(out / "raw")
    state = prepare_pipeline_state(cfg)
    _, _, folds = prepare_pipeline_math(cfg, state)
    fold = folds["AB"]
    condition, = fold.conditions
    bond = condition.value
    require(condition.required and (bond.first.as_triple(), bond.second.as_triple())
            == (("A", 13, "SG"), ("B", 1, "CAB")), "Startup lost the required tmp15 bond")
    require(fold.user_ccd == state.runtime_context.nonstandard_residues.custom_ccd
            and fold.user_ccd and list(fold.ligands[0].ccd_ids) == ["ZBV"], "Startup lost ZBV")
    print("PASS startup: ligand alias -> folding input USER_CCD, required Cys13 SG--ZBV CAB")
    bad = deepcopy(cfg)
    bad.out_dir = str(out / "bad-startup")
    Path(bad.out_dir).mkdir()
    bad.evaluator.rf3.fixed_ligands.B.ccd_id = "BAD"

    def bad_startup():
        prepare_pipeline_math(bad, prepare_pipeline_state(bad, apply_initialization=False))

    rejects("wrong configured override", "RF3=rf3", bad_startup)
    settings = merge_component_config(cfg.evaluator, "rf3", cfg.evaluator.evaluator_terms.RF3, family="evaluator")
    runner = RF3RunnerService(settings)
    runner.daemon_script_path = Path(__file__).resolve()
    evaluator = RoseTTAFold3Evaluator(runner, out / "rf3", settings)
    replay = out / "replay.cif"
    shutil.copyfile(retained, replay)
    os.environ.update(RF3_CCD_PREFLIGHT_OUT=str(out), RF3_CCD_REPLAY_CIF=str(replay.resolve()))

    def evaluate(folding_input):
        return evaluator.evaluate_core(EvaluationRequest({"AB": folding_input}, {"step": 0}))

    try:
        block = gemmi.cif.read_string(fold.user_ccd).sole_block()
        block.find_values("_chem_comp_bond.value_order")[0] = "TRIP"
        rejects("different same-ID chemistry", "differs from USER_CCD", lambda: evaluate(
            replace(fold, user_ccd=block.as_string())))
        for end, name in [("first", "BAD_SG"), ("second", "BAD_CAB")]:
            altered = replace(bond, **{end: replace(getattr(bond, end), atom_name=name)})
            rejects("missing endpoint " + name, "bond endpoint", lambda: evaluate(
                replace(fold, conditions=(replace(condition, value=altered),))))
        result = evaluate(fold)
        broken = gemmi.cif.read(str(replay))
        broken.sole_block().find_values("_struct_conn.ptnr2_label_atom_id")[0] = "NOT_CAB"
        broken.write_file(str(replay))
        rejects("missing native output bond", "Missing RF3 output covalent bond", lambda: evaluate(fold))
    finally:
        runner.shutdown()
    require([r.status for r in result.condition_receipts] == ["projected"], "Missing condition receipt")
    canonical = gemmi.cif.read(str(result.scores.complex_paths["AB"])).sole_block()
    require(canonical.get_mmcif_category("_struct_conn.") ==
            gemmi.cif.read(str(retained)).sole_block().get_mmcif_category("_struct_conn."),
            "Canonical CIF lost native struct_conn")
    print("PASS worker:", (out / "worker.json").read_text())
    print("PASS replay: retained CIF -> canonical CIF; native struct_conn preserved; no model inference")


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Requires CUDA_VISIBLE_DEVICES=''")
    if len(sys.argv) == 1 and "RF3_CCD_PREFLIGHT_OUT" in os.environ:
        sys.exit(inspection_daemon())
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    preflight(*map(Path, sys.argv[1:]))
