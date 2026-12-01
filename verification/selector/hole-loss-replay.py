"""Replay the archived native HOLE inputs through select() and LossEngine."""
from argparse import ArgumentParser
import io
import json
import logging
from pathlib import Path

from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
import numpy as np

from astrolabe.core import global_config
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.evaluators.utils import StandardScores
from astrolabe.losses.base import LossEngine
from astrolabe.losses.channel_hole import load_channel_scan_summary
from astrolabe.selectors.selection import SelectionContext
from astrolabe.selectors.utils import select

ASSEMBLY = "AB"
ACTIVATION = "pore_bottleneck_activation_index"
LOSS_ALIAS = "channel_confidence"
LOSS_EXPRESSION = f"{ASSEMBLY}.{LOSS_ALIAS}"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive_log", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--reuse-native-scan", action="store_true",
                        help="reuse the same bound native scan from a previous replay in this scratch")
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=args.reuse_native_scan)
    with args.archive_log.open(encoding="utf-8") as handle:
        input_receipt = json.loads(handle.readline())
    if input_receipt["case"] != "effective-input":
        raise ValueError("Expected the existing HOLE replay's effective-input receipt")

    reference = Path(input_receipt["structure"])
    # This receipt's first public scan used an unmodified copy of the
    # reference as the current conformer. The earlier replay later edited
    # its sample.pdb; use the verified original path instead.
    current = reference.resolve(strict=True)
    archived_spheres = Path(input_receipt["reference_spheres"])
    spheres = scratch / archived_spheres.name
    original_spheres = archived_spheres.read_bytes()
    if args.reuse_native_scan:
        if spheres.read_bytes() != original_spheres:
            raise ValueError("Scratch sphere reference no longer matches the archived input")
    else:
        spheres.write_bytes(original_spheres)

    pdb = PDBParser(QUIET=True).get_structure("archive", current)[0]
    sequence = "".join(seq1(residue.resname) for residue in pdb["A"] if residue.id[0] == " ")
    ligand, = pdb["B"].get_residues()
    step = 0
    raw = scratch / "raw"

    def scan_mtimes():
        scan_root = raw / "channel_hole" / f"step_{step:03d}_{ASSEMBLY}" / "selector-scans"
        return {path: path.stat().st_mtime_ns for path in scan_root.glob("*/scan_summary.tsv")}

    previous_scan = scan_mtimes()
    if args.reuse_native_scan and len(previous_scan) != 1:
        raise ValueError("A reused run needs exactly one existing bound scan")

    for name, value in {
        "segments": {}, "named_files": {}, "segment_manager": SegmentManager(),
        "raw_model_results_dir": raw, "out_dir": scratch,
    }.items():
        global_config.init_const(name, value)
    protomers = {"A": Protomer("A", sequence, "p"), "B": Protomer("B", ligand.resname, "c")}
    global_config.init_const("protomers", protomers)
    global_config.set_variable("step", step)
    global_config.set_variable(ACTIVATION, 0)

    # Use a gradient solely to make changes in the real selected sites
    # observable; this is not an archived confidence observation.
    confidence = np.arange(1, len(sequence) + 1, dtype=float) / len(sequence)
    scores = StandardScores([ASSEMBLY], {ASSEMBLY: [confidence]}, {ASSEMBLY: current})
    scores.residue_order = {ASSEMBLY: tuple(("A", pos) for pos in range(1, len(sequence) + 1))}
    runtime = global_config.build_runtime_context()
    selection = SelectionContext.from_evaluation(
        scores, protomers, preparation=runtime.selector_preparation,
    )

    common = (
        f"reference_structure_path={str(reference)!r}, reference_spheres_path={str(spheres)!r}, "
        "alignment_chains='A', surface_gap_max=1.5, "
        f"hole_executable={input_receipt['executable']!r}, hole_radius_file={input_receipt['radius']!r}"
    )
    selectors = {
        "bottleneck": (
            f"positions('1-{len(sequence)}', chain='A') & "
            f"pore_bottleneck({common}, region_offset_source='activation', region_stride=2, "
            "bottleneck_region_gap=3, min_radius_window=0.05, target_min_radius=1.2, top_n=9999)"
        ),
        "membrane": f"membrane(region='pore', {common})",
        "legacy_surface": f"hole_surface({common})",
    }
    selectors = {label: {"expression": value, "identity": "chain"}
                 for label, value in selectors.items()}
    unexpected = []

    def report(case, details, ok=True):
        print(json.dumps({"case": case, **details, "as_expected": bool(ok)}, sort_keys=True), flush=True)
        if not ok:
            unexpected.append(case)

    def make_engine(selector):
        engine = LossEngine(
            {"loss_terms": {LOSS_ALIAS: {"_type": "plddt", "selector": selector}}},
            runtime_context=runtime,
        )
        engine.setup(LOSS_EXPRESSION, None, None, active_loss_terms=[LOSS_ALIAS])
        return engine

    report("effective-input", {
        "current": str(current), "source": str(args.archive_log), "reference_spheres": str(archived_spheres),
        "selectors": selectors, "step": step, "run_id": runtime.run_id, "polymer_positions": len(sequence),
    })
    engine = make_engine(selectors["bottleneck"])
    by_activation = []
    for activation in (0, 1, 0):
        global_config.set_variable(ACTIVATION, activation)
        sites = select(selectors["bottleneck"], selection, ligand_atoms=False).sites
        positions = sorted(site.position for site in sites if site.complex == ASSEMBLY and site.chain == "A")
        if not positions:
            raise RuntimeError(f"Fixture has no selected pore residues at activation {activation}")
        direct = float(np.mean(confidence[np.array(positions) - 1]))
        fresh = engine.score_context_for_expressions(scores, [LOSS_EXPRESSION])[ASSEMBLY][LOSS_ALIAS]
        ordinary = engine.score_context(scores)[ASSEMBLY][LOSS_ALIAS]
        public_score = engine.eval_score(scores, LOSS_EXPRESSION)
        by_activation.append((positions, direct))
        report("activation", {
            "activation": activation, "positions": positions, "selector_mean": direct,
            "fresh": fresh, "ordinary": ordinary, "eval_score": public_score,
        }, np.allclose([fresh, ordinary, public_score], direct, rtol=0, atol=1e-12))

    report("activation changes the native mask", {"changed": by_activation[0][0] != by_activation[1][0]},
           by_activation[0] == by_activation[2] and by_activation[0][0] != by_activation[1][0]
           and not np.isclose(by_activation[0][1], by_activation[1][1]))

    recorded = scan_mtimes()
    if len(recorded) != 1:
        raise RuntimeError(f"Expected one bound native scan, found {list(recorded)}")
    summary, = recorded
    rows = load_channel_scan_summary(summary)
    native = summary.parent / rows[0]["scan_id"] / f"{rows[0]['scan_id']}.hole.txt"
    report("native scan", {"summary": str(summary), "native": str(native), "rows": len(rows),
                          "reused_from_previous_replay": previous_scan == recorded},
           len(rows) == 9 and all(row["status"] == "ok" for row in rows)
           and (not args.reuse_native_scan or previous_scan == recorded)
           and "HOLE release 2.2.005" in native.read_text(encoding="utf-8"))

    def invalid_reference_result(call):
        try:
            return float(call())
        except ValueError as exc:
            if "No sphere records found" not in str(exc):
                raise
            return "No sphere records found"

    for label, selector in selectors.items():
        engine = make_engine(selector)
        warm = float(engine.eval_score(scores, LOSS_EXPRESSION))
        try:
            # Same configured path, but no longer a valid sphere reference.
            # The scope is the scratch copy, not the archived native input.
            spheres.write_text("END\n", encoding="utf-8")
            direct = invalid_reference_result(
                lambda: len(select(selector, selection, ligand_atoms=False).sites),
            )
            fresh = invalid_reference_result(lambda: engine.score_context_for_expressions(
                scores, [LOSS_EXPRESSION],
            )[ASSEMBLY][LOSS_ALIAS])
            ordinary = invalid_reference_result(lambda: engine.eval_score(scores, LOSS_EXPRESSION))
        finally:
            spheres.write_bytes(original_spheres)
        restored = float(engine.eval_score(scores, LOSS_EXPRESSION))
        report("same-reference-path replacement", {
            "selector": label, "warm": warm, "restored": restored,
            "public_select": direct, "fresh": fresh, "ordinary": ordinary,
        }, direct == fresh == ordinary == "No sphere records found" and restored == warm)

    # A configured but unselected HOLE term must not disable the memo.
    plain = "position_confidence"
    plain_engine = LossEngine({"loss_terms": {
        LOSS_ALIAS: {"_type": "plddt", "selector": selectors["bottleneck"]},
        plain: {"_type": "plddt", "selector": {
            "expression": "positions(1, chain='A')", "identity": "chain",
        }},
    }}, runtime_context=runtime)
    plain_engine.setup(f"{ASSEMBLY}.{plain}", None, None, active_loss_terms=[plain])
    logger = logging.getLogger("astrolabe.losses.base")
    log = io.StringIO()
    handler = logging.StreamHandler(log)
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        values = [float(plain_engine.eval_score(scores, f"{ASSEMBLY}.{plain}")) for _ in range(2)]
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    dispatches = sum("event=span_start " in line and f"component=loss alias={plain} " in line
                     for line in log.getvalue().splitlines())
    report("non-HOLE selection retains score memo", {"values": values, "dispatches": dispatches},
           values == [confidence[0]] * 2 and dispatches == 1)
    report("verified native scan stayed reusable", {"summary_count": len(scan_mtimes())},
           recorded == scan_mtimes())

    if unexpected:
        raise SystemExit("Unverified LossEngine result: " + "; ".join(unexpected))


if __name__ == "__main__":
    main()
