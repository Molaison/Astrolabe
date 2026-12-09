"""Drive the real Trial with evaluator: [] and retained vdM geometry.

This control exercises dispatch and parent changes without folding. It does not
generate new coordinates or replace either the Mutator or the Decision.
"""

import argparse
import json
from pathlib import Path

from astrolabe.cli.main import main
from astrolabe.core import global_config
from astrolabe.core.folding_input import Ligand
from astrolabe.design import native_core_prediction
from astrolabe.mutators.vdm import _structure_sequences


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--sequence-only-candidates", action="store_true",
                        help="Attach retained coordinates only to the root; use with reject-only Trial controls.")
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    reference = options.reference.resolve(strict=True)
    evaluate_source = native_core_prediction.evaluate_candidate_source

    def intake_source(source, request, *, step):
        scores = evaluate_source(source, request, step=step)
        if source is not None:
            return scores
        inputs = request.inputs
        assembly, = inputs
        if step and options.sequence_only_candidates:
            return scores
        if step:
            receipt = Path(global_config.runtime_resources.out_dir) / "proposal_steps" / f"step-{step:06d}.json"
            placement = json.loads(receipt.read_text())["candidate"]["structures"]["ph_placement"]
            path = Path(placement["path"])
        else:
            path = reference
        ccd = {str(chain.id): chain.ccd_ids[0] for chain in inputs[assembly].chains
               if isinstance(chain, Ligand) and chain.ccd_ids and len(chain.ccd_ids) == 1}
        observed, _, _ = _structure_sequences(path, fixed_ccd_chains=ccd)
        expected = {str(chain.id): str(chain.sequence) for chain in inputs[assembly].protein_chains}
        if observed != expected:
            raise RuntimeError("Intake control received geometry for a different sequence")
        scores.artifacts.structures = {assembly: path}
        return scores

    native_core_prediction.evaluate_candidate_source = intake_source
    return main(options.native_args[1:] if options.native_args[:1] == ["--"] else options.native_args)


if __name__ == "__main__":
    raise SystemExit(run())
