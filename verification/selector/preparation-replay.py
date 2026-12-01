"""Replay archived coordinates through Mutator masks and standard confidence Loss."""

import argparse
import json
import platform
from collections import Counter
from functools import wraps
from pathlib import Path
from shutil import copyfile
from statistics import median
from time import perf_counter

import biotite
import gemmi
import numpy as np
import scipy

from astrolabe.core import global_config
from astrolabe.core.folding_input import Input, ProteinChain
from astrolabe.core.protomer_config_parser import Protomer, SegmentManager
from astrolabe.evaluators.evidence import attach_evaluation_records, observe_evaluation_inputs
from astrolabe.evaluators.utils import StandardScores
from astrolabe.losses.base import LossEngine
from astrolabe.mutators.utils import prepare_exclude_sites
from astrolabe.selectors import interface_energy
from astrolabe.selectors.selection import SelectionContext
from astrolabe.selectors.structure import CoordinateAnalysis
from astrolabe.selectors.utils import select


STATE = "ABCDEF"
MEMBERS = ("A", "B", "D")
GROUP = tuple("chain:" + chain for chain in MEMBERS)
CONTACT = f"interface(4.0, source={GROUP!r}, partner={GROUP!r}, side='both', backend='native')"
SASA = (f"interface(mode='buried_sasa', source={GROUP!r}, partner={GROUP!r}, "
        "side='both', buried_sasa_cutoff=10.0, backend='biotite')")
ENERGY = ("positions(1, chain='A') | "
          "interface_energy(term='fa_ljrep', source='chain:A', partner='chain:D', "
          "min_energy=0.1, side='source', backend='tmol')")
PRODUCER = "Archived1BRS"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def py_floats(values):
    return {f"{site.chain}:{site.position}": float(value).hex()
            for site, value in values.items()}


def trace():
    """Observe real native preparations without changing their inputs or outputs."""
    calls = Counter()

    def wrap(owner, name, describe=lambda _: ""):
        original = getattr(owner, name)

        @wraps(original)
        def observed(*args, **kwargs):
            calls[name + describe(args)] += 1
            return original(*args, **kwargs)

        setattr(owner, name, observed)

    wrap(gemmi, "read_structure")
    wrap(gemmi, "read_structure_string")
    wrap(CoordinateAnalysis, "_read_atoms", lambda args: ":" + args[1].name)
    for name, describe in (
        ("_build_tree", lambda args: ":" + args[1].name),
        ("_query_distances", lambda args: ":" + args[1].name + args[2].name),
        ("_calculate_sasa", lambda args: ":" + "".join(chain for _, chain in args[1])),
    ):
        if hasattr(CoordinateAnalysis, name):
            wrap(CoordinateAnalysis, name, describe)
    wrap(interface_energy, "tmol_pose")
    wrap(interface_energy, "tmol_term")
    return calls


class Replay:
    def __init__(self, baseline, changed, output, expressions):
        self.baseline = baseline
        self.changed = changed
        self.output = output
        self.published = output / "published.cif"
        directly = SelectionContext.from_structures({STATE: baseline})
        self.sequences = {chain.name: chain.sequence for chain in directly.chains}
        require(sorted(self.sequences) == list(STATE), f"unexpected chains: {self.sequences.keys()}")
        self.expressions = expressions
        self.dispatch = observe_evaluation_inputs({
            STATE: Input(
                name=STATE, rng_seeds=(),
                chains=[ProteinChain(id=chain, sequence=sequence, ptms=())
                        for chain, sequence in self.sequences.items()],
            )
        })
        self.axis = tuple((chain, position)
                          for chain, sequence in self.sequences.items()
                          for position in range(1, len(sequence) + 1))
        self.invocation = 0

    def start(self):
        global_config.reset()
        global_config.init_const("segments", {})
        global_config.init_const("segment_manager", SegmentManager())
        global_config.init_const("named_files", {})
        global_config.init_const("per_residue_scores", {})
        self.protomers = {chain: Protomer(chain, sequence, "p")
                          for chain, sequence in self.sequences.items()}
        global_config.init_const("protomers", self.protomers)
        self.runtime = global_config.build_runtime_context()
        self.engine = LossEngine(self.effective_config()["loss"], runtime_context=self.runtime)
        self.engine.setup(weighted_score_expression="selector_0", early_stopping=None,
                          acceptance_threshold=None)

    def effective_config(self):
        return {
            "mutator_position_selector": {"identity": "chain", "expression": self.expressions[0]},
            "loss": {"loss_terms": {
                f"selector_{i}": {"_type": "plddt", "selector": {
                    "identity": "complex", "source": "evaluation", "expression": expression
                }}
                for i, expression in enumerate(self.expressions)
            }},
        }

    def result(self, path=None, *, recorded=True, alias=PRODUCER, ambiguous=False):
        self.invocation += 1
        path = self.published if path is None else path
        # These deterministic fixture values exercise the genuine Loss score
        # axis; they are not pLDDT predictions for the archived coordinates.
        score = StandardScores(
            names=[STATE], complex_paths={STATE: path},
            plddt={STATE: np.linspace(0.05, 0.95, len(self.axis), dtype=np.float32)},
        )
        score.residue_order = {STATE: self.axis}
        if ambiguous:
            score.candidate_scores = [StandardScores(names=[STATE], complex_paths={STATE: path}, plddt={})]
        if recorded:
            attach_evaluation_records(
                score, self.dispatch, invocation_id=self.invocation, step=self.invocation,
                committed_stage="selector-replay", execution_stage="selector-replay", backend_alias=alias,
            )
        return score

    def consume(self, result):
        mask = prepare_exclude_sites(
            self.effective_config()["mutator_position_selector"], result, self.protomers,
            fallback_to_all_mutable_if_selector_empty=False,
        )
        _, score_context = self.engine.compute_loss(result, {})
        return {"mutable_1based": {
            chain: [position for position in range(1, len(self.sequences[chain]) + 1)
                    if position - 1 not in mask[chain]]
            for chain in STATE
        }, "loss_float_bits": {name: float(value).hex() for name, value in score_context[STATE].items()}}

    def context(self, score, *, cold=False):
        preparation = None if cold else getattr(self.runtime, "selector_preparation", None)
        kwargs = {} if preparation is None else {"preparation": preparation}
        return SelectionContext.from_evaluation(score, self.protomers, **kwargs)

    def details(self, context, backend):
        chains = {name: context.by_chain[STATE, name] for name in MEMBERS}
        selected = [
            sorted(f"{site.chain}:{site.position}"
                   for site in select(expression, context, identity="complex", ligand_atoms=False).sites)
            for expression in self.expressions
        ]
        coordinate = context.coordinates
        if backend == "tmol":
            return {
                "picked": selected,
                "fa_ljrep": py_floats(coordinate.interface_energy(
                    (chains["A"],), (chains["D"],), term="fa_ljrep", side="source",
                )),
            }
        data = {
            "picked": selected,
            "minimum_distance": {
                left + right: py_floats(coordinate._nearest_sites(
                    chains[left], chains[right], "heavy_atom", (None, None),
                ))
                for left in MEMBERS for right in MEMBERS if left != right
            },
            "sasa": {
                "".join(group): py_floats(coordinate.sasa(tuple(chains[name] for name in group)))
                for group in ("A", "B", "D", "AB", "AD", "BD")
            },
        }
        return data

    def variants(self):
        document = gemmi.cif.read_file(str(self.baseline))
        block = document.sole_block()
        columns = ["label_comp_id", "auth_comp_id", "auth_asym_id", "auth_seq_id", "group_PDB"]
        rows = block.find("_atom_site.", columns)
        first = next(row[3] for row in rows if row[2] == "D" and row[4] == "ATOM")
        for row in rows:
            if row[2] == "D" and row[3] == first:
                row[3] = str(int(first) + 1000)
        topology = self.output / "topology.cif"
        document.write_file(str(topology))
        renamed = str(int(first) + 1000)
        for row in rows:
            if row[2] == "D" and row[3] == renamed:
                name = "GLY" if row[0] != "GLY" else "ALA"
                row[0] = row[1] = name
        sequence_mismatch = self.output / "sequence-mismatch.cif"
        document.write_file(str(sequence_mismatch))
        return topology, sequence_mismatch, int(first), int(renamed)

    def observe(self, backend):
        calls = trace()
        self.start()
        report = {}

        def record(name, score):
            calls.clear()
            values = self.consume(score)
            report[name] = {"work": dict(sorted(calls.items())), "output": values}
            return values

        copyfile(self.baseline, self.published)
        original = self.result()
        initial = record("original", original)
        same = record("same_bytes", self.result())
        require(initial == same, "same input changed masks or Loss")
        require(initial == record("same_bytes_other_path", self.result(self.baseline)),
                "same bytes at another path changed the output")
        held = self.context(original)
        initial_details = self.details(held, backend)
        # Bind an older context to just A. Prepare B/D or a TMol term only
        # after publication of the new candidate at the same path.
        partial = self.context(original)
        partial.coordinates.atoms(partial.by_chain[STATE, "A"])
        copyfile(self.changed, self.published)
        moved = self.result()
        shifted = record("D_moved_same_path", moved)
        require(initial != shifted, "D displacement did not change observed masks/score")
        cold_changed = record("D_moved_full", self.result(recorded=False))
        require(shifted == cold_changed, "consumer results differ from changed full preparation")
        fresh = self.context(moved)
        changed_details = self.details(fresh, backend)
        require(changed_details == self.details(self.context(moved, cold=True), backend),
                "changed continuous values or masks differ bit-for-bit")
        require(initial_details == self.details(held, backend), "second candidate changed first candidate")
        report["continuous_initial"] = initial_details
        report["continuous_D_moved"] = changed_details
        frozen = initial_details == self.details(partial, backend)
        report["partial_context_still_reads_original"] = frozen
        if backend == "geometry" or hasattr(self.runtime, "selector_preparation"):
            require(frozen, "held context rebuilt from the overwritten path")
        if backend == "geometry":
            topology, mismatch, label, new_label = self.variants()
            # Compare the topology against its original coordinates, not against moved D.
            record("original_before_topology", self.result(self.baseline))
            changed_topology = self.result(topology)
            top = record("D_renumbered", changed_topology)
            require(top == record("D_renumbered_full", self.result(topology, recorded=False)),
                    "renumbered poses produced different consumer output")
            top_context = self.context(changed_topology)
            top_atoms = top_context.coordinates.atoms(top_context.by_chain[STATE, "D"])
            require(top_atoms.residue_labels[top_context.by_chain[STATE, "D"].site(1)][1] == new_label,
                    "D author numbering cached the old residue label")
            require(held.coordinates.atoms(held.by_chain[STATE, "D"]).residue_labels[
                held.by_chain[STATE, "D"].site(1)][1] == label, "held D label overwritten")
            require(self.details(top_context, backend) == self.details(
                self.context(changed_topology, cold=True), backend), "topology rebuild not exact")
            for recorded in (True, False):
                try:
                    self.consume(self.result(mismatch, recorded=recorded))
                except ValueError as error:
                    require("do not match the declared sequence" in str(error), str(error))
                    report[f"sequence_mismatch_recorded_{recorded}"] = str(error)
                else:
                    raise RuntimeError("coordinate/declaration mismatch was accepted")
            require(initial == record("unverified_group_same_path", self.result(self.baseline, ambiguous=True)),
                    "fallback for unknown candidate identity changed output")
            require(initial == record("different_producer", self.result(self.baseline, alias="Other1BRS")),
                    "different producer changed geometry")
            if hasattr(self.runtime, "selector_preparation"):
                for comparison in ("same_bytes", "same_bytes_other_path"):
                    require(not report[comparison]["work"], "identical coordinates still prepared geometry")
                expected_increment = {
                    "read_structure_string": 1, "_read_atoms:D": 1, "_build_tree:D": 1,
                    "_query_distances:AD": 1, "_query_distances:DA": 1,
                    "_query_distances:BD": 1, "_query_distances:DB": 1,
                    "_calculate_sasa:AD": 1, "_calculate_sasa:BD": 1, "_calculate_sasa:D": 1,
                }
                for comparison in ("D_moved_same_path", "D_renumbered"):
                    require(report[comparison]["work"] == expected_increment, report[comparison]["work"])
                require(report["unverified_group_same_path"]["work"] == report["D_moved_full"]["work"],
                        "unverified group entered the canonical preparation")
                require(report["different_producer"]["work"] == report["original"]["work"],
                        "unrelated producer entered the original preparation")
        return report

    def measure(self, repetitions):
        self.start()
        self.consume(self.result(self.baseline, recorded=False))
        results = {name: [] for name in ("first", "same_bytes", "D_moved_same_path", "D_moved_full")}
        for index in range(repetitions):
            self.start()
            copyfile(self.baseline, self.published)

            def measured(key, recorded=True):
                start = perf_counter()
                result = self.consume(self.result(recorded=recorded))
                results[key].append((perf_counter() - start) * 1000)
                return result

            first = measured("first")
            require(measured("same_bytes") == first, "same bytes differed")
            copyfile(self.changed, self.published)
            order = ("D_moved_same_path", "D_moved_full")
            if index % 2:
                order = order[::-1]
            different = [measured(key, recorded=not key.endswith("full")) for key in order]
            require(different[0] == different[1] != first, "changed geometry not equivalent")
        return {name: {"median_ms": median(times), "ms": times} for name, times in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("shifted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("geometry", "tmol"), default="geometry")
    parser.add_argument("--measure", type=int, metavar="REPETITIONS")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expressions = [CONTACT, SASA] if args.backend == "geometry" else [ENERGY]
    replay = Replay(args.baseline, args.shifted, args.output, expressions)
    report = {
        "versions": {"python": platform.python_version(), "gemmi": gemmi.__version__,
                     "scipy": scipy.__version__, "biotite": biotite.__version__},
        "inputs": {"baseline": str(args.baseline), "shifted": str(args.shifted), "sequences": replay.sequences},
        "effective_config": replay.effective_config(),
        "results": replay.measure(args.measure) if args.measure else replay.observe(args.backend),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
