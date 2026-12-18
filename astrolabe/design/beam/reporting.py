"""JSON projections of committed Beam decisions. Never reselect on export."""
from dataclasses import asdict

from ..branch_types import BranchingState


def beam_report(state: BranchingState, *, candidate_state=None) -> dict:
    generations = []
    for row in state.generations or ():
        entry = asdict(row)
        entry["frontier_ids"] = list(row.frontier_ids)
        entry["elitist_archive"] = [
            {"evaluation_id": identifier, "score": score}
            for identifier, score in row.elitist_archive
        ]
        generations.append(entry)
    return {
        "generations": generations,
        "best_score": state.best_score,
        "stagnant_generations": state.stagnant_generations,
        "stop_reason": state.stop_reason,
        "elitist_archive": [
            {"evaluation_id": item.id, "score": item.score, "eligible": item.eligible,
             **({"candidate": candidate_state(item)} if candidate_state else {"sequence": item.key})}
            for item in state.elitist_archive or ()
        ],
    }
