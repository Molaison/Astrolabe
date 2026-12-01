# CPU trajectory with a position selector

## Sub-features

- Start a seed-17 Sequence/MCMC trajectory with one edit allowed at each proposal.
- Inspect the proposed sequence and the acceptance decision separately.

## How to get to it (user POV)

`astrolabe run --standalone CASE --overlay OVERLAY --no-chdir`, without `--dry-run` or `--proposal-only`. Use the same fixture and valid chain overlay as [selector preflight](task-config.md). The two scored steps are the starting sequence and one proposal; all weighted scores are zero and Metropolis acceptance is disabled.

## Driving it with PTY

Run [task and selector preflight](task-config.md#driving-it-with-pty) first to generate the overlay. Then run:

~~~bash
drive trajectory "$PY" -m astrolabe run --standalone "$CASE" --no-chdir \
    --overlay "$EVIDENCE/selector-chain.yaml" -- \
    "out_dir=$EVIDENCE/trajectory" "raw_model_results_dir=$SCRATCH/trajectory-raw" ananas_path=null
RUN="$EVIDENCE/trajectory/daily_task_control/001_run"
test -s "$RUN/config.yaml"
grep -F 'seed: 17' "$RUN/config.yaml"
grep -F 'positions("2-3", protomer="A") and not positions(3)' "$RUN/config.yaml"
# This control's public CSV has scalar fields and unquoted protein sequences.
awk -F, '
    NR == 1 {
        for (i = 1; i <= NF; i++) column[$i] = i
        if (!column["step"] || !column["accepted"] || !column["pA_sequence"] ||
            !column["weighted_score"]) exit 1
    }
    NR == 2 {
        start = $column["pA_sequence"]
        root_ok = ($column["step"] == 0 && $column["accepted"] == "True" &&
            $column["weighted_score"] == 0 && start == "ACDEFGHIKLMNPQRSTVWY")
    }
    NR == 3 {
        proposal = $column["pA_sequence"]
        proposal_ok = ($column["step"] == 1 && $column["accepted"] == "False" &&
            $column["weighted_score"] == 0 && length(proposal) == length(start) &&
            substr(proposal, 1, 1) == substr(start, 1, 1) &&
            substr(proposal, 2, 1) != substr(start, 2, 1) &&
            substr(proposal, 3) == substr(start, 3))
    }
    END { exit !(NR == 3 && root_ok && proposal_ok) }
' "$RUN/scores.csv"
grep -F 'Pipeline completed successfully' "$EVIDENCE/trajectory.pty"
~~~

The realized edit at A2 is inside the intended mask. Keep the saved config and the two score rows; rejection means that row did not replace the starting accepted sequence. A single sampled edit does not enumerate MCMC's eligible positions.

## Gotchas

- `ananas_path=null` disables an unused helper in this standalone CPU control; it does not replace a configured backend in a scientific run.
- This checks one edit/rejection and not convergence, protein structure, or a structure-driven selector. Do not require a particular replacement letter if the change legitimately alters sampling.
