# CPU mutator proposal batch

## Sub-features

- Ask MCMC for four candidates from one evaluated Sequence base.
- Inspect the request receipt, candidate edits and budget independently of the trajectory acceptance path.

## How to get to it (user POV)

`astrolabe run --standalone CASE --proposal-only` with `mutator.proposal_batch` configured. Use the same Sequence/MCMC fixture and chain overlay as [task and selector preflight](task-config.md). See the [proposal batch contract](../../../../docs/architecture_convergence.md#mutator-daemon-proposal-batch-v1).

## Driving it with PTY

Run [task and selector preflight](task-config.md#driving-it-with-pty) first to generate the overlay. This route also needs a prepared Python with ProDy and PyTorch; neither model weights nor a GPU are needed. Run the isolated batch:

~~~bash
drive proposal-deps "$PY" -c 'import prody, torch; print("ProDy", prody.__version__, "PyTorch", torch.__version__)'
cp "$EVIDENCE/selector-chain.yaml" "$EVIDENCE/proposal-overlay.yaml"
cat >> "$EVIDENCE/proposal-overlay.yaml" <<'YAML'
  proposal_batch:
    count: 4
YAML
drive proposal "$PY" -m astrolabe run --standalone "$CASE" --no-chdir \
    --overlay "$EVIDENCE/proposal-overlay.yaml" --proposal-only -- \
    "out_dir=$EVIDENCE/proposal" "raw_model_results_dir=$SCRATCH/proposal-raw" \
    ananas_path=null
BATCH="$EVIDENCE/proposal/daily_task_control/001_run"
jq -e '.protocol == "astrolabe-mutator-proposal/1" and .status == "proposed"
    and .mode == "unordered" and .seed == 17 and .global_mutation_budget == 1
    and .requested_candidates == 4 and .returned_candidates == (.candidates | length)
    and .returned_candidates >= 1 and .returned_candidates <= .requested_candidates
    and (.mutators.MCMC.requests | length == 1
         and all(.[]; .device == "cpu" and (.request_id | length > 0)))
    and all(.candidates[]; (.edits | length == 1)
         and (.sequences.A | length == 20
              and .[0:1] == "A" and .[1:2] != "C" and .[2:] == "DEFGHIKLMNPQRSTVWY"))' \
    "$BATCH/proposals.json"
test ! -e "$BATCH/scores.csv"
~~~

Keep the public receipt. The batch starts from an evaluated base but publishes candidates without candidate score/acceptance rows. A request ID is not an independent trajectory.

## Gotchas

- Unique candidates may be fewer than the requested four after deduplication. A receipt with zero candidates does not prove this restricted control produced an edit.
- The current batch module imports the MPNN adapter's ProDy even for MCMC, and the CPU worker uses PyTorch for RNG state. If either import fails, keep the transcript and use a prepared runtime instead of changing the case.
- Start a fresh CLI process. This route uses an app-owned CPU worker; do not attach to or stop another session's daemon. This slice does not qualify MPNN, reused model owners across trajectories, or worker recovery.
