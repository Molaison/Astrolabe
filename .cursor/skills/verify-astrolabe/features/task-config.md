# Task and selector preflight

## Sub-features

- Overlay a Sequence/MCMC task with an explicit position selector and inspect the effective config.
- Reject a complex-local selector identity when the consumer needs shared chain or segment positions.

## How to get to it (user POV)

`astrolabe run --standalone CASE --overlay OVERLAY --no-chdir --print-config --dry-run`. See [selector syntax and identity](../../../../docs/development/09_selector.md) and the maintained [Sequence/MCMC control configuration](../../../../tests/fixtures/daily_task_config/valid_protein.yaml). These are 1-based sequence positions, not PDB author residue IDs.

## Driving it with PTY

Run both cases in the same verification shell. Keep the two YAML inputs as evidence.

~~~bash
CASE="$ROOT/tests/fixtures/daily_task_config/valid_protein.yaml"
cat > "$EVIDENCE/selector-chain.yaml" <<'YAML'
mutator:
  mutator_terms:
    MCMC:
      position_selector:
        identity: chain
        expression: 'positions("2-3", protomer="A") and not positions(3)'
YAML
sed 's/identity: chain/identity: complex/' "$EVIDENCE/selector-chain.yaml" \
    > "$EVIDENCE/selector-complex.yaml"

drive preflight-chain "$PY" -m astrolabe run --standalone "$CASE" --no-chdir \
    --overlay "$EVIDENCE/selector-chain.yaml" --print-config --dry-run \
    -- "out_dir=$SCRATCH/preflight-chain" "raw_model_results_dir=$SCRATCH/preflight-chain-raw"
grep -F 'identity: chain' "$EVIDENCE/preflight-chain.pty"
grep -F 'positions("2-3", protomer="A") and not positions(3)' \
    "$EVIDENCE/preflight-chain.pty"

rc=0
drive preflight-complex "$PY" -m astrolabe run --standalone "$CASE" --no-chdir \
    --overlay "$EVIDENCE/selector-complex.yaml" --print-config --dry-run \
    -- "out_dir=$SCRATCH/preflight-complex" "raw_model_results_dir=$SCRATCH/preflight-complex-raw" || rc=$?
test "$rc" -eq 2
grep -F 'Mutator selectors require chain or segment identity' "$EVIDENCE/preflight-complex.pty"
for path in preflight-chain preflight-chain-raw preflight-complex preflight-complex-raw; do
    test ! -e "$SCRATCH/$path"
done
printf 'Neither preflight created its run output or raw model path.\n' \
    > "$EVIDENCE/preflight-side-effects.txt"
~~~

## Gotchas

- A valid effective config does not prove that the Mutator consumed the selector. Use [the CPU trajectory](cpu-trajectory.md) to check that.
- The rejected identity is specific to this Mutator consumer, not a prohibition on `complex` for other consumers. The absence check covers only the specified output and raw paths.
