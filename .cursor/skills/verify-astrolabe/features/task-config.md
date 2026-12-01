# Task and selector preflight

## Sub-features

- Overlay a Sequence/MCMC task with an explicit position selector and inspect the effective config.
- Reject a complex-local selector identity when the consumer needs shared chain or segment positions.
- Use the public Selector Python API to distinguish projection before set operations from per-complex evaluation.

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

### Replay Selector identity through the Python API

Run this separately from the preflight cases in the same verification shell after Doctor. The input contains two physical copies of design chain A, one in `AB` and one in `AC`, both with sequence `AC`. No coordinates or model are needed.

~~~bash
drive selector-identity "$PY" -c '
from astrolabe.selectors.selection import Chain, SelectionContext
from astrolabe.selectors.utils import select

context = SelectionContext((Chain("AB", "A", "A", "AC"), Chain("AC", "A", "A", "AC")))
x = "positions(2, complex=\"AB\")"
y = "positions(2, complex=\"AC\")"
for op in ("&", "|"):
    expression = f"{x} {op} {y}"
    for identity in ("complex", "chain"):
        selection = select(expression, context, identity=identity)
        sites = sorted((site.complex, site.chain, site.position) for site in selection.sites)
        print(identity, expression, sites)
'
~~~

Compare the displayed physical sites with the following output. Keep `selector-identity.command` with the input and `selector-identity.pty` and `selector-identity.exit` with the observed result.

~~~text
complex positions(2, complex="AB") & positions(2, complex="AC") []
chain positions(2, complex="AB") & positions(2, complex="AC") [('AB', 'A', 2), ('AC', 'A', 2)]
complex positions(2, complex="AB") | positions(2, complex="AC") [('AB', 'A', 2), ('AC', 'A', 2)]
chain positions(2, complex="AB") | positions(2, complex="AC") [('AB', 'A', 2), ('AC', 'A', 2)]
~~~

`chain` projects both leaves to the same design-chain position before intersecting, then expands the result to both physical copies. `complex` keeps the copies distinct, so their intersection is empty. Union returns both copies either way and is not enough on its own to verify the order.

## Gotchas

- A valid effective config does not prove that the Mutator consumed the selector. Use [the CPU trajectory](cpu-trajectory.md) to check that.
- The rejected identity is specific to this Mutator consumer, not a prohibition on `complex` for other consumers. The absence check covers only the specified output and raw paths.
