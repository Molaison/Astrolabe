# TMP15 ligand-vdM supply acceptance

This is a CPU control with a finite, delayed Designer-format fixture. It is not
COMBS, RF3, a full-library timing measurement or a GPU qualification.

## Supply behavior

`ParentDrawWindow` binds a bounded suffix of weighted, deduplicated vdM draws to
the accepted parent identity and step allocation. `AsyncProposalPrefetcher`
produces the next draw while the current candidate is evaluated. Accepting a
parent changes the generation, discards the old suffix, and starts a new bank
for the accepted structure. Rejected candidates continue consuming the same
parent bank. The checkpoints retain only the producer-claimed suffix and
completed sequence reservations, not speculative controller state.

`PlacementBank` stores the complete Designer placement set on disk. Each draw
uses one placement per site, samples 1--4 distinct sites with `C_score` weights,
and rejects retained-parent/ligand clashes after allowing displaced old side
chains. The protein sequence is deduplicated for the current parent. The Cys13
SG and ligand CAB endpoints remain protected and are passed to the covariance
and clash checks.

## Observed CPU results

Command:

```bash
PYTHONPATH="$PWD:/xcf26/zpzeng/.gh_container/envs/astrolabe-startup-deps-20261106" \
CUDA_VISIBLE_DEVICES= /xcf26/zpzeng/miniconda/envs/alphafold3/bin/python \
  verification/trial/ligand-vdm/01_replay.py ROOT --mode live
```

- Exit 0; 40 proposal steps and one repeat completed.
- Mutation counts observed: 1, 2, 3 and 4 distinct sites.
- Step 32 was accepted. Step 33 used parent revision 32 and generation 2; the
  old parent's bank was not reused.
- 38/40 requests hit the ready window. The two misses were the first draw of
  each parent generation; their waits were 318.7 ms and 315.9 ms. After each
  warm-up the window held two ready proposals. With a real evaluator these
  warm-ups run concurrently with evaluation; this CPU fixture does not measure
  that overlap or full-library throughput.
- The cut run exited 86 after four completed proposal batches. Resume exited 0
  and continued at step 5 with the persisted parent/bank and completed RNG
  reservations.
- The exhaust control exited 0 and retained explicit
  `vdm_candidates_exhausted` decisions after the finite bank was consumed.

Source-directory identity ignores `__pycache__` and `.pyc`/`.pyo` files, and the
Designer subprocess runs with `PYTHONDONTWRITEBYTECODE=1`, so a resume cannot be
rejected merely because Python wrote bytecode after the initial run.

`python3 scripts/validation/architecture_ratchet.py` passed at baseline for
the integrated branch.
