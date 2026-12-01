# BioEmu2 evaluator

The `bioemu2` evaluator starts an independently installed BioEmu2 Python as a
resident daemon. It accepts protein-only Astrolabe inputs and uses a local,
query-only A3M per chain: no sequence is submitted to a remote MSA service.
It does not use Astrolabe's supplied MSAs, templates or restraints. Protein
modifications, cyclic chains and explicit bonds are rejected.

Example evaluator configuration (set paths for your installation):

```yaml
# Set this to a persistent directory; Astrolabe otherwise removes its
# automatically managed raw results directory after a successful run.
raw_model_results_dir: /path/to/persistent/raw_model_results
evaluator:
  evaluator_terms:
    BioEmu2:
      _type: bioemu2
      python_bin: /path/to/bioemu2/.venv/bin/python
      cache_dir: /path/to/bioemu2/huggingface-cache
      mode: equilibrium
      num_samples: 8
      batch_size: 1
      sampler: edm
      # Optional: default uses the first Astrolabe input seed.
      # seed: 20261020
stages:
  default:
    evaluator: BioEmu2
    # Specify oligo, mutators and a compatible structure-based score as usual.
```

`mode: structure` requests BioEmu2 structure-mode sampling instead.
`mode: propagation` requires `initial_cif` or a typed
`BioEmu2PropagationStart` in the request. It optionally accepts
`lag_time_ns` (default 1.0) and `propagation_steps` (default 1). It starts
`num_samples` replicas from that same structure and saves their final endpoints;
intermediate steps are not saved. The CIF must contain every atom expected by
BioEmu2 with matching chain IDs, residues and sequence. A mutated candidate
does not automatically acquire new side chains or a new initial structure;
mismatches fail rather than silently propagating the wrong sequence.

For a standalone, single-state propagation run, a typed start can be supplied
in the task YAML. Set `steps: 1` and `repeats: 1`, select a BioEmu2 evaluator
with `mode: propagation`, and supply one complete mmCIF start. Use the same
request seed if the evaluator also sets `seed`.

```yaml
explicit_core:
  schema: astrolabe.bioemu2-explicit-core/v1
  rng_seeds: [17]
  conditions:
    - feature: bioemu2_propagation_start
      reference:
        path: /path/to/start.cif
        format: mmcif
```

The top-level run `provenance.json` locates `core_evaluation.json`. The result
records the propagation seed, native frame IDs, physicality outcomes, and the
selected frame. A frame has a CIF path only when the native evaluator
materializes that frame. The representative is available under `structures/`
as `step_000_<state>_model.cif`.

Every evaluation creates a separate directory under
`raw_model_results_dir/bioemu2/<alias>/`. It contains the request, worker log,
query MSAs, `samples.xtc`, `topology.cif`, `physicality.json`, `result.json`,
and `representative.cif`. Astrolabe's current `complex_paths` contract passes
only the **first frame that passes BioEmu2 physicality** to structure losses;
it does not average scores over the ensemble or select the best score. If no
frame passes, the evaluator fails. Use the saved trajectory for separate
ensemble analysis. BioEmu2 does not produce pLDDT, pTM, ipTM, PAE or PDE;
confidence-dependent losses and selectors must not be used for this evaluator.

Weights must already be available in `cache_dir`; the worker defaults to
`HF_HUB_OFFLINE=1`. The separately installed environment and model weights are
not bundled with Astrolabe. Configure device, precision and matmul precision
with `device`, `precision` and `matmul_precision` if needed; defaults are
`cuda`, `bf16-mixed` and `high`. Propagation is model-based conformational
propagation, not continuous molecular dynamics or proof of equilibrium,
binding or a folding mechanism.

## Integrated startup contract

Selected terms require an executable `python_bin`, an existing `cache_dir`,
valid mode and positive integer sample/batch/propagation counts, a finite positive
lag time, and an optional uint32 seed. If configured, `initial_cif` must exist
and is invalid outside propagation. Sampler presets are `edm`, `edm_gd`, `edm_fk`
and `edm_fkc`. Preflight checks paths and values only; it does not load a model
or prove that cached weights are complete.

The default `execution_mode: daemon` loads weights on the first valid request
and retains them through the evaluator lifetime. Each request builds its own
system, query MSA, and session. The daemon acquires the inference slot for
model execution through CUDA completion. Physicality and file writing run
after that slot is released. `worker.log` identifies the worker PID in daemon
mode. Set `execution_mode: subprocess` for the compatibility route that loads
once per request. Neither route changes the coordinator's random stream.
`compile_denoiser: true` opts into the installed CUDA backend's PyTorch
compiler. It is off by default and does not affect input preparation.

BioEmu2 does not support independent seeded evaluator initialization.
Confidence losses, B-factor confidence selectors and explicit confidence
per-residue terms remain incompatible. Structural selectors and losses
remain available. Protein, modification, cyclic encoding and bond checks run
in `prepare_input` before a worker starts.
