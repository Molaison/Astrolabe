# TMP15 RF3 ZBV TY3 test

## Scope

This directory is a non-production verification workspace for the TY3 RF3 custom-CCD
test of `TMP15-RF3Pocket.v1`. It contains the Stage A environment/CPU baseline and
the Stage B real-GPU canary. The work used TY3 test staging under
`/mnt/sfs/.../biliverdin_20261119_ty3/astrolabe_zbv_ty3_preflight_20261209`, did not
submit SLURM work, did not modify product source, and did not touch existing
unknown/running attempts.

The compatibility config is explicitly a startup test, not a scientific comparison:

- `baseline_cpu_repro.json` retains the parent sequence, seed `20274993`, RF3
  `recycles=10`, `diffusion_steps=50`, `samples=5`, ZBV USER_CCD, and Cys13 SG-ZBV
  CAB covalent bond.
- `loss.loss_terms.comp._type` is changed from the unsupported
  `ligand_sample_weighted_score` to `iptm` only to get past startup validation.
- The retired mutator spelling `_type: LigandMPNN` is translated to the supported
  `_type: mpnn` with `backend: ligandmpnn`.
- `task_name` is marked `TY3-CCD-STARTUP-ONLY-NOT-SCIENTIFIC`.

## TY3 environment

- Host: `pm-ad990001` / SSH alias `ty3`, user `zengzhengpeng`.
- GPUs: 8 x NVIDIA H800, 81,559 MiB each. At Stage A, GPU 0 and GPU 1 had
  external compute processes; GPUs 2-7 were idle with 81,217-81,221 MiB free.
- CLI runtime: Python 3.11.14 at
  `/mnt/sfs/zengzhengpeng/project_run_staging/biliverdin_20261119_ty3/project/closed-loop-t03/runtime-venv/bin/python`.
- Startup dependency overlay: `/mnt/sfs/zengzhengpeng/scientific-tool-runtimes/uplift-astrolabe-20261120/startup-deps`.
  It supplies `jsonschema` and Python-3.11-compatible `rpds`; without it the old
  runtime venv stops at dependency preflight.
- RF3 daemon runtime: Python 3.12.13 at
  `/mnt/sfs/zengzhengpeng/gitrepo/foundry/.venv/bin/python`.
- RF3 source: `/mnt/sfs/zengzhengpeng/gitrepo/foundry`, package version `0.1.0`.
  The directory is not a Git checkout, so there is no RF3 source commit. The tested
  engine file is `models/rf3/src/rf3/inference_engines/rf3.py` with mtime
  `2026-03-28 09:50:49 +0800`.
- RF3 weights: `/mnt/sfs/zengzhengpeng/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt`,
  3,038,876,446 bytes, readable.
- AF3 SIF: `/mnt/sfs/zengzhengpeng/astrolabe_controlled_af3/runtime/GuidedHallucination_af3_licensed_a13_20260722.sif`,
  6,418,354,176 bytes, readable with Apptainer 1.4.5. The RF3 path under test is
  native Python and does not use this SIF or require container binds.
- Inputs copied from the project canary source: `ZBV.cif` 6,192 bytes,
  `ZBV_conformer.cif` 9,502 bytes, and the 40 A reference PDB 133,589 bytes.
  Both ZBV files contain `_chem_comp.id ZBV` and atom `CAB` as carbon.

## Stage A commands

Run remotely on TY3 after staging source and inputs:

```bash
bash 01_ty3_env_preflight.sh
bash 02_baseline_cpu_repro.sh
```

The baseline command is saved in `evidence/baseline/command.txt`. It sets
`CUDA_VISIBLE_DEVICES=` and `JAX_PLATFORMS=cpu`, so no GPU work is issued.

Observed baseline result:

- Exit code: `2`.
- Source commit: `b34890956e5bb9731f93506f3d9fec74037efd52`.
- Failure owner: `astrolabe/runtime/pipeline_init.py:81`,
  `_validate_nonstandard_backend_compat`.
- Error: `nonstandard_residues is not supported by these stage evaluators: RF3=rf3.
  Use AlphaFold3 for native input, or generated_structure for ligand-only coordinate
  replay.`
- No RF3 evaluator was initialized and no inference request was issued. The run
  wrote only initialization/config/provenance artifacts under the test staging root.

## Stage B result

Candidate commit `b60454c7ef0ff83605d08ff3c8daef04db5261a7` was checked out as a
detached worktree from baseline `b34890956e5bb9731f93506f3d9fec74037efd52` and
archived to the TY3 test staging root. The actual command and source identity are
recorded in `evidence/stage_b/command.txt` and `evidence/stage_b/provenance.json`.

```bash
bash 03_stage_b_gpu_canary.sh --confirm-gpu /absolute/ty3/path/to/candidate/source GPU_INDEX
```

The script refuses to start unless `--confirm-gpu` is present and the selected GPU
has at least 40,000 MiB free. It preserves the test config's 10 recycle, 50 diffusion,
5 samples, ZBV USER_CCD, and Cys13 SG-ZBV CAB, while overriding only `steps=2` and
the non-production output directories. The executed config is
`config/stage_b_b60454c7.json`; it removes `sample_scoring`, uses `iptm` as the
closed-loop objective, and sets `steps=2` to obtain the parent evaluation plus one
proposal evaluation.

The run exited `0` after `179 s` on GPU 2, UUID
`GPU-c7d20d2e-8621-f86a-71fc-7173f7d6cf64`. The monitor observed peak allocation
`6,883 MiB` and 67% utilization; the card had 81,221 MiB free at start and returned
to 4 MiB used. Two RF3 evaluations completed and each produced five per-sample
CIFs, summaries, and full confidence receipts.

The RF3 checkpoint SHA-256 is
`364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0`; the AF3 SIF
(not used by this native RF3 path) is
`242aae3bb97c5c7ea374dab5d7462e04863d9d48ba2ee00cc57e6c0a57a538e3`.
The Foundry/RF3 source tree has no Git metadata; its 93-file source manifest digest is
`0758723fb6d8e5a3402a2ca71f1ce0a99b52cc72d3d0838371e7cfdebd340eed`.

### Acceptance status: FAIL

| Check | Result |
| --- | --- |
| Custom ZBV CCD reaches RF3 native request | PASS: every sample CIF has 43 ZBV heavy atoms, 46 ZBV internal bonds, and one `A/CYS/13/SG`-`B/ZBV/1/CAB` covalent connection |
| Required evaluation/sample count | PASS: 2 evaluations, 5 samples each, 10/10 CIFs and score summaries readable |
| SG-CAB distance 1.5-2.5 A for every sample | **FAIL: 3/10 samples pass** |

The measured SG-CAB distances are:

| Evaluation | Samples (A) | In range |
| --- | --- | --- |
| `step_000_AB` | 1.4032, 4.2566, 1.2126, 1.2580, 1.1573 | 0/5 |
| `step_001_AB` | 1.8529, 1.4660, 1.6370, 2.8421, 1.9195 | 3/5 |

The loss objective is iptm only. The RF3 summary receipts also contain native
`ptm` and `overall_plddt`; those are not used as the configured loss. The run is not
a scientific scoring comparison because of the diagnostic loss substitution and
removal of the unsupported `sample_scoring` block.

The two selected-candidate iptm values written to `scores.csv` were `0.8551058`
for the parent evaluation and `0.8515198` for the proposal evaluation. The step-1
proposal was rejected as worse by the configured iptm objective.

The per-sample CIFs and scores are under
`raw/repeat_001/evaluators/alias-RF3/rf3/.../seed-20274993_sample-{0..4}` in the
exact run directory. The separate top-level structure directory contains only the
selected RF3 artifact; the ten per-sample CIFs are the authoritative evidence for
this check. The validation script re-read those files and wrote
`evidence/stage_b/validation.json` plus
`evidence/stage_b/sg_cab_distances.csv`.

## Evidence

- `evidence/environment.txt`: TY3 host, Python/dependency identities, RF3 source
  and weights, ZBV inputs, SIF metadata, and read-only GPU inventory.
- `evidence/rf3.import.log` and `.exit`: CPU-only import of the actual RF3 engine.
- `evidence/baseline/`: exact command, source commit, exit code, stdout, stderr.
- `evidence/baseline_run_artifacts/`: initialization, config, provenance, and
  execution receipt written before the baseline rejection.
- `evidence/stage_b/`: effective command/config, stdout/stderr, GPU samples,
  validation JSON, per-sample distance CSV, config/provenance/execution receipts,
  native input requests, rankings, and the ten per-sample CIF/summary pairs.
- `evidence/stage_b/runtime_fingerprints.txt`: checkpoint and SIF SHA-256 values.
- `evidence/stage_b/rf3_source_fingerprint.json`: deterministic manifest digest for
  the RF3 and Foundry source trees; the external Foundry checkout has no Git HEAD.

The project canary remains untouched at its original location. The run completed
without an unknown request and was not retried. The failure is geometric: bond
identity and CCD loading pass, but most sampled coordinates do not satisfy the
declared SG-CAB distance band.

