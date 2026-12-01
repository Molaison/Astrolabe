# Astrolabe CLI feature map

Use [Launch and Doctor](../SKILL.md) once in a disposable checkout shell. Pick the smallest journey that exercises the changed public behavior; a successful demo does not verify the other rows.

| User journey | Public entry | Observable result |
| --- | --- | --- |
| [CPU geometry and posthoc reporting](cpu-demo.md) | `astrolabe demo` | Analyze the bundled coordinates, select the structure, and write CSV, database and report. |
| [Task and selector preflight](task-config.md) | `astrolabe run --standalone … --dry-run` | Inspect effective selector syntax and reject an incompatible identity without creating run outputs. |
| [CPU trajectory with a position selector](cpu-trajectory.md) | `astrolabe run --standalone …` | Allow one edit on A2, record it as rejected on a tie, and retain the starting sequence. |
| [CPU mutator proposal batch](proposal-batch.md) | `astrolabe run --standalone … --proposal-only` | Read a bounded candidate batch and request receipt without evaluating or accepting a candidate. |
| [Backend installation planning](environment-plan.md) | `astrolabe setup --profile … --dry-run --json` | Compare software selection and installer argv without starting an installation. |

These are CPU checkout journeys, not model inference, GPU runtime, scheduling or throughput checks. To maintain the map when CLI behavior changes, use `/maintain-verification-skill`.

## Initial replay

On 2026-12-01, all five journeys were replayed on f102 against the source at `881550e`.
The demo selected 1 of 1 structures at a minimum allowed Cα distance of 5.622 Å (8 Å cutoff).
The chain preflight passed; complex identity returned exit 2 without creating the requested paths.
The two-step trajectory recorded only an A2 edit and rejected it on a tie.
One CPU request drew four proposals: one unique candidate and three duplicate draws.
The CPU plan selected no software; the protein plan selected AlphaFold2 and LigandMPNN.
Scratch was removed and the artifacts remained in `/tmp/astrolabe-verify-evidence.t4nAuo/` on f102.

The replay used the existing a13 SIF's Python 3.11.14 and preinstalled packages, the
site startup dependency directory on `PYTHONPATH`, read-only checkout/Git binds,
and the host's `jq` and its two shared-library binds. See the retained `runtime.txt`.
These site preparations are not supplied by the skill. This replay did not install
a wheel, build an image, or drive the production launcher or a model backend.
