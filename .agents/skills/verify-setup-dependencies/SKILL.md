---
name: verify-setup-dependencies
description: "Verify Astrolabe setup dependency coverage after changes to a command resolver, Hydra config or backend, software catalog, isolated host environment, or installer plan."
---

# Verify Astrolabe setup dependencies

A setup plan must include every reachable declared dependency exactly once,
explain which selected component requires it, and omit unrelated software and
asset variants. A missing dependency can stop a run after installation. An
unrelated dependency can trigger a large download or an unnecessary license gate.

## Run the verification

Use a Linux Git checkout with the normal Astrolabe CPU package dependencies.
The verifier uses CPython and the real Python and Hydra entry points. It has no
model, GPU, network, or remote scheduler requirement. The reviewed toolchain
used CPython 3.11.10, Hydra 1.3.8, OmegaConf 2.3.1, and PyYAML 6.0.4.

From the checkout root run:

```bash
python -B verification/setup_dependencies/verify.py --self-test
```

Add `--output /path/to/new-receipt.json` to save the detailed receipt. The
ordinary command without `--self-test` runs the same coverage checks on the
checkout and omits the detector mutations. Read `sections.*.findings` for
counterexamples and `self_test` to see which injected failures were detected and
what was rechecked after restoring the original code.

- Exit 0 and `status: passed` mean every check in this scope passed.
- Exit 1 and `status: findings` mean the current product has counterexamples.
  In self-test mode this status also requires the mutations to have been
  detected and the original finding counts restored. Keep this red until the
  owner fixes the reported behavior.
- Exit 2 reports a verification error or a detector that failed to catch its
  mutation. Check the receipt before interpreting the product results.

## Read the checks and their bounds

| Check | Actual code or input | Exhaustive domain or evidence |
|---|---|---|
| Graph reachability, rejection, uniqueness and order of direct roots | [`resolve_software`](../../../astrolabe/software_catalog.py), [`graph.py`](../../../verification/setup_dependencies/graph.py) | All 512 directed graphs on three software names, including self-edges, times all eight root subsets. Two additional unknown-name checks. In the current catalog, every singleton root, every unordered pair, and every software profile. The walk oracle uses the maximum simple path length and checks for a closed walk from each reachable vertex. |
| Ownership and recipes | [`BACKENDS`](../../../astrolabe/backend_catalog.py), [`IMAGE_SOFTWARE`](../../../astrolabe/environment_plan.py), [`install.py`](../../../scripts/install.py), [`env_setup.py --plan`](../../../scripts/installation/env_setup.py), [`third_party_envs.yaml`](../../../config/third_party_envs.yaml) | Every declared backend software reference, installer image and download ID, software-owned Git source path and host recipe reference, plus the host CLI plan over the declared recipes. |
| Conditional options and plan side effects | [`options.py`](../../../verification/setup_dependencies/options.py), [`plan_environment`](../../../astrolabe/environment_plan.py), [`task_requirements`](../../../astrolabe/runtime_requirements.py) | Eight AF3 local or attached × ordinary pipeline × TurboAb cases, including the two expected rejections. Eight Protenix constraint × dynamic-site × literal or interpolated cases, plus site checkpoint and CCD selection, mapped paths, and resolved or unresolved legacy checkpoint settings. Eight OpenDDE template × RNA search × default or explicit asset-root cases and two command profile controls for site roots. Four RNA secondary provider and loss activation cases. Three RhoFold relaxation cases, including an interpolated option. Each executes the source installer against a fresh installation root. Separate controls exercise the installer dry-run. |
| Command routing | [`commands.py`](../../../verification/setup_dependencies/commands.py), [`resolve_command_requirements`](../../../astrolabe/cli.py) | Enumerate the live parser leaves, aliases, and legacy rewrites and compare them with the independently recorded ownership list. Replay at least one public setup plan for every route. Refold checks that a DB-only request without source settings refuses installation before writing, and that a manifest with portable settings selects the managed files. |
| Startup inputs and stage conditions | [`options.py`](../../../verification/setup_dependencies/options.py), [`startup_validation.py`](../../../astrolabe/startup_validation.py), [`task_references.py`](../../../astrolabe/task_references.py) | Replay resolved and cyclic Segment references, a cross-type alias, source-stage entry conditions, and the configured bivalent repeat and binding-site bounds. The configuration fault injection requires a diagnostic for an invalid stage field while caller data remains missing. |
| Config coverage | [`configurations.py`](../../../verification/setup_dependencies/configurations.py), [`_compose_run_task`](../../../astrolabe/cli.py), [`install.py --plan`](../../../scripts/install.py) | Every Git-tracked file under `config/` has a receipt. For a task that needs caller inputs, the verifier also checks declared aliases and dependency closure before startup input validation when composition permits. |
| Example coverage | [`examples.py`](../../../verification/setup_dependencies/examples.py) and the configuration's documented opener | Every Git-tracked YAML in `examples/` has a receipt. Documented opener replays and caller-owned input layers have separate verdicts. Test fixtures, vendor settings and CI workflows are outside this inventory. |

The bounds cover the enumerated inputs and tracked files. They do not prove
arbitrary Hydra overrides, interpreter and package compatibility on every
site, existence or transfer of licensed assets or third-party caches, image
execution, GPU inference, or scientific correctness. The graph oracle verifies
that the implementation follows its declared edges. An absent declaration
requires an independent owner check or a concrete configuration expectation.

## Diagnose a counterexample

Start from its case, `id`, and `message`. Follow the consumer to the producer
using the table above. Check whether a rejected configuration is intentional
before changing either product code or the expected case.

For `bounded-closure`, start with the reported roots and follow the displayed
edges until no new software is reached. For `bounded-cycle`, follow the edges
until a reachable name repeats. For the OpenDDE explicit-root finding, select
one alias with a site-supplied root and check that both the JSON and the
installer dry-run omit `opendde_assets` when the task requires no managed files.
For Protenix site resources, check that `site_files` resolves the selected host
and container paths and that `sources` contains exactly the remaining managed
files. A missing path supplied by the site should appear in
`unresolved_site_files` when its configuration reference cannot be resolved.

The self-test creates a detached scratch worktree. It alters traversal, cycle
rejection, host and image recipes, parent SIF reuse, TurboAb, RNA loss and
RhoFold relaxation ownership, Protenix and OpenDDE site inputs, channel-screen
and refold resolution, stage selection and validation, and a documented example.
Each fault replays its named case, with the complete finite graph replayed for
graph faults. After restoring the edited files, the verifier reruns all affected
sections in full. See `_MUTATIONS` in
[`verify.py`](../../../verification/setup_dependencies/verify.py) for the exact
code anchors.

## Keep coverage synchronized

The reviewed setup implementation anchor is `32a8e60`. Review changes to the
code and config paths listed above against that anchor. Pay particular attention
to any new route for resolving software, configuration roles, composed defaults,
independent backend asset options, or site overrides. Run the verifier, update
its oracles and mutations when the contract intentionally changes, and move the
anchor only after confirming that the updated check describes the implementation.
Use `/maintain-formal-verification-skill` when a code change was made without
rechecking this skill.
