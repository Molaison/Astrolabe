# Proton-PottsMPNN installation and supported boundary

Astrolabe includes the selected Proton source at upstream commit
`09682abfa7d20e0abcdeea0490b7a4b1c190aee3`, plus the declared local patches.
`vendor/proton_pottsmpnn/SOURCE_PROVENANCE.json` records each source file,
its upstream Git blob, SHA256 and size, and the patch order and working
directories. Reversing the patches reconstructs the pinned upstream files.
The patches preserve the design mask and add the existing histidine/network
proposal behavior and chain-qualified target centres. Target-centred Potts
block descent requires the patched source. A configured external checkout
without this patch is rejected rather than interpreting a target residue
number on the binder. Multi-centre `design ph-binder` requires the joint
endpoint patch even for binder-only centres: its objective switches all
selected centres as a group, not a sum of one-at-a-time flips. The pH
protocol rejects an older external checkout rather than using its marginal
objective. Single unqualified binder centres keep their prior runtime path.

The public source archive contains these sources and patches. The Python wheel
contains the Astrolabe interfaces; it does not contain vendor code. Run model
work from a source checkout/archive with its vendor directory, or point the
configuration at that directory explicitly.

## External environment and assets

Use a separate Python 3.12 environment with the dependencies declared by the
pinned Proton `foundry/pyproject.toml`, MPNN package and
`requirements-extra.txt`. Follow the pinned upstream installation instructions
in a dedicated environment. Do not install that stack in Astrolabe's main
Python environment. The daemon selects `foundry/src` and
`foundry/models/mpnn/src` from the configured source directory.

Model assets are acquired separately and are excluded from Git and public
distributions. The manifest's `runtime_assets` list gives immutable download
URLs, sizes and SHA256 values for the v6 checkpoint and ten EV6 labeller folds.
Verify those hashes and place each file at its recorded path relative to the
Proton source root. The checkpoint may instead be placed under an external
`GH_WEIGHT_PROTON_POTTSMPNN` directory with the same subdirectory structure.
EV6 folds remain under the selected Proton source tree.

Supply a working HBPLUS executable under its own installation terms. The
current Astrolabe adapter uses the labeller and therefore requires HBPLUS.
Configure the existing external-environment interface:

```bash
export GH_PROTON_POTTSMPNN_PYTHON=/absolute/proton-env/bin/python
export GH_PROTON_POTTSMPNN_REPO=/absolute/Astrolabe/vendor/proton_pottsmpnn
export GH_PROTON_POTTSMPNN_HBPLUS=/absolute/hbplus
export GH_WEIGHT_PROTON_POTTSMPNN=/absolute/proton-checkpoints
```

The checkpoint suffix is
`potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt`. In a container, these
paths and the complete interpreter environment must actually be visible and
compatible inside that container. Host paths alone do not establish this.
Source inventory validation does not require weights; a passing source-only
installation is not model readiness.

## Use and interpretation

Select `proton_pottsmpnn`, `Proton-PottsMPNN`, or `vdm_proton` through the normal
mutator configuration. They share the defaults in `mutator.ProtonPottsMPNN`. Use
`astrolabe run --task <task> --dry-run` to check the selected configuration.
See [pH design](ph_sensitive_design.md), [automatic core
design](ph_core_automatic.md) and [network proposals](ph_joint_network_proposals.md).
Standalone `astrolabe posthoc proton-states` and `proton-parity` have their own
`--help`; parity arms require their exact source trees and inputs.

The standalone `vdm_pair` mutator uses a local geometry library. Set
`mutator.VDMPair.library_path`, the alias's `library_path`, or
`GH_VDM_PAIR_LIBRARY`. Its current-step preview can be consumed by
`vdm_proton` in the same mutation stack. The library search and a downstream
structure prediction produce separate artifacts.

For cached `vdm_proton` pairsets, a `READY` `vdm_pairset_handoff` manifest can
declare `parents` keyed by parent ID. Each entry contains `proposal`,
`joint_preview`, `roles`, `overlay`, and `effective_config` records, each with
`path` and `sha256`. The manifest retains `source_snapshot`. Use
`pairset_parent_id` to select an entry when a manifest has multiple parents.
Single-parent manifests and the original flat `<prefix>_proposal` layout
remain readable. A single-pair entry can use frozen `vdm_pair_roles_v1` roles.
The consumer verifies those roles and derives the same bounded proposal
contract used for v2 pair sets.

To replay a cached proposal on retained coordinates, configure the
`generated_structure` evaluator with `initial_structures` and run
`astrolabe run --standalone CONFIG --proposal-only`. The native mutation step
writes `proposal.json` with the input and proposed sequences, the resolved
budget, and the selected parent and mutator telemetry. A typed infeasible
proposal records its reason there. The command stops before evaluating or
accepting a proposed sequence. Omit `search` and `recovery` in this mode.

The protein-only v6 adapter exposes pH loss and posthoc interfaces.
`HIS-S` is neutral and `HIS-P` protonated. Potts state scores are uncalibrated
model proxies, not numerical pH, pKa or binding free energies. The existing
`network_only` mode uses centre-free neutral-pair proposals with selectivity
disabled. Installation and CPU interface tests do not certify GPU throughput
or experimental pH selectivity.
