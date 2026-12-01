# Predocker Configuration

Predockers take structures and operation-specific parameters and return
structures for a mutator. The input and returned mappings are keyed by assembly;
an operation can read one assembly or align it against another. Original
evaluator coordinates and confidence scores are not changed. Mutators refer
to the configured aliases under `predocker.predocker_terms` in execution order.

The mainline registry is lazy. Adding a predocker type requires updating
`astrolabe/structure_processors/base.py` so the type can be imported on demand without
slowing CLI startup.

## Configuration Shape

```yaml
predocker:
  predocker_terms:
    vina_box:
      _type: small_molecule
      method: autodock_vina
      _condition: target_ligand_in_target_pocket < 0.8
      binding_site_strategy: aligned_reference_pocket
      all_alanine:
        included_chains: [A]

  autodock_vina:
    vina_path: /path/to/vina
    obabel_path: /path/to/obabel

mutator:
  mutator_terms:
    ligand_mpnn_refine:
      _type: LigandMPNN
      predocker: [vina_box]
```

For `small_molecule`, shared defaults in `predocker.small_molecule` are
applied first, then the method defaults (for example `predocker.autodock_vina`),
then the alias fields. Set `method` on the alias. The aliases are user-facing:
do not rename them when migrating configurations.

| `method` | Existing implementation |
| --- | --- |
| `autodock_vina` | AutoDock Vina |
| `autodock_gpu` | AutoDock-GPU |
| `fpocket` | Pocket-centroid placement |
| `centroid` | Protein-centroid placement |
| `chemnet` | PLACER/ChemNet |
| `dimer_interface` | Dimer-interface placement |

AutoDock alone accepts `all_alanine: true` (all protein chains) or
`all_alanine: {included_chains: [A]}`. The preprocessing runs inside the
AutoDock step, after its condition and only on a cache miss when caching is
enabled. It does not change the evaluator file. Only fold a legacy
`all_alanine → AutoDock` chain into this parameter when the first step had
the same condition and was not consumed separately. The previous six `_type`
spellings and standalone `all_alanine` remain readable for existing tasks.

## Shared structure expression: `align`

`align(AB,AC,by={B,C})` holds `AB` fixed and moves the **whole** structure
`AC` so the selected atoms of `C` match those of `B`. The two selectors
are ordered. This is rigid alignment, not sequence alignment or score-based
reference selection. For an external reference use a configured
`named_files` alias, for example:

```yaml
named_files:
  known: /path/to/reference.pdb
predocker:
  predocker_terms:
    LineUp:
      _type: align
      expression: 'align(<known>,AC,by={B[11-13],protomer:C[21-23]})'
      atom_name: CA
```

- An unqualified selector first matches an author chain ID. For an assembly,
  if no such chain exists, it can match a unique protomer. Use
  `chain:<ID>` or `protomer:<ID>` to disambiguate. Named files use author chains.
- Without brackets, pair polymer residues in file order. Brackets select
  author residue numbers in the order of the ranges; missing or ambiguous
  numbers fail. Both selections must have the same number of matching atoms
  and at least three non-collinear pairs. The default atom is `CA`.
- An explicit `<known>` always refers to `named_files.known`. A bare name
  that is present in both namespaces is rejected. The reference and other
  input paths are left unchanged; only the mobile entry receives a new file.
- Python consumers can call
  `astrolabe.structure_expressions.resolve_structure_expression` from
  anywhere a structure mapping is available. Predocker aliases expose the
  same behavior through `run_nested_predocker_on_structures`.

## Shared Parameters

- `_type`: required in each alias term; selects the predocker class.
- `_condition`: optional loss expression evaluated through the loss score
  context. If false, the predocker returns the input unchanged and logs the
  skip.
- `cache_enabled`: optional `StructureProcessor` cache toggle. Cache keys are
  in-memory and scoped to the predocker instance.
- Any backend parameter may be placed either in the type-level defaults section
  or directly on the alias. Alias-level values win.

Artifacts are written under `<out_dir>/predocker`. Runtime failures should
raise or write explicit penalty metadata; hidden fallback is not allowed.

## Registered Types

### `all_alanine` (compatibility)

Mutates protein residues to alanine while preserving non-amino-acid atoms.

- Typical use: simplify side chains before sequence-model refinement.
- Required backend paths: none.
- Main artifacts: `allala_<input>.pdb`.
- Failure mode: structure parsing or writing failure raises from the underlying
  structure IO layer.

```yaml
predocker:
  predocker_terms:
    allala:
      _type: all_alanine
```

### `autodock_gpu`

Runs the AutoDock-GPU docking workflow for protein-ligand complexes.

- Env/path parameters: `autodock_gpu_path`, `autogrid4_path`, `obabel_path`,
  `mk_prepare_receptor`, `mk_prepare_ligand`, `mk_prepare_python_bin`,
  `mk_prepare_pythonpath`.
- Backend-private parameters: `num_modes`, `exhaustiveness`,
  binding-site strategy and reference-pocket fields.
- Artifacts: prepared receptor/ligand files, grid files, docking output, final
  merged structure, and binding-site metadata.
- Failure mode: missing executables or subprocess failure raises visibly.

```yaml
predocker:
  predocker_terms:
    gpu_dock:
      _type: small_molecule
      method: autodock_gpu
      binding_site_strategy: interface
```

### `autodock_vina`

Runs the AutoDock Vina docking workflow for protein-ligand complexes.

- Env/path parameters: `vina_path`, `obabel_path`, `mk_prepare_receptor`,
  `mk_prepare_ligand`, `mk_prepare_python_bin`, `mk_prepare_pythonpath`.
- Backend-private parameters: `num_modes`, `exhaustiveness`,
  `binding_site_strategy`, `binding_site_coverage`, `binding_site_padding`,
  `reference_structure_path`, `reference_structure_chain`,
  `current_structure_chain`, `reference_pocket_positions`,
  `reference_pocket_positions_by_chain`, `reference_box_padding`,
  `reference_min_box_size`, `reference_box_geometry`, and
  `reference_alignment_mode`.
- Artifacts: docking pose candidates, selected pose, binding-site metadata, and
  optional penalty metadata.
- Fallback: docking penalty paths are explicit artifacts and score terms; they
  are not reported as normal docking success.

```yaml
predocker:
  predocker_terms:
    vina_box:
      _type: small_molecule
      method: autodock_vina
      binding_site_strategy: residue
      binding_site_coverage: 80
```

### `ligand_fpocket_alignment`

Aligns ligand centroid to an fpocket pocket center before downstream docking or
design.

- Env/path parameters: `fpocket_path`.
- Backend-private parameters: `pocket_rank` plus shared AutoDock separation and
  ligand alignment parameters.
- Fallback: if fpocket extraction fails, the implementation logs the reason and
  uses the protein centroid.
- Artifacts: aligned complex under `<out_dir>/predocker`.

```yaml
predocker:
  predocker_terms:
    fpocket_align:
      _type: small_molecule
      method: fpocket
      pocket_rank: 1
```

### `ligand_centroid_alignment`

Translates the ligand so its centroid matches the protein centroid.

- Required backend paths: shared structure parsing/conversion dependencies.
- Backend-private parameters: shared AutoDock separation and alignment
  parameters.
- Artifacts: centroid-aligned complex under `<out_dir>/predocker`.

```yaml
predocker:
  predocker_terms:
    centroid_align:
      _type: small_molecule
      method: centroid
```

### `RAPiDock` (temporarily disabled)

Startup rejects active RAPiDock predocker aliases without substituting a
backend. Standalone runner code and installations are retained.

### `dimer_interface_placer`

Moves a ligand-like chain toward a low-density dimer interface region.

- Backend-private parameters: `radius_cutoff`, `window_size`, `step_size`,
  `density_threshold`.
- Required input: structure with at least two protein chains and one target
  non-protein chain.
- Artifacts: placed complex under `<out_dir>/predocker`.
- Failure mode: invalid chain composition raises a visible `ValueError`.

```yaml
predocker:
  predocker_terms:
    dimer_place:
      _type: small_molecule
      method: dimer_interface
      radius_cutoff: 5.0
```

### `chemnet_placer`

Resamples a ligand chain with PLACER/ChemNet.

- Required dependency: importable `PLACER` module.
- Backend-private parameters: `num_samples` and PLACER runner options.
- Required input: structure with a suitable ligand-like target chain.
- Failure mode: missing PLACER raises at initialization; invalid inputs raise
  from the placer workflow.

```yaml
predocker:
  predocker_terms:
    chemnet:
      _type: small_molecule
      method: chemnet
      num_samples: 5
```

### `symmetry_canonicalizer`

Canonicalizes repeat, pseudocyclic, hetero-oligomer, or cyclic-oligomer
structures before refinement.

- Required parameters: `mode`; `oligo` is required except for runtime
  cyclic-oligomer clones.
- Backend-private parameters: `backend`, `order`, `reference_chain_index`,
  `included_protomer`, `repeat_canonicalizer_mode`,
  `rpxdock_failure_fallback`, and `rpxdock_extra_args`.
- Env/path parameters: `rpxdock_python_bin`, `rpxdock_vendor_repo`,
  `rpxdock_willutil_repo`, `rpxdock_timeout_s`.
- Fallback: rpxdock fallback must be one of `rfdiffusion`, `input`, or `raise`.
- Artifacts: symmetry case directories and manifest-like intermediate outputs
  under `<out_dir>/predocker/symmetry_cases`.

```yaml
predocker:
  predocker_terms:
    symmetry:
      _type: symmetry_canonicalizer
      mode: cyclic_oligomer
      backend: rfdiffusion
```

### `hotspot_reference_align` (legacy score-based selection)

Chooses a reference complex from evaluator `StandardScores` and aligns other
complexes into its hotspot frame.
Use `align` for new configurations with an explicit reference. Historical
configurations keep the score-selected reference and are not silently
converted to fixed-reference alignment.

- Required parameters: `hotspot_scores` and `target_hotspots`.
- Optional parameters: `binder_chain`, `tie_delta`, `atom_name`.
- Input mode: score-aware only; attach it to a mutator predocker chain so it is
  run through `run_nested_predocker_on_scores()`.
- Failure mode: calling the legacy path-only `_run_impl()` raises because full
  scores are required.

```yaml
predocker:
  predocker_terms:
    hotspot_reference:
      _type: hotspot_reference_align
      hotspot_scores:
        AB: pair_hotspot_support
        AC: pair_hotspot_support
      target_hotspots:
        AB: B:10,11,12
        AC: C:10,11,12
```

### `haddock3`

Runs HADDOCK3 (Haddock) docking for nucleic-acid focused complexes, generating
ambiguous restraints from configured binder, target, and anchor chains.

- Env/path parameters: `haddock3_bin`.
- Backend-private parameters: `binder_chain`, `target_chains`, `anchor_chains`,
  `max_anchor_chains`, `nucleic_only`, `contact_cutoff`, `skip_if_contact`,
  `require_contact`, `sampling`, `ncores`, `restraint_distance`,
  `max_restraints`, `update_dynamic_binding_site`, `binding_site_mode`,
  `binding_site_max_distance`, `binding_site_min_distance`, and
  `max_binding_site_pairs`.
- Artifacts: HADDOCK work directory, generated restraint/config files, log file,
  and selected docked complex under `<out_dir>/predocker`.
- Failure mode: missing HADDOCK3 binary, invalid chains, or subprocess failure
  raises visibly.

```yaml
predocker:
  predocker_terms:
    haddock_nucleic:
      _type: haddock3
      binder_chain: A
      target_chains: [B]
```

The older `haddock3_nucleic` and `HADDOCK3_nucleic` spellings resolve to
the same implementation and the same shipped defaults. Explicit legacy
overrides are still read for the old spellings.

## Branch-Only Or Absent Types

Document a predocker as available only when the shared configuration
dispatch and the lazy native registry can resolve it. Keep unregistered
experimental predockers out of shared examples.

## Refactor Plan

- Treat `align` and `named_files` as the published structure-expression
  entry for Predocker and its direct consumers. For scores in `_condition`
  and results produced by aliases, follow the [shared reference contract](development/module_handoffs.md#references).
  It does not yet replace the existing expression entry or retire Mutator's
  `.<module_alias>.structure` spelling.
- Keep score-based `hotspot_reference_align` as a compatibility exception.
  A future structure-only path needs an explicit decision about who chooses
  the reference using scores before calling `align`. Do not turn a
  score-selected reference into a fixed reference during migration.
- Keep the current config shape and merge order.
- Keep `_condition` on `StructureProcessor`, evaluated through loss score context.
- For the new [Loss handoff](development/loss.md), gate downstream structure
  consumption on the Predocker outcome and provenance, not a readable path.
  A successful transform or explicitly configured fallback can supply
  coordinates. An input copy written on a soft failure is diagnostic only.
  The workflow handles failure or skips an optional step; Loss adds no
  docking failure penalty. The current path-only interface is not this contract.
- Keep env/path parameters backend-owned until an env contract migration is
  planned.
- Add new predocker types through the shared dispatch and lazy registry.
  Verify the effective defaults, alias overrides, artifacts and visible
  failures using the relevant CLI and native structure entry points.
- Close structure handoff with the actual Mutator input: the mobile assembly
  gets a distinct path, the original coordinates and scores do not change,
  and a second same-basename input cannot overwrite a cached artifact. Close
  each backend with its own native result; a dry-run or the fpocket centroid
  fallback is not a positive native pocket result. See the
  [implementation and acceptance ledger](architecture_convergence.md#predocker-unification-acceptance).
