# Target-driven vdM pocket proposals

The existing `vdm_ligand` Mutator consumes ligand-CG placements and, when explicitly
enabled, natural protein-pair motifs and parent-observed rotamers. Trial remains
the owner of the sequence budget, RNG seed, acceptance and Evaluator dispatch.
The target graph proposes a complete local geometry; its support labels are not
RF3 results or proof that a buried-unsatisfied atom was repaired.

## Configuration and ownership

Start from the existing `examples/06_tmp15_vdm.overlay.yaml`. The indexed Designer
requires its native `--placement_manifest`, `--mutable_sites_json` and
`--index_cache` options. Add the following settings to the selected vdM alias:

```yaml
placement_format: manifest
index_cache: ${oc.env:VDM_INDEX_CACHE}
pocket_repairs: true
pair_library_path: ${oc.env:VDM_PAIR_LIBRARY}
fallback_to_all_mutable_if_selector_empty: false
map_sequence_positions_to_pdb_residues: true
```

`pocket_repairs` additionally requires `multi_site: true`, an explicit natural
pair library and the active custom ligand CCD. `placement_format: pdb` and
`pocket_repairs: false` retain the earlier ligand-only intake. An empty selector
never expands the mutation mask. The live stage budget counts changed sequence
positions; KEEP and same-identity repacking consume no sequence edit.
The local geometry separately permits at most four changed or repacked sites.
KEEP retains the original coordinates and does not consume a geometry site;
same-identity repacking does. Thus repacking cannot bypass the 3–4-site scope.

Startup checks the selected modes and required native Designer capabilities
before model dispatch. The two selector compatibility flags have the fixed
semantics shown above; unsupported values fail rather than changing numbering
or widening the mask. Source admission permits this multi-site adapter to consume
an explicitly bound covalent complex, checks the ligand CCD and the original
mmCIF connection table, and rejects malformed or inconsistent connections.

| Owner | Responsibility |
|---|---|
| Designer `indexed_cg_search` | Masked, exact CG range queries over static, mmap-backed source indices |
| `vdm_ligand_manifest` / `vdm_ligand_bank` | Validate source, mask, atom topology and parent identity; store compact geometry and stable sampling order |
| `pocket_chemistry` / `pocket_targets` | Atom-resolved bound-complex chemistry, directional H bonds, SASA and cavity diagnostics |
| `pocket_repairs` / `pocket_node_geometry` / `pocket_pair_index` | Natural local nodes, conservative target queries, fixed collision checks and explicit partner obligations |
| `pocket_repair_search` | Sparse compatibility, arc consistency and forward checking within the current edit budget |
| `vdm_ligand_repairs` | Bind the diagnostic and repair inventory to the existing frozen-parent pool |
| Existing Trial supply and recovery owners | Bounded prefetch, parent invalidation, dispatched-sequence deduplication and accepted-state transitions |

## State and search boundaries

Static CG indices are keyed by source metadata and atom correspondence, so a new
parent can reuse them. A parent placement bank is still coordinate-dependent.
The explicitly selected index cache also owns a `pairs` subdirectory for the
validated protein-pair source and static arrays; the source library remains
read-only. Parent collision caches store immutable placement contacts and pair
geometry. Each combination still decides which old sidechains are removed;
acceptance is never cached independently of the selected replacements.
Manifest-mode parent identity also includes the actual mutation mask and excluded
identities; repair mode adds the explicit CCD and pair-library reference.

The graph retains distinct rotamers of one sequence until it compares local
target coverage and occupied original void voxels. It then deduplicates by
sequence before RF3. Conditional collisions with an old mutable sidechain require
a compatible replacement at that site. Fixed backbone, ligand and protected
covalent endpoints remain hard constraints. A required partner cannot be the
node itself; one rotamer may support several ligand/protein relationships.

Search uses at most 8,192 visited assignments per draw. Hitting this work bound
reports `vdm_ligand_sampling_limit`, not exhaustion. A complete search with no
unseen supported sequence reports `vdm_ligand_repair_space_exhausted`; a graph
without supported targets reports `vdm_ligand_no_eligible_repairs`. These outcomes
are registered proposal rejections and never create an Evaluator score. Native
ligand C_score remains a sampling heuristic; motifs without that score use
uniform weight. No local support metric replaces the configured acceptance loss.

## Diagnostic interpretation and validation

`astrolabe design pocket-diagnose` and `astrolabe design pocket-repair` are the
public diagnostic entries. A repair can form a new H bond, remove an old polar
atom, lose an old partner or change cavity volume; these are separate outcomes.
Idealized hydrogen positions and assumed protonation are reported explicitly.
Surface polar atoms are not automatically called BUNs. Water/membrane exposure
requires a verified membrane frame; absent that frame, open space stays unknown.

The complete candidate preview and every valid RF3 sample must be diagnosed
independently. Preserve the original evaluator seed, recycles, sample count,
diffusion steps, CCD, covalent endpoints and acceptance settings during a paired
comparison. Report valid sample denominators, candidate limits and rejected
draws. Runtime validation additionally records cold pool creation, same-parent
draws, new-parent rebuilds and time when an available Evaluator has no candidate.

`tests/test_pocket_repair_search.py` covers exact partner obligations, shared
centres, reciprocal replacement, KEEP budgets, 3–4-site composition, collision
rejection, sequence deduplication and deterministic reconstruction. These are
labelled geometric controls. `verification/trial/ligand-vdm/01_replay.py` exercises
the actual Trial with a delayed synthetic source, including parent changes and
cut/resume; it is neither COMBS nor an RF3 performance measurement. Real TMP15
and TY3 evidence belongs to the task's recorded run, input and source manifests.

## Pair scan and timing

The mutator's existing optional `scan_workers` setting (integer 1–32) now
controls both the indexed Designer thread request and the natural-pair scan.
For `astrolabe design pocket-repair`, use `--scan-workers N`. Omission leaves
the pair stage serial. The scan partitions first-site choices and returns the
original iteration order. A single first-site query cannot use all workers.
Keep BLAS threading and the number of allocated CPU cores in the run record.

`pocket_pair_index` applies conservative distance and rotation bounds before
the full rigid fit. `pocket_polar_support` indexes donor hydrogens and acceptors
per parent, checks both directions and delegates numerical ties to the same
scalar geometry check as the atom report. The cache never supplies a previous
parent's support edges. The candidate metadata includes `repair_phase_times`,
`repair_pair_timings`, `repair_preparation_seconds`, `geometry_seconds` and
`draw_seconds`. Phase counters can overlap. Use a wall-clock measurement for
end-to-end throughput and the recorded proposal-supply windows for waits.
The proportion of empty queue observations cannot by itself establish the
duration for which an Evaluator waited.

The occupancy count ranks pre-existing voxels covered by a proposed geometry.
Evaluate net volume by recomputing the full grid after the edit, including
vacated sidechain volume. Report enclosed and boundary-connected volumes
separately. For a covalent ligand, verify both the recorded bond and its
coordinate geometry per sample. A retained connection record does not
guarantee that the predicted coordinates have a plausible bond length.

In `proposal_steps/readiness.json`, `starvation_wait_ns` includes producer
waits on rejected draws. `rejected_wait_ns` is the subset for those draws.
`rejected_draws` and `rejected_empty_draws` count them separately from
`evaluator_request_slots`. A run can end with no dispatchable proposal. Its
final waiting time is persisted even when every remaining draw is rejected.

## Optional local-first scheduling

Set `local_first: true` on a `pocket_repairs: true` alias to make the first
candidate of each new parent available before the full natural-pair scan.
The default is false. This changes proposal order and can change which
sequences reach the Evaluator. Keep the two protocols separate in benchmarks.

The first draw uses the full masked ligand-CG results, parent-derived local
rotamers, depolarization and the same compatibility search. Its claim window
ends at that draw. A subsequent request on the same parent uses the complete
pair graph and excludes dispatched or reserved sequences. A parent accepted
on its first proposal need not build a pair graph. Later full draws retain the
normal bounded prefetch window. This policy does not remove the cost of the
first complete scan when a parent persists.

Only a proven empty local space permits a full lookup with the original
seed and budget. An attempt limit remains an explicit rejection. Neither an
unknown request nor an unavailable producer authorizes a replacement draw.
Telemetry records `repair_scope` (local or full) and a reason when the
local set was exhausted. Only the complete graph is retained in a parent
pool. Sequence history and the configured policy travel with checkpoints.

A bounded local search that hits its attempt limit without dispatch does not
consume the local head. The next seeded attempt still starts locally, so a run
with only such rejections can finish without a full scan. Use the default mode
when complete pair coverage on the first attempt is required.
