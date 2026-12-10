# Atom-resolved pocket diagnostics

`astrolabe design pocket-diagnose` reports proposal targets from a bound complex,
its original ligand CCD and explicit cross-chain covalent bonds. It does not add a
loss term or change evaluator acceptance.

```
astrolabe design pocket-diagnose --structure parent.cif --ligand B 1 ZBV \
  --ccd ZBV.cif --covalent-bonds run-config.json --output pocket.json
```

The input may be PDB or mmCIF. The ligand selector is chain, author residue number
and component name. The CCD supplies exact atom identities, formal charges, bond
orders and hydrogen counts. Each declared ligand attachment replaces a flagged
leaving hydrogen; undeclared heavy atoms and missing endpoints are errors. The
Python API also accepts the native runtime's inline, possibly multi-block CCD.

The protein assignment is recorded explicitly: Asp/Glu negative, Lys/Arg positive,
neutral His with NE2-H, other residues neutral. RDKit places idealized hydrogen
coordinates while retaining all input heavy atoms. Alternative protonation,
histidine tautomers and flexible hydrogen orientations are not experimentally
resolved by this calculation. ZBV O1A/O2D retain the supplied CCD's acidic OH and
are separately flagged as uncertain in the bound state.

Bound-complex heavy-atom Shrake-Rupley SASA uses a 1.4 A probe and 960 sphere points.
The default burial ceiling is 0.5 A². A directional contact requires donor-acceptor
<=3.5 A, H-acceptor <=2.6 A, donor-H-acceptor >=120 degrees and every bonded heavy
neighbor-acceptor-H angle >=90 degrees. Atoms separated by at most three covalent
bonds are excluded. Distance-only candidates are retained separately. An atom
without a directional contact and below the burial threshold is a **geometric
BUN under this assignment**, not a Rosetta energy or experimentally confirmed BUN.
The full atom table covers the entire complex; proposal targets are the subset
within 8 A of a ligand heavy atom. The `--buried-sasa` override changes a scientific
threshold and is recorded in the output protocol.

Pocket voxels are probe-center space for a 1.2 A probe in a 6 A ligand shell, with
0.6 A grid spacing. These volumes are not interchangeable with physical cavity
volume from a different probe. Flood fill labels enclosed versus locally boundary
connected space. Water-facing versus membrane-facing labels require an explicit
membrane origin, normal and half-width in the input coordinate frame. Without it,
open space remains `open_environment_unknown`; the program never assumes the
prediction's Z axis is a membrane normal. `--voxel-spacing` is recorded and must
remain equal in a comparison.

The output is a JSON report, atom TSV and compressed voxel NPZ. Reports retain
input/CCD/source hashes, atom IDs, roles, SASA, partners, unmet reasons, chemistry
uncertainty, complete protocol and timing. `--compare parent.json` separates
retained-target repair, removed polar atoms, lost old contacts, new geometric BUN
and net voxel-volume change. A change of residue identity is reported as atom
removal even if the new residue reuses an atom name. Callers must require
`protocol_unchanged` before interpreting numerical differences.

Validation: four geometric controls in `tests/test_pocket_targets.py` distinguish
proper direction from distance-only contact, covalent exclusions from general
same-residue contacts, heavy-atom occlusion and removal from repair. The real TMP15
step 146 CLI replay produced 2013 heavy atoms, 606 polar atoms and four pocket
geometric targets (A20 NE, A112 OG, ZBV ND and NA); this evidence is independent of
RF3 validation and does not assert improvement from a generated sequence.

## Target-driven local repair sources

The canonical finite geometry-source inspection command is:

    astrolabe design pocket-repair --diagnosis pocket.json --binder-chain A \
      --mutable-positions 4 6 17 --pair-library native-pairs.json \
      --ligand-placements placements.jsonl --index-cache existing-cache/pairs \
      --output repair-nodes.json

Positions are zero-based polymer order. The caller supplies its effective mutation
mask; explicit protected positions and covalent endpoints further narrow it.
The diagnosis must match the exact parent structure hash. The Python
build_repair_nodes API accepts index_cache=None for process-only caching;
an explicit cache directory reuses validated static library data across processes.
The cache is an engineering resource, not a scientific search restriction.

pocket_repairs owns candidate sources, pocket_node_geometry owns local
chemical/contact/clash evidence, and pocket_pair_index conservatively indexes
the existing native pair geometry. They produce nodes for the shared proposal
combinator. They do not own sequence RNG, evaluator acceptance, prediction calls,
or another design loop.

The sources retain original KEEP rotamers, actual ligand-CG placements, alanine
truncations of mutable sidechain BUN targets, parent-observed polar/nonpolar
rotamers, and all eligible families and rotamers in the supplied natural pair
library. Nonpolar cavity and protein/backbone partner options do not need a
ligand anchor. Pair endpoints use the native six-anchor proper Kabsch transform,
complete canonical sidechains, attachment checks, source-contact annotations and
final directional chemistry. Source motifs and the frozen parent supply geometry;
another project's designed structures are not candidate templates.

Nodes retain the complete sidechain atom-name/coordinate/element mapping,
identity, author residue number, source provenance, original-target effects,
removed-target IDs, directional contacts, and unresolved polar obligations.
A mainchain target cannot be removed by changing the residue's sidechain identity.
Old mutable sidechain collisions become conditional_replacements; collisions
with fixed backbone, fixed sidechains or ligand reject the option. A candidate
pair is also checked for its two new sidechains' mutual collision.

required_partner_sets gives one or more disjunctions of actual compatible node
IDs. Every set must have a selected member. An empty set is unsatisfiable.
These supports are computed by polar-atom direction and include KEEP nodes.
A center rotamer can support several partners; it is not restricted to the one
pair motif that introduced it. A node's newly unsatisfied polar atom becomes a
mandatory support requirement only when fixed heavy atoms plus the node's own
sidechain already establish burial. Removing all other mutable sidechains gives
an upper bound on its SASA under the same sampled-sphere protocol. Other polar
obligations require the complete selected-preview diagnosis; they are not
automatically called BUNs.

Cavity evidence uses the original diagnosis's voxel grid. Each node reports
filled and freed global flattened voxel IDs, making union coverage and added
void space auditable. A truncation can remove a polar target while increasing
void space. The final preview comparison recomputes all polar atoms and cavities.
Native mmCIF preview export retains numerical heavy-atom precision; ordinary
three-decimal structure export can otherwise move a ligand-derived voxel grid.

Default source enumeration is exhaustive. The optional --max-candidates is
an explicit work quota and reaching it reports search_exhausted=false; it is
not a declaration that the full source has been explored. Source exhaustion is
separate from the shared combinator's graph-visit limit and sequence deduplication.
KEEP and same-identity repacks are geometry choices; only actual sequence identity
changes consume mutation counts.

## Comparison and boundary interpretation

new_geometric_buns covers all complex polar atoms, including new defects just
outside the original pocket target radius; new_pocket_geometric_buns is its
pocket subset. Changing a residue's identity preserves its unchanged mainchain
polar atoms. A sidechain chemical replacement that reuses an atom name is
reported as replacement even if the geometric contact survives. Reports separate
lost geometric contacts from contacts whose endpoint chemistry changed.

For a supplied membrane frame, open-space labels follow local boundary
connectivity. Free boundary cells are divided by depth into water and membrane
seeds, then flooded separately. The result distinguishes
open_water_boundary_only, open_membrane_boundary_only and
open_both_boundaries. An intramembrane voxel connected through an axial water
channel is therefore not classified by its own depth alone. These are connections
within the finite local box, not a claim about an unmodelled bulk-solvent path.

Validation includes native fixed-partner and reference-restoration budget
controls, same-identity inventory retention, strict batched library validation,
mainchain-polar preservation/support, and fixed-versus-mutable burial controls.
The explicit frozen-parent replay in test_pocket_repair_science.py uses the
canonical diagnosis CLI on a full S112A preview. It requires exact retention of
all untouched heavy coordinates and records polar removal separately from
directional repair, new BUNs, lost contacts and added void space. It is geometry
evidence; RF3 validation remains a separate native-run obligation.

Declared covalent bonds also carry independent coordinate evidence: endpoint
elements, actual distance, RDKit covalent-radius sum and their ratio. A transparent
0.8–1.2 times radius-sum envelope identifies gross short/long distance outliers.
Its pass count is a radius sanity-screen count, not a chemically valid-model
count. Geometry validity remains unestablished without appropriate bond-angle,
torsion, constraint-residual or strain-energy evidence. No prediction output is
removed and no evaluator acceptance condition is changed by this report.

Comparison checks include polar and cavity protocols, membrane frame, original
ligand CCD hash, protonation assignment and declared covalent bonds.
cavity_grid_unchanged separately identifies whether voxel origins and dimensions
are identical; a fixed-ligand preview should satisfy this check.

Transferred membrane frames are compared by reference hash, transfer protocol,
reference chain, range definition and half-width when that provenance is present.
Their origins/normals may change under a rigid coordinate transformation.
membrane_frame_unchanged and per-structure source-hash binding are separate
evidence fields. Manual frames without provenance cannot establish an unchanged
method when their coordinates differ.

Enclosed component counts and volumes are clipped to the same ligand shell as the
pocket total. Component details retain original grid voxel IDs and centroids.
Separate local_domain_enclosed fields describe the whole bounding box; they may
include enclosed cells outside the ligand shell and must not be summed as the
pocket volume.
