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
