"""Model ownership metadata without importing model frameworks."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from astrolabe.structure_processors.hole_assets import DIRECT_HOLE_LOSSES
from astrolabe.config.loss_config import BINDCRAFT_DSSP_LOSSES, DSSP_LOSSES, TMSCORE_LOSSES
from astrolabe.evaluators.rna_backend_catalog import RNA_BACKENDS
from astrolabe.config.startup_dependencies import DALPHABALL_LOSSES


@dataclass(frozen=True)
class Backend:
    name: str
    component: Literal["evaluator", "mutator", "initializer", "processor", "loss"]
    aliases: tuple[str, ...]
    software: tuple[str, ...]
    execution: Literal["daemon", "in_process", "subprocess", "custom", "local", "tool"]
    detail: str


BACKENDS = (
    Backend("alphafold3", "evaluator", ("alphafold3",), ("alphafold3",), "daemon",
            "AF3 parameter owner and explicit service_socket attachment are available."),
    Backend("alphafold2", "evaluator", ("alphafold2",), ("alphafold2",), "daemon",
            "One loaded RunModel is shared by configured oligomers in its model owner."),
    Backend("rf3", "evaluator", ("rf3",), ("rf3",), "daemon",
            "The isolated runner retains inference engines and their RNG state."),
    Backend("esmfold", "evaluator", ("esmfold",), ("esmfold",), "daemon",
            "The model owner retains the ESMFold v1 model."),
    Backend("esmfold2", "evaluator", ("esmfold2",), ("esmfold2",), "daemon",
            "Biohub ESMFold2 uses an independent interpreter and checkpoint family."),
    Backend("chai1", "evaluator", ("chai1",), ("chai1",), "daemon",
            "The owner caches Chai components and preserves CPU offload between calls."),
    Backend("boltz", "evaluator", ("boltz",), ("boltz",), "daemon",
            "The owner retains Boltz 1; this is not a Boltz 2 model substitution."),
    Backend("protenix", "evaluator", ("protenix",), ("protenix",), "daemon",
            "The owner retains the model; prediction and result dumping are one request."),
    Backend("opendde", "evaluator", ("opendde",), ("opendde",), "daemon",
            "OpenDDE uses its own interpreter and chemistry assets."),
    Backend("mol1", "evaluator", ("mol1", "mol-1"), ("mol1",), "daemon",
            "Pinned Molence auto base/Constraint; protein/MSA/SITE/CONTACT/EXCLUSION only. Native qualification pending."),
    Backend("rhofold", "evaluator", ("rhofold",), ("rhofold",), "daemon",
            "The owner retains the RNA model and performs device transfers."),
    *(Backend(name, "evaluator", (name,), (name,), "daemon",
              "Single RNA chain; explicit CPU preparation, device inference and CPU output.")
      for name in RNA_BACKENDS),
    Backend("sequence", "evaluator", ("sequence",), (), "local",
            "Sequence-only evaluation without structures or synthetic confidence."),
    Backend("bioemu2", "evaluator", ("bioemu2",), ("bioemu2",), "daemon",
            "Resident model; query-only MSA and first physicality-passing frame. Legacy subprocess is explicit."),
    Backend("generated_structure", "evaluator", ("generated_structure",), (), "local",
            "Exact generated_unrefolded coordinates; not independent refolding or confidence."),
    Backend("dummy", "evaluator", ("dummy",), (), "local", "No model weights."),
    Backend("rosetta_crystal", "evaluator", ("rosetta_crystal",), ("pyrosetta",), "local",
            "PyRosetta scoring has no neural model weights."),
    Backend("ligandmpnn", "mutator",
            ("mpnn", "ligandmpnn", "grouped_ligandmpnn", "ProteinMPNN", "MultistateProteinMPNN",
             "multistate_proteinmpnn", "FarApartTiedMultitargetLigandMPNN",
             "far_apart_tied_multitarget_ligandmpnn", "membranempnn"),
            ("ligandmpnn",), "daemon", "The owner retains the selected MPNN model subtype."),
    Backend("proton_pottsmpnn", "mutator",
            ("proton_pottsmpnn", "Proton-PottsMPNN"), ("proton_pottsmpnn",), "daemon",
            "Native joint Potts proposals and fixed-context state scoring; not positional probabilities."),
    Backend("dynamicmpnn", "mutator", ("dynamicmpnn",), ("dynamicmpnn",), "daemon",
            "Pinned resident two-state factory or explicit compatible custom factory; source and checkpoint are explicit."),
    Backend("nemo", "mutator", ("nemo",), (), "daemon",
            "Site-provided NeMO source, interpreter and checkpoint; global membrane tag and a single native joint sequence."),
    Backend("vdm_pair", "mutator", ("vdm_pair",), ("vdm_pair",), "daemon",
            "Local geometry and CPU proposal batches use a v1/v2 pair library and optional site map. "
            "A shared Proton scorer is selected by ProtonPottsMPNN.runtime_key."),
    Backend("vdm_ligand", "mutator", ("vdm_ligand",), ("vdm_ligand",), "subprocess",
            "The selected Designer interpreter, source, COMBS database and atom map supply ligand placements."),
    Backend("vdm_proton", "mutator", ("vdm_proton",), ("proton_pottsmpnn",), "daemon",
            "The Proton owner consumes a bound vdM pair or a validated historical packet."),
    Backend("rfd4", "mutator", ("rfd4",), ("rfd4",), "daemon",
            "R7 native sequence/structure proposals with content-addressed generated_unrefolded artifacts."),
    Backend("carbondesign", "mutator", ("carbondesign",), ("carbondesign",), "daemon",
            "The owner retains its model and feature assets."),
    Backend("esmif", "mutator", ("esmif",), ("esmif",), "daemon",
            "The owner retains ESM-IF1; the coordinator reconstructs only its alphabet."),
    Backend("esm2", "mutator", ("esm2",), ("esm2",), "daemon",
            "The owner retains ESM2; the coordinator reconstructs only its alphabet."),
    Backend("esm3", "mutator", ("esm3",), ("esm3",), "daemon",
            "The owner retains the selected ESM3 model; prompt preparation stays local."),
    Backend("dplm", "mutator", ("dplm",), ("dplm",), "daemon",
            "The DPLM runner retains its model and sample-bank policy."),
    Backend("nampnn", "mutator", ("nampnn",), ("nampnn",), "daemon",
            "NA-MPNN preserves mixed protein, DNA and RNA design semantics."),
    Backend("local_mutation", "mutator", ("mcmc", "pore_blocker_mcmc", "xmix", "motifbreaker"),
            (), "local", "Proposal batches use a resident CPU worker; the legacy path is local. No model weights."),
    Backend("rfd3", "initializer", ("rfd3", "rfd-3"), ("rfd3",), "daemon",
            "The RFD3 engine uses an isolated Foundry interpreter."),
    Backend("dplm_initializer", "initializer", ("dplm",), ("dplm",), "daemon",
            "Initialization uses the configured DPLM runner."),
    Backend("from_mutator", "initializer",
            ("from_mutator",), (), "local",
            "Consumes initial coordinates and the selected sequence-designer mutator."),
    Backend("sequence_sampling", "initializer",
            ("sequence_sampling",), (), "local",
            "Initial sequence construction is local."),
    Backend("rapidock", "processor", ("RAPiDock",), ("rapidock",), "daemon",
            "Standalone runtime only; RAPiDock is temporarily disabled as a predocker."),
    Backend("small_molecule", "processor", ("small_molecule",), (), "custom",
            "Method selects an existing docking, geometry or PLACER implementation."),
    Backend("chemnet_placer", "processor", ("chemnet_placer",), ("chemnet_placer",), "daemon",
            "The owner retains a manually installed PLACER model; inputs are request-scoped."),
    Backend("autodock_gpu", "processor", ("autodock_gpu",), ("autodock-gpu",), "tool",
            "Uses AutoDock-GPU, AutoGrid, Open Babel and Meeko."),
    Backend("autodock_vina", "processor", ("autodock_vina",), ("autodock-vina",), "tool",
            "Uses Vina, Open Babel and Meeko."),
    Backend("haddock3", "processor", ("haddock3", "haddock3_nucleic", "HADDOCK3_nucleic", "haddock3-nucleic"),
            ("haddock3",), "tool", "Uses the selected HADDOCK3 executable."),
    Backend("symmetry_canonicalizer", "processor", ("symmetry_canonicalizer",), (), "custom",
            "RPXDock software is selected by backend: rpxdock."),
    Backend("ligand_fpocket_alignment", "processor", ("ligand_fpocket_alignment",),
            ("openbabel", "fpocket", "prody"), "tool",
            "Uses ProDy to split the inputs, Open Babel to convert mmCIF, and fpocket to locate the pocket."),
    Backend("ligand_centroid_alignment", "processor", ("ligand_centroid_alignment",),
            ("openbabel", "prody"), "tool",
            "Uses ProDy to split the inputs and Open Babel to convert mmCIF."),
    Backend("all_alanine", "processor", ("all_alanine",),
            ("biotite",), "local", "Uses Biotite to rewrite selected amino acids."),
    Backend("geometry", "processor",
            ("dimer_interface_placer", "align", "hotspot_reference_align"),
            (), "local", "Geometry operations have no neural model weights."),
    Backend("usalign", "loss", tuple(sorted(TMSCORE_LOSSES)), ("usalign",), "tool",
            "The TM-score losses call USalign."),
    Backend("odesign_tmscore", "loss", ("odesign_tmscore",), ("odesign-tmscore",), "tool",
            "Uses the selected upstream TMscore executable or compiles the selected C++ source."),
    Backend("dssp", "loss", tuple(sorted(DSSP_LOSSES | BINDCRAFT_DSSP_LOSSES)), ("dssp",), "tool",
            "BindCraft metrics try mkdssp and dssp on PATH; the other DSSP losses can take dssp_path."),
    Backend("ananas", "loss", ("ananas_rmsd_raw", "ananas_rmsd_norm"), ("ananas",), "tool",
            "AnAnaS computes the symmetry RMSD."),
    Backend("hole", "loss", tuple(sorted(DIRECT_HOLE_LOSSES)), ("hole",), "tool",
            "Direct pore scans use a HOLE executable and a radius file."),
    Backend("dalphaball", "loss", tuple(sorted(DALPHABALL_LOSSES)), ("pyrosetta", "dalphaball"), "tool",
            "Rosetta packing measurements use the selected DAlphaBall executable."),
    Backend("ph_binding_endpoint", "loss", ("ph_binding_endpoint",), (), "custom",
            "Metric-specific worker: rosetta/fa_elec use PyRosetta, wyman uses PROPKA, proton uses Proton."),
    Backend("ph_core_network", "loss", ("ph_core_network",), ("pyrosetta",), "custom",
            "Only metric: release can request the shared Proton scorer."),
)


def normalize_initializer_mode(value: object) -> str:
    """Normalize a mode's spelling, without interpreting an initializer config."""
    # Use the existing config migration table, not a second set of aliases.
    from astrolabe.initializers.config import _ALIASES

    mode = str(value or "").strip().lower()
    return _ALIASES.get(mode, mode)


def get_backend(name: str, *, component: str | None = None) -> Backend:
    records = [record for record in BACKENDS
               if component is None or component == record.component]
    matches = [record for record in records if name == record.name]
    if not matches:
        matches = [record for record in records if name in record.aliases]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous backend {name!r}; specify its component.")
    return matches[0]


def catalog_payload() -> list[dict]:
    return [asdict(record) for record in BACKENDS]
