"""CLI paths the launcher must make visible inside a container.

Keep this data-only module importable before the CLI dependencies are installed.
"""

INPUT = "--input"
STRUCTURE = "--structure"
TARGET_HOMOLOGY = "--target-homology"
OUT_DIR = "--out-dir"
OUT = "--out"
SERVICE_SOCKET = "--service-socket"
CONFIG_DIR = "--config-dir"
STANDALONE = "--standalone"
OVERLAY = "--overlay"
SHORT_PATH = "-o"  # --overlay for run, --out-dir for design presets
OVERRIDES_FILE = "--overrides-file"
MUTABLE_POSITIONS = "--mutable-positions"
SPHERES = "--spheres"
MSA = "--msa"
LIGAND_CONFORMER = "--ligand-conformer"
MANIFEST = "--manifest"
CONFIG_YAML = "--config-yaml"
FROM_RESULTS = "--from-results"
OUT_HTML = "--out-html"
PROTOCOL = "--protocol"

PATH_OPTIONS = frozenset({
    INPUT, STRUCTURE, TARGET_HOMOLOGY, OUT_DIR, OUT, SERVICE_SOCKET,
    CONFIG_DIR, STANDALONE, OVERLAY, SHORT_PATH, OVERRIDES_FILE,
    MUTABLE_POSITIONS, SPHERES, MSA, LIGAND_CONFORMER, MANIFEST, CONFIG_YAML,
    FROM_RESULTS, OUT_HTML, PROTOCOL,
})

# The launcher mounts these options only for membrane-composition.
CONFIG = "--config"
MEMBRANE_PATH_OPTIONS = frozenset({"--native-input", "--stats", "--proposal", CONFIG, "--targets"})
SELECTED_STRUCTURES = "--selected-structures"  # consumes more than one value

HYDRA_PATH_OVERRIDE_KEYS = frozenset({
    "out_dir",
    "raw_model_results_dir",
    "profiling.output_dir",
    "evaluator.alphafold3.jax_compilation_cache_dir",
})
