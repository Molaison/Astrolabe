"""Prepare unpaired MSAs for explicitly selected AF3 antibody chains."""

import dataclasses
import datetime
import logging
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

SUBSETS = ("VHH", "IgG")
_DB_FILES = {
    "uniref90_database_path": "uniref90_2022_05.fa",
    "small_bfd_database_path": "bfd-first_non_consensus_sequences.fasta",
    "mgnify_database_path": "mgy_clusters_2022_05.fa",
    "uniprot_cluster_annot_database_path": "uniprot_all_2021_04.fa",
}


@dataclasses.dataclass(frozen=True)
class TurboAbSettings:
    selection: Mapping[str, Mapping[str, str]]
    databases: Mapping[str, Path]
    jackhmmer: Path
    workers: int

    def database_files(self):
        return (directory / name for directory in self.databases.values() for name in _DB_FILES.values())


def turboab_settings(config, *, check_paths, allow_unresolved=False):
    """Validate the coordinator settings without importing native AF3."""
    selection = config.get("turboab")
    if selection is None or (allow_unresolved and isinstance(selection, str) and "${" in selection):
        return None
    if not isinstance(selection, Mapping) or not selection:
        raise ValueError("expected a nonempty mapping of folding states to antibody chains")
    for state, chains in selection.items():
        if not isinstance(state, str) or not state.strip() or not isinstance(chains, Mapping) or not chains:
            raise ValueError(f"expected a nonempty chain mapping for folding state {state!r}")
        for chain, subset in chains.items():
            if not isinstance(chain, str) or not chain.strip():
                raise ValueError(f"{state}: expected a physical chain ID, got {chain!r}")
            if subset not in SUBSETS and not (
                allow_unresolved and isinstance(subset, str) and "${" in subset
            ):
                raise ValueError(f"{state}.{chain}: select VHH or IgG")
    if config.get("run_data_pipeline") is True:
        raise ValueError("cannot combine with run_data_pipeline")

    paths = config.get("datapipeline", {})
    if not isinstance(paths, Mapping):
        raise ValueError("datapipeline settings are required")
    db_root = paths.get("turboab_db_dir")
    if db_root is None:
        db_root = os.environ.get("ASTROLABE_TURBOAB_DB")
    if not isinstance(db_root, str) or not db_root.strip() or db_root == "???":
        if not allow_unresolved:
            raise ValueError("set ASTROLABE_TURBOAB_DB or datapipeline.turboab_db_dir")
    command = paths.get("jackhmmer_binary_path")
    if command is not None and (not isinstance(command, str) or not command.strip()):
        raise ValueError("datapipeline.jackhmmer_binary_path must be a command or path")
    workers = paths.get("jackhmmer_n_cpu", 8)
    if (type(workers) is not int or workers < 1) and not (
        allow_unresolved and isinstance(workers, str) and "${" in workers
    ):
        raise ValueError("datapipeline.jackhmmer_n_cpu must be a positive integer")
    if not check_paths:
        return None

    from astrolabe.pre_eval_hooks.af3_antibody_msa_cache import _resolve_af3_turboab_db_dir

    subsets = {subset for chains in selection.values() for subset in chains.values()}
    root = Path(os.path.expandvars(db_root)).expanduser().resolve()
    # A direct subset directory must match the selected subset when its name
    # identifies it. A common root can supply both subdirectories.
    if not root.is_dir():
        raise FileNotFoundError(f"AF3 TurboAb database directory does not exist: {root}")
    databases = {}
    subset_names = {name.lower() for name in SUBSETS}
    for subset in sorted(subsets):
        direct = (
            len(subsets) == 1 and not (root / subset).is_dir()
            and (root.name.lower() == subset.lower() or root.name.lower() not in subset_names)
        )
        databases[subset] = _resolve_af3_turboab_db_dir(
            root, subset=subset, required_files=tuple(_DB_FILES.values()), allow_direct=direct,
        ).resolve()
    executable = shutil.which(os.path.expanduser(command or "jackhmmer"))
    if executable is None:
        raise ValueError(f"Jackhmmer executable not found: {command or 'jackhmmer'}")
    selection = {state: dict(chains) for state, chains in selection.items()}
    return TurboAbSettings(selection, databases, Path(executable).resolve(), workers)


class TurboAbMsa:
    def __init__(self, settings: TurboAbSettings):
        from alphafold3.data.pipeline import DataPipeline, DataPipelineConfig

        self.settings = settings
        self.pipelines = {
            subset: DataPipeline(DataPipelineConfig(
                jackhmmer_binary_path=str(settings.jackhmmer),
                jackhmmer_n_cpu=settings.workers,
                nhmmer_binary_path="",
                hmmalign_binary_path="",
                hmmsearch_binary_path="",
                hmmbuild_binary_path="",
                ntrna_database_path=os.devnull,
                rfam_database_path=os.devnull,
                rna_central_database_path=os.devnull,
                seqres_database_path=os.devnull,
                pdb_database_path=str(directory),
                max_template_date=datetime.date.max,
                **{field: str(directory / filename) for field, filename in _DB_FILES.items()},
            ))
            for subset, directory in settings.databases.items()
        }

    def prepare(self, state, fold):
        from alphafold3.common.folding_input import ProteinChain as NativeProteinChain
        from astrolabe.core.folding_input import ProteinChain

        selection = self.settings.selection.get(state)
        if selection is None:
            return fold
        chains_by_id = {chain.id: chain for chain in fold.chains}
        for chain_id in selection:
            if not isinstance(chains_by_id.get(chain_id), ProteinChain):
                raise ValueError(f"AF3 TurboAb {state}.{chain_id}: expected a protein chain")
        chains = []
        for chain in fold.chains:
            subset = selection.get(chain.id)
            if subset is not None:
                # AF3 caches exact sequences by search configuration and skips
                # template search when given an explicit empty template list.
                result = self.pipelines[subset].process_protein_chain(
                    NativeProteinChain(id=chain.id, sequence=chain.sequence, ptms=[], templates=[]),
                )
                if not result.unpaired_msa:
                    raise RuntimeError(f"AF3 TurboAb {state}.{chain.id}: AF3 returned no unpaired MSA")
                logging.info(
                    "AF3 TurboAb %s.%s: %s from %s, %d unpaired MSA rows",
                    state, chain.id, subset, self.settings.databases[subset],
                    sum(line.startswith(">") for line in result.unpaired_msa.splitlines()),
                )
                chain = dataclasses.replace(chain, unpaired_msa=result.unpaired_msa)
            chains.append(chain)
        return dataclasses.replace(fold, chains=chains)
