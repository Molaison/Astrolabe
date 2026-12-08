"""Install the antibody search FASTAs published with AF3-TurboAb."""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

SUBSETS = ("VHH", "IgG")
PROTEIN_DATABASES = {
    "uniref90_database_path": "uniref90_2022_05.fa",
    "small_bfd_database_path": "bfd-first_non_consensus_sequences.fasta",
    "mgnify_database_path": "mgy_clusters_2022_05.fa",
    "uniprot_cluster_annot_database_path": "uniprot_all_2021_04.fa",
}
TURBOAB_FASTAS = (*PROTEIN_DATABASES.values(), "pdb_seqres_2022_09_28.fasta")
RELEASE = "17153101"
RELEASE_URL = f"https://zenodo.org/records/{RELEASE}"
DATABASE_ENV = "ASTROLABE_TURBOAB_DB"

_ARCHIVE = "AF3_customMSA.zip"
_URL = f"{RELEASE_URL}/files/{_ARCHIVE}"
_SHA256 = "fbd2bd1f80407be65d59e248a16ebd44bae53b75aaebae3ca893ca0fe4d09e8e"
_DOWNLOAD_BYTES = 21_577_178
_SOURCE_SUBSETS = {"VHH": ("AF3_customMSA_Nb", "Nb"), "IgG": ("IgG", "IgG")}


def managed_database(clone_root: Path) -> Path:
    return clone_root / "af3-turboab" / f"zenodo-{RELEASE}" / "AF3_customMSA"


def validate_existing_database(database: Path) -> None:
    """Check an existing database supplied by the site."""
    candidates = (database, *(database / subset for subset in SUBSETS))
    if not any(all((path / name).is_file() for name in PROTEIN_DATABASES.values()) for path in candidates):
        raise FileNotFoundError(f"AF3-TurboAb search FASTAs are missing under {database}")


def _validate_managed_database(database: Path) -> None:
    paths = (database / subset / name for subset in SUBSETS for name in TURBOAB_FASTAS)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"AF3-TurboAb database is incomplete. Missing {', '.join(missing)}")


def install_database(database: Path) -> None:
    """Download the pinned archive and publish the normalized directory once."""
    import fcntl

    from astrolabe.utils.asset_download import download_url

    database.parent.mkdir(parents=True, exist_ok=True)
    with database.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if database.exists():
            _validate_managed_database(database)
            return
        archive = download_url(
            _URL, database.parent / _ARCHIVE, minimum_size=_DOWNLOAD_BYTES,
            expected_sha256=_SHA256,
        )
        with tempfile.TemporaryDirectory(dir=database.parent, prefix=".turboab-") as staging:
            staged_database = Path(staging) / database.name
            with zipfile.ZipFile(archive) as source:
                for subset, (source_dir, prefix) in _SOURCE_SUBSETS.items():
                    target_dir = staged_database / subset
                    target_dir.mkdir(parents=True)
                    for name in TURBOAB_FASTAS:
                        member = f"AF3_customMSA/{source_dir}/{prefix}_{name}"
                        with source.open(member) as stream, (target_dir / name).open("xb") as output:
                            shutil.copyfileobj(stream, output)
            _validate_managed_database(staged_database)
            os.replace(staged_database, database)
