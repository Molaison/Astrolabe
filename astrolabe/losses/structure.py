import logging
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from astrolabe.core.chain_resolution import chain_ids_for_oligo, resolve_single_chain_id
from astrolabe.utils.mmcif_ids import int_id_to_str_id

from astrolabe.config.loss_config import parse_tmscore_selector, resolve_structure_loss_selectors, validate_biotite_sasa_pair
from astrolabe.losses.base import loss_registry, resolve_loss_runtime_context
from astrolabe.losses.structure_cache import (
    get_or_compute,
    load_biopdb_model_copy,
    load_readonly_model,
)
from astrolabe.selectors.measurement import CoordinateSelection
from astrolabe.selectors.selection import SelectionContext


def _read_gemmi_structure(resolved: pathlib.Path):
    import gemmi

    return gemmi.read_structure(str(resolved))


def _load_full_structure(path, structure_id: str):
    """Isolated mutable structure copied from the shared cached parse."""
    from Bio.PDB import Structure as BioStructure

    model = load_biopdb_model_copy(path)
    structure = BioStructure.Structure(structure_id)
    structure.add(model)
    return structure


@loss_registry.register(
    name="interface_backbone_rmsd",
    description="Reference-interface N/CA/C/O RMSD after joint interface superposition (angstrom)",
    required_params=["reference_complex", "binder_chain", "target_chain"],
    optional_params=["contact_cutoff", "selector"],
    supports_oligomer_specific=True,
    result_scope="object", unit="angstrom",
)
def interface_backbone_rmsd(
    eval_result, reference_complex: str, binder_chain: str, target_chain: str,
    contact_cutoff: float = 10.0, selector=None,
):
    """Reference-contact iRMSD with chain-wise sequence-position correspondence.

    The interface is defined once on the reference by heavy-atom contacts. Both
    sides' backbone atoms are fitted together; this is NOT target-aligned binder
    RMSD. Residue numbers may differ, but chain lengths and backbone coverage
    must match. See docs/ph_sensitive_design.md for the paper-method boundary.
    """
    from Bio.PDB import Superimposer
    from Bio.PDB.Polypeptide import is_aa
    from scipy.spatial import cKDTree

    from astrolabe.core.chain_resolution import resolve_selector_chain_ids

    if not np.isfinite(contact_cutoff) or contact_cutoff <= 0:
        raise ValueError("contact_cutoff must be positive and finite (angstrom).")
    reference = load_readonly_model(reference_complex)
    scores = {}
    for name in eval_result.names:
        binder = resolve_selector_chain_ids(name, binder_chain)
        target = resolve_selector_chain_ids(name, target_chain)
        if not binder or not target or set(binder) & set(target):
            raise ValueError("binder_chain and target_chain must select existing, disjoint chains.")
        prediction = load_readonly_model(eval_result.artifacts.structures[name])
        ref_residues, pred_residues = {}, {}
        for chain in binder + target:
            if chain not in reference or chain not in prediction:
                raise ValueError(f"Chain {chain!r} must exist in both reference and prediction.")
            ref_residues[chain] = [r for r in reference[chain] if is_aa(r)]
            pred_residues[chain] = [r for r in prediction[chain] if is_aa(r)]
            if not ref_residues[chain] or len(ref_residues[chain]) != len(pred_residues[chain]):
                raise ValueError(f"Chain {chain!r} has missing or unequal residue coverage.")

        def heavy_atoms(chains):
            atoms, positions = [], []
            for chain in chains:
                for index, residue in enumerate(ref_residues[chain]):
                    for atom in residue:
                        if atom.element not in {"H", "D"}:
                            atoms.append(atom.coord)
                            positions.append((chain, index))
            if not atoms:
                raise ValueError("Selected reference chains have no heavy atoms.")
            return np.asarray(atoms), positions

        left, left_positions = heavy_atoms(binder)
        right, right_positions = heavy_atoms(target)
        neighbors = cKDTree(left).query_ball_tree(cKDTree(right), contact_cutoff)
        interface = set()
        for i, matches in enumerate(neighbors):
            if matches:
                interface.add(left_positions[i])
                interface.update(right_positions[j] for j in matches)
        if selector is not None:
            region = CoordinateSelection.from_evaluation(eval_result, name, selector).polymer_residues()
            interface = {
                (chain, index) for chain, index in interface
                if (pred_residues[chain][index].id[1], pred_residues[chain][index].id[2].strip(),
                    pred_residues[chain][index].resname) in region.get(chain, ())
            }
            if not any(chain in binder for chain, _ in interface) or not any(chain in target for chain, _ in interface):
                raise ValueError("Interface RMSD Selector must retain reference contacts on both sides")
        if not interface:
            raise ValueError("No reference-interface residues within contact_cutoff.")
        fixed, moving = [], []
        for chain, index in sorted(interface):
            ref, pred = ref_residues[chain][index], pred_residues[chain][index]
            for atom in ("N", "CA", "C", "O"):
                if atom not in ref or atom not in pred:
                    raise ValueError(f"Missing backbone atom {atom!r} in interface residue {chain}:{index + 1}.")
                fixed.append(ref[atom])
                moving.append(pred[atom])
        fit = Superimposer()
        fit.set_atoms(fixed, moving)
        scores[name] = float(fit.rms)
    return scores



def _looks_like_mkdssp(path: str) -> bool:
    name = pathlib.Path(str(path)).name
    return name == "mkdssp" or name.startswith("mkdssp_")


def _protein_only_pdb_for_dssp(file: str) -> tuple[str, Optional[str]]:
    """Return a protein-only PDB path for DSSP tools that reject ligands."""
    if not str(file).endswith(".pdb"):
        return file, None

    with open(file, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()

    if not any(line.startswith("HETATM") for line in lines):
        return file, None

    fd, tmp_path = tempfile.mkstemp(
        suffix=".protein_only.pdb",
        prefix=pathlib.Path(file).name + ".dssp.",
        dir=str(pathlib.Path(file).parent),
        text=True,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for line in lines:
            if line.startswith("ATOM") or line.startswith(
                ("TER", "END", "MODEL", "ENDMDL")
            ):
                handle.write(line)
        if not lines or not lines[-1].startswith("END"):
            handle.write("END\n")
    return tmp_path, tmp_path


def _write_protein_chain_subset_pdb(
    structure_path: pathlib.Path,
    chain_ids: list[str],
    output_path: pathlib.Path,
) -> None:
    from Bio.PDB import PDBIO, Select
    from Bio.PDB.Polypeptide import is_aa

    class _ProteinChainSelect(Select):
        def __init__(self, selected_chain_ids: set[str]):
            self.chain_ids = set(selected_chain_ids)

        def accept_chain(self, chain):
            return chain.id in self.chain_ids

        def accept_residue(self, residue):
            return residue.id[0] == " " and is_aa(residue, standard=True)

    structure = _load_full_structure(structure_path, "protein_subset")
    io = PDBIO()
    io.set_structure(structure)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    io.save(str(output_path), select=_ProteinChainSelect(set(chain_ids)))


def _dssp_list_for_chain_subset(path: pathlib.Path, chain_ids: list[str]) -> list[str]:
    if not chain_ids:
        return []
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        suffix=".protein_subset.pdb",
        prefix=path.name + ".",
        dir=str(path.parent),
    ) as tmp:
        tmp_path = pathlib.Path(tmp.name)
    try:
        _write_protein_chain_subset_pdb(path, chain_ids, tmp_path)
        return dssp_wrapper(str(tmp_path))
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass


def _external_dssp_assignments(path, executable):
    import biotite.structure.io as strucio
    from biotite.application.dssp import DsspApp

    atoms = strucio.load_structure(path)
    sse = DsspApp.annotate_sse(atoms, bin_path=str(executable))
    return [str(symbol) for symbol in np.asarray(sse).tolist()]


def dssp_wrapper(file):
    """Compute DSSP string on structure."""
    file = str(file)
    dssp_exec = resolve_loss_runtime_context().runtime_resources.dssp_path
    dssp_input = file
    tmp_file = None
    dssp_tmp_file = None
    try:
        try:
            dssp_input, dssp_tmp_file = _protein_only_pdb_for_dssp(str(file))
        except Exception as exc:
            logging.warning("Failed to create protein-only DSSP input for %s: %s", file, exc)
        if dssp_exec and str(file).endswith((".pdb", ".cif")):
            try:
                return _external_dssp_assignments(dssp_input, dssp_exec)
            except Exception as exc:
                logging.warning(
                    "Biotite DSSP path failed for %s via %s: %s; falling back to legacy DSSP wrapper",
                    file,
                    dssp_exec,
                    exc,
                )
        if file.endswith(".cif"):
            from astrolabe.utils.mmcif_fallback import write_centered_pdb_from_mmcif

            cif_path = pathlib.Path(file)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                delete=False,
                suffix=".pdb",
                prefix=cif_path.name + ".dssp_tmp.",
                dir=str(cif_path.parent),
            ) as tmp:
                tmp_file = tmp.name
            write_centered_pdb_from_mmcif(cif_path, pathlib.Path(tmp_file))
            file = tmp_file
        elif not file.endswith(".pdb"):
            raise ValueError("Unsupported file format: {}".format(file))

        if dssp_tmp_file is not None:
            try:
                os.remove(dssp_tmp_file)
            except FileNotFoundError:
                pass
            dssp_tmp_file = None
        try:
            dssp_input, dssp_tmp_file = _protein_only_pdb_for_dssp(str(file))
        except Exception as exc:
            logging.warning("Failed to create protein-only DSSP input for %s: %s", file, exc)
            dssp_input = file

        dssp_exec = resolve_loss_runtime_context().runtime_resources.dssp_path
        dssp_candidates = []
        if dssp_exec:
            cand = str(dssp_exec)
            dssp_candidates.append(cand)
            # Treat relative paths as repo-root relative (Hydra often chdirs into the
            # run directory, so relative paths would otherwise break).
            try:
                p = pathlib.Path(cand)
                if not p.is_absolute():
                    repo_root = pathlib.Path(__file__).resolve().parents[2]
                    dssp_candidates.append(str(repo_root / p))
            except Exception:
                pass
        for name in ("dssp", "mkdssp"):
            p = shutil.which(name)
            if p:
                dssp_candidates.append(p)
        dssp_candidates.extend(("/usr/bin/dssp", "/usr/bin/mkdssp"))

        dssp_bin = None
        for cand in dssp_candidates:
            if not cand:
                continue
            try:
                if pathlib.Path(cand).exists():
                    dssp_bin = cand
                    break
            except Exception:
                continue

        if not dssp_bin:
            raise FileNotFoundError(
                "DSSP executable not found. Install dssp/mkdssp or set runtime_resources.dssp_path."
            )

        # mkdssp has a different CLI from classic DSSP; some builds don't support
        # extra flags (e.g. --output-format). Use the mkdssp-native interface.
        if _looks_like_mkdssp(str(dssp_bin)):
            import importlib
            import warnings
            from io import StringIO

            dssp_mod = importlib.import_module("Bio.PDB.DSSP")

            # 'mkdssp -o stdout' is not reliably treated as stdout across builds;
            # write to a temp file and parse it.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                delete=False,
                suffix=".dssp",
                prefix="mkdssp.",
            ) as tmp_out:
                out_path = tmp_out.name

            try:
                cmd = [str(dssp_bin), "-i", dssp_input, "-o", out_path]
                completed = subprocess.run(
                    cmd,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                err = completed.stderr
                if err and err.strip():
                    warnings.warn(err)

                if (completed.returncode and dssp_exec is None
                        and "unknown option" in err.lower()):
                    # Discovered mkdssp 4 rejects the legacy -i/-o CLI. Use the
                    # same binary through its adapter; never substitute P-SEA.
                    return _external_dssp_assignments(dssp_input, dssp_bin)
                out = pathlib.Path(out_path).read_text(encoding="utf-8")
                if completed.returncode or not out.strip():
                    raise RuntimeError(
                        f"DSSP failed for {file} via {dssp_bin} (exit {completed.returncode}): "
                        f"{err.strip() or 'no assignments produced'}; no geometric SSE substituted"
                    )

                dssp_tuple = dssp_mod._make_dssp_dict(StringIO(out))[0]
            finally:
                try:
                    os.remove(out_path)
                except Exception:
                    pass
        else:
            from Bio.PDB.DSSP import dssp_dict_from_pdb_file

            dssp_tuple = dssp_dict_from_pdb_file(dssp_input, DSSP=str(dssp_bin))[0]

        dssp_list = []
        for key in dssp_tuple.keys():
            dssp_list.append(dssp_tuple[key][1])

        return dssp_list
    finally:
        for path in (tmp_file, dssp_tmp_file):
            if path is not None:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass


def _collapse_dssp_symbol(sym: str) -> str:
    """
    Map DSSP symbols to coarse E/H/L classes.
    """
    sym = (sym or "-").upper()
    if sym in {"G", "H", "I"}:
        return "H"
    if sym in {"E", "B"}:
        return "E"
    return "L"


def _protomer_sse_fraction_from_dssp_list(
    dssp_list: list[str],
    oligo_name: str,
    proto_name: str,
    sse_type: str,
) -> float:
    """
    Compute per-protomer SSE fraction by slicing the concatenated DSSP list.

    NOTE: This assumes the residue order in the structure file matches the protomer
    order in `oligo_name` (common for our generated mmCIF/PDB outputs).
    """
    sse_type = sse_type.upper()
    if sse_type not in ("E", "H", "L"):
        raise ValueError("sse_type must be one of 'E', 'H', or 'L'")

    protomers = resolve_loss_runtime_context().protomers
    offset = 0
    for proto in oligo_name:
        length = int(getattr(protomers.get(proto), "length", 0) or 0)
        if length <= 0:
            continue
        if proto == proto_name:
            chunk = dssp_list[offset : offset + length]
            if not chunk:
                return 0.0
            collapsed = [_collapse_dssp_symbol(x) for x in chunk]
            return float(sum(1 for x in collapsed if x == sse_type) / len(collapsed))
        offset += length
    return 0.0


def _longest_sse_run_fraction_from_chunk(chunk: list[str], sse_type: str, *, positions=None) -> float:
    """Return longest contiguous run fraction for a coarse DSSP class."""
    if not chunk:
        return 0.0
    positions = range(1, len(chunk) + 1) if positions is None else positions
    longest = 0
    current = 0
    previous = 0
    for position, symbol in zip(positions, chunk, strict=True):
        if position != previous + 1:
            current = 0
        code = _collapse_dssp_symbol(symbol)
        if code == sse_type:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
        previous = position
    return float(longest / len(chunk))


def _protomer_longest_sse_run_fractions_from_dssp_list(
    dssp_list: list[str],
    oligo_name: str,
    included_protomers: set[str],
    sse_type: str,
) -> list[float]:
    """Return longest-run fractions for every included protomer copy."""
    protomers = resolve_loss_runtime_context().protomers
    fractions = []
    offset = 0
    for proto in oligo_name:
        length = int(getattr(protomers.get(proto), "length", 0) or 0)
        if length <= 0:
            continue
        chunk = dssp_list[offset : offset + length]
        if proto in included_protomers:
            fractions.append(_longest_sse_run_fraction_from_chunk(chunk, sse_type))
        offset += length
    return fractions


def calculate_dssp_fractions(dssp_list):
    """Compute DSSP fraction based on a DSSP list."""
    # todo hotspot sse fraction: since we
    sym2full = {
        "G": "helix",
        "H": "helix",
        "I": "helix",
        "E": "strand",
        "B": "strand",
        "S": "loop",
        "T": "loop",
        "C": "loop",
        "-": "loop",
    }
    unassigned = set(dssp_list) - sym2full.keys()
    if unassigned:
        raise ValueError(f"min_dssp_fractions has no historical E/H/other mapping for "
                         f"DSSP symbols {sorted(unassigned)!r}; no fraction was computed")
    dssp_list = [sym2full[sym] for sym in dssp_list]

    N_residues = len(dssp_list)
    fraction_beta = float(dssp_list.count("strand")) / float(N_residues)
    fraction_helix = float(dssp_list.count("helix")) / float(N_residues)
    fraction_other = float(1.0 - fraction_beta - fraction_helix)
    # print(dssp_list, fraction_beta, fraction_helix, fraction_other)

    return fraction_beta, fraction_helix, fraction_other


_USALIGN_RMSD_RE = re.compile(r"RMSD=\s*([0-9]+(?:\.[0-9]+)?)")
_USALIGN_TMSCORE_RE = re.compile(
    r"TM-score=\s*([0-9]+(?:\.[0-9]+)?)\s*\(normalized by length of Structure_(\d):"
)
_USALIGN_NORMALIZER_RE = re.compile(r"\(normalized by length of Structure_([12]):\s*L=(\d+)\b")


def _parse_usalign_output(
    out: str, *, tm_normalize_by: str = "reference"
) -> tuple[float, float]:
    rmsd = None
    tm_scores: dict[int, float] = {}

    for line in (out or "").splitlines():
        if rmsd is None and "RMSD=" in line:
            m = _USALIGN_RMSD_RE.search(line)
            if m:
                rmsd = float(m.group(1))

        if "TM-score=" in line and "Structure_" in line:
            m = _USALIGN_TMSCORE_RE.search(line)
            if m:
                tm = float(m.group(1))
                struct_id = int(m.group(2))
                tm_scores[struct_id] = tm

        if rmsd is not None and len(tm_scores) >= 2:
            break

    # USalign prints: "Structure_1 ... (to be superimposed onto Structure_2)" and
    # recommends using the TM-score normalized by the reference structure.
    normalize = str(tm_normalize_by or "reference").strip().lower()
    preferred = None
    if normalize in {"reference", "ref", "template", "structure_2", "2"}:
        preferred = tm_scores.get(2)
    elif normalize in {"query", "pred", "prediction", "structure_1", "1"}:
        preferred = tm_scores.get(1)
    else:
        preferred = tm_scores.get(2) or tm_scores.get(1)

    if rmsd is None or preferred is None:
        snippet = "\\n".join((out or "").splitlines()[:60])
        raise RuntimeError(
            "Failed to parse USalign output (tm_normalize_by=%s). Output (first lines):\\n%s"
            % (tm_normalize_by, snippet)
        )

    return float(rmsd), float(preferred)


def _run_usalign(query_structure, reference_structure, force_alignment, *, multimer):
    try:
        usalign_exec = resolve_loss_runtime_context().runtime_resources.usalign_path
    except Exception:
        usalign_exec = None
    usalign_exec = usalign_exec or "USalign"
    mm = "1" if bool(multimer) else "0"
    cmd = [str(usalign_exec), "-mm", mm, str(query_structure), str(reference_structure)]
    if force_alignment is not None:
        cmd += ["-I", str(force_alignment)]

    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout or ""


def usalign_wrapper(
    query_structure,
    reference_structure,
    force_alignment=None,
    *,
    multimer: bool = True,
    tm_normalize_by: str = "reference",
):
    out = _run_usalign(query_structure, reference_structure, force_alignment, multimer=multimer)
    return _parse_usalign_output(out, tm_normalize_by=tm_normalize_by)


def tmalign_wrapper(template, temp_pdbfile, force_alignment=None):
    # Backwards-compatible name: this project uses USalign for TM-score computation.
    # We treat `template` as the reference structure (Structure_2).
    return usalign_wrapper(
        temp_pdbfile,
        template,
        force_alignment,
        multimer=True,
        tm_normalize_by="reference",
    )


@dataclass(frozen=True)
class _TmInput:
    path: pathlib.Path
    description: str
    selected_length: int | None = None


@dataclass(frozen=True)
class _TmTemplateSnapshot:
    path: pathlib.Path
    contents: bytes = field(repr=False)


def _write_legacy_tm_chain(source, output, chain_id):
    # Keep the historical whole-author-chain PDB export, including its
    # treatment of nonpolymer records. Do not reinterpret these old strings
    # as protomer names, Selector expressions, or partial polymer positions.
    from Bio.PDB import PDBIO, Select

    structure = _load_full_structure(source, "tmscore")
    if not any(chain.id == chain_id for chain in structure.get_chains()):
        raise ValueError(f"physical chain {chain_id!r} is absent from {source}")

    class ChainSelect(Select):
        def accept_chain(self, chain):
            return chain.id == chain_id

    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(output), ChainSelect())


def _write_tm_selection(source, output, name, spec, *, fixed_template):
    import gemmi

    from astrolabe.selectors.selection import SelectionContext
    from astrolabe.selectors.utils import select, validate_selector_occurrences

    parse_tmscore_selector(spec, fixed_template=fixed_template)
    context = SelectionContext.from_structures({name: source})
    validate_selector_occurrences(spec, context)
    sites = select(spec, context).sites
    if not sites:
        raise ValueError("Selector selected no residues")
    if any(not isinstance(site.position, int) for site in sites):
        raise ValueError("USalign Selector requires polymer residue positions, not ligand atoms")

    residues_by_chain = {}
    for chain_id in sorted({site.chain for site in sites}):
        chain = context.by_chain[name, chain_id]
        labels = context.coordinates.atoms(chain).residue_labels
        author_ids = [label[1:3] for label in labels.values()]
        if len(set(author_ids)) != len(author_ids):
            raise ValueError(f"ambiguous author residue labels on physical chain {chain_id!r}")
        residues_by_chain[chain_id] = {
            labels[site][1:] for site in sites if site.chain == chain_id
        }

    # Crop a copy of the same model used to select. mmCIF preserves author
    # chain IDs, insertion codes, atom records and order without PDB ID limits.
    model = context.model(name).clone()
    for chain_index in range(len(model) - 1, -1, -1):
        chain = model[chain_index]
        selected = residues_by_chain.get(chain.name)
        if selected is None:
            del model[chain_index]
            continue
        for residue_index in range(len(chain) - 1, -1, -1):
            residue = chain[residue_index]
            label = residue.seqid.num, residue.seqid.icode.strip(), residue.name
            if label not in selected:
                del chain[residue_index]
        if len(chain) != len(selected):
            raise ValueError(f"could not uniquely crop physical chain {chain.name!r}")
    cropped = gemmi.Structure()
    cropped.name = "tmscore_selection"
    cropped.add_model(model)
    cropped.make_mmcif_document().write_file(str(output))
    return len(sites)


def _prepare_tm_input(source, output, name, *, chain, selector, side, fixed_template=False):
    snapshot = source if isinstance(source, _TmTemplateSnapshot) else None
    path = snapshot.path if snapshot is not None else pathlib.Path(source)
    description = f"{side} {name!r} ({path})"
    if chain is not None and selector is not None:
        raise ValueError(f"tmscore {description}: use either {side}_chain or {side}_selector")
    if snapshot is None and not path.is_file():
        raise ValueError(f"tmscore {description}: coordinate file does not exist")
    try:
        if snapshot is not None:
            # Consume the exact bytes used by the score cache, even if the
            # caller replaces the published template before USalign starts.
            path = output / path.name
            path.parent.mkdir()
            path.write_bytes(snapshot.contents)
        if selector is not None:
            output = output.with_suffix(".cif")
            length = _write_tm_selection(path, output, name, selector, fixed_template=fixed_template)
            return _TmInput(output, description, length)
        if chain is not None:
            output = output.with_suffix(".pdb")
            _write_legacy_tm_chain(path, output, str(chain))
            return _TmInput(output, description)
    except (OSError, RuntimeError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError(f"tmscore {description}: {exc}") from exc
    return _TmInput(path, description)


def _run_tm_alignment(query, reference):
    out = _run_usalign(query.path, reference.path, None, multimer=True)
    lengths = dict(_USALIGN_NORMALIZER_RE.findall(out))
    for index, prepared in (("1", query), ("2", reference)):
        expected = prepared.selected_length
        if expected is not None and lengths.get(index) != str(expected):
            raise ValueError(
                f"tmscore {prepared.description}: selected {expected} residues but "
                f"USalign reported {lengths.get(index, 'no length')} for Structure_{index}"
            )
    return out


def tmalign(
    path,
    template_files: Sequence,
    *,
    query_chain: str | None = None,
    reference_chain: str | None = None,
    query_selector=None,
    reference_selector=None,
    query_name: str = "query",
):
    if not template_files:
        raise ValueError("tmscore requires at least one reference template")
    scores = []
    with tempfile.TemporaryDirectory(prefix="astrolabe-tmscore-") as directory:
        work = pathlib.Path(directory)
        query = _prepare_tm_input(
            path, work / "query", query_name, chain=query_chain, selector=query_selector, side="query",
        )
        references = [
            _prepare_tm_input(
                template, work / f"reference_{index}", "reference",
                chain=reference_chain, selector=reference_selector, side="reference", fixed_template=True,
            )
            for index, template in enumerate(template_files)
        ]
        for reference in references:
            out = _run_tm_alignment(query, reference)
            tm_rmsd, tm_score = _parse_usalign_output(out, tm_normalize_by="reference")
            logging.debug(f"tm_RMSD, tmscore {tm_rmsd}, {tm_score}")
            scores.append(tm_score)
    return np.mean(scores)


@loss_registry.register(
    name="binder_pair_tmscore",
    description="Mean binder-chain TM-score between two predicted oligomers using USalign",
    required_params=["oligo_a", "oligo_b"],
    optional_params=["binder_chain", "query_selector", "reference_selector"],
    result_scope="object", unit="dimensionless",
)
def binder_pair_tmscore(
    eval_result, oligo_a: str, oligo_b: str, binder_chain: str | None = None,
    *, query_selector=None, reference_selector=None,
):
    if binder_chain is None:
        if query_selector is None or reference_selector is None:
            raise ValueError("binder_pair_tmscore requires binder_chain or both query_selector and reference_selector")
    elif query_selector is not None or reference_selector is not None:
        raise ValueError("binder_pair_tmscore cannot combine binder_chain with query_selector or reference_selector")

    complex_paths = eval_result.artifacts.structures or {}
    path_a = complex_paths.get(str(oligo_a))
    path_b = complex_paths.get(str(oligo_b))
    if path_a is None or path_b is None:
        side, name = ("query", oligo_a) if path_a is None else ("reference", oligo_b)
        raise ValueError(f"binder_pair_tmscore {side} {name!r}: missing evaluation coordinates")

    with tempfile.TemporaryDirectory(prefix="astrolabe-tmscore-") as directory:
        work = pathlib.Path(directory)
        query = _prepare_tm_input(
            path_a, work / "query", str(oligo_a), chain=binder_chain, selector=query_selector, side="query",
        )
        reference = _prepare_tm_input(
            path_b, work / "reference", str(oligo_b), chain=binder_chain, selector=reference_selector, side="reference",
        )
        out = _run_tm_alignment(query, reference)
        _, tm_query = _parse_usalign_output(out, tm_normalize_by="query")
        _, tm_reference = _parse_usalign_output(out, tm_normalize_by="reference")
        value = float((tm_query + tm_reference) / 2.0)
    return {name: value for name in eval_result.names}


def _resolve_tmscore_templates(template_files, template_file_alias):
    if template_files is not None and template_file_alias is not None:
        raise ValueError("tmscore requires exactly one of template_files and template_file_alias")
    if template_files is None:
        if template_file_alias is None:
            raise ValueError("tmscore requires template_files or template_file_alias")

        aliases = [template_file_alias] if isinstance(template_file_alias, str) else template_file_alias
        if not isinstance(aliases, Sequence) or not aliases or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases
        ):
            raise ValueError("tmscore template_file_alias requires a nonempty alias or list of aliases")
        named_files = resolve_loss_runtime_context().initializer_state.named_files or {}
        resolved: list[str] = []
        for alias in aliases:
            pf = named_files.get(alias)
            if pf is None:
                raise ValueError(f"tmscore template_file_alias '{alias}' not found in named_files")
            path = getattr(pf, "file_path", None)
            if not path:
                raise ValueError(f"tmscore named_files['{alias}'] missing file_path")
            resolved.append(str(path))
        template_files = resolved

    if not isinstance(template_files, Sequence) or isinstance(template_files, str) or not template_files or not all(
        isinstance(path, (str, pathlib.Path)) and str(path).strip() for path in template_files
    ):
        raise ValueError("tmscore template_files requires a nonempty list of coordinate paths")
    return template_files


def snapshot_tmscore_templates(template_files, template_file_alias):
    """Resolve the active template paths and bind the bytes consumed on a cache miss."""
    snapshots = []
    for source in _resolve_tmscore_templates(template_files, template_file_alias):
        path = pathlib.Path(source).absolute()
        if not path.is_file():
            raise FileNotFoundError(f"tmscore reference coordinate file does not exist: {path}")
        snapshots.append(_TmTemplateSnapshot(path, path.read_bytes()))
    return tuple(snapshots)


@loss_registry.register(
    optional_params=[
        "template_files", "template_file_alias", "query_chain", "reference_chain",
        "query_selector", "reference_selector",
    ],
    description="USalign TM-score against template/reference structures",
    supports_oligomer_specific=True,
    result_scope="object", unit="dimensionless",
)
def tmscore(
    eval_result,
    template_files: Optional[List[str]] = None,
    template_file_alias: str | List[str] | None = None,
    query_chain: str | None = None,
    reference_chain: str | None = None,
    *,
    query_selector=None,
    reference_selector=None,
    _template_snapshots=None,
):
    """Calculate TM-scores using USalign against paths or named_files aliases."""
    templates = (
        _template_snapshots if _template_snapshots is not None
        else _resolve_tmscore_templates(template_files, template_file_alias)
    )
    scores = {}
    complex_paths = eval_result.artifacts.structures or {}
    for name in eval_result.names:
        path = complex_paths.get(name)
        if path is None:
            raise ValueError(f"tmscore query {name!r}: missing evaluation coordinates")
        scores[name] = tmalign(
            path,
            templates,
            query_chain=query_chain,
            reference_chain=reference_chain,
            query_selector=query_selector,
            reference_selector=reference_selector,
            query_name=name,
        )
    return scores


def calculate_contact_order(coordinates, cutoff=6.0):
    import numpy as np
    from scipy.spatial.distance import pdist, squareform

    N = len(coordinates)
    distances = squareform(pdist(coordinates))
    contacts = np.where(distances < cutoff)
    contact_pairs = [(i, j) for i, j in zip(*contacts) if i < j]

    contact_order = sum(abs(i - j) for i, j in contact_pairs) / len(contact_pairs) / N
    return contact_order


def _radius_of_gyration_from_coords(coords: np.ndarray) -> float:
    if coords.size == 0:
        raise ValueError("Radius of gyration requires selected atom coordinates")
    centroid = coords.mean(axis=0)
    squared_distances = np.sum((coords - centroid) ** 2, axis=1)
    return float(np.sqrt(squared_distances.mean()))


def _chain_coords_from_structure_file(path: str, chain_id: str, *, ca_only: bool = False) -> np.ndarray:
    # gemmi supports both mmCIF and PDB; the parsed model is stat-cached and
    # only ever read here.
    st = get_or_compute(path, "gemmi_structure", _read_gemmi_structure, freeze=False)
    coords = []
    for model in st:
        for chain in model:
            if chain.name != chain_id:
                continue
            for res in chain:
                for atom in res:
                    if ca_only and atom.name != "CA":
                        continue
                    p = atom.pos
                    coords.append([p.x, p.y, p.z])
    return np.asarray(coords, dtype=np.float64)


def _protein_ca_points(model, name):
    """Preserve physical-chain and author residue labels; reject atom completion."""
    import gemmi

    if sorted(chain.name for chain in model) != sorted(chain_ids_for_oligo(name)):
        raise ValueError(f"{name}: expected exactly the declared physical protein chains")
    by_chain = {}
    for chain in model:
        points = {}
        seen = set()
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            ca = [atom for atom in residue if atom.name == "CA"]
            if (not info.is_amino_acid() or not info.is_standard() or residue.het_flag != "A"
                    or residue.seqid in seen or len(ca) != 1 or ca[0].element.name != "C"
                    or ca[0].has_altloc() or not ca[0].occ > 0):
                raise ValueError(f"{name}.{chain.name}:{residue.seqid} {residue.name}: "
                                 "expected an unambiguous standard protein C-alpha")
            label = (residue.seqid.num, residue.seqid.icode.strip(), residue.name)
            points[label] = tuple(ca[0].pos)
            seen.add(residue.seqid)
        if not points:
            raise ValueError(f"{name}.{chain.name}: empty protein chain")
        by_chain[chain.name] = points
    return by_chain


@loss_registry.register(
    result_scope="object", unit="angstrom", optional_params=["buried_protomer", "left", "right"],
    supports_oligomer_specific=True,
    description="Distance between two residue-weighted C-alpha centroids on disjoint physical "
                "chains: one chain versus the rest, or two evaluation-coordinate residue selections.",
)
def protein_ca_centroid_distance(eval_result, buried_protomer=None, left=None, right=None):
    """Strict standard proteins. ROI labels and measured atoms bind the same coordinate model."""
    resolve_structure_loss_selectors("protein_ca_centroid_distance", {
        "buried_protomer": buried_protomer, "left": left, "right": right,
    })
    result = {}
    for name in eval_result.names:
        target = resolve_single_chain_id(name, buried_protomer, context="protein_ca_centroid_distance")
        if (buried_protomer is not None and target is None) or len(chain_ids_for_oligo(name)) < 2:
            raise ValueError(f"{name}: need one identified protein chain and at least one partner")
        path = eval_result.artifacts.structures[name]
        if left is None:
            structure = get_or_compute(path, "gemmi_structure", _read_gemmi_structure, freeze=False)
            if len(structure) != 1:
                raise ValueError(f"{name}: expected one coordinate model")
            points = _protein_ca_points(structure[0], name)
            groups = [list(points[target].values()), [
                xyz for chain, residues in points.items() if chain != target for xyz in residues.values()
            ]]
        else:
            first = CoordinateSelection.from_evaluation(eval_result, name, left)
            context = first.context
            second = CoordinateSelection.from_evaluation(eval_result, name, right, context=context)
            lhs, rhs = first.polymer_residues(), second.polymer_residues()
            if lhs.keys() & rhs.keys() or (target is not None and lhs.keys() != {target}):
                raise ValueError(f"{name}: centroid Selectors must stay within disjoint physical chain groups "
                                 "and left must match buried_protomer when supplied")
            points = _protein_ca_points(context.model(name), name)
            groups = []
            for region in (lhs, rhs):
                xyz = []
                for chain, by_label in region.items():
                    xyz.extend(points[chain][label] for label in sorted(by_label, key=by_label.get))
                groups.append(xyz)
        centers = [np.mean(coords, axis=0, dtype=np.float64) for coords in groups]
        distance = float(np.linalg.norm(centers[0] - centers[1]))
        if not np.isfinite(distance):
            raise ValueError(f"{name}: nonfinite C-alpha centroid distance")
        result[name] = distance
    return result


@loss_registry.register(
    result_scope="object", unit="angstrom^2", required_params=["chain_a", "chain_b"],
    supports_oligomer_specific=True,
    description="Biotite two-sided heavy-atom delta SASA: isolated A + isolated B minus A:B "
                "at fixed coordinates (angstrom^2); only the named protein chain pair participates.",
)
def biotite_interface_delta_sasa(eval_result, chain_a: str, chain_b: str):
    """Use the same per-site areas as the Biotite buried-interface Selector, without thresholding."""
    validate_biotite_sasa_pair(chain_a, chain_b)
    scores = {}
    for name in eval_result.names:
        context = SelectionContext.from_structures({name: eval_result.artifacts.structures[name]})
        pair = [context.by_chain.get((name, chain)) for chain in (chain_a, chain_b)]
        if any(chain is None or chain.polymer_type != "p" for chain in pair):
            raise ValueError(f"{name}: expected two observed physical protein chains {chain_a!r}, {chain_b!r}")
        analysis = context.coordinates
        scores[name] = sum(delta for source, partner in (pair, pair[::-1])
                           for _, delta in analysis.residue_delta_sasa(source, partner))
    return scores


def compute_single_chain_rog(eval_result, included_protomers):
    result = {}

    complex_poses = eval_result.artifacts.poses
    complex_paths = eval_result.artifacts.structures or {}

    for oligo_name in eval_result.names:
        included_chains = [int_id_to_str_id(i + 1) for i, p in enumerate(oligo_name) if p in included_protomers]

        # Fast path: PyRosetta ComplexPoses available.
        if complex_poses is not None and getattr(complex_poses, "poses", None) is not None and oligo_name in complex_poses.poses:
            pose = complex_poses.poses[oligo_name]
            chains = pose.split_by_chain()
            chain_id_to_index = {}
            for i in range(1, len(chains) + 1):  # split_by_chain is 1-based
                sub_pose = chains[i]
                chain_id = sub_pose.pdb_info().chain(1)  # each sub pose has one chain
                chain_id_to_index[chain_id] = i

            chain2rog = {}
            for chain in included_chains:
                chain_idx = chain_id_to_index.get(chain)
                if chain_idx is None:
                    raise ValueError(f"Radius of gyration found no chain {chain!r} in {oligo_name!r}")
                # PyRosetta-based Rg from all atoms.
                coords = []
                ch_pose = chains[chain_idx]
                for r in range(1, ch_pose.size() + 1):
                    res = ch_pose.residue(r)
                    for a in range(1, res.natoms() + 1):
                        atom_xyz = res.xyz(a)
                        coords.append([atom_xyz.x, atom_xyz.y, atom_xyz.z])
                rog = _radius_of_gyration_from_coords(np.asarray(coords, dtype=np.float64))
                chain2rog[chain] = rog
            if not chain2rog:
                raise ValueError(f"Radius of gyration selected no chains in {oligo_name!r}")
            result[oligo_name] = float(np.mean(list(chain2rog.values())))
            continue

        # Fallback: compute Rg from the predicted structure file (mmCIF/PDB), no PyRosetta.
        path = complex_paths.get(oligo_name)
        if not path:
            raise ValueError(f"Radius of gyration for {oligo_name!r}: missing evaluation coordinates")

        chain2rog = {}
        for chain in included_chains:
            coords = _chain_coords_from_structure_file(str(path), chain)
            chain2rog[chain] = _radius_of_gyration_from_coords(coords)
        if not chain2rog:
            raise ValueError(f"Radius of gyration selected no chains in {oligo_name!r}")
        result[oligo_name] = float(np.mean(list(chain2rog.values())))

    return result


def _selected_chain_radii(eval_result, selector, selector_context, *, atom_mode):
    scores = {}
    poses = getattr(eval_result.artifacts.poses, "poses", None) or {}
    for name in eval_result.names:
        selection = CoordinateSelection.from_evaluation(
            eval_result, name, selector, context=selector_context,
        )
        selection.polymer_residues()
        if atom_mode == "all" and name in poses:
            pose = poses[name]
            atoms = selection.pose_atoms(pose)
            by_chain = {}
            info = pose.pdb_info()
            for index in sorted(atoms):
                residue = pose.residue(index)
                values = by_chain.setdefault(info.chain(index), [])
                for atom in sorted(atoms[index]):
                    xyz = residue.xyz(atom)
                    values.append((xyz.x, xyz.y, xyz.z))
            coordinates = [np.asarray(values, dtype=float) for values in by_chain.values()]
        else:
            coordinates = selection.coordinates_by_chain(atom_mode=atom_mode).values()
        radii = [
            _radius_of_gyration_from_coords(values) for values in coordinates
        ]
        if not radii:
            raise ValueError(f"Radius of gyration Selector selected no atom coordinates in {name!r}")
        scores[name] = float(np.mean(radii))
    return scores


@loss_registry.register(
    optional_params=["included_protomers", "selector"],
    description="Calculate radius of gyration for included protomers",
    result_scope="object", unit="angstrom",
)
def single_chain_rog(eval_result, included_protomers: str | None = None, selector=None, *, selector_context=None):
    """Calculate single chain radius of gyration."""
    if selector is not None:
        return _selected_chain_radii(eval_result, selector, selector_context, atom_mode="all")
    return compute_single_chain_rog(eval_result, included_protomers)


@loss_registry.register(
    optional_params=["included_protomers", "selector"],
    description="Mean C-alpha radius of gyration of included protein chains",
    supports_oligomer_specific=True,
    result_scope="object", unit="angstrom",
)
def single_chain_ca_rog(eval_result, included_protomers: str | None = None, selector=None, *, selector_context=None):
    if selector is not None:
        return _selected_chain_radii(eval_result, selector, selector_context, atom_mode="ca")
    scores = {}
    for name in eval_result.names:
        radii = []
        for index, protomer in enumerate(name):
            if protomer not in included_protomers:
                continue
            chain_id = int_id_to_str_id(index + 1)
            coords = _chain_coords_from_structure_file(
                str(eval_result.artifacts.structures[name]), chain_id, ca_only=True
            )
            if not len(coords):
                raise ValueError(f"single_chain_ca_rog found no CA atoms in {name} chain {chain_id}")
            radii.append(_radius_of_gyration_from_coords(coords))
        if not radii:
            raise ValueError(f"single_chain_ca_rog selected no chains in {name}")
        scores[name] = float(np.mean(radii))
    return scores


def _protomer_sse_fraction(proto_ss, proto_name: str, sse_type: str) -> float:
    chains = proto_ss.get(proto_name, [])
    if not chains:
        return 0.0

    target_sets = {
        "H": {"H", "G", "I"},
        "E": {"E", "B"},
    }

    target_codes = target_sets.get(sse_type, None)
    total = sum(len(chain) for chain in chains)
    if total == 0:
        return 0.0

    if target_codes is None:  # loop/other
        helix = target_sets["H"]
        strand = target_sets["E"]
        count = sum(
            sum(1 for res in chain if res not in helix and res not in strand)
            for chain in chains
        )
    else:
        count = sum(
            sum(1 for res in chain if res in target_codes)
            for chain in chains
        )

    return count / total


def _selected_dssp(eval_result, name, selector, context):
    selection = CoordinateSelection.from_evaluation(eval_result, name, selector, context=context)
    path = pathlib.Path(eval_result.artifacts.structures[name])
    for chain_id, selected in selection.polymer_residues().items():
        chain = selection.context.by_chain[name, chain_id]
        dssp = _dssp_list_for_chain_subset(path, [chain_id])
        if chain.sequence is None or len(dssp) != len(chain.sequence):
            raise ValueError(f"DSSP does not cover every residue in {name}.{chain_id}")
        positions = sorted(selected.values())
        yield positions, [dssp[position - 1] for position in positions]


@loss_registry.register(
    required_params=["sse_type"],
    optional_params=["included_protomers", "selector"],
    description="Compute DSSP fraction of a specific SSE type (E/H/L) for protomers",
    result_scope="object", unit="fraction",
)
def secondary_structure_fraction(
    eval_result,
    included_protomers: str | None = None,
    sse_type: str = "H",
    selector=None,
    *,
    selector_context=None,
):
    """Return the DSSP fraction for the requested secondary structure type."""

    sse_type = sse_type.upper()
    if sse_type not in ("E", "H", "L"):
        raise ValueError("sse_type must be one of 'E', 'H', or 'L'")
    if selector is not None:
        return {
            name: float(np.mean([
                sum(_collapse_dssp_symbol(code) == sse_type for code in symbols) / len(symbols)
                for _, symbols in _selected_dssp(eval_result, name, selector, selector_context)
            ]))
            for name in eval_result.names
        }

    include = [p.strip() for p in included_protomers.split(",") if p.strip()]

    result = {}
    for oligo_name in eval_result.names:
        path = eval_result.artifacts.structures.get(oligo_name)
        if path is None:
            raise ValueError(f"DSSP fraction for {oligo_name!r}: missing evaluation coordinates")
        path_obj = pathlib.Path(str(path))
        fractions = []
        for idx, proto in enumerate(oligo_name):
            if proto not in include:
                continue
            chain_id = int_id_to_str_id(idx + 1)
            dssp_list = _dssp_list_for_chain_subset(path_obj, [chain_id])
            if not dssp_list:
                raise ValueError(f"DSSP found no assignments for {oligo_name!r} chain {chain_id!r}")
            collapsed = [_collapse_dssp_symbol(x) for x in dssp_list]
            fractions.append(
                float(sum(1 for x in collapsed if x == sse_type) / len(collapsed))
            )
        if not fractions:
            raise ValueError(f"DSSP fraction selected no chains in {oligo_name!r}")
        result[oligo_name] = float(sum(fractions) / len(fractions))

    return result


@loss_registry.register(
    required_params=["sse_type"],
    optional_params=["included_protomers", "selector"],
    description="Compute longest contiguous DSSP run fraction for protomers",
    result_scope="object", unit="fraction",
)
def longest_secondary_structure_run_fraction(
    eval_result,
    included_protomers: str | None = None,
    sse_type: str = "H",
    selector=None,
    *,
    selector_context=None,
):
    """Return the max contiguous SSE run fraction across included protomer copies."""

    sse_type = sse_type.upper()
    if sse_type not in ("E", "H", "L"):
        raise ValueError("sse_type must be one of 'E', 'H', or 'L'")
    if selector is not None:
        return {
            name: max(
                _longest_sse_run_fraction_from_chunk(symbols, sse_type, positions=positions)
                for positions, symbols in _selected_dssp(eval_result, name, selector, selector_context)
            )
            for name in eval_result.names
        }

    include = {p.strip() for p in included_protomers.split(",") if p.strip()}

    result = {}
    for oligo_name in eval_result.names:
        path = eval_result.artifacts.structures.get(oligo_name)
        if path is None:
            raise ValueError(f"DSSP longest run for {oligo_name!r}: missing evaluation coordinates")
        path_obj = pathlib.Path(str(path))
        fractions = []
        for idx, proto in enumerate(oligo_name):
            if proto not in include:
                continue
            chain_id = int_id_to_str_id(idx + 1)
            dssp_list = _dssp_list_for_chain_subset(path_obj, [chain_id])
            if not dssp_list:
                raise ValueError(f"DSSP found no assignments for {oligo_name!r} chain {chain_id!r}")
            fractions.append(_longest_sse_run_fraction_from_chunk(dssp_list, sse_type))
        if not fractions:
            raise ValueError(f"DSSP longest run selected no chains in {oligo_name!r}")
        result[oligo_name] = float(max(fractions))

    return result


@loss_registry.register(
    required_params=["EHL_fractions"], optional_params=["selector"],
    description="Minimum DSSP fractions for helices, beta strands, and other structures",
    result_scope="object", unit="fraction",
)
def min_dssp_fractions(eval_result, EHL_fractions, selector=None):
    """Compute minimum DSSP fraction for each oligo."""
    result = {}
    min_frac_helix, min_frac_beta, min_frac_other = EHL_fractions.split(",")
    if all(value == "None" for value in (min_frac_helix, min_frac_beta, min_frac_other)):
        raise ValueError("min_dssp_fractions requires at least one target fraction")
    for oligo_name in eval_result.names:
        path = eval_result.artifacts.structures.get(oligo_name)
        if path is None:
            raise ValueError(f"DSSP fractions for {oligo_name!r}: missing evaluation coordinates")
        # calculate dssp for each pose
        dssp_list = dssp_wrapper(str(path))
        if selector is not None:
            from Bio.PDB.Polypeptide import is_aa

            region = CoordinateSelection.from_evaluation(eval_result, oligo_name, selector)
            wanted = region.polymer_residues()
            model = load_readonly_model(path)
            residues = [residue for residue in model.get_residues() if residue.id[0] == " " and is_aa(residue)]
            if len(residues) != len(dssp_list):
                raise ValueError(f"DSSP does not cover the complete original protein in {oligo_name!r}")
            dssp_list = [symbol for residue, symbol in zip(residues, dssp_list, strict=True)
                         if region.includes_residue(residue)]
            if len(dssp_list) != sum(len(labels) for labels in wanted.values()):
                raise ValueError(f"Selector sites are missing DSSP assignments in {oligo_name!r}")
        if not dssp_list:
            raise ValueError(f"DSSP found no selected assignments for {oligo_name!r}")
        fraction_beta, fraction_helix, fraction_other = calculate_dssp_fractions(dssp_list)
        frac_delta = []
        if min_frac_helix is not None and min_frac_helix != "None":
            frac_delta.append(abs(fraction_helix - float(min_frac_helix)))
        if min_frac_beta is not None and min_frac_beta != "None":
            frac_delta.append(abs(fraction_beta - float(min_frac_beta)))
        if min_frac_other is not None and min_frac_other != "None":
            frac_delta.append(abs(fraction_other - float(min_frac_other)))
        result[oligo_name] = np.mean(frac_delta)
    return result
