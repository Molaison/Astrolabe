"""Native V2 library preparation from COMBS2024 and its original PDB structures.

The exact reciprocal sidechain annotations nominate source instances. Validate
both endpoints in one proper rigid fit to their original heavy atoms, using
the established 0.05 Å RMSD limit per COMBS residue fragment. No family quota.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from Bio.SeqUtils import seq3

from .vdm_geometry import ACCEPTORS, HYDROGEN_PARENT, SIDECHAINS, _edges, _selected_library, normalize_pair_types

_KEYS = ['CG', 'rota', 'probe_name']
_RESIDUE = ['pdb_name', 'pdb_chain', 'pdb_resnum', 'pdb_segment', 'resname']
_COLUMNS = ['chain', 'resnum', 'name', 'c_x', 'c_y', 'c_z', 'contact_hb', 'partners_hb', *_RESIDUE]
_ENDPOINTS = ('X9', 'X10', 'X11', 'Y10')
_BACKBONE = ('N', 'CA', 'C', 'O')
_AA = {seq3(aa).upper(): aa for aa in SIDECHAINS}
_TOLERANCE = 0.05


class _Reject(ValueError):
    pass


def _require(condition, reason):
    if not condition:
        raise _Reject(reason)


def _provenance(rows):
    sources = {tuple(row[col] for col in _RESIDUE) for row in rows}
    _require(len(sources) == 1, 'ambiguous_or_missing_database_residue')
    pdb_name, chain, resnum, segment, resname = next(iter(sources))
    _require(pdb_name is not None and chain is not None and resnum is not None,
             'missing_database_provenance')
    return dict(pdb_name=pdb_name, chain=chain.strip(), resnum=int(resnum),
                segment=(segment or '').strip(), resname=resname)


@lru_cache(maxsize=32)
def _read_original(path):
    """Index the old extractor's PDB identity keys without selecting altlocs."""
    indexed, models = defaultdict(dict), set()
    occurrences = defaultdict(int)
    model, last_chain = '1', ''
    raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    for line in raw.decode('ascii', errors='replace').splitlines():
        record = line[:6]
        if record.startswith('MODEL'):
            model = line[10:14].strip()
            models.add(model)
        elif record.startswith('TER'):
            occurrences[line[21:22].strip() or last_chain] += 1
        elif record == 'ATOM  ':
            models.add(model)
            chain = last_chain = line[21:22].strip()
            number = int(line[22:26])
            name = line[12:16].strip()
            element = line[76:78].strip().upper() or name.lstrip('0123456789')[:1]
            if element in ('H', 'D'):
                continue
            key = (model, occurrences[chain], line[26:27].strip(), line[17:20].strip(), line[72:76].strip())
            atoms = indexed[(chain, number)].setdefault(key, {})
            if name in atoms or float(line[54:60].strip() or 0) <= 0:
                atoms[name] = None
            else:
                atoms[name] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return indexed, models, hashlib.sha256(raw).hexdigest()


def _original_residue(indexed, source):
    choices = indexed.get((source['chain'], source['resnum']), {})
    _require(bool(choices), 'missing_original_residue')
    _require(len(choices) == 1, 'ambiguous_original_residue')
    (model, occurrence, insertion_code, resname, segment), atoms = next(iter(choices.items()))
    _require(resname == source['resname'], 'original_resname_mismatch')
    identity = dict(model=model, chain=source['chain'], polymer_occurrence=occurrence,
                    resnum=source['resnum'], insertion_code=insertion_code,
                    resname=resname, segment=segment)
    return identity, atoms


def _coordinates(atoms, names):
    _require(all(name in atoms for name in names), 'missing_original_atom')
    _require(all(atoms[name] is not None for name in names), 'ambiguous_or_invalid_original_atom')
    result = np.asarray([atoms[name] for name in names], dtype=float)
    _require(np.isfinite(result).all(), 'invalid_original_coordinate')
    return result


def _record(rows, original_path, table, key, pdb_id):
    groups = {label: [] for label in _ENDPOINTS}
    for row in rows:
        label = f"{row['chain']}{row['resnum']}"
        if label in groups:
            groups[label].append(row)
    sources = {label: _provenance(atoms) for label, atoms in groups.items()}
    x, y = sources['X10'], sources['Y10']
    _require(all(src['pdb_name'] == x['pdb_name'] for src in sources.values()), 'different_database_structures')
    _require(all((sources[label]['chain'], sources[label]['segment']) == (x['chain'], x['segment'])
                 for label in ('X9', 'X11')), 'inconsistent_x_fragment_source')
    x_aa, y_aa = _AA.get(x['resname']), _AA.get(y['resname'])
    _require(x_aa and y_aa, 'unsupported_endpoint_identity')
    try:
        indexed, models, source_digest = _read_original(original_path)
    except (OSError, EOFError, ValueError):
        raise _Reject('unreadable_original_pdb') from None
    _require(len(models) == 1, 'ambiguous_original_models')
    original = {label: _original_residue(indexed, src) for label, src in sources.items()}
    identity_fields = ('chain', 'polymer_occurrence', 'resnum', 'insertion_code')
    identities = {label: tuple(value[0][field] for field in identity_fields)
                  for label, value in original.items()}
    _require(len({identities[label] for label in ('X9', 'X10', 'X11')}) == 3,
             'duplicate_x_fragment_residue')
    _require(len({identities[label][:2] for label in ('X9', 'X10', 'X11')}) == 1,
             'inconsistent_original_x_polymer')
    _require(identities['X10'] != identities['Y10'], 'same_original_residue')
    coords = {}
    for label, atoms in groups.items():
        heavy = [row for row in atoms if row['name'].lstrip('0123456789')[:1] not in ('H', 'D')]
        names = [row['name'] for row in heavy]
        _require(bool(names) and len(names) == len(set(names)), 'ambiguous_or_missing_database_heavy_atom')
        minimal = _BACKBONE if label != 'Y10' else ()
        if label == 'X10':
            minimal += SIDECHAINS[x_aa]
        _require(set(minimal) <= set(names), 'incomplete_database_heavy_atoms')
        db_coords = np.asarray([[row[axis] for axis in ('c_x', 'c_y', 'c_z')] for row in heavy], dtype=float)
        _require(np.isfinite(db_coords).all(), 'invalid_database_coordinate')
        coords[label] = (_coordinates(original[label][1], names), db_coords)
    mobile, target = coords['X10']
    x_mean, y_mean = mobile.mean(axis=0), target.mean(axis=0)
    centered = mobile - x_mean
    _require(np.linalg.matrix_rank(centered) == 3, 'degenerate_fit')
    left, _, right = np.linalg.svd(centered.T @ (target - y_mean))
    rotation = left @ right
    _require(np.linalg.det(rotation) > 0, 'reflection_required')
    translation = y_mean - x_mean @ rotation
    rmsd = {label: float(np.sqrt(np.mean(np.sum((a @ rotation + translation - b)**2, axis=1))))
            for label, (a, b) in coords.items()}
    _require(all(value <= _TOLERANCE for value in rmsd.values()), 'rmsd_exceeds_threshold')

    units = {}
    for label, aa in (('X10', x_aa), ('Y10', y_aa)):
        atoms = original[label][1]
        backbone = _BACKBONE + (('OXT',) if 'OXT' in atoms else ())
        _require(set(atoms) <= set(backbone + SIDECHAINS[aa]), 'unexpected_original_endpoint_atom')
        # Export both endpoints in original PDB coordinates, preserving one
        # verified physical placement across COMBS labels and reversed rows.
        units[label] = dict(aa=aa,
                            backbone=dict(zip(backbone, _coordinates(atoms, backbone).tolist())),
                            sidechain=dict(zip(SIDECHAINS[aa], _coordinates(atoms, SIDECHAINS[aa]).tolist())))
    first, second = sorted(units, key=lambda label: (units[label]['aa'], identities[label]))
    pair_identity = (pdb_id, *sorted((identities['X10'], identities['Y10'])))
    pair = dict(first=units[first], second=units[second],
                family_id=f"{units[first]['aa']}-{units[second]['aa']}",
                source=dict(pdb_id=pdb_id, pdb_path=str(original_path), pdb_sha256=source_digest,
                            first=original[first][0], second=original[second][0],
                            endpoint_mapping=dict(first=first, second=second),
                            database_file=str(table), database_label=table.parent.name,
                            file_key=key, natural_pair_identity=pair_identity,
                            hbond_contacts=[{col: row[col] for col in ('chain', 'resnum', 'name', 'partners_hb')}
                                            for label in ('X10', 'Y10') for row in groups[label] if row['contact_hb']],
                            fit_errors=rmsd,
                            coordinate_frame='original PDB',
                            transform_original_to_vdm=dict(rotation=rotation.tolist(), translation=translation.tolist())))
    edges = _edges(pair)
    _require(bool(edges), 'no_verified_reciprocal_sidechain_edge')
    return (pair_identity, tuple(edges)), pair


def _annotated_instances(table, polars):
    pl = polars
    # Only chemically possible endpoint pairs enter the expensive heavy-atom
    # recovery. The two directions use the same keys with reversed chain labels.
    donors = pl.DataFrame([(seq3(aa).upper(), atom) for aa, names in HYDROGEN_PARENT.items() for atom in names],
                          schema=['resname', 'name'], orient='row').lazy()
    acceptors = pl.DataFrame([(seq3(aa).upper(), atom) for aa, names in ACCEPTORS.items() for atom in names],
                             schema=['resname', 'name'], orient='row').lazy()
    rows = pl.scan_parquet(table).select([*_KEYS, *_COLUMNS]).with_columns(
        pl.col('resname', 'chain', 'name', 'pdb_name', 'partners_hb').cast(pl.String),
        (pl.col('contact_hb').cast(pl.Float32) == 1).alias('contact_hb'),
    )
    contacts = rows.filter((pl.col('resnum') == 10) & pl.col('contact_hb') & pl.col('chain').is_in(['X', 'Y']))
    contacts = contacts.select([*_KEYS, 'chain', 'resname', 'name', 'partners_hb'])
    contacts = contacts.with_columns(pl.col('partners_hb').str.split(',')).explode('partners_hb')
    contacts = contacts.with_columns(pl.col('partners_hb').str.strip_chars())
    donor = contacts.join(donors, on=['resname', 'name']).rename({'name': 'h', 'partners_hb': 'a'})
    acceptor = contacts.join(acceptors, on=['resname', 'name']).rename({'name': 'a', 'partners_hb': 'h'})
    direct = donor.join(acceptor, on=[*_KEYS, 'h', 'a']).filter(pl.col('chain') != pl.col('chain_right'))
    return rows, direct.select(_KEYS).unique().collect()


def _tables(database):
    tables = sorted(database.glob('*/*.parquet.gzip'))
    if not tables:
        raise ValueError(f'No COMBS parquet tables under {database}')
    return tables


def _originals(directory):
    paths = defaultdict(list)
    for pattern in ('*.pdb', '*.pdb.gz'):
        for path in directory.glob(pattern):
            if path.with_name(path.name + '.aria2').exists():
                continue
            paths[path.name.split('.')[0].lower()].append(path)
    return paths


def _load_polars():
    try:
        import polars
    except ModuleNotFoundError as error:
        if error.name != 'polars':
            raise
        raise ValueError('Install the Astrolabe[vdm-library] extra in the Python running this command.') from error
    return polars


def missing_originals(database, originals, output):
    pl = _load_polars()

    local = _originals(originals)
    sources = set()
    for table in _tables(database):
        if table.name.split('.')[0] not in _AA:
            continue
        rows, keys = _annotated_instances(table, pl)
        if keys.height:
            ids = (rows.filter((pl.col('chain') == 'X') & (pl.col('resnum') == 10))
                   .join(keys.lazy(), on=_KEYS, how='semi')
                   .select(pl.col('pdb_name').str.slice(0, 4).str.to_lowercase())
                   .unique().collect().to_series().drop_nulls())
            sources.update(pdb_id for pdb_id in ids.to_list() if len(pdb_id) == 4 and pdb_id.isalnum())
    missing = sorted(sources - local.keys())
    with output.open('x') as handle:
        handle.write(''.join(f'{pdb_id}\n' for pdb_id in missing))
    print(json.dumps(dict(annotated_source_ids=len(sources), locally_absent_ids=len(missing))))


def _verify_source(task):
    table, choices, pdb_id, rows = task
    if len(choices) != 1:
        reason = 'missing_original_pdb' if not choices else 'ambiguous_original_pdb_path'
        return Counter({reason: len(rows)}), []
    rejected, successful = Counter(), []
    for row in rows:
        try:
            successful.append(_record(row['atoms'], choices[0], table,
                                      {key: row[key] for key in _KEYS}, pdb_id))
        except _Reject as error:
            rejected[str(error)] += 1
    return rejected, successful


def extract(database, originals, output, inventory, workers):
    pl = _load_polars()

    started = time.monotonic()
    tables = _tables(database)
    paths = {}
    for directory in originals:
        for pdb_id, paths_for_id in _originals(directory).items():
            # Prefer the preserved original snapshot for IDs it already has.
            paths.setdefault(pdb_id, paths_for_id)
    if not paths:
        raise ValueError(f'No source PDBs under {originals}')
    counts, families, seen, files = Counter(), Counter(), set(), []
    partial = output.with_name(f'.{output.name}.partial')
    with partial.open('x') as handle, ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context('spawn')
    ) as pool:
        handle.write('{"schema_version":2,"pairs":[\n')
        for table in tables:
            stats = Counter()
            if table.name.split('.')[0] not in _AA:
                # X10's table identity has no COMBS sidechain donor or acceptor.
                files.append(dict(table=str(table), skipped='no_canonical_sidechain_hbond_chemistry_at_X10'))
                continue
            rows, keys = _annotated_instances(table, pl)
            stats['reciprocal_annotated_instances'] = keys.height
            if keys.height:
                recovered = (rows.join(keys.lazy(), on=_KEYS, how='semi')
                             .group_by(_KEYS).agg(pl.struct(_COLUMNS).alias('atoms'),
                                 pl.col('pdb_name').first().str.slice(0, 4).str.to_lowercase().alias('pdb_id'))
                             .sort(['pdb_id', *_KEYS]).collect())
                sources = itertools.groupby(recovered.iter_rows(named=True), key=lambda row: row['pdb_id'])
                tasks = ((table, paths.get(pdb_id, ()), pdb_id, list(source_rows))
                         for pdb_id, source_rows in sources)
                verified = map(_verify_source, tasks) if workers == 1 else pool.map(_verify_source, tasks, chunksize=8)
                for rejected, successful in verified:
                    stats.update(rejected)
                    for identity, pair in successful:
                        if identity in seen:
                            stats['duplicate_original_pair_and_edges'] += 1
                            continue
                        handle.write(',\n' if seen else '')
                        json.dump(pair, handle, separators=(',', ':'), allow_nan=False)
                        seen.add(identity)
                        families[pair['family_id']] += 1
                        stats['accepted'] += 1
            if sum(value for name, value in stats.items() if name != 'reciprocal_annotated_instances') != keys.height:
                raise RuntimeError(f'Unaccounted annotated instances in {table}')
            counts.update(stats)
            files.append(dict(table=str(table), counts=dict(stats)))
            print(json.dumps(files[-1]), flush=True)
        handle.write('\n]}\n')
    if not seen:
        raise ValueError('Extraction did not recover any verified motif')
    partial.rename(output)
    report = dict(database=str(database), originals=list(map(str, originals)), original_ids=len(paths),
                  tables=len(tables), counts=dict(counts), families=dict(sorted(families.items())),
                  family_quota=None, rmsd_limit_A=_TOLERANCE, workers=workers,
                  elapsed_seconds=time.monotonic() - started, sources=files,
                  duplicate_rule='same original residue pair and same directed heavy-atom edges')
    with inventory.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'sources'}), flush=True)


def run(args):
    if args.command in {'build', 'extract'}:
        if args.output.exists() or args.inventory.exists():
            raise ValueError('build requires new library and inventory destinations')
        if args.workers < 1:
            raise ValueError('--workers must be positive')
        extract(args.database, args.originals, args.output, args.inventory, args.workers)
    elif args.command == 'missing-originals':
        missing_originals(args.database, args.originals, args.output)
    else:
        _, _, records, families = _selected_library(args.library, validate_geometry=False)
        chosen = normalize_pair_types(args.pair_types) if args.pair_types else "all"
        missing = [] if chosen == "all" else sorted(set(chosen) - families.keys())
        selected = {family: count for family, count in sorted(families.items())
                    if chosen == "all" or family in chosen}
        print(json.dumps(dict(records=records, family_count=len(families), selected_records=sum(selected.values()),
                              families=selected, missing_families=missing, geometry_validated=False), indent=2))
    return 0


def main():
    from astrolabe.cli.vdm_library_cli import add_arguments

    parser = add_arguments(argparse.ArgumentParser(description=__doc__))
    try:
        return run(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
