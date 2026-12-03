"""Reconcile the registered names with the executed CPU replay receipts."""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys


destination = Path(__file__).resolve().parent
results = Path(sys.argv[1]).resolve()
replay_batches = {
    'close-final': ('community', 'ligand', 'symmetry', 'hole'),
    'close-supplement': ('screening', 'stages'),
    'close-extended': ('extra',),
    'close-last': ('yaml', 'legacy-protocols', 'boundaries', 'odesign-native', 'host-dssp'),
    'close-formats': ('bindcraft-native', 'chemistry'),
    'close-format-projection': ('formats',),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_replay(path):
    return [json.loads(line.removeprefix('RECEIPT ')) for line in path.read_text().splitlines()
            if line.startswith('RECEIPT ') and '"outcomes"' in line]


def serializable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [serializable(item) for item in value]
    return value


def matching(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return math.isclose(left, right, abs_tol=1e-6, rel_tol=1e-6)
    if isinstance(left, dict) and isinstance(right, dict):
        comparable = {'value', 'threshold', 'gate', 'early', 'terms', 'python_rng_next'} & left.keys()
        fields = comparable if 'status' in left else left.keys()
        return (left.get('status') == right.get('status')
                and all(key in right and matching(left[key], right[key]) for key in fields))
    return left == right


def comparison(baseline, variant):
    if baseline['status'] == variant['status'] == 'rejected':
        return 'same_failure_type' if baseline['type'] == variant['type'] else 'different_failure'
    return 'equal' if matching(baseline, variant) else 'different'


runs = []
measurements = []
for batch, groups in replay_batches.items():
    for group in groups:
        paths = {role: results / batch / f'{role}-{group}' for role in ('baseline', 'candidate')}
        records = {}
        for role, prefix in paths.items():
            exit_code = int(prefix.with_suffix('.exit').read_text())
            if exit_code != 0:
                raise RuntimeError(f'Incomplete {role} replay at {prefix}')
            records[role] = read_replay(prefix.with_suffix('.log'))
            runs.append({'batch': batch, 'group': group, 'role': role, 'exit': exit_code,
                         'log': str(prefix.with_suffix('.log')),
                         'command': prefix.with_suffix('.command').read_text().strip()})
        for baseline, candidate in zip(records['baseline'], records['candidate'], strict=True):
            labels = ('kind', 'label', 'stage', 'yaml')
            if any(baseline.get(label) != candidate.get(label) for label in labels):
                raise ValueError(f'Unpaired baseline and candidate in {batch}/{group}')
            observed = baseline['outcomes']['legacy']
            entries = candidate['outcomes']
            row = {**candidate, 'batch': batch, 'baseline': observed,
                   'legacy_comparison': comparison(observed, entries['legacy'])}
            if 'whole' in entries:
                row['whole_comparison'] = comparison(observed, entries['whole'])
            if (group == 'stages' and row.get('kind') == 'circle_dual_cyclic'
                    and observed['status'] == 'rejected'):
                row['legacy_comparison'] = 'legacy_config_rejected_new_parameter'
                row['whole_comparison'] = 'replaced_by_default_terminal_exclusion_control'
            if group == 'community' and row.get('kind') == 'tmscore' and entries['whole']['status'] == 'rejected':
                row['whole_comparison'] = 'replaced_by_valid_fixed_reference_selector'
            if group == 'odesign-native':
                native_stdout = (results / batch / 'odesign-native/direct.log').read_text()
                native_output = float(re.search(r'^TM-score\s*=\s*([0-9.]+)', native_stdout, re.M)[1])
                if entries['legacy']['status'] != 'scored' or not matching(entries['legacy']['value'], native_output):
                    raise ValueError('ODesign LossEngine result and official executable stdout disagree')
                row['native_stdout'] = native_output
                row['legacy_comparison'] = 'restored_native_parser'
            if row.get('label') == 'C3 mmCIF':
                pdb = next(entry['outcomes'] for entry in records['candidate']
                           if entry.get('label') == 'C3 PDB control for mmCIF')
                if any(comparison(pdb[scope], entries[scope]) != 'equal' for scope in ('whole', 'roi')):
                    raise ValueError('AnAnaS mmCIF projection disagrees with the original PDB control')
                row['native_pdb_comparison'] = 'equal'
                row['whole_comparison'] = 'legacy_mmcif_sentinel_native_pdb_projection'
            row['case'] = len(measurements) + 1
            measurements.append(row)

for case, expected in (('whole-chain', 0), ('partial-chain', 2)):
    prefix = results / 'close-last' / f'cli-{case}'
    exit_code = int(prefix.with_suffix('.exit').read_text())
    log = prefix.with_suffix('.log').read_text()
    if exit_code != expected or (case == 'partial-chain' and 'requires whole chains' not in log):
        raise ValueError(f'Unexpected public CLI result for {case}')
    runs.append({'batch': 'close-last', 'group': f'cli-{case}', 'role': 'candidate',
                 'exit': exit_code, 'log': str(prefix.with_suffix('.log')),
                 'command': prefix.with_suffix('.command').read_text().strip()})


def family(name, owner):
    if owner in {'confidence', 'frozen_af3', 'sample_confidence', 'pair_pae', 'ipsae2'}:
        return '其他-置信度'
    if owner in {'ph_binding_endpoint', 'ph_core', 'ph_sensitive', 'predocker', 'rna_secondary', 'rfd4_native', 'rosetta_crystal', 'sequence'}:
        return f'其他-{owner}'
    fixed_owners = {'binding_site': '03', 'channel_hole': '05', 'cyclic': '07',
                    'cyclic_closure': '08', 'interface_holes': '05', 'interface_motif': '01',
                    'peptide_plug': '05', 'repeat_symmetry': '09', 'rfd4_feedback': '06'}
    if owner in fixed_owners:
        return fixed_owners[owner]
    if name.startswith(('ipae', 'plddt', 'bfactor', 'halludesign', 'interchain_pae', 'ligand_protein_iptm')) or 'plddt' in name:
        return '其他-置信度'
    if 'dssp' in name or 'structure_fraction' in name or 'structure_run' in name or 'loop_pct' in name:
        return '02'
    if 'rmsd' in name or 'tmscore' in name or name.endswith('rog'):
        return '01'
    if name in {'com_distance', 'cd47_antibody_like_epitope_score', 'ligand_aligned_reference_pose_distance'} or name.startswith('clash_pairs'):
        return '03'
    if 'occupancy' in name or 'holes' in name or name.endswith('ca90'):
        return '05'
    if ('sasa' in name.lower() or 'buried' in name and 'hbonds' not in name
            or name.startswith('contact_molecular_surface') or 'hydrophobicity' in name
            or name.startswith('bindcraft_interface_aa_count_') or name == 'bindcraft_interface_nres'):
        return '04'
    return '06'


original = {row['name']: row for row in read_jsonl(destination / 'registry-baseline.jsonl')}
initial = {row['name']: row for row in read_jsonl(results / 'close-last/baseline-registry.jsonl')}
built = {row['name']: row for row in read_jsonl(results / 'close-last/candidate-registry.jsonl')}
if original.keys() != initial.keys() or initial.keys() != built.keys():
    raise ValueError('Registered names differ between the scope, integration baseline and candidate')
references = defaultdict(list)
for line in (destination / 'legacy-yaml.tsv').read_text().splitlines():
    location, marker, name = line.partition('_type:')
    if marker:
        references[name.strip().strip('"\'')].append(location.rstrip(' :\t'))
by_name = defaultdict(list)
for entry in measurements:
    if entry.get('kind'):
        by_name[entry['kind']].append(entry)


def status(rows, scope):
    if not rows:
        return 'outside-nine-families' if scope.startswith('其他') else 'not-replayed'
    if any(row['legacy_comparison'] == 'restored_native_parser' for row in rows):
        return 'restored-native-parser-replayed'
    passed = [row for row in rows if row['legacy_comparison'] == 'equal']
    if not passed:
        return 'native-positive-blocked' if any(row['legacy_comparison'] == 'same_failure_type' for row in rows) else 'different'
    if any(row.get('whole_comparison') == 'equal' and row['outcomes'].get('roi', {}).get('status') == 'scored' for row in passed):
        return 'local-selection-replayed'
    if any(row.get('whole_comparison') == 'equal' for row in passed):
        return 'whole-chain-replayed'
    return 'legacy-protocol-replayed'


with (destination / 'registry.tsv').open('w') as ledger:
    ledger.write('family\t_type\towner\tstatus\tcase_ids\tcandidate_required\tcandidate_optional\told_yaml\n')
    for name, accepted in built.items():
        scope = family(name, accepted['owner'].rsplit('.', 1)[-1])
        rows = by_name[name]
        columns = [scope, name, accepted['owner'], status(rows, scope), ','.join(str(row['case']) for row in rows),
                   ','.join(accepted['required'] or []), ','.join(accepted['optional'] or []), ' '.join(references[name])]
        ledger.write('\t'.join(column or '-' for column in columns) + '\n')

for filename, rows in (('measurements.jsonl', measurements), ('commands.jsonl', runs)):
    with (destination / filename).open('w') as handle:
        for row in rows:
            print(json.dumps(serializable(row), ensure_ascii=False, allow_nan=False), file=handle)
