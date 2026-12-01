"""Read existing ULRL outputs and report target localization; never fit a model."""

import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CLASSES = {'cifar10': 10, 'cifar100': 100, 'tiny': 200, 'gtsrb': 43}
DEFAULT_LIST = 'config/analysis/ulrl_localization_records_24.json'
FULL_LIST = 'config/analysis/ulrl_localization_records_44.json'
NAMES = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')
LOG_PATTERN = re.compile(r'Indices of neurons with maximal changes based on MAD:\s*(\[[^\r\n]*\])')
ROW_FIELDS = ['dataset', 'attack', 'result_file', 'run_name', 'status', 'error',
              'candidate_indices', 'candidate_count', 'predicted_target', 'true_target',
              'unique_target_provided', 'single_target_correct', 'candidate_set_hit',
              'checkpoint_binding_verified', 'defense_complete', 'prediction_source',
              'prediction_source_sha256', 'attack_sha256', 'random_seed', 'trusted_count',
              'acc_pct', 'asr_pct', 'ra_pct']
GROUP_FIELDS = ['dataset', 'attack', 'expected', 'available', 'missing_or_invalid',
                'complete', 'unique_predictions', 'ambiguous_predictions', 'no_candidate',
                'single_target_correct', 'candidate_set_hits',
                'single_target_accuracy_pct', 'candidate_set_hit_rate_pct',
                'partial_single_target_accuracy_pct', 'partial_candidate_set_hit_rate_pct',
                'unique_prediction_coverage_pct', 'correct_among_unique_predictions_pct',
                'unverified_checkpoint_bindings']


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def torch_load(path):
    import torch
    try:
        return torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location='cpu')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def infer_target_from_state(raw):
    """Read only saved poisoned labels; ground truth is never a prediction."""
    state = raw['bd_test']
    storage = state['bd_data_container']['data_dict']
    targets = set()
    for index in state['original_index_array']:
        index = int(index)
        if int(state['poison_indicator'][index]) != 1:
            continue
        entry = storage[index] if index in storage else storage[str(index)]
        label = entry['other_info'][0] if isinstance(entry, dict) else entry[1]
        targets.add(int(label))
    if len(targets) != 1 or not 0 <= next(iter(targets)) < int(raw['num_classes']):
        raise ValueError('Requires one saved all-to-one attack target: ' + str(sorted(targets)))
    return next(iter(targets))


def attack_name(name):
    # Used only for display/grouping, never to infer the true target or dataset.
    for attack in ('adaptive_blend', 'adaptive_patch', 'inputaware', 'blended',
                   'badnet', 'bpp', 'lf', 'ssba', 'wanet', 'refool', 'blind'):
        if name == attack or name.startswith(attack + '_'):
            return attack
    return name


def read_records(path, datasets=None, result_files=None):
    data = json_read(path)
    canonical = json_read(ROOT / FULL_LIST)
    known = {name: dataset for dataset, names in canonical.items() for name in names}
    if isinstance(data, dict):
        pairs = []
        for dataset, names in data.items():
            if dataset not in CLASSES or not isinstance(names, list):
                raise ValueError('record_list must map supported datasets to lists')
            pairs.extend((dataset, name) for name in names)
    elif isinstance(data, list):
        pairs = []
        for name in data:
            if not isinstance(name, str) or name not in known:
                raise ValueError('Unknown folder in flat list; use a dataset-to-folders JSON mapping: ' + str(name))
            pairs.append((known[name], name))
    else:
        raise ValueError('record_list must be a JSON list or dataset mapping')
    selected, seen = [], set()
    for dataset, name in pairs:
        if not isinstance(name, str) or not NAMES.fullmatch(name) or name in seen:
            raise ValueError('Invalid or duplicate record folder: ' + str(name))
        seen.add(name)
        if datasets and dataset not in datasets:
            continue
        if result_files and name not in result_files:
            continue
        selected.append({'dataset': dataset, 'attack': attack_name(name), 'result_file': name})
    if result_files and set(result_files) - {r['result_file'] for r in selected}:
        raise ValueError('Some --result_files are outside the selected list/datasets')
    if not selected:
        raise ValueError('No records selected')
    return selected


def candidates(value, num_classes):
    if not isinstance(value, list) or len(value) > 2:
        raise ValueError('Expected the original ULRL list of zero, one or two classifier rows')
    if any(type(v) is not int or not 0 <= v < num_classes for v in value) or len(set(value)) != len(value):
        raise ValueError('Invalid/duplicate ULRL class indices: ' + str(value))
    return value


def read_prediction(directory, num_classes):
    """Read the native candidate set; do not invent a rank from row order."""
    summary_path = directory / 'ulrl_summary.json'
    if summary_path.is_file():
        summary = json_read(summary_path)
        return candidates(summary['neuron_indices'], num_classes), summary, summary_path
    found = []
    for log in sorted(directory.glob('*.log')):
        text = log.read_text(encoding='utf-8', errors='replace')
        for match in LOG_PATTERN.finditer(text):
            found.append((candidates(ast.literal_eval(match.group(1)), num_classes), log))
    if not found:
        raise FileNotFoundError('No ulrl_summary.json or native MAD candidate line: ' + str(directory))
    if len({tuple(value) for value, _ in found}) != 1:
        raise ValueError('Conflicting candidate lists in logs; select the correct saved run')
    config_path = directory / 'config.json'
    config = json_read(config_path) if config_path.is_file() else {}
    return found[0][0], config, found[-1][1]


def evaluate_record(record, run_name, allow_unverified_legacy=False):
    row = dict(record, run_name=run_name, status='unavailable', error='')
    directory = ROOT / 'record' / record['result_file'] / 'defense/ulrl' / run_name
    try:
        indices, saved, source = read_prediction(directory, CLASSES[record['dataset']])
        row.update(candidate_indices=indices, candidate_count=len(indices),
                   predicted_target=indices[0] if len(indices) == 1 else None,
                   unique_target_provided=len(indices) == 1,
                   prediction_source=str(source), prediction_source_sha256=sha256(source),
                   defense_complete=(directory / 'ulrl_summary.json').is_file() and
                                    (directory / 'defense_result.pt').is_file(),
                   random_seed=saved.get('random_seed'), trusted_count=saved.get('trusted_count'))
        for key, expected in (('dataset', record['dataset']), ('result_file', record['result_file'])):
            if key in saved and saved[key] != expected:
                raise ValueError('Saved ULRL ' + key + ' does not match the selected record')
        attack_path = ROOT / 'record' / record['result_file'] / 'attack_result.pt'
        checksum = sha256(attack_path)
        expected_hash = saved.get('attack_sha256')
        row.update(attack_sha256=checksum, checkpoint_binding_verified=bool(expected_hash))
        if expected_hash and checksum != expected_hash:
            raise ValueError('Original attack checkpoint changed since the ULRL run')
        if not expected_hash and not allow_unverified_legacy:
            raise ValueError('Legacy output has no attack SHA; use --allow_unverified_legacy only after verifying its checkpoint')
        # Reporter-only ground truth: read stored poisoned labels without images,
        # transforms, datasets, a model factory, or any optimization.
        raw = torch_load(attack_path)
        if raw.get('clean_data') != record['dataset'] or raw.get('num_classes') != CLASSES[record['dataset']]:
            raise ValueError('Attack checkpoint dataset/classes differ from record list')
        true_target = infer_target_from_state(raw)
        del raw
        final = saved.get('final_metrics') or {}
        row.update(true_target=true_target, single_target_correct=(len(indices) == 1 and indices[0] == true_target),
                   candidate_set_hit=true_target in indices)
        for metric in ('acc', 'asr', 'ra'):
            if metric in final:
                row[metric + '_pct'] = 100 * float(final[metric])
        row['status'] = 'available'
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        row['error'] = str(exc)
    return row


def aggregate(rows, **labels):
    valid = [r for r in rows if r['status'] == 'available']
    total, available = len(rows), len(valid)
    correct = sum(r['single_target_correct'] for r in valid)
    hits = sum(r['candidate_set_hit'] for r in valid)
    unique = sum(r['unique_target_provided'] for r in valid)
    percentage = lambda n, d: 100 * n / d if d else None
    return dict(labels, expected=total, available=available, missing_or_invalid=total-available,
                complete=available == total, unique_predictions=unique,
                ambiguous_predictions=sum(r['candidate_count'] > 1 for r in valid),
                no_candidate=sum(r['candidate_count'] == 0 for r in valid),
                single_target_correct=correct, candidate_set_hits=hits,
                single_target_accuracy_pct=percentage(correct, total) if available == total else None,
                candidate_set_hit_rate_pct=percentage(hits, total) if available == total else None,
                partial_single_target_accuracy_pct=percentage(correct, available),
                partial_candidate_set_hit_rate_pct=percentage(hits, available),
                unique_prediction_coverage_pct=percentage(unique, available),
                correct_among_unique_predictions_pct=percentage(correct, unique),
                unverified_checkpoint_bindings=sum(not r['checkpoint_binding_verified'] for r in valid))


def csv_write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})


def report(args):
    records = read_records(resolve(args.record_list), args.datasets, args.result_files)
    output = resolve(args.output_dir) if args.output_dir else ROOT / 'analysis/output/ulrl_localization' / args.run_name
    # The input experiment is strictly read-only, including its saved logs/JSON.
    output_resolved = output.resolve()
    record_root = (ROOT / 'record').resolve()
    if output_resolved == record_root or record_root in output_resolved.parents:
        raise ValueError('Report output must be outside record/ to preserve experiment files')
    rows = []
    for record in records:
        row = evaluate_record(record, args.run_name, args.allow_unverified_legacy)
        rows.append(row)
        if row['status'] == 'available':
            print('%s | candidates=%s | true=%s | single correct=%s | set hit=%s' %
                  (record['result_file'], row['candidate_indices'], row['true_target'],
                   row['single_target_correct'], row['candidate_set_hit']), flush=True)
        else:
            print('UNAVAILABLE %s | %s' % (record['result_file'], row['error']), flush=True)
    by_dataset, by_attack = defaultdict(list), defaultdict(list)
    for row in rows:
        by_dataset[row['dataset']].append(row)
        by_attack[row['attack']].append(row)
    dataset_rows = [aggregate(group, dataset=key) for key, group in by_dataset.items()]
    attack_rows = [aggregate(group, attack=key) for key, group in by_attack.items()]
    overall = aggregate(rows)
    csv_write(output / 'localization_results.csv', rows, ROW_FIELDS)
    csv_write(output / 'localization_accuracy_by_dataset.csv', dataset_rows, GROUP_FIELDS)
    csv_write(output / 'localization_accuracy_by_attack.csv', attack_rows, GROUP_FIELDS)
    write_json(output / 'localization_accuracy_overall.json', overall)
    write_json(output / 'missing_or_invalid.json', [r for r in rows if r['status'] != 'available'])
    write_json(output / 'report_protocol.json', {
        'method': 'ULRL', 'action': 'read_existing_outputs_only', 'model_training': False,
        'run_name': args.run_name, 'record_list': str(resolve(args.record_list)), 'records': records,
        'allow_unverified_legacy': args.allow_unverified_legacy,
        'single_target_rule': 'Native candidate list has exactly one class, equal to the true target; zero/two candidates count as not localized.',
        'candidate_set_rule': 'True target occurs in the native list (maximum two classes). Not top-1 accuracy.',
        'ranking': 'No arbitrary first candidate or rounded log statistic used to invent top-1.',
        'missing_rule': 'Main rates remain null until all planned rows are available; partial rates are separate.',
        'true_target_source': 'Reporter reads original attack_result.pt poisoned labels; never config target_label or folder name.',
        'gpu_needed': False})
    for group in dataset_rows + [dict(overall, dataset='ALL')]:
        print('%s | available=%d/%d | single correct=%d | set hits=%d | single accuracy=%s | set hit rate=%s' %
              (group['dataset'], group['available'], group['expected'], group['single_target_correct'],
               group['candidate_set_hits'], group['single_target_accuracy_pct'], group['candidate_set_hit_rate_pct']))
    print('Saved: ' + str(output))
    return overall


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('report',), nargs='?', default='report')
    parser.add_argument('--record_list', default=DEFAULT_LIST)
    parser.add_argument('--run_name', default='preactresnet18_r0p05_seed0_bench_v1', help='Exact existing ULRL run folder')
    parser.add_argument('--datasets', nargs='+', choices=tuple(CLASSES))
    parser.add_argument('--result_files', nargs='+')
    parser.add_argument('--output_dir')
    parser.add_argument('--allow_unverified_legacy', action='store_true', help='Only for manually verified older logs lacking the original attack SHA')
    args = parser.parse_args(argv)
    if not NAMES.fullmatch(args.run_name):
        parser.error('--run_name must be one folder name directly under defense/ulrl/')
    try:
        report(args)
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print('ULRL localization report failed: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
