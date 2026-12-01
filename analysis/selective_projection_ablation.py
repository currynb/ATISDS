"""Pair Full with no initial projection or recovery without direction suppression.

Replay the saved full-run arguments and exact trusted indices. The default runs
both defenses with the current code; attack models are never retrained. Completed
paired Full runs can also be reused for the recovery_only comparison.
"""

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.defense_utils.comparison_io import sha256, torch_load, write_json
from analysis import projection_acceptance

VARIANTS = ('full', 'no_soft_projection')
VARIANT_OVERRIDES = {
    'full': {'selective_projection': True},
    'no_soft_projection': {'selective_projection': False},
    'recovery_only': {'selective_projection': False, 'hard_reproject': False,
                      'feature_reentry_weight': 0.0, 'classifier_reentry_weight': 0.0},
}


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def portable(value):
    path = Path(value).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def output_root(args):
    return ROOT / 'analysis/output/selective_projection' / ('seed%d_%s' % (args.seed, args.tag))


def run_name(variant, args):
    prefix = {'full':'projection_full','no_soft_projection':'no_soft_projection','recovery_only':'recovery_only'}[variant]
    return '%s_seed%d_%s' % (prefix, args.seed, args.tag)


def config_path(record, variant, args):
    return output_root(args) / record['result_file'] / (run_name(variant, args) + '.yaml')


def results_dir(record, variant, args):
    return ROOT / 'record' / record['result_file'] / 'defense/tsid_v2' / run_name(variant, args)


def canonical_config(config):
    """Compare the same representation consumed by the native YAML loader.

    Saved argparse values include img_size tuples; safe YAML serializes them as
    sequences and reloads lists. Normalize before comparison, preserving existing
    YAML bytes (and therefore completed-run configuration hashes).
    """
    return yaml.safe_load(yaml.safe_dump(config, sort_keys=False))


def reference(name, args):
    base = ROOT / 'record' / name / 'defense/tsid_v2'
    names = ['full_seed%d' % args.seed, 'default'] if args.reference_run == 'auto' else [args.reference_run.format(seed=args.seed)]
    diagnostics = []
    for folder in names:
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', folder):
            raise ValueError('reference_run must be a single directory name')
        path = base / folder / 'tsid_v2_artifact.pt'
        if not path.exists():
            diagnostics.append(str(path))
            continue
        artifact = torch_load(path)
        saved = artifact.get('args', {})
        if saved.get('dataset') not in args.datasets:
            continue
        if saved.get('model') != args.model or int(saved.get('random_seed', -1)) != args.seed:
            diagnostics.append(str(path) + ' (model/seed differs)')
            continue
        if (saved.get('result_file', name) != name or not saved.get('selective_projection', True)
                or float(saved.get('alpha_min_recover_improvement', .03)) > 1):
            raise ValueError('Reference is not this checkpoint/full projection configuration: ' + str(path))
        return path, saved
    raise FileNotFoundError('No matching full reference artifact for %s. Set --reference_run to the actual full-method folder. Checked: %s' %
                            (name, '; '.join(diagnostics)))


def prepare_record(name, args):
    artifact_path, saved = reference(name, args)
    index = artifact_path.parent / 'log/index.txt'
    if not index.is_file() and saved.get('index') and resolve(saved['index']).is_file():
        index = resolve(saved['index'])
    if not index.is_file():
        raise FileNotFoundError('Paired ablation requires the exact original clean indices: ' + str(index))
    values = [int(v) for line in index.read_text(encoding='utf-8').splitlines() for v in line.split('#', 1)[0].split()]
    total = 100000 if saved['dataset'] == 'tiny' else 50000
    if len(values) != int(total * float(saved['ratio'])) or len(set(values)) != len(values) or any(not 0 <= i < total for i in values):
        raise ValueError('Reference clean indices do not match the saved budget: ' + str(index))
    checkpoint = ROOT / 'record' / name / 'attack_result.pt'
    record = {'result_file': name, 'dataset': saved['dataset'], 'model': saved['model'],
              'seed': args.seed, 'reference_artifact': portable(artifact_path),
              'reference_summary': portable(artifact_path.parent / 'tsid_v2_summary.json'),
              'reference_sha256': sha256(artifact_path), 'attack_sha256': sha256(checkpoint)}
    destination = output_root(args) / name / 'trusted_index.txt'
    if destination.exists() and destination.read_bytes() != index.read_bytes():
        raise ValueError('Existing frozen index differs; choose another --tag')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(index.read_bytes())
    record['index_sha256'] = sha256(destination)
    for variant in args.variants:
        config = copy.deepcopy(saved)
        for key in ('terminal_info', 'yaml_name', 'yaml_path', 'exp_yaml_path', 'save_path',
                    'checkpoint_load', 'checkpoint_save', 'log', 'result_file', 'selective_projection'):
            config.pop(key, None)
        config.update(index=portable(destination), device=args.device, checkpoint_load=None,
                      checkpoint_save=None, log=None)
        config.update(VARIANT_OVERRIDES[variant])
        config = canonical_config(config)
        path = config_path(record, variant, args)
        if path.exists():
            existing = yaml.safe_load(path.read_text(encoding='utf-8'))
            if not isinstance(existing, dict):
                raise ValueError('Existing paired YAML must contain a mapping: ' + str(path))
            if existing != config:
                changed = sorted(key for key in set(existing or {}) | set(config)
                                 if (existing or {}).get(key) != config.get(key))
                raise ValueError('Existing paired config differs in %s; choose another --tag: %s' %
                                 (', '.join(changed), path))
        if not path.exists():
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    return record


def command(record, variant, args):
    return [sys.executable, 'defense/htell_tsid_robust_target.py', '--result_file', record['result_file'],
            '--yaml_path', 'config/defense/tsid/config.yaml', '--exp_yaml_path', portable(config_path(record, variant, args))]


def validate_finished_outputs(directory, record, variant, args):
    """Recover only a final native save whose runner handshake was interrupted."""
    required = ('tsid_v2_summary.json', 'defense_result.pt', 'tsid_v2_artifact.pt')
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        return False, 'missing final files: ' + ', '.join(missing)
    try:
        summary = json.loads((directory / required[0]).read_text(encoding='utf-8'))
        enabled = variant == 'full'
        expected = {'result_file': record['result_file'], 'dataset': record['dataset'],
                    'model': record['model'], 'random_seed': args.seed,
                    'selective_projection_enabled': enabled}
        if any(summary.get(k) != v for k,v in expected.items()):
            return False, 'summary checkpoint/variant/seed differs'
        if summary['projection_application']['enabled_by_config'] != enabled:
            return False, 'summary projection flag differs'
        model = torch_load(directory / required[1])
        if (model.get('model_name') != record['model'] or model.get('num_classes') !=
                {'cifar10':10, 'cifar100':100, 'tiny':200}[record['dataset']]
                or not isinstance(model.get('model'), dict) or not model['model']):
            return False, 'final checkpoint metadata/model is invalid'
        artifact = torch_load(directory / required[2])
        saved = artifact['args']
        if (any(saved.get(k) != v for k,v in expected.items() if k != 'selective_projection_enabled')
                or saved.get('selective_projection') != enabled or saved.get('yaml_name') != run_name(variant,args)):
            return False, 'artifact checkpoint/variant/seed differs'
        if variant == 'recovery_only' and any(saved.get(k) != v for k,v in VARIANT_OVERRIDES['recovery_only'].items()):
            return False, 'artifact still enables a directional suppression component'
        for key in ('acc','asr','ra'):
            value = float(summary['final_metrics'][key])
            artifact_value = float(artifact['final_metrics'][key])
            if (not math.isfinite(value) or not math.isfinite(artifact_value)
                    or not 0 <= value <= 1 or abs(value - artifact_value) > 1e-12):
                return False, 'final summary/artifact metrics differ'
        return True, 'all final outputs match'
    except Exception as error:
        # A truncated checkpoint/JSON must not be adopted as a completed run.
        return False, 'final files cannot be validated: ' + str(error)


def archive_interrupted(directory, record, previous, reason):
    """Move this run within its own experiment parent, never deleting outputs."""
    parent = (ROOT / 'record' / record['result_file'] / 'defense/tsid_v2').resolve()
    if not directory.is_dir() or directory.is_symlink() or directory.resolve().parent != parent:
        raise ValueError('Unsafe interrupted-run source: ' + str(directory))
    archive_root = directory.parent / '_interrupted_runs'
    if archive_root.is_symlink() or archive_root.resolve().parent != parent:
        raise ValueError('Unsafe interrupted-run archive: ' + str(archive_root))
    archive_root.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    destination = archive_root / (directory.name + '_' + stamp)
    if destination.resolve().parent != archive_root.resolve() or destination.exists():
        raise ValueError('Unsafe/existing interrupted-run destination: ' + str(destination))
    directory.rename(destination)
    write_json(destination / '_runner_restart_context.json', {'previous_runner_state':previous,
               'reason':reason,'restart_policy':'same protocol; restart this defense from the poisoned checkpoint'})
    print('ARCHIVE interrupted run:', destination, flush=True)


def execute(record, variant, args):
    directory = results_dir(record, variant, args)
    protocol = dict(record, config_sha256=sha256(config_path(record, variant, args)),
                    defense_sha256=sha256(ROOT / 'defense/htell_tsid_robust_target.py'),
                    control_sha256=sha256(ROOT / 'utils/defense_utils/projection_control.py'))
    state = config_path(record, variant, args).with_suffix('.protocol.json')
    previous = json.loads(state.read_text(encoding='utf-8')) if state.exists() else None
    complete = (directory / 'tsid_v2_summary.json').is_file() and (directory / 'defense_result.pt').is_file()
    if complete and previous == {'status': 'complete', 'protocol': protocol}:
        print('REUSE complete:', directory, flush=True)
        return
    if directory.exists():
        if not previous or previous.get('protocol') != protocol:
            changed = sorted(key for key in set((previous or {}).get('protocol', {})) | set(protocol)
                             if (previous or {}).get('protocol', {}).get(key) != protocol.get(key))
            raise ValueError('Existing defense protocol is missing/different (%s); preserving output. '
                             'Use a separate --tag for changed experiments: %s' % (', '.join(changed), directory))
        finished, reason = validate_finished_outputs(directory, record, variant, args)
        if finished:
            write_json(state, {'status':'complete','protocol':protocol})
            print('RECOVER completed runner state:', directory, flush=True)
            return
        if not getattr(args,'restart_incomplete',False):
            raise FileExistsError('Incomplete defense (%s). Add --restart_incomplete to archive and rerun only this '
                                  'same-protocol group; completed groups will be reused: %s' % (reason,directory))
        archive_interrupted(directory,record,previous,reason)
    write_json(state, {'status': 'started', 'protocol': protocol})
    value = command(record, variant, args)
    print('RUN ' + shlex.join(value), flush=True)
    subprocess.run(value, cwd=str(ROOT), check=True)
    if not (directory / 'tsid_v2_summary.json').is_file() or not (directory / 'defense_result.pt').is_file():
        raise RuntimeError('Defense did not produce final outputs')
    write_json(state, {'status': 'complete', 'protocol': protocol})


def audit(records, args, source='reference'):
    rows, trials, hashes = [], [], []
    for record in records:
        path = resolve(record['reference_summary']) if source == 'reference' else results_dir(record, 'full', args) / 'tsid_v2_summary.json'
        metadata = {'result_file': record['result_file'], 'dataset': record['dataset'], 'model': record['model'],
                    'random_seed': args.seed, 'seed_evidence': 'saved full-run artifact arguments'}
        row, values, digest = projection_acceptance.read_run(path, metadata)
        if not row['projection_configured']:
            raise ValueError('Acceptance audit must contain full-method runs only: ' + str(path))
        rows.append(row)
        trials.extend(values)
        hashes.append(digest)
    output = output_root(args) / ('acceptance_' + source)
    result, groups = projection_acceptance.export_report(rows, trials, hashes, output)
    overall = projection_acceptance.summarize(rows, ['model'])
    projection_acceptance.write_csv(output / 'projection_overall.csv', overall)
    print('Full-method audit: %d runs; accepted %d/%d; applied %d/%d' %
          (len(rows), result['accepted'], len(rows), result['enabled'], len(rows)))
    print('Acceptance reports:', output)


def accepted_records(records, args):
    """Select by the completed Full group's safety gate, never by final ASR."""
    if not getattr(args,'accepted_only',False):
        return records
    selected = []
    for record in records:
        path = results_dir(record,'full',args) / 'tsid_v2_summary.json'
        if not path.is_file():
            raise FileNotFoundError('Accepted-only selection requires the completed paired Full summary: '+str(path))
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['result_file'] != record['result_file'] or not data['projection_application']['enabled_by_config']:
            raise ValueError('Accepted-only selection must use this checkpoint Full group: '+str(path))
        accepted = data['projection_validation']['accepted']
        if type(accepted) is not bool:
            raise ValueError('Full projection acceptance must be boolean: '+str(path))
        if accepted:
            selected.append(record)
    return selected


def report(records, args):
    records = accepted_records(records,args)
    comparison = getattr(args,'comparison','no_soft_projection')
    pair = ('full',comparison)
    rows, missing = [], []
    for record in records:
        summaries = {}
        for variant in pair:
            path = results_dir(record, variant, args) / 'tsid_v2_summary.json'
            if not path.is_file():
                missing.append(str(path))
                continue
            data = json.loads(path.read_text(encoding='utf-8'))
            if data['result_file'] != record['result_file'] or data['projection_application']['enabled_by_config'] != (variant == 'full'):
                raise ValueError('Wrong checkpoint/variant in ' + str(path))
            summaries[variant] = data
        if len(summaries) != 2:
            continue
        protocols, configs = [], []
        for variant in pair:
            config = config_path(record, variant, args)
            state = json.loads(config.with_suffix('.protocol.json').read_text(encoding='utf-8'))
            protocol = dict(state['protocol'])
            if state['status'] != 'complete' or protocol.pop('config_sha256') != sha256(config):
                raise ValueError('Incomplete or changed paired protocol: ' + str(config))
            protocols.append(protocol)
            configs.append(yaml.safe_load(config.read_text(encoding='utf-8')))
        if protocols[0] != protocols[1]:
            raise ValueError('Paired runs used different code/checkpoint/index/reference: ' + record['result_file'])
        differences = {key for key in set(configs[0]) | set(configs[1]) if configs[0].get(key) != configs[1].get(key)}
        allowed = set(VARIANT_OVERRIDES[comparison])
        if 'selective_projection' not in differences or not differences <= allowed:
            raise ValueError('Pair differs outside the requested ablation components: ' + record['result_file'])
        if any(configs[1].get(k) != v for k,v in VARIANT_OVERRIDES[comparison].items()):
            raise ValueError('A directional component was not disabled: '+record['result_file'])
        full, ablated = summaries['full'], summaries[comparison]
        for key in ('target_label', 'target_semantic_rank', 'selected_shared_rank', 'effective_shared_rank',
                    'counterfactual_count', 'counterfactual_train_count', 'counterfactual_holdout_count'):
            if full[key] != ablated[key]:
                raise ValueError('Upstream state differs before soft projection (%s): %s' % (key, record['result_file']))
        if len(full['alpha']) != len(ablated['alpha']) or any(abs(a-b) > 1e-5 for a,b in zip(full['alpha'], ablated['alpha'])):
            raise ValueError('Alpha fitting differs before projection: ' + record['result_file'])
        if full['projection_validation']['accepted'] != ablated['projection_validation']['accepted']:
            raise ValueError('Safety acceptance differs before projection: ' + record['result_file'])
        if any(abs(full['baseline_metrics'][k] - ablated['baseline_metrics'][k]) > 1e-8 for k in ('acc','asr','ra')):
            raise ValueError('Initial model/test set differs: ' + record['result_file'])
        row = {'dataset': record['dataset'], 'result_file': record['result_file'],
               'original_projection_accepted': full['projection_validation']['accepted'],
               'selected_directions': full['selected_shared_rank']}
        for key in ('acc', 'asr', 'ra'):
            row['full_' + key + '_pct'] = 100 * full['final_metrics'][key]
            row[comparison + '_' + key + '_pct'] = 100 * ablated['final_metrics'][key]
            delta_prefix = 'no_soft' if comparison == 'no_soft_projection' else comparison
            row[delta_prefix + '_minus_full_' + key + '_pp'] = row[comparison + '_' + key + '_pct'] - row['full_' + key + '_pct']
        rows.append(row)
    prefix = 'paired' if comparison == 'no_soft_projection' else 'recovery_only'
    if getattr(args,'accepted_only',False): prefix += '_accepted'
    path = output_root(args) / (prefix+'_results.json')
    write_json(path, {'comparison':comparison,'selection':'Full safety gate accepted' if getattr(args,'accepted_only',False) else 'all pairs',
                     'rows': rows, 'missing': missing, 'delta_definition': comparison+' minus Full, percentage points'})
    projection_acceptance.write_csv(path.with_suffix('.csv'), rows)
    means = []
    for dataset in sorted({row['dataset'] for row in rows}):
        group = [row for row in rows if row['dataset'] == dataset]
        average = {'dataset': dataset, 'paired_attacks': len(group)}
        for key in group[0]:
            if key.endswith('_pct') or key.endswith('_pp'):
                average[key] = sum(row[key] for row in group) / len(group)
        means.append(average)
    projection_acceptance.write_csv(path.with_name(prefix+'_by_dataset.csv'), means)
    print('Paired comparisons:', len(rows), 'Missing summaries:', len(missing), 'Saved:', path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'run', 'audit', 'report'))
    parser.add_argument('--record_list', default='config/defense/ulrl_cgd/all_records.json')
    parser.add_argument('--datasets', nargs='+', choices=('cifar10','cifar100','tiny'), default=['cifar10','cifar100','tiny'])
    parser.add_argument('--model', default='preactresnet18')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--reference_run', default='auto', help='auto checks full_seedN then default, verifying saved seed')
    parser.add_argument('--comparison', choices=('no_soft_projection','recovery_only'), default='no_soft_projection')
    parser.add_argument('--variants', nargs='+', choices=tuple(VARIANT_OVERRIDES))
    parser.add_argument('--accepted_only', action='store_true', help='Only compare groups accepted by the completed paired Full run')
    parser.add_argument('--audit_source', choices=('reference','paired'), default='reference')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--restart_incomplete', action='store_true',
                        help='Archive and restart same-protocol unfinished groups; reuse completed groups')
    parser.add_argument('--tag', default='soft_projection_v1')
    args = parser.parse_args(argv)
    if args.variants is None:
        args.variants = ['full',args.comparison]
    if any(variant not in ('full',args.comparison) for variant in args.variants):
        parser.error('--variants must belong to Full and the selected --comparison')
    if args.action == 'audit' and args.accepted_only:
        parser.error('Acceptance-rate audit requires all full runs; use --accepted_only with plan/run/report')
    if args.seed < 0 or not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag):
        parser.error('Invalid seed/tag')
    os.chdir(str(ROOT))
    try:
        names = json.loads(resolve(args.record_list).read_text(encoding='utf-8'))
        if not isinstance(names, list) or not names or len(set(names)) != len(names) or any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', n) for n in names):
            raise ValueError('record_list must contain unique safe folder names')
        if args.action in ('report',) or (args.action == 'audit' and args.audit_source == 'paired'):
            records = json.loads((output_root(args) / 'records.json').read_text(encoding='utf-8'))
            records = [r for r in records if r['result_file'] in names and r['dataset'] in args.datasets]
        else:
            records = []
            for name in names:
                try:
                    artifact, saved = reference(name, args)
                except FileNotFoundError:
                    # A dataset-specific list avoids requiring other datasets.
                    from analysis.projection_acceptance import infer_labels, DATASETS
                    guessed, _ = infer_labels(name)
                    if guessed not in [DATASETS[d] for d in args.datasets]:
                        continue
                    raise
                record = {'result_file': name, 'dataset': saved['dataset'], 'model': saved['model'],
                          'reference_summary': portable(artifact.parent / 'tsid_v2_summary.json')}
                if args.action != 'audit':
                    record = prepare_record(name, args)
                records.append(record)
        if not records:
            raise ValueError('No selected reference runs')
        if args.action in ('plan','run'):
            saved_path = output_root(args) / 'records.json'
            if saved_path.exists() and json.loads(saved_path.read_text(encoding='utf-8')) != records:
                raise ValueError('Record selection/reference changed; use a new --tag')
            write_json(saved_path, records)
            selected = accepted_records(records,args)
            if args.accepted_only:
                print('Full-accepted subset: %d/%d groups' % (len(selected),len(records)),flush=True)
            for record in selected:
                for variant in args.variants:
                    if args.action == 'plan':
                        print(shlex.join(command(record, variant, args)))
                    else:
                        execute(record, variant, args)
            if args.action == 'run':
                report(records, args)
        elif args.action == 'audit':
            audit(records, args, args.audit_source)
        else:
            report(records, args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, yaml.YAMLError, subprocess.CalledProcessError) as error:
        parser.exit(1, 'Soft projection experiment failed: %s\n' % error)
    return 0


if __name__ == '__main__':
    sys.exit(main())
