"""Finish ULRL localization for 4 datasets x 11 attacks; reuse existing defenses."""
import argparse
from collections import defaultdict
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import ulrl_localization_report as saved_report
from utils.defense_utils import ulrl_target_only as adapter

CFG_KEYS = ('unlearning_epochs', 'unlearning_lr', 'clean_threshold', 'lr_scheduler',
            'steplr_gamma', 'steplr_milestones', 'client_optimizer', 'sgd_momentum', 'wd')
RUNTIME_KEYS = ('batch_size', 'amp')


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def run_name(args):
    ratio = ('%.6f' % args.ratio).rstrip('0').rstrip('.').replace('.', 'p')
    return 'seed%d_r%s_%s' % (args.seed, ratio, args.tag)


def campaign(args):
    return ROOT / 'analysis/output/ulrl_target_44' / run_name(args)


def prediction_dir(record, args):
    return ROOT / 'record' / record['result_file'] / 'detection/ulrl' / run_name(args)


def frozen_json(path, value):
    if path.is_file():
        if saved_report.json_read(path) != value:
            raise ValueError('Existing ULRL localization protocol differs; use a new --tag: ' + str(path))
    else:
        saved_report.write_json(path, value)


def source_hashes(dataset):
    names = ['analysis/ulrl_target_44.py', 'analysis/ulrl_localization_report.py',
             'utils/defense_utils/ulrl_target_only.py', 'utils/defense_utils/ulrl/trainers.py',
             'utils/trainer_cls.py', 'defense/ulrl.py',
             'utils/aggregate_block/train_settings_generate.py',
             'utils/aggregate_block/model_trainer_generate.py',
             'utils/aggregate_block/dataset_and_transform_generate.py']
    names += ['dataset/GTSRB.py'] if dataset == 'gtsrb' else ['dataset/Tiny.py'] if dataset == 'tiny' else []
    return {name: saved_report.sha256(ROOT / name) for name in names}


def configuration(dataset, args):
    import yaml
    name = 'config/analysis/ulrl_target_gtsrb.yaml' if dataset == 'gtsrb' else 'config/defense/ulrl/%s.yaml' % dataset
    source = yaml.safe_load((ROOT / name).read_text(encoding='utf-8'))
    config = {key: source[key] for key in CFG_KEYS}
    config.update(batch_size=args.batch_size, amp=args.amp, num_workers=args.num_workers)
    if args.unlearning_epochs is not None:
        config['unlearning_epochs'] = args.unlearning_epochs
    return config


def gpu_environment(device):
    env = os.environ.copy()
    if device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        return env, 'cpu'
    match = re.fullmatch(r'cuda:(\d+)', device)
    if not match:
        raise ValueError('Use cpu or cuda:N')
    index = int(match.group(1))
    if 'CUDA_VISIBLE_DEVICES' in env:
        visible = [v.strip() for v in env['CUDA_VISIBLE_DEVICES'].split(',') if v.strip()]
        if index >= len(visible) or visible[index] == '-1':
            raise ValueError('Selected GPU is outside CUDA_VISIBLE_DEVICES')
        selected = visible[index]
    else:
        selected = str(index)
    env['CUDA_VISIBLE_DEVICES'] = selected
    return env, 'cuda:0'


def reusable_prediction(record, args, cfg, attack_sha):
    if args.no_reuse_existing:
        return None
    directory = ROOT / 'record' / record['result_file'] / 'defense/ulrl' / args.existing_run
    try:
        indices, saved, source = saved_report.read_prediction(directory, adapter.META[record['dataset']][0])
    except FileNotFoundError:
        return None
    expected = {'dataset': record['dataset'], 'result_file': record['result_file'],
                'random_seed': args.seed, 'attack_sha256': attack_sha}
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError('Existing ULRL %s differs for %s; select matching --existing_run or --no_reuse_existing with a new --tag' % (key, record['result_file']))
    if saved.get('trusted_count', int(adapter.META[record['dataset']][2] * args.ratio)) != int(adapter.META[record['dataset']][2] * args.ratio):
        raise ValueError('Existing ULRL trusted ratio differs')
    config_path = directory / 'config.json'
    old_cfg = saved_report.json_read(config_path) if config_path.is_file() else None
    if old_cfg:
        for key in CFG_KEYS + RUNTIME_KEYS:
            if old_cfg.get(key) != cfg[key]:
                raise ValueError('Existing ULRL configuration %s differs for %s' % (key, record['result_file']))
        if not abs(float(old_cfg.get('ratio', args.ratio)) - args.ratio) < 1e-12:
            raise ValueError('Existing ULRL clean ratio differs')
    subset = directory / 'index.txt'
    if not subset.is_file():
        raise ValueError('Existing ULRL trusted index.txt is missing: ' + str(subset))
    values = read_indices(subset, adapter.META[record['dataset']][2], args.ratio)
    if saved.get('trusted_index_sha256') and saved['trusted_index_sha256'] != saved_report.sha256(subset):
        raise ValueError('Existing ULRL trusted index changed')
    if args.trusted_index_manifest:
        requested = select_indices(record, args)
        if set(requested[0]) != set(values):
            raise ValueError('Existing ULRL samples differ from requested trusted_index_manifest')
    return {'neuron_indices': indices, 'source_kind': 'reused_existing_ulrl',
            'source_path': str(source), 'source_sha256': saved_report.sha256(source),
            'original_config_verified': bool(old_cfg),
            'original_config_sha256': saved_report.sha256(config_path) if old_cfg else None,
            'trusted_index_path': str(subset), 'trusted_index_sha256': saved_report.sha256(subset),
            'trusted_count': len(values), 'unlearning_epochs_completed': saved.get('unlearning_epochs_completed'),
            'defense_run': args.existing_run}


def read_indices(path, total, ratio):
    values = [int(v) for line in Path(path).read_text(encoding='utf-8-sig').splitlines()
              for v in line.split('#', 1)[0].split()]
    if len(values) != int(total * ratio) or len(set(values)) != len(values) or any(not 0 <= v < total for v in values):
        raise ValueError('Invalid trusted indices/count for requested clean ratio: ' + str(path))
    return values


def select_indices(record, args):
    total = adapter.META[record['dataset']][2]
    if args.trusted_index_manifest:
        mapping = saved_report.json_read(resolve(args.trusted_index_manifest))
        supplied = mapping.get(record['result_file'], mapping.get(record['dataset']))
        if not isinstance(supplied, str) or not supplied.strip():
            raise ValueError('trusted_index_manifest lacks a non-empty index path for ' + record['result_file'])
        path = resolve(supplied)
        return read_indices(path, total, args.ratio), {'kind': 'explicit_manifest', 'path': str(path), 'sha256': saved_report.sha256(path)}
    return random.Random(args.seed).sample(range(total), int(total * args.ratio)), {'kind': 'random_sample', 'seed': args.seed}


def make_job(record, args):
    attack_path = ROOT / 'record' / record['result_file'] / 'attack_result.pt'
    attack_sha = saved_report.sha256(attack_path)
    cfg = configuration(record['dataset'], args)
    reused = reusable_prediction(record, args, cfg, attack_sha)
    env, device = gpu_environment(args.device)
    job = {'record': record, 'run_name': run_name(args), 'attack_path': str(attack_path),
           'attack_sha256': attack_sha, 'random_seed': args.seed, 'ratio': args.ratio,
           'cfg': cfg, 'data_root': str(resolve(args.data_root)),
           'device': device, 'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES'],
           'source_hashes': source_hashes(record['dataset']),
           'output_dir': str(prediction_dir(record, args)), 'reused': reused}
    if reused is None:
        indices, source = select_indices(record, args)
        index_path = campaign(args) / 'indices' / (record['result_file'] + '.txt')
        content = ''.join('%d\n' % v for v in indices)
        if index_path.is_file() and index_path.read_text(encoding='utf-8') != content:
            raise ValueError('Frozen trusted indices differ; use a new --tag')
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if not index_path.exists():
            index_path.write_text(content, encoding='utf-8')
        job.update(trusted_index_path=str(index_path), trusted_index_sha256=saved_report.sha256(index_path),
                   trusted_count=len(indices), index_source=source)
    path = campaign(args) / 'jobs' / (record['result_file'] + '.json')
    frozen_json(path, job)
    return job, path, env


def validate_inputs(job):
    if saved_report.sha256(job['attack_path']) != job['attack_sha256']:
        raise ValueError('Original attack checkpoint changed')
    for relative, digest in job['source_hashes'].items():
        if saved_report.sha256(ROOT / relative) != digest:
            raise ValueError('Frozen source changed; use a new --tag: ' + relative)
    reused = job.get('reused')
    if reused:
        if saved_report.sha256(reused['source_path']) != reused['source_sha256']:
            raise ValueError('Existing ULRL prediction source changed')
        if reused.get('original_config_sha256'):
            config = Path(reused['source_path']).parent / 'config.json'
            if saved_report.sha256(config) != reused['original_config_sha256']:
                raise ValueError('Existing ULRL configuration changed')
    item = reused or job
    if saved_report.sha256(item['trusted_index_path']) != item['trusted_index_sha256']:
        raise ValueError('Frozen trusted indices changed')


def complete(job, path):
    prediction_path = Path(job['output_dir']) / 'prediction.json'
    if not prediction_path.is_file():
        return False
    prediction = saved_report.json_read(prediction_path)
    if prediction.get('status') != 'complete' or prediction.get('job_sha256') != saved_report.sha256(path):
        raise ValueError('Saved localization belongs to another/incomplete protocol; use a new --tag')
    expected = {'attack_sha256': job['attack_sha256'], 'dataset': job['record']['dataset'],
                'result_file': job['record']['result_file'], 'random_seed': job['random_seed'],
                'true_attack_target_used': False}
    if any(prediction.get(key) != value for key, value in expected.items()):
        raise ValueError('Saved prediction identity differs from its frozen job')
    saved_report.candidates(prediction['neuron_indices'], adapter.META[job['record']['dataset']][0])
    if job['reused'] and prediction['neuron_indices'] != job['reused']['neuron_indices']:
        raise ValueError('Saved reused candidate set differs from its source')
    return True


def publish(job, path, result):
    validate_inputs(job)
    value = dict(result, method='ULRL', status='complete', dataset=job['record']['dataset'],
                 result_file=job['record']['result_file'], random_seed=job['random_seed'],
                 ratio=job['ratio'], attack_sha256=job['attack_sha256'], job_sha256=saved_report.sha256(path),
                 true_attack_target_used=False)
    saved_report.write_json(Path(job['output_dir']) / 'prediction.json', value)


def execute(job, path, env, args):
    validate_inputs(job)
    if complete(job, path):
        print('REUSE localization: ' + job['record']['result_file'], flush=True)
        return
    directory = Path(job['output_dir'])
    if directory.exists():
        protocol = directory / 'protocol.json'
        if not protocol.is_file() or saved_report.json_read(protocol) != job:
            raise ValueError('Preserving unknown existing output: ' + str(directory))
        if not args.restart_incomplete:
            raise ValueError('Preserving interrupted localization; add --restart_incomplete to archive and restart: ' + str(directory))
        parent = (ROOT / 'record' / job['record']['result_file'] / 'detection/ulrl').resolve()
        absolute = directory.resolve()
        archived = directory.with_name(directory.name + '_interrupted_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]).resolve()
        if absolute.parent != parent or archived.parent != parent:
            raise ValueError('Interrupted output must stay inside its declared detection directory')
        shutil.move(str(absolute), str(archived))
    directory.mkdir(parents=True)
    frozen_json(directory / 'protocol.json', job)
    if job['reused']:
        publish(job, path, job['reused'])
        print('REUSE existing ULRL candidates: ' + job['record']['result_file'], flush=True)
    else:
        print('GPU LOCALIZE ' + job['record']['result_file'] + ' | ' + args.device, flush=True)
        subprocess.run([sys.executable, str(ROOT / 'analysis/ulrl_target_44.py'), 'worker', '--job', str(path)],
                       cwd=str(ROOT), env=env, check=True)
        if not complete(job, path):
            raise ValueError('Worker did not publish a completed localization')


def worker(path):
    import torch
    from utils.aggregate_block.fix_random import fix_random
    job = saved_report.json_read(path)
    validate_inputs(job)
    if job['reused']:
        raise ValueError('Reuse jobs do not run an optimizer worker')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != job['cuda_visible_devices']:
        raise ValueError('Use the suite launcher for GPU isolation')
    if job['device'].startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('Selected CUDA GPU unavailable; no CPU fallback')
    output = Path(job['output_dir'])
    if saved_report.json_read(output / 'protocol.json') != job:
        raise ValueError('Worker output protocol differs')
    logging.basicConfig(level=logging.INFO)
    handler = logging.FileHandler(str(output / 'worker.log'), encoding='utf-8')
    logging.getLogger().addHandler(handler)
    try:
        fit_worker(job, path)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def fit_worker(job, path):
    import torch
    from utils.aggregate_block.fix_random import fix_random
    output = Path(job['output_dir'])
    fix_random(job['random_seed'])
    raw = saved_report.torch_load(job['attack_path'])
    dataset = job['record']['dataset']
    classes, size, _ = adapter.META[dataset]
    if raw.get('clean_data') != dataset or raw.get('num_classes') != classes or tuple(raw.get('img_size', ())) != (size, size, 3):
        raise ValueError('Attack metadata differs from selected dataset/classes/size')
    model_name = raw['model_name']
    model = adapter.strict_model(raw)
    del raw  # Neither bd_test nor bd_train is read during target identification.
    train, transform = adapter.clean_training_data(dataset, job['data_root'])
    indices = read_indices(job['trusted_index_path'], len(train), job['ratio'])
    loader = torch.utils.data.DataLoader(adapter.TrustedImages(train, indices, transform),
                                         batch_size=job['cfg']['batch_size'], shuffle=True,
                                         num_workers=job['cfg']['num_workers'], drop_last=False,
                                         pin_memory=job['device'].startswith('cuda'))
    result = adapter.localize(model, loader, job['cfg'], job['device'], output)
    result.update(source_kind='fresh_target_only', model_name=model_name,
                  trusted_count=len(indices), trusted_index_path=job['trusted_index_path'],
                  trusted_index_sha256=job['trusted_index_sha256'])
    publish(job, path, result)
    print('SAVED ULRL target candidates: %s %s' % (job['record']['result_file'], result['neuron_indices']), flush=True)


def report(records, args):
    rows = []
    for record in records:
        row = dict(record, run_name=run_name(args), status='unavailable', error='')
        try:
            path = campaign(args) / 'jobs' / (record['result_file'] + '.json')
            job = saved_report.json_read(path)
            if job['record'] != record or job['run_name'] != run_name(args):
                raise ValueError('Saved job scope differs')
            validate_inputs(job)
            if not complete(job, path):
                raise FileNotFoundError('Target identification has not completed')
            prediction_path = Path(job['output_dir']) / 'prediction.json'
            prediction = saved_report.json_read(prediction_path)
            indices = prediction['neuron_indices']
            # Ground truth is read here only, after the prediction has been fixed.
            raw = saved_report.torch_load(job['attack_path'])
            if raw.get('clean_data') != record['dataset'] or raw.get('num_classes') != adapter.META[record['dataset']][0]:
                raise ValueError('Original attack metadata differs')
            target = saved_report.infer_target_from_state(raw)
            del raw
            row.update(candidate_indices=indices, candidate_count=len(indices),
                       predicted_target=indices[0] if len(indices) == 1 else None,
                       true_target=target, unique_target_provided=len(indices) == 1,
                       single_target_correct=len(indices) == 1 and indices[0] == target,
                       candidate_set_hit=target in indices, checkpoint_binding_verified=True,
                       source_kind=prediction['source_kind'], prediction_source=str(prediction_path),
                       prediction_source_sha256=saved_report.sha256(prediction_path),
                       attack_sha256=job['attack_sha256'], random_seed=job['random_seed'],
                       trusted_count=prediction['trusted_count'], status='available')
        except Exception as exc:
            row['error'] = str(exc)
        rows.append(row)
    by_dataset, by_attack = defaultdict(list), defaultdict(list)
    for row in rows:
        by_dataset[row['dataset']].append(row)
        by_attack[row['attack']].append(row)
    ds = [saved_report.aggregate(group, dataset=name) for name, group in by_dataset.items()]
    attacks = [saved_report.aggregate(group, attack=name) for name, group in by_attack.items()]
    overall = saved_report.aggregate(rows)
    output = campaign(args)
    saved_report.csv_write(output / 'localization_results.csv', rows, saved_report.ROW_FIELDS + ['source_kind'])
    saved_report.csv_write(output / 'localization_accuracy_by_dataset.csv', ds, saved_report.GROUP_FIELDS)
    saved_report.csv_write(output / 'localization_accuracy_by_attack.csv', attacks, saved_report.GROUP_FIELDS)
    saved_report.write_json(output / 'localization_accuracy_overall.json', overall)
    saved_report.write_json(output / 'missing_or_invalid.json', [r for r in rows if r['status'] != 'available'])
    saved_report.write_json(output / 'report_scope.json', {'record_list': str(resolve(args.record_list)), 'records': records,
        'existing_defense_run': args.existing_run, 'default_scope': '4 datasets x 11 attacks',
        'true_targets_used_only_in_report': True, 'relearning_for_missing_records': False,
        'single_target_rule': 'Exactly one native candidate equals truth; zero/two count as not uniquely localized.',
        'candidate_set_rule': 'Truth occurs in the native candidate set, maximum two; not top-1.'})
    for group in ds + [dict(overall, dataset='ALL')]:
        print('%s | available=%d/%d | single correct=%d | set hits=%d | single accuracy=%s | set hit rate=%s' %
              (group['dataset'], group['available'], group['expected'], group['single_target_correct'],
               group['candidate_set_hits'], group['single_target_accuracy_pct'], group['candidate_set_hit_rate_pct']))
    print('Saved: ' + str(output))
    return overall


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'run', 'report', 'worker'))
    parser.add_argument('--job')
    parser.add_argument('--record_list', default=saved_report.FULL_LIST)
    parser.add_argument('--datasets', nargs='+', choices=tuple(adapter.META))
    parser.add_argument('--result_files', nargs='+')
    parser.add_argument('--existing_run', default='preactresnet18_r0p05_seed0_bench_v1')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ratio', type=float, default=.05)
    parser.add_argument('--tag', default='target44_v1')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--unlearning_epochs', type=int)
    parser.add_argument('--data_root', default='./data')
    parser.add_argument('--trusted_index_manifest')
    parser.add_argument('--no_reuse_existing', action='store_true')
    parser.add_argument('--restart_incomplete', action='store_true')
    args = parser.parse_args(argv)
    if not 0 < args.ratio <= 1 or args.seed < 0 or args.batch_size < 1 or args.num_workers < 0:
        parser.error('Invalid seed, ratio or loader count')
    if args.unlearning_epochs is not None and args.unlearning_epochs < 1:
        parser.error('unlearning_epochs must be positive')
    if not saved_report.NAMES.fullmatch(args.existing_run) or not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag):
        parser.error('Run/tag must be safe single directory names')
    try:
        if args.action == 'worker':
            if not args.job:
                raise ValueError('--job is required for a worker')
            worker(resolve(args.job))
            return 0
        records = saved_report.read_records(resolve(args.record_list), args.datasets, args.result_files)
        if args.action == 'plan':
            saved_report.write_json(campaign(args) / 'plan.json', {'records': records, 'count': len(records),
                'existing_run': args.existing_run, 'missing_records_action': 'ULRL unlearning + MAD only',
                'device': args.device, 'ratio': args.ratio})
            print('ULRL target scope: %d models | no optimization started' % len(records))
            return 0
        failures = []
        if args.action == 'run':
            for record in records:
                try:
                    job, path, env = make_job(record, args)
                    execute(job, path, env, args)
                except Exception as exc:
                    failures.append(dict(record, error=str(exc)))
                    print('FAILED %s | %s' % (record['result_file'], exc), file=sys.stderr, flush=True)
            saved_report.write_json(campaign(args) / 'launch_failures.json', failures)
        overall = report(records, args)
        return 0 if overall['complete'] and not failures else 1
    except Exception as exc:
        print('ULRL 44-target suite failed: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
