"""Run the full HTell/TSID defense with a new trusted-clean ratio.

Read existing attack checkpoints. The native clean_train sampler selects exactly
floor(N*ratio) images using the defense seed; old 5% indices are never passed in.
"""

import argparse
import ast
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

META = {'cifar10': (10,32,50000), 'cifar100': (100,32,50000), 'tiny': (200,64,100000)}


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def portable(value):
    path = Path(value).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def run_name(args):
    ratio = ('%.6f' % args.ratio).rstrip('0').rstrip('.').replace('.','p')
    return 'full_r%s_seed%d_%s' % (ratio,args.seed,args.tag)


def output_root(args):
    return ROOT / 'analysis/output/tsid_clean_ratio' / run_name(args)


def config_path(record,args):
    return output_root(args) / record['result_file'] / (run_name(args)+'.yaml')


def results_dir(record,args):
    return ROOT / 'record' / record['result_file'] / 'defense/tsid_v2' / run_name(args)


def default_config(args):
    tree = ast.parse((ROOT/'defense/htell_tsid_robust_target.py').read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id=='DEFAULTS')
    config = ast.literal_eval(node.value)
    config.update(yaml.safe_load(resolve(args.base_config).read_text(encoding='utf-8')) or {})
    return config


def saved_full_config(name,dataset,args):
    folders = ['full_seed%d'%args.seed,'default'] if args.reference_run=='auto' else [args.reference_run.format(seed=args.seed)]
    for folder in folders:
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',folder):
            raise ValueError('reference_run must be a single folder name')
        path = ROOT/'record'/name/'defense/tsid_v2'/folder/'tsid_v2_artifact.pt'
        if not path.exists():
            continue
        saved = torch_load(path).get('args',{})
        if (saved.get('dataset'),saved.get('model'),saved.get('random_seed')) != (dataset,args.model,args.seed):
            continue
        if (saved.get('result_file',name)!=name or not saved.get('selective_projection',True)
                or float(saved.get('alpha_min_recover_improvement',.03))>1):
            raise ValueError('Reference must be the full method, not a projection ablation: '+str(path))
        return saved, {'kind':'saved_full_arguments','path':portable(path),'sha256':sha256(path),
                       'reference_ratio':saved.get('ratio')}
    if args.reference_run!='auto':
        raise FileNotFoundError('Matching full reference missing for '+name)
    return {}, {'kind':'current_method_defaults_and_base_yaml','path':portable(resolve(args.base_config)),
                'sha256':sha256(resolve(args.base_config))}


def prepare(args):
    selection = json.loads(resolve(args.records).read_text(encoding='utf-8'))
    defaults = default_config(args)
    records, seen = [], set()
    for dataset in args.datasets:
        names = selection[dataset]
        if not isinstance(names,list) or not names:
            raise ValueError('Dataset record list must be nonempty: '+dataset)
        for name in names:
            if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',name) or name in seen:
                raise ValueError('Invalid/duplicate checkpoint folder: '+str(name))
            seen.add(name)
            classes,size,total = META[dataset]
            path = ROOT/'record'/name/'attack_result.pt'
            raw = torch_load(path)
            actual = raw.get('clean_data'),raw.get('model_name'),raw.get('num_classes'),tuple(raw.get('img_size',()))
            if actual != (dataset,args.model,classes,(size,size,3)):
                raise ValueError('Checkpoint metadata mismatch for %s: expected %s/%s/%d classes; found %r' %
                                 (name,dataset,args.model,classes,actual))
            del raw
            saved,source = saved_full_config(name,dataset,args)
            config = copy.deepcopy(defaults)
            config.update(saved)
            for key in ('yaml_name','yaml_path','exp_yaml_path','terminal_info','save_path','result_file'):
                config.pop(key,None)
            config.update(dataset=dataset,model=args.model,random_seed=args.seed,ratio=args.ratio,index=None,
                          checkpoint_load=None,checkpoint_save=None,log=None,device=args.device,
                          selective_projection=True)
            if args.batch_size is not None: config['batch_size']=args.batch_size
            if args.num_workers is not None: config['num_workers']=args.num_workers
            # Saved args include tuples. Compare exactly what the native YAML loader consumes.
            config = yaml.safe_load(yaml.safe_dump(config,sort_keys=False))
            record = {'result_file':name,'dataset':dataset,'model':args.model,'seed':args.seed,'ratio':args.ratio,
                      'attack_sha256':sha256(path),'expected_clean_train_count':int(total*args.ratio),
                      'clean_train_total':total,'sampling':'native_uniform_random_from_clean_train',
                      'parameter_source':source,
                      'target_information':'automatic' if int(config.get('target_label',-1))<0 else 'known_target'}
            destination = config_path(record,args)
            if destination.exists():
                if yaml.safe_load(destination.read_text(encoding='utf-8')) != config:
                    raise ValueError('Existing clean-ratio config differs; choose another --tag: '+str(destination))
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
            records.append(record)
            print('READY %s | %s | trusted %d/%d | %s' %
                  (name,dataset,record['expected_clean_train_count'],total,source['kind']),flush=True)
    manifest = output_root(args)/'records.json'
    previous = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else []
    by_name = {record['result_file']:record for record in previous}
    for record in records:
        old = by_name.get(record['result_file'])
        if old is not None and old!=record:
            raise ValueError('Checkpoint/reference arguments changed; choose another --tag')
        by_name[record['result_file']] = record
    write_json(manifest,list(by_name.values()))
    return records


def command(record,args):
    return [sys.executable,'defense/htell_tsid_robust_target.py','--result_file',record['result_file'],
            '--yaml_path',args.base_config,'--exp_yaml_path',portable(config_path(record,args))]


def checked_summary(record,args):
    directory = results_dir(record,args)
    if not (directory/'defense_result.pt').is_file():
        raise ValueError('Final defended checkpoint missing')
    data = json.loads((directory/'tsid_v2_summary.json').read_text(encoding='utf-8'))
    artifact = torch_load(directory/'tsid_v2_artifact.pt')
    saved = artifact['args']
    if (data.get('result_file')!=record['result_file'] or
        any(saved.get(k)!=v for k,v in {'dataset':record['dataset'],'model':args.model,
            'random_seed':args.seed,'ratio':args.ratio,'index':None,'selective_projection':True,
            'result_file':record['result_file'],'yaml_name':run_name(args)}.items())):
        raise ValueError('Saved defense metadata is not this full-method ratio experiment')
    indices = [int(v) for v in (directory/'log/index.txt').read_text().split()]
    if (len(indices)!=record['expected_clean_train_count'] or len(set(indices))!=len(indices)
            or any(not 0<=i<record['clean_train_total'] for i in indices)):
        raise ValueError('Actual trusted index count/uniqueness/range differs from requested ratio')
    for stage in ('baseline_metrics','final_metrics'):
        for key in ('acc','asr','ra'):
            value,other = float(data[stage][key]),float(artifact[stage][key])
            if not math.isfinite(value) or not math.isfinite(other) or not 0<=value<=1 or abs(value-other)>1e-12:
                raise ValueError('Invalid or inconsistent saved '+stage+'.'+key)
    return data,indices


def execute(record,args):
    directory = results_dir(record,args)
    protocol = dict(record,config_sha256=sha256(config_path(record,args)),
        defense_sha256=sha256(ROOT/'defense/htell_tsid_robust_target.py'))
    control = ROOT/'utils/defense_utils/projection_control.py'
    if control.exists(): protocol['control_sha256']=sha256(control)
    state = config_path(record,args).with_suffix('.protocol.json')
    previous = json.loads(state.read_text()) if state.exists() else None
    if directory.exists():
        if not previous or previous.get('protocol')!=protocol:
            raise ValueError('Existing output has a different/missing protocol; preserve it and use another --tag: '+str(directory))
        try:
            checked_summary(record,args)
        except Exception as error:
            if not args.restart_incomplete:
                raise FileExistsError('Incomplete ratio experiment; add --restart_incomplete to archive and restart this group: '+str(directory)) from error
            parent = (ROOT/'record'/record['result_file']/'defense/tsid_v2').resolve()
            archive_root = directory.parent/'_interrupted_runs'
            if directory.is_symlink() or directory.resolve().parent!=parent or archive_root.is_symlink() or archive_root.resolve().parent!=parent:
                raise ValueError('Unexpected experiment/archive path')
            archive_root.mkdir(exist_ok=True)
            archived = archive_root/(directory.name+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
            if archived.exists() or archived.resolve().parent!=archive_root.resolve(): raise ValueError('Invalid archive destination')
            directory.rename(archived)
            write_json(archived/'_runner_restart_context.json',{'previous_state':previous,'reason':str(error)})
            print('ARCHIVE incomplete:',archived,flush=True)
        else:
            write_json(state,{'status':'complete','protocol':protocol})
            print('REUSE complete:',directory,flush=True)
            return
    write_json(state,{'status':'started','protocol':protocol})
    value = command(record,args)
    print('RUN '+shlex.join(value),flush=True)
    subprocess.run(value,cwd=str(ROOT),check=True)
    checked_summary(record,args)
    write_json(state,{'status':'complete','protocol':protocol})


def report(args):
    records = json.loads((output_root(args)/'records.json').read_text(encoding='utf-8'))
    rows,missing = [],[]
    for record in records:
        if record['dataset'] not in args.datasets: continue
        directory = results_dir(record,args)
        if not (directory/'tsid_v2_summary.json').exists():
            missing.append(str(directory)); continue
        data,indices = checked_summary(record,args)
        row = {'dataset':record['dataset'],'result_file':record['result_file'],'ratio':args.ratio,
               'trusted_count':len(indices),'target_label':data['target_label'],
               'target_information':record['target_information'],
               'projection_accepted':data['projection_validation']['accepted'],
               'selected_directions':data['selected_shared_rank'],'summary':portable(directory/'tsid_v2_summary.json')}
        for stage in ('baseline','final'):
            for key in ('acc','asr','ra'): row[stage+'_'+key+'_pct']=100*float(data[stage+'_metrics'][key])
        rows.append(row)
    suffix = '' if set(args.datasets)==set(META) else '_'+ '_'.join(args.datasets)
    path=output_root(args)/('results'+suffix+'.json')
    write_json(path,{'ratio':args.ratio,'seed':args.seed,'rows':rows,'missing':missing})
    if rows:
        with path.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print('%s | %s | clean=%d | ACC %.2f%% ASR %.2f%% RA %.2f%%' %
              (row['dataset'],row['result_file'],row['trusted_count'],row['final_acc_pct'],row['final_asr_pct'],row['final_ra_pct']))
    print('Saved:',path,'Completed:',len(rows),'Missing:',len(missing))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','plan','run','report'))
    parser.add_argument('--records',default='config/defense/tsid_clean_ratio/records.json')
    parser.add_argument('--datasets',nargs='+',choices=tuple(META),default=list(META))
    parser.add_argument('--model',default='preactresnet18')
    parser.add_argument('--ratio',type=float,default=.01)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--base_config',default='config/defense/tsid/config.yaml')
    parser.add_argument('--reference_run',default='auto')
    parser.add_argument('--batch_size',type=int)
    parser.add_argument('--num_workers',type=int)
    parser.add_argument('--tag',default='clean_ratio_v1')
    parser.add_argument('--restart_incomplete',action='store_true')
    args=parser.parse_args(argv)
    if (not 0<args.ratio<=1 or args.seed<0 or not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag)
        or args.batch_size is not None and args.batch_size<1 or args.num_workers is not None and args.num_workers<0):
        parser.error('Invalid ratio/seed/tag/batch size/worker count')
    os.chdir(str(ROOT))
    try:
        if args.action=='report': report(args); return 0
        records=prepare(args)
        if args.action=='plan':
            for record in records: print(shlex.join(command(record,args)))
        elif args.action=='run':
            for record in records: execute(record,args)
            report(args)
    except (OSError,ValueError,KeyError,RuntimeError,ImportError,yaml.YAMLError,subprocess.CalledProcessError) as error:
        parser.exit(1,'Clean-ratio experiment failed: %s\n'%error)
    return 0


if __name__=='__main__':
    sys.exit(main())
