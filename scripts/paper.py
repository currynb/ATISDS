"""Plan, train, run and report the ATISDS paper experiments from a fresh checkout."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
import shlex
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAIN = ('adaptive_blend','adaptive_patch','badnet','blended','bpp','lf','ssba','wanet')
ALL = MAIN + ('inputaware','refool','blind')
DATASETS = ('cifar10','cifar100','tiny')
MODELS = ('preactresnet18','vgg16','mobilenet_v3_large','resnet34','resnet18')
TRAIN_SIZE = {'cifar10':50000,'cifar100':50000,'tiny':100000,'gtsrb':39209}
SUITES = ('main','localization','ablation','architectures','clean-ratio','poison-rate','stability','budget1')
OVERRIDES = {'full': {}, 'no_individual': {'probe_mode':'universal','low_frequency_probe_mode':'auto'},
             'no_universal': {'probe_mode':'individual','low_frequency_probe_mode':'off'},
             'no_reference': {'target_semantic_rank':0},
             'no_reentry': {'feature_reentry_weight':0.,'classifier_reentry_weight':0.,'hard_reproject':False},
             'no_direction': {'selective_projection':False,'feature_reentry_weight':0.,'classifier_reentry_weight':0.,'hard_reproject':False}}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def attack_tag(pratio, prefix='paper'):
    return '%s_p%03d' % (prefix, round(1000 * pratio))


def record_name(dataset, attack, model, pratio=.1, prefix='paper'):
    return '%s_%s_%s_seed0_%s' % (attack,dataset,model,attack_tag(pratio,prefix))


def cases(args):
    suite = args.suite
    datasets = list(DATASETS) if suite not in ('localization','ablation','architectures','clean-ratio','poison-rate','budget1') else \
               ['cifar10','cifar100','tiny','gtsrb'] if suite=='localization' else \
               ['cifar10','cifar100'] if suite=='budget1' else ['cifar10']
    attacks = list(ALL if suite=='localization' else ('badnet','lf','ssba','wanet') if suite=='ablation' else
                   ('badnet','blended','wanet','bpp','ssba') if suite in ('architectures','poison-rate') else
                   ('adaptive_patch','badnet','blended','ssba','wanet') if suite=='stability' else MAIN)
    models = list(MODELS) if suite=='architectures' else ['preactresnet18']
    ratios = [.01,.02,.03,.04,.05] if suite=='clean-ratio' else [.01] if suite=='budget1' else [.05]
    poison = [.01,.05,.1,.15,.2] if suite=='poison-rate' else [.1]
    seeds = [0,1,2] if suite=='stability' else [0]
    variants = list(OVERRIDES) if suite=='ablation' else ['full']
    if args.datasets:
        if set(args.datasets)-set(datasets): raise ValueError('Dataset outside this paper suite')
        datasets = args.datasets
    if args.attacks:
        if set(args.attacks)-set(attacks): raise ValueError('Attack outside this paper suite')
        attacks = args.attacks
    if args.models:
        if set(args.models)-set(models): raise ValueError('Architecture outside this paper suite')
        models = args.models
    rows=[]
    for dataset in datasets:
        for attack in attacks:
            for model in models:
                for pratio in poison:
                    for ratio in ratios:
                        for seed in seeds:
                            for variant in variants:
                                name=record_name(dataset,attack,model,pratio,args.attack_tag)
                                run='%s_%s_seed%d'%(args.tag,variant,seed) if suite in ('main','ablation') else '%s_%s_r%s_seed%d'%(args.tag,suite.replace('-','_'),('%g'%ratio).replace('.','p'),seed)
                                rows.append(dict(dataset=dataset,attack=attack,model=model,pratio=pratio,ratio=ratio,seed=seed,variant=variant,result_file=name,run_name=run))
    return rows


def index_file(case, output):
    name='%s_r%s_seed%d.txt'%(case['dataset'],('%g'%case['ratio']).replace('.','p'),case['seed'])
    path=output/'indices'/name
    values=random.Random(case['seed']).sample(range(TRAIN_SIZE[case['dataset']]),int(TRAIN_SIZE[case['dataset']]*case['ratio']))
    text=''.join('%d\n'%i for i in values)
    if path.exists() and path.read_text()!=text: raise ValueError('Trusted indices changed; use a new --tag')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists(): path.write_text(text,encoding='utf-8')
    return path


def prepare(args):
    rows=cases(args)
    output=ROOT/'analysis/output/paper'/args.tag/args.suite
    base=yaml.safe_load((ROOT/'config/defense/tsid/config.yaml').read_text())
    record_map=defaultdict(list)
    for case in rows:
        config=dict(base, dataset=case['dataset'], model=case['model'], dataset_path='./data',
                    random_seed=case['seed'], ratio=case['ratio'], device=args.device,
                    index=str(index_file(case,output).relative_to(ROOT)),target_label=-1,
                    num_workers=args.num_workers)
        config.update(OVERRIDES[case['variant']])
        path=output/'configs'/case['result_file']/(case['run_name']+'.yaml')
        if path.exists() and yaml.safe_load(path.read_text())!=config:
            raise ValueError('Existing configuration differs; use a new --tag')
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists(): path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        case['config']=str(path.relative_to(ROOT))
        if case['result_file'] not in record_map[case['dataset']]: record_map[case['dataset']].append(case['result_file'])
    dump(output/'records.json',dict(record_map))
    dump(output/'plan.json',{'suite':args.suite,'cases':rows,'checkpoint_seed':0,
                           'data_and_weights_in_repository':False,'source_core_sha256':hashlib.sha256((ROOT/'defense/htell_tsid_robust_target.py').read_bytes()).hexdigest()})
    return rows,output


def train_commands(rows,args):
    groups=defaultdict(list)
    for c in rows:
        key=c['dataset'],c['model'],c['pratio']
        if c['attack'] not in groups[key]: groups[key].append(c['attack'])
    commands=[]
    for (dataset,model,pratio),attacks in groups.items():
        value=[sys.executable,'analysis/retrain_backdoor44.py','run','--datasets',dataset,'--attacks',*attacks,
               '--model',model,'--seed','0','--pratio',str(pratio),'--tag',attack_tag(pratio,args.attack_tag),
               '--device',args.device,'--num_workers',str(args.num_workers),'--ssba_epochs',str(args.ssba_epochs)]
        if args.prepare_resources:value.append('--prepare_resources')
        if args.train_epochs is not None:value+=['--epochs',str(args.train_epochs)]
        commands.append(value)
    return commands


def run_at_isds(rows,args):
    from utils.defense_utils.comparison_io import torch_load
    for c in rows:
        checkpoint=ROOT/'record'/c['result_file']/'attack_result.pt'
        raw=torch_load(checkpoint)
        if (raw['clean_data'],raw['model_name'])!=(c['dataset'],c['model']):raise ValueError('Attack metadata differs from planned dataset/model')
        del raw
        destination=ROOT/'record'/c['result_file']/'defense/tsid_v2'/c['run_name']
        if (destination/'defense_result.pt').is_file() and (destination/'tsid_v2_summary.json').is_file():
            artifact=torch_load(destination/'tsid_v2_artifact.pt')
            requested=yaml.safe_load((ROOT/c['config']).read_text())
            if any(artifact['args'].get(k)!=v for k,v in requested.items() if k not in ('index','dataset_path')):
                raise ValueError('Saved defense parameters differ from plan')
            if (destination/'log/index.txt').read_text().split()!=(ROOT/requested['index']).read_text().split():
                raise ValueError('Saved trusted indices differ')
            print('REUSE '+str(destination),flush=True)
            continue
        if destination.exists():raise ValueError('Preserving incomplete existing output; select a new --tag and run name, or archive your interrupted run: '+str(destination))
        subprocess.run([sys.executable,'defense/atisds.py','--result_file',c['result_file'],
                        '--yaml_path','config/defense/tsid/config.yaml','--exp_yaml_path',c['config']],cwd=ROOT,check=True)


def collect(rows,output):
    result=[]
    for c in rows:
        p=ROOT/'record'/c['result_file']/'defense/tsid_v2'/c['run_name']/'tsid_v2_summary.json'
        row=dict(c,status='missing')
        if p.is_file():
            info=json.loads(p.read_text())
            row.update(status='complete',**{k.upper()+'_pct':100*float(info['final_metrics'][k]) for k in ('acc','asr','ra')})
        result.append(row)
    dump(output/'results.json',result)
    with (output/'results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys([k for r in result for k in r]+['ACC_pct','ASR_pct','RA_pct'])))
        writer.writeheader();writer.writerows(result)
    print('COMPLETE %d/%d | %s'%(sum(r['status']=='complete' for r in result),len(result),output/'results.csv'))
    if result and all(r.get('seed') in (0,1,2) for r in result) and len({r['seed'] for r in result})>1:
        summary=stability_summary(result)
        dump(output/'stability_mean_std.json',summary)
        with (output/'stability_mean_std.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in summary for k in r)))
            writer.writeheader();writer.writerows(summary)


def stability_summary(rows):
    """Require all three distinct seeds; never fill missing runs or use ddof=0."""
    grouped=defaultdict(list)
    for row in rows:grouped[(row['dataset'],row['attack'],row['model'])].append(row)
    result=[]
    for (dataset,attack,model),group in grouped.items():
        complete=len(group)==3 and {r['seed'] for r in group}=={0,1,2} and all(r['status']=='complete' for r in group)
        row=dict(dataset=dataset,attack=attack,model=model,seeds='0,1,2',status='complete' if complete else 'incomplete',std_ddof=1)
        for key in ('ACC_pct','ASR_pct','RA_pct'):
            values=[r[key] for r in group] if complete else []
            row[key+'_mean']=statistics.mean(values) if values else None
            row[key+'_std']=statistics.stdev(values) if values else None
        result.append(row)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','train','run','report'))
    parser.add_argument('--suite',choices=SUITES,default='main')
    parser.add_argument('--datasets',nargs='+',choices=(*DATASETS,'gtsrb'))
    parser.add_argument('--attacks',nargs='+',choices=ALL)
    parser.add_argument('--models',nargs='+',choices=MODELS)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--tag',default='paper_v1')
    parser.add_argument('--attack_tag',default='paper',help='Separate smoke and formal attack checkpoints')
    parser.add_argument('--num_workers',type=int,default=4)
    parser.add_argument('--prepare_resources',action='store_true')
    parser.add_argument('--ssba_epochs',type=int,default=20)
    parser.add_argument('--train_epochs',type=int,help='Smoke checks only; changes attack training protocol')
    args=parser.parse_args(argv)
    if not all(v.replace('_','').replace('-','').isalnum() for v in (args.tag,args.attack_tag)):parser.error('Use simple tags')
    if args.num_workers<0:parser.error('num_workers must be nonnegative')
    try:
        rows,output=prepare(args)
        commands=train_commands(rows,args)
        if args.action=='plan':
            print('%s: %d defense/localization cases; %d training groups. No model trained.'%(args.suite,len(rows),len(commands)))
            for command in commands: print(shlex.join(command))
        elif args.action=='train':
            for command in commands:subprocess.run(command,cwd=ROOT,check=True)
        elif args.action=='run':
            if args.suite=='localization':raise ValueError('Use the target-only commands in docs/REPRODUCING.md; plan.json and records.json are ready')
            run_at_isds(rows,args);collect(rows,output)
        else:collect(rows,output)
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.CalledProcessError) as exc:
        parser.exit(1,str(exc)+'\n')


if __name__=='__main__':main()
