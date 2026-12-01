"""Locate matching Full runs without changing prepared TACC job protocols.

Only the two explicitly declared records get a fallback. The first eligible
declared directory is used; ACC/ASR/RA/TACC are never consulted. Existing source
choices are pinned. Original evaluator/control scripts remain unchanged.
"""

import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import tacc_preservation as base
from utils.defense_utils.comparison_io import sha256,torch_load,write_json


def check_reference(directory,dataset,record,seed,ratio,attack,load=torch_load):
    required={'artifact':'tsid_v2_artifact.pt','checkpoint':'defense_result.pt','index':'log/index.txt'}
    for filename in required.values():
        if not (directory/filename).is_file(): raise ValueError('Missing '+str(directory/filename))
    artifact=load(directory/required['artifact'])
    saved=artifact['args']
    if artifact.get('method')!='TSID-v3': raise ValueError('Full artifact method differs')
    if (saved.get('dataset'),saved.get('result_file'),saved.get('model'))!=(dataset,record,attack['model_name']):
        raise ValueError('Full dataset/record/model differs')
    if int(saved.get('random_seed',-1))!=seed: raise ValueError('Full defense seed differs')
    value=float(saved['ratio'])
    if not math.isfinite(value) or abs(value-ratio)>1e-12: raise ValueError('Full clean ratio differs: '+str(value))
    if not saved.get('selective_projection',True) or int(saved.get('target_label',-1))>=0:
        raise ValueError('Not a complete automatically localized Full method')
    if artifact.get('projection_application',{}).get('enabled_by_config') is False:
        raise ValueError('This run disables initial soft projection')
    if float(saved.get('alpha_min_recover_improvement',.03))>1:
        raise ValueError('This run disables the ordinary Full acceptance policy')
    checkpoint=load(directory/required['checkpoint'])
    if (checkpoint.get('model_name'),checkpoint.get('num_classes'))!=(attack['model_name'],attack['num_classes']):
        raise ValueError('Full weights architecture/classes differ from attack')
    if not isinstance(checkpoint.get('model'),dict) or not checkpoint['model']:
        raise ValueError('Full classifier weights are empty')
    total={'cifar10':50000,'cifar100':50000,'tiny':100000}[dataset]
    indices=[int(x) for x in (directory/required['index']).read_text(encoding='utf-8-sig').split()]
    if len(indices)!=int(total*ratio) or len(set(indices))!=len(indices) or not indices or min(indices)<0 or max(indices)>=total:
        raise ValueError('Full trusted indices do not match its clean budget')
    return {'dataset':dataset,'run_name':directory.name,'seed':seed,'ratio':value,'model':saved['model'],
        'attack_sha256':None,**{key+'_sha256':sha256(directory/name) for key,name in required.items()}}


def pinned_directory(record,entry):
    if not base.safe_name(record) or not base.safe_name(entry['run_name']): raise ValueError('Unsafe pinned location')
    return base.ROOT/'record'/record/'defense/tsid_v2'/entry['run_name']


def verify_pinned(record,entry):
    directory=pinned_directory(record,entry)
    for key,filename in (('artifact','tsid_v2_artifact.pt'),('checkpoint','defense_result.pt'),('index','log/index.txt')):
        if not (directory/filename).is_file() or sha256(directory/filename)!=entry[key+'_sha256']:
            raise ValueError('Pinned Full input changed or is missing: '+str(directory/filename))
    if sha256(base.ROOT/'record'/record/'attack_result.pt')!=entry['attack_sha256']:
        raise ValueError('Pinned original attack checkpoint changed: '+record)
    return directory


def locate(args,choices_path,ratio,load=torch_load):
    choices=json.loads(choices_path.read_text(encoding='utf-8-sig'))
    if not isinstance(choices,dict): raise ValueError('Full locations must be a JSON mapping')
    selected=dict((name,dataset) for dataset,name in base.selection(args))
    output=base.resolve(args.output_dir)
    pinfile=output/'full_reference_locations.json'
    settings={'seed':args.seed,'reference_ratio':ratio,'default_full_run':args.full_run}
    state=json.loads(pinfile.read_text(encoding='utf-8')) if pinfile.is_file() else dict(settings,records={})
    if any(state.get(key)!=value for key,value in settings.items()):
        raise ValueError('Pinned Full seed/ratio/default run differs; use a separate --output_dir')
    routes={}
    for record,dataset in selected.items():
        if record not in choices: continue
        choice=choices[record]
        names=list(dict.fromkeys([args.full_run]+choice['candidates']))
        if choice.get('dataset')!=dataset or not all(isinstance(n,str) and base.safe_name(n) for n in names):
            raise ValueError('Invalid fallback dataset or directory names for '+record)
        if record in state['records']:
            entry=state['records'][record]
            if entry['dataset']!=dataset or entry['run_name'] not in names:
                raise ValueError('Previously pinned Full is no longer in the declared candidates: '+record)
            verify_pinned(record,entry)
            routes[record]=entry
            print('REUSE FULL LOCATION '+record+' -> '+entry['run_name'],flush=True)
            continue
        attack_path=base.ROOT/'record'/record/'attack_result.pt'
        attack=load(attack_path)
        if attack['clean_data']!=dataset: raise ValueError('Attack/selection dataset differs for '+record)
        failures=[]
        for name in names:
            directory=base.ROOT/'record'/record/'defense/tsid_v2'/name
            try:
                entry=check_reference(directory,dataset,record,args.seed,ratio,attack,load)
                entry['attack_sha256']=sha256(attack_path)
                routes[record]=state['records'][record]=entry
                print('FULL LOCATION '+record+' -> '+name+' | seed=%d ratio=%g'%(args.seed,ratio),flush=True)
                break
            except (OSError,ValueError,KeyError,TypeError) as error:
                failures.append(name+': '+str(error))
        else:
            raise ValueError('No eligible Full for '+record+'. '+'; '.join(failures))
    if routes:
        # Persist only after every selected override is eligible. No old job,
        # YAML, trusted index or classifier file is rewritten here.
        if not pinfile.exists() or json.loads(pinfile.read_text(encoding='utf-8'))!=state:
            write_json(pinfile,state)
    return routes,pinfile


def mapped_call(args,choices_path,ratio,callback,load=torch_load):
    routes,pinfile=locate(args,choices_path,ratio,load)
    original=base.method_directory
    def directory(record,method,parameters):
        if method=='atisds' and record in routes: return verify_pinned(record,routes[record])
        return original(record,method,parameters)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    audit=base.resolve(args.output_dir)/'location_execution'/(stamp+'.json')
    record={'status':'started','action':args.action,'adapter_sha256':sha256(Path(__file__)),
        'evaluator_sha256':sha256(Path(base.__file__)),'choices_sha256':sha256(choices_path),
        'pin_sha256':sha256(pinfile) if pinfile.is_file() else None,
        'overrides':{name:entry['run_name'] for name,entry in routes.items()},'model_files_moved_or_copied':False}
    write_json(audit,record)
    try:
        with patch.object(base,'method_directory',side_effect=directory): result=callback()
        record.update(status='complete' if result==0 else 'partial_or_failed',exit_code=result)
        statusfile=base.resolve(args.output_dir)/'control_status.json'
        if args.action in ('prepare','run-controls') and statusfile.is_file():
            counts=Counter(row['status'] for row in json.loads(statusfile.read_text(encoding='utf-8')))
            print('TACC CONTROL STATUS: '+json.dumps(dict(counts),sort_keys=True),flush=True)
        return result
    except BaseException as error:
        record.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
        raise
    finally: write_json(audit,record)


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--full_locations',default='config/analysis/tacc_full_locations.json')
    parser.add_argument('--reference_ratio',type=float,default=.05)
    own,forward=parser.parse_known_args(argv)
    if not forward or '--help' in forward or '-h' in forward:
        print('Extra Full-location options: --full_locations JSON; --reference_ratio 0.05 (default)')
        return base.main(forward)
    context=argparse.ArgumentParser(add_help=False)
    context.add_argument('action',choices=('prepare','run-controls','evaluate','control-worker'))
    context.add_argument('--record_list',default='config/analysis/direction_projection_records_24.json')
    context.add_argument('--datasets',nargs='+',default=['cifar10','cifar100','tiny'])
    context.add_argument('--full_run',default='full_seed0')
    context.add_argument('--seed',type=int,default=0)
    context.add_argument('--output_dir',default='analysis/output/tacc_preservation/seed0_v1')
    args,_=context.parse_known_args(forward)
    if not math.isfinite(own.reference_ratio) or not 0<own.reference_ratio<=1 or args.seed<0 or not base.safe_name(args.full_run):
        parser.error('Invalid reference ratio, seed or Full directory')
    if args.action=='control-worker': return base.main(forward)
    try:
        return mapped_call(args,base.resolve(own.full_locations),own.reference_ratio,lambda:base.main(forward))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ImportError) as error:
        print('TACC Full-location launch failed: '+str(error),file=sys.stderr)
        return 1


if __name__=='__main__': sys.exit(main())
