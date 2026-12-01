"""Optional paired defense controls. Never retrain an attack classifier."""
import argparse
from contextlib import ExitStack
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import yaml
from analysis import tacc_preservation as evaluation
from utils.defense_utils.comparison_io import sha256,torch_load,write_json

ROOT=evaluation.ROOT
VARIANTS=('no_reference','hard')
IO_KEYS=('terminal_info','yaml_name','yaml_path','exp_yaml_path','save_path','log','index',
         'checkpoint_load','checkpoint_save','result_file')


def fixed_json(path,value):
    if path.is_file():
        if json.loads(path.read_text(encoding='utf-8'))!=value:
            raise ValueError('Control protocol differs; use another --output_dir and control run name: '+str(path))
    else: write_json(path,value)


def make_config(saved,variant,index_path,args):
    config={k:copy.deepcopy(v) for k,v in saved.items() if k not in IO_KEYS}
    config.update(index=str(index_path),device=args.device,checkpoint_load=None,checkpoint_save=None,log=None)
    if args.dataset_path: config['dataset_path']=args.dataset_path
    if variant=='no_reference': config['target_semantic_rank']=0
    if variant not in VARIANTS: raise ValueError('Unknown preservation control')
    return yaml.safe_load(yaml.safe_dump(config,sort_keys=False))


def fixed_hard_alpha(basis):
    import torch
    rank=int(basis.shape[1])
    return torch.ones(rank,dtype=torch.float32),[],{
        'accepted':bool(rank),'policy':'fixed_hard_projection_alpha_one',
        'safety_gate_bypassed':True,'strength_selected_by_validation':False,
        'reason':'hard projection ablation, not a successful safety validation','trials':[]}


def provenance(jobfile,job):
    return {'variant':job['variant'],'status':'complete','job_sha256':sha256(jobfile),
        'checkpoint_sha256':sha256(Path(job['output_dir'])/'defense_result.pt'),
        'artifact_sha256':sha256(Path(job['output_dir'])/'tsid_v2_artifact.pt'),
        'reference_sha256':job['reference_sha256'],'trusted_index_sha256':job['index_sha256'],
        'frozen_target_source':'original Full automatically localized target; not ground truth',
        'original_saved_universal_probes_reused':True,'same_recovery_hyperparameters':True,
        'attack_classifier_training':False,'defense_recovery_training':True,
        'hard_alpha':1 if job['variant']=='hard' else None,'hard_safety_gate_bypassed':job['variant']=='hard',
        'historical_rng_state_exactly_replayed':False}


def recover_finished(destination,jobfile):
    marker=destination/'tacc_control_started.json'
    required=('defense_result.pt','tsid_v2_artifact.pt','tsid_v2_summary.json')
    if not marker.is_file() or not jobfile.is_file() or not all((destination/n).is_file() for n in required): return
    job=json.loads(jobfile.read_text(encoding='utf-8'))
    if json.loads(marker.read_text())['job_sha256']!=sha256(jobfile) or Path(job['output_dir']).resolve()!=destination.resolve():
        raise ValueError('Control ownership marker differs')
    for key,filekey in (('reference','reference_sha256'),('attack_path','attack_sha256'),('config','config_sha256'),('index','index_sha256')):
        if sha256(Path(job[key]))!=job[filekey]: raise ValueError('Completed control input changed')
    artifact=torch_load(destination/'tsid_v2_artifact.pt')
    summary=json.loads((destination/'tsid_v2_summary.json').read_text())
    config=yaml.safe_load(Path(job['config']).read_text())
    if any(artifact['args'].get(k)!=v for k,v in config.items() if k not in ('log','checkpoint_save','img_size','dataset_path')):
        raise ValueError('Completed native control differs from prepared configuration')
    if any(abs(float(artifact['final_metrics'][k])-float(summary['final_metrics'][k]))>1e-12 for k in ('acc','asr','ra')):
        raise ValueError('Completed native control summary/artifact disagree')
    if job['variant']=='hard':
        rank=int(artifact['shared_sink_basis'].shape[1])
        if any(abs(float(x)-1)>1e-7 for x in artifact['alpha'].tolist()) or len(artifact['alpha'])!=rank:
            raise ValueError('Completed hard control did not use alpha=1')
    write_json(destination/'tacc_control.json',dict(provenance(jobfile,job),native_completion_recovered=True))


def archive_interrupted(destination,jobfile):
    marker=destination/'tacc_control_started.json'
    if not marker.is_file() or not jobfile.is_file() or json.loads(marker.read_text())['job_sha256']!=sha256(jobfile):
        raise ValueError('Refusing to move a defense not owned by this control job')
    job=json.loads(jobfile.read_text(encoding='utf-8'))
    parent=(ROOT/'record').resolve()
    resolved=destination.resolve()
    if destination.is_symlink() or resolved==parent or parent not in resolved.parents or \
            resolved!=Path(job['output_dir']).resolve(): raise ValueError('Unsafe interrupted-control source')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    backup=parent/'_interrupted_tacc_controls'/job['result_file']/(destination.name+'_'+stamp)
    if parent not in backup.resolve().parents: raise ValueError('Unsafe interrupted-control archive')
    backup.parent.mkdir(parents=True,exist_ok=True)
    destination.rename(backup)
    return backup


def prepare(args,run=False):
    output=evaluation.resolve(args.output_dir)
    variants=[m for m in args.methods if m in VARIANTS]
    rows=[]
    for dataset,name in evaluation.selection(args):
        full=evaluation.method_directory(name,'atisds',args)
        reference=full/'tsid_v2_artifact.pt'
        attack_path=ROOT/'record'/name/'attack_result.pt'
        for variant in variants:
            row={'dataset':dataset,'result_file':name,'variant':variant}
            destination=evaluation.method_directory(name,variant,args)
            jobfile=output/'controls'/name/(variant+'.json')
            archive_pending=False
            try:
                if not (destination/'tacc_control.json').exists(): recover_finished(destination,jobfile)
                if (destination/'defense_result.pt').is_file():
                    attack=torch_load(attack_path)
                    evaluation.validate_variant(destination,variant,attack,full,args)
                    row['status']='reuse_existing'
                    print('REUSE saved control: '+str(destination),flush=True)
                    rows.append(row)
                    continue
                if destination.exists():
                    if not run or not args.restart_incomplete:
                        raise ValueError('Incomplete control preserved. Add --restart_incomplete for this owned job: '+str(destination))
                    archive_pending=True
                artifact=torch_load(reference)
                saved=artifact['args']
                if artifact.get('method')!='TSID-v3' or (saved.get('dataset'),saved.get('result_file'),int(saved.get('random_seed',-1)))!=(dataset,name,args.seed):
                    raise ValueError('Reference dataset/record/seed/method differs')
                if not saved.get('selective_projection',True): raise ValueError('Reference must be the full method')
                if int(saved.get('target_label',-1))>=0: raise ValueError('Reference must use automatic target localization, not an oracle label')
                source_index=full/'log/index.txt'
                index_values=[int(x) for x in source_index.read_text(encoding='utf-8-sig').split()]
                total=100000 if dataset=='tiny' else 50000
                if len(set(index_values))!=len(index_values) or len(index_values)!=int(total*float(saved['ratio'])) or \
                        not index_values or min(index_values)<0 or max(index_values)>=total:
                    raise ValueError('Full trusted index file does not match its saved budget')
                folder=output/'controls'/name
                frozen=folder/'trusted_index.txt'
                if frozen.exists() and frozen.read_bytes()!=source_index.read_bytes(): raise ValueError('Frozen trusted indices differ')
                frozen.parent.mkdir(parents=True,exist_ok=True)
                if not frozen.exists(): frozen.write_bytes(source_index.read_bytes())
                config=make_config(saved,variant,frozen,args)
                config_path=folder/(destination.name+'.yaml')
                if config_path.exists() and yaml.safe_load(config_path.read_text(encoding='utf-8'))!=config:
                    raise ValueError('Control YAML changed; use another output directory/control name')
                if not config_path.exists(): config_path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
                job={'variant':variant,'dataset':dataset,'result_file':name,'reference':str(reference),
                    'reference_sha256':sha256(reference),'attack_path':str(attack_path),'attack_sha256':sha256(attack_path),
                    'index':str(frozen),'index_sha256':sha256(frozen),'config':str(config_path),
                    'config_sha256':sha256(config_path),'output_dir':str(destination),'seed':args.seed,
                    'native_sha256':sha256(ROOT/'defense/htell_tsid_robust_target.py'),
                    'evaluation_sha256':sha256(Path(evaluation.__file__)),
                    'launcher_sha256':sha256(Path(__file__))}
                fixed_json(jobfile,job)
                if archive_pending:
                    backup=archive_interrupted(destination,jobfile)
                    print('ARCHIVED interrupted control: '+str(backup),flush=True)
                row.update(status='prepared',job=str(jobfile))
                if run:
                    result=subprocess.run([sys.executable,'analysis/tacc_preservation.py','control-worker','--job',str(jobfile)],cwd=str(ROOT))
                    row.update(status='complete' if result.returncode==0 else 'failed',exit_code=result.returncode)
            except (OSError,ValueError,KeyError,RuntimeError,ImportError) as error:
                row.update(status='unavailable',error=str(error))
                print('CONTROL UNAVAILABLE '+name+' | '+variant+': '+str(error),flush=True)
            rows.append(row)
            write_json(output/'control_status.json',rows)
    write_json(output/'control_status.json',rows)
    return int(any(r['status'] in ('unavailable','failed') for r in rows))


def worker(job_path):
    job=json.loads(job_path.read_text(encoding='utf-8'))
    if job['variant'] not in VARIANTS: raise ValueError('Invalid control variant')
    for path,key in ((ROOT/'defense/htell_tsid_robust_target.py','native_sha256'),
                     (Path(evaluation.__file__),'evaluation_sha256'),
                     (Path(__file__),'launcher_sha256'),(Path(job['reference']),'reference_sha256'),
                     (Path(job['attack_path']),'attack_sha256'),(Path(job['index']),'index_sha256'),
                     (Path(job['config']),'config_sha256')):
        if sha256(path)!=job[key]: raise ValueError('Frozen control input changed: '+str(path))
    destination=Path(job['output_dir'])
    expected=ROOT/'record'/job['result_file']/'defense/tsid_v2'/Path(job['config']).stem
    if destination.resolve()!=expected.resolve() or destination.exists():
        raise ValueError('Preserving existing or unexpected defense output')
    reference=torch_load(Path(job['reference']))
    from defense.htell_tsid_robust_target import tsid_v2
    method=tsid_v2(argparse.Namespace(result_file=job['result_file'],yaml_path='config/defense/tsid/config.yaml',
        exp_yaml_path=job['config']))
    if Path(method.args.save_path).resolve()!=destination.resolve(): raise ValueError('Native defense output path differs')
    target=int(reference['target_label'])
    write_json(destination/'tacc_control_started.json',{'job_sha256':sha256(job_path),'variant':job['variant']})
    summary=copy.deepcopy(reference['htell_summary'])
    def resolve_target(*unused):
        return int(reference.get('initial_target_label',target)),copy.deepcopy(reference['htell_scores']),copy.deepcopy(summary)
    def refine_target(*unused):
        method._target_selection_reliability=summary.get('target_selection_reliability',reference['shared_info'].get('target_selection_reliability','unknown'))
        method._use_low_frequency_probe=reference.get('low_frequency_delta') is not None
        return target,copy.deepcopy(summary)
    def saved_probe(*unused,**kwargs):
        key='low_frequency_delta' if kwargs.get('low_frequency',False) else 'universal_delta'
        if reference.get(key) is None: raise ValueError('Missing original saved '+key)
        return reference[key].clone()
    print('TACC CONTROL '+job['variant']+': original localized target/probes/trusted indices; same recovery budget',flush=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(method,'_resolve_target_label',side_effect=resolve_target))
        stack.enter_context(patch.object(method,'_refine_target_label',side_effect=refine_target))
        stack.enter_context(patch.object(method,'_learn_universal_probe',side_effect=saved_probe))
        if job['variant']=='hard':
            stack.enter_context(patch.object(method,'_estimate_target_semantic_basis',return_value=(
                reference['target_semantic_basis'],reference['target_mean'],reference['target_variance_ratio'])))
            stack.enter_context(patch.object(method,'_estimate_shared_sink_basis',return_value=(
                reference['shared_sink_basis'],copy.deepcopy(reference['shared_info']))))
            stack.enter_context(patch.object(method,'_learn_alpha',side_effect=lambda classifier,basis,*a,**k:fixed_hard_alpha(basis)))
        method.defense(job['result_file'])
    for path,key in ((Path(job['reference']),'reference_sha256'),(Path(job['attack_path']),'attack_sha256')):
        if sha256(path)!=job[key]: raise ValueError('Original attack or Full artifact changed')
    if not all((destination/name).is_file() for name in ('defense_result.pt','tsid_v2_artifact.pt','tsid_v2_summary.json')):
        raise ValueError('Final native control outputs are incomplete; preserving this run')
    write_json(destination/'tacc_control.json',provenance(job_path,job))
    print('Saved paired control: '+str(destination),flush=True)
    return 0
