"""Provided-source LMR: localize 4x11 models; purify the selected 3x8 models."""
import argparse
from collections import Counter
import csv
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.defense_utils import lmr_migration as adapter
from utils.defense_utils.comparison_io import sha256,torch_load,write_json

LOC_LIST='config/defense/rq2_target/records_44.json'
DEF_LIST='config/analysis/direction_projection_records_24.json'


def resolve(value):
    value=Path(value)
    return value if value.is_absolute() else ROOT/value


def safe(value): return bool(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',value))


def run_name(args): return 'seed%d_r%s_%s'%(args.seed,('%g'%args.ratio).replace('.','p'),args.tag)


def campaign(args): return ROOT/'analysis/output/lmr_source'/run_name(args)


def records(path,args):
    value=json.loads(resolve(path).read_text(encoding='utf-8-sig'))
    result=[]
    for dataset,names in value.items():
        if dataset not in adapter.META: raise ValueError('Unsupported dataset '+dataset)
        if not isinstance(names,list): raise ValueError('Dataset records must be a list')
        if dataset not in args.datasets: continue
        for name in names:
            if not safe(name): raise ValueError('Invalid record directory')
            if not args.result_file or name==args.result_file: result.append((dataset,name))
    if len(set(name for _,name in result))!=len(result): raise ValueError('Duplicate checkpoint directories')
    return result


def output_path(stage,name,args):
    return ROOT/'record'/name/('detection' if stage=='localize' else 'defense')/'lmr_source'/run_name(args)


def fixed_json(path,value):
    if path.is_file():
        if json.loads(path.read_text(encoding='utf-8'))!=value: raise ValueError('Existing LMR protocol differs; use another --tag: '+str(path))
    else: write_json(path,value)


def configurations(args):
    locator=adapter.source_cfg('LMR_backdoor_localization.py')
    locator.update(SEED=args.seed,DEFENSE_NUM=args.loc_samples,MAX_STEPS=args.loc_max_steps)
    defense=adapter.source_cfg('lmr_defense/config.py')
    defense.update(SEED=args.seed,SHUFFLE_SEED=args.seed,ASR_EARLY_SWITCH=False,THEORY_PER_EPOCH=False,
        EPOCHS=args.epochs,PHASE1_UNLEARN_EPOCHS=args.phase1_epochs,NUM_WORKERS=args.num_workers,BATCH_SIZE=args.batch_size)
    return locator,defense


def worker_environment(device):
    env=os.environ.copy()
    if device=='cpu': env['CUDA_VISIBLE_DEVICES']=''; return env,'cpu'
    match=re.fullmatch(r'cuda:(\d+)',device)
    if not match: raise ValueError('Use cpu or one cuda:N device')
    index=int(match.group(1))
    visible=env.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        entries=[item.strip() for item in visible.split(',') if item.strip()]
        if index>=len(entries) or entries[index]=='-1': raise ValueError('Requested GPU is outside CUDA_VISIBLE_DEVICES')
        selected=entries[index]
    else: selected=str(index)
    env['CUDA_VISIBLE_DEVICES']=selected
    return env,'cuda:0'


def reserve_indices(dataset,name,train,args):
    total=len(train)
    count=int(total*args.ratio)
    if count<args.loc_samples: raise ValueError('Trusted clean budget is smaller than localization sample count')
    supplied={}
    if args.trusted_index_manifest: supplied=json.loads(resolve(args.trusted_index_manifest).read_text(encoding='utf-8-sig'))
    source=supplied.get(name,supplied.get(dataset))
    if source is not None and (not isinstance(source,str) or not source.strip()): raise ValueError('Explicit trusted index path is empty/invalid')
    values=[int(x) for x in resolve(source).read_text(encoding='utf-8-sig').split()] if source else random.Random(args.seed).sample(range(total),count)
    if len(values)!=count or len(set(values))!=count or min(values)<0 or max(values)>=total:
        raise ValueError('Trusted indices violate saved clean budget, uniqueness or range')
    local=random.Random(args.seed).sample(values,args.loc_samples)
    folder=campaign(args)/'indices'/name
    for filename,indices in (('trusted.txt',values),('localization.txt',local)):
        path=folder/filename
        text=''.join(str(i)+'\n' for i in indices)
        if path.exists() and path.read_text()!=text: raise ValueError('Existing clean indices differ; choose another --tag')
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists(): path.write_text(text,encoding='utf-8')
    return folder/'trusted.txt',folder/'localization.txt'


def make_job(stage,dataset,name,args):
    attack_path=ROOT/'record'/name/'attack_result.pt'
    attack=torch_load(attack_path)
    if attack['clean_data']!=dataset or int(attack['num_classes'])!=adapter.META[dataset][0]: raise ValueError('Attack dataset/classes differ')
    train,_,_,_=adapter.clean_data(attack,str(resolve(args.data_root)))
    trusted,local=reserve_indices(dataset,name,train,args)
    locator,defense=configurations(args)
    locator.update(DATA_ROOT=str(resolve(args.data_root)),CKPTS=[str(attack_path)])
    defense.update(DATA_ROOT=str(resolve(args.data_root)),VARIANT=attack['model_name'])
    env,worker_device=worker_environment(args.device)
    code=['analysis/lmr_source_suite.py','utils/defense_utils/lmr_migration.py',
        'utils/aggregate_block/dataset_and_transform_generate.py','utils/aggregate_block/model_trainer_generate.py',
        'models/preact_resnet.py']
    job={'stage':stage,'dataset':dataset,'result_file':name,'attack_path':str(attack_path),'attack_sha256':sha256(attack_path),
        'model':attack['model_name'],'num_classes':attack['num_classes'],'data_root':str(resolve(args.data_root)),
        'trusted_index':str(trusted),'trusted_index_sha256':sha256(trusted),'localization_index':str(local),
        'localization_index_sha256':sha256(local),'ratio':args.ratio,'seed':args.seed,'profile':'clean_only',
        'cfg':locator if stage=='localize' else defense,'device':worker_device,'requested_device':args.device,
        'cuda_visible_devices':env['CUDA_VISIBLE_DEVICES'],'output_dir':str(output_path(stage,name,args)),
        'source_hashes':adapter.source_hashes(),'code_hashes':{p:sha256(ROOT/p) for p in code}}
    if stage=='defend':
        prediction=output_path('localize',name,args)/'prediction.json'
        data=json.loads(prediction.read_text(encoding='utf-8'))
        if data['status']!='complete' or data['attack_sha256']!=job['attack_sha256']: raise ValueError('Missing/mismatched localized target')
        job.update(prediction_path=str(prediction),prediction_sha256=sha256(prediction),predicted_target=int(data['predicted_target']))
    path=campaign(args)/'jobs'/name/(stage+'.json')
    fixed_json(path,job)
    return path,job,env


def completed(job,path):
    directory=Path(job['output_dir'])
    result=directory/('prediction.json' if job['stage']=='localize' else 'lmr_source_summary.json')
    if not result.is_file(): return False
    info=json.loads(result.read_text(encoding='utf-8'))
    if info.get('status')!='complete' or info.get('job_sha256')!=sha256(path): raise ValueError('Saved LMR result protocol differs')
    if job['stage']=='defend' and sha256(directory/'defense_result.pt')!=info['defense_sha256']:
        raise ValueError('Saved purified model changed')
    return True


def execute(path,job,env,args):
    directory=Path(job['output_dir'])
    if completed(job,path): print('REUSE '+job['stage']+' '+job['result_file'],flush=True); return
    marker=directory/'job.json'
    evaluation_pending=False
    if job['stage']=='defend' and (directory/'fitting_complete.json').is_file():
        try:
            fit=json.loads((directory/'fitting_complete.json').read_text())
            evaluation_pending=fit['job_sha256']==sha256(path) and sha256(directory/'defense_result.pt')==fit['defense_sha256']
        except (OSError,ValueError,KeyError): pass
    if directory.exists():
        if not marker.is_file() or json.loads(marker.read_text())['job_sha256']!=sha256(path):
            raise ValueError('Preserving unknown LMR output directory: '+str(directory))
        if not evaluation_pending:
            if not args.restart_incomplete: raise ValueError('Interrupted LMR preserved; use --restart_incomplete for this same job')
            parent=(ROOT/'record').resolve()
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            backup=parent/'_interrupted_lmr_source'/job['result_file']/(job['stage']+'_'+run_name(args)+'_'+stamp)
            if directory.is_symlink() or parent not in directory.resolve().parents or parent not in backup.resolve().parents:
                raise ValueError('Unsafe LMR archive path')
            backup.parent.mkdir(parents=True,exist_ok=True)
            directory.rename(backup)
    command=[sys.executable,'analysis/lmr_source_suite.py','worker','--job',str(path)]
    subprocess.run(command,cwd=str(ROOT),env=env,check=True)
    if not completed(job,path): raise ValueError('Worker did not publish complete LMR results')


def worker(path):
    import torch
    from torch.utils.data import DataLoader
    job=json.loads(path.read_text(encoding='utf-8'))
    if adapter.source_hashes()!=job['source_hashes']: raise ValueError('Provided source fingerprint changed')
    for filename,digest in job['code_hashes'].items():
        if sha256(ROOT/filename)!=digest: raise ValueError('Migration/project source changed after planning')
    for key in ('attack','trusted_index','localization_index'):
        filename=job['attack_path'] if key=='attack' else job[key]
        if sha256(Path(filename))!=job[key+'_sha256']: raise ValueError('Frozen '+key+' changed')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=job['cuda_visible_devices']: raise ValueError('Worker must be started by the suite GPU-isolation launcher')
    if job['device'].startswith('cuda') and not torch.cuda.is_available(): raise ValueError('CUDA unavailable in the selected worker environment')
    if completed(job,path): return
    output=Path(job['output_dir'])
    output.mkdir(parents=True,exist_ok=True)
    marker=output/'job.json'
    fixed_json(marker,{'job_sha256':sha256(path),'stage':job['stage']})
    attack=torch_load(Path(job['attack_path']))
    train,test,train_transform,eval_transform=adapter.clean_data(attack,job['data_root'])
    def indexed(key,transform):
        values=[int(x) for x in Path(job[key]).read_text().split()]
        return adapter.IndexedImages(train,values,transform,job['num_classes'])
    def unchanged_inputs():
        for key in ('attack','trusted_index','localization_index'):
            filename=job['attack_path'] if key=='attack' else job[key]
            if sha256(Path(filename))!=job[key+'_sha256']: raise ValueError('Frozen '+key+' changed during execution')
    if job['stage']=='localize':
        data=indexed('localization_index',eval_transform)
        images,labels=next(iter(DataLoader(data,batch_size=len(data),shuffle=False,num_workers=0)))
        result=adapter.locate_target(attack,images,labels,job['cfg'],job['device'])
        if len(result['mean_probabilities'])!=job['num_classes']: raise ValueError('Localizer class dimension differs')
        result.update(status='complete',job_sha256=sha256(path),attack_sha256=job['attack_sha256'],
            dataset=job['dataset'],result_file=job['result_file'],trusted_count=len(indexed('trusted_index',eval_transform)),
            localization_count=len(data),localization_class_counts=torch.bincount(labels,minlength=job['num_classes']).tolist(),
            true_attack_target_used=False)
        unchanged_inputs()
        write_json(output/'prediction.json',result)
        print('LMR TARGET '+job['result_file']+' -> '+str(result['predicted_target']),flush=True)
    else:
        if sha256(Path(job['prediction_path']))!=job['prediction_sha256']: raise ValueError('Localization result changed')
        model=adapter.strict_model(attack)
        fitted=output/'fitting_complete.json'
        weights_path=output/'defense_result.pt'
        if fitted.is_file():
            fit=json.loads(fitted.read_text())
            if fit['job_sha256']!=sha256(path) or sha256(weights_path)!=fit['defense_sha256']: raise ValueError('Saved fit checkpoint differs')
            model.load_state_dict(torch_load(weights_path)['model'],strict=True)
            print('REUSE fitted model; retry final evaluation only',flush=True)
        else:
            cfg=dict(job['cfg'],TARGET_LABEL=job['predicted_target'],VARIANT=job['model'],DATASET=job['dataset'])
            state,details=adapter.purify_model(model,indexed('trusted_index',train_transform),
                indexed('trusted_index',eval_transform),cfg,output/'upstream_run',job['device'])
            torch.save({'model_name':job['model'],'num_classes':job['num_classes'],'model':state},weights_path)
            fit={'job_sha256':sha256(path),'defense_sha256':sha256(weights_path),'details':details}
            write_json(fitted,fit)
            model.load_state_dict(state,strict=True)
        # Real triggered test images and the true target first enter here.
        metrics=adapter.evaluate_final(model,attack,test,eval_transform,job['cfg']['BATCH_SIZE'],job['device'])
        baseline=adapter.evaluate_final(adapter.strict_model(attack),attack,test,eval_transform,job['cfg']['BATCH_SIZE'],job['device'])
        result={'status':'complete','method':'LMR provided source, clean-only adaptation','job_sha256':sha256(path),
            'dataset':job['dataset'],'result_file':job['result_file'],'predicted_target':job['predicted_target'],
            'target_information':'source RNP localization on trusted CLEAN TRAIN only','final_metrics':metrics,
            'baseline_metrics':baseline,'defense_sha256':sha256(weights_path),'fit':fit['details'],
            'true_target_used_for_training':False,'trigger_used_for_training_or_selection':False,'selection':'last_epoch'}
        unchanged_inputs()
        write_json(output/'lmr_source_summary.json',result)
        print('%s | target=%d | ACC %.2f ASR %.2f RA %.2f TACC %.2f%%'%(job['result_file'],job['predicted_target'],
            metrics['ACC_pct'],metrics['ASR_pct'],metrics['RA_pct'],metrics['TACC_pct']),flush=True)


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted({k for row in rows for k in row}) if rows else ['status'])
        writer.writeheader(); writer.writerows(rows)


def accuracy_groups(rows,by):
    result=[]
    for group in dict.fromkeys(r[by] for r in rows):
        selected=[r for r in rows if r[by]==group]
        done=[r for r in selected if r['status']=='complete']
        correct=sum(r['correct'] for r in done)
        result.append({by:group,'correct':correct,'completed':len(done),'planned':len(selected),
            'accuracy_pct':100*correct/len(selected) if len(done)==len(selected) else None,
            'partial_accuracy_pct':100*correct/len(done) if done else None})
    return result


def report(args):
    from utils.defense_utils.rq2_target_metrics import infer_target_from_state
    localized=[]
    defended=[]
    for dataset,name in records(args.localization_records,args):
        attack_name=name.split('_'+dataset)[0] if '_'+dataset in name else name[:-5] if name.endswith('_demo') else name
        row={'dataset':dataset,'result_file':name,'attack':attack_name}
        path=output_path('localize',name,args)/'prediction.json'
        try:
            data=json.loads(path.read_text())
            jobpath=campaign(args)/'jobs'/name/'localize.json'
            job=json.loads(jobpath.read_text())
            if not completed(job,jobpath) or sha256(Path(job['attack_path']))!=job['attack_sha256']: raise ValueError('Input/result no longer matches localization')
            true=infer_target_from_state(torch_load(Path(job['attack_path'])))
            row.update(status='complete',predicted_target=data['predicted_target'],true_target=true,
                correct=data['predicted_target']==true,threshold_reached=data['threshold_reached'],steps=data['steps'],
                probability_margin=data['probability_margin'],localization_count=data['localization_count'],
                initial_clean_batch_acc_pct=100*data['acc_init'],unlearned_clean_batch_acc_pct=100*data['acc_end'])
        except (OSError,ValueError,KeyError) as error: row.update(status='missing_or_invalid',error=str(error))
        localized.append(row)
    for dataset,name in records(args.defense_records,args):
        row={'dataset':dataset,'result_file':name}
        try:
            data=json.loads((output_path('defend',name,args)/'lmr_source_summary.json').read_text())
            jobpath=campaign(args)/'jobs'/name/'defend.json'
            job=json.loads(jobpath.read_text())
            if not completed(job,jobpath) or sha256(Path(job['attack_path']))!=job['attack_sha256']:
                raise ValueError('Defense incomplete or original model changed')
            row.update(status='complete',**data['final_metrics'],predicted_target=data['predicted_target'])
            row.update({'before_'+key:data['baseline_metrics'][key] for key in ('ACC_pct','ASR_pct','RA_pct','TACC_pct')})
            row['localization_correct']=row['predicted_target']==row['true_target']
            row['delta_TACC_pp']=row['TACC_pct']-data['baseline_metrics']['TACC_pct']
        except (OSError,ValueError,KeyError) as error: row.update(status='missing_or_invalid',error=str(error))
        defended.append(row)
    output=campaign(args)
    csv_write(output/'localization_results.csv',localized)
    csv_write(output/'localization_accuracy_by_dataset.csv',accuracy_groups(localized,'dataset'))
    csv_write(output/'localization_accuracy_by_attack.csv',accuracy_groups(localized,'attack'))
    csv_write(output/'defense_results.csv',defended)
    overall=accuracy_groups([dict(row,scope='all') for row in localized],'scope')
    write_json(output/'localization_accuracy_overall.json',overall)
    averages=[]
    for dataset in dict.fromkeys(r['dataset'] for r in defended):
        planned=[r for r in defended if r['dataset']==dataset]
        done=[r for r in planned if r['status']=='complete']
        averages.append({'dataset':dataset,'planned':len(planned),'completed':len(done),
            **{key:sum(r[key] for r in done)/len(done) if len(done)==len(planned) and done else None
               for key in ('ACC_pct','ASR_pct','RA_pct','TACC_pct')}})
    csv_write(output/'defense_means_by_dataset.csv',averages)
    write_json(output/'report_scope.json',{'datasets':args.datasets,'result_file':args.result_file,
        'planned_localization_records':len(localized),'planned_defense_records':len(defended)})
    for row in accuracy_groups(localized,'dataset'): print('LOCALIZATION '+json.dumps(row),flush=True)
    print('DEFENSE: %d/%d complete'%(sum(r['status']=='complete' for r in defended),len(defended)),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','check','localize','defend','run','report','worker'))
    parser.add_argument('--job')
    parser.add_argument('--localization_records',default=LOC_LIST)
    parser.add_argument('--defense_records',default=DEF_LIST)
    parser.add_argument('--datasets',nargs='+',choices=tuple(adapter.META),default=list(adapter.META))
    parser.add_argument('--result_file')
    parser.add_argument('--ratio',type=float,default=.05)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--tag',default='provided_clean_v1')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data_root',default='./data')
    parser.add_argument('--trusted_index_manifest')
    parser.add_argument('--loc_samples',type=int,default=200)
    parser.add_argument('--loc_max_steps',type=int,default=1000)
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--phase1_epochs',type=int,default=15)
    parser.add_argument('--batch_size',type=int,default=64)
    parser.add_argument('--num_workers',type=int,default=4)
    parser.add_argument('--restart_incomplete',action='store_true')
    args=parser.parse_args(argv)
    if not safe(args.tag) or args.seed<0 or not 0<args.ratio<=1 or min(args.loc_samples,args.loc_max_steps,args.batch_size)<1 or \
            not 0<args.phase1_epochs<args.epochs or args.num_workers<0 or (args.result_file and not safe(args.result_file)):
        parser.error('Invalid LMR settings')
    os.chdir(str(ROOT))
    try:
        if args.action=='worker':
            if not args.job: parser.error('worker requires --job')
            worker(resolve(args.job)); return 0
        adapter.source_hashes()
        loc=records(args.localization_records,args)
        defense=records(args.defense_records,args)
        if not loc and not defense: raise ValueError('No selected records')
        if args.action=='defend' and not defense: raise ValueError('No selected defense models; pass a matching --defense_records list')
        if args.action in ('localize','check') and not loc: raise ValueError('No selected localization models')
        if args.action=='plan':
            output=campaign(args)
            write_json(output/'plan.json',{'localization_records':loc,'defense_records':defense,'locator_cfg':configurations(args)[0],
                'defense_cfg':configurations(args)[1],'profile':'clean_only','model_training_started':False,
                'model_source':'strict project factory from each attack_result.pt; source VARIANT is overridden per checkpoint'})
            print('%d localization + %d defense jobs; no optimization started'%(len(loc),len(defense))); return 0
        if args.action=='report': report(args); return 0
        failures=[]
        selected=loc if args.action in ('check','localize','run') else defense
        for dataset,name in selected:
            try:
                path,job,env=make_job('localize',dataset,name,args)
                if args.action=='check':
                    import torch
                    attack=torch_load(Path(job['attack_path']))
                    model=adapter.strict_model(attack).eval()
                    with torch.no_grad(): logits=model(torch.zeros(1,3,adapter.META[dataset][1],adapter.META[dataset][1]))
                    if tuple(logits.shape)!=(1,job['num_classes']): raise ValueError('Strict model forward failed')
                    print('READY '+dataset+' '+name,flush=True)
                else: execute(path,job,env,args)
            except (OSError,ValueError,KeyError,RuntimeError,ImportError,subprocess.CalledProcessError) as error:
                failures.append({'stage':'localize','dataset':dataset,'result_file':name,'error':str(error)})
                print('FAILED '+name+': '+str(error),flush=True)
            write_json(campaign(args)/'failures.json',failures)
        if args.action in ('defend','run'):
            for dataset,name in defense:
                try:
                    path,job,env=make_job('defend',dataset,name,args)
                    execute(path,job,env,args)
                except (OSError,ValueError,KeyError,RuntimeError,ImportError,subprocess.CalledProcessError) as error:
                    failures.append({'stage':'defend','dataset':dataset,'result_file':name,'error':str(error)})
                    print('FAILED defend '+name+': '+str(error),flush=True)
                write_json(campaign(args)/'failures.json',failures)
        if args.action!='check': report(args)
        return int(bool(failures))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ImportError) as error:
        print('Provided-source LMR failed: '+str(error),file=sys.stderr); return 1


if __name__=='__main__': sys.exit(main())
