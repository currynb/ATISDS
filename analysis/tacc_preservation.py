"""Evaluate saved classifiers on the TRUE attack target's complete clean test set.

Evaluation never trains or projects a model. Missing ablation checkpoints remain
missing. The separate prepare/run-controls actions can create paired controls.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import backdoor_direction_alignment as data_io
from utils.defense_utils.comparison_io import sha256,write_json
from utils.defense_utils.rq2_target_metrics import infer_target_from_state

METHODS={'no_defense':'No Defense','no_reference':'w/o Reference-subspace Removal',
         'hard':'Hard Projection','atisds':'ATISDS'}


def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path


def safe_name(name): return bool(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',name))


def normalize_state(state):
    return {key[7:] if key.startswith('module.') else key:value for key,value in state.items()}


def selection(args):
    value=json.loads(resolve(args.record_list).read_text(encoding='utf-8-sig'))
    records=[]
    for dataset,names in value.items():
        if dataset not in args.datasets: continue
        if not isinstance(names,list): raise ValueError('Dataset selection must be a list')
        for name in names:
            if not safe_name(name): raise ValueError('Invalid record directory name')
            records.append((dataset,name))
    if not records or len(set(records))!=len(records): raise ValueError('Empty or duplicate record selection')
    return records


def method_directory(record,method,args):
    name={'atisds':args.full_run,'no_reference':args.no_reference_run,'hard':args.hard_run}.get(method)
    return ROOT/'record'/record/'defense/tsid_v2'/name if name else ROOT/'record'/record


class CleanImages:
    def __init__(self,raw,transform): self.raw,self.transform=raw,transform
    def __len__(self): return len(self.raw)
    def __getitem__(self,index):
        image,label=self.raw[index][:2]
        return self.transform(image),int(label)


class TriggerImages:
    def __init__(self,raw,clean,transform): self.raw,self.clean,self.transform=raw,clean,transform
    def __len__(self): return len(self.raw)
    def __getitem__(self,position):
        image,label,index,poisoned,original=self.raw[position]
        if int(original)!=int(self.clean[int(index)][1]): raise ValueError('Saved original test label disagrees with clean test set')
        return self.transform(image),int(label),int(original)


def prediction_metrics(clean_predictions,clean_labels,bd_predictions,bd_labels,original_labels,target):
    """Ratios from integer counts, with full-test denominators and true target."""
    if not clean_labels or len(clean_predictions)!=len(clean_labels): raise ValueError('Missing/misaligned clean test predictions')
    if not bd_labels or len(bd_predictions)!=len(bd_labels) or len(bd_labels)!=len(original_labels):
        raise ValueError('Missing/misaligned triggered test predictions')
    target_total=sum(int(label)==target for label in clean_labels)
    if not target_total: raise ValueError('The clean test set has no true-target examples')
    acc_correct=sum(int(p)==int(y) for p,y in zip(clean_predictions,clean_labels))
    target_correct=sum(int(p)==target and int(y)==target for p,y in zip(clean_predictions,clean_labels))
    asr_correct=sum(int(p)==int(y) for p,y in zip(bd_predictions,bd_labels))
    ra_correct=sum(int(p)==int(y) for p,y in zip(bd_predictions,original_labels))
    return {'ACC_pct':100*acc_correct/len(clean_labels),'ASR_pct':100*asr_correct/len(bd_labels),
        'RA_pct':100*ra_correct/len(bd_labels),'TACC_pct':100*target_correct/target_total,
        'clean_total':len(clean_labels),'clean_correct':acc_correct,'target_total':target_total,
        'target_correct_count':target_correct,'bd_total':len(bd_labels),
        'asr_correct_count':asr_correct,'ra_correct_count':ra_correct}


def evaluate_model(torch,model,clean_loader,bd_loader,target,device):
    model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    clean_predictions,clean_labels,bd_predictions,bd_labels,original=[],[],[],[],[]
    with torch.no_grad():
        for images,labels in clean_loader:
            clean_predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
            clean_labels.extend(labels.tolist())
        for images,labels,true_labels in bd_loader:
            bd_predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
            bd_labels.extend(labels.tolist())
            original.extend(true_labels.tolist())
    return prediction_metrics(clean_predictions,clean_labels,bd_predictions,bd_labels,original,target)


def validate_variant(directory,method,attack,full_directory,args):
    """Do not label a normal recovery hard_reproject flag as hard alpha=1."""
    artifact_path=directory/'tsid_v2_artifact.pt'
    if not artifact_path.is_file():
        if method in ('no_reference','hard'): raise ValueError('Ablation artifact is required to verify this method label')
        return {'localized_target':None,'variant_verified':'checkpoint metadata only'}
    from utils.defense_utils.comparison_io import torch_load
    artifact=torch_load(artifact_path)
    if artifact.get('method')!='TSID-v3': raise ValueError('Unsupported defense artifact version')
    saved=artifact['args']
    if (saved.get('dataset'),saved.get('model'),saved.get('result_file'))!=(attack['clean_data'],attack['model_name'],directory.parents[2].name):
        raise ValueError('Defense artifact/checkpoint record metadata differs')
    if int(saved.get('random_seed',-1))!=args.seed: raise ValueError('Defense seed differs from requested seed')
    if method=='no_reference' and int(saved.get('target_semantic_rank',-1))!=0:
        raise ValueError('This is not the no-reference-subspace ablation')
    if method=='hard':
        control=directory/'tacc_control.json'
        if not control.is_file() or json.loads(control.read_text()).get('variant')!='hard':
            raise ValueError('Hard Projection provenance missing; hard_reproject alone is a recovery constraint')
        identity=json.loads(control.read_text())
        if identity.get('checkpoint_sha256')!=sha256(directory/'defense_result.pt') or identity.get('artifact_sha256')!=sha256(artifact_path):
            raise ValueError('Hard Projection checkpoint/artifact changed after the control finished')
        alpha=artifact['alpha'].tolist()
        rank=int(artifact['shared_sink_basis'].shape[1])
        if len(alpha)!=rank or any(abs(float(x)-1)>1e-7 for x in alpha): raise ValueError('Hard Projection must use alpha=1')
        if bool(artifact['projection_validation']['accepted'])!=bool(rank): raise ValueError('Hard Projection gate was not explicitly forced')
    if method in ('no_reference','hard'):
        full_artifact=full_directory/'tsid_v2_artifact.pt'
        if full_artifact.is_file():
            reference=torch_load(full_artifact)
            ignored={'terminal_info','yaml_name','yaml_path','exp_yaml_path','save_path','log','index',
                'checkpoint_load','checkpoint_save','result_file','device','dataset_path','num_workers',
                'pin_memory','non_blocking','frequency_save','target_semantic_rank'}
            different=[key for key in set(saved)&set(reference['args']) if key not in ignored and saved[key]!=reference['args'][key]]
            if different: raise ValueError('Ablation/Full settings differ outside reference handling: '+','.join(sorted(different)))
            if int(artifact['target_label'])!=int(reference['target_label']):
                raise ValueError('Ablation and Full use different localized targets')
            if method=='hard' and artifact['shared_sink_basis'].tolist()!=reference['shared_sink_basis'].tolist():
                raise ValueError('Hard Projection did not retain the original selected Bs')
            if abs(float(saved['ratio'])-float(reference['args']['ratio']))>1e-12:
                raise ValueError('Ablation and Full trusted-data budgets differ')
            left,right=directory/'log/index.txt',full_directory/'log/index.txt'
            if not left.is_file() or not right.is_file() or left.read_text().split()!=right.read_text().split():
                raise ValueError('Ablation and Full did not use the same trusted indices')
    return {'localized_target':int(artifact['target_label']),'variant_verified':True,
        'projection_accepted':artifact['projection_validation']['accepted'],
        'projection_applied':bool(artifact.get('projection_application',{}).get('applied',
            artifact['projection_validation']['accepted'] and saved.get('selective_projection',True)
            and any(float(x)>1e-12 for x in artifact['alpha'].tolist()))),
        'selected_rank':int(artifact['shared_sink_basis'].shape[1]),'artifact_sha256':sha256(artifact_path)}


def csv_write(path,rows):
    if not rows: return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        columns=['dataset','result_file','method','status','ACC_pct','ASR_pct','RA_pct','TACC_pct','delta_TACC_pp',
                 'true_target','target_total','target_correct_count']
        columns+=sorted({k for row in rows for k in row}-set(columns))
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def matched_means(rows,records,methods):
    result=[]
    for dataset in dict.fromkeys(ds for ds,_ in records):
        names=[name for ds,name in records if ds==dataset]
        lookup={(r['result_file'],r['method_key']):r for r in rows if r['dataset']==dataset}
        matched=[name for name in names if all(lookup.get((name,m),{}).get('status')=='complete' for m in methods)]
        for method in methods:
            row={'dataset':dataset,'method':METHODS[method],'matched_attacks':len(matched),'planned_attacks':len(names),
                'status':'complete' if len(matched)==len(names) else 'partial' if matched else 'no_complete_pairs'}
            for metric in ('ACC_pct','ASR_pct','RA_pct','TACC_pct','delta_TACC_pp'):
                values=[lookup[(name,method)].get(metric) for name in matched]
                row[metric]=sum(values)/len(values) if values and all(v is not None for v in values) else None
            result.append(row)
    return result


def evaluate(args):
    import torch
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    records=selection(args)
    output=resolve(args.output_dir)
    try: output.resolve().relative_to((ROOT/'record').resolve())
    except ValueError: pass
    else: raise ValueError('Use an analysis output directory outside record/')
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for dataset,name in records:
        attack_path=ROOT/'record'/name/'attack_result.pt'
        identity={'dataset':dataset,'result_file':name}
        try:
            attack=data_io.load_cpu(torch,attack_path)
            if attack['clean_data']!=dataset: raise ValueError('Selection/checkpoint dataset differs')
            target=infer_target_from_state(attack)
            _,test,bd,transform,_=data_io.prepare_data(torch,attack,args)
            clean_loader=torch.utils.data.DataLoader(CleanImages(test,transform),batch_size=args.batch_size,shuffle=False,num_workers=0)
            bd_loader=torch.utils.data.DataLoader(TriggerImages(bd,test,transform),batch_size=args.batch_size,shuffle=False,num_workers=0)
            attack_hash=sha256(attack_path)
        except (OSError,ValueError,KeyError,RuntimeError,ImportError) as error:
            for method in args.methods:
                rows.append(dict(identity,method=METHODS[method],method_key=method,status='attack_or_data_unavailable',error=str(error)))
            print('UNAVAILABLE '+name+': '+str(error),flush=True)
            csv_write(output/'tacc_results.csv',rows)
            continue
        evaluated={}
        # Baseline is always calculated to define the paired TACC change.
        for method in dict.fromkeys(['no_defense']+args.methods):
            directory=method_directory(name,method,args)
            checkpoint=attack_path if method=='no_defense' else directory/'defense_result.pt'
            row=dict(identity,method=METHODS[method],method_key=method,true_target=target,checkpoint=str(checkpoint))
            cache=output/name/(method+'.json')
            try:
                if not checkpoint.is_file(): raise FileNotFoundError('Saved model missing: '+str(checkpoint))
                evidence=validate_variant(directory,method,attack,method_directory(name,'atisds',args),args) if method!='no_defense' else {}
                protocol={'attack_sha256':attack_hash,'checkpoint_sha256':sha256(checkpoint),'true_target':target,
                    'dataset':dataset,'method':method,'analysis_sha256':sha256(Path(__file__)),
                    'data_io_sha256':sha256(Path(data_io.__file__)),'batch_size':args.batch_size,
                    'dataset_path':args.dataset_path,
                    'model_factory_sha256':sha256(ROOT/'utils/aggregate_block/model_trainer_generate.py'),
                    'transforms_sha256':sha256(ROOT/'utils/aggregate_block/dataset_and_transform_generate.py')}
                if cache.is_file():
                    previous=json.loads(cache.read_text(encoding='utf-8'))
                    if previous['protocol']!=protocol: raise ValueError('Cached evaluation inputs differ; use another --output_dir')
                    row.update(previous['metrics'],status='complete',**evidence)
                    print('REUSE '+name+' | '+METHODS[method],flush=True)
                else:
                    weights=attack if method=='no_defense' else data_io.load_cpu(torch,checkpoint)
                    if (weights['model_name'],weights['num_classes'])!=(attack['model_name'],attack['num_classes']):
                        raise ValueError('Attack/defense architecture or class count differs')
                    model=generate_cls_model(attack['model_name'],attack['num_classes'])
                    model.load_state_dict(normalize_state(weights['model']),strict=True)
                    model.to(args.device)
                    metrics=evaluate_model(torch,model,clean_loader,bd_loader,target,args.device)
                    del model
                    if sha256(checkpoint)!=protocol['checkpoint_sha256']: raise ValueError('Checkpoint changed during evaluation')
                    write_json(cache,{'protocol':protocol,'metrics':metrics,'variant_evidence':evidence,
                        'runtime':{'torch':str(torch.__version__),'device':str(args.device)}})
                    row.update(metrics,status='complete',**evidence)
                    print('%s | %s | ACC %.2f ASR %.2f RA %.2f TACC %.2f%% (%d/%d)'%(
                        name,METHODS[method],metrics['ACC_pct'],metrics['ASR_pct'],metrics['RA_pct'],metrics['TACC_pct'],
                        metrics['target_correct_count'],metrics['target_total']),flush=True)
                if row.get('localized_target') is not None: row['target_localized_correctly']=row['localized_target']==target
                evaluated[method]=row
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
                row.update(status='missing_checkpoint' if isinstance(error,FileNotFoundError) else 'invalid_or_failed',error=str(error))
                print('UNAVAILABLE '+name+' | '+METHODS[method]+': '+str(error),flush=True)
            if method in args.methods: rows.append(row)
        baseline=evaluated.get('no_defense')
        for row in rows:
            if row['result_file']==name and row['status']=='complete':
                row['delta_TACC_pp']=row['TACC_pct']-baseline['TACC_pct'] if baseline else None
        csv_write(output/'tacc_results.csv',rows)
    csv_write(output/'tacc_matched_means.csv',matched_means(rows,records,args.methods))
    write_json(output/'evaluation_status.json',{'selected_methods':args.methods,'planned_records':len(records),
        'rows':len(rows),'complete':sum(r['status']=='complete' for r in rows),
        'true_target_source':'saved poisoned test labels; never the defense localized class',
        'clean_metric_population':'complete clean test set, deterministic test transform',
        'bd_metric_population':'complete saved bd_test, same ASR/RA population as native evaluation',
        'training_performed':False})
    print('Saved: '+str(output/'tacc_results.csv'),flush=True)
    return int(any(r['status']!='complete' for r in rows))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('evaluate','prepare','run-controls','control-worker'))
    parser.add_argument('--job')
    parser.add_argument('--record_list',default='config/analysis/direction_projection_records_24.json')
    parser.add_argument('--datasets',nargs='+',choices=('cifar10','cifar100','tiny'),default=['cifar10','cifar100','tiny'])
    parser.add_argument('--methods',nargs='+',choices=tuple(METHODS),default=list(METHODS))
    parser.add_argument('--full_run',default='full_seed0')
    parser.add_argument('--no_reference_run',default='no_semantic_seed0')
    parser.add_argument('--hard_run',default='hard_projection_seed0')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--dataset_path')
    parser.add_argument('--batch_size',type=int,default=128)
    parser.add_argument('--restart_incomplete',action='store_true',help='Archive only interrupted controls owned by this same job, then restart defense')
    parser.add_argument('--output_dir',default='analysis/output/tacc_preservation/seed0_v1')
    args=parser.parse_args(argv)
    if args.batch_size<1 or args.seed<0 or len(set(args.methods))!=len(args.methods) or \
            any(not safe_name(n) for n in (args.full_run,args.no_reference_run,args.hard_run)):
        parser.error('Invalid batch size, seed, methods or run directories')
    if len({args.full_run,args.no_reference_run,args.hard_run})<3: parser.error('Full and two ablations must have separate directories')
    try:
        os.chdir(str(ROOT))
        if args.action=='evaluate': return evaluate(args)
        from analysis import tacc_preservation_controls as controls
        if args.action=='control-worker':
            if not args.job: parser.error('control-worker requires --job')
            return controls.worker(resolve(args.job))
        return controls.prepare(args,run=args.action=='run-controls')
    except (OSError,ValueError,KeyError,RuntimeError,ImportError) as error:
        print('Target-class preservation failed: '+str(error),file=sys.stderr)
        return 1


if __name__=='__main__': sys.exit(main())
