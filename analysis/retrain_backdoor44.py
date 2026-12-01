"""Train eleven native attacks on four datasets, without replacing old models."""

import argparse
import csv
from datetime import datetime,timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import re
import runpy
import shlex
import subprocess
import sys
from unittest.mock import patch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.defense_utils.comparison_io import sha256,torch_load,write_json

ATTACKS=('adaptive_blend','adaptive_patch','badnet','bpp','blended','lf','ssba','wanet','inputaware','refool','blind')
META={'cifar10':(10,32,50000,10000),'gtsrb':(43,32,39209,12630),
      'cifar100':(100,32,50000,10000),'tiny':(200,64,100000,10000)}


def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path


def portable(path):
    try: return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError: return str(Path(path).resolve())


def output_root(args):
    return ROOT/'analysis/output/retrain44'/('seed%d_%s'%(args.seed,args.tag))


def result_name(dataset,attack,args):
    return '%s_%s_%s_seed%d_%s'%(attack,dataset,args.model,args.seed,args.tag)


def ssba_root(dataset,args):
    return ROOT/'resource/retrain44/ssba'/('%s_seed%d_e%d'%(dataset,args.seed,args.ssba_epochs))


def load_yaml(path):
    result=yaml.safe_load(resolve(path).read_text(encoding='utf-8'))
    if not isinstance(result,dict): raise ValueError('YAML must be a mapping: '+str(path))
    return result


def make_config(dataset,attack,args):
    config=load_yaml('config/attack/prototype/%s.yaml'%dataset)
    config.update(load_yaml('config/attack/%s/default.yaml'%attack))
    config.update(dataset=dataset,dataset_path=args.data_root,model=args.model,device=args.device,
                  random_seed=args.seed,batch_size=args.batch_size,num_workers=args.num_workers,
                  attack_label_trans='all2one',attack_target=args.attack_target,pratio=args.pratio)
    if args.epochs is not None: config['epochs']=args.epochs
    if args.lr is not None:
        config['lr']=args.lr
        if attack=='inputaware': config['lr_C']=args.lr
    if args.overrides:
        overrides=load_yaml(args.overrides)
        extra={}
        for group in ('all',dataset): extra.update(overrides.get(group,{}).get(attack,{}) or {})
        protected={'dataset','model','device','dataset_path','save_folder_name','save_path','load_path',
                   'checkpoint_load','random_seed','num_classes','img_size'}
        if protected & set(extra): raise ValueError('Protected training fields in overrides: '+str(sorted(protected & set(extra))))
        config.update(extra)
    config['cos_t_max']=int(config['epochs'])
    static='resource/retrain44/static'
    if attack=='badnet': config['patch_mask_path']=static+'/badnet/trigger_image.png'
    if attack=='blended': config['attack_trigger_img_path']=static+'/blended/hello_kitty.jpeg'
    if attack=='adaptive_blend': config['attack_trigger_img_path']=static+'/adaptive_blend/hello_kitty.png'
    if attack=='adaptive_patch': config['trigger_dir']=static+'/adaptive_patch'
    if attack=='lf': config['lowFrequencyPatternPath']=static+'/lf/%s_%s_0_255.npy'%(dataset,args.model)
    if attack=='ssba':
        folder=ssba_root(dataset,args)
        config['attack_train_replace_imgs_path']=portable(folder/'train.npy')
        config['attack_test_replace_imgs_path']=portable(folder/'test.npy')
        config['ssba_provenance']=portable(folder/'manifest.json')
    for key in ('save_path','load_path','yaml_path','bd_yaml_path','terminal_info'):
        config.pop(key,None)
    if not 0<=int(config['attack_target'])<META[dataset][0] or not 0<float(config['pratio'])<1:
        raise ValueError('Invalid attack target/poisoning ratio')
    if int(config['epochs'])<=0: raise ValueError('epochs must be positive')
    return config


def fixed_json(path,value):
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=value:
        raise ValueError('Existing experiment differs; choose another --tag: '+str(path))
    if not path.exists(): write_json(path,value)


def plan(args):
    records=[]
    for dataset in args.datasets:
        for attack in args.attacks:
            name=result_name(dataset,attack,args)
            config=make_config(dataset,attack,args)
            path=output_root(args)/'configs'/(name+'.yaml')
            if path.exists() and load_yaml(path)!=config:
                raise ValueError('Existing configuration differs; choose another --tag: '+str(path))
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists(): path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
            records.append({'dataset':dataset,'attack':attack,'result_file':name,'model':args.model,
                'seed':args.seed,'config':portable(path),'epochs':config['epochs'],
                'attack_target':config['attack_target'],'pratio':None if attack=='blind' else config['pratio'],
                'poison_rule':'native_blind_dual_loss' if attack=='blind' else 'native_poison_and_cover_rule'})
    manifest=output_root(args)/'records.json'
    previous=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else []
    by_name={r['result_file']:r for r in previous}
    for record in records:
        old=by_name.get(record['result_file'])
        if old is not None and old!=record: raise ValueError('Record changed; choose another --tag')
        by_name[record['result_file']]=record
    write_json(manifest,list(by_name.values()))
    selection={dataset:[r['result_file'] for r in by_name.values() if r['dataset']==dataset]
               for dataset in META if any(r['dataset']==dataset for r in by_name.values())}
    write_json(output_root(args)/'trained_records.json',selection)
    for record in records:
        print('PLAN %s | %s | %d epochs | record/%s/attack_result.pt'%
              (record['dataset'],record['attack'],record['epochs'],record['result_file']),flush=True)
    return records


def resource_fingerprints(config,dataset):
    import numpy as np
    from PIL import Image
    fingerprints={}
    def add_file(value):
        path=resolve(value)
        if not path.is_file(): raise FileNotFoundError('Required attack resource missing: '+str(path))
        fingerprints[portable(path)]=sha256(path)
        return path
    for key in ('patch_mask_path','attack_trigger_img_path'):
        if config.get(key):
            with Image.open(add_file(config[key])) as image: image.verify()
    if config.get('trigger_dir'):
        names=config['attack_train_trigger_names']+config['attack_test_trigger_names']
        for name in sorted(set(names)):
            with Image.open(add_file(Path(config['trigger_dir'])/name)) as image: image.verify()
        for key in ('attack_train_mask_paths','attack_test_mask_paths'):
            for name in config.get(key,[]) or []:
                if name and str(name).lower() not in ('none','null','-'): add_file(name)
    if config.get('lowFrequencyPatternPath'):
        array=np.load(str(add_file(config['lowFrequencyPatternPath'])),mmap_mode='r')
        size=META[dataset][1]
        if array.shape not in ((size,size,3),(1,size,size,3),(size,size)) or not np.isfinite(array).all() or not np.any(array):
            raise ValueError('LF pattern shape/finite/nonzero check failed')
    if config.get('r_adv_img_folder_path'):
        folder=resolve(config['r_adv_img_folder_path'])
        if not folder.is_dir(): raise FileNotFoundError('Refool reflection directory missing: '+str(folder))
        files=sorted(folder.iterdir())
        if not files: raise ValueError('Refool reflection folder is empty')
        for path in files:
            if not path.is_file(): raise ValueError('Refool reflection folder must contain images only: '+str(path))
            with Image.open(path) as image: image.verify()
            add_file(path)
    if config.get('ssba_provenance'):
        provenance=add_file(config['ssba_provenance'])
        info=json.loads(provenance.read_text(encoding='utf-8'))
        if info.get('generator')!='trained_stegastamp_encoder' or info.get('dataset')!=dataset:
            raise ValueError('SSBA requires trained-encoder provenance; random-noise arrays are not accepted')
        if not info.get('decoder_validation_passed'):
            raise ValueError('SSBA fingerprint decoder validation failed; train the encoder longer')
        if info.get('data_source')!=portable(resolve(config.get('dataset_path','./data'))/dataset):
            raise ValueError('SSBA arrays belong to another clean dataset path')
        size=META[dataset][1]
        for split,key,count in (('train','attack_train_replace_imgs_path',META[dataset][2]),
                                ('test','attack_test_replace_imgs_path',META[dataset][3])):
            path=add_file(config[key])
            array=np.load(str(path),mmap_mode='r')
            if array.shape!=(count,size,size,3) or array.dtype!=np.uint8:
                raise ValueError('SSBA %s array shape/dtype differs'%split)
            if info['arrays'][split]['sha256']!=fingerprints[portable(path)]:
                raise ValueError('SSBA arrays do not match encoder provenance')
    return fingerprints


def source_hashes(attack):
    files={'analysis/retrain_backdoor44.py','analysis/retrain_ssba_resources.py',
           'attack/%s.py'%attack,'attack/badnet.py','attack/prototype.py','attack/adaptive_common.py',
           'utils/aggregate_block/dataset_and_transform_generate.py','utils/aggregate_block/bd_attack_generate.py',
           'utils/aggregate_block/train_settings_generate.py','utils/trainer_cls.py','models/preact_resnet.py'}
    return {name:sha256(ROOT/name) for name in sorted(files)}


def check_resources(records):
    for record in records:
        resource_fingerprints(load_yaml(record['config']),record['dataset'])
        print('RESOURCES READY '+record['result_file'],flush=True)


def check(records,args,resources=True):
    modules=['torch','torchvision','numpy','PIL','yaml','cv2','scipy','matplotlib','tqdm']
    if 'bpp' in args.attacks: modules.append('numba')
    missing=[name for name in modules
             if importlib.util.find_spec(name) is None]
    if missing: raise ImportError('Missing runtime modules: '+', '.join(missing))
    if args.prepare_resources and 'ssba' in args.attacks:
        needs_encoder=any(not (ssba_root(dataset,args)/'manifest.json').exists() for dataset in args.datasets)
        if needs_encoder:
            extras=[name for name in ('tensorboardX','bchlib') if importlib.util.find_spec(name) is None]
            if extras: raise ImportError('SSBA preparation needs these extras: '+', '.join(extras))
    import torch
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('Requested CUDA device is unavailable')
    from analysis.retrain_ssba_resources import datasets
    for dataset in args.datasets:
        train,test=datasets(dataset,args.data_root)
        expected=META[dataset][2:]
        if (len(train),len(test))!=expected:
            raise ValueError('Dataset split counts differ: %s expected %s found %s'%(dataset,expected,(len(train),len(test))))
        print('DATA READY %s | train=%d test=%d classes=%d'%(dataset,len(train),len(test),META[dataset][0]),flush=True)
        del train,test
        model=generate_cls_model(args.model,META[dataset][0],image_size=META[dataset][1]).to(args.device).eval()
        with torch.no_grad():
            logits=model(torch.zeros(2,3,META[dataset][1],META[dataset][1],device=args.device))
        if tuple(logits.shape)!=(2,META[dataset][0]): raise ValueError('Model output shape differs for '+dataset)
        del logits,model
        if args.device.startswith('cuda'): torch.cuda.empty_cache()
    if resources: check_resources(records)


def command(record,job):
    return [sys.executable,'analysis/retrain_backdoor44.py','worker','--job',portable(job)]


def final_metrics(directory):
    path=directory/'attack_df.csv'
    if not path.is_file(): raise FileNotFoundError('Final native attack metrics missing: '+str(path))
    with path.open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
    if not rows: raise ValueError('Empty attack metrics')
    row=rows[-1]
    values={key:float(row['test_'+key]) for key in ('acc','asr','ra')}
    if any(not math.isfinite(v) or not 0<=v<=1 for v in values.values()): raise ValueError('Invalid final attack metrics')
    return values


def verify_finished(record,directory):
    path=directory/'attack_result.pt'
    if not path.is_file(): return False
    raw=torch_load(path)
    classes,size,_,_=META[record['dataset']]
    if (raw.get('clean_data'),raw.get('model_name'),raw.get('num_classes'),tuple(raw.get('img_size',())))!=(record['dataset'],record['model'],classes,(size,size,3)):
        raise ValueError('Saved attack checkpoint metadata differs: '+str(path))
    if not isinstance(raw.get('model'),dict) or not raw['model']: raise ValueError('Empty saved model')
    del raw
    saved=torch_load(directory/'info.pickle')
    expected=load_yaml(record['config'])
    for key in ('dataset','model','random_seed','epochs','batch_size','attack_target'):
        if saved.get(key)!=expected.get(key): raise ValueError('Saved native arguments differ in '+key)
    final_metrics(directory)
    return True


def archive_interrupted(directory,record):
    parent=(ROOT/'record').resolve()
    if directory.is_symlink() or directory.resolve().parent!=parent or directory.name!=record['result_file']:
        raise ValueError('Unsafe interrupted training path')
    archive=ROOT/'record/_interrupted_retrain44'
    if archive.is_symlink() or archive.resolve().parent!=parent: raise ValueError('Unsafe archive parent')
    archive.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target=archive/(directory.name+'_'+stamp)
    if target.resolve().parent!=archive.resolve() or target.exists(): raise ValueError('Unsafe archive destination')
    directory.rename(target)
    print('ARCHIVED interrupted training: '+str(target),flush=True)


def execute(record,args):
    config=load_yaml(record['config'])
    protocol={'record':record,'config_sha256':sha256(resolve(record['config'])),
              'sources':source_hashes(record['attack']),'resources':resource_fingerprints(config,record['dataset'])}
    job=output_root(args)/'jobs'/(record['result_file']+'.json')
    fixed_json(job,protocol)
    state=job.with_suffix('.state.json')
    old=json.loads(state.read_text(encoding='utf-8')) if state.exists() else None
    directory=ROOT/'record'/record['result_file']
    if directory.exists():
        if not old or old.get('job_sha256')!=sha256(job):
            raise ValueError('Existing output has no matching training protocol; preserving: '+str(directory))
        try: finished=verify_finished(record,directory)
        except (EOFError,pickle.UnpicklingError,FileNotFoundError): finished=False
        if finished:
            write_json(state,{'status':'complete','job_sha256':sha256(job)})
            print('REUSE complete: '+str(directory),flush=True)
            return
        if not args.restart_incomplete:
            raise FileExistsError('Interrupted training preserved; add --restart_incomplete to archive and restart this model: '+str(directory))
        archive_interrupted(directory,record)
    write_json(state,{'status':'started','job_sha256':sha256(job)})
    value=command(record,job)
    print('RUN '+shlex.join(value),flush=True)
    subprocess.run(value,cwd=str(ROOT),check=True)
    if not verify_finished(record,directory): raise RuntimeError('Native attack did not save final checkpoint')
    write_json(state,{'status':'complete','job_sha256':sha256(job)})


def worker(job_path):
    job=json.loads(resolve(job_path).read_text(encoding='utf-8'))
    record=job['record']
    config=resolve(record['config'])
    if sha256(config)!=job['config_sha256'] or source_hashes(record['attack'])!=job['sources']:
        raise ValueError('Training source/config changed after planning')
    if resource_fingerprints(load_yaml(config),record['dataset'])!=job['resources']:
        raise ValueError('Training resources changed')
    directory=ROOT/'record'/record['result_file']
    if directory.exists(): raise FileExistsError('Worker requires a fresh output folder')
    os.chdir(str(ROOT))
    argv=['attack/%s.py'%record['attack'],'--yaml_path',portable(config),'--bd_yaml_path',portable(config),
          '--save_folder_name',record['result_file']]
    sys.argv=argv
    if record['attack']=='blind':
        # Native helper uses a class called Cifar10Task for all supported datasets.
        # Fix its trigger normalization without editing the original source.
        from attack.blind import Blind,Cifar10Task
        from utils.aggregate_block.dataset_and_transform_generate import get_dataset_normalization
        Cifar10Task.normalize=get_dataset_normalization(record['dataset'])
        attack=Blind()
        parser=attack.set_bd_args(attack.set_args(argparse.ArgumentParser()))
        args=parser.parse_args(argv[1:])
        attack.add_bd_yaml_to_args(args)
        attack.add_yaml_to_args(args)
        args=attack.process_args(args)
        attack.prepare(args)
        attack.stage1_non_training_data_prepare()
        attack.stage2_training()
    elif record['attack']=='refool':
        reflection=resolve(load_yaml(config)['r_adv_img_folder_path']).resolve()
        original=os.listdir
        def ordered(path):
            names=original(path)
            return sorted(names) if Path(path).resolve()==reflection else names
        with patch('os.listdir',side_effect=ordered):
            runpy.run_path(str(ROOT/argv[0]),run_name='__main__')
    else:
        runpy.run_path(str(ROOT/argv[0]),run_name='__main__')


def report(records,args):
    rows=[]
    missing=[]
    for record in records:
        directory=ROOT/'record'/record['result_file']
        if not (directory/'attack_result.pt').is_file():
            missing.append(record['result_file'])
            continue
        verify_finished(record,directory)
        values=final_metrics(directory)
        rows.append(dict(record,**{key.upper()+'_pct':100*value for key,value in values.items()}))
    output=output_root(args)
    write_json(output/'attack_results.json',{'rows':rows,'missing':missing,
        'metrics':'last native training epoch; no defense applied'})
    with (output/'attack_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        if rows:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('REPORT trained=%d pending=%d | %s'%(len(rows),len(missing),output/'attack_results.csv'),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','check','run','report','worker'))
    parser.add_argument('--datasets',nargs='+',choices=tuple(META),default=list(META))
    parser.add_argument('--attacks',nargs='+',choices=ATTACKS,default=list(ATTACKS))
    parser.add_argument('--model',default='preactresnet18')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--tag',default='retrain_v1')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data_root',default='./data')
    parser.add_argument('--batch_size',type=int,default=64)
    parser.add_argument('--num_workers',type=int,default=4)
    parser.add_argument('--attack_target',type=int,default=0)
    parser.add_argument('--pratio',type=float,default=.1)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--lr',type=float)
    parser.add_argument('--overrides')
    parser.add_argument('--prepare_resources',action='store_true')
    parser.add_argument('--ssba_epochs',type=int,default=20)
    parser.add_argument('--ssba_batch_size',type=int,default=16)
    parser.add_argument('--restart_incomplete',action='store_true')
    parser.add_argument('--job')
    args=parser.parse_args(argv)
    if (not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',args.tag) or
        not re.fullmatch(r'[A-Za-z0-9_]+',args.model) or args.seed<0 or args.batch_size<2 or
        args.num_workers<0 or not 0<args.pratio<1 or args.ssba_epochs<10 or args.ssba_epochs%10 or
        args.ssba_batch_size<2 or (args.epochs is not None and args.epochs<=0) or
        (args.lr is not None and (not math.isfinite(args.lr) or args.lr<=0)) or
        len(set(args.datasets))!=len(args.datasets) or len(set(args.attacks))!=len(args.attacks)):
        parser.error('Invalid training parameters/tag')
    os.chdir(str(ROOT))
    try:
        if args.action=='worker':
            if not args.job: raise ValueError('worker requires --job')
            worker(args.job)
            return 0
        records=plan(args)
        if args.action=='plan': return 0
        if args.action=='report':
            report(records,args)
            return 0
        if args.action=='run' and args.prepare_resources and 'ssba' in args.attacks:
            check(records,args,resources=False)
            check_resources([record for record in records if record['attack']!='ssba'])
            for dataset in args.datasets:
                value=[sys.executable,'analysis/retrain_ssba_resources.py','--dataset',dataset,
                    '--data_root',args.data_root,'--output_dir',portable(ssba_root(dataset,args)),
                    '--seed',str(args.seed),'--epochs',str(args.ssba_epochs),
                    '--batch_size',str(args.ssba_batch_size),'--device',args.device]
                if args.restart_incomplete: value.append('--restart_incomplete')
                subprocess.run(value,cwd=str(ROOT),check=True)
            check_resources([record for record in records if record['attack']=='ssba'])
        else:
            check(records,args)
        if args.action=='run':
            for record in records: execute(record,args)
            report(records,args)
    except (OSError,ValueError,KeyError,RuntimeError,ImportError,subprocess.CalledProcessError) as error:
        parser.exit(1,'Backdoor training suite failed: %s\n'%error)
    return 0


if __name__=='__main__': sys.exit(main())
