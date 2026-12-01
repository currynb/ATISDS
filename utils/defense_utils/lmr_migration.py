"""Adapters around the user-provided LMR functions; no oracle target inputs."""
import ast
from contextlib import ExitStack
import copy
import importlib
import json
import math
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
from utils.defense_utils.comparison_io import sha256,torch_load,write_json

ROOT=Path(__file__).resolve().parents[2]
UPSTREAM=Path(__file__).parent/'lmr_upstream'
PACKAGE='utils.defense_utils.lmr_upstream'
META={'cifar10':(10,32,50000),'cifar100':(100,32,50000),'tiny':(200,64,100000),'gtsrb':(43,32,39209)}
_DATA_CACHE={}


def source_cfg(filename):
    tree=ast.parse((UPSTREAM/filename).read_text(encoding='utf-8-sig'))
    for node in tree.body:
        targets=node.targets if isinstance(node,ast.Assign) else [node.target] if isinstance(node,ast.AnnAssign) else []
        if any(isinstance(t,ast.Name) and t.id=='CFG' for t in targets):
            value=node.value
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='dict' and not value.args:
                return {k.arg:ast.literal_eval(k.value) for k in value.keywords}
    raise ValueError('Cannot read the provided source CFG')


def source_hashes():
    manifest=json.loads((UPSTREAM/'source_manifest.json').read_text(encoding='utf-8'))
    for relative,digest in manifest['files'].items():
        if sha256(UPSTREAM/relative)!=digest: raise ValueError('Provided source snapshot changed: '+relative)
    return manifest['files']


def labels_of(raw):
    labels=getattr(raw,'targets',None)
    if labels is None: labels=getattr(raw,'labels',None)
    return [int(x) for x in labels] if labels is not None else [int(raw[i][1]) for i in range(len(raw))]


class IndexedImages:
    def __init__(self,raw,indices,transform,num_classes):
        self.raw,self.indices,self.transform=raw,list(map(int,indices)),transform
        labels=labels_of(raw)
        self.targets=[labels[i] for i in self.indices]
        names=getattr(raw,'classes',None)
        self.classes=list(map(str,names)) if names is not None and len(names)==num_classes else list(map(str,range(num_classes)))
    def __len__(self): return len(self.indices)
    def __getitem__(self,index):
        image,label=self.raw[self.indices[index]][:2]
        return self.transform(image),int(label)


def clean_data(attack,data_root):
    from argparse import Namespace
    from utils.aggregate_block.dataset_and_transform_generate import dataset_and_transform_generate
    dataset=attack['clean_data']
    directory=Path(data_root)
    if directory.name!=dataset: directory/=dataset
    key=(dataset,str(directory.resolve()),tuple(attack['img_size']))
    if key in _DATA_CACHE: return _DATA_CACHE[key]
    args=Namespace(dataset=dataset,dataset_path=str(directory),img_size=attack['img_size'])
    train,train_transform,label_transform,test,test_transform,test_label_transform=dataset_and_transform_generate(args)
    if label_transform is not None or test_label_transform is not None: raise ValueError('Expected integer dataset labels')
    if len(train)!=META[dataset][2]: raise ValueError('Unexpected clean training set length')
    result=train,test,train_transform,test_transform
    _DATA_CACHE[key]=result
    return result


def normalize_state(state):
    result={}
    for key,value in state.items():
        name=key[7:] if key.startswith('module.') else key
        if name in result: raise ValueError('Duplicate classifier state key after module-prefix normalization')
        result[name]=value
    return result


def strict_model(attack):
    import torch
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    model=generate_cls_model(attack['model_name'],attack['num_classes'])
    model.load_state_dict(normalize_state(attack['model']),strict=True)
    return model


def classifier_facade(model):
    """Expose .linear as .fc without registering duplicate modules/state keys."""
    import torch.nn as nn
    candidates=[(name,layer) for name,layer in model.named_modules() if isinstance(layer,nn.Linear)]
    if not candidates: raise ValueError('LMR needs a final linear classifier')
    head_name,head=candidates[-1]
    class Facade(nn.Module):
        def __init__(self): super().__init__(); self.core=model
        @property
        def fc(self): return head
        def forward(self,x): return self.core(x)
        def named_parameters(self,prefix='',recurse=True,**kwargs):
            for name,parameter in self.core.named_parameters(recurse=recurse,**kwargs):
                if name.startswith(head_name+'.'): name='fc'+name[len(head_name):]
                yield (prefix+'.' if prefix else '')+name,parameter
        def state_dict(self,*args,**kwargs): return self.core.state_dict(*args,**kwargs)
        def load_state_dict(self,state,strict=True,**kwargs):
            return self.core.load_state_dict(normalize_state(state),strict=True,**kwargs)
    return Facade(),head_name


def locate_target(attack,images,labels,cfg,device):
    """Execute the original RNP step function on a copy, then discard that copy."""
    import torch
    module=importlib.import_module(PACKAGE+'.LMR_backdoor_localization')
    captured={}
    def factory(num_classes=10): return strict_model(attack)
    def load_strict(model,path):
        model.load_state_dict(normalize_state(attack['model']),strict=True)
    def capture_mean(model,x):
        model.eval()
        with torch.no_grad(): probabilities=torch.softmax(model(x),dim=1).mean(0)
        if not torch.isfinite(probabilities).all(): raise ValueError('Locator produced nonfinite probabilities')
        captured['mean_probabilities']=probabilities.cpu().tolist()
        return int(probabilities.argmax().item())
    module.set_seed(int(cfg['SEED']))
    if str(device).startswith('cuda'): torch.backends.cudnn.benchmark=True
    with ExitStack() as stack:
        stack.enter_context(patch.object(module,'CFG',cfg))
        stack.enter_context(patch.object(module,'CIFARResNet18',side_effect=factory))
        stack.enter_context(patch.object(module,'load_ckpt_flex',side_effect=load_strict))
        stack.enter_context(patch.object(module,'mean_softmax_argmax',side_effect=capture_mean))
        result=module.rnp_step1to5_for_ckpt('original_attack_checkpoint',images,labels,torch.device(device))
    for key in ('acc_init','acc_end','neg_ce'):
        if result[key] is not None and not math.isfinite(float(result[key])): raise ValueError('Nonfinite localization statistic')
    probabilities=captured['mean_probabilities']
    ranking=sorted(range(len(probabilities)),key=lambda c:probabilities[c],reverse=True)
    return {'predicted_target':int(result['y_t']),'steps':result['steps'],'acc_init':result['acc_init'],
        'acc_end':result['acc_end'],'negative_ce_last':result['neg_ce'],**captured,
        'top3':ranking[:3],'probability_margin':probabilities[ranking[0]]-probabilities[ranking[1]],
        'threshold_reached':float(result['acc_end'])<=float(cfg['CA_MIN']),
        'model_used_for_purification':'reload original attack weights, never this unlearned copy',
        'BN_semantics':'source preserved: model.train() in each ascent iteration re-enables BN training'}


def clean_diagnostic(model,loader,num_classes,device):
    import torch
    correct=np.zeros(num_classes,dtype=np.int64)
    totals=np.zeros(num_classes,dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for images,labels in loader:
            predicted=model(images.to(device)).argmax(1).cpu().numpy()
            y=labels.numpy()
            totals+=np.bincount(y,minlength=num_classes)
            correct+=np.bincount(y[predicted==y],minlength=num_classes)
    per=np.divide(100*correct,totals,out=np.full(num_classes,np.nan),where=totals>0)
    return 100*int(correct.sum())/int(totals.sum()),per.tolist()


def purify_model(model,train_set,reserved_eval,cfg,output,device):
    """Source pipeline only sees trusted clean inputs. It cannot access bd_test."""
    import torch
    from torch.utils.data import DataLoader
    if str(device).startswith('cuda') and torch.cuda.device_count()!=1:
        raise ValueError('Use the suite launcher to expose exactly one requested GPU to the source pipeline')
    if str(device)=='cpu' and torch.cuda.is_available():
        raise ValueError('CPU source execution requires the suite launcher CPU environment')
    module=importlib.import_module(PACKAGE+'.lmr_defense.pipeline')
    facade,head_name=classifier_facade(model)
    output.mkdir(parents=True,exist_ok=True)
    input_weights=output/'input_model.pth'
    torch.save({'model_state':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}},input_weights)
    cfg=copy.deepcopy(cfg)
    cfg.update(CKPT_PATH=str(input_weights),SAVE_DIR=str(output),ASR_EARLY_SWITCH=False,
        PHASE1_UNLEARN_EPOCHS=int(cfg['PHASE1_UNLEARN_EPOCHS']),THEORY_PER_EPOCH=False)
    loader=DataLoader(reserved_eval,batch_size=cfg['BATCH_SIZE'],shuffle=False,num_workers=cfg['NUM_WORKERS'])
    indices={}
    original_sampler=module.build_subset_indices_by_class_cifar
    def sampling(dataset,per_class,seed,num_classes):
        result=original_sampler(dataset,per_class,seed,num_classes)
        key='phase1' if per_class==cfg['PHASE1_SAMPLES_PER_CLASS'] and 'phase1' not in indices else 'phase2'
        indices[key]=[int(train_set.indices[i]) for i in result]
        if len(result)<cfg['BATCH_SIZE'] and key=='phase1': raise ValueError('Phase-1 drop_last would make its loader empty; lower the defense batch size')
        return result
    def loaders(*args,**kwargs): return None,loader,train_set,reserved_eval
    def model_factory(variant,num_classes):
        if num_classes!=facade.fc.out_features: raise ValueError('Classifier output class count differs')
        return facade
    def diagnostic(model,ignored_loader,target,patch_size,num_classes,actual_device,add_patch_fn):
        clean,per=clean_diagnostic(model,loader,num_classes,actual_device)
        # NaN means deliberately unmeasured, not zero attack success. The source
        # early-switch branch is disabled; only its final epoch is exported.
        return clean,float('nan'),float('nan'),per,[float('nan')]*num_classes,{}
    def forbidden_trigger(*args,**kwargs): raise RuntimeError('Synthetic/real trigger access is forbidden during LMR fitting')
    def print_source(*args,**kwargs):
        text=' '.join(map(str,args))
        text=text.replace('[Data] CIFAR-10','[Data] '+str(cfg['DATASET']))
        if text.startswith('[Plot] saved:'): text='Diagnostic plots disabled; final benchmark metrics are evaluated separately.'
        print('[LMR trusted-clean diagnostic] '+text,**kwargs)
    with ExitStack() as stack:
        for name,replacement in {'CFG':cfg,'build_loaders_cifar10':loaders,'build_cifar_resnet':model_factory,
            'build_subset_indices_by_class_cifar':sampling,'evaluate_metrics_badnets_detailed':diagnostic,
            'add_patch_normed':forbidden_trigger,'setup_plot_style':lambda:None,
            'run_and_save_theory':lambda *a,**k:None,'plot_per_class_curves':lambda *a,**k:None}.items():
            stack.enter_context(patch.object(module,name,replacement))
        stack.enter_context(patch.object(module,'print',print_source,create=True))
        module.main()
    state=torch_load(output/'weights_only.pth')['model_state']
    if any(not torch.isfinite(value).all().item() for value in state.values()):
        raise ValueError('Source LMR produced nonfinite final weights')
    return {k:v.detach().cpu().clone() for k,v in state.items()},{
        'head_name':head_name,'selected_epoch':int(cfg['EPOCHS']),'checkpoint_selection':'last_epoch',
        'phase_indices':indices,'phase_counts':{k:len(v) for k,v in indices.items()},
        'mask_data_source':'entire reserved clean TRAIN subset; deterministic transform',
        'trigger_asr_used_for_switch':False,'test_data_used_for_mask_or_training':False,
        'source_default_zero_pct_mask':'preserved max(1, round(pct*D)); pct=0 still masks one channel',
        'training_log_population':'trusted clean diagnostic; triggered metrics intentionally NaN'}


def evaluate_final(model,attack,test,transform,batch_size,device):
    """The first place defense execution accesses real triggers/true target."""
    import torch
    from utils.bd_dataset_v2 import prepro_cls_DatasetBD_v2
    from utils.defense_utils.rq2_target_metrics import infer_target_from_state
    true_target=infer_target_from_state(attack)
    bd=prepro_cls_DatasetBD_v2(test)
    bd.set_state(copy.deepcopy(attack['bd_test']))
    bd.getitem_all,bd.getitem_all_switch=True,False
    for entry in bd.bd_data_container.data_dict.values():
        if isinstance(entry,dict) and 'path' in entry and not Path(entry['path']).is_file():
            parts=str(entry['path']).replace('\\','/').split('/')
            if 'record' in parts: entry['path']=str(ROOT.joinpath(*parts[parts.index('record'):]))
    class TriggerImages:
        def __len__(self): return len(bd)
        def __getitem__(self,index):
            image,label,original_index,_,original_label=bd[index]
            if int(test[int(original_index)][1])!=int(original_label): raise ValueError('Trigger/clean original labels disagree')
            return transform(image),int(label),int(original_label)
    clean_loader=torch.utils.data.DataLoader(IndexedImages(test,range(len(test)),transform,attack['num_classes']),
        batch_size=batch_size,shuffle=False,num_workers=0)
    bd_loader=torch.utils.data.DataLoader(TriggerImages(),batch_size=batch_size,shuffle=False,num_workers=0)
    n=correct=nt=ct=nb=asr=ra=0
    model.eval().to(device)
    with torch.no_grad():
        for images,labels in clean_loader:
            predicted=model(images.to(device)).argmax(1).cpu()
            n+=len(labels); correct+=int((predicted==labels).sum())
            mask=labels==true_target
            nt+=int(mask.sum()); ct+=int(((predicted==labels)&mask).sum())
        for images,labels,original in bd_loader:
            predicted=model(images.to(device)).argmax(1).cpu()
            nb+=len(labels); asr+=int((predicted==labels).sum()); ra+=int((predicted==original).sum())
    if not n or not nb or not nt: raise ValueError('Missing clean/triggered/true-target evaluation examples')
    return {'ACC_pct':100*correct/n,'ASR_pct':100*asr/nb,'RA_pct':100*ra/nb,'TACC_pct':100*ct/nt,
        'clean_total':n,'bd_total':nb,'target_correct_count':ct,'target_total':nt,'true_target':true_target}
