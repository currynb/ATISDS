"""Run target-only experiments on the generated 4 x 11 checkpoint manifest."""
import argparse
from collections import defaultdict
import json
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import paper


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('run','report'))
    p.add_argument('--method',choices=('atisds','lmr','ulrl','htell_noise'),default='atisds')
    p.add_argument('--records',default='analysis/output/paper/paper_v1/localization/records.json')
    p.add_argument('--ratio',type=float,default=.05)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--tag',default='paper_targets_v1')
    args=p.parse_args(argv)
    if not 0<args.ratio<=1 or args.seed<0 or not args.tag.replace('_','').replace('-','').isalnum():p.error('Invalid ratio/seed/tag')
    records=json.loads((ROOT/args.records).read_text())
    output=ROOT/'analysis/output/paper_targets'/args.tag
    source_files={'atisds':['defense/atisds_target.py','defense/htell_tsid_robust_target.py','config/defense/tsid/config.yaml'],
                  'htell_noise':['defense/htell.py','config/defense/htell/config.yaml'],
                  'lmr':['analysis/lmr_source_suite.py','utils/defense_utils/lmr_migration.py'],
                  'ulrl':['analysis/ulrl_target_44.py','utils/defense_utils/ulrl_target_only.py']}[args.method]
    protocol={'records':records,'method':args.method,'ratio':args.ratio,'seed':args.seed,
              'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'method_sources':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_files}}
    protocol_path=output/(args.method+'_protocol.json')
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise ValueError('Target protocol differs; choose a new --tag')
    paper.dump(protocol_path,protocol)
    indices={ds:str(paper.index_file({'dataset':ds,'ratio':args.ratio,'seed':args.seed},output).relative_to(ROOT)) for ds in records}
    index_manifest=output/'trusted_indices.json';paper.dump(index_manifest,indices)
    label='seed%d_r%s_%s'%(args.seed,('%g'%args.ratio).replace('.','p'),args.tag)
    if args.action=='run' and args.method in ('lmr','ulrl'):
        script,action,manifest_flag=('analysis/lmr_source_suite.py','localize','--localization_records') if args.method=='lmr' else ('analysis/ulrl_target_44.py','run','--record_list')
        command=[sys.executable,script,action,manifest_flag,args.records,'--seed',str(args.seed),'--ratio',str(args.ratio),
                 '--device',args.device,'--tag',args.tag,'--trusted_index_manifest',str(index_manifest.relative_to(ROOT))]
        if args.method=='ulrl':command.append('--no_reuse_existing')
        subprocess.run(command,cwd=ROOT,check=True)
    rows=[]
    from utils.defense_utils.comparison_io import torch_load,sha256
    from utils.defense_utils.rq2_target_metrics import infer_target_from_state
    for dataset,names in records.items():
        for name in names:
            record=ROOT/'record'/name
            method_dir='lmr_source' if args.method=='lmr' else 'ulrl' if args.method=='ulrl' else args.method
            prediction=record/'detection'/method_dir/(label if args.method in ('lmr','ulrl') else args.tag)/'prediction.json'
            if args.action=='run' and args.method in ('atisds','htell_noise') and not prediction.exists():
                source=ROOT/('config/defense/tsid/config.yaml' if args.method=='atisds' else 'config/defense/htell/config.yaml')
                cfg=yaml.safe_load(source.read_text())
                cfg.update(dataset=dataset,model='preactresnet18',random_seed=args.seed,ratio=args.ratio,
                           index=indices[dataset],device=args.device,target_label=-1)
                if args.method=='htell_noise':cfg.update(htell_feature_source='noise',validate_clean=False)
                cfgpath=output/'configs'/name/(args.tag+'_'+args.method+'.yaml')
                cfgpath.parent.mkdir(parents=True,exist_ok=True);cfgpath.write_text(yaml.safe_dump(cfg))
                command=[sys.executable,'defense/atisds_target.py' if args.method=='atisds' else 'defense/htell.py',
                         '--result_file',name,'--yaml_path',str(source.relative_to(ROOT)),
                         '--exp_yaml_path',str(cfgpath.relative_to(ROOT))]
                if args.method=='atisds':command+=['--output_json',str(prediction)]
                subprocess.run(command,cwd=ROOT,check=True)
                if args.method=='htell_noise':
                    native=record/'defense/htell'/cfgpath.stem/'htell_summary.json'
                    saved=json.loads(native.read_text())
                    paper.dump(prediction,{'method':'HTell noise adapter (historical source unverified)',
                        'predicted_target':saved['localized_target_class'],'attack_sha256':sha256(record/'attack_result.pt'),
                        'seed':args.seed,'ratio':args.ratio})
            row={'dataset':dataset,'result_file':name,'method':args.method,'status':'missing'}
            if prediction.exists():
                saved=json.loads(prediction.read_text())
                if saved['attack_sha256']!=sha256(record/'attack_result.pt'):raise ValueError('Original attack changed: '+name)
                # Ground truth first enters this reporting step.
                target=infer_target_from_state(torch_load(record/'attack_result.pt'))
                if args.method=='ulrl':
                    candidates=saved['neuron_indices']
                    row.update(candidates=candidates,predicted_target=candidates[0] if len(candidates)==1 else None,
                               correct=len(candidates)==1 and candidates[0]==target,set_hit=target in candidates)
                else:row.update(predicted_target=saved['predicted_target'],correct=saved['predicted_target']==target)
                row.update(status='complete',true_target=target)
            rows.append(row)
    paper.dump(output/(args.method+'_results.json'),rows)
    grouped=defaultdict(list)
    for row in rows:grouped[row['dataset']].append(row)
    summary=[]
    for dataset,group in grouped.items():
        complete=[r for r in group if r['status']=='complete']
        summary.append({'dataset':dataset,'planned':len(group),'completed':len(complete),
                        'metric':'unique localization success' if args.method=='ulrl' else 'top1_accuracy',
                        'accuracy_pct':100*sum(r['correct'] for r in complete)/len(group) if len(complete)==len(group) else None})
    paper.dump(output/(args.method+'_accuracy.json'),summary)
    for suffix,items in (('results',rows),('accuracy',summary)):
        with (output/(args.method+'_'+suffix+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
            writer.writeheader();writer.writerows(items)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
