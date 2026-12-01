"""Run the paper's existing baseline adapters on generated attack checkpoints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import paper


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('plan','run'))
    p.add_argument('--methods',nargs='+',choices=('ft','anp','nad','npd','ulrl','lmr','mcr','pgbd'),default=['ft','anp','nad','npd','ulrl','lmr','mcr','pgbd'])
    p.add_argument('--records',default='analysis/output/paper/paper_v1/main/records.json')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--ratio',type=float,default=.05)
    p.add_argument('--tag',default='paper_baselines_v1')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--attack_target',type=int,default=0,help='Oracle target for PGBD only; never passed to ATISDS')
    args=p.parse_args(argv)
    if not 0<args.ratio<=1 or args.seed<0 or not args.tag.replace('_','').replace('-','').isalnum():p.error('Invalid ratio/seed/tag')
    records=json.loads((ROOT/args.records).read_text())
    output=ROOT/'analysis/output/paper_baselines'/args.tag
    commands=[]
    manifest={}
    for dataset,names in records.items():
        index=paper.index_file({'dataset':dataset,'seed':args.seed,'ratio':args.ratio},output)
        manifest[dataset]=str(index.relative_to(ROOT))
        for name in names:
            for method in args.methods:
                if method=='lmr':continue
                source=ROOT/'config/defense'/method/(dataset+'.yaml')
                if not source.exists():source=source.with_name('config.yaml')
                defaults=yaml.safe_load((ROOT/'config/defense'/method/'config.yaml').read_text())
                defaults.update(yaml.safe_load(source.read_text()))
                config=dict(defaults,dataset=dataset,model='preactresnet18',dataset_path='./data',
                            random_seed=args.seed,ratio=args.ratio,index=str(index.relative_to(ROOT)),device=args.device,
                            num_workers=4,batch_size=64)
                if method=='ulrl':config.update(linear_name='linear',run_name=args.tag)
                if method in ('ft','mcr'):config['run_name']=args.tag
                if method=='pgbd':config.update(target_label=args.attack_target,no_target=False)
                config_path=output/name/method/(args.tag+'.yaml')
                if config_path.exists() and yaml.safe_load(config_path.read_text())!=config:raise ValueError('Existing baseline config differs; use a new tag')
                config_path.parent.mkdir(parents=True,exist_ok=True)
                config_path.write_text(yaml.safe_dump(config,sort_keys=False))
                command=[sys.executable,'defense/%s.py'%method,'--result_file',name,'--yaml_path',str(config_path.relative_to(ROOT))]
                if method=='pgbd':command+=['--exp_yaml_path',str(config_path.relative_to(ROOT))]
                commands.append(command)
    manifest_path=output/'trusted_indices.json';paper.dump(manifest_path,manifest)
    if 'lmr' in args.methods:
        commands.append([sys.executable,'analysis/lmr_source_suite.py','defend','--defense_records',args.records,
                         '--seed',str(args.seed),'--ratio',str(args.ratio),'--device',args.device,'--tag',args.tag,
                         '--trusted_index_manifest',str(manifest_path.relative_to(ROOT))])
    paper.dump(output/'commands.json',commands)
    for command in commands:
        print(' '.join(command),flush=True)
        if args.action=='run':
            method=Path(command[1]).stem
            if method in ('anp','nad','npd'):
                name=command[command.index('--result_file')+1]
                destination=ROOT/'record'/name/'defense'/method
                if destination.exists():raise ValueError('Native '+method+' uses a fixed output directory; preserve/archive the previous run first: '+str(destination))
            subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
