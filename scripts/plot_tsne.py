"""Offline t-SNE of identical clean/triggered examples before and after defense."""
import argparse
import csv
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result_file',required=True)
    p.add_argument('--run_name',default='paper_v1_full_seed0')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--dataset_path',default='./data')
    p.add_argument('--clean_samples',type=int,default=1795)
    p.add_argument('--triggered_samples',type=int,default=200)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output_dir',default='analysis/output/tsne')
    args=p.parse_args()
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from analysis.backdoor_direction_alignment import prepare_data
    from analysis.tacc_preservation import CleanImages,TriggerImages,normalize_state
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    from utils.defense_utils.comparison_io import torch_load,sha256,write_json
    from defense.htell_tsid_robust_target import find_last_linear,LinearInputTap,forward_with_feature
    if args.clean_samples<1 or args.triggered_samples<1:p.error('Positive sample counts required')
    attack_path=ROOT/'record'/args.result_file/'attack_result.pt'
    defense_path=attack_path.parent/'defense/tsid_v2'/args.run_name/'defense_result.pt'
    attack=torch_load(attack_path);defense=torch_load(defense_path)
    if (attack['model_name'],attack['num_classes'])!=(defense['model_name'],defense['num_classes']):raise ValueError('Checkpoint model mismatch')
    _,test,bd,transform,_=prepare_data(torch,attack,args)
    generator=random.Random(args.seed)
    clean_indices=generator.sample(range(len(test)),args.clean_samples)
    bd_indices=generator.sample(range(len(bd)),args.triggered_samples)
    clean=CleanImages(test,transform);trigger=TriggerImages(bd,test,transform)
    images=[];labels=[]
    for index in clean_indices:
        image,label=clean[index];images.append(image);labels.append(label)
    for index in bd_indices:
        image,_,original=trigger[index];images.append(image);labels.append(original)
    sources=np.asarray([0]*len(clean_indices)+[1]*len(bd_indices))
    output=ROOT/args.output_dir;output.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    coordinates=[]
    for ax,title,checkpoint in zip(axes,('Original backdoor model','ATISDS'),(attack,defense)):
        model=generate_cls_model(attack['model_name'],attack['num_classes']).to(args.device).eval()
        model.load_state_dict(normalize_state(checkpoint['model']),strict=True)
        _,head=find_last_linear(model);tap=LinearInputTap(head)
        features=[]
        try:
            with torch.no_grad():
                for start in range(0,len(images),64):
                    _,value=forward_with_feature(model,tap,torch.stack(images[start:start+64]).to(args.device))
                    features.append(value.float().cpu())
        finally:tap.close()
        feature=np.concatenate(features)
        xy=TSNE(n_components=2,random_state=args.seed,init='pca',learning_rate='auto',perplexity=min(30,len(images)-1)).fit_transform(feature)
        ax.scatter(xy[sources==0,0],xy[sources==0,1],c=np.asarray(labels)[sources==0],cmap='tab10',s=5,alpha=.65)
        ax.scatter(xy[sources==1,0],xy[sources==1,1],c='black',marker='x',s=10,label='Triggered')
        ax.set_title(title);ax.set_xticks([]);ax.set_yticks([]);ax.legend(frameon=False)
        for i,(x,y) in enumerate(xy):coordinates.append(dict(panel=title,position=i,original_label=labels[i],triggered=int(sources[i]),x=float(x),y=float(y)))
        del model
    fig.savefig(output/'tsne.pdf');fig.savefig(output/'tsne.png',dpi=200);plt.close(fig)
    with (output/'coordinates.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(coordinates[0]));writer.writeheader();writer.writerows(coordinates)
    write_json(output/'protocol.json',dict(attack_sha256=sha256(attack_path),defense_sha256=sha256(defense_path),
        clean_indices=clean_indices,triggered_positions=bd_indices,seed=args.seed,training_performed=False,
        embedding='Separate t-SNE fits; cross-panel coordinate distances are not comparable'))
    print(output/'tsne.pdf')


if __name__=='__main__':main()
