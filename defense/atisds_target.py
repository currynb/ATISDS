"""Run only the unchanged ATISDS target-localization front end."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from defense.htell_tsid_robust_target import tsid_v2, find_last_linear, LinearInputTap
from utils.aggregate_block.fix_random import fix_random
from utils.defense_utils.comparison_io import write_json, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    tsid_v2.add_arguments(parser)
    parser.add_argument('--output_json',required=True)
    args=parser.parse_args()
    method=tsid_v2(args)
    method.set_logger()
    fix_random(method.args.random_seed)
    checkpoint=Path('record')/method.args.result_file/'attack_result.pt'
    before=sha256(checkpoint)
    model=method._build_model()
    _,analysis_loader,_,_=method._build_loaders()
    name,head=find_last_linear(model)
    tap=LinearInputTap(head)
    try:
        features,_=method._collect_clean_feature_bank(model,tap,analysis_loader)
        initial,scores,details=method._resolve_target_label(name,head,features)
        target,details=method._refine_target_label(model,analysis_loader,initial,scores,details)
    finally:tap.close()
    if sha256(checkpoint)!=before:raise ValueError('Attack checkpoint changed during localization')
    write_json(Path(args.output_json),{'method':'ATISDS','predicted_target':int(target),
        'initial_target':int(initial),'details':details,'scores':scores,'attack_sha256':before,
        'true_target_used':False,'clean_or_triggered_test_evaluated':False,
        'purification_executed':False,'ratio':method.args.ratio,'seed':method.args.random_seed})
    print('ATISDS TARGET %s -> %d'%(method.args.result_file,target),flush=True)


if __name__=='__main__':main()
