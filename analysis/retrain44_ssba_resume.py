"""Repair below-threshold SSBA resources, then resume the original 44-model suite.

Warm-start the native StegaStamp trainer with a fixed additional-training policy.
Original suite files, failed resources, and original 20-epoch weights are kept.
"""

import argparse
from datetime import datetime,timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import retrain_backdoor44 as suite
from analysis import retrain_ssba_resources as resources
from utils.defense_utils.comparison_io import sha256,torch_load,write_json

# This exact released launcher has the same native training policy. Only reuse
# a completed job from it after comparing every saved training input below.
COMPATIBLE_COMPLETED_LAUNCHERS=(
    '47957bcd56bf3000bb3df46f067f587ddca61c450cb7be6c787a9badbd8976a8',
)


def attempt_tag(epochs,bce,lr,launcher):
    return 'extra%d_bce%s_lr%s_%s'%(epochs,'%g'%bce,'%g'%lr,launcher[:8])


def completed_compatible_attempt(root,job):
    """Reuse released completed training without rewriting its provenance."""
    for launcher in COMPATIBLE_COMPLETED_LAUNCHERS:
        attempt=root/'_refinement'/attempt_tag(job['extra_epochs'],job['bce_weight'],job['lr'],launcher)
        jobfile,statefile=attempt/'refine_job.json',attempt/'training_state.json'
        if not jobfile.is_file() or not statefile.is_file(): continue
        previous=json.loads(jobfile.read_text(encoding='utf-8'))
        expected=dict(job,launcher_sha256=launcher,destination=suite.portable(attempt/'encoder'))
        # Device, dataset, source weights, native trainer, seed, epoch count,
        # batch size, loss weights, LR, and export path all still have to match.
        if previous!=expected: continue
        state=json.loads(statefile.read_text(encoding='utf-8'))
        if state.get('status')!='complete': continue
        if state.get('job_sha256')!=sha256(jobfile):
            raise ValueError('Saved completed refinement job checksum differs')
        checkpoint=attempt/'encoder/checkpoints'
        if not all((checkpoint/(job['name']+'_'+kind+'.pth')).is_file() for kind in ('encoder','decoder')):
            raise ValueError('Saved completed refinement checkpoints are missing')
        return attempt,previous
    return None


def inspect_resources(argv):
    """Read saved measurements only; do not import torch or start any work."""
    parser=argparse.ArgumentParser(description='Inspect saved SSBA quality; no training or encoding')
    parser.add_argument('--datasets',nargs='+',choices=tuple(suite.META),default=list(suite.META))
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--ssba_epochs',type=int,default=20)
    args=parser.parse_args(argv)
    print('READ ONLY: saved SSBA decoder metrics; no training, encoding or file changes',flush=True)
    for dataset in args.datasets:
        root=suite.ssba_root(dataset,args)
        paths=[root/'manifest.json']
        refinement=root/'_refinement'
        if refinement.is_dir(): paths.extend(sorted(refinement.glob('*/resources/manifest.json')))
        found=False
        for path in paths:
            if not path.is_file(): continue
            found=True
            info=json.loads(path.read_text(encoding='utf-8'))
            stage='original' if path.parent==root else path.parent.parent.name
            print('%s | %s | decoder_validation_passed=%s'%(dataset,stage,info.get('decoder_validation_passed')))
            print('  manifest: '+suite.portable(path))
            for split in ('train','test'):
                row=info['arrays'][split]
                print('  %s bit_accuracy=%.4f%% | pixel_mse=%s'%(
                    split,100*float(row['decoder_bit_accuracy']),row.get('pixel_mse','not recorded')))
            if path.parent!=root:
                attempt=path.parent.parent
                job=json.loads((attempt/'refine_job.json').read_text(encoding='utf-8'))
                state=json.loads((attempt/'training_state.json').read_text(encoding='utf-8'))
                print('  training=%s | encoder_epochs=%d+%d=%d | BCE=%g | lr=%g'%(
                    state.get('status'),job['source_epochs'],job['extra_epochs'],
                    job['source_epochs']+job['extra_epochs'],job['bce_weight'],job['lr']))
                print('  checkpoints: '+suite.portable(attempt/'encoder/checkpoints'))
        if not found: print(dataset+' | no saved quality manifest: '+suite.portable(root))
    return 0


def option(command,name,default=None):
    if name not in command: return default
    position=command.index(name)+1
    if position>=len(command): raise ValueError('Missing value for '+name)
    return command[position]


def failed_resource(root,dataset,seed,data_root):
    path=root/'manifest.json'
    info=json.loads(path.read_text(encoding='utf-8'))
    size=suite.META[dataset][1]
    if (info.get('generator'),info.get('dataset'),info.get('seed'),info.get('resolution'))!=(
            'trained_stegastamp_encoder',dataset,seed,size):
        raise ValueError('Refusing to refine unknown/placeholder SSBA resources')
    if info.get('data_source')!=suite.portable(suite.resolve(data_root)/dataset):
        raise ValueError('SSBA clean dataset path differs')
    if info.get('decoder_min_bit_accuracy')!=.9:
        raise ValueError('Expected original 90% resource-quality policy')
    for split in ('train','test'):
        if sha256(root/(split+'.npy'))!=info['arrays'][split]['sha256']:
            raise ValueError('Existing SSBA arrays are inconsistent')
    return info


def warm_models(native,encoder_weights,decoder_weights):
    """Only replace constructor initialization; native losses/loop still run."""
    module=types.ModuleType('models')
    module.__file__=str(ROOT/'resource/ssba/models.py')
    def encoder(*args,**kwargs):
        model=native.StegaStampEncoder(*args,**kwargs)
        model.load_state_dict(encoder_weights)
        return model
    def decoder(*args,**kwargs):
        model=native.StegaStampDecoder(*args,**kwargs)
        model.load_state_dict(decoder_weights)
        return model
    module.StegaStampEncoder=encoder
    module.StegaStampDecoder=decoder
    return module


def encoder_worker(jobfile):
    job=json.loads(suite.resolve(jobfile).read_text(encoding='utf-8'))
    if sha256(Path(__file__))!=job['launcher_sha256']:
        raise ValueError('SSBA refinement launcher changed')
    for key in ('encoder','decoder'):
        if sha256(suite.resolve(job[key]))!=job[key+'_sha256']:
            raise ValueError('Warm-start weights changed')
    if sha256(ROOT/'resource/ssba/train.py')!=job['native_trainer_sha256']:
        raise ValueError('Native SSBA trainer changed')
    spec=importlib.util.spec_from_file_location('retrain44_warm_native_models',ROOT/'resource/ssba/models.py')
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    module=warm_models(native,torch_load(suite.resolve(job['encoder'])),torch_load(suite.resolve(job['decoder'])))
    resource_folder=ROOT/'resource/ssba'
    sys.path.insert(0,str(resource_folder))
    device=job['device']
    if not device.startswith('cuda:') or ',' in device: raise ValueError('Native encoder refinement needs one CUDA device')
    sys.argv=[str(resource_folder/'train.py'),'--data_dir',str(suite.resolve(job['export'])),
        '--output_dir',str(suite.resolve(job['destination'])),'--EXP_NAME',job['name'],
        '--fingerprint_length','100','--image_resolution',str(job['resolution']),
        '--num_epochs',str(job['extra_epochs']),'--batch_size',str(job['batch_size']),
        '--random_seed',str(job['seed']),'--cuda',device.split(':')[1],
        '--lr',str(job['lr']),'--BCE_loss_weight',str(job['bce_weight']),
        '--l2_loss_weight','10','--use_residual','0','--use_modulated','0','--fc_layers','0','--fused_conv','0']
    os.chdir(str(ROOT))
    print('WARM START %s: load %d-epoch encoder/decoder, add %d epochs, BCE weight=%g, fresh Adam'%(
        job['dataset'],job['source_epochs'],job['extra_epochs'],job['bce_weight']),flush=True)
    # Reset Adam and the native fidelity ramp intentionally: this is checkpoint
    # fine-tuning, not an exact restoration of the old optimizer/RNG/epoch state.
    with patch.dict(sys.modules,{'models':module}):
        runpy.run_path(str(resource_folder/'train.py'),run_name='__main__')


def publish(root,candidate,history):
    """Archive failed arrays, then atomically replace each file; resumable journal."""
    expected=json.loads((candidate/'manifest.json').read_text(encoding='utf-8'))
    if not expected.get('decoder_validation_passed') or expected.get('decoder_min_bit_accuracy')!=.9:
        raise ValueError('Refined resources still fail the original quality gate')
    if any(float(expected['arrays'][s]['decoder_bit_accuracy'])<.9 for s in ('train','test')):
        raise ValueError('Refined decoder accuracy is actually below 90%')
    for split in ('train','test'):
        if sha256(candidate/(split+'.npy'))!=expected['arrays'][split]['sha256']:
            raise ValueError('Refined array checksum differs')
    expected['encoder_refinement']=history
    published=candidate/'published_manifest.json'
    write_json(published,expected)
    journal=root/'ssba_refinement_publish.json'
    if journal.exists():
        state=json.loads(journal.read_text(encoding='utf-8'))
        if state['candidate']!=str(candidate.resolve()):
            raise ValueError('Another SSBA publication is incomplete; finish that attempt first')
        backup=Path(state['backup'])
    else:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        backup=root/'_quality_failures'/stamp
        state={'candidate':str(candidate.resolve()),'backup':str(backup.resolve()),'completed':[]}
        write_json(journal,state)
    parent=root.resolve()
    archive_parent=root/'_quality_failures'
    if (archive_parent.is_symlink() or archive_parent.resolve().parent!=parent or backup.is_symlink()
            or backup.resolve().parent!=archive_parent.resolve()):
        raise ValueError('Unsafe failed-resource archive')
    backup.mkdir(parents=True,exist_ok=True)
    for name in ('train.npy','test.npy','manifest.json'):
        target=root/name
        if target.is_symlink() or target.resolve().parent!=parent: raise ValueError('Unsafe SSBA publish target')
        source=published if name=='manifest.json' else candidate/name
        if name in state['completed']:
            if not target.is_file() or sha256(target)!=sha256(source):
                raise ValueError('A previously published SSBA file changed')
            continue
        if target.exists() and not (backup/name).exists(): target.rename(backup/name)
        temporary=root/(name+'.refined.partial')
        if temporary.exists():
            # Only this named, verified in-workspace partial file is replaced.
            if temporary.is_symlink() or temporary.resolve().parent!=parent: raise ValueError('Unsafe partial resource')
            if sha256(temporary)!=sha256(source):
                shutil.copyfile(str(source),str(temporary))
        else:
            try: os.link(str(source),str(temporary))
            except OSError: shutil.copyfile(str(source),str(temporary))
        temporary.replace(target)
        state['completed'].append(name)
        write_json(journal,state)
    state['status']='complete'
    write_json(journal,state)
    print('PUBLISHED improved SSBA resources; old files retained: '+str(backup),flush=True)


def repair(command,settings,real_run):
    dataset=option(command,'--dataset')
    root=suite.resolve(option(command,'--output_dir'))
    seed=int(option(command,'--seed','0'))
    data_root=option(command,'--data_root','./data')
    device=option(command,'--device','cuda:0')
    size=suite.META[dataset][1]
    journal=root/'ssba_refinement_publish.json'
    if journal.exists():
        state=json.loads(journal.read_text(encoding='utf-8'))
        if state.get('status')!='complete':
            candidate=Path(state['candidate'])
            try: candidate.resolve().relative_to(root.resolve())
            except ValueError: raise ValueError('Unsafe refinement candidate in publication journal')
            published=json.loads((candidate/'published_manifest.json').read_text(encoding='utf-8'))
            publish(root,candidate,published['encoder_refinement'])
            return real_run(command,cwd=str(ROOT),check=True)
    if (root/'manifest.json').exists():
        info=failed_resource(root,dataset,seed,data_root)
        if info.get('decoder_validation_passed'):
            return real_run(command,cwd=str(ROOT),check=True)
    else:
        # An interrupted publication is resumed below from its verified candidate.
        journal=root/'ssba_refinement_publish.json'
        if not journal.exists(): raise ValueError('No failed SSBA quality manifest to repair')
        state=json.loads(journal.read_text(encoding='utf-8'))
        info=json.loads((Path(state['backup'])/'manifest.json').read_text(encoding='utf-8'))
    print('SSBA QUALITY '+dataset+' | train %.4f | test %.4f | retaining threshold 0.9000'%(
        info['arrays']['train']['decoder_bit_accuracy'],info['arrays']['test']['decoder_bit_accuracy']),flush=True)
    launcher_sha=sha256(Path(__file__))
    tag=attempt_tag(settings.ssba_refine_epochs,settings.ssba_refine_bce,settings.ssba_refine_lr,launcher_sha)
    attempt=root/'_refinement'/tag
    name='%s_%d'%(dataset,size)
    source=root/'encoder/checkpoints'
    encoder,decoder=source/(name+'_encoder.pth'),source/(name+'_decoder.pth')
    if sha256(encoder)!=info['encoder_sha256'] or sha256(decoder)!=info['decoder_sha256']:
        raise ValueError('Original trained weights do not match the failed manifest')
    training=json.loads((root/'encoder_training.json').read_text(encoding='utf-8'))
    source_epochs=int(training['identity']['epochs'])
    if training['status']!='complete': raise ValueError('Original encoder training has not completed')
    destination=attempt/'encoder'
    job={'dataset':dataset,'name':name,'resolution':size,'seed':seed,'device':device,
         'encoder':suite.portable(encoder),'decoder':suite.portable(decoder),
         'encoder_sha256':sha256(encoder),'decoder_sha256':sha256(decoder),
         'export':suite.portable(root/'encoder_train'),'destination':suite.portable(destination),
         'extra_epochs':settings.ssba_refine_epochs,'batch_size':int(option(command,'--batch_size','16')),
         'source_epochs':source_epochs,'launcher_sha256':launcher_sha,
         'lr':settings.ssba_refine_lr,'bce_weight':settings.ssba_refine_bce,
         'native_trainer_sha256':sha256(ROOT/'resource/ssba/train.py')}
    if not attempt.exists():
        cached=completed_compatible_attempt(root,job)
        if cached:
            attempt,job=cached
            destination=suite.resolve(job['destination'])
            print('REUSE completed SSBA refinement: '+suite.portable(attempt),flush=True)
    attempt.mkdir(parents=True,exist_ok=True)
    jobfile=attempt/'refine_job.json'
    suite.fixed_json(jobfile,job)
    statefile=attempt/'training_state.json'
    state=json.loads(statefile.read_text(encoding='utf-8')) if statefile.exists() else None
    if state and state.get('job_sha256')!=sha256(jobfile):
        raise ValueError('Refinement training-state protocol differs')
    refined_encoder=destination/'checkpoints'/(name+'_encoder.pth')
    refined_decoder=destination/'checkpoints'/(name+'_decoder.pth')
    if not (state and state.get('status')=='complete' and refined_encoder.is_file() and refined_decoder.is_file()):
        if destination.exists():
            if '--restart_incomplete' not in command:
                raise ValueError('Refinement interrupted; add --restart_incomplete to preserve it and retry')
            resources.archive_encoder(attempt)
        write_json(statefile,{'status':'started','job_sha256':sha256(jobfile)})
        real_run([sys.executable,'analysis/retrain44_ssba_resume.py','encoder-worker','--job',suite.portable(jobfile)],
                 cwd=str(ROOT),check=True)
        if not refined_encoder.is_file() or not refined_decoder.is_file(): raise ValueError('No refined encoder weights saved')
        write_json(statefile,{'status':'complete','job_sha256':sha256(jobfile)})
    candidate=attempt/'resources'
    candidate_manifest=candidate/'manifest.json'
    if not candidate_manifest.exists():
        original_export=resources.export_training
        def reuse_export(train,unused,size):
            return original_export(train,root/'encoder_train',size)
        args=argparse.Namespace(dataset=dataset,data_root=data_root,output_dir=str(candidate),device=device,
            seed=seed,epochs=20,batch_size=job['batch_size'],encoder=str(refined_encoder),
            decoder=str(refined_decoder),restart_incomplete=False)
        try:
            with patch.object(resources,'export_training',side_effect=reuse_export): resources.prepare(args)
        except ValueError:
            # The original helper saves the measured failed quality before
            # raising. Report those actual numbers below, without lowering it.
            if not candidate_manifest.is_file(): raise
            failure=json.loads(candidate_manifest.read_text(encoding='utf-8'))
            if failure.get('decoder_validation_passed') is not False: raise
    candidate_info=json.loads(candidate_manifest.read_text(encoding='utf-8'))
    if any(candidate_info.get(key)!=info.get(key) for key in (
            'generator','dataset','seed','resolution','data_source','payload_bits','decoder_min_bit_accuracy')):
        raise ValueError('Refined resources are from a different dataset or payload seed')
    if (candidate_info.get('encoder_sha256')!=sha256(refined_encoder) or
            candidate_info.get('decoder_sha256')!=sha256(refined_decoder)):
        raise ValueError('Refined resources do not match saved encoder/decoder weights')
    for split in ('train','test'):
        if sha256(candidate/(split+'.npy'))!=candidate_info['arrays'][split]['sha256']:
            raise ValueError('Refined array checksum differs')
    print('SSBA candidate %s | train %.4f%%, test %.4f%% | MSE train %s, test %s | %s'%(
        dataset,100*candidate_info['arrays']['train']['decoder_bit_accuracy'],
        100*candidate_info['arrays']['test']['decoder_bit_accuracy'],
        candidate_info['arrays']['train'].get('pixel_mse'),candidate_info['arrays']['test'].get('pixel_mse'),
        suite.portable(candidate_manifest)),flush=True)
    if not candidate_info.get('decoder_validation_passed'):
        raise ValueError('Additional training still below 90%: '
            'train {:.4%}, test {:.4%}; all checkpoints retained; manifest: {}'.format(
                candidate_info['arrays']['train']['decoder_bit_accuracy'],
                candidate_info['arrays']['test']['decoder_bit_accuracy'],suite.portable(candidate_manifest)))
    history={'source_epochs':source_epochs,'additional_epochs':job['extra_epochs'],
             'total_encoder_epochs':source_epochs+job['extra_epochs'],'bce_loss_weight':job['bce_weight'],
             'l2_loss_weight':10.,'learning_rate':job['lr'],'optimizer':'fresh Adam',
             'fidelity_ramp':'native warmup restarted','source_encoder_sha256':job['encoder_sha256'],
             'source_decoder_sha256':job['decoder_sha256'],'repair_source_sha256':sha256(Path(__file__)),
             'training_launcher_sha256':job['launcher_sha256'],
             'job_sha256':sha256(jobfile),'classification_metrics_used':False,
             'original_quality':{s:{k:info['arrays'][s].get(k) for k in ('decoder_bit_accuracy','pixel_mse')}
                                 for s in ('train','test')}}
    print('SSBA refined %s | bit accuracy train %.4f -> %.4f, test %.4f -> %.4f'%(
        dataset,info['arrays']['train']['decoder_bit_accuracy'],candidate_info['arrays']['train']['decoder_bit_accuracy'],
        info['arrays']['test']['decoder_bit_accuracy'],candidate_info['arrays']['test']['decoder_bit_accuracy']),flush=True)
    publish(root,candidate,history)
    return real_run(command,cwd=str(ROOT),check=True)


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=='inspect':
        try: return inspect_resources(argv[1:])
        except (OSError,ValueError,KeyError) as error:
            print('SSBA resource inspection failed: '+str(error),file=sys.stderr)
            return 1
    if argv and argv[0]=='encoder-worker':
        parser=argparse.ArgumentParser()
        parser.add_argument('action')
        parser.add_argument('--job',required=True)
        args=parser.parse_args(argv)
        encoder_worker(args.job)
        return 0
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--ssba_refine_epochs',type=int,default=20)
    parser.add_argument('--ssba_refine_bce',type=float,default=2.)
    parser.add_argument('--ssba_refine_lr',type=float,default=.0001)
    settings,forward=parser.parse_known_args(argv)
    if (settings.ssba_refine_epochs<10 or settings.ssba_refine_epochs%10 or
        not math.isfinite(settings.ssba_refine_bce) or settings.ssba_refine_bce<=0 or
        not math.isfinite(settings.ssba_refine_lr) or settings.ssba_refine_lr<=0):
        parser.error('Invalid encoder refinement settings')
    real_run=subprocess.run
    def dispatch(command,*args,**kwargs):
        helper=(isinstance(command,(list,tuple)) and len(command)>2 and
                str(command[1]).replace('\\','/').endswith('analysis/retrain_ssba_resources.py'))
        if not helper: return real_run(command,*args,**kwargs)
        manifest=suite.resolve(option(command,'--output_dir'))/'manifest.json'
        journal=manifest.parent/'ssba_refinement_publish.json'
        if journal.exists() and json.loads(journal.read_text(encoding='utf-8')).get('status')!='complete':
            return repair(command,settings,real_run)
        if manifest.exists() and not json.loads(manifest.read_text(encoding='utf-8')).get('decoder_validation_passed'):
            return repair(command,settings,real_run)
        try: return real_run(command,*args,**kwargs)
        except subprocess.CalledProcessError:
            if manifest.exists() and not json.loads(manifest.read_text(encoding='utf-8')).get('decoder_validation_passed'):
                return repair(command,settings,real_run)
            raise
    try:
        with patch.object(suite.subprocess,'run',side_effect=dispatch): return suite.main(forward)
    except (OSError,ValueError,KeyError,RuntimeError,ImportError,subprocess.CalledProcessError) as error:
        print('SSBA refinement launcher failed: '+str(error),file=sys.stderr)
        return 1


if __name__=='__main__': sys.exit(main())
