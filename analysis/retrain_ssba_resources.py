"""Prepare genuine SSBA arrays with a trained native StegaStamp encoder."""

import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.defense_utils.comparison_io import sha256,torch_load,write_json
from analysis.retrain_backdoor44 import META,resolve,portable


def datasets(dataset,data_root):
    from utils.aggregate_block.dataset_and_transform_generate import dataset_and_transform_generate
    size=META[dataset][1]
    args=argparse.Namespace(dataset=dataset,dataset_path=str(resolve(data_root)/dataset),img_size=(size,size,3))
    train,_,_,test,_,_=dataset_and_transform_generate(args)
    return train,test


def image_rgb(image,size):
    from PIL import Image
    import numpy as np
    if not isinstance(image,Image.Image): image=Image.fromarray(np.asarray(image))
    resampling=getattr(Image,'Resampling',Image)
    return image.convert('RGB').resize((size,size),resampling.BILINEAR)


def export_training(train,folder,size):
    """Only clean training images; fixed filenames preserve canonical order."""
    from PIL import Image
    folder.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    for index in range(len(train)):
        sample=train[index]
        image=image_rgb(sample[0],size)
        raw=image.tobytes()
        digest.update(('%d:%d:'%(index,int(sample[1]))).encode())
        digest.update(raw)
        filename=folder/('%08d.png'%index)
        if filename.exists():
            with Image.open(filename) as existing:
                if existing.convert('RGB').tobytes()!=raw:
                    raise ValueError('Existing encoder training export differs: '+str(filename))
        else: image.save(filename)
        if (index+1)%10000==0: print('SSBA clean-train export %d/%d'%(index+1,len(train)),flush=True)
    if len(list(folder.glob('*.png')))!=len(train): raise ValueError('Untracked images in encoder training export')
    return digest.hexdigest()


def validate_existing_manifest(output,dataset,seed,size,data_root):
    path=output/'manifest.json'
    if not path.exists(): return False
    info=json.loads(path.read_text(encoding='utf-8'))
    if (info.get('generator'),info.get('dataset'),info.get('seed'),info.get('resolution'))!=('trained_stegastamp_encoder',dataset,seed,size):
        raise ValueError('Existing SSBA resources have different provenance')
    if info.get('data_source')!=portable(resolve(data_root)/dataset):
        raise ValueError('SSBA resources belong to another clean dataset path')
    if not info.get('decoder_validation_passed'): raise ValueError('Existing SSBA encoder failed decoder validation')
    for split in ('train','test'):
        if sha256(output/(split+'.npy'))!=info['arrays'][split]['sha256']:
            raise ValueError('Existing SSBA array checksum differs')
    print('REUSE genuine SSBA arrays: '+str(output),flush=True)
    return True


def archive_encoder(output):
    source=output/'encoder'
    parent=output.resolve()
    archive=output/'_interrupted_encoder'
    if source.is_symlink() or source.resolve().parent!=parent or not source.is_dir():
        raise ValueError('Unsafe interrupted encoder path')
    if archive.is_symlink() or archive.resolve().parent!=parent: raise ValueError('Unsafe encoder archive')
    archive.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target=archive/('encoder_'+stamp)
    if target.resolve().parent!=archive.resolve() or target.exists(): raise ValueError('Unsafe encoder archive destination')
    source.rename(target)
    print('ARCHIVED incomplete encoder: '+str(target),flush=True)


def prepare(args):
    import numpy as np
    import torch
    from torchvision.transforms import ToTensor
    dataset=args.dataset
    size=META[dataset][1]
    output=resolve(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    if validate_existing_manifest(output,dataset,args.seed,size,args.data_root): return
    train,test=datasets(dataset,args.data_root)
    if (len(train),len(test))!=META[dataset][2:]: raise ValueError('SSBA split sizes differ from canonical benchmark')
    export=output/'encoder_train'
    train_order=export_training(train,export,size)
    name='%s_%d'%(dataset,size)
    checkpoint=output/'encoder/checkpoints'
    encoder_path=resolve(args.encoder) if args.encoder else checkpoint/(name+'_encoder.pth')
    decoder_path=resolve(args.decoder) if args.decoder else checkpoint/(name+'_decoder.pth')
    if bool(args.encoder)!=bool(args.decoder): raise ValueError('Provide both encoder and decoder')
    if not args.encoder:
        identity={'dataset':dataset,'resolution':size,'seed':args.seed,'epochs':args.epochs,
                  'train_order_sha256':train_order,'source_sha256':sha256(ROOT/'resource/ssba/train.py')}
        state=output/'encoder_training.json'
        previous=json.loads(state.read_text(encoding='utf-8')) if state.exists() else None
        if previous and previous['identity']!=identity:
            raise ValueError('Encoder training protocol differs; use another resource directory')
        ready=previous and previous['status']=='complete' and encoder_path.is_file() and decoder_path.is_file()
        if not ready:
            if previous and previous['status']=='started' and (output/'encoder').exists():
                if not args.restart_incomplete:
                    raise ValueError('Interrupted SSBA encoder training preserved. Add --restart_incomplete to '
                                     'archive and restart this same-protocol encoder.')
                archive_encoder(output)
            missing=[name for name in ('tensorboardX','bchlib') if importlib.util.find_spec(name) is None]
            if missing: raise ImportError('SSBA encoder extras missing: '+','.join(missing))
            if not args.device.startswith('cuda:') or ',' in args.device: raise ValueError('Native SSBA encoder trainer requires one CUDA device')
            write_json(state,{'status':'started','identity':identity})
            command=[sys.executable,'resource/ssba/train.py','--data_dir',str(export),
                '--output_dir',str(output/'encoder'),'--EXP_NAME',name,'--fingerprint_length','100',
                '--image_resolution',str(size),'--num_epochs',str(args.epochs),'--batch_size',str(args.batch_size),
                '--random_seed',str(args.seed),'--cuda',args.device.split(':')[1],
                '--use_residual','0','--use_modulated','0','--fc_layers','0','--fused_conv','0']
            print('TRAIN genuine StegaStamp encoder: '+dataset,flush=True)
            subprocess.run(command,cwd=str(ROOT),check=True)
            if not encoder_path.is_file() or not decoder_path.is_file(): raise RuntimeError('Native encoder trainer did not save final weights')
            write_json(state,{'status':'complete','identity':identity})
    spec=importlib.util.spec_from_file_location('retrain44_stegastamp_models',ROOT/'resource/ssba/models.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder=module.StegaStampEncoder(size,3,100,return_residual=0)
    decoder=module.StegaStampDecoder(size,3,100)
    encoder.load_state_dict(torch_load(encoder_path))
    decoder.load_state_dict(torch_load(decoder_path))
    encoder.to(args.device).eval()
    decoder.to(args.device).eval()
    generator=torch.Generator().manual_seed(args.seed)
    payload=torch.randint(0,2,(1,100),generator=generator).float().to(args.device)
    transform=ToTensor()
    arrays={}
    for split,source in (('train',train),('test',test)):
        path=output/(split+'.npy')
        temporary=path.with_suffix('.npy.partial')
        array=np.lib.format.open_memmap(str(temporary),mode='w+',dtype=np.uint8,shape=(len(source),size,size,3))
        order=hashlib.sha256()
        correct=total=0
        squared=0.
        for start in range(0,len(source),args.batch_size):
            images=[]
            for index in range(start,min(start+args.batch_size,len(source))):
                sample=source[index]
                image=image_rgb(sample[0],size)
                order.update(('%d:%d:'%(index,int(sample[1]))).encode())
                order.update(image.tobytes())
                images.append(transform(image))
            x=torch.stack(images).to(args.device)
            bits=payload.expand(len(x),-1)
            with torch.no_grad():
                encoded=encoder(bits,x).clamp(0,1)
                quantized=torch.round(encoded*255).to(torch.uint8)
                restored=quantized.float()/255
                correct+=int(((decoder(restored)>0)==bits.bool()).sum())
                total+=bits.numel()
                squared+=float((restored-x).square().sum())
            array[start:start+len(x)]=quantized.permute(0,2,3,1).cpu().numpy()
            if start%10000<args.batch_size: print('SSBA encode %s %s %d/%d'%(dataset,split,start+len(x),len(source)),flush=True)
        array.flush()
        del array
        temporary.replace(path)
        arrays[split]={'sha256':sha256(path),'count':len(source),'order_sha256':order.hexdigest(),
                       'decoder_bit_accuracy':correct/total,'pixel_mse':squared/(len(source)*size*size*3)}
    if arrays['train']['order_sha256']!=train_order: raise ValueError('SSBA training image order changed')
    passed=all(info['decoder_bit_accuracy']>=.9 for info in arrays.values())
    write_json(output/'manifest.json',{'generator':'trained_stegastamp_encoder','dataset':dataset,
        'seed':args.seed,'resolution':size,'data_source':portable(resolve(args.data_root)/dataset),
        'encoder_sha256':sha256(encoder_path),
        'decoder_sha256':sha256(decoder_path),'encoder_trained_on':'clean_train_only',
        'payload_bits':payload[0].long().cpu().tolist(),'arrays':arrays,
        'decoder_validation_passed':passed,'decoder_min_bit_accuracy':.9})
    if not passed: raise ValueError('SSBA decoder bit accuracy below 90%; use a better/trained-longer encoder in a separate resource directory')
    print('SAVED genuine SSBA resources '+str(output),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=tuple(META),required=True)
    parser.add_argument('--data_root',default='./data')
    parser.add_argument('--output_dir',required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--batch_size',type=int,default=16)
    parser.add_argument('--encoder')
    parser.add_argument('--decoder')
    parser.add_argument('--restart_incomplete',action='store_true')
    args=parser.parse_args(argv)
    if args.epochs<10 or args.epochs%10 or args.batch_size<2 or args.seed<0:
        parser.error('epochs must be a positive multiple of 10; batch_size >= 2')
    try: prepare(args)
    except (OSError,ValueError,RuntimeError,ImportError,KeyError,subprocess.CalledProcessError) as error:
        parser.exit(1,'Genuine SSBA resource preparation failed: %s\n'%error)
    return 0


if __name__=='__main__': sys.exit(main())
