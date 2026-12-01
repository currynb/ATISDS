"""Import the original ReFool selected-reflection archive without redistributing it."""
import argparse
from pathlib import Path
import shutil
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.download_data import fetch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,help='Official selected-reflection ZIP obtained from ReFool')
    p.add_argument('--url',help='Direct downloadable ZIP URL, if supplied by the upstream provider')
    args=p.parse_args()
    if not args.archive and not args.url:
        p.error('Obtain the selected R_adv archive from https://github.com/DreamtaleCore/Refool (Resources), then use --archive; the upstream link requires an access key')
    archive=args.archive or fetch(args.url,ROOT/'downloads/refool_selected.zip')
    destination=ROOT/'resource/refool/Refool-SelectedReflectionImages/selected_out-images'
    destination.mkdir(parents=True,exist_ok=True)
    written=0
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip():raise ValueError('Corrupt reflection archive')
        for entry in stream.infolist():
            if entry.is_dir() or Path(entry.filename).suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'):continue
            name=entry.filename.replace('\\','/')
            if '..' in name.split('/') or name.startswith('/') or ':' in name:raise ValueError('Unsafe archive path')
            target=destination/Path(name).name
            if target.exists():raise ValueError('Preserving existing reflection file: '+str(target))
            with stream.open(entry) as source,target.open('wb') as out:shutil.copyfileobj(source,out)
            written+=1
    if not written:raise ValueError('No reflection images found')
    print('Imported %d reflection images to %s'%(written,destination))


if __name__=='__main__':main()
