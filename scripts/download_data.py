"""Download the four paper datasets into the layout expected by this project."""
import argparse
from pathlib import Path, PurePosixPath
import shutil
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GTSRB_BASE = 'https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/'
GTSRB_FILES = ('GTSRB_Final_Training_Images.zip', 'GTSRB_Final_Test_Images.zip', 'GTSRB_Final_Test_GT.zip')


def fetch(url, path):
    path = Path(path)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    print('Downloading ' + url, flush=True)
    with urllib.request.urlopen(url, timeout=120) as source, temporary.open('wb') as destination:
        shutil.copyfileobj(source, destination, length=1024 * 1024)
    temporary.replace(path)
    return path


def extract_selected(archive, prefix, destination):
    """Extract only the named dataset subtree; reject archive path traversal."""
    destination = Path(destination).resolve()
    count = 0
    with zipfile.ZipFile(archive) as stream:
        bad = stream.testzip()
        if bad:
            raise ValueError('Corrupt ZIP member: ' + bad)
        for entry in stream.infolist():
            name = entry.filename.replace('\\', '/')
            raw = PurePosixPath(name)
            if raw.is_absolute() or '..' in raw.parts or ':' in name:
                raise ValueError('Unsafe ZIP path: ' + name)
            if entry.is_dir() or not name.startswith(prefix):
                continue
            relative = name[len(prefix):]
            if not relative:
                continue
            target = (destination / relative).resolve()
            if destination not in target.parents:
                raise ValueError('ZIP extraction escapes destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != entry.file_size:
                    raise ValueError('Existing dataset file differs; preserving it: ' + str(target))
            else:
                with stream.open(entry) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
            count += 1
    if count == 0:
        raise ValueError('Expected ZIP subtree not found: ' + prefix)
    return count


def prepare(dataset, data_root, cache):
    path = data_root / dataset
    if dataset in ('cifar10', 'cifar100'):
        from torchvision.datasets import CIFAR10, CIFAR100
        factory = CIFAR10 if dataset == 'cifar10' else CIFAR100
        train = factory(str(path), train=True, download=True)
        test = factory(str(path), train=False, download=True)
    elif dataset == 'tiny':
        from dataset.Tiny import TinyImageNet
        # Same archive and MD5 as the supplied dataset adapter; use HTTPS.
        TinyImageNet.url = 'https://cs231n.stanford.edu/tiny-imagenet-200.zip'
        train = TinyImageNet(str(path), split='train', download=True)
        test = TinyImageNet(str(path), split='val', download=False)
    else:
        from dataset.GTSRB import GTSRB
        expected = (path / 'Train/00000/GT-00000.csv', path / 'Test/GT-final_test.csv')
        if not all(p.is_file() for p in expected):
            archives = {name: fetch(GTSRB_BASE + name, cache / name) for name in GTSRB_FILES}
            extract_selected(archives[GTSRB_FILES[0]], 'GTSRB/Final_Training/Images/', path / 'Train')
            extract_selected(archives[GTSRB_FILES[1]], 'GTSRB/Final_Test/Images/', path / 'Test')
            extract_selected(archives[GTSRB_FILES[2]], '', path / 'Test')
        train, test = GTSRB(str(path), train=True), GTSRB(str(path), train=False)
    expected = {'cifar10': (50000, 10000), 'cifar100': (50000, 10000),
                'tiny': (100000, 10000), 'gtsrb': (39209, 12630)}[dataset]
    if (len(train), len(test)) != expected:
        raise ValueError('Dataset split counts differ: ' + dataset)
    print('READY %s | train=%d test=%d | %s' % (dataset, len(train), len(test), path), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=('cifar10','cifar100','tiny','gtsrb'), default=['cifar10','cifar100','tiny','gtsrb'])
    parser.add_argument('--data_root', type=Path, default=ROOT / 'data')
    parser.add_argument('--archive_dir', type=Path, default=ROOT / 'downloads')
    args = parser.parse_args(argv)
    for dataset in args.datasets:
        prepare(dataset, args.data_root.resolve(), args.archive_dir.resolve())


if __name__ == '__main__':
    main()
