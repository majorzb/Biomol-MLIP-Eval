"""Fetch only selected pinned third-party sources; never downloads weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'les': ('ChengUCB/les', 'c8063fad18e3d59cb4d783e0ed5a1efea8d55b8d', 'les'),
    'orb_v2': ('orbital-materials/orb-models', '1794f852543600d1611d2a3728a95142574f5dc2', 'orb-models-v2'),
    'ubio_v1': ('IQuestLab/UBio-MolFM', '05d85f586ac949bb4c45bd9937817d276f0bf9c2', 'ubio_v1'),
    'ubio_v15': ('IQuestLab/UBio-MolFM', '05d85f586ac949bb4c45bd9937817d276f0bf9c2', 'ubio_v15'),
}


def fetch(name):
    repo, commit, folder = SOURCES[name]
    target = ROOT / 'vendor' / folder
    if target.exists():
        raise FileExistsError(f'{target} already exists; nothing overwritten')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        temporary = Path(temporary)
        archive = temporary / 'source.tar.gz'
        url = f'https://codeload.github.com/{repo}/tar.gz/{commit}'
        request = urllib.request.Request(url, headers={'User-Agent': 'Biomol-MLIP-Eval'})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open('wb') as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        with tarfile.open(archive) as stream:
            stream.extractall(temporary, filter='data')
        source, = [item for item in temporary.iterdir() if item.is_dir()]
        if name == 'ubio_v1':
            subprocess.run(['git', '-c', 'core.autocrlf=false', 'apply', '--no-index',
                            str(ROOT / 'patches/ubio_v1_snapshot.patch')],
                           cwd=source, check=True)
            hashes = json.loads((ROOT / 'patches/ubio_v1_sha256.json').read_text())
            for relative, expected in hashes.items():
                actual = hashlib.sha256((source / relative).read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f'UBio v1 snapshot mismatch: {relative}')
        (source / '.source.json').write_text(json.dumps({
            'repository': repo, 'commit': commit,
            'local_v1_snapshot_patch': name == 'ubio_v1',
        }, indent=2) + '\n', encoding='utf-8')
        source.rename(target)
    print(f'Ready: vendor/{folder} ({commit})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', choices=sorted(SOURCES), nargs='+')
    for name in parser.parse_args().sources:
        fetch(name)
