"""Download pinned public checkpoints. Check Git blob identities and LFS SHA-256."""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT/'models.json').read_text(encoding='utf8'))
CACHE = Path(os.environ.get('EXP5_WEIGHTS', ROOT/'weights')).expanduser().resolve()


def valid(path, meta):
    if not path.is_file() or path.stat().st_size != meta['bytes']:
        return False
    with path.open('rb') as f:
        if len(meta['digest']) == 64:
            return hashlib.file_digest(f, 'sha256').hexdigest() == meta['digest']
        return hashlib.sha1(f"blob {meta['bytes']}\0".encode()+f.read()).hexdigest() == meta['digest']


def download(job):
    kind, name, meta = job
    model = MODELS[kind]
    path = CACHE/kind/name
    path.parent.mkdir(parents=True, exist_ok=True)
    if valid(path, meta):
        return
    source = os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')
    url = f"{source}/{model['repository']}/resolve/{model['revision']}/{name}"
    temp = path.with_suffix(path.suffix+'.part')
    for i in range(4):
        try:
            offset = temp.stat().st_size if temp.exists() else 0
            if offset >= meta['bytes']:
                offset = 0
            request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(request, timeout=75) as response:
                append = response.status == 206 and offset > 0
                if append and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise IOError('Unexpected HTTP range')
                with temp.open('ab' if append else 'wb') as f:
                    shutil.copyfileobj(response, f, 1024*512)
            if not valid(temp, meta):
                raise IOError(f'Size or digest mismatch ({temp.stat().st_size} bytes)')
            temp.replace(path)
            print('Verified', kind, name, flush=True)
            return
        except (TimeoutError, OSError) as e:
            print(kind, name, str(e)[:120], flush=True)
            if i == 3:
                raise
            time.sleep(2**i)


def main():
    jobs = [(k,n,v) for k,m in MODELS.items() for n,v in m['files'].items()]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download, sorted(jobs, key=lambda x:-x[2]['bytes'])))
    print('All model files verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-siglip',action='store_true',
                        help='Include the pinned SigLIP 2 development encoder.')
    args = parser.parse_args()
    if args.include_siglip:
        MODELS.update(json.loads((ROOT/'siglip2.json').read_text(encoding='utf8')))
    main()
