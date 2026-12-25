"""One command from the original course archive to verified predictions."""
import argparse
from pathlib import Path
import subprocess
import sys
from dataset import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'reproduced')
    parser.add_argument('--device',choices=['cuda','cpu'])
    parser.add_argument('--frozen',action='store_true')
    parser.add_argument('--reuse-features',action='store_true')
    a=parser.parse_args()
    archive=a.archive.resolve(strict=True)
    out=a.out.resolve()
    if out==(ROOT/'results').resolve():
        parser.error('Choose a new output folder.')
    def run(script,*args):
        print('Running',script,flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8','-u',ROOT/script,*args],check=True)
    run('checks.py')
    if not a.reuse_features:
        run('fetch.py')
        run('encode.py',archive,*(['--device',a.device] if a.device else []))
    run('run.py',archive,'--out',out,*(['--frozen'] if a.frozen else []))
    run('verify.py','--archive',archive,'--out',out)
    for p in sorted((ROOT/'results').rglob('*')):
        if p.is_file():
            rel=p.relative_to(ROOT/'results')
            print(rel,'identical' if (out/rel).read_bytes()==p.read_bytes() else 'different')


if __name__=='__main__':
    main()
