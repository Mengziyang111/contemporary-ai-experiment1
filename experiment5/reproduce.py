"""Reproduce, validate and compare with the published run, without overwriting it."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

from dataset import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, default=ROOT / 'reproduced')
    p.add_argument('--device', choices=['cuda', 'cpu'])
    p.add_argument('--frozen', action='store_true', help='Reuse checked inner choices and OOF outputs.')
    p.add_argument(
        '--reuse-features', action='store_true', help='Require local, matching frozen vectors.'
    )
    p.add_argument(
        '--exact', action='store_true', help='Fail on any byte difference from the published results.'
    )
    a = p.parse_args()
    archive = a.archive.resolve(strict=True)
    out = a.out.resolve()
    release = ROOT / 'results'
    if out.is_relative_to(release.resolve()) or release.resolve().is_relative_to(out):
        p.error('Choose a separate output folder.')

    def run(script, *args):
        print('Running', script, flush=True)
        subprocess.run([sys.executable, '-B', '-X', 'utf8', '-u', ROOT / script, *args], check=True)

    run('checks.py')
    if not a.reuse_features:
        device = ['--device', a.device] if a.device else []
        run('fetch.py', '--include-siglip')
        run('encode.py', archive, *device)
        run('uncropped.py', archive, *device)
        run('siglip_features.py', archive, *device)
    run('run.py', archive, '--out', out, *(['--frozen'] if a.frozen else []))
    run('diagnostics.py', archive, '--out', out, '--write')
    run('verify_full.py', archive, '--out', out, '--write-pairing')
    run('verify.py', '--archive', archive, '--out', out)
    changed = []
    files = [f for f in sorted(release.rglob('*')) if f.is_file()]
    for src in files:
        rel = src.relative_to(release)
        if src.read_bytes() != (out / rel).read_bytes():
            changed.append(rel)
    print('Byte-identical files:', len(files) - len(changed), '/', len(files))
    for rel in changed:
        print('Difference:', rel)

    def labels(folder):
        with (folder / 'test_without_label.txt').open(encoding='utf8', newline='') as f:
            return [r['tag'] for r in csv.DictReader(f)]

    diffs = sum(x != y for x, y in zip(labels(out), labels(release), strict=True))
    print('Changed labels:', diffs, '/ 511')
    if changed and a.exact:
        raise SystemExit('The current environment did not reproduce all published bytes.')


if __name__ == '__main__':
    main()
