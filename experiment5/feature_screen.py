"""Explore frozen views on the original three exact-duplicate development splits only."""

from pathlib import Path
import argparse
import json
import csv

import numpy as np
from threadpoolctl import threadpool_limits

from dataset import ROOT, LABELS
from fusion import measures
from kernels import Settings, train_similarity, fit, make_views

ORIGINAL = (42, 137, 2027)
OPTIONS = {
    'crop': (('roberta', 'clip'), ('crop',)),
    'full': (('roberta', 'clip'), ('full',)),
    'two': (('roberta', 'clip'), ('crop', 'full')),
    'sig': (('roberta', 'sig_text'), ('sig_image',)),
    'add_image': (('roberta', 'clip'), ('crop', 'full', 'sig_image')),
    'add_patch': (('roberta', 'clip'), ('crop', 'full', 'patches')),
    'all': (('roberta', 'clip', 'sig_text'), ('crop', 'full', 'sig_image')),
    'hybrid': (('roberta', 'clip', 'sig_text'), ('crop', 'full', 'sig_image', 'patches')),
    'paired': (('roberta', 'clip', 'sig_text'), ('crop', 'sig_image')),
    'hybrid_crop': (('roberta', 'clip', 'sig_text'), ('crop', 'sig_image', 'patches')),
}


def choose(means):
    """Choose one configuration on the original folds; never read the strict confirmation splits."""
    candidates = list(means)
    simple = [k for k in candidates if k.split('/')[0] in ('crop', 'full', 'two')]
    best = max(simple, key=lambda k: means[k][3])
    base = means[best]
    # A second large encoder must earn its extra download on the development rows.
    eligible = [
        k
        for k in candidates
        if k not in simple
        and not k.startswith('sig/')
        and means[k][3] - base[3] >= 0.0025
        and means[k][0] - base[0] >= -0.001
        and means[k][2] - base[2] >= -0.005
    ]
    selected = max(eligible, key=lambda k: means[k][3]) if eligible else best
    group, w, beta = selected.split('/')
    t, v = OPTIONS[group]
    return dict(
        reference=best,
        selected=selected,
        eligible=eligible,
        text=t,
        image=v,
        image_weight=float(w[1:]),
        beta=float(beta[1:]),
        gamma=2.0,
        ridge=0.2,
    )


def screen(views, folder):
    cols = ('accuracy', 'macro_f1', 'neutral_f1', 'score')
    rows = {}
    designs = {name: spec for name, spec in OPTIONS.items() if set(spec[0] + spec[1]) <= set(views)}
    for seed in ORIGINAL:
        sub = folder if seed == 42 else folder / f'seed{seed}'
        with (sub / 'validation.csv').open(encoding='utf8') as fp:
            valid = list(csv.DictReader(fp))
        y = np.array([LABELS.index(r['truth']) for r in valid])
        folds = np.asarray([int(r['fold']) for r in valid])
        pred = {}
        for k in range(5):
            tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            n = len(tr)
            sims = {key: train_similarity(x, tr, va) for key, x in views.items()}

            def group(keys):
                return sum(sims[key] for key in keys) / len(keys)

            for name, (tk, vk) in designs.items():
                t, v = group(tk), group(vk)
                for w in (0.5, 0.6):
                    cfg = Settings(image_weight=w)
                    model = fit(cfg, y[tr], t[:n], v[:n])
                    raw = model.raw(t[n:], v[n:])
                    for beta in (0.15, 0.20, 0.25, 0.30):
                        key = f'{name}/w{w:.2f}/b{beta:.2f}'
                        p = pred.setdefault(key, np.full(len(y), -1))
                        p[va] = (raw / model.prior**beta).argmax(1)
            print('Development', seed, k, flush=True)
        for key, p in pred.items():
            assert np.all(p >= 0)
            m = measures(y, p)
            rows.setdefault(key, []).append([m['accuracy'], m['macro_f1'], m['f1'][1], m['score']])
    means = {key: np.mean(scores, 0).tolist() for key, scores in rows.items()}
    for name in designs:
        for field in (0, 3):
            key = max(
                (key for key in means if key.startswith(name + '/')), key=lambda k: means[k][field]
            )
            print(key, np.round(100 * np.array(means[key]), 3))
    return dict(columns=cols, seeds=ORIGINAL, by_seed=rows, means=means, choice=choose(means))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'cache' / 'features.npz')
    p.add_argument('--full', type=Path, default=ROOT / 'cache' / 'uncropped.npz')
    p.add_argument('--sig', type=Path)
    p.add_argument('--folder', type=Path, default=ROOT / 'results')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    with threadpool_limits(2), np.load(a.input) as main, np.load(a.full) as full:
        with (a.folder / 'validation.csv').open(encoding='utf8') as fp:
            ids = [r['guid'] for r in csv.DictReader(fp)]
        assert np.array_equal(main['ids'][: len(ids)], ids)
        assert np.array_equal(main['ids'], full['ids'])
        if a.sig:
            with np.load(a.sig) as sig:
                assert np.array_equal(main['ids'], sig['ids'])
                views = make_views(main, full, sig)
        else:
            views = make_views(main, full)
        result = screen(views, a.folder)
        a.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8', newline='\n')
