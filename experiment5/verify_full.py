"""Independent replay of visual groups, similarity estimates, missing inputs and group intervals.

This deeper check uses the course archive and frozen features,
but never reuses a fitted classification head or the training kernel implementation.
"""

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from dataset import ROOT, LABELS, image
from verify import LOCKED, NEW_SEEDS, T_VIEW, V_VIEW, RAW_COLS
from pairing import fold_permutations, merge_folds, summarize, joint_errors


def read_csv(file):
    with file.open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp))


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def edges(data, folder):
    values, sizes = [], []
    n = len(data['y'])
    with zipfile.ZipFile(data['path']) as z:
        for guid in data['ids'][:n]:
            im = image(z.read(data['prefix'] + 'data/' + guid + '.jpg'))
            sizes.append(im.size)
            values.append(np.asarray(im.resize((16, 16), Image.Resampling.LANCZOS)).ravel())
    values = np.array(values, dtype=np.float64)
    observed = []
    # Exhaust all n(n-1)/2 pairs in blocks; no KD-tree or thumbnail prefilter.
    for start in range(0, n, 100):
        stop = min(start + 100, n)
        d2 = cdist(values[start:stop], values[start:], 'sqeuclidean')
        x, y = np.where(d2 <= 4 * 16 * 16 * 3)
        for i, j in zip(x, y):
            if i >= j or data['groups'][start + i] == data['groups'][start + j]:
                continue
            a, b = sizes[start + i]
            c, d = sizes[start + j]
            if 40 * max(a * d, b * c) <= 41 * min(a * d, b * c):
                observed.append([int(start + i), int(start + j), int(d2[i, j])])
    meta = read(folder / 'grouping.json')
    assert sorted(observed) == sorted(meta['edges'])
    weights = [float(r['area']) for r in read_csv(folder / 'groups.csv')]
    np.testing.assert_array_equal(weights, [min(s) / max(s) for s in sizes])
    print(
        'PASS exhaustive visual grouping:',
        n * (n - 1) // 2,
        'pairs,',
        len(observed),
        'new edges',
        flush=True,
    )


def ref_similarity(views, train, valid, names):
    # Concatenate normalized, individually centered embeddings. A single inner
    # product of the concatenation equals the average of the per-view cosines.
    def block(k):
        x = views[k].astype(np.float64)
        return normalize(x - x[train].mean(axis=0))

    z = np.column_stack([block(k) for k in names]) / np.sqrt(len(names))
    zt = z[train]
    return zt @ zt.T, z[valid] @ zt.T


def check_kernel(views, y, tr, va, rows, training, trial=None):
    t, qt = ref_similarity(views, tr, va, T_VIEW)
    v, qv = ref_similarity(views, tr, va, V_VIEW)
    w = LOCKED['image_weight']

    def joint(t, v):
        return np.exp(LOCKED['gamma'] * (1 - w) * (t - 1)) * np.exp(LOCKED['gamma'] * w * (v - 1))

    onehot = np.eye(3)[y[tr]]
    prior = onehot.mean(0)
    reg = KernelRidge(alpha=LOCKED['ridge'], kernel='precomputed').fit(joint(t, v), onehot - prior)
    actual = prior + reg.predict(joint(qt, qv))
    wanted = np.array([[float(r[k]) for k in RAW_COLS] for r in rows])
    np.testing.assert_allclose(actual, wanted, atol=1e-9, rtol=0)
    if training:
        for label, x in [('keep_text', qt), ('keep_image', qv)]:
            uncorrected = prior + reg.predict(np.exp(LOCKED['gamma'] * (x - 1)))
            scores = uncorrected / prior ** LOCKED['beta']
            fields = [label[5:] + '_score_' + c for c in LABELS]
            if fields[0] in rows[0]:
                np.testing.assert_allclose(
                    scores, [[float(r[k]) for k in fields] for r in rows], rtol=0, atol=1e-9
                )
            pred = np.argmax(scores, axis=1)
            assert [LABELS[i] for i in pred] == [r[label] for r in rows]

    if trial is not None:
        assert training
        predicted = (actual / prior ** LOCKED['beta']).argmax(1)
        assert [LABELS[i] for i in predicted] == [r['product'] for r in rows]
        left = np.exp(LOCKED['gamma'] * (1 - w) * (qt - 1))
        right = np.exp(LOCKED['gamma'] * w * (qv - 1))
        image_only = np.array([LABELS.index(r['keep_image']) for r in rows])
        return fold_permutations(
            *trial, y[va], left, right, reg.dual_coef_, prior, LOCKED['beta'], actual, image_only
        )


def intervals(report, groups, frames):
    meta = report['comparison']
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max() + 1)
    rng = np.random.default_rng(2031)
    # Draw one count vector at a time in the same order, then weight per-row
    # confusion cells directly, instead of multiplying per-group histograms.
    counts = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(2000)]).astype(
        np.float64
    )
    weight = counts[:, g]

    def resample(key):
        scores = []
        for frame in frames:
            truth = np.array([LABELS.index(r['truth']) for r in frame])
            predicted = np.array([LABELS.index(r[key]) for r in frame])
            cells = 3 * truth + predicted
            box = (weight @ np.eye(9)[cells]).reshape(len(weight), 3, 3)
            tp = np.diagonal(box, axis1=1, axis2=2)
            f = 2 * tp / np.maximum(1, box.sum(1) + box.sum(2))
            a = tp.sum(1) / box.sum((1, 2))
            m = f.mean(1)
            scores.append(np.stack([a, m, f[:, 1], 0.6 * a + 0.4 * m], axis=1))
        return np.mean(scores, axis=0)

    baseline = resample('product')
    assert set(meta['paired_95']) == set(
        (
            'fusion',
            'plain',
            'early',
            'keep_text',
            'keep_image',
            'refit_text',
            'refit_image',
            'additive',
            'linear',
            'no_correction',
            'full_only',
            'without_sig',
            'without_sig_text',
            'without_sig_image',
            'both_frames',
            'without_patches',
            'without_pool',
            'no_flip',
        )
    )
    for k, expected in meta['paired_95'].items():
        interval = np.percentile(baseline - resample(k), [2.5, 97.5], axis=0)
        np.testing.assert_allclose(interval, expected, atol=1e-12, rtol=0)
    print('PASS all paired intervals from per-row predictions and 2,000 shared draws', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    parser.add_argument('--write-pairing', action='store_true', help='Record the post-hoc diagnostic in a fresh run.')
    a = parser.parse_args()
    if a.write_pairing and a.out.resolve().is_relative_to((ROOT / 'results').resolve()):
        parser.error('Use a separate --out when writing the diagnostic.')
    if not __debug__:
        parser.error('Run without -O')
    from nested_heads import read_features
    from confirm import read_views

    data, features = read_features(a.archive)
    views, _ = read_views(data, features)
    folder = a.out / 'confirmation'
    edges(data, folder)
    frames, paired = [], {}
    y = data['y']
    for seed in NEW_SEEDS:
        sub = folder / f'seed{seed}'
        rows = read_csv(sub / 'kernel_oof.csv')
        baseline = read_csv(sub / 'validation.csv')
        assert all(
            r['guid'] == b['guid'] == g
            for r, b, g in zip(rows, baseline, data['ids'][: len(y)], strict=True)
        )
        frames.append([{**b, **r} for r, b in zip(rows, baseline)])
        fold = np.array([int(r['fold']) for r in rows])
        blocks = []
        for k in range(5):
            tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            block = check_kernel(views, y, tr, va, [rows[i] for i in va], True, (seed, k))
            blocks.append((va, block))
        paired[str(seed)] = merge_folds(y, blocks, read(sub / 'kernel.json')['shuffle_values'])
        print('PASS independent sklearn prediction replay and missing inputs:', seed, flush=True)
    report = read(folder / 'decision.json')
    if report['deployed'] == 'product':
        tr, va = np.arange(len(y)), np.arange(len(y), len(data['ids']))
        check_kernel(views, y, tr, va, read_csv(a.out / 'test_scores.csv'), False)
        print('PASS independent full-data refit and all raw test scores', flush=True)
    groups = np.array([int(r['component']) for r in read_csv(folder / 'groups.csv')])
    intervals(report, groups, frames)
    audit = summarize(paired, NEW_SEEDS, np.bincount(y, minlength=3).tolist())
    audit['overlap'] = [joint_errors(frame) for frame in frames]
    path = folder / 'pairing.json'
    if a.write_pairing:
        path.write_text(json.dumps(audit, separators=(',', ':')) + '\n', encoding='utf8', newline='\n')
    else:
        assert read(path) == audit
    print('PASS unrestricted shuffle replay and within-label image permutations', audit['mean'])


if __name__ == '__main__':
    with threadpool_limits(2):
        main()
