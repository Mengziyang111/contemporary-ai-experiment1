"""One fixed candidate against the nested reference on paired, stricter validation splits."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np

from analyze import read, save
from dataset import ROOT, LABELS, write_predictions
from fusion import measures
from kernels import Settings, aggregate, fit, make_views, partition
from stability import group_matrices, metrics_from_matrix
from visual_groups import inspect

SEEDS = (31415, 27182, 16180)
ORDER = ('accuracy', 'macro_f1', 'neutral_f1', 'score')
CONFIG = Settings(image_weight=0.6, beta=0.25)
TEXT = ('roberta', 'clip', 'sig_text')
IMAGE = ('crop', 'sig_image', 'patches')
CONTROLS = (
    'product',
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
SHUFFLES = 200
RESAMPLES = 2000


def save_csv(file, columns, rows):
    with file.open('w', encoding='utf8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(columns)
        writer.writerows(rows)


def supplement(file, expected, data):
    with np.load(file, allow_pickle=False) as f:
        if f['signature'].item() != expected or not np.array_equal(f['ids'], data['ids']):
            raise ValueError(f'{file} is missing, stale or in a different order')
        return {key: f[key] for key in f if key not in ('signature', 'ids')}


def read_views(data, features):
    from uncropped import extra_signature, OUTPUT

    full = supplement(OUTPUT, extra_signature(data), data)
    sig = None
    if set(TEXT + IMAGE) & {'sig_image', 'sig_text', 'patches'}:
        from siglip_features import stamp, OUTPUT as sigpath

        sig = supplement(sigpath, stamp(data), data)
    views = make_views(features, full, sig)
    views.update(center=features['center'], uncropped=full['full_view'])
    return views, full['retained'][: len(data['y'])]


def value(m):
    return [m['accuracy'], m['macro_f1'], m['f1'][1], m['score']]


def decide(trials):
    differences = []
    for seed in SEEDS:
        result = trials[str(seed)]['metrics']
        new, old = value(result['product']), value(result['fusion'])
        differences.append([a - b for a, b in zip(new, old)])
    average = [sum(xs) / len(xs) for xs in zip(*differences)]
    checks = [x >= 0 for row in differences for x in row[:2]] + [average[2] >= 0, average[3] >= 0.003]
    return dict(
        deployed='product' if all(checks) else 'fusion',
        checks=checks,
        delta_order=ORDER,
        deltas=differences,
        mean_delta=average,
    )


def fit_fold(views, tr, va, y, seed, fold):
    """Both keep_* conditions and no_correction use the very same dual coefficients."""
    (t, v), (qt, qv) = partition(views, tr, va, TEXT, IMAGE)
    yt = y[tr]
    model = fit(CONFIG, yt, t, v)
    raw = model.raw(qt, qv)
    val = dict(
        product=(raw / model.prior**CONFIG.beta).argmax(1),
        keep_text=model.predict(text=qt),
        keep_image=model.predict(image=qv),
        refit_text=fit(CONFIG, yt, text=t).predict(text=qt),
        refit_image=fit(CONFIG, yt, image=v).predict(image=qv),
        additive=fit(replace(CONFIG, kind='additive'), yt, t, v).predict(qt, qv),
        linear=fit(replace(CONFIG, kind='linear'), yt, t, v).predict(qt, qv),
        no_correction=raw.argmax(1),
    )
    for label, ts, vs in [
        ('full_only', TEXT, ('full', 'sig_image', 'patches')),
        ('without_sig', ('roberta', 'clip'), ('crop',)),
        ('without_sig_text', ('roberta', 'clip'), ('crop', 'sig_image', 'patches')),
        ('without_sig_image', ('roberta', 'clip', 'sig_text'), ('crop',)),
        ('both_frames', ('roberta', 'clip', 'sig_text'), ('crop', 'full', 'sig_image', 'patches')),
        ('without_patches', ('roberta', 'clip', 'sig_text'), ('crop', 'sig_image')),
        ('without_pool', ('roberta', 'clip', 'sig_text'), ('crop', 'patches')),
        ('no_flip', TEXT, tuple({'crop': 'center', 'full': 'uncropped'}.get(k, k) for k in IMAGE)),
    ]:
        tx = aggregate(views, tr, va, ts) if ts != TEXT else None
        vx = aggregate(views, tr, va, vs)
        dt, et = (t, qt) if tx is None else (tx[: len(tr)], tx[len(tr) :])
        val[label] = fit(CONFIG, yt, dt, vx[: len(tr)]).predict(et, vx[len(tr) :])
    assert tuple(val) == CONTROLS
    # Rearrange image rows only inside this outer validation fold. The product
    # factorization avoids recomputing the exponential for every permutation.
    wt, wv = 1 - CONFIG.image_weight, CONFIG.image_weight
    left = np.exp(CONFIG.gamma * wt * (qt - 1))
    right = np.exp(CONFIG.gamma * wv * (qv - 1))

    def permuted(ix):
        return (model.prior + (left * right[ix]) @ model.dual) / model.prior**CONFIG.beta

    np.testing.assert_allclose(permuted(np.arange(len(va))), model.scores(qt, qv), atol=1e-11)
    rng = np.random.default_rng([2030, seed, fold])
    null = np.array([permuted(rng.permutation(len(va))).argmax(1) for _ in range(SHUFFLES)])
    return val, raw, null, np.column_stack((model.scores(text=qt), model.scores(image=qv)))


def ambiguity(rows):
    """Bin each validation fold by the gap between its top two one-input scores."""
    buckets = {}
    for modality in ('text', 'image'):
        key = 'keep_' + modality
        assigned = np.full(len(rows), -1)
        margins = []
        for r in rows:
            values = sorted([float(r[modality + '_score_' + c]) for c in LABELS])
            margins.append(values[-1] - values[-2])
        for k in range(5):
            held = [i for i, r in enumerate(rows) if int(r['fold']) == k]
            order = sorted(held, key=lambda i: margins[i])
            for group, parts in enumerate(np.array_split(order, 4)):
                assigned[parts] = group
        assert min(assigned) == 0 and max(assigned) == 3
        buckets[modality] = []
        for k in range(4):
            cells = np.zeros((2, 2), dtype=int)
            for r in (rows[i] for i in np.flatnonzero(assigned == k)):
                cells[int(r[key] == r['truth']), int(r['product'] == r['truth'])] += 1
            buckets[modality].append(
                dict(
                    total=int(cells.sum()),
                    corrected=int(cells[0, 1]),
                    lost=int(cells[1, 0]),
                    both_right=int(cells[1, 1]),
                    both_wrong=int(cells[0, 0]),
                )
            )
    return buckets


def by_seed(views, data, folder, seed, retained):
    base = read(folder, 'validation')
    y = data['y']
    assert np.array_equal(data['ids'][: len(y)], [r['guid'] for r in base])
    assert [LABELS[i] for i in y] == [r['truth'] for r in base]
    fold = np.array([int(r['fold']) for r in base])
    preds = {key: np.full(len(y), -1, dtype=int) for key in CONTROLS}
    raw = np.full((len(y), 3), np.nan)
    null = np.full((SHUFFLES, len(y)), -1)
    single = np.full((len(y), 6), np.nan)
    for k in range(5):
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        print('Kernel', seed, k, 'train', len(tr), 'validate', len(va), flush=True)
        assert set(data['groups'][tr]).isdisjoint(data['groups'][va])
        val, raw[va], null[:, va], single[va] = fit_fold(views, tr, va, y, seed, k)
        for name, label in val.items():
            preds[name][va] = label
    assert all((x >= 0).all() for x in preds.values()) and (null >= 0).all()
    np.testing.assert_allclose(raw.sum(axis=1), 1, atol=1e-9)
    one_columns = [m + '_score_' + k for m in ('text', 'image') for k in LABELS]
    columns = ['guid', 'fold', 'truth', *CONTROLS, *['raw_' + k for k in LABELS], *one_columns]
    records = [
        [r['guid'], r['fold'], r['truth'], *[LABELS[p[i]] for p in preds.values()], *raw[i], *single[i]]
        for i, r in enumerate(base)
    ]
    save_csv(folder / 'kernel_oof.csv', columns, records)
    bins = ambiguity([dict(zip(columns, r, strict=True)) for r in records])
    for key in (
        'fusion',
        'plain',
        'early',
        'fixed',
        'entropy',
        'dual',
        'mlp',
        'cascade',
        'text_only',
        'image_only',
    ):
        preds[key] = np.array([LABELS.index(r[key]) for r in base])

    def evaluate(idx):
        return {key: measures(y[idx], p[idx]) for key, p in preds.items()}

    shuffles = np.array([value(measures(y, p)) for p in null])
    score = dict(
        metrics=evaluate(slice(None)),
        ambiguity=bins,
        folds=[evaluate(fold == k) for k in range(5)],
        image_area=[evaluate(retained < 2 / 3), evaluate(retained >= 2 / 3)],
        shuffle_values=shuffles.tolist(),
    )
    print('Paired score', seed, value(score['metrics']['product']), value(score['metrics']['fusion']))
    return score, [{**r, **{k: LABELS[p[i]] for k, p in preds.items()}} for i, r in enumerate(base)]


def paired_summary(groups, rows):
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max() + 1)
    others = [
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
    ]
    blocks = {k: [group_matrices(r, g, k) for r in rows] for k in ['product', *others]}
    rng = np.random.default_rng(2031)
    resampled = {k: [] for k in blocks}
    for _ in range(RESAMPLES // 100):
        draw = rng.integers(0, n, (100, n))
        counts = np.array([np.bincount(x, minlength=n) for x in draw], dtype=float)
        for k, mats in blocks.items():
            resampled[k].append(sum(metrics_from_matrix(counts @ m) for m in mats) / len(rows))
    sampled = {k: np.vstack(v) for k, v in resampled.items()}
    ci = {
        k: np.quantile(sampled['product'] - sampled[k], [0.025, 0.975], axis=0).tolist() for k in others
    }
    return dict(unit='content_group', groups=n, draws=RESAMPLES, seed=2031, order=ORDER, paired_95=ci)


def paired_counts(rows):
    """Counts per repeat, preserving class and direction of correction."""

    def net(row, key):
        corrected, lost = Counter(), Counter()
        for r in row:
            if (r['product'] == r['truth']) != (r[key] == r['truth']):
                changed = corrected if r['product'] == r['truth'] else lost
                changed[r['truth']] += 1
        return dict(
            corrected=[corrected[label] for label in LABELS], lost=[lost[label] for label in LABELS]
        )

    return {k: [net(r, k) for r in rows] for k in ['fusion', 'keep_text', 'keep_image', 'additive']}


def confirm(a, data, features, views, retained, evaluate_seed):
    groups, stats, observed = inspect(data)
    np.testing.assert_array_equal(observed, retained)
    updated = dict(
        data,
        groups=groups,
        stats=dict(data['stats'], components=stats['components'], largest_group=stats['largest_group']),
    )
    folder = a.out / 'confirmation'
    folder.mkdir(exist_ok=True, parents=True)
    save(folder, 'grouping', stats)
    save_csv(
        folder / 'groups.csv',
        ['guid', 'component', 'area'],
        zip(data['ids'][: len(groups)], groups, retained),
    )
    settings = SimpleNamespace(**vars(a))
    settings.out = folder
    settings.published = ROOT / 'results' / 'confirmation'
    trials, rows = {}, []
    for seed in SEEDS:
        evaluate_seed(settings, updated, features, seed)
        sub = folder / f'seed{seed}'
        trial, row = by_seed(views, updated, sub, seed, retained)
        save(sub, 'kernel', trial)
        trials[str(seed)] = trial
        rows.append(row)
    result = decide(trials)
    first = trials[str(SEEDS[0])]['metrics']
    means = {
        k: np.mean([value(t['metrics'][k]) for t in trials.values()], axis=0).tolist() for k in first
    }
    shuffled = np.mean([d['shuffle_values'] for d in trials.values()], axis=0)
    report = dict(
        config=asdict(CONFIG),
        text=TEXT,
        image=IMAGE,
        seeds=SEEDS,
        means=means,
        comparison=paired_summary(groups, rows),
        changes=paired_counts(rows),
        shuffle=dict(
            repeats=SHUFFLES,
            mean=shuffled.mean(0).tolist(),
            quantiles=np.quantile(shuffled, [0.025, 0.975], axis=0).tolist(),
        ),
        **result,
    )
    save(folder, 'decision', report)
    print('Final choice:', result['deployed'], result['mean_delta'], flush=True)
    return report


def deploy(folder, decision, data, views):
    """Write a single final test file, in the order of the course template."""
    if decision['deployed'] == 'fusion':
        source = read(folder, 'reference_scores')
        raw = scores = np.array([[float(r[key]) for key in LABELS] for r in source])
    elif decision['deployed'] == 'product':
        assert decision['config'] == asdict(CONFIG)
        assert tuple(decision['text']) == TEXT and tuple(decision['image']) == IMAGE
        y = data['y']
        tr, va = np.arange(len(y)), np.arange(len(y), len(data['ids']))
        train, query = partition(views, tr, va, TEXT, IMAGE)
        fitted = fit(CONFIG, y, *train)
        raw = fitted.raw(*query)
        scores = raw / fitted.prior**CONFIG.beta
    else:
        raise ValueError('Unknown deployed model')
    np.testing.assert_allclose(raw.sum(axis=1), 1, atol=1e-9)
    save_csv(
        folder / 'test_scores.csv',
        ['guid', *LABELS, *['raw_' + k for k in LABELS]],
        (
            [key, *score, *point]
            for key, score, point in zip(data['ids'][len(data['y']) :], scores, raw, strict=True)
        ),
    )
    write_predictions(data, scores.argmax(1), folder / 'test_without_label.txt')
    print('Final test counts', np.bincount(scores.argmax(1), minlength=3))
