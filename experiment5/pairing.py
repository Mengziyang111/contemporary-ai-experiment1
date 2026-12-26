"""Post-hoc image reassignment on fixed validation predictions.

This diagnostic alone may stratify by held-out sentiment. Labels never enter the
fit or an inference call. No deployment decision depends on this file.
"""

from statistics import mean

REPEATS = 200
STREAM = 2032


def joint_errors(rows):
    """Expected overlap under random reassignment, with class and fold fixed."""
    groups = {}
    for r in rows:
        pair = (r['fold'], r['truth'])
        text, image, n = groups.get(pair, (0, 0, 0))
        groups[pair] = (text + (r['keep_text'] != r['truth']), image + (r['keep_image'] != r['truth']), n + 1)

    both = [r for r in rows if r['keep_text'] != r['truth'] and r['keep_image'] != r['truth']]
    return dict(
        both_wrong=len(both),
        still_wrong=sum(r['product'] != r['truth'] for r in both),
        expected=sum(t * v / n for t, v, n in groups.values()),
    )


def summarize(records, seeds, counts):
    """Reconstruct the summary from integer counts, including in python -S mode."""
    assert set(records) == {str(s) for s in seeds} and sum(counts) > 0
    for data in records.values():
        assert len(data) == REPEATS
        for r in data:
            assert len(r) == 10 and all(type(x) is int and x >= 0 for x in r)
            assert [sum(r[i : i + 3]) for i in (0, 3, 6)] == counts
            assert r[-1] <= sum(counts)

    def stats(r):
        f = [2 * r[4 * j] / (counts[j] + sum(r[j:9:3])) for j in range(3)]
        return sum(r[:9:4]) / sum(counts), mean(f), f[1]

    def pooled(i):
        return list(map(mean, zip(*(stats(r[i]) for r in records.values()), strict=True)))

    def percentile(v, p):
        h = p * (len(v) - 1)
        j = int(h)
        return v[j] + (h - j) * (v[j + 1] - v[j])

    columns = [sorted(c) for c in zip(*(pooled(i) for i in range(REPEATS)), strict=True)]
    return dict(
        scope='Post-hoc only. Permute all image features together within fold and gold class.',
        rng=[STREAM, 'split_seed', 'fold'],
        columns='Row-major 3x3 confusion matrix, then number of unmoved rows',
        class_order=['negative', 'neutral', 'positive'],
        metrics=['accuracy', 'macro_f1', 'neutral_f1'],
        repeats=REPEATS,
        mean=list(map(mean, columns)),
        quantiles=[[percentile(c, p) for c in columns] for p in (0.025, 0.975)],
        mean_unmoved=mean(v[-1] for rows in records.values() for v in rows),
        records=records,
    )


def fold_permutations(seed, k, y, left, right, dual, prior, beta, original, image_only):
    """Score every possible image partner once. Only validation rows are reassigned."""
    import numpy as np

    n = len(y)
    idx = np.arange(n)
    # Raw scores for text i and image j. Both factors have a column per training row.
    cross = np.stack([(left * d) @ right.T for d in dual.T], axis=2) + prior
    np.testing.assert_allclose(cross[idx, idx], original, atol=1e-9, rtol=0)
    decisions = (cross / prior**beta).argmax(axis=2)

    # Replay the pre-specified unrestricted shuffle with the original RNG stream.
    rng = np.random.default_rng([2030, seed, k])
    unrestricted = np.array([decisions[idx, rng.permutation(n)] for _ in range(REPEATS)])

    rng = np.random.default_rng([STREAM, seed, k])
    blocks = [idx[y == c] for c in range(3)]
    permutations = np.empty((REPEATS, n), dtype=int)
    for row in permutations:
        for block in blocks:
            row[block] = rng.permutation(block)
    assert np.all(np.sort(permutations, axis=1) == idx)
    assert np.all(y[permutations] == y)
    # Text never moves. Swapping full image rows cannot alter the image-only confusion matrix.
    original_cm = np.bincount(3 * y + image_only, minlength=9)
    for row in permutations:
        assert np.array_equal(np.bincount(3 * y + image_only[row], minlength=9), original_cm)
    return unrestricted, decisions[idx, permutations], (permutations == idx).sum(axis=1)


def merge_folds(y, blocks, expected):
    """Aggregate all five folds before computing metrics, never average fold F1."""
    import numpy as np

    def cells(pred):
        return np.bincount(3 * y + pred, minlength=9)

    visited = np.zeros(len(y), dtype=int)
    shuffled = np.full((REPEATS, len(y)), -1, dtype=int)
    matched = np.full_like(shuffled, -1)
    kept = np.zeros(REPEATS, dtype=int)
    for valid, (a, b, fixed) in blocks:
        np.add.at(visited, valid, 1)
        shuffled[:, valid], matched[:, valid] = a, b
        kept += fixed
    assert np.all(visited == 1) and shuffled.min() >= 0 and matched.min() >= 0
    cm = np.stack([cells(v) for v in shuffled]).reshape(-1, 3, 3)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    f = 2 * tp / np.maximum(1, cm.sum(1) + cm.sum(2))
    a, m = tp.sum(1) / len(y), f.mean(1)
    values = np.column_stack((a, m, f[:, 1], 0.6 * a + 0.4 * m))
    np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0)
    return [cells(v).tolist() + [int(n)] for v, n in zip(matched, kept, strict=True)]
