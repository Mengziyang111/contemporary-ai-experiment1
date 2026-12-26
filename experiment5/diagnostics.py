"""Post-hoc diagnostics on fixed out-of-fold predictions. No fitting or deployment decisions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import re
from statistics import mean
import zipfile

ROOT = Path(__file__).resolve().parent
LABELS = ('negative', 'neutral', 'positive')
METHODS = ('product', 'fusion', 'keep_text', 'keep_image')


def load(path):
    with path.open(encoding='utf8', newline='') as source:
        return list(csv.DictReader(source))


def clean_case_sensitive(raw):
    text = html.unescape(raw.decode('gb18030').strip()).strip()
    text = re.sub(r'(?i)^RT\s+@\w+\s*:\s*', '', text)
    text = re.sub(r'(?i)(?:https?://|www\.)\S+', 'http', text)
    return ' '.join(re.sub(r'(?<!\w)@\w+', '@user', text).split())


def data_keys(path):
    ids, y, texts, images = [], [], [], []
    with zipfile.ZipFile(path) as z:
        (file,) = [n for n in z.namelist() if n.endswith('train.txt') and '__MACOSX' not in n]
        prefix = file[: -len('train.txt')] + 'data/'
        train = csv.DictReader(io.StringIO(z.read(file).decode('utf-8-sig')))
        for r in train:
            key = prefix + r['guid']
            ids.append(r['guid'])
            y.append(r['tag'])
            texts.append(clean_case_sensitive(z.read(key + '.txt')))
            images.append(hashlib.sha256(z.read(key + '.jpg')).digest())
    assert len(set(ids)) == len(ids) == 4000
    return ids, y, texts, images


def by_key(keys):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    return list(groups.values())


def conflicts(blocks, y):
    different = [ix for ix in blocks if len({y[i] for i in ix}) > 1]
    minimum = sum(len(ix) - max(Counter(y[i] for i in ix).values()) for ix in different)
    return different, dict(
        groups=len(different), records=sum(map(len, different)), label_disagreement_floor=minimum
    )


def key_summary(path, groups):
    ids, y, texts, images = data_keys(path)
    both = by_key(zip(texts, images))
    conflict, stats = conflicts(both, y)
    text_blocks = by_key(texts)

    def meaningful(i):
        key = texts[i].casefold().replace('@user', '').replace('http', '')
        return bool(re.search(r'\w', key))

    def crossing(blocks, codes):
        return [ix for ix in blocks if len({codes[i] for i in ix}) > 1]

    common = crossing(text_blocks, groups)
    assert not crossing(both, groups) and not crossing(by_key(images), groups)
    assert not any(meaningful(i) for ix in common for i in ix)
    informative = [ix for ix in text_blocks if meaningful(ix[0]) and len({images[i] for i in ix}) > 1]
    varied, contrast = conflicts(informative, y)
    info = dict(
        train=len(ids),
        exact_joint_conflicts=stats,
        distinct_pictures_same_text_conflicts=contrast,
        placeholder_rows=sum(not meaningful(i) for i in range(len(ids))),
        placeholder_keys_crossing_components=len(common),
        rows_on_those_keys=sum(map(len, common)),
    )
    return (ids, y, images, both, text_blocks, conflict, varied, common, info)


def scores(y, p, ix):
    cm = [[0] * 3 for _ in range(3)]
    for i in ix:
        cm[LABELS.index(y[i])][LABELS.index(p[i])] += 1
    f = [2 * cm[k][k] / max(sum(cm[k]) + sum(row[k] for row in cm), 1) for k in range(3)]
    return [sum(cm[k][k] for k in range(3)) / len(ix), mean(f), f[1]]


def analyze(path, output):
    folder = output / 'confirmation'
    table = load(folder / 'groups.csv')
    groups = [r['component'] for r in table]
    ids, y, images, both, text_blocks, conflict, varied, common, info = key_summary(path, groups)
    assert ids == [r['guid'] for r in table]
    all_rows = set(range(len(y)))
    bad = {i for ix in conflict for i in ix}
    shared = {i for ix in common for i in ix}
    mixed = {i for ix in varied for i in ix}
    sets = dict(
        all=all_rows,
        no_shared_placeholders=all_rows - shared,
        no_joint_conflicts=all_rows - bad,
        exclude_both=all_rows - (shared | bad),
        same_text_distinct_images_conflicting_labels=mixed,
    )
    outcomes, seeds = {}, (31415, 27182, 16180)
    for seed in seeds:
        sub = folder / f'seed{seed}'
        kernels = load(sub / 'kernel_oof.csv')
        baseline = load(sub / 'validation.csv')
        for rows in (kernels, baseline):
            assert [r['guid'] for r in rows] == ids and [r['truth'] for r in rows] == y
        folds = [r['fold'] for r in kernels]
        assert folds == [r['fold'] for r in baseline]

        def crosses(block):
            return len({folds[i] for i in block}) > 1

        seen = [ix for ix in text_blocks if crosses(ix)]
        assert all(ix in common for ix in seen)
        assert not any(map(crosses, both)) and not any(map(crosses, by_key(images)))
        predictions = {m: [r[m] for r in (baseline if m == 'fusion' else kernels)] for m in METHODS}
        different = {
            m: sum(len({p[i] for i in ix}) != 1 for ix in conflict) for m, p in predictions.items()
        }
        err = {m: sum(y[i] != p[i] for i in bad) for m, p in predictions.items()}
        outcomes[str(seed)] = dict(
            shared_text_keys=len(seen),
            shared_text_rows=sum(map(len, seen)),
            shared_image_rows=0,
            shared_joint_rows=0,
            inconsistent_joint_predictions=different,
            joint_conflict_errors=err,
            subsets={k: {m: scores(y, p, ix) for m, p in predictions.items()} for k, ix in sets.items()},
        )
    summaries = {}
    for key, ix in sets.items():
        averaged = {
            m: [mean(col) for col in zip(*(r['subsets'][key][m] for r in outcomes.values()))]
            for m in METHODS
        }
        change = [a - b for a, b in zip(averaged['product'], averaged['fusion'])]
        summaries[key] = dict(
            n=len(ix),
            neutral=sum(y[i] == 'neutral' for i in ix),
            means=averaged,
            product_minus_fusion=change,
        )
    return dict(
        scope='Post-hoc rescoring only; models, splits and deployment unchanged',
        metrics=['accuracy', 'macro_f1', 'neutral_f1'],
        data=info,
        by_seed=outcomes,
        subsets=summaries,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, default=ROOT / 'results')
    p.add_argument('--write', action='store_true', help='Save diagnostics in a separate reproduced run.')
    a = p.parse_args()
    if not __debug__:
        p.error('Use the standard interpreter without -O')
    result = analyze(a.archive, a.out)
    target = a.out / 'confirmation' / 'diagnostics.json'
    if a.write:
        if target.resolve().is_relative_to((ROOT / 'results').resolve()):
            p.error('Keep the release intact. Choose a separate --out folder.')
        target.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8', newline='\n')
    else:
        assert result == json.loads(target.read_text(encoding='utf8'))
    print('PASS conflicting pairs and fixed-prediction sensitivity analysis', result['data'])


if __name__ == '__main__':
    main()
