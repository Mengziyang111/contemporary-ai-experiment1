"""Audit the published experiment outputs offline using the Python standard library."""

import argparse
from collections import Counter
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev
import zipfile

ROOT = Path(__file__).resolve().parent
LABELS = ['negative', 'neutral', 'positive']
LABEL_INDEX = {label: i for i, label in enumerate(LABELS)}
OUTER = ('0', '1', '2', '3', '4')
MODELS = (*OUTER, 'full')
REPEAT_SEEDS = (137, 2027)
INNER = ('0', '1', '2', '3')
PROB_COLS = [f'{mode}_{label}' for mode in ('text', 'image') for label in LABELS]
GATES = ('fixed', 'entropy', 'dual', 'offset')
BETA = (0.0, 0.15, 0.30, 0.45, 0.60)
C_GRID = (0.25, 2.0, 16.0)
TEXT = ('lexical', 'clean_cls', 'sentiment', 'clip_text')
HEADS = (*TEXT, 'texts_cls', 'center', 'views', 'early')
META = ('mlp', 'plain', 'balanced', 'cascade')
METHODS = [
    *GATES,
    'fusion',
    'text_only',
    'image_only',
    'text_tuned',
    'image_tuned',
    'no_prior',
    'first_rule',
    'fixed_rule',
    'late_clip',
    'no_flip',
    'majority',
    *HEADS,
    *META,
    'no_tfidf',
    'no_roberta',
    'no_clip_text',
    'no_sentiment',
    'plain_text_only',
    'plain_image_only',
]


def read_csv(path, columns):
    with path.open(encoding='utf8', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == columns, f'Unexpected columns in {path.name}'
        rows = list(reader)
    assert all(None not in row and None not in row.values() for row in rows), path.name
    return rows


def assert_close(actual, expected, context):
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10), (
        f'{context}: expected {expected}, got {actual}'
    )


def probabilities(row, columns):
    values = tuple(float(row[name]) for name in columns)
    assert all(math.isfinite(value) and 0 <= value <= 1 for value in values), row['guid']
    assert_close(sum(values), 1, row['guid'])
    return values


def entropy(values):
    return -sum(value * math.log(max(value, 1e-12)) for value in values) / math.log(3)


def meta_features(t, v, ht, hv):
    return (*t, *v, ht, hv, 0.5 * sum(abs(a - b) for a, b in zip(t, v)))


def image_weight(gate, alpha, ht, hv):
    if gate == 'fixed':
        return alpha
    if gate == 'dual':
        a = alpha * (1 - hv + 1e-6)
        b = (1 - alpha) * (1 - ht + 1e-6)
        return a / (a + b)
    assert gate in ('entropy', 'offset'), gate
    return alpha * ht


def interpolate(t, v, weight):
    a, b, c = t
    d, e, f = v
    other = 1 - weight
    return other * a + weight * d, other * b + weight * e, other * c + weight * f


def argmax(values):
    a, b, c = values
    if a >= b and a >= c:
        return 0
    return 1 if b >= c else 2


def correction(prior, cfg):
    return tuple(value ** cfg['beta'] for value in prior), cfg.get('mult', (1.0, 1.0, 1.0))


def adjust(raw, prior, cfg):
    denominators, multiplier = correction(prior, cfg)
    return tuple(a * b / c for a, b, c in zip(raw, multiplier, denominators))


def summary(counts):
    matrix = [counts[i : i + 3] for i in range(0, 9, 3)]
    true_positive = [matrix[i][i] for i in range(3)]
    f1 = [
        2 * true_positive[i] / max(1, sum(matrix[i]) + sum(row[i] for row in matrix)) for i in range(3)
    ]
    acc = sum(true_positive) / sum(counts)
    macro = sum(f1) / 3
    return {'accuracy': acc, 'macro_f1': macro, 'score': 0.6 * acc + 0.4 * macro, 'f1': f1, 'cm': matrix}


def grid_entry(rows, prior, cfg):
    (da, db, dc), (ma, mb, mc) = correction(prior, cfg)
    counts = [0] * 9
    for (a, b, c), truth in rows:
        a, b, c = a * ma / da, b * mb / db, c * mc / dc
        winner = 0 if a >= b and a >= c else (1 if b >= c else 2)
        counts[truth + winner] += 1
    reported = summary(counts)
    return {'cfg': cfg, **{key: reported[key] for key in ('accuracy', 'macro_f1', 'score')}}


def best(rows):
    return max(rows, key=lambda row: row['score'])


def simple_cfg(gate, alpha, beta):
    return {'gate': gate, 'alpha': alpha, 'beta': beta}


def verify_grid(rows, info, model):
    prior = info['prior']
    counts = Counter(truth for _, _, _, _, truth in rows)
    assert prior == [counts[i] / len(rows) for i in (0, 3, 6)], f'{model}: class prior'
    grid = {}
    for gate in GATES[:3]:
        blended = {
            i: [
                (interpolate(t, v, image_weight(gate, i / 10, ht, hv)), truth)
                for t, v, ht, hv, truth in rows
            ]
            for i in range(1, 10)
        }
        grid[gate] = [
            grid_entry(blended[i], prior, simple_cfg(gate, i / 10, beta))
            for beta in BETA
            for i in range(1, 10)
        ]
    baseline = best(grid['entropy'])
    alpha = baseline['cfg']['alpha']
    blended = [(interpolate(t, v, alpha * ht), truth) for t, v, ht, _, truth in rows]
    grid['offset'] = [
        grid_entry(blended, prior, dict(simple_cfg('offset', alpha, 0.0), mult=[a / 10, b / 10, 1.0]))
        for a in range(10, 19, 2)
        for b in range(10, 27, 2)
    ]
    assert set(info['best']) == set(GATES), f'{model}: gate families'
    for gate in GATES:
        verify_entry(info['best'][gate], best(grid[gate]), f'{model}: {gate}')
    eligible = [
        row
        for gate in ('fixed', 'dual', 'offset')
        for row in grid[gate]
        if row['score'] - baseline['score'] >= 0.005 and row['accuracy'] >= baseline['accuracy'] - 0.002
    ]
    verify_entry(info['selected'], best(eligible) if eligible else baseline, f'{model}: selected')

    assert set(info['singles']) == {'text', 'image'}, f'{model}: single-modality choices'
    for index, mode in enumerate(('text', 'image')):
        single = [(row[index], row[-1]) for row in rows]
        chosen = best(grid_entry(single, prior, simple_cfg('fixed', 0.5, beta)) for beta in BETA)
        assert chosen['cfg'] == info['singles'][mode], f'{model}: {mode} rule'
    assert set(info['weights']) == set(TEXT), f'{model}: text heads'
    assert all(0 <= w <= 1 for w in info['weights'].values()), f'{model}: text weights'
    assert_close(sum(info['weights'].values()), 1, f'{model}: sum of text weights')
    assert set(info['C']) == set(info['brier']) == set(HEADS), f'{model}: base heads'
    for head, loss in info['brier'].items():
        assert len(loss) == len(C_GRID) and all(0 <= value <= 2 for value in loss), (model, head)
        assert info['C'][head] == C_GRID[loss.index(min(loss))], (model, head)

    # The means used to fill a missing modality must be learned from these OOF rows.
    feature_rows = [meta_features(t, v, ht, hv) for t, v, ht, hv, _ in rows]
    (means,) = matrix([info['meta']['mean']], 1, 9)
    for index, (actual, values) in enumerate(zip(means, zip(*feature_rows), strict=True)):
        assert_close(actual, math.fsum(values) / len(feature_rows), f'{model}: OOF feature mean {index}')


def verify_entry(actual, expected, context):
    assert actual['cfg'] == expected['cfg'], f'{context}: gate configuration'
    for key in ('accuracy', 'macro_f1', 'score'):
        assert_close(actual[key], expected[key], f'{context}: {key}')


def verify_splits(parts, validation, oof, ev, models=MODELS):
    guids = [row['guid'] for row in parts]
    assert len(guids) == len(set(guids)) == ev['stats']['labeled'] == 4000
    assert all(re.fullmatch(r'[0-9]+', guid) for guid in guids), 'Invalid training GUID'
    assert [row['guid'] for row in validation] == guids, 'Validation GUIDs or order'
    truth = {row['guid']: row['truth'] for row in validation}
    assert Counter(truth.values()) == ev['stats']['counts'], 'Training class counts'
    assert all(label in LABEL_INDEX for label in truth.values()), 'Unknown training label'
    by_outer = {fold: [] for fold in OUTER}
    groups = Counter(row['group'] for row in parts)
    assert len(groups) == ev['stats']['components'], 'Group count'
    assert max(groups.values()) == ev['stats']['largest_group'], 'Largest group'
    assigned_outer = {}
    for part, row in zip(parts, validation, strict=True):
        group, fold = part['group'], part['outer']
        assert fold in OUTER and row['fold'] == fold, (part['guid'], fold)
        assert assigned_outer.setdefault(group, fold) == fold, f'Group {group} crosses outer folds'
        by_outer[fold].append(row)
    assert all(by_outer.values()), 'Missing outer fold'

    inner_data = {}
    records = iter(oof)
    for model in models:
        assigned_inner = {}
        data = []
        labels_by_fold = {fold: Counter() for fold in INNER}
        for part in parts:
            fold, guid, group = part[f'inner_{model}'], part['guid'], part['group']
            if model == part['outer']:
                assert fold == '-1', (model, guid, 'outer holdout assigned to inner fold')
                continue
            assert fold in INNER, (model, guid, 'missing inner fold')
            assert assigned_inner.setdefault(group, fold) == fold, (model, group)
            row = next(records, None)
            assert row is not None and (row['model'], row['guid'], row['fold']) == (model, guid, fold), (
                model,
                guid,
                fold,
                'OOF row missing, out of order or mismatched',
            )
            label = truth[guid]
            t, v = probabilities(row, PROB_COLS[:3]), probabilities(row, PROB_COLS[3:])
            data.append((t, v, entropy(t), entropy(v), 3 * LABEL_INDEX[label]))
            labels_by_fold[fold][label] += 1
        assert all(labels_by_fold.values()), (model, 'empty inner fold')
        full = sum(labels_by_fold.values(), Counter())
        assert all(set(full - fold_counts) == set(LABELS) for fold_counts in labels_by_fold.values()), (
            model,
            'inner training split lacks a class',
        )
        inner_data[model] = data
    assert next(records, None) is None, 'Unexpected extra OOF rows'
    return truth, by_outer, inner_data


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def matrix(values, rows, cols):
    assert len(values) == rows and all(len(row) == cols for row in values), 'Meta-model shape'
    for row in values:
        assert all(math.isfinite(x) for x in row), 'Nonfinite meta-model coefficient'
    return values


def linear(x, coefficients, intercepts):
    return tuple(
        sum(a * b for a, b in zip(x, row)) + bias for row, bias in zip(coefficients, intercepts)
    )


def standardized(t, v, ht, hv, center, scale):
    features = meta_features(t, v, ht, hv)
    return tuple((value - m) / s for value, m, s in zip(features, center, scale))


def plain_predictor(meta):
    center, scale = matrix([meta['mean'], meta['scale']], 2, 9)
    assert all(value > 0 for value in scale), 'Invalid meta-model feature scale'
    coef = matrix(meta['plain']['coef'], 3, 9)
    (intercept,) = matrix([meta['plain']['intercept']], 1, 3)

    def predict(t, v):
        x = standardized(t, v, entropy(t), entropy(v), center, scale)
        return linear(x, coef, intercept)

    return predict


def meta_predictor(meta, prior):
    mean, scale = matrix([meta['mean'], meta['scale']], 2, 9)
    assert all(value > 0 for value in scale), 'Invalid meta-model feature scale'
    input_weights = tuple(zip(*matrix(meta['mlp']['input'], 10, 8)))
    (output_weights,) = matrix([meta['mlp']['output']], 1, 9)
    logistic = {}
    for name, params, count in (
        ('plain', meta['plain'], 3),
        ('balanced', meta['balanced'], 3),
        ('neutral', meta['cascade']['neutral'], 1),
        ('positive', meta['cascade']['positive'], 1),
    ):
        logistic[name] = matrix(params['coef'], count, 9), matrix([params['intercept']], 1, count)[0]

    def predict(t, v, ht, hv):
        x = standardized(t, v, ht, hv, mean, scale)
        hidden = tuple(math.tanh(value) for value in linear((*x, 1.0), input_weights, (0.0,) * 8))
        weight = sigmoid(linear((*hidden, 1.0), (output_weights,), (0.0,))[0])
        mlp = adjust(interpolate(t, v, weight), prior, {'beta': 0.45})
        neutral = sigmoid(linear(x, *logistic['neutral'])[0])
        positive = sigmoid(linear(x, *logistic['positive'])[0])
        cascade = ((1 - neutral) * (1 - positive), neutral, (1 - neutral) * positive)
        return weight, {
            'mlp': argmax(mlp),
            'cascade': argmax(cascade),
            'plain': argmax(linear(x, *logistic['plain'])),
            'balanced': argmax(linear(x, *logistic['balanced'])),
        }

    return predict


def verify_validation(rows, info):
    prior = info['prior']
    selected = info['selected']['cfg']
    gates = {mode: info['best'][mode]['cfg'] for mode in GATES}
    gates.update(
        fusion=selected,
        no_prior=dict(selected, beta=0.0, mult=[1.0, 1.0, 1.0]),
        first_rule=simple_cfg('entropy', 0.6, 0.45),
        fixed_rule=simple_cfg('fixed', 0.5, 0.45),
    )
    predict_meta = meta_predictor(info['meta'], prior)
    predict_plain = plain_predictor(info['meta'])
    mean_text, mean_image = info['meta']['mean'][:3], info['meta']['mean'][3:6]
    for row in rows:
        guid = row['guid']
        t, v = probabilities(row, PROB_COLS[:3]), probabilities(row, PROB_COLS[3:])
        ht, hv = entropy(t), entropy(v)
        weight = image_weight(selected['gate'], selected['alpha'], ht, hv)
        assert_close(float(row['weight']), weight, f'{guid}: selected gate weight')
        weight_mlp, expected = predict_meta(t, v, ht, hv)
        assert_close(float(row['mlp_weight']), weight_mlp, f'{guid}: MLP gate weight')
        expected['plain_text_only'] = argmax(predict_plain(t, mean_image))
        expected['plain_image_only'] = argmax(predict_plain(mean_text, v))
        for name, cfg in gates.items():
            w = image_weight(cfg['gate'], cfg['alpha'], ht, hv)
            expected[name] = argmax(adjust(interpolate(t, v, w), prior, cfg))
        for mode, raw in (('text', t), ('image', v)):
            expected[f'{mode}_only'] = argmax(adjust(raw, prior, selected))
            expected[f'{mode}_tuned'] = argmax(adjust(raw, prior, info['singles'][mode]))
        expected['majority'] = argmax(prior)
        for name, label in expected.items():
            assert row[name] == LABELS[label], (guid, name, row[name], LABELS[label])


def verify_report(rows, reports, section, methods=METHODS):
    assert set(reports) == set(methods), f'{section}: reported methods'
    recomputed = {}
    for method in methods:
        counts = [0] * 9
        for row in rows:
            assert row[method] in LABEL_INDEX, (section, row['guid'], method, 'invalid label')
            counts[3 * LABEL_INDEX[row['truth']] + LABEL_INDEX[row[method]]] += 1
        expected, actual = summary(counts), reports[method]
        recomputed[method] = expected
        assert actual['cm'] == expected['cm'], (section, method, 'confusion matrix')
        assert len(actual['f1']) == 3, (section, method, 'F1 length')
        for label, value, ref in zip(LABELS, actual['f1'], expected['f1'], strict=True):
            assert_close(value, ref, f'{section}: {method} {label} F1')
        for key in ('accuracy', 'macro_f1', 'score'):
            assert_close(actual[key], expected[key], f'{section}: {method} {key}')
    return recomputed


def verify_fold_stats(ev):
    assert set(ev['fold_stats']) == set(METHODS), 'Fold summary methods'
    for method in METHODS:
        for metric in ('accuracy', 'macro_f1'):
            values = [ev['fold_metrics'][fold][method][metric] for fold in OUTER]
            actual = ev['fold_stats'][method][metric]
            assert_close(actual['mean'], mean(values), f'{method}: mean fold {metric}')
            assert_close(actual['sd'], stdev(values), f'{method}: standard deviation of fold {metric}')


def verify_test(test, scores, truth, info, stats, deployed):
    assert len(test) == len(scores) == stats['test'] == 511, 'Test row count'
    ids = {row['guid'] for row in test}
    assert len(ids) == len(test) and ids.isdisjoint(truth), 'Duplicate or overlapping test GUIDs'
    assert all(re.fullmatch(r'[0-9]+', guid) for guid in ids), 'Invalid test GUID'
    prior, cfg = info['prior'], info['selected']['cfg']
    predict_plain = plain_predictor(info['meta'])
    assert deployed in ('plain', 'fusion'), 'Unknown deployed model'
    for row, score in zip(test, scores, strict=True):
        guid = row['guid']
        assert guid == score['guid'], (guid, 'test score order')
        t, v = probabilities(score, PROB_COLS[:3]), probabilities(score, PROB_COLS[3:])
        values = probabilities(score, LABELS)
        if deployed == 'plain':
            logits = predict_plain(t, v)
            largest = max(logits)
            raw = tuple(math.exp(value - largest) for value in logits)
        else:
            weight = image_weight(cfg['gate'], cfg['alpha'], entropy(t), entropy(v))
            raw = adjust(interpolate(t, v, weight), prior, cfg)
        total = sum(raw)
        for label, actual, expected in zip(LABELS, values, raw, strict=True):
            assert_close(actual, expected / total, f'{guid}: {label} test score')
        assert row['tag'] == LABELS[argmax(values)] == LABELS[argmax(raw)], (guid, 'test label')


def text_key(raw):
    text = raw.decode('gb18030').strip()
    cleaned = html.unescape(text).strip()
    cleaned = re.sub(r'(?i)^RT\s+@\w+\s*:\s*', '', cleaned)
    cleaned = re.sub(r'(?i)(?:https?://|www\.)\S+', 'http', cleaned)
    cleaned = re.sub(r'(?<!\w)@\w+', '@user', cleaned)
    cleaned = ' '.join(cleaned.split()).casefold()
    if re.search(r'\w', cleaned.replace('@user', '').replace('http', '')):
        return cleaned
    return text.casefold()


def archive_components(archive, prefix, ids, train, template, n_labeled):
    parents = list(range(n_labeled))
    seen = {}
    digest = hashlib.sha256(train.encode() + template.encode())

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, guid in enumerate(ids):
        path = f'{prefix}data/{guid}'
        raw = archive.read(f'{path}.txt')
        jpeg_hash = hashlib.sha256(archive.read(f'{path}.jpg')).hexdigest()
        digest.update(hashlib.sha256(raw).digest())
        digest.update(jpeg_hash.encode())
        if i < n_labeled:
            for key in enumerate((text_key(raw), jpeg_hash)):
                if key[1]:
                    j = seen.setdefault(key, i)
                    a, b = root(i), root(j)
                    parents[max(a, b)] = min(a, b)
    return [str(root(i)) for i in range(n_labeled)], digest.hexdigest()


def verify_archive(path, output, parts, truth, test, manifest):
    with zipfile.ZipFile(path) as archive:
        (name,) = [
            key
            for key in archive.namelist()
            if key.endswith('test_without_label.txt') and '__MACOSX' not in key
        ]
        prefix = name[: -len('test_without_label.txt')]
        train = archive.read(f'{prefix}train.txt').decode('utf-8-sig')
        template = archive.read(name)
        template_text = template.decode('utf-8-sig')
        original_train = list(csv.DictReader(io.StringIO(train)))
        original_test = list(csv.DictReader(io.StringIO(template_text)))
        assert [(row['guid'], truth[row['guid']]) for row in parts] == [
            (row['guid'], row['tag']) for row in original_train
        ], 'Archive training GUIDs or labels'
        assert [(row['guid'], 'null') for row in test] == [
            (row['guid'], row['tag']) for row in original_test
        ], 'Archive test GUIDs or template labels'
        labels = iter(row['tag'].encode() for row in test)
        expected, count = re.subn(rb'(?<=,)null(?=\r?$)', lambda _: next(labels), template, flags=re.M)
        assert count == len(test) and output.read_bytes() == expected, 'Exact template bytes'
        ids = [row['guid'] for row in original_train + original_test]
        components, digest = archive_components(archive, prefix, ids, train, template_text, len(parts))
        assert [row['group'] for row in parts] == components, 'Archive duplicate components'
        assert manifest['dataset_sha256'] == digest, 'Archive dataset fingerprint'


def verify_seed(folder, models):
    ev = json.loads((folder / 'evaluation.json').read_text(encoding='utf8'))
    manifest = json.loads((folder / 'selection.json').read_text(encoding='utf8'))
    assert ev['methods'] == METHODS and ev['labels'] == LABELS, 'Method or class order'
    assert set(manifest['models']) == set(models), 'Selection model names'
    assert re.fullmatch(r'[a-f0-9]{64}', manifest['dataset_sha256']), 'Dataset fingerprint'
    assert set(ev['fold_metrics']) == set(OUTER), 'Reported outer fold names'
    parts = read_csv(folder / 'split.csv', ['guid', 'group', 'outer', *(f'inner_{k}' for k in models)])
    oof = read_csv(folder / 'oof.csv', ['model', 'guid', 'fold', *PROB_COLS])
    validation = read_csv(
        folder / 'validation.csv',
        ['guid', 'fold', 'truth', *METHODS, *PROB_COLS, 'weight', 'mlp_weight'],
    )
    truth, by_outer, inner_data = verify_splits(parts, validation, oof, ev, models)
    for name, rows in inner_data.items():
        verify_grid(rows, manifest['models'][name], name)
    for fold, rows in by_outer.items():
        verify_validation(rows, manifest['models'][fold])
        verify_report(rows, ev['fold_metrics'][fold], f'outer fold {fold}')
    metrics = verify_report(validation, ev['metrics'], 'all outer folds')
    verify_fold_stats(ev)
    return ev, manifest, parts, truth, metrics


def training_ids(parts, truth):
    return [(row['guid'], row['group'], truth[row['guid']]) for row in parts]


def partition_key(parts):
    # Fold numbers can be renamed without actually changing the held-out samples.
    return frozenset(frozenset(row['guid'] for row in parts if row['outer'] == fold) for fold in OUTER)


def verify_deployment(metrics_by_seed, stability):
    differences = []
    for seed in REPEAT_SEEDS:
        metrics = metrics_by_seed[seed]
        plain, fusion = metrics['plain'], metrics['fusion']
        da = plain['accuracy'] - fusion['accuracy']
        dm = plain['macro_f1'] - fusion['macro_f1']
        dn = plain['f1'][1] - fusion['f1'][1]
        differences.append((da, dm, dn, 0.6 * da + 0.4 * dm))
    means = tuple(mean(values) for values in zip(*differences))
    checks = [value >= 0 for row in differences for value in row[:2]]
    checks.extend((means[2] >= 0, means[3] >= 0.003))
    deployed = 'plain' if all(checks) else 'fusion'
    assert stability['deployed'] == deployed, f'Deployment rule requires {deployed}'
    assert stability['seeds'] == list(REPEAT_SEEDS), 'Deployment seeds'
    assert stability['checks'] == checks, 'Deployment threshold checks'
    assert stability['delta_order'] == ['accuracy', 'macro_f1', 'neutral_f1', 'score'], (
        'Difference order'
    )
    for seed, actual, expected in zip(REPEAT_SEEDS, stability['deltas'], differences, strict=True):
        for label, value, ref in zip(stability['delta_order'], actual, expected, strict=True):
            assert_close(value, ref, f'Seed {seed}: deployment {label} difference')
    for label, value, ref in zip(stability['delta_order'], stability['mean_delta'], means, strict=True):
        assert_close(value, ref, f'Mean deployment {label} difference')
    return deployed


NEW_SEEDS = (31415, 27182, 16180)
LOCKED = dict(image_weight=0.6, gamma=2.0, ridge=0.2, beta=0.25, kind='product')
T_VIEW = ['roberta', 'clip', 'sig_text']
V_VIEW = ['crop', 'sig_image', 'patches']
K_METHODS = [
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
]
REFERENCE = [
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
]
RAW_COLS = ['raw_' + c for c in LABELS]


def load_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def close_list(actual, expected, context):
    for a, b in zip(actual, expected, strict=True):
        assert_close(a, b, context)


def corrected_scores(row, prior, beta):
    # The raw regression scores sum to one but can be negative.
    raw = [float(row[k]) for k in RAW_COLS]
    assert all(math.isfinite(x) for x in raw)
    assert_close(sum(raw), 1, 'Sum of uncorrected scores')
    return [v / p**beta for v, p in zip(raw, prior, strict=True)]


def strict_groups(folder, parts):
    meta = load_json(folder / 'grouping.json')
    assert (meta['size'], meta['max_rmse'], meta['max_aspect_ratio_factor']) == (16, 2, 1.025)
    rows = read_csv(folder / 'groups.csv', ['guid', 'component', 'area'])
    assert [r['guid'] for r in rows] == [r['guid'] for r in parts]
    ratio = [float(r['area']) for r in rows]
    assert all(0 < x <= 1 for x in ratio)
    assert_close(meta['mean_center_retained'], mean(ratio), 'Retained image area')
    assert sum(x < 2 / 3 for x in ratio) == meta['below_two_thirds']
    # Replay the union independently, starting from the exact duplicates.
    parents = [int(r['group']) for r in parts]

    def top(i):
        while parents[i] != i:
            i = parents[i]
        return i

    seen = set()
    for i, j, distance in meta['edges']:
        assert 0 <= i < j < len(parts) and (i, j) not in seen
        assert parts[i]['group'] != parts[j]['group'] and 0 <= distance <= 16 * 16 * 3 * 4
        seen.add((i, j))
        a, b = top(i), top(j)
        parents[max(a, b)] = min(a, b)
    assert [int(r['component']) for r in rows] == [top(i) for i in range(len(rows))]
    sizes = Counter(r['component'] for r in rows)
    assert (len(sizes), max(sizes.values())) == (meta['components'], meta['largest_group'])
    return rows, ratio


def kernel_trial(folder, parts, models, ratio):
    trial = load_json(folder / 'kernel.json')
    single = [m + '_score_' + k for m in ('text', 'image') for k in LABELS]
    rows = read_csv(folder / 'kernel_oof.csv', ['guid', 'fold', 'truth', *K_METHODS, *RAW_COLS, *single])
    with (folder / 'validation.csv').open(encoding='utf8', newline='') as stream:
        for r, b, p in zip(rows, csv.DictReader(stream), parts, strict=True):
            for name in ('guid', 'fold', 'truth'):
                assert b[name] == r[name], (name, b['guid'])
            assert r['fold'] == p['outer']
            raw = [float(r[c]) for c in RAW_COLS]
            prior = models[r['fold']]['prior']
            assert r['product'] == LABELS[argmax(corrected_scores(r, prior, LOCKED['beta']))]
            assert r['no_correction'] == LABELS[argmax(raw)]
            r.update({k: b[k] for k in REFERENCE})
            for key in ('text', 'image'):
                x = [float(r[key + '_score_' + c]) for c in LABELS]
                assert all(map(math.isfinite, x)) and LABELS[argmax(x)] == r['keep_' + key]
                assert_close(
                    sum(v * p ** LOCKED['beta'] for v, p in zip(x, prior)), 1, 'Masked score sum'
                )
                x.sort()
                r[key + '_gap'] = x[-1] - x[-2]
    for name in ('text', 'image'):
        bins = [[] for _ in range(4)]
        for k in OUTER:
            order = sorted((r for r in rows if r['fold'] == k), key=lambda r: r[name + '_gap'])
            unit, extra = divmod(len(order), 4)
            for i, group in enumerate(bins):
                group.extend(order[i * unit + min(i, extra) : (i + 1) * unit + min(i + 1, extra)])
        for raw, record in zip(bins, trial['ambiguity'][name], strict=True):
            counts = Counter((r['keep_' + name] == r['truth'], r['product'] == r['truth']) for r in raw)
            assert record == dict(
                total=len(raw),
                corrected=counts[False, True],
                lost=counts[True, False],
                both_right=counts[True, True],
                both_wrong=counts[False, False],
            )
    methods = K_METHODS + REFERENCE
    metrics = verify_report(rows, trial['metrics'], 'New splits', methods)
    for f, sub in zip(OUTER, trial['folds'], strict=True):
        verify_report([r for r in rows if r['fold'] == f], sub, 'Kernel fold ' + f, methods)
    for small, sub in zip((True, False), trial['image_area'], strict=True):
        verify_report(
            [r for r, x in zip(rows, ratio, strict=True) if (x < 2 / 3) == small],
            sub,
            'Area control',
            methods,
        )
    shuffles = trial['shuffle_values']
    assert len(shuffles) == 200
    for a, m, n, s in shuffles:
        assert 0 <= a <= 1 and 0 <= m <= 1 and 0 <= n <= 1
        assert_close(s, 0.6 * a + 0.4 * m, 'Mismatch control')
    return rows, metrics, shuffles


def vector(m):
    return [m['accuracy'], m['macro_f1'], m['f1'][1], m['score']]


def verify_development():
    """Recompute the published feature-screening decision without NumPy."""
    report = load_json(ROOT / 'development.json')
    assert report['seeds'] == [42, 137, 2027]
    assert report['columns'] == ['accuracy', 'macro_f1', 'neutral_f1', 'score']
    assert set(report['by_seed']) == set(report['means']) and len(report['means']) == 80
    means = report['means']
    for name, rows in report['by_seed'].items():
        assert len(rows) == 3
        for a, m, n, s in rows:
            assert all(0 <= x <= 1 for x in (a, m, n)) and abs(a * 4000 - round(a * 4000)) < 1e-8
            assert_close(0.6 * a + 0.4 * m, s, 'Development score')
        close_list(means[name], [mean(v) for v in zip(*rows, strict=True)], 'Development means')
    small = [key for key in means if key.split('/')[0] in ('crop', 'full', 'two')]
    assert len(small) == 24
    base = max(small, key=lambda k: means[k][3])
    a, _, n, s = means[base]
    eligible = [
        k
        for k, x in means.items()
        if k not in small
        and not k.startswith('sig/')
        and x[3] - s >= 0.0025
        and x[0] - a >= -0.001
        and x[2] - n >= -0.005
    ]
    best = max(eligible, key=lambda k: means[k][3]) if eligible else base
    lock = report['choice']
    assert lock['reference'] == base and lock['eligible'] == eligible and lock['selected'] == best
    assert lock['text'] == T_VIEW and lock['image'] == V_VIEW
    assert all(lock[k] == LOCKED[k] for k in ('image_weight', 'beta', 'ridge', 'gamma'))
    _, w, beta = best.split('/')
    assert float(w[1:]) == LOCKED['image_weight'] and float(beta[1:]) == LOCKED['beta']
    print('PASS development screen, fixed model and encoder threshold', flush=True)


def verify_new_round(folder, old_parts, truth, identity, partitions):
    area = folder / 'confirmation'
    groups, ratios = strict_groups(area, old_parts)
    decision = load_json(area / 'decision.json')
    assert decision['config'] == LOCKED and decision['text'] == T_VIEW and decision['image'] == V_VIEW
    assert decision['seeds'] == list(NEW_SEEDS)
    order = ['accuracy', 'macro_f1', 'neutral_f1', 'score']
    assert decision['delta_order'] == order
    from pairing import joint_errors, summarize

    differences, all_scores, nulls, overlaps = [], [], [], []
    for index, seed in enumerate(NEW_SEEDS):
        sub = area / f'seed{seed}'
        ev, manifest, parts, labels, _ = verify_seed(sub, OUTER)
        assert manifest['dataset_sha256'] == identity and labels == truth
        assert [(r['guid'], r['group']) for r in parts] == [(r['guid'], r['component']) for r in groups]
        key = partition_key(parts)
        assert key not in partitions
        partitions.add(key)
        rows, metrics, shuffles = kernel_trial(sub, parts, manifest['models'], ratios)
        all_scores.append(metrics)
        nulls.append(shuffles)
        overlaps.append(joint_errors(rows))
        da = [a - b for a, b in zip(vector(metrics['product']), vector(metrics['fusion']))]
        close_list(decision['deltas'][index], da, 'Paired difference')
        differences.append(da)
        for control, by_seed in decision['changes'].items():
            for direction, won in [('corrected', True), ('lost', False)]:
                cnt = Counter(
                    r['truth']
                    for r in rows
                    if (r['product'] == r['truth']) == won and (r[control] == r['truth']) != won
                )
                assert by_seed[index][direction] == [cnt[x] for x in LABELS]
        print(
            f'PASS seed {seed}: nested baseline, strict groups, ablations, kernel scores and all folds',
            flush=True,
        )
    for k in K_METHODS + REFERENCE:
        expected = [mean(x) for x in zip(*(vector(m[k]) for m in all_scores))]
        close_list(decision['means'][k], expected, k + ' mean')
    avg = [sum(x) / len(x) for x in zip(*differences, strict=True)]
    close_list(decision['mean_delta'], avg, 'Mean improvement')
    checks = [v >= 0 for row in differences for v in row[:2]] + [avg[2] >= 0, avg[3] >= 0.003]
    assert decision['checks'] == checks
    assert decision['deployed'] == ('product' if all(checks) else 'fusion')
    ci = decision['comparison']
    assert (ci['unit'], ci['groups'], ci['draws'], ci['seed'], ci['order']) == (
        'content_group',
        len(set(r['component'] for r in groups)),
        2000,
        2031,
        order,
    )
    for low, high in ci['paired_95'].values():
        assert len(low) == len(high) == 4 and all(-1 <= l <= h <= 1 for l, h in zip(low, high))
    null = decision['shuffle']
    assert null['repeats'] == 200
    for j in range(4):
        values = sorted(mean(seed[i][j] for seed in nulls) for i in range(200))
        assert_close(null['mean'][j], mean(values), 'Mean mismatch score')
        for p, sub in zip((0.025, 0.975), null['quantiles'], strict=True):
            h = p * (len(values) - 1)
            lower = int(h)
            quantile = values[lower] + (h - lower) * (values[lower + 1] - values[lower])
            assert_close(sub[j], quantile, 'Permutation quantile')
    audit = load_json(area / 'pairing.json')
    assert audit.pop('overlap') == overlaps, 'Joint error counts'
    counts = [sum(k == label for k in truth.values()) for label in LABELS]
    assert audit == summarize(audit['records'], NEW_SEEDS, counts), 'Post-hoc permutation summary'
    print('PASS within-label image permutation counts, means and quantiles')
    return decision['deployed']


def verify_final(folder, test, reference, truth, selected):
    scores = read_csv(folder / 'test_scores.csv', ['guid', *LABELS, *RAW_COLS])
    prior = [sum(k == label for k in truth.values()) / len(truth) for label in LABELS]
    assert len(scores) == len(test) == len(reference) == 511
    for row, score, base in zip(test, scores, reference, strict=True):
        assert row['guid'] == score['guid'] == base['guid']
        expected = corrected_scores(score, prior, LOCKED['beta'] if selected == 'product' else 0)
        if selected == 'fusion':
            close_list(expected, probabilities(base, LABELS), 'Frozen reference')
        close_list([float(score[c]) for c in LABELS], expected, 'Final score')
        assert row['tag'] == LABELS[argmax(expected)]
    assert load_json(folder / 'analysis.json')['test_counts'] == Counter(r['tag'] for r in test)
    print(f'PASS deployment rule ({selected}), 511 final labels and corrected scores')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--archive', type=Path, help='Also check the original archive and exact template'
    )
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Do not run this verifier with python -O')
    folder = args.out
    verify_development()
    ev, manifest, parts, truth, _ = verify_seed(folder, MODELS)
    print('PASS seed 42: grouped splits, 6 x 180 fusion candidates, outer metrics')
    reference = training_ids(parts, truth)
    partitions = {partition_key(parts)}
    metrics_by_seed = {}
    for seed in REPEAT_SEEDS:
        repeat_folder = folder / f'seed{seed}'
        assert not any(
            (repeat_folder / name).exists() for name in ('test_without_label.txt', 'test_scores.csv')
        ), (seed, 'Test predictions belong only in the root directory')
        repeat_ev, repeat_manifest, repeat_parts, repeat_truth, metrics = verify_seed(
            repeat_folder, OUTER
        )
        assert repeat_manifest['dataset_sha256'] == manifest['dataset_sha256'], (
            seed,
            'dataset fingerprint',
        )
        assert repeat_ev['stats'] == ev['stats'], (seed, 'dataset statistics')
        assert training_ids(repeat_parts, repeat_truth) == reference, (
            seed,
            'training GUIDs, groups or labels',
        )
        partition = partition_key(repeat_parts)
        assert partition not in partitions, (seed, 'repeated outer partition')
        partitions.add(partition)
        metrics_by_seed[seed] = metrics
        print(f'PASS seed {seed}: grouped splits, 5 x 180 fusion candidates, outer metrics')
    stability = json.loads((folder / 'stability.json').read_text(encoding='utf8'))
    verify_deployment(metrics_by_seed, stability)
    output = folder / 'test_without_label.txt'
    test = read_csv(output, ['guid', 'tag'])
    copy = ROOT / 'test_without_label.txt'
    if folder.resolve() == (ROOT / 'results').resolve() and copy.is_file():
        assert output.read_bytes() == copy.read_bytes(), 'Submission copy differs from the final output'
    scores = read_csv(folder / 'reference_scores.csv', ['guid', *LABELS, *PROB_COLS])
    ref = [dict(guid=r['guid'], tag=LABELS[argmax(probabilities(r, LABELS))]) for r in scores]
    verify_test(ref, scores, truth, manifest['models']['full'], ev['stats'], 'fusion')
    selected = verify_new_round(folder, parts, truth, manifest['dataset_sha256'], partitions)
    verify_final(folder, test, scores, truth, selected)
    if args.archive:
        verify_archive(args.archive, output, parts, truth, test, manifest)
        extra = folder / 'confirmation' / 'diagnostics.json'
        if extra.is_file():
            from diagnostics import analyze as sensitivity

            assert load_json(extra) == sensitivity(args.archive, folder), 'Fixed-subset diagnostics'
            print('PASS conflicting input labels and fixed-subset sensitivity metrics')
        elif folder.resolve() == (ROOT / 'results').resolve():
            raise FileNotFoundError(extra)
        print(
            'PASS original labels, duplicate groups, dataset fingerprint and exact test template bytes'
        )


if __name__ == '__main__':
    main()
