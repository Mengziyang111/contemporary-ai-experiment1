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
BETA = (0., .15, .30, .45, .60)
C_GRID = (.25, 2., 16.)
TEXT = ('lexical', 'clean_cls', 'sentiment', 'clip_text')
HEADS = (*TEXT, 'texts_cls', 'center', 'views', 'early')
META = ('mlp', 'plain', 'balanced', 'cascade')
METHODS = [*GATES, 'fusion', 'text_only', 'image_only', 'text_tuned', 'image_tuned',
           'no_prior', 'first_rule', 'fixed_rule', 'late_clip', 'no_flip', 'majority',
           *HEADS, *META, 'no_tfidf', 'no_roberta', 'no_clip_text', 'no_sentiment',
           'plain_text_only', 'plain_image_only']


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
    return (*t, *v, ht, hv, .5 * sum(abs(a - b) for a, b in zip(t, v)))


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
    return tuple(value**cfg['beta'] for value in prior), cfg.get('mult', (1., 1., 1.))


def adjust(raw, prior, cfg):
    denominators, multiplier = correction(prior, cfg)
    return tuple(a * b / c for a, b, c in zip(raw, multiplier, denominators))


def summary(counts):
    matrix = [counts[i:i + 3] for i in range(0, 9, 3)]
    true_positive = [matrix[i][i] for i in range(3)]
    f1 = [2 * true_positive[i] / max(1, sum(matrix[i]) + sum(row[i] for row in matrix))
          for i in range(3)]
    acc = sum(true_positive) / sum(counts)
    macro = sum(f1) / 3
    return {'accuracy': acc, 'macro_f1': macro, 'score': .6 * acc + .4 * macro,
            'f1': f1, 'cm': matrix}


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
            i: [(interpolate(t, v, image_weight(gate, i / 10, ht, hv)), truth)
                for t, v, ht, hv, truth in rows]
            for i in range(1, 10)
        }
        grid[gate] = [grid_entry(blended[i], prior, simple_cfg(gate, i / 10, beta))
                      for beta in BETA for i in range(1, 10)]
    baseline = best(grid['entropy'])
    alpha = baseline['cfg']['alpha']
    blended = [(interpolate(t, v, alpha * ht), truth) for t, v, ht, _, truth in rows]
    grid['offset'] = [
        grid_entry(blended, prior, dict(simple_cfg('offset', alpha, 0.), mult=[a / 10, b / 10, 1.]))
        for a in range(10, 19, 2) for b in range(10, 27, 2)
    ]
    assert set(info['best']) == set(GATES), f'{model}: gate families'
    for gate in GATES:
        verify_entry(info['best'][gate], best(grid[gate]), f'{model}: {gate}')
    eligible = [row for gate in ('fixed', 'dual', 'offset') for row in grid[gate]
                if row['score'] - baseline['score'] >= .005
                and row['accuracy'] >= baseline['accuracy'] - .002]
    verify_entry(info['selected'], best(eligible) if eligible else baseline, f'{model}: selected')

    assert set(info['singles']) == {'text', 'image'}, f'{model}: single-modality choices'
    for index, mode in enumerate(('text', 'image')):
        single = [(row[index], row[-1]) for row in rows]
        chosen = best(grid_entry(single, prior, simple_cfg('fixed', .5, beta)) for beta in BETA)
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
    means, = matrix([info['meta']['mean']], 1, 9)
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
                model, guid, fold, 'OOF row missing, out of order or mismatched'
            )
            label = truth[guid]
            t, v = probabilities(row, PROB_COLS[:3]), probabilities(row, PROB_COLS[3:])
            data.append((t, v, entropy(t), entropy(v), 3 * LABEL_INDEX[label]))
            labels_by_fold[fold][label] += 1
        assert all(labels_by_fold.values()), (model, 'empty inner fold')
        full = sum(labels_by_fold.values(), Counter())
        assert all(set(full - fold_counts) == set(LABELS) for fold_counts in labels_by_fold.values()), (
            model, 'inner training split lacks a class'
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
    return tuple(sum(a * b for a, b in zip(x, row)) + bias
                 for row, bias in zip(coefficients, intercepts))


def standardized(t, v, ht, hv, center, scale):
    features = meta_features(t, v, ht, hv)
    return tuple((value - m) / s for value, m, s in zip(features, center, scale))


def plain_predictor(meta):
    center, scale = matrix([meta['mean'], meta['scale']], 2, 9)
    assert all(value > 0 for value in scale), 'Invalid meta-model feature scale'
    coef = matrix(meta['plain']['coef'], 3, 9)
    intercept, = matrix([meta['plain']['intercept']], 1, 3)

    def predict(t, v):
        x = standardized(t, v, entropy(t), entropy(v), center, scale)
        return linear(x, coef, intercept)

    return predict


def meta_predictor(meta, prior):
    mean, scale = matrix([meta['mean'], meta['scale']], 2, 9)
    assert all(value > 0 for value in scale), 'Invalid meta-model feature scale'
    input_weights = tuple(zip(*matrix(meta['mlp']['input'], 10, 8)))
    output_weights, = matrix([meta['mlp']['output']], 1, 9)
    logistic = {}
    for name, params, count in (
        ('plain', meta['plain'], 3), ('balanced', meta['balanced'], 3),
        ('neutral', meta['cascade']['neutral'], 1), ('positive', meta['cascade']['positive'], 1),
    ):
        logistic[name] = matrix(params['coef'], count, 9), matrix([params['intercept']], 1, count)[0]

    def predict(t, v, ht, hv):
        x = standardized(t, v, ht, hv, mean, scale)
        hidden = tuple(math.tanh(value) for value in linear((*x, 1.), input_weights, (0.,) * 8))
        weight = sigmoid(linear((*hidden, 1.), (output_weights,), (0.,))[0])
        mlp = adjust(interpolate(t, v, weight), prior, {'beta': .45})
        neutral = sigmoid(linear(x, *logistic['neutral'])[0])
        positive = sigmoid(linear(x, *logistic['positive'])[0])
        cascade = ((1 - neutral) * (1 - positive), neutral, (1 - neutral) * positive)
        return weight, {
            'mlp': argmax(mlp), 'cascade': argmax(cascade),
            'plain': argmax(linear(x, *logistic['plain'])),
            'balanced': argmax(linear(x, *logistic['balanced'])),
        }

    return predict


def verify_validation(rows, info):
    prior = info['prior']
    selected = info['selected']['cfg']
    gates = {mode: info['best'][mode]['cfg'] for mode in GATES}
    gates.update(fusion=selected, no_prior=dict(selected, beta=0., mult=[1., 1., 1.]),
                 first_rule=simple_cfg('entropy', .6, .45), fixed_rule=simple_cfg('fixed', .5, .45))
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


def verify_report(rows, reports, section):
    assert set(reports) == set(METHODS), f'{section}: reported methods'
    recomputed = {}
    for method in METHODS:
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
        name, = [key for key in archive.namelist()
                 if key.endswith('test_without_label.txt') and '__MACOSX' not in key]
        prefix = name[:-len('test_without_label.txt')]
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
    validation = read_csv(folder / 'validation.csv',
                          ['guid', 'fold', 'truth', *METHODS, *PROB_COLS, 'weight', 'mlp_weight'])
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
        differences.append((da, dm, dn, .6 * da + .4 * dm))
    means = tuple(mean(values) for values in zip(*differences))
    checks = [value >= 0 for row in differences for value in row[:2]]
    checks.extend((means[2] >= 0, means[3] >= .003))
    deployed = 'plain' if all(checks) else 'fusion'
    assert stability['deployed'] == deployed, f'Deployment rule requires {deployed}'
    assert stability['seeds'] == list(REPEAT_SEEDS), 'Deployment seeds'
    assert stability['checks'] == checks, 'Deployment threshold checks'
    assert stability['delta_order'] == ['accuracy', 'macro_f1', 'neutral_f1', 'score'], 'Difference order'
    for seed, actual, expected in zip(REPEAT_SEEDS, stability['deltas'], differences, strict=True):
        for label, value, ref in zip(stability['delta_order'], actual, expected, strict=True):
            assert_close(value, ref, f'Seed {seed}: deployment {label} difference')
    for label, value, ref in zip(stability['delta_order'], stability['mean_delta'], means, strict=True):
        assert_close(value, ref, f'Mean deployment {label} difference')
    return deployed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Also check the original archive and exact template')
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Do not run this verifier with python -O')
    folder = args.out
    ev, manifest, parts, truth, _ = verify_seed(folder, MODELS)
    print('PASS seed 42: grouped splits, 6 x 180 fusion candidates, outer metrics')
    reference = training_ids(parts, truth)
    partitions = {partition_key(parts)}
    metrics_by_seed = {}
    for seed in REPEAT_SEEDS:
        repeat_folder = folder / f'seed{seed}'
        assert not any((repeat_folder / name).exists() for name in ('test_without_label.txt', 'test_scores.csv')), (
            seed, 'Test predictions belong only in the root directory'
        )
        repeat_ev, repeat_manifest, repeat_parts, repeat_truth, metrics = verify_seed(
            repeat_folder, OUTER)
        assert repeat_manifest['dataset_sha256'] == manifest['dataset_sha256'], (seed, 'dataset fingerprint')
        assert repeat_ev['stats'] == ev['stats'], (seed, 'dataset statistics')
        assert training_ids(repeat_parts, repeat_truth) == reference, (seed, 'training GUIDs, groups or labels')
        partition = partition_key(repeat_parts)
        assert partition not in partitions, (seed, 'repeated outer partition')
        partitions.add(partition)
        metrics_by_seed[seed] = metrics
        print(f'PASS seed {seed}: grouped splits, 5 x 180 fusion candidates, outer metrics')
    stability = json.loads((folder / 'stability.json').read_text(encoding='utf8'))
    deployed = verify_deployment(metrics_by_seed, stability)
    output = folder / 'test_without_label.txt'
    test = read_csv(output, ['guid', 'tag'])
    scores = read_csv(folder / 'test_scores.csv', ['guid', *LABELS, *PROB_COLS])
    verify_test(test, scores, truth, manifest['models']['full'], ev['stats'], deployed)
    print(f'PASS deployment rule ({deployed}), 511 test predictions and scores')
    if args.archive:
        verify_archive(args.archive, output, parts, truth, test, manifest)
        print('PASS original labels, duplicate groups, dataset fingerprint and exact test template bytes')


if __name__ == '__main__':
    main()
