"""Fast standard-library audit of the submission or Git checkout, with no dataset or weights.

This check covers integrity and consistency. Use reproduce.py --verify-only for
reference-based metric calculation, or reproduce.py for training and BERTScore.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
BASE = ('rnn', 'rnn_attention', 'transformer')
OTHERS = ('bigru_attention', 'pre_ln')
METRICS = ('BLEU-1', 'BLEU-2', 'BLEU-4', 'ROUGE-L', 'BERTScore')


BERT_ROW = {'bert_precision': 1e-5, 'bert_recall': 1e-5, 'bert_f1': 1e-5}
BERT_MEAN = {'BERTScore': 1e-6}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def manifest():
    index = read(ROOT / 'manifest.json')
    assert 1 <= index['pages'] <= 8
    paths = set()
    for entry in index['files']:
        name = PurePosixPath(entry['path'])
        assert not name.is_absolute() and '..' not in name.parts and name not in paths
        assert name.parts[0] in ('code', 'README.md', 'requirements.txt', 'report.pdf')
        assert name.suffix not in ('.pt', '.bin', '.jsonl', '.safetensors', '.npz')
        paths.add(name)
        if name.parts[0] == 'code':
            path = ROOT.joinpath(*name.parts[1:])
        else:
            path = (ROOT.parent if ROOT.name == 'code' else ROOT) / name
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256'], str(name)
    for name in (
        'README.md',
        'requirements.txt',
        'report.pdf',
        'code/report.tex',
        'code/audit.py',
        'code/training_replay.json',
        'code/results/verification.json',
        'code/reproduce.py',
    ):
        assert PurePosixPath(name) in paths
    verification = read(ROOT / 'results' / 'verification.json')
    assert verification['passed']
    for name, digest in verification['verified_artifacts'].items():
        assert PurePosixPath('code/results') / name in paths and sha(ROOT / 'results' / name) == digest
    print('PASS manifest:', len(paths), 'files,', index['pages'], 'report pages')


def assert_scores(rows, metrics):
    assert [r['index'] for r in rows] == list(range(1000))
    assert all(isinstance(r['prediction'], str) for r in rows)
    for field, key in [('bert_f1', 'BERTScore'), ('rougeL', 'ROUGE-L')]:
        assert math.isclose(mean(r[field] for r in rows), metrics[key], abs_tol=1e-6)
    assert 0 <= metrics['BLEU-4'] <= metrics['BLEU-2'] <= metrics['BLEU-1'] <= 100


def records(folder):
    """Hash the semantic parts of a run; neither speed nor checkpoint containers are outputs."""
    histories, chosen, translations, scores, validation = {}, {}, {}, {}, {}
    for file in sorted(folder.rglob('history.csv')):
        if 'record_archive' in file.parts:
            continue
        with file.open(encoding='utf8', newline='') as fp:
            rows = list(csv.DictReader(fp))
        name = file.parent.relative_to(folder).as_posix()
        run = read(file.with_name('metrics.json'))
        assert [int(r['epoch']) for r in rows] == list(range(1, run['epochs_completed'] + 1))
        assert all(math.isfinite(float(z)) for r in rows for z in r.values())
        best = min(rows, key=lambda r: (-float(r['val_bleu4']), float(r['val_nll']), int(r['epoch'])))
        assert (int(best['epoch']), float(best['val_bleu4']), float(best['val_nll'])) == (
            run['best_epoch'],
            run['best_val_bleu4'],
            run['best_val_nll'],
        )
        histories[name] = [{k: v for k, v in r.items() if not k.endswith('seconds')} for r in rows]
    assert len(histories) == 20
    for sub, names in ((folder, BASE), (folder / 'variants', OTHERS)):
        info = read(sub / 'summary.json')
        assert set(info['models']) == set(names)
        assert info['evaluation_model']['repository'] == 'microsoft/deberta-large-mnli'
        for name, model in info['models'].items():
            chosen[name] = {k: model[k] for k in ('run', 'parameters', 'epoch', 'decoding')}
            for prefix, field in [('_greedy', 'greedy_metrics'), ('', 'metrics')]:
                stem = name + prefix
                rows = read(sub / (stem + '_test_predictions.json'))
                metrics = model[field]
                assert_scores(rows, metrics)
                scores[stem] = {k: metrics[k] for k in METRICS}
                translations[stem] = rows
    stability = read(folder / 'five_model_stability.json')
    assert stability['seeds'] == [42, 43, 44] and not stability['test_used_for_selection']
    for result in stability['models'].values():
        values = [r['BLEU-4'] for r in result['runs']]
        assert len(values) == 3
        assert math.isclose(mean(values), result['mean'], abs_tol=1e-10)
        assert math.isclose(stdev(values), result['sample_std'], abs_tol=1e-10)
    probes = read(folder / 'validation_probes.json')['predictions']
    assert len(probes) == 10
    validation.update(probes)
    for key, model in read(folder / 'beam_width.json')['models'].items():
        for row in model['rows']:
            validation[f"{key}_width{row['width']}"] = row['predictions']
    assert len(validation) == 25 and all(len(v) == 1014 for v in validation.values())
    return dict(
        history=histories,
        selection=chosen,
        test=translations,
        metrics=scores,
        validation=validation,
        stability=stability,
    )


def additions(folder):
    experiment = read(folder / 'checkpoint_average.json')
    metrics = experiment['metrics']
    deltas = []
    for seed in ('42', '43', '44'):
        greedy = metrics[seed]['greedy']
        deltas.append(greedy['average'] - greedy['best'])
        epochs = experiment['protocol']['checkpoints'][seed]['epochs']
        assert len(set(epochs)) == len(epochs) == 5
        for mode in ('greedy', 'beam4'):
            for kind in ('average', 'best'):
                assert len(experiment['validation'][seed][mode][kind]) == 1014
    beam = metrics['42']['beam4']
    checks = [mean(deltas) >= 0.3, sum(x >= 0 for x in deltas) >= 2, beam['average'] >= beam['best']]
    assert experiment['gate']['checks'] == checks
    assert all(checks) == experiment['gate']['evaluate_test'] == ('test' in experiment)
    if 'test' in experiment:
        assert_scores(experiment['test']['rows'], experiment['test']['metrics'])
    path = folder / 'cache_benchmark.json'
    if path.exists():
        cache = read(path)
        for family in cache['results'].values():
            assert len(family['pairs']) >= 6
            times = [
                median(p['measurements'][k]['seconds'] for p in family['pairs'])
                for k in ['original', 'cached']
            ]
            assert math.isclose(times[0] / times[1], family['summary']['median_time_speedup'])
    print('PASS averaging decision, saved predictions and available cache timing')


def identity(left):
    # Retain the raw fingerprints and also fingerprint everything unaffected by
    # BERTScore batching. This preserves an exact comparison of text and overlap scores.
    rows = {k: [{name: value for name, value in row.items() if name not in BERT_ROW}
                for row in seq] for k, seq in left['test'].items()}
    values = {k: {name: value for name, value in scores.items() if name not in BERT_MEAN}
              for k, scores in left['metrics'].items()}
    components = dict(left, test_without_bert=rows, metrics_without_bert=values)
    return dict(
        runs=len(left['history']),
        epochs=sum(map(len, left['history'].values())),
        test_predictions=sum(map(len, left['test'].values())),
        validation_predictions=sum(map(len, left['validation'].values())),
        summary_metrics=len(METRICS) * len(left['metrics']),
        digests={
            k: hashlib.sha256(
                json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
            ).hexdigest()
            for k, v in components.items()
        },
    )


def compare_fields(left, right, tolerances, stats, where, strict):
    """All fields outside this explicit whitelist must be identical."""
    if left.keys() != right.keys():
        raise ValueError(f'{where}: fields changed')
    for key, value in left.items():
        other = right[key]
        if key not in tolerances:
            if value != other:
                raise ValueError(f'{where}: {key} differs')
            continue
        limit = 0.0 if strict else tolerances[key]
        distance = abs(value - other)
        if not math.isfinite(distance) or distance > limit:
            raise ValueError(f'{where}: {key} absolute error {distance} exceeds {limit}')
        entry = stats.setdefault(key, dict(count=0, different=0, max_absolute_error=0.0, abs_tol=limit))
        entry['count'] += 1
        entry['different'] += int(distance > 0)
        entry['max_absolute_error'] = max(entry['max_absolute_error'], distance)


def compare_scores(x, y, left, right, stats, name, strict):
    compare_fields(x, y, BERT_MEAN, stats, name, strict)
    for i, (u, v) in enumerate(zip(left, right, strict=True)):
        compare_fields(u, v, BERT_ROW, stats, f'{name}[{i}]', strict)


def replay_proof(record):
    proof = read(ROOT / 'training_replay.json')
    assert proof['initial_training_checkpoints'] == 0 and not proof['initial_tokenizer']
    reference = identity(record)
    assert proof['control_reference'] == reference
    observed = proof['observed_control_replay']
    assert observed.keys() == reference.keys()
    for key, value in reference.items():
        if key != 'digests':
            assert observed[key] == value, key
    for key, value in reference['digests'].items():
        if key not in ('test', 'metrics'):
            assert observed['digests'][key] == value, key
    stats = proof['bert_differences']
    assert stats.keys() == (BERT_ROW | BERT_MEAN).keys()
    for field, tol in (BERT_ROW | BERT_MEAN).items():
        item = stats[field]
        assert item['count'] == (10 if field in BERT_MEAN else 10000)
        assert 0 <= item['different'] <= item['count']
        assert (item['different'] == 0) == (item['max_absolute_error'] == 0)
        assert 0 <= item['max_absolute_error'] <= item['abs_tol'] == tol
    for digest, fields in [('test', BERT_ROW), ('metrics', BERT_MEAN)]:
        same = observed['digests'][digest] == reference['digests'][digest]
        assert same == all(stats[key]['different'] == 0 for key in fields)
    for name, digest in proof['unchanged_training_code'].items():
        assert sha(ROOT / name) == digest
    runs = proof['matched_runs']
    assert len(runs) == 20 and set(r['path'] for r in runs) == set(record['history'])
    for run in runs:
        assert run['epochs'] == len(record['history'][run['path']])
        trained = read(ROOT / 'results' / run['path'] / 'metrics.json')
        assert run['best_epoch'] == trained['best_epoch']
        assert run['checkpoint_identical'] and run['observed_sha256'] == trained['best_checkpoint_sha256']
    assert sum(r['ranking_replay'] for r in runs) == 3
    averaging = read(ROOT / 'results/checkpoint_average.json')
    for seed in ('42', '43', '44'):
        repeat = proof['snapshots_retained_in_separate_replay'][seed]
        assert repeat['kept'] == sorted(averaging['protocol']['checkpoints'][seed]['epochs'])
    print('PASS training replay record. Largest BERT F1 and corpus differences:',
          stats['bert_f1']['max_absolute_error'], stats['BERTScore']['max_absolute_error'])


def compare(expected, actual, *, controls_only=False, strict_bert=False):
    left, right = records(expected), records(actual)
    for key in ('history', 'selection', 'validation', 'stability'):
        if left[key] != right[key]:
            different = [k for k in left[key].keys() | right[key].keys()
                         if left[key].get(k) != right[key].get(k)]
            raise ValueError(f'{key} differs in {different}. Check software versions and settings.')
    stats = {}
    for name in left['metrics']:
        compare_scores(left['metrics'][name], right['metrics'][name], left['test'][name],
                       right['test'][name], stats, name, strict_bert)
    result = identity(left)
    result.update(replay_identity=identity(right), bert_differences=stats)
    if controls_only:
        return result
    a, b = [read(f / 'checkpoint_average.json') for f in (expected, actual)]
    for key in ('protocol', 'metrics', 'gate', 'validation', 'state_ids'):
        assert a[key] == b[key], key
    assert ('test' in a) == ('test' in b)
    if 'test' in a:
        x, y = a['test'], b['test']
        extra = {}
        compare_scores(x['metrics'], y['metrics'], x['rows'], y['rows'], extra, 'average', strict_bert)
        assert x['evaluation_model'] == y['evaluation_model']
        assert x['paired'].keys() == y['paired'].keys() == {'BLEU-4', 'rougeL', 'bert_f1'}
        for name in ('BLEU-4', 'rougeL'):
            assert x['paired'][name] == y['paired'][name], name
        # Each paired difference uses two independently scored sets of sentences.
        limits = {key: 2 * BERT_ROW['bert_f1'] for key in ('delta', 'lower', 'upper')}
        compare_fields(x['paired']['bert_f1'], y['paired']['bert_f1'], limits, extra, 'paired', strict_bert)
        result['averaged_bert_differences'] = extra
    result.update(averaged_models=3, extra_validation_predictions=12 * 1014,
                  extra_test_predictions=1000 * int('test' in a))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--compare', type=Path, help='Compare against a complete, newly generated results folder.'
    )
    parser.add_argument(
        '--strict-bert', action='store_true', help='Require exact BERT values too, including sentence scores.'
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error('Do not use -O')
    manifest()
    record = records(ROOT / 'results')
    print(
        'PASS 20 training trajectories,',
        sum(map(len, record['history'].values())),
        'epochs, 10,000 ordered test rows and saved F1 means',
    )
    additions(ROOT / 'results')
    replay_proof(record)
    if args.compare:
        print(json.dumps(compare(ROOT / 'results', args.compare, strict_bert=args.strict_bert), indent=2))
