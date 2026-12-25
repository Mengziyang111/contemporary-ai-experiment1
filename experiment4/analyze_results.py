"""Reproducible paired BLEU, frequency, time-budget and decoding analyses."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parent
PRIMARY = ('rnn', 'rnn_attention', 'transformer')
CONTROLS = {'bigru_attention': 'rnn_attention', 'pre_ln': 'transformer'}
ORDER = PRIMARY + tuple(CONTROLS)
BUDGETS = (60, 120, 180, 240)
BINS = ((0, 0), (1, 5), (6, 20), (21, None))
N = 2000
SEED = 2026


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def frequency_analysis(train, refs, texts):
    freq = Counter(w for x in train for w in words(x))
    reference = [Counter(words(x)) for x in refs]
    overlap = {name: [Counter(words(x)) & r for x, r in zip(preds, reference)]
               for name, preds in texts.items()}
    bins = []
    for low, high in BINS:
        def count(counters):
            return sum(n for row in counters for w, n in row.items()
                       if freq[w] >= low and (high is None or freq[w] <= high))
        total = count(reference)
        matched = {name: count(rows) for name, rows in overlap.items()}
        bins.append(dict(low=low, high=high, reference_tokens=total, hits=matched,
                         percent={name: 100 * hits / total for name, hits in matched.items()}))
    assert sum(b['reference_tokens'] for b in bins) == sum(sum(row.values()) for row in reference)
    counts = {w: sum(bool(re.search(r'\b' + w + r'\b', x.lower())) for x in train)
              for w in ('boston', 'terrier', 'boston terrier')}
    return {'method': "English lowercase [a-z]+(?:'[a-z]+)?; per-sentence clipped match counts, pooled by training token count",
            'bins': bins, 'train_sentences_containing': counts}


def history_stats(path):
    with path.open(encoding='utf8') as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    seconds = np.cumsum([row['train_seconds'] for row in rows])
    bleu = np.array([row['val_bleu4'] for row in rows])
    timed = {}
    for limit in BUDGETS:
        completed = int(np.sum(seconds <= limit))
        timed[str(limit)] = {'completed': completed, 'best': float(max(bleu[:completed])) if completed else None,
                             'finished_early': bool(seconds[-1] < limit)}
    first24 = np.flatnonzero(bleu >= 24)
    return {'budget_seconds': timed, 'first_20_best': float(max(bleu[:20])),
            'final_best': float(max(bleu)), 'first_24_seconds': float(seconds[first24[0]]) if len(first24) else None,
            'first_grad': rows[0]['grad_norm_mean'], 'first_clip_percent': 100 * rows[0]['grad_clip_fraction'],
            'peak_grad': max(row['grad_norm_max'] for row in rows),
            'clip_percent': float(100 * np.mean([row['grad_clip_fraction'] for row in rows])),
            'epoch_seconds_range': [min(row['train_seconds'] for row in rows), max(row['train_seconds'] for row in rows)]}


def effect(delta, samples):
    lo, hi = np.quantile(samples, [.025, .975])
    return {'delta': float(delta), 'lower': float(lo), 'upper': float(hi)}


def paired_bleu(refs, texts, expected, pairs):
    # SacreBLEU 2.5.1: collect additive sentence counts once, then apply the
    # corpus-level brevity penalty and smoothing separately to each resample.
    metric = BLEU(references=[refs])
    ids = np.random.default_rng(SEED).integers(len(refs), size=(N, len(refs)))
    scores, draws = {}, {}
    for name, preds in texts.items():
        counts = np.asarray(metric._extract_corpus_statistics(preds, None), dtype=np.int64)
        def compute(row):
            return metric._compute_score_from_stats(row.tolist()).score
        scores[name] = compute(counts.sum(axis=0))
        assert abs(scores[name] - expected[name]) < 1e-7
        totals = np.vstack([counts[part].sum(axis=1) for part in np.array_split(ids, 40)])
        draws[name] = np.array([compute(row) for row in totals])
        # Independently check one full resample using the public API.
        sample = ids[0]
        check = BLEU().corpus_score([preds[i] for i in sample], [[refs[i] for i in sample]]).score
        assert abs(check - draws[name][0]) < 1e-7
    return {key: effect(scores[a]-scores[b], draws[a]-draws[b]) for key, (a,b) in pairs.items()}


def compute(results, data):
    def english(split):
        path = data / (split + '.jsonl')
        assert digest(path) == env['dataset']['files'][path.name]['sha256']
        return [json.loads(row)['en'] for row in path.read_text(encoding='utf8').splitlines() if row]
    env = read(results / 'environment.json')
    train, refs = english('train'), english('test')
    assert len(train) == 29000 and len(refs) == 1000
    texts, expected, timing, changes, pairs = {}, {}, {}, {}, {}
    for kind in ORDER:
        folder = results if kind in PRIMARY else results / 'variants'
        summary = read(folder / 'summary.json')
        item = summary['models'][kind]
        # These runs are the fixed common LR control, irrespective of winning epoch.
        run = next(x for x in summary['selection']['candidates'] if x['run_id']==item['run'])
        if run['config']['seed'] != 42 or run['config']['lr'] != .001:
            raise ValueError('This matched analysis requires the seed42 LR=.001 run for every model.')
        timing[kind] = history_stats(folder/'runs'/item['run']/'history.csv')
        assert timing[kind]['final_best'] == run['best_val_bleu4']
        variants = []
        for suffix, key in [('', 'metrics'), ('_greedy', 'greedy_metrics')]:
            rows = read(folder / (kind + suffix + '_test_predictions.json'))
            assert [row['index'] for row in rows] == list(range(len(refs)))
            texts[kind+suffix] = [row['prediction'] for row in rows]
            expected[kind+suffix] = item[key]['BLEU-4']
            variants.append(rows)
        selected, greedy = variants
        diffs = np.asarray([a['bert_f1']-b['bert_f1'] for a,b in zip(selected, greedy)
                            if a['prediction'] != b['prediction']])
        changes[kind] = {'changed': len(diffs), 'up': int(sum(diffs>1e-5)),
                         'down': int(sum(diffs< -1e-5)), 'tie': int(sum(np.abs(diffs)<=1e-5))}
        pairs['search_'+kind] = (kind, kind+'_greedy')
    for kind, base in CONTROLS.items():
        pairs['architecture_'+kind] = (kind+'_greedy', base+'_greedy')
    pairs['greedy_attention'] = ('rnn_attention_greedy', 'rnn_greedy')
    pairs['greedy_transformer_vs_bi'] = ('transformer_greedy', 'bigru_attention_greedy')
    width = read(results / 'beam_width.json')
    valid = english('val')
    assert len(valid) == 1014 and width['split'] == 'valid' and width['length_penalty'] == .6
    hypotheses, scores, width_pairs = {}, {}, {}
    for kind in ORDER:
        for row in width['models'][kind]['rows']:
            if row['width'] in (4, 8):
                key = f"{kind}_{row['width']}"
                hypotheses[key] = row['predictions']
                scores[key] = row['bleu4']
        width_pairs[kind] = (kind + '_8', kind + '_4')
    pairs['attention'] = ('rnn_attention','rnn')
    pairs['transformer'] = ('transformer','rnn_attention')
    return {'script_sha256': digest(Path(__file__)), 'resamples': N, 'seed': SEED,
            'width8_minus4_valid': paired_bleu(valid, hypotheses, scores, width_pairs),
            'timing': timing, 'changes': changes, 'paired_corpus_bleu4': paired_bleu(refs, texts, expected, pairs),
            'frequency': frequency_analysis(train, refs, texts)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    args = parser.parse_args()
    output = compute(args.results_dir, args.data_dir)
    (args.results_dir/'analysis.json').write_text(json.dumps(output, indent=2), encoding='utf8')
    print('Recomputed time budgets, clipped lexical recall and paired corpus BLEU-4 intervals.')

