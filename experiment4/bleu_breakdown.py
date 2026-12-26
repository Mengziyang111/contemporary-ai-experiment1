"""Post-hoc, validation-only decomposition of the change in corpus BLEU-4.

No training or selection takes place here. Each seed compares two corpus scores.
The two terms of the product rule split the interaction symmetrically.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parent


def breakdown(record, refs):
    metric = BLEU()
    output = {}
    for mode in ('greedy', 'beam4'):
        pairs = {}
        for seed in ('42', '43', '44'):
            pair = record['validation'][seed][mode]
            scores = {}
            for name in ('best', 'average'):
                if len(pair[name]) != len(refs) or len(refs) != record['protocol']['validation']:
                    raise ValueError('Mismatched validation size')
                score = metric.corpus_score(pair[name], [refs])
                # SacreBLEU reports n-gram precisions in percent. No smoothing
                # is needed for these full validation corpora (all counts > 0).
                if min(score.counts) <= 0 or not score.sys_len:
                    raise ValueError('Cannot use the unsmoothed four-gram identity here')
                geom = math.prod(score.precisions) ** 0.25
                bp = math.exp(min(0.0, 1 - score.ref_len / score.sys_len))
                saved = record['metrics'][seed][mode][name]
                if abs(saved - score.score) > 1e-9 or abs(saved - bp * geom) > 1e-9:
                    raise ValueError(f'Invalid BLEU-4 for {mode} {seed} {name}')
                scores[name] = dict(tokens=score.sys_len, ref_tokens=score.ref_len, bp=bp,
                                    geometric_precision=geom, bleu=score.score)
            a, b = scores['best'], scores['average']
            p0, p1 = a['geometric_precision'], b['geometric_precision']
            length = (b['bp'] - a['bp']) * (p0 + p1) / 2
            precision = (p1 - p0) * (a['bp'] + b['bp']) / 2
            delta = b['bleu'] - a['bleu']
            if abs(length + precision - delta) > 1e-9:
                raise ValueError('Decomposition does not add up')
            pairs[seed] = dict(scores=scores, length_term=length,
                               precision_term=precision, delta=delta)
        means = {key: mean(row[key] for row in pairs.values())
                 for key in ('length_term', 'precision_term', 'delta')}
        output[mode] = dict(seeds=pairs, mean=means)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    source = args.results_dir / 'checkpoint_average.json'
    record = json.loads(source.read_text(encoding='utf8'))
    with (args.data_dir / 'val.jsonl').open(encoding='utf8') as stream:
        refs = [json.loads(line)['en'] for line in stream if line.strip()]
    print(json.dumps(breakdown(record, refs), indent=2))
