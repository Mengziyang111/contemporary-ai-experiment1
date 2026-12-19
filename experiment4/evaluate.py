"""Evaluate validation-frozen models and decoding on the official test split."""
import argparse, gc, hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import zoneinfo  # Initialize Windows extensions before CUDA DLLs.
import pandas  # Load BERTScore/NLTK dependencies before torch on Windows.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from sacrebleu.metrics import BLEU
from bert_score import BERTScorer
from bert_score.utils import model2layers
from data import load_bundle
from models import build_model
from inference import generate_predictions, lexical_metrics
ROOT = Path(__file__).resolve().parent


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def paired_intervals(rows_by_model):
    """Sentence bootstrap intervals do not measure training-seed variance."""
    samples = np.random.default_rng(2026).integers(0, 1000, (2000, 1000))
    output = {'resamples': 2000, 'seed': 2026, 'unit': 'paired test sentence',
              'interval': '95% percentile', 'comparisons': {}}
    for better, control in [('rnn_attention', 'rnn'), ('transformer', 'rnn_attention')]:
        if better not in rows_by_model or control not in rows_by_model: continue
        comparison = {}
        for metric in ['rougeL', 'bert_f1']:
            delta = np.array([r[metric] for r in rows_by_model[better]]) - np.array([r[metric] for r in rows_by_model[control]])
            lo, hi = np.quantile(delta[samples].mean(1), [0.025, 0.975])
            comparison[metric] = {'mean_difference': float(delta.mean()), 'lower': float(lo), 'upper': float(hi)}
        output['comparisons'][better + '_minus_' + control] = comparison
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--eval-model-dir', type=Path, default=ROOT / 'cache' / 'deberta-large-mnli')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device); results = args.results_dir
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    selection = read(results / 'selection.json'); decoding = read(results / 'decoding_selection.json')
    assert not selection['test_used_for_selection'] and not decoding['test_used_for_selection']
    assert decoding['selection'] == selection['selected_runs']
    bundle = load_bundle(args.data_dir); refs = [r['en'] for r in bundle['raw']['test']]
    summary = {'selection': selection, 'decoding_selection': decoding, 'models': {},
        'metric_protocol': {
            'BLEU': 'case-sensitive corpus BLEU; tokenizer13a; exponential smoothing; max order1/2/4; scale0-100',
            'ROUGE-L': 'mean sentence F1; rouge_score default no stemming; scale0-1',
            'BERTScore': 'microsoft/deberta-large-mnli; default layer18; idf=False; rescale=False; slow tokenizer; FP32; mean F1',
            'decoding': 'FP32; validation-selected beam/length penalty; max80; EOS termination; greedy control reported'},
        'evaluation_source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                    for name in ['evaluate.py', 'inference.py']}}
    all_rows = {}
    for kind, run in selection['selected_runs'].items():
        path = results / 'runs' / run / 'best.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == decoding['models'][kind]['checkpoint_sha256']
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        model = build_model(kind, bundle['vocab_size'], dropout=ckpt['config']['dropout']).to(device).eval()
        model.load_state_dict(ckpt['model_state'])
        chosen = decoding['models'][kind]['selected']
        item = {'run': run, 'parameters': ckpt['parameters'], 'epoch': ckpt['epoch'],
                'decoding': {key: chosen[key] for key in ['beam_size', 'length_penalty', 'max_len']}}
        variants = [('selected', item['decoding'])]
        if chosen['beam_size'] != 1:
            variants.append(('greedy', {'beam_size': 1, 'length_penalty': 0.6, 'max_len': 80}))
        for variant, config in variants:
            print('Test generation', kind, variant, config, flush=True)
            preds, seconds = generate_predictions(model, bundle, 'test', device, **config)
            metrics, scores = lexical_metrics(preds, refs); metrics['test_generation_seconds'] = seconds
            rows = [{'index': i, 'prediction': pred, 'rougeL': scores[i]} for i, pred in enumerate(preds)]
            all_rows[(kind, variant)] = rows
            item['metrics' if variant == 'selected' else 'greedy_metrics'] = metrics
            if variant == 'selected':
                item['length_groups'] = {}
                for label, lo, hi in [('short', 0, 15), ('medium', 16, 25), ('long', 26, 999)]:
                    indices = [i for i, (src, _) in enumerate(bundle['test']) if lo <= len(src) - 2 <= hi]
                    item['length_groups'][label] = {'count': len(indices), 'source_BPE_range': [lo, hi],
                        'BLEU-4': BLEU().corpus_score([preds[i] for i in indices], [[refs[i] for i in indices]]).score}
        if chosen['beam_size'] == 1: item['greedy_metrics'] = dict(item['metrics'])
        summary['models'][kind] = item
        del model, ckpt; gc.collect()
        if device.type == 'cuda': torch.cuda.empty_cache()
    save(results / 'summary_lexical.json', summary)
    cache = args.eval_model_dir
    digest = hashlib.sha256((cache / 'pytorch_model.bin').read_bytes()).hexdigest()
    assert digest == '3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87'
    scorer = BERTScorer(model_type=str(cache), num_layers=model2layers['microsoft/deberta-large-mnli'], lang='en', device=str(device))
    for (kind, variant), rows in all_rows.items():
        p, r, f = scorer.score([row['prediction'] for row in rows], refs, verbose=True)
        key = 'metrics' if variant == 'selected' else 'greedy_metrics'
        summary['models'][kind][key]['BERTScore'] = float(f.mean())
        summary['models'][kind]['bertscore_hash'] = scorer.hash.replace(str(cache), 'microsoft/deberta-large-mnli')
        for row, pp, rr, ff in zip(rows, p.tolist(), r.tolist(), f.tolist()):
            row.update(bert_precision=pp, bert_recall=rr, bert_f1=ff)
        suffix = '' if variant == 'selected' else '_greedy'
        save(results / f'{kind}{suffix}_test_predictions.json', rows)
        print(kind, variant, summary['models'][kind][key], flush=True)
    for kind, item in summary['models'].items():
        if item['decoding']['beam_size'] == 1:
            item['greedy_metrics'] = dict(item['metrics'])
            save(results / f'{kind}_greedy_test_predictions.json', all_rows[(kind, 'selected')])
    summary['paired_bootstrap'] = paired_intervals({kind: rows for (kind, variant), rows in all_rows.items() if variant == 'selected'})
    summary['evaluation_model'] = {'repository': 'microsoft/deberta-large-mnli',
        'revision': '7296194b9009373def4f7c5dad292651e4b5cf4e', 'sha256': digest}
    summary['evaluated_at_utc'] = datetime.now(timezone.utc).isoformat()
    save(results / 'summary.json', summary)


if __name__ == '__main__': main()
