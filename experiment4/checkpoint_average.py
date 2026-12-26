"""One set of weights per seed, selected on validation only, with a fixed test gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

if __name__ == '__main__':
    import evaluate  # noqa: F401 - Initialize pandas/NLTK before CUDA libraries on Windows.

import numpy as np
from sacrebleu.metrics import BLEU
from analyze_results import digest, paired_bleu, read
from keep_checkpoints import KEEP, SEEDS, averaged_state, ranking, snapshot

ROOT = Path(__file__).resolve().parent
KINDS = ('best', 'average')
MODES = {'greedy': (1, 0.6), 'beam4': (4, 1.0)}
SOURCES = (
    'checkpoint_average.py',
    'keep_checkpoints.py',
    'models.py',
    'train.py',
    'data.py',
    'inference.py',
    'analyze_results.py',
    'evaluate.py',
)


def folder(results, seed):
    return results if seed == 42 else results / 'replicates' / f'seed{seed}' / 'transformer'


def run_folder(results, seed):
    directory = folder(results, seed)
    selection = read(directory / 'selection.json')
    key = selection['selected_runs']['transformer']
    if key != 'transformer_lr0.001':
        raise ValueError('Matched Post-LN comparison requires the validation-selected LR of 0.001')
    return directory / 'runs' / key


def history(run):
    with (run / 'history.csv').open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def plan(results):
    epochs = {}
    for seed in SEEDS:
        directory = run_folder(results, seed)
        row = read(directory / 'metrics.json')
        assert row['config']['seed'] == seed and row['config']['lr'] == 0.001
        ranked = ranking(history(directory))
        if len(ranked) != KEEP or ranked[0] != row['best_epoch']:
            raise ValueError('Need five distinct epochs and a matching best epoch')
        epochs[str(seed)] = {
            'epochs': ranked,
            'parameters': row['parameters'],
            'best_sha256': row['best_checkpoint_sha256'],
        }
    return {
        'validation': 1014,
        'batch_size': 64,
        'max_len': 80,
        'test_seed': 42,
        'order': 'validation BLEU-4 descending, NLL ascending, epoch ascending',
        'precision': 'FP64 accumulation then original dtype',
        'top_k': KEEP,
        'checkpoints': epochs,
        'source_sha256': {n: digest(ROOT / n) for n in SOURCES},
    }


def gate(rows):
    changes = [rows[str(s)]['greedy']['average'] - rows[str(s)]['greedy']['best'] for s in SEEDS]
    beam = rows['42']['beam4']
    checks = [
        statistics.mean(changes) >= 0.30,
        sum(x >= 0 for x in changes) >= 2,
        beam['average'] >= beam['best'],
    ]
    return dict(
        greedy_delta=changes,
        mean_delta=statistics.mean(changes),
        checks=checks,
        evaluate_test=all(checks),
    )


def validation_summary(predictions, references):
    assert len(references) == 1014 and set(predictions) == set(map(str, SEEDS))
    summary = {}
    for seed, block in predictions.items():
        assert set(block) == set(MODES)
        summary[seed] = {}
        for mode, outputs in block.items():
            assert set(outputs) == set(KINDS)
            assert all(len(x) == 1014 for x in outputs.values())
            summary[seed][mode] = {
                k: BLEU().corpus_score(output, [references]).score for k, output in outputs.items()
            }
    return summary


def tensor_digest(state):
    h = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        h.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode('ascii'))
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def load_pair(results, pool_root, seed):
    """A separately reconstructed trajectory must match all validation entries and best tensors."""
    import torch
    import train
    from models import build_model

    source = run_folder(results, seed)
    replay = run_folder(pool_root, seed)
    row = read(source / 'metrics.json')
    other = read(replay / 'metrics.json')
    assert row['config'] == other['config'] and row['provenance'] == other['provenance']
    cfg = row['config']
    model = build_model('transformer', cfg['vocab_size'], dropout=cfg['dropout'])
    hist = history(source)
    fields = ('epoch', 'lr', 'train_loss', 'train_nll', 'val_bleu4', 'val_nll')
    for ref, got in zip(hist, history(replay), strict=True):
        for f in fields:
            if float(ref[f]) != float(got[f]):
                raise ValueError(f'Diverged trajectory: seed {seed}, epoch {ref["epoch"]}, {f}')
    assert row['best_epoch'] == other['best_epoch']
    primary = source / 'best.pt'
    if digest(primary) != row['best_checkpoint_sha256']:
        raise ValueError('Bad original checkpoint')
    assert digest(replay / 'best.pt') == other['best_checkpoint_sha256']
    original = train.load_checked_checkpoint(primary, cfg, row['provenance'], model)['model_state']
    repeated = train.load_checked_checkpoint(replay / 'best.pt', cfg, row['provenance'], model)[
        'model_state'
    ]
    assert all(torch.equal(original[k], repeated[k]) for k in original)
    snapshots = []
    for epoch in ranking(hist):
        path = snapshot(replay, epoch)
        if not path.is_file():
            raise FileNotFoundError(
                f'{path}: use run_experiments.py in a fresh results directory to retain top epochs'
            )
        checked = train.load_checked_checkpoint(path, cfg, row['provenance'], model)
        assert checked['epoch'] == epoch
        assert all(
            checked['validation'][f] == float(hist[epoch - 1][f]) for f in ('val_bleu4', 'val_nll')
        )
        snapshots.append(checked['model_state'])
    assert all(torch.equal(snapshots[0][k], original[k]) for k in original)
    averaged = averaged_state(snapshots)
    info = {
        'snapshot_digests': [tensor_digest(s) for s in snapshots],
        'averaged_digest': tensor_digest(averaged),
    }
    return model, {'best': original, 'average': averaged}, info


def test_effects(results, rows, refs):
    baseline = read(results / 'transformer_test_predictions.json')
    texts = {
        name: [r['prediction'] for r in data] for name, data in [('best', baseline), ('average', rows)]
    }
    expected = {name: BLEU().corpus_score(v, [refs]).score for name, v in texts.items()}
    paired = paired_bleu(refs, texts, expected, {'BLEU-4': ('average', 'best')})
    rng = np.random.default_rng(2026)
    samples = rng.integers(0, 1000, (2000, 1000))
    for name in ('rougeL', 'bert_f1'):
        diff = np.array([a[name] - b[name] for a, b in zip(rows, baseline, strict=True)])
        lo, hi = np.quantile(diff[samples].mean(1), [0.025, 0.975])
        paired[name] = dict(delta=float(diff.mean()), lower=float(lo), upper=float(hi))
    return paired


def score_test(model, bundle, results, cache, device):
    from evaluate import BERTScorer, model2layers
    from inference import generate_predictions, lexical_metrics

    reference = read(results / 'summary.json')['evaluation_model']
    if digest(cache / 'pytorch_model.bin') != reference['sha256']:
        raise ValueError('Unexpected DeBERTa weights')
    refs = [r['en'] for r in bundle['raw']['test']]
    preds, elapsed = generate_predictions(
        model, bundle, 'test', device, batch_size=64, beam_size=4, length_penalty=1.0, max_len=80
    )
    metrics, rouge = lexical_metrics(preds, refs)
    scorer = BERTScorer(
        model_type=str(cache),
        num_layers=model2layers['microsoft/deberta-large-mnli'],
        lang='en',
        device=str(device),
    )
    _, _, f1 = scorer.score(preds, refs, verbose=False)
    metrics['BERTScore'] = float(f1.mean())
    rows = [
        dict(index=i, prediction=p, rougeL=r, bert_f1=f)
        for i, (p, r, f) in enumerate(zip(preds, rouge, f1.tolist(), strict=True))
    ]
    return dict(
        metrics=metrics,
        seconds=elapsed,
        paired=test_effects(results, rows, refs),
        rows=rows,
        evaluation_model=reference,
    )


def verify(results, bundle, record=None):
    """Independently reconstruct the ranking, validation scores, gate and test comparison."""
    from inference import lexical_metrics

    if record is None:
        record = read(results / 'checkpoint_average.json')
    assert plan(results) == record['protocol']
    refs = [r['en'] for r in bundle['raw']['valid']]
    metrics = validation_summary(record['validation'], refs)
    assert metrics == record['metrics']
    probes = read(results / 'validation_probes.json')['predictions']
    for s in SEEDS:
        assert record['validation'][str(s)]['greedy']['best'] == probes[f'transformer_{s}']
        info = record['state_ids'][str(s)]
        assert len(info['snapshot_digests']) == KEEP
        for h in [*info['snapshot_digests'], info['averaged_digest']]:
            assert len(bytes.fromhex(h)) == 32
    original = read(results / 'summary.json')
    dec = original['models']['transformer']['decoding']
    assert dec == {'beam_size': 4, 'max_len': 80, 'length_penalty': 1.0}
    old = original['decoding_selection']['models']['transformer']['selected']['BLEU-4']
    assert math.isclose(metrics['42']['beam4']['best'], old, abs_tol=1e-7)
    assert record['gate'] == gate(metrics)
    assert ('test' in record) == record['gate']['evaluate_test']
    if 'test' in record:
        test = record['test']
        assert test['evaluation_model'] == original['evaluation_model'] and test['seconds'] > 0
        refs = [r['en'] for r in bundle['raw']['test']]
        assert [r['index'] for r in test['rows']] == list(range(1000))
        actual, rouge = lexical_metrics([r['prediction'] for r in test['rows']], refs)
        assert np.allclose([r['rougeL'] for r in test['rows']], rouge)
        assert all(math.isfinite(r['bert_f1']) for r in test['rows'])
        actual['BERTScore'] = float(np.mean([r['bert_f1'] for r in test['rows']]))
        assert actual.keys() == test['metrics'].keys()
        assert all(abs(actual[key] - test['metrics'][key]) < 1e-6 for key in actual)
        assert test_effects(results, test['rows'], refs) == test['paired']
    return record


def main():
    import torch
    import train
    from data import load_bundle
    from inference import generate_predictions
    from models import parameter_count

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    p.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    p.add_argument(
        '--snapshots-dir', type=Path, help='Optional separate deterministic run with retained epochs'
    )
    p.add_argument('--eval-model-dir', type=Path, default=ROOT / 'cache' / 'deberta-large-mnli')
    args = p.parse_args()
    results = args.results_dir
    pool = args.snapshots_dir or results
    torch.set_num_threads(4)
    train.seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = load_bundle(args.data_dir)
    protocol = plan(results)
    if read(results / 'summary.json')['models']['transformer']['decoding'] != {
        'beam_size': 4,
        'max_len': 80,
        'length_penalty': 1.0,
    }:
        raise ValueError('Expected the original matched test strategy. No test comparison performed.')
    outputs, identities = {}, {}
    for seed in SEEDS:
        model, states, identities[str(seed)] = load_pair(results, pool, seed)
        assert parameter_count(model) == protocol['checkpoints'][str(seed)]['parameters']
        outputs[str(seed)] = {mode: {} for mode in MODES}
        for kind in KINDS:
            model.load_state_dict(states[kind])
            model.to(device).eval()
            assert model.output.weight is model.embedding.weight
            for mode, (width, alpha) in MODES.items():
                pred, _ = generate_predictions(
                    model,
                    bundle,
                    'valid',
                    device,
                    batch_size=64,
                    beam_size=width,
                    length_penalty=alpha,
                    max_len=80,
                )
                outputs[str(seed)][mode][kind] = pred
        del model, states
        print('Validation done', seed, flush=True)
    metrics = validation_summary(outputs, [r['en'] for r in bundle['raw']['valid']])
    outcome = gate(metrics)
    print('Validation:', metrics, outcome, flush=True)
    record = dict(
        protocol=protocol, validation=outputs, metrics=metrics, gate=outcome, state_ids=identities
    )
    probes = read(results / 'validation_probes.json')['predictions']
    for seed in SEEDS:
        if outputs[str(seed)]['greedy']['best'] != probes[f'transformer_{seed}']:
            raise ValueError('Validation replay diverged; no test comparison performed.')
    if outcome['evaluate_test']:
        model, states, info = load_pair(results, pool, 42)
        assert info == identities['42']
        model.load_state_dict(states['average'])
        record['test'] = score_test(
            model.to(device).eval(), bundle, results, args.eval_model_dir, device
        )
        print('Frozen test comparison', record['test']['metrics'], flush=True)
    verify(results, bundle, record)
    train.write_json(results / 'checkpoint_average.json', record)


if __name__ == '__main__':
    main()
