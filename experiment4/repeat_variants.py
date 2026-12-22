"""Repeat both matched variants at validation seeds 43 and 44."""
import argparse
import json
from pathlib import Path
import statistics

import train
from train_variants import variant_training
from variants import CONTROLS

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def summarize(results):
    record = read(results / 'seed_stability.json')
    for name in CONTROLS:
        rows = []
        for seed in (42, 43, 44):
            folder = results / 'variants'
            if seed != 42:
                folder = folder / 'replicates' / f'seed{seed}' / name
            selection = read(folder / 'selection.json')
            run = next(r for r in selection['candidates'] if r['run_id'] == selection['selected_runs'][name])
            assert run['config']['seed'] == seed and run['config']['lr'] == .001
            rows.append({'seed': seed, 'BLEU-4': run['best_val_bleu4'], 'best_epoch': run['best_epoch']})
        scores = [r['BLEU-4'] for r in rows]
        record['models'][name] = dict(lr=.001, runs=rows, mean=statistics.mean(scores),
                                      sample_std=statistics.stdev(scores))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    folder = args.results_dir / 'variants'
    original = read(folder / 'selection.json')
    with variant_training():
        for seed in (43, 44):
            for name in CONTROLS:
                target = folder / 'replicates' / f'seed{seed}' / name
                print(f'Starting {name}, seed {seed}', flush=True)
                train.main(['--results-dir', str(target), '--data-dir', str(args.data_dir),
                            '--models', name, '--seed', str(seed), '--lrs', '0.001',
                            '--epochs', '60', '--patience', '10'])
                control = next(r for r in original['candidates'] if r['model_type'] == name)
                item = read(target / 'selection.json')['candidates'][0]
                assert item['config'] == dict(control['config'], seed=seed)
                assert item['provenance'] == control['provenance']
    train.write_json(args.results_dir / 'five_model_stability.json', summarize(args.results_dir))


if __name__ == '__main__':
    main()
