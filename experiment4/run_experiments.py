"""Reproduce the full protocol: LR search, three-seed validation, then decode tuning."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=10)
    args = parser.parse_args()
    common = ['--data-dir', str(args.data_dir), '--epochs', str(args.epochs), '--patience', str(args.patience)]
    def run(script, options):
        subprocess.run([sys.executable, '-u', str(ROOT / script)] + options, check=True)
    run('keep_checkpoints.py', common + ['--results-dir', str(args.results_dir), '--seed', '42'])
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    primary = read(args.results_dir / 'selection.json')
    stability = {'seeds': [42, 43, 44], 'metric': 'best full validation greedy BLEU-4',
                 'hyperparameters_selected_at_seed': 42, 'primary_test_seed': 42,
                 'test_used_for_selection': False, 'models': {}}
    for kind, run_id in primary['selected_runs'].items():
        first = next(row for row in primary['candidates'] if row['run_id'] == run_id)
        lr = first['config']['lr']; rows = [{'seed': 42, 'BLEU-4': first['best_val_bleu4'], 'best_epoch': first['best_epoch']}]
        for seed in [43, 44]:
            # A separate folder per architecture avoids overwriting selection.json.
            folder = args.results_dir / 'replicates' / f'seed{seed}' / kind
            run('keep_checkpoints.py', common + ['--results-dir', str(folder), '--seed', str(seed), '--models', kind, '--lrs', str(lr)])
            item = read(folder / 'selection.json')['candidates'][0]
            rows.append({'seed': seed, 'BLEU-4': item['best_val_bleu4'], 'best_epoch': item['best_epoch']})
        values = [row['BLEU-4'] for row in rows]
        stability['models'][kind] = {'lr': lr, 'runs': rows, 'mean': float(np.mean(values)),
                                     'sample_std': float(np.std(values, ddof=1))}
        (args.results_dir / 'seed_stability.json').write_text(json.dumps(stability, indent=2), encoding='utf-8')
    run('tune_decoding.py', ['--results-dir', str(args.results_dir), '--data-dir', str(args.data_dir)])
    print('Training and validation-only choices complete. Run evaluate.py next.', flush=True)


if __name__ == '__main__':
    main()
