"""Run the entire published protocol, or independently check the weight-free results."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='No model download, training or test generation')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--results-dir', type=Path, default=None, help='Defaults to results_reproduced, or results in verify-only mode')
    parser.add_argument('--output-dir', type=Path, default=ROOT.parent / 'output' / 'experiment4' / 'reproduced')
    args = parser.parse_args()
    results = args.results_dir or ROOT / ('results' if args.verify_only else 'results_reproduced')

    if not __debug__:
        parser.error('Use Python without -O to keep all validation checks enabled.')
    published = (ROOT / 'results').resolve()
    if not args.verify_only and (results.resolve().is_relative_to(published)
                                 or published.is_relative_to(results.resolve())):
        parser.error('Please use a new results directory, separate from published measurements.')

    def run(name, *options):
        print('Running', name, flush=True)
        # bert-score deduplicates sentences with set() before batching equal-length strings.
        env = os.environ.copy()
        if name in ('evaluate.py', 'evaluate_variants.py', 'checkpoint_average.py'):
            env['PYTHONHASHSEED'] = '0'
        subprocess.run([sys.executable, '-X', 'utf8', '-u', str(ROOT / name), *map(str, options)],
                       check=True, env=env)

    # The bundled record pins the dataset revision even for a fresh output folder.
    run('prepare_data.py', '--data-dir', args.data_dir)
    common = ('--data-dir', args.data_dir, '--results-dir', results)
    run('check_models.py')
    run('check_variants.py')
    run('check_reproduction.py')
    run('check_ablation.py')
    run('check_probes.py')
    run('check_kv_cache.py')
    run('check_averaging.py')
    if not args.verify_only:
        run('run_experiments.py', *common)
        run('train_variants.py', *common)
        run('repeat_variants.py', *common)
        run('warmup.py', *common)
        run('download_eval_model.py')
        run('evaluate.py', *common)
        run('evaluate_variants.py', *common)
        run('beam_width.py', *common)
        run('validation_probes.py', *common)
        run('analyze_results.py', *common)
        run('checkpoint_average.py', *common)
        import json
        if json.loads((results/'environment.json').read_text(encoding='utf8'))['device']=='cuda':
            run('benchmark_cache.py', *common, '--out', results/'cache_benchmark.json')
    checks = ['--check-stored'] if args.verify_only else []
    run('verify_results.py', *common, *checks)
    if not args.verify_only:
        run('build_report.py', *common, '--output-dir', args.output_dir)
        print('Generated', args.output_dir / 'report.tex', flush=True)


if __name__ == '__main__':
    main()
