"""Apply the same validation-only decoding grid and test protocol to both ablations."""
import argparse
import json
from pathlib import Path

import evaluate  # Initializes Windows dependencies in the same order as baseline testing.
import tune_decoding
from train import file_sha256, write_json
from variants import CONTROLS, build_variant

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--eval-model-dir', type=Path, default=ROOT / 'cache' / 'deberta-large-mnli')
    args = parser.parse_args()
    folder = args.results_dir / 'variants'
    selection = json.loads((folder / 'selection.json').read_text(encoding='utf8'))
    assert set(selection['selected_runs']) == set(CONTROLS)
    for run in selection['candidates']:
        assert file_sha256(folder / 'runs' / run['run_id'] / 'best.pt') == run['best_checkpoint_sha256']
        for filename, digest in run['provenance']['source_sha256'].items():
            assert file_sha256(ROOT / filename) == digest
    common = ['--results-dir', str(folder), '--data-dir', str(args.data_dir)]
    # Isolate this extension from the original experiment and its measured source digests.
    previous = tune_decoding.build_model, evaluate.build_model
    try:
        tune_decoding.build_model = evaluate.build_model = build_variant
        tune_decoding.main(common)
        evaluate.main(common + ['--eval-model-dir', str(args.eval_model_dir)])
    finally:
        tune_decoding.build_model, evaluate.build_model = previous
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
    summary['evaluation_source_sha256'].update(
        {f: file_sha256(ROOT / f) for f in ['evaluate_variants.py', 'variants.py']})
    summary['controls'] = CONTROLS
    summary['primary_comparison'] = 'seed 42, lr 0.001, matched greedy FP32'
    write_json(folder / 'summary.json', summary)


if __name__ == '__main__':
    main()

