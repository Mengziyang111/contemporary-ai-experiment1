"""Validation-only width ablation. Never change the published test decoder."""
import argparse
import json
from pathlib import Path

import tune_decoding  # initialize Windows dependencies in the same order as training
import torch
from sacrebleu.metrics import BLEU
from analyze_results import ORDER, PRIMARY
from data import load_bundle
from inference import generate_predictions
from models import build_model
from train import file_sha256, seed_everything, write_json
from variants import build_variant

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    seed_everything(42)
    bundle = load_bundle(args.data_dir)
    refs = [r['en'] for r in bundle['raw']['valid']]
    assert len(refs) == 1014
    output = {'split': 'valid', 'count': len(refs), 'length_penalty': 0.6,
              'max_len': 80, 'batch_size': 64, 'for_selection': False, 'models': {},
              'source_sha256': {n: file_sha256(ROOT / n) for n in
                                ['beam_width.py', 'models.py', 'variants.py', 'inference.py', 'data.py']}}
    for name in ORDER:
        folder = args.results_dir if name in PRIMARY else args.results_dir / 'variants'
        frozen = json.loads((folder / 'decoding_selection.json').read_text(encoding='utf8'))['models'][name]
        path = folder / 'runs' / frozen['run'] / 'best.pt'
        assert file_sha256(path) == frozen['checkpoint_sha256']
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        assert ckpt['config']['seed'] == 42 and ckpt['provenance']['dataset'] == bundle['metadata']
        factory = build_model if name in PRIMARY else build_variant
        model = factory(name, bundle['vocab_size'], dropout=ckpt['config']['dropout']).to(device).eval()
        model.load_state_dict(ckpt['model_state'])
        rows = []
        for width in (2, 4, 8):
            texts, seconds = generate_predictions(model, bundle, 'valid', device, batch_size=64,
                                                  beam_size=width, length_penalty=.6, max_len=80)
            score = BLEU().corpus_score(texts, [refs]).score
            print(name, width, round(score, 4), round(seconds, 2), flush=True)
            if width == 4:
                reference = next(c for c in frozen['candidates'] if c['beam_size']==4 and c['length_penalty']==.6)
                assert abs(score - reference['BLEU-4']) < 1e-6, (name, score, reference)
            rows.append(dict(width=width, bleu4=score, seconds=seconds, predictions=texts))
        output['models'][name] = dict(run=frozen['run'], checkpoint_sha256=frozen['checkpoint_sha256'], rows=rows)
        del model
    write_json(args.results_dir / 'beam_width.json', output)


if __name__ == '__main__':
    main()
