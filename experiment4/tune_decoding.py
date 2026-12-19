"""Freeze decoding choices on the complete validation split, never test scores."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import zoneinfo
import pandas  # Load NLTK's optional dependency before CUDA DLLs on Windows.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from data import load_bundle
from models import build_model
from inference import generate_predictions, lexical_metrics

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    selection = json.loads((args.results_dir / 'selection.json').read_text(encoding='utf-8'))
    assert not selection['test_used_for_selection']
    bundle = load_bundle(args.data_dir)
    refs = [row['en'] for row in bundle['raw']['valid']]
    # Fixed in advance: one greedy control and three beam length penalties.
    configs = [(1, 0.6), (4, 0.0), (4, 0.6), (4, 1.0)]
    output = {'split': 'valid', 'count': len(refs), 'test_used_for_selection': False,
              'selection': selection['selected_runs'], 'models': {},
              'criterion': 'highest validation BLEU-4; tie smaller beam then smaller length penalty',
              'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in ['models.py', 'inference.py', 'tune_decoding.py']}}
    for kind, run in selection['selected_runs'].items():
        path = args.results_dir / 'runs' / run / 'best.pt'
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        model = build_model(kind, bundle['vocab_size'], dropout=ckpt['config']['dropout']).to(device).eval()
        model.load_state_dict(ckpt['model_state'])
        candidates = []
        for beam, alpha in configs:
            preds, seconds = generate_predictions(model, bundle, 'valid', device,
                batch_size=64, beam_size=beam, length_penalty=alpha, max_len=80)
            metrics, _ = lexical_metrics(preds, refs)
            row = {'beam_size': beam, 'length_penalty': alpha, 'max_len': 80,
                   'BLEU-4': metrics['BLEU-4'], 'generation_seconds': seconds}
            candidates.append(row)
            print(kind, row, flush=True)
        chosen = min(candidates, key=lambda row: (-row['BLEU-4'], row['beam_size'], row['length_penalty']))
        output['models'][kind] = {'run': run, 'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'candidates': candidates, 'selected': chosen}
        del model
        if device.type == 'cuda': torch.cuda.empty_cache()
    output['frozen_at_utc'] = datetime.now(timezone.utc).isoformat()
    (args.results_dir / 'decoding_selection.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    return output


if __name__ == '__main__':
    main()
