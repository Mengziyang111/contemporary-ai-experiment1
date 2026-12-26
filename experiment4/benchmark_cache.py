"""Paired FP32 CUDA timing on the full, fixed Multi30k validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
import zoneinfo  # noqa: F401 - Initialize Windows extensions before CUDA DLLs.
from datetime import datetime, timezone
from pathlib import Path

import pandas  # noqa: F401 - Initialize evaluation dependencies before torch on Windows.

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
from sacrebleu.metrics import BLEU
from tokenizers import Tokenizer

from data import decode
from kv_cache import CachedTransformer
from models import PAD, build_model, parameter_count


ROOT = Path(__file__).resolve().parent
SOURCES = ('benchmark_cache.py', 'kv_cache.py', 'check_kv_cache.py', 'models.py', 'data.py')
BEAMS = {
    'greedy': {'beam_size': 1, 'length_penalty': 0.6},
    'beam4': {'beam_size': 4, 'length_penalty': 1.0},
}
METHODS = ('original', 'cached')
COUNT, BATCH_SIZE, MAX_LEN = 1014, 64, 80


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(results, require_weights=True):
    selection = read(results / 'selection.json')
    assert not selection['test_used_for_selection']
    run = selection['selected_runs']['transformer']
    row = next(candidate for candidate in selection['candidates'] if candidate['run_id'] == run)
    assert row['model_type'] == 'transformer' and row['config']['seed'] == 42
    path = results / 'runs' / run / 'best.pt'
    if require_weights or path.exists():
        assert digest(path) == row['best_checkpoint_sha256']
    return path, row


def plan(results, data_dir):
    path, row = checkpoint(results, require_weights=False)
    dataset = row['provenance']['dataset']
    tokenizer_path = data_dir / 'tokenizer_8000.json'
    validation_path = data_dir / 'val.jsonl'
    tokenizer_sha = digest(tokenizer_path)
    validation_sha = digest(validation_path)
    assert tokenizer_sha == dataset['tokenizer_sha256']
    assert validation_sha == dataset['files']['val.jsonl']['sha256']
    assert dataset['files']['val.jsonl']['rows'] == COUNT
    return {
        'split': 'valid',
        'count': COUNT,
        'for_selection': False,
        'batch_size': BATCH_SIZE,
        'max_len': MAX_LEN,
        'dtype': 'FP32',
        'configs': BEAMS,
        'methods': list(METHODS),
        'timed_region': 'Host-to-device copy, model.generate, device-to-host copy and token collection; excludes tokenizer, metrics and CPU collation',
        'memory': 'Absolute CUDA peak allocated and reserved bytes, includes resident model',
        'difference': 'Exact token IDs including EOS, with trailing PAD removed per sentence; raw padded differences also reported',
        'warmup': 'One complete validation pass per method and configuration, excluded from timing',
        'order': 'Alternate original/cached then cached/original for each paired repeat',
        'checkpoint': {
            'run': row['run_id'],
            'file': path.name,
            'sha256': row['best_checkpoint_sha256'],
            'seed': 42,
            'epoch': row['best_epoch'],
            'parameters': row['parameters'],
        },
        'dataset': {
            'revision': dataset['revision'],
            'val_sha256': validation_sha,
            'tokenizer_sha256': tokenizer_sha,
        },
        'source_sha256': {name: digest(ROOT / name) for name in SOURCES},
    }


def validation(data_dir):
    """Load only local validation rows and the frozen tokenizer, without writes."""
    tokenizer = Tokenizer.from_file(str(data_dir / 'tokenizer_8000.json'))
    assert [tokenizer.token_to_id(x) for x in ('<pad>', '<unk>', '<bos>', '<eos>')] == [0, 1, 2, 3]
    rows = [
        json.loads(line)
        for line in (data_dir / 'val.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    assert len(rows) == COUNT
    sources = [
        torch.tensor(item.ids, dtype=torch.long)
        for item in tokenizer.encode_batch([row['de'] for row in rows])
    ]
    batches = [
        torch.nn.utils.rnn.pad_sequence(sources[i : i + BATCH_SIZE], batch_first=True, padding_value=PAD)
        for i in range(0, len(sources), BATCH_SIZE)
    ]
    return tokenizer, [row['en'] for row in rows], batches


def trim_padding(row):
    end = len(row)
    while end and row[end - 1] == PAD:
        end -= 1
    return row[:end]


def token_digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode('utf-8')).hexdigest()


@torch.no_grad()
def generate(model, batches, device, config):
    # Clear prior method's allocator cache before a pass to measure its own peak.
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    rows = []
    for src in batches:
        generated = model.generate(src.to(device), max_len=MAX_LEN, **config)
        rows.extend(generated.cpu().tolist())
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    assert len(rows) == COUNT
    return rows, {
        'seconds': elapsed,
        'peak_allocated_bytes': peak_allocated,
        'peak_reserved_bytes': peak_reserved,
    }


def metrics(rows, tokenizer, refs):
    canonical = [trim_padding(row) for row in rows]
    predictions = [decode(tokenizer, row) for row in canonical]
    return canonical, {
        'token_sha256': token_digest(canonical),
        'raw_token_sha256': token_digest(rows),
        'BLEU-4': BLEU().corpus_score(predictions, [refs]).score,
    }


def summarize(pairs):
    summary = {}
    for method in METHODS:
        rows = [pair['measurements'][method] for pair in pairs]
        summary[method] = {
            'median_seconds': statistics.median(row['seconds'] for row in rows),
            'peak_allocated_bytes': max(row['peak_allocated_bytes'] for row in rows),
            'peak_reserved_bytes': max(row['peak_reserved_bytes'] for row in rows),
            'BLEU-4': statistics.median(row['BLEU-4'] for row in rows),
            'distinct_output_hashes': len({row['token_sha256'] for row in rows}),
        }
    summary['median_time_speedup'] = (
        summary['original']['median_seconds'] / summary['cached']['median_seconds']
    )
    summary['token_difference_sentences'] = max(pair['token_difference_sentences'] for pair in pairs)
    summary['raw_padded_difference_sentences'] = max(
        pair['raw_padded_difference_sentences'] for pair in pairs
    )
    summary['min_token_difference_sentences'] = min(pair['token_difference_sentences'] for pair in pairs)
    return summary


def verify(results, record_path=None, data_dir=ROOT / 'data'):
    """Validate protocol, input/source hashes, raw measurements and summaries.

    The aggregate record stores no predictions, references or model weights;
    numerical output comparisons were performed during the measured runs.
    """
    results, data_dir = Path(results), Path(data_dir)
    record_path = Path(record_path) if record_path else results / 'cache_benchmark.json'
    record = read(record_path)
    assert record['protocol'] == plan(results, data_dir)
    assert record['actual_parameters'] == record['protocol']['checkpoint']['parameters']
    assert record['environment']['device_type'] == 'cuda'
    assert record['environment']['precision'] == 'FP32'
    assert record['repeats'] >= 6
    assert set(record['results']) == set(BEAMS)
    baseline = read(results / 'decoding_selection.json')['models']['transformer']['candidates']
    for name, result in record['results'].items():
        expected_bleu = next(
            c['BLEU-4']
            for c in baseline
            if c['beam_size'] == BEAMS[name]['beam_size']
            and (name == 'greedy' or c['length_penalty'] == BEAMS[name]['length_penalty'])
        )
        pairs = result['pairs']
        assert len(pairs) == record['repeats']
        for i, pair in enumerate(pairs):
            expected = list(METHODS if i % 2 == 0 else reversed(METHODS))
            assert pair['repeat'] == i + 1 and pair['order'] == expected
            assert set(pair['measurements']) == set(METHODS)
            for row in pair['measurements'].values():
                assert math.isfinite(row['seconds']) and row['seconds'] > 0
                assert math.isfinite(row['BLEU-4']) and 0 <= row['BLEU-4'] <= 100
                assert 0 < row['peak_allocated_bytes'] <= row['peak_reserved_bytes']
                assert len(bytes.fromhex(row['token_sha256'])) == 32
                assert len(bytes.fromhex(row['raw_token_sha256'])) == 32
            original = pair['measurements']['original']
            assert abs(original['BLEU-4'] - expected_bleu) < 1e-6
            cached = pair['measurements']['cached']
            count = pair['token_difference_sentences']
            raw_count = pair['raw_padded_difference_sentences']
            assert 0 <= count <= raw_count <= COUNT
            assert (count == 0) == (original['token_sha256'] == cached['token_sha256'])
            assert (raw_count == 0) == (original['raw_token_sha256'] == cached['raw_token_sha256'])
            if count == 0:
                assert original['BLEU-4'] == cached['BLEU-4']
        assert result['summary'] == summarize(pairs)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=6)
    args = parser.parse_args()
    if args.repeats < 6:
        parser.error('--repeats must be at least six')
    if not torch.cuda.is_available():
        parser.error('An available CUDA device is required for this benchmark')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda')
    protocol = plan(args.results_dir, args.data_dir)
    path, row = checkpoint(args.results_dir)
    tokenizer, refs, batches = validation(args.data_dir)
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['config']['seed'] == 42
    assert state['epoch'] == protocol['checkpoint']['epoch']
    assert state['provenance']['dataset'] == row['provenance']['dataset']
    model = build_model('transformer', tokenizer.get_vocab_size(), dropout=state['config']['dropout'])
    model.load_state_dict(state['model_state'])
    model = model.to(device).float().eval()
    assert parameter_count(model) == row['parameters'] == state['parameters']
    models = {'original': model, 'cached': CachedTransformer(model).eval()}
    del state
    properties = torch.cuda.get_device_properties(device)
    record = {
        'protocol': protocol,
        'repeats': args.repeats,
        'actual_parameters': parameter_count(model),
        'environment': {
            'device_type': device.type,
            'device_name': properties.name,
            'device_total_bytes': properties.total_memory,
            'torch_version': str(torch.__version__),
            'cuda_version': torch.version.cuda,
            'precision': 'FP32',
            'allow_tf32': False,
        },
        'results': {},
    }
    for name, config in BEAMS.items():
        for method, member in models.items():
            print(f'Warmup {name} {method}', flush=True)
            generate(member, batches, device, config)
        pairs = []
        for i in range(args.repeats):
            order = METHODS if i % 2 == 0 else tuple(reversed(METHODS))
            raws, canonical, measurements = {}, {}, {}
            for method in order:
                raws[method], row = generate(models[method], batches, device, config)
                canonical[method], scores = metrics(raws[method], tokenizer, refs)
                measurements[method] = dict(row, **scores)
                print(name, i + 1, method, measurements[method], flush=True)
            pair = {
                'repeat': i + 1,
                'order': list(order),
                'measurements': measurements,
                'token_difference_sentences': sum(a != b for a, b in zip(*canonical.values())),
                'raw_padded_difference_sentences': sum(a != b for a, b in zip(*raws.values())),
            }
            pairs.append(pair)
        record['results'][name] = {'pairs': pairs, 'summary': summarize(pairs)}
    record['evaluated_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
    verify(args.results_dir, args.out, args.data_dir)


if __name__ == '__main__':
    main()
