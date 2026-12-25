"""Two validation-only interventions using frozen checkpoints and greedy decoding."""
import argparse
import json
from pathlib import Path

if __name__ == '__main__':
    import tune_decoding  # Initialize NLTK dependencies before CUDA DLLs on Windows.

import torch
from torch import nn
from sacrebleu.metrics import BLEU

from analyze_results import digest, paired_bleu, read
from data import load_bundle
from models import PAD, BOS, Seq2Seq, GRUSeq2Seq, build_model, parameter_count
from variants import BiAttention

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
GRUS = ('rnn_attention', 'bigru_attention')
MODES = ('learned', 'uniform', 'shift')
SOURCES = ('validation_probes.py', 'models.py', 'variants.py', 'inference.py', 'data.py', 'analyze_results.py')


def intervene(weights, mask, mode):
    """Mask is True for right padding. Non-padding positions include both boundaries."""
    if mode == 'learned':
        return weights
    lengths = (~mask).sum(-1, keepdim=True)
    if mode == 'uniform':
        return ((~mask).to(weights.dtype) / lengths)[:, None, :].expand_as(weights)
    if mode != 'shift':
        raise ValueError(mode)
    # The shift changes the location, but preserves the distribution of weights.
    positions = torch.arange(mask.size(1), device=mask.device)
    source = (positions - lengths // 2) % lengths
    return weights.gather(-1, source[:, None, :].expand_as(weights)).masked_fill(mask[:, None, :], 0)


class AttentionProbe:
    mode = 'learned'

    def attend(self, queries, memory, mask):
        original, weights = super().attend(queries, memory, mask)
        if self.mode == 'learned':
            return original, weights
        changed = intervene(weights, mask, self.mode)
        return torch.bmm(changed, memory), changed


class UniProbe(AttentionProbe, GRUSeq2Seq):
    def __init__(self, vocab_size, dropout):
        super().__init__(vocab_size, attention=True, dropout=dropout)


class BiProbe(AttentionProbe, BiAttention):
    pass


def average_probabilities(logits):
    rows = torch.stack(logits).float()
    rows[..., [PAD, BOS]] = -torch.inf
    return rows.softmax(-1).mean(0)


class GreedyEnsemble(Seq2Seq):
    """At each step the members condition on the same generated prefix."""
    def __init__(self, models):
        super().__init__()
        self.members = nn.ModuleList(models)

    def encode(self, src):
        return [model.encode(src) for model in self.members]

    def decode_step(self, tokens, states):
        outputs = [model.decode_step(tokens, state)
                   for model, state in zip(self.members, states, strict=True)]
        logits, new_states = zip(*outputs)
        # Greedy selection uses argmax, so no log transform is necessary.
        return average_probabilities(logits), new_states

    def generate(self, src, max_len=80, beam_size=1, length_penalty=.6):
        if beam_size != 1:
            raise ValueError('Only greedy decoding is defined for this diagnostic')
        return super().generate(src, max_len, beam_size, length_penalty)


def selected(results, kind, seed):
    folder = results / 'variants' if kind == 'bigru_attention' else results
    if seed != 42:
        folder = folder / 'replicates' / f'seed{seed}' / kind
    selection = read(folder / 'selection.json')
    run = selection['selected_runs'][kind]
    row = next(c for c in selection['candidates'] if c['run_id'] == run)
    assert row['config']['seed'] == seed and row['model_type'] == kind
    assert row['config']['lr'] == .001
    return folder / 'runs' / run / 'best.pt', row


def plan(results):
    sources = {src: digest(ROOT / src) for src in SOURCES}
    models = {}
    for kind, seed in [(k, 42) for k in GRUS] + [('transformer', s) for s in SEEDS]:
        _, row = selected(results, kind, seed)
        models[f'{kind}_{seed}'] = {k: row[k] for k in ('parameters', 'best_epoch', 'best_checkpoint_sha256')}
    return dict(split='valid', count=1014, for_selection=False, batch_size=64, max_len=80,
                beam_size=1, source_sha256=sources, checkpoints=models)


def summarize(results, bundle, predictions):
    refs = [row['en'] for row in bundle['raw']['valid']]
    assert len(refs) == 1014
    pairs, controls = {}, {}
    for name in GRUS:
        key = name + '_learned'
        controls[key] = selected(results, name, 42)[1]['best_val_bleu4']
        for mode in MODES[1:]:
            pairs[name + '_' + mode] = (name + '_' + mode, key)
    for seed in SEEDS:
        key = f'transformer_{seed}'
        controls[key] = selected(results, 'transformer', seed)[1]['best_val_bleu4']
        pairs[f'ensemble_vs_{seed}'] = ('ensemble', key)
    assert set(predictions) == set(controls) | {a for a, b in pairs.values()}
    assert all(len(v) == len(refs) and all(isinstance(s, str) for s in v) for v in predictions.values())
    scores = {k: BLEU().corpus_score(v, [refs]).score for k, v in predictions.items()}
    for key, target in controls.items():
        assert abs(scores[key] - target) < 1e-6, (key, scores[key], target)
    return {'bleu4': scores, 'paired': paired_bleu(refs, predictions, scores, pairs)}


def verify(results, bundle):
    record = read(results / 'validation_probes.json')
    assert record['protocol'] == plan(results)
    assert record['summary'] == summarize(results, bundle, record['predictions'])


def main():
    from inference import generate_predictions
    from train import seed_everything
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = load_bundle(args.data_dir)
    results = args.results_dir
    protocol = plan(results)
    predictions = {}

    def restore(kind, seed):
        path, row = selected(results, kind, seed)
        assert digest(path) == row['best_checkpoint_sha256']
        state = torch.load(path, map_location='cpu', weights_only=False)
        assert state['provenance']['dataset'] == bundle['metadata']
        assert state['config']['seed'] == seed
        factory = {'rnn_attention': UniProbe, 'bigru_attention': BiProbe}.get(kind)
        dropout = state['config']['dropout']
        size = bundle['vocab_size']
        model = factory(size, dropout) if factory else build_model(kind, size, dropout=dropout)
        model.load_state_dict(state['model_state'])
        assert parameter_count(model) == row['parameters']
        return model.to(device).eval()

    def run(key, model):
        predictions[key], _ = generate_predictions(model, bundle, 'valid', device, batch_size=64,
                                                  beam_size=1, max_len=80)
        print('Generated', key, len(predictions[key]), flush=True)

    for name in GRUS:
        model = restore(name, 42)
        for mode in MODES:
            model.mode = mode
            run(name + '_' + mode, model)
    members = [restore('transformer', seed) for seed in SEEDS]
    for seed, member in zip(SEEDS, members):
        run(f'transformer_{seed}', member)
    run('ensemble', GreedyEnsemble(members))
    summary = summarize(results, bundle, predictions)
    print(json.dumps(summary, indent=2))
    record = dict(protocol=protocol, summary=summary, predictions=predictions)
    (results/'validation_probes.json').write_text(json.dumps(record, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
