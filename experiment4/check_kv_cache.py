"""Small deterministic CPU checks for incremental Transformer inference."""

import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import torch
from torch import nn

from kv_cache import CachedTransformer, _CacheSearch
from models import BOS, EOS, PAD, TransformerSeq2Seq


def make_model(seed):
    torch.manual_seed(seed)
    return TransformerSeq2Seq(
        31, embedding_dim=32, heads=4, layers=2, feedforward_dim=64, dropout=0.2
    ).eval()


def check_close(expected, actual):
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    return (expected - actual).abs().max().item()


def forced_prefix(model, src):
    # Include different PAD positions, EOS followed by PAD, and an entirely
    # blocked source/target row to exercise finite all-masked attention.
    prefix = torch.tensor(
        [[BOS, 7, 5, EOS, PAD, PAD], [BOS, 8, 9, 10, 11, EOS], [PAD, PAD, 13, PAD, EOS, PAD]]
    )
    adapter = _CacheSearch(model, 1)
    state = adapter.encode(src)
    reference_state = model.encode(src)
    largest = 0.0
    for end in range(1, prefix.shape[1] + 1):
        current = prefix[:, :end]
        expected, _ = model.decode_step(current, reference_state)
        actual, state = adapter.decode_step(current, state)
        largest = max(largest, check_close(expected, actual))
        assert torch.equal(state.target_mask, current.eq(PAD))
        assert all(k.shape[2] == end and v.shape[2] == end for k, v in state.self_kv)
    return largest


def duplicate_parents(model, src):
    beam = 4
    expanded = src.repeat_interleave(beam, dim=0)
    adapter = _CacheSearch(model, beam)
    state = adapter.encode(expanded)
    ref_state = model.encode(expanded)
    static = state.cross_kv
    assert static[0][0].shape[0] == len(src)
    prefix = torch.full((len(expanded), 1), BOS)
    parent = torch.tensor([0, 0, 1, 1, 7, 6, 6, 6, 9, 9, 9, 8])
    following = [
        torch.tensor([7, 8, EOS, 4, 10, 11, 12, 13, 14, EOS, 15, 16]),
        torch.tensor([17, 18, PAD, 19, EOS, 20, 21, 22, PAD, 23, PAD, 24]),
        torch.tensor([25, 26, PAD, 27, PAD, 28, 29, EOS, PAD, EOS, PAD, 30]),
    ]
    largest = 0.0
    for ids in following:
        actual, state = adapter.decode_step(prefix, state)
        expected, ref_state = model.decode_step(prefix, ref_state)
        largest = max(largest, check_close(expected, actual))
        original = state
        state = adapter.reorder_state(state, parent)
        assert state.cross_kv is static
        assert state.source_mask is original.source_mask
        assert torch.equal(state.target_mask, original.target_mask[parent])
        for (k, v), (before_k, before_v) in zip(state.self_kv, original.self_kv):
            assert torch.equal(k, before_k[parent])
            assert torch.equal(v, before_v[parent])
        ref_state = model.reorder_state(ref_state, parent)
        prefix = torch.cat((prefix[parent], ids.unsqueeze(1)), dim=1)
    actual, _ = adapter.decode_step(prefix, state)
    expected, _ = model.decode_step(prefix, ref_state)
    return max(largest, check_close(expected, actual))


class ScheduledHead(nn.Module):
    """Force different EOS times across sentences, preserving real decoder runs."""

    def __init__(self, original, beam_size):
        super().__init__()
        self.original = original
        self.beam_size = beam_size
        self.step = 0

    def forward(self, hidden):
        logits = self.original(hidden)
        logits = logits * 0.01
        self.step += 1
        stop = torch.tensor([1, 3, 4]).repeat_interleave(self.beam_size)
        # High margin makes each best hypothesis follow the schedule.
        logits[:, EOS] += torch.where(stop <= self.step, 30.0, -30.0)
        logits[:, 7] += 10
        return logits


def check_mixed_eos(src, beam_size):
    model = make_model(53)
    head = ScheduledHead(model.output, beam_size)
    model.output = head
    model.eval()
    options = dict(max_len=7, beam_size=beam_size, length_penalty=1.0)
    expected = model.generate(src, **options)
    head.step = 0
    generated = CachedTransformer(model).generate(src, **options)
    assert torch.equal(generated, expected)
    for row, stop_step in zip(generated, (1, 3, 4)):
        assert row[stop_step - 1].item() == EOS
        assert row[stop_step:].eq(PAD).all()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    src = torch.tensor([[BOS, 6, EOS, PAD, PAD], [BOS, 9, 10, 12, EOS], [PAD, PAD, PAD, PAD, PAD]])
    maximum_prefix = maximum_reordered = 0
    tested = 0
    for seed in (42, 43, 44):
        model = make_model(seed)
        maximum_prefix = max(maximum_prefix, forced_prefix(model, src))
        maximum_reordered = max(maximum_reordered, duplicate_parents(model, src))
        cached = CachedTransformer(model)
        for max_len in (1, 6, 12):
            for beam_size, alpha in ((1, 0.6), (4, 0.0), (4, 0.6), (4, 1.0)):
                options = dict(max_len=max_len, beam_size=beam_size, length_penalty=alpha)
                assert torch.equal(model.generate(src, **options), cached.generate(src, **options)), (
                    seed,
                    options,
                )
                tested += 1
    for beam_size in (1, 4):
        check_mixed_eos(src, beam_size)
    print(f"forced prefix maximum abs logit difference: {maximum_prefix:.8g}")
    print(f"repeated beam parent maximum abs logit difference: {maximum_reordered:.8g}")
    print(f"exact generated token checks: {tested} + 2 mixed-EOS checks")


if __name__ == '__main__':
    main()
