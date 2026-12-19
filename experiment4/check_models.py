"""CPU functional checks for masks, hand-built Transformer and beam generation."""
import math

import torch
from torch import nn

from models import BOS, EOS, PAD, MultiHeadAttention, Seq2Seq, build_model, parameter_count


def trimmed(ids):
    ids = ids.tolist()
    return ids[:ids.index(EOS) + 1] if EOS in ids else ids


def check_architectures():
    src = torch.tensor([[2, 9, 10, 3], [2, 11, 3, 0]])
    tgt = torch.tensor([[2, 12, 13], [2, 14, 15]])
    counts = {}
    for name in ['rnn', 'transformer', 'rnn_attention']:
        model = build_model(name, 8000, dropout=0).eval()
        counts[name] = parameter_count(model)
        with torch.no_grad():
            logits = model(src, tgt)
            changed = tgt.clone()
            changed[:, -1] = 19
            torch.testing.assert_close(logits[:, :2], model(src, changed)[:, :2], atol=1e-5, rtol=1e-5)
            padded = torch.cat([src, torch.zeros(2, 2, dtype=torch.long)], 1)
            torch.testing.assert_close(logits, model(padded, tgt), atol=1e-5, rtol=1e-5)
            state = model.encode(src)
            for j in range(3):
                step, state = model.decode_step(tgt[:, :j + 1], state)
                torch.testing.assert_close(logits[:, j], step, atol=1e-5, rtol=1e-5)
            if name == 'rnn_attention':
                _, attention = model(src, tgt, return_attention=True)
                assert (attention[1, :, 3] == 0).all()
                torch.testing.assert_close(attention.sum(-1), torch.ones(2, 3))
            greedy = model.generate(src, max_len=6, beam_size=1)
            torch.testing.assert_close(greedy, model._greedy(src, 6))
            for beam in [1, 3]:
                batch = model.generate(src, max_len=6, beam_size=beam)
                for i in range(len(src)):
                    single = model.generate(src[i:i + 1], max_len=6, beam_size=beam)[0]
                    assert trimmed(batch[i]) == trimmed(single), (name, beam, i)
                    if EOS in batch[i]:
                        end = batch[i].tolist().index(EOS)
                        assert batch[i, end + 1:].eq(PAD).all()
    assert counts == {'rnn': 3074048, 'transformer': 3227200, 'rnn_attention': 3123200}
    print('PASS causal masks, padding invariance, incremental logits, attention, batched decoding:', counts)


def check_transformer_reference():
    """Copy the exact same weights and compare outputs AND parameter gradients."""
    model = build_model('transformer', 32, embedding_dim=16, heads=4,
                        layers=2, feedforward_dim=24, dropout=0).eval()
    reference = nn.Transformer(d_model=16, nhead=4, num_encoder_layers=2,
                               num_decoder_layers=2, dim_feedforward=24, dropout=0,
                               batch_first=True, norm_first=False, activation='relu').eval()
    reference.encoder.enable_nested_tensor = False
    reference.encoder.use_nested_tensor = False
    reference.load_state_dict(model.transformer.state_dict(), strict=True)
    src = torch.tensor([[2, 9, 10, 3], [2, 11, 3, 0]])
    tgt = torch.tensor([[2, 12, 13], [2, 14, 0]])
    x, y = model.embed(src).detach(), model.embed(tgt).detach()
    src_pad, tgt_pad = src.eq(PAD), tgt.eq(PAD)
    causal = model.causal_mask(tgt.shape[1], tgt.device)
    memory = model.transformer.encoder(x, src_key_padding_mask=src_pad)
    actual = model.transformer.decoder(y, memory, tgt_mask=causal,
                                      tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=src_pad)
    expected = reference(x, y, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad,
                         memory_key_padding_mask=src_pad, tgt_mask=causal)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    probe = torch.randn_like(actual)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    for name, parameter in model.transformer.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                   atol=1e-5, rtol=2e-4, msg=lambda msg: name + ': ' + msg)
    attention = MultiHeadAttention(16, 4, 0)
    empty = attention(x, x, x, key_padding_mask=torch.ones_like(src_pad))
    assert torch.isfinite(empty).all()
    empty.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in attention.parameters())
    print('PASS hand-built/reference Transformer forward and backward parity, fully masked keys')


class ToyDecoder(Seq2Seq):
    """A greedy trap with exact known best sequence, plus immediate EOS rows."""
    def encode(self, src):
        return src[:, 0]

    def decode_step(self, tokens, state):
        logits = torch.full((len(tokens), 8), -30.0)
        logits[:, PAD] = logits[:, BOS] = 99
        for i, marker in enumerate(state):
            if tokens.shape[1] == 1:
                probabilities = {EOS: .98, 4: .01, 5: .01} if marker == 5 else {4: .55, 5: .45}
            elif tokens[i, -1] == 4:
                probabilities = {EOS: .40, 6: .30, 7: .30}
            else:
                probabilities = {EOS: .95, 6: .05}
            for token, probability in probabilities.items():
                logits[i, token] = math.log(probability)
        return logits, state

    def reorder_state(self, state, indices):
        return state[indices]


def check_beam_known_answer():
    model = ToyDecoder().eval()
    src = torch.tensor([[4], [5]])
    greedy = model.generate(src, max_len=5)
    beam = model.generate(src, max_len=5, beam_size=2, length_penalty=.6)
    assert trimmed(greedy[0]) == [4, EOS]
    assert trimmed(beam[0]) == [5, EOS]
    assert trimmed(beam[1]) == [EOS]
    assert beam[1, 1:].eq(PAD).all()
    for i in range(len(src)):
        single = model.generate(src[i:i + 1], max_len=5, beam_size=2)[0]
        assert trimmed(single) == trimmed(beam[i])
    print('PASS beam known-answer search, state reordering, EOS and PAD termination')


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(7)
    check_architectures()
    check_transformer_reference()
    check_beam_known_answer()
