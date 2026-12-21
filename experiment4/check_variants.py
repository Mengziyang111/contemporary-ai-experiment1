"""Offline CPU checks for direction ordering, padding, causal masking and Pre-LN."""
import torch
from torch import nn
from train_variants import variant_training
import train
from models import parameter_count, build_model
from variants import build_variant


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    src = torch.tensor([[2, 7, 3, 0, 0], [2, 5, 8, 6, 3]])
    tgt = torch.tensor([[2, 9, 11], [2, 9, 12]])
    with variant_training():
        assert 'variants.py' in train.run_provenance({'metadata': {}, 'vocab_size': 8000})['source_sha256']
        for name in ('bigru_attention', 'pre_ln'):
            model = train.build_model(name, 8000, dropout=0).eval()
            print(name, parameter_count(model))
            with torch.no_grad():
                logits = model(src, tgt)
                for i, length in enumerate([3, 5]):
                    single = model(src[i:i+1, :length], tgt[i:i+1])
                    torch.testing.assert_close(single[0], logits[i], atol=1e-5, rtol=1e-5)
                changed = tgt.clone()
                changed[:, -1] = 14
                torch.testing.assert_close(logits[:, :-1], model(src, changed)[:, :-1])
                state = model.encode(src)
                for j in range(3):
                    step, state = model.decode_step(tgt[:, :j+1], state)
                    torch.testing.assert_close(step, logits[:, j], atol=1e-5, rtol=1e-5)
                if name == 'bigru_attention':
                    mem, h, mask = model.encode(src)
                    assert h.shape == (2, 2, 256)
                    for i, length in enumerate([3, 5]):
                        _, single_h = model.encoder(model.embedding(src[i:i+1, :length]))
                        torch.testing.assert_close(h[:, i], single_h.reshape(2, 256))
                        torch.testing.assert_close(h[-1,i,:128], mem[i,length-1,:128])
                        torch.testing.assert_close(h[-1,i,128:], mem[i,0,128:])
                    _, a = model(src, tgt, return_attention=True)
                    assert a[0,:,3:].eq(0).all()
    assert train.build_model is build_model
    torch.manual_seed(42)
    pre = build_variant('pre_ln', 8000, dropout=0).eval()
    torch.manual_seed(42)
    base = build_model('transformer', 8000, dropout=0).eval()
    torch.testing.assert_close(pre.state_dict(), base.state_dict(), rtol=0, atol=0)
    ref = nn.Transformer(d_model=192, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
                         dim_feedforward=512, dropout=0, batch_first=True, norm_first=True).eval()
    ref.load_state_dict(pre.transformer.state_dict())
    x, y = pre.embed(src).detach(), pre.embed(tgt).detach()
    mask = src.eq(0)
    target_mask = pre.causal_mask(tgt.shape[1], tgt.device)
    expected = ref(x, y, tgt_mask=target_mask, src_key_padding_mask=mask, memory_key_padding_mask=mask)
    actual = pre.decode(tgt, *pre.encode(src))
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=2e-5)
    probe = torch.randn_like(actual)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    for name, p in pre.transformer.named_parameters():
        torch.testing.assert_close(p.grad, dict(ref.named_parameters())[name].grad, atol=3e-5, rtol=2e-4)
    print('PASS bidirectional terminal states, padding, causal and incremental decoding, identical initial weights, Pre-LN forward/gradient parity')


if __name__ == '__main__':
    main()
