"""Functional checks for the validation-only attention and ensemble experiments."""
import torch

from validation_probes import (UniProbe, BiProbe, average_probabilities, intervene,
                               GreedyEnsemble, build_model)


def main():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    x = torch.tensor([[2, 8, 9, 3, 0], [2, 5, 6, 7, 3]])
    mask = x.eq(0)
    weights = torch.rand(2, 3, 5).masked_fill(mask[:, None], 0)
    weights /= weights.sum(-1, keepdim=True)
    for mode in ('learned', 'shift', 'uniform'):
        result = intervene(weights, mask, mode)
        torch.testing.assert_close(result.sum(-1), torch.ones(2, 3))
        assert result[0, :, 4].eq(0).all()
        for i, length in enumerate((4, 5)):
            original = weights[i, :, :length]
            expected = {'learned': original, 'shift': original.roll(length // 2, dims=-1),
                        'uniform': torch.full_like(original, 1 / length)}[mode]
            torch.testing.assert_close(result[i, :, :length], expected)
        for cls in (UniProbe, BiProbe):
            net = cls(16, 0).eval()
            net.mode = mode
            first = net(x[:1, :4], x[:1, :3])
            together = net(x, x[:, :3])
            torch.testing.assert_close(first, together[:1], rtol=1e-5, atol=1e-6)
    # The average probability chooses token 3. Averaging logits would choose 1.
    raw = [torch.tensor([[20., v, 20., 0.]]) for v in (9., -2., -2.)]
    avg = average_probabilities(raw)
    assert avg.argmax(-1).item() == 3 and avg[0, [0, 2]].eq(0).all()
    expected = torch.stack([r[:, [1, 3]].softmax(-1) for r in raw]).mean(0)
    torch.testing.assert_close(avg[:, [1, 3]], expected)
    net = build_model('transformer', 16, dropout=0).eval()
    pair = GreedyEnsemble([net, net]).eval()
    assert torch.equal(net.generate(x, max_len=6), pair.generate(x, max_len=6))
    print('PASS attention mask, shift on odd/even lengths, uniform weights, padding invariance,'
          ' probability averaging, special-token masks and identical-ensemble parity')


if __name__ == '__main__':
    main()
