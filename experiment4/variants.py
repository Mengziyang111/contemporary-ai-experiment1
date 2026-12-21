"""Matched ablations for the original GRU with attention and Post-LN Transformer."""
import torch
from torch import nn
from torch.nn import functional as F
from models import GRUSeq2Seq, TransformerSeq2Seq, EncoderLayer, DecoderLayer


class BiAttention(GRUSeq2Seq):
    """Concatenate both directions separately for each decoder layer."""
    def __init__(self, vocab_size, dropout=.2):
        super().__init__(vocab_size, attention=True, dropout=dropout)
        self.encoder = nn.GRU(192, 128, num_layers=2, bidirectional=True,
                              dropout=dropout, batch_first=True)

    def encode(self, src):
        memory, hidden, mask = super().encode(src)
        # PyTorch ordering: layer 0 forward/backward, layer 1 forward/backward.
        states = hidden.reshape(2, 2, src.size(0), 128)
        return memory, torch.cat([states[:, 0], states[:, 1]], dim=-1), mask


class PreEncoder(EncoderLayer):
    def forward(self, src, src_key_padding_mask=None):
        x = self.norm1(src)
        hidden = src + self.dropout1(self.self_attn(x, x, x, key_padding_mask=src_key_padding_mask))
        ff = self.linear2(self.dropout(F.relu(self.linear1(self.norm2(hidden)))))
        return hidden + self.dropout2(ff)


class PreDecoder(DecoderLayer):
    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        x = self.norm1(tgt)
        attended = self.self_attn(x, x, x, key_padding_mask=tgt_key_padding_mask, attn_mask=tgt_mask)
        hidden = tgt + self.dropout1(attended)
        context = self.multihead_attn(self.norm2(hidden), memory, memory,
                                     key_padding_mask=memory_key_padding_mask)
        hidden = hidden + self.dropout2(context)
        ff = self.linear2(self.dropout(F.relu(self.linear1(self.norm3(hidden)))))
        return hidden + self.dropout3(ff)


class PreTransformer(TransformerSeq2Seq):
    def __init__(self, vocab_size, dropout=.2):
        super().__init__(vocab_size, dropout=dropout)
        # Preserve the baseline initial tensors, final norms and random state.
        with torch.random.fork_rng(devices=[]):
            for stack, block in [(self.transformer.encoder, PreEncoder),
                                 (self.transformer.decoder, PreDecoder)]:
                for index, layer in enumerate(stack.layers):
                    new = block(192, 4, 512, dropout)
                    new.load_state_dict(layer.state_dict())
                    stack.layers[index] = new


CONTROLS = {'bigru_attention': 'rnn_attention', 'pre_ln': 'transformer'}


def build_variant(kind, vocab_size, dropout=.2):
    return {'bigru_attention': BiAttention, 'pre_ln': PreTransformer}[kind](vocab_size, dropout)

