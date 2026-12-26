"""Inference-only KV caching for the hand-written Post-LN Transformer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models import PAD, Seq2Seq, TransformerSeq2Seq


KV = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class CacheState:
    # The static source tensors are indexed by sentence rather than beam.
    cross_kv: tuple[KV, ...]
    source_mask: torch.Tensor
    source_all_blocked: torch.Tensor
    self_kv: tuple[KV, ...]
    target_mask: torch.Tensor


def project(attention, values, part):
    weight = attention.in_proj_weight.chunk(3, dim=0)[part]
    bias = attention.in_proj_bias.chunk(3, dim=0)[part]
    projected = F.linear(values, weight, bias)
    return projected.reshape(values.shape[0], -1, attention.heads, attention.head_dim).transpose(1, 2)


def attend(attention, q, k, v, blocked, all_blocked):
    """Same scaled scores, masks and FP32 softmax as models.MultiHeadAttention."""
    scores = torch.matmul(q / math.sqrt(attention.head_dim), k.transpose(-2, -1))
    scores = scores.masked_fill(blocked, -torch.inf)
    scores = scores.masked_fill(all_blocked, 0)
    probabilities = scores.float().softmax(-1).to(q.dtype).masked_fill(blocked, 0)
    attended = torch.matmul(attention.attention_dropout(probabilities), v)
    merged = attended.transpose(1, 2).contiguous().flatten(2)
    return attention.out_proj(merged)


class _CacheSearch(Seq2Seq):
    """Per-generation adapter for Seq2Seq's unchanged greedy and beam loops.

    Seq2Seq._beam expands source rows in consecutive groups of beam_size, and
    its parent selection never mixes groups. The static cache can therefore
    retain one source per group throughout the search.
    """

    def __init__(self, model: TransformerSeq2Seq, beam_size: int):
        super().__init__()
        self.model = model
        self.beam_size = beam_size

    def encode(self, src):
        # In beam search, every row within a group has identical source tokens.
        memory, source_padding = self.model.encode(src[:: self.beam_size])
        layers = self.model.transformer.decoder.layers
        cross_kv = tuple(
            (project(layer.multihead_attn, memory, 1), project(layer.multihead_attn, memory, 2))
            for layer in layers
        )
        source_mask = source_padding[:, None, None, :]
        target_mask = src.new_empty((src.shape[0], 0), dtype=torch.bool)
        return CacheState(cross_kv, source_mask, source_mask.all(-1, keepdim=True), (), target_mask)

    def decode_step(self, tokens, state):
        position = state.target_mask.shape[1]
        if tokens.shape[1] != position + 1:
            raise ValueError("Each cache step requires exactly one appended token")
        model = self.model
        if position >= model.positional.pe.shape[1]:
            raise ValueError("Sequence exceeds positional encoding capacity")
        ids = tokens[:, -1:]
        hidden = model.embedding(ids) * model.scale
        hidden = model.dropout(hidden + model.positional.pe[:, position : position + 1].to(hidden.dtype))
        target_mask = torch.cat((state.target_mask, ids.eq(PAD)), dim=1)
        blocked = target_mask[:, None, None, :]
        all_blocked = blocked.all(-1, keepdim=True)
        self_kv = []

        for i, layer in enumerate(model.transformer.decoder.layers):
            attention = layer.self_attn
            q = project(attention, hidden, 0)
            k = project(attention, hidden, 1)
            v = project(attention, hidden, 2)
            if position:
                old_k, old_v = state.self_kv[i]
                k = torch.cat((old_k, k), dim=2)
                v = torch.cat((old_v, v), dim=2)
            self_kv.append((k, v))
            attended = attend(attention, q, k, v, blocked, all_blocked)
            hidden = layer.norm1(hidden + layer.dropout1(attended))

            # Group consecutive beam queries as multiple query positions of
            # one source. No cross K/V copies, parent gathers or repeated
            # encoder projections are needed.
            attention = layer.multihead_attn
            q = project(attention, hidden, 0)
            sentence_count = state.source_mask.shape[0]
            q = q.reshape(sentence_count, self.beam_size, attention.heads, attention.head_dim).transpose(
                1, 2
            )
            k, v = state.cross_kv[i]
            context = attend(attention, q, k, v, state.source_mask, state.source_all_blocked)
            context = context.reshape_as(hidden)
            hidden = layer.norm2(hidden + layer.dropout2(context))
            feedforward = layer.linear2(layer.dropout(F.relu(layer.linear1(hidden))))
            hidden = layer.norm3(hidden + layer.dropout3(feedforward))

        logits = model.output(model.transformer.decoder.norm(hidden)[:, -1])
        return logits, CacheState(
            state.cross_kv, state.source_mask, state.source_all_blocked, tuple(self_kv), target_mask
        )

    def reorder_state(self, state, indices):
        # index_select materializes independent rows for duplicated parents.
        # The shared source cache is unchanged because parents stay in-group.
        self_kv = tuple(
            (k.index_select(0, indices), v.index_select(0, indices)) for k, v in state.self_kv
        )
        return CacheState(
            state.cross_kv,
            state.source_mask,
            state.source_all_blocked,
            self_kv,
            state.target_mask.index_select(0, indices),
        )


class CachedTransformer(nn.Module):
    """Wrap a frozen TransformerSeq2Seq without changing its weights.

    Use the same generate(src, max_len, beam_size, length_penalty) arguments
    as the original model. Call eval() before inference; training is not
    supported. Each call owns its dynamic cache and leaves the model intact.
    """

    def __init__(self, model: TransformerSeq2Seq):
        super().__init__()
        if type(model) is not TransformerSeq2Seq:
            raise TypeError('Use only the original Post-LN Transformer with this cache')
        self.model = model

    @torch.no_grad()
    def generate(self, src, max_len=80, beam_size=1, length_penalty=0.6):
        if self.model.training:
            raise ValueError("KV caching requires an evaluation-mode Transformer")
        return _CacheSearch(self.model, beam_size).generate(
            src, max_len=max_len, beam_size=beam_size, length_penalty=length_penalty
        )
