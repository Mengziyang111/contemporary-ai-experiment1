"""Parameter-matched GRU and Transformer models for German-to-English translation."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, UNK, BOS, EOS = 0, 1, 2, 3


class Seq2Seq(nn.Module):
    """Generation excludes BOS; tokens following the first EOS are PAD."""

    @torch.no_grad()
    def generate(self, src: torch.Tensor, max_len: int = 80, beam_size: int = 1,
                 length_penalty: float = 0.6) -> torch.Tensor:
        if max_len < 1 or beam_size < 1:
            raise ValueError("max_len and beam_size must be positive")
        if beam_size == 1:
            return self._greedy(src, max_len)
        return self._beam(src, max_len, beam_size, length_penalty)

    def _beam(self, src, max_len, beam_size, length_penalty):
        # Batched beam search, used only when explicitly selected on validation.
        batch, device = src.shape[0], src.device
        expanded = src.repeat_interleave(beam_size, dim=0)
        state = self.encode(expanded)
        tokens = torch.full((batch * beam_size, 1), BOS, device=device, dtype=torch.long)
        scores = torch.full((batch, beam_size), -torch.inf, device=device)
        scores[:, 0] = 0
        finished = torch.zeros((batch, beam_size), device=device, dtype=torch.bool)
        lengths = torch.zeros((batch, beam_size), device=device, dtype=torch.long)
        offset = torch.arange(batch, device=device).unsqueeze(1) * beam_size
        for _ in range(max_len):
            logits, new_state = self.decode_step(tokens, state)
            logits[:, PAD] = -torch.inf
            logits[:, BOS] = -torch.inf
            probs = logits.float().log_softmax(-1).view(batch, beam_size, -1)
            # A completed beam remains in the candidate pool without a new cost.
            probs = probs.masked_fill(finished.unsqueeze(-1), -torch.inf)
            probs[:, :, PAD] = torch.where(finished, torch.zeros_like(scores), probs[:, :, PAD])
            candidates = scores.unsqueeze(-1) + probs
            vocab = candidates.shape[-1]
            scores, flat = candidates.flatten(1).topk(beam_size, dim=-1)
            parent, following = flat // vocab, flat % vocab
            indices = (parent + offset).reshape(-1)
            old_finished = finished.gather(1, parent)
            lengths = lengths.gather(1, parent) + (~old_finished).long()
            finished = old_finished | following.eq(EOS)
            tokens = torch.cat((tokens.index_select(0, indices), following.reshape(-1, 1)), dim=1)
            state = self.reorder_state(new_state, indices)
            if bool(finished.all()):
                break
        normalized = scores / ((5 + lengths.float()) / 6).pow(length_penalty)
        chosen = normalized.argmax(1) + torch.arange(batch, device=device) * beam_size
        return tokens[chosen, 1:]

    def _greedy(self, src, max_len):
        state = self.encode(src)
        tokens = torch.full((src.shape[0], 1), BOS, dtype=torch.long, device=src.device)
        finished = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits, state = self.decode_step(tokens, state)
            logits[:, PAD] = -torch.inf
            logits[:, BOS] = -torch.inf
            following = logits.argmax(-1).masked_fill(finished, PAD)
            tokens = torch.cat((tokens, following[:, None]), dim=1)
            finished |= following.eq(EOS)
            if bool(finished.all()):
                break
        return tokens[:, 1:]


class GRUSeq2Seq(Seq2Seq):
    def __init__(self, vocab_size: int, embedding_dim: int = 192, hidden_dim: int = 256,
                 layers: int = 2, dropout: float = 0.2, attention: bool = False):
        super().__init__()
        self.attention = attention
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(embedding_dim, hidden_dim, num_layers=layers,
                              dropout=dropout if layers > 1 else 0, batch_first=True)
        self.decoder = nn.GRU(embedding_dim, hidden_dim, num_layers=layers,
                              dropout=dropout if layers > 1 else 0, batch_first=True)
        self.projection = nn.Linear(hidden_dim * (2 if attention else 1), embedding_dim)
        self.output = nn.Linear(embedding_dim, vocab_size)
        self.output.weight = self.embedding.weight
        self.hidden_dim = hidden_dim
        self._initialize()

    def _initialize(self):
        nn.init.normal_(self.embedding.weight, std=0.1)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()
        nn.init.zeros_(self.output.bias)

    def encode(self, src):
        mask = src.eq(PAD)
        lengths = (~mask).sum(-1).cpu()
        embedded = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        memory, hidden = self.encoder(packed)
        memory, _ = pad_packed_sequence(memory, batch_first=True, total_length=src.shape[1])
        return memory, hidden, mask

    def attend(self, queries, memory, mask):
        scores = torch.bmm(queries, memory.transpose(1, 2)) / math.sqrt(self.hidden_dim)
        weights = scores.masked_fill(mask[:, None, :], -torch.inf).softmax(-1)
        return torch.bmm(weights, memory), weights

    def project(self, hidden, memory, mask):
        weights = None
        if self.attention:
            context, weights = self.attend(hidden, memory, mask)
            hidden = torch.cat((hidden, context), dim=-1)
        logits = self.output(self.dropout(torch.tanh(self.projection(hidden))))
        return logits, weights

    def forward(self, src, tgt_in, return_attention: bool = False):
        memory, hidden, mask = self.encode(src)
        decoded, _ = self.decoder(self.dropout(self.embedding(tgt_in)), hidden)
        logits, weights = self.project(decoded, memory, mask)
        return (logits, weights) if return_attention else logits

    def decode_step(self, tokens, state):
        memory, hidden, mask = state
        decoded, hidden = self.decoder(self.embedding(tokens[:, -1:]), hidden)
        logits, _ = self.project(decoded, memory, mask)
        return logits[:, -1], (memory, hidden, mask)

    def reorder_state(self, state, indices):
        memory, hidden, mask = state
        return memory[indices], hidden[:, indices], mask[indices]


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_length: int = 1024):
        super().__init__()
        positions = torch.arange(max_length).float().unsqueeze(1)
        angles = positions * torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000) / dim))
        pe = torch.zeros(max_length, dim)
        pe[:, 0::2], pe[:, 1::2] = angles.sin(), angles.cos()
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, values):
        if values.shape[1] > self.pe.shape[1]:
            raise ValueError("Sequence exceeds positional encoding capacity")
        return values + self.pe[:, :values.shape[1]].to(values.dtype)


class MultiHeadAttention(nn.Module):
    """Explicit Q/K/V projection, scaled dot product, head merge and projection.

    Boolean masks use True for positions that cannot be attended to. Parameter
    names match PyTorch's reference module solely to support numerical tests;
    this implementation does not call its attention or Transformer operators.
    """

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        if dim % heads:
            raise ValueError("Embedding dimension must be divisible by heads")
        self.heads, self.head_dim = heads, dim // heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        batch, queries, dim = query.shape
        keys = key.shape[1]
        weights = self.in_proj_weight.chunk(3, dim=0)
        biases = self.in_proj_bias.chunk(3, dim=0)
        projected = [F.linear(x, w, b) for x, w, b in
                     zip((query, key, value), weights, biases)]
        q, k, v = [x.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
                   for x in projected]
        scores = torch.matmul(q / math.sqrt(self.head_dim), k.transpose(-2, -1))
        blocked = torch.zeros((batch, 1, queries, keys), dtype=torch.bool, device=query.device)
        if key_padding_mask is not None:
            blocked = blocked | key_padding_mask[:, None, None, :]
        if attn_mask is not None:
            blocked = blocked | attn_mask[None, None, :, :]
        scores = scores.masked_fill(blocked, -torch.inf)
        # Empty source rows are not present in Multi30k, but make their behavior
        # finite as well: all blocked keys give zero attention, never NaN.
        scores = scores.masked_fill(blocked.all(-1, keepdim=True), 0)
        probabilities = scores.float().softmax(-1).to(q.dtype).masked_fill(blocked, 0)
        attended = torch.matmul(self.attention_dropout(probabilities), v)
        merged = attended.transpose(1, 2).contiguous().reshape(batch, queries, dim)
        return self.out_proj(merged)


class EncoderLayer(nn.Module):
    """Post-normalization encoder: self attention followed by positionwise FFN."""

    def __init__(self, dim, heads, feedforward_dim, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(dim, heads, dropout)
        self.linear1, self.linear2 = nn.Linear(dim, feedforward_dim), nn.Linear(feedforward_dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, src, src_key_padding_mask=None):
        attended = self.self_attn(src, src, src, key_padding_mask=src_key_padding_mask)
        hidden = self.norm1(src + self.dropout1(attended))
        feedforward = self.linear2(self.dropout(F.relu(self.linear1(hidden))))
        return self.norm2(hidden + self.dropout2(feedforward))


class DecoderLayer(nn.Module):
    """Masked self attention, encoder cross attention and positionwise FFN."""

    def __init__(self, dim, heads, feedforward_dim, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(dim, heads, dropout)
        self.multihead_attn = MultiHeadAttention(dim, heads, dropout)
        self.linear1, self.linear2 = nn.Linear(dim, feedforward_dim), nn.Linear(feedforward_dim, dim)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1, self.dropout2, self.dropout3 = [nn.Dropout(dropout) for _ in range(3)]

    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        attended = self.self_attn(tgt, tgt, tgt, key_padding_mask=tgt_key_padding_mask,
                                 attn_mask=tgt_mask)
        hidden = self.norm1(tgt + self.dropout1(attended))
        context = self.multihead_attn(hidden, memory, memory, key_padding_mask=memory_key_padding_mask)
        hidden = self.norm2(hidden + self.dropout2(context))
        feedforward = self.linear2(self.dropout(F.relu(self.linear1(hidden))))
        return self.norm3(hidden + self.dropout3(feedforward))


class Encoder(nn.Module):
    def __init__(self, dim, heads, layers, feedforward_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(dim, heads, feedforward_dim, dropout)
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, src, src_key_padding_mask=None):
        for layer in self.layers:
            src = layer(src, src_key_padding_mask)
        return self.norm(src)


class Decoder(nn.Module):
    def __init__(self, dim, heads, layers, feedforward_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(dim, heads, feedforward_dim, dropout)
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask, tgt_key_padding_mask, memory_key_padding_mask)
        return self.norm(tgt)


class TransformerCore(nn.Module):
    """Hand-built Transformer core; framework modules are only basic layers."""

    def __init__(self, dim, heads, layers, feedforward_dim, dropout):
        super().__init__()
        self.encoder = Encoder(dim, heads, layers, feedforward_dim, dropout)
        self.decoder = Decoder(dim, heads, layers, feedforward_dim, dropout)
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)


class TransformerSeq2Seq(Seq2Seq):
    def __init__(self, vocab_size: int, embedding_dim: int = 192, heads: int = 4,
                 layers: int = 2, feedforward_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.positional = PositionalEncoding(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.transformer = TransformerCore(embedding_dim, heads, layers, feedforward_dim, dropout)
        self.output = nn.Linear(embedding_dim, vocab_size)
        self.output.weight = self.embedding.weight
        self.scale = math.sqrt(embedding_dim)
        nn.init.normal_(self.embedding.weight, std=embedding_dim ** -0.5)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()
        nn.init.zeros_(self.output.bias)

    def embed(self, ids):
        return self.dropout(self.positional(self.embedding(ids) * self.scale))

    @staticmethod
    def causal_mask(length: int, device):
        return torch.ones((length, length), dtype=torch.bool, device=device).triu(1)

    def encode(self, src):
        mask = src.eq(PAD)
        memory = self.transformer.encoder(self.embed(src), src_key_padding_mask=mask)
        return memory, mask

    def decode(self, tgt, memory, mask):
        return self.transformer.decoder(
            self.embed(tgt), memory, tgt_mask=self.causal_mask(tgt.shape[1], tgt.device),
            tgt_key_padding_mask=tgt.eq(PAD), memory_key_padding_mask=mask)

    def forward(self, src, tgt_in):
        memory, mask = self.encode(src)
        return self.output(self.decode(tgt_in, memory, mask))

    def decode_step(self, tokens, state):
        memory, mask = state
        return self.output(self.decode(tokens, memory, mask)[:, -1]), state

    def reorder_state(self, state, indices):
        return state[0][indices], state[1][indices]


def build_model(model_type: str, vocab_size: int, **kwargs: Any) -> Seq2Seq:
    if model_type == "rnn":
        return GRUSeq2Seq(vocab_size, attention=False, **kwargs)
    if model_type == "rnn_attention":
        return GRUSeq2Seq(vocab_size, attention=True, **kwargs)
    if model_type == "transformer":
        return TransformerSeq2Seq(vocab_size, **kwargs)
    raise ValueError(f"Unknown model type: {model_type}")


def parameter_count(model: nn.Module) -> int:
    # Parameters() counts the tied embedding/output tensor only once.
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
