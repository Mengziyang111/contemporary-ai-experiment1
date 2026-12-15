"""Parameter-matched GRU and Transformer models for German-to-English translation."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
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


class TransformerSeq2Seq(Seq2Seq):
    def __init__(self, vocab_size: int, embedding_dim: int = 192, heads: int = 4,
                 layers: int = 2, feedforward_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.positional = PositionalEncoding(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.Transformer(
            d_model=embedding_dim, nhead=heads, num_encoder_layers=layers,
            num_decoder_layers=layers, dim_feedforward=feedforward_dim, dropout=dropout,
            batch_first=True, norm_first=False, activation="relu")
        self.transformer.encoder.enable_nested_tensor = False
        self.transformer.encoder.use_nested_tensor = False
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
