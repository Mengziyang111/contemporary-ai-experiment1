"""Grouped multimodal kernel ridge regression with explicit missing-input semantics.

All centering uses training rows. The held-out matrix is strictly rectangular.
The scores are ridge outputs with a prior correction, not calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.linalg import solve


def unit(x):
    x = np.asarray(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def make_views(main, full, sig=None):
    views = dict(
        roberta=main['clean_cls'],
        clip=main['clip_text'],
        crop=unit(main['center'] + main['mirror']),
        full=unit(full['full_view'] + full['full_flip']),
    )
    if sig is not None:
        views.update(sig_text=sig['sig_text'], sig_image=sig['sig_image'], patches=sig['sig_patches'])
    return views


def train_similarity(x, tr, va):
    """Train and evaluation cosine similarities against training rows only."""
    xtr = np.asarray(x[tr], dtype=np.float64)
    mean = xtr.mean(axis=0)
    train = unit(xtr - mean)
    query = unit(np.asarray(x[va], dtype=np.float64) - mean)
    return np.vstack((train @ train.T, query @ train.T))


def aggregate(views, tr, va, names):
    if not names:
        raise ValueError('No features requested')
    value = None
    for name in names:
        entry = train_similarity(views[name], tr, va)
        if value is None:
            value = entry
        else:
            value += entry
    return value / len(names)


@dataclass(frozen=True)
class Settings:
    image_weight: float = 0.6
    gamma: float = 2.0
    ridge: float = 0.2
    beta: float = 0.2
    kind: str = 'product'

    def __post_init__(self):
        if self.kind not in ('product', 'additive', 'linear'):
            raise ValueError(self.kind)
        if not (0 < self.image_weight < 1 and self.gamma > 0 and self.ridge > 0):
            raise ValueError('Invalid kernel hyperparameters')


def kernel(cfg, text=None, image=None):
    """One absent modality: give the other all similarity weight, without refitting."""
    if text is None and image is None:
        raise ValueError('A text or an image is required')
    if text is not None and image is not None and text.shape != image.shape:
        raise ValueError('Both modalities must refer to the same rows')
    wt, wv = 1.0 - cfg.image_weight, cfg.image_weight

    def radial(x):
        return np.exp(cfg.gamma * (x - 1.0))

    if text is None:
        sim = image
    elif image is None:
        sim = text
    elif cfg.kind == 'additive':
        return wt * radial(text) + wv * radial(image)
    else:
        sim = wt * text + wv * image
    return sim if cfg.kind == 'linear' else radial(sim)


@dataclass(frozen=True)
class Fitted:
    cfg: Settings
    prior: np.ndarray
    dual: np.ndarray

    def raw(self, text=None, image=None):
        return self.prior + kernel(self.cfg, text, image) @ self.dual

    def scores(self, text=None, image=None):
        return self.raw(text, image) / self.prior**self.cfg.beta

    def predict(self, text=None, image=None):
        return self.scores(text, image).argmax(axis=1)


def fit(cfg, labels, text=None, image=None):
    """Ridge solution for prior-centred one-hot responses; keep all training points."""
    targets = np.eye(3)[labels]
    n = len(targets)
    prior = targets.mean(axis=0)
    if np.any(prior <= 0):
        raise ValueError('Training set lacks a class')
    gram = kernel(cfg, text, image)
    if gram.shape != (n, n):
        raise ValueError('Fit requires a square, training-only Gram matrix')
    # Copy because linear unimodal controls may return the input unchanged.
    gram = gram.copy(order='F')
    gram.ravel(order='F')[:: n + 1] += cfg.ridge
    dual = solve(gram, targets - prior, assume_a='pos', overwrite_a=True)
    return Fitted(cfg, prior, dual)


def partition(views: Mapping, tr, va, text_views, image_views):
    if len(np.intersect1d(tr, va)) or len(set(tr)) != len(tr) or len(set(va)) != len(va):
        raise ValueError('Duplicate or overlapping rows')
    t = aggregate(views, tr, va, text_views)
    v = aggregate(views, tr, va, image_views)
    n = len(tr)
    return (t[:n], v[:n]), (t[n:], v[n:])
