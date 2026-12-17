"""
Interpolated Witten-Bell character n-gram.

    P_k(x | c) = (C(c, x) + T(c) * P_{k-1}(x | c')) / (C(c) + T(c))

C(c, x): how often x followed context c.  C(c): total.  T(c): number of distinct x seen after c.
c' is c without its oldest symbol. If c was never seen, P_k = P_{k-1}. P_0 is interpolated with the
uniform distribution, so every symbol always has p > 0. No hyperparameters.

Symbols are ids 0..sigma-1 (EOS is one of them). A context may also contain the padding symbol
BOS = sigma, which marks the start of a document and is never predicted.
"""
from __future__ import annotations

import math

import numpy as np


def context_ids(ids: np.ndarray, k: int, B: int, bos: int) -> np.ndarray:
    """Integer code of the k symbols before each position (oldest symbol most significant)."""
    n = len(ids)
    padded = np.concatenate([np.full(k, bos, dtype=np.int64), ids])
    ctx = np.zeros(n, dtype=np.int64)
    for i in range(k):
        ctx = ctx * B + padded[i:i + n]
    return ctx


class _Table:
    """Sparse counts for one context length: for each context, which symbols followed and how often."""

    def __init__(self, ctx: np.ndarray, nxt: np.ndarray, sigma: int):
        pair = ctx * sigma + nxt
        up, cnt = np.unique(pair, return_counts=True)
        c = up // sigma
        self.nxt = (up % sigma).astype(np.int64)
        self.cnt = cnt.astype(np.int64)
        self.ctx_ids, self.start = np.unique(c, return_index=True)
        self.end = np.append(self.start[1:], len(c))
        self.C = np.add.reduceat(self.cnt, self.start)
        self.T = self.end - self.start

    def lookup(self, c: int):
        i = int(np.searchsorted(self.ctx_ids, c))
        if i < len(self.ctx_ids) and self.ctx_ids[i] == c:
            s, e = self.start[i], self.end[i]
            return self.nxt[s:e], self.cnt[s:e], int(self.C[i]), int(self.T[i])
        return None


class NGramLM:
    def __init__(self, order: int, sigma: int):
        if not 0 <= order <= 5:
            raise ValueError("order must be in 0..5")
        self.order, self.sigma = order, sigma
        self.B = sigma + 1                 # context alphabet: symbols plus BOS
        self.bos = sigma
        self.tables: list[_Table] = []


    def fit(self, docs: list[np.ndarray]) -> "NGramLM":
        nxt = np.concatenate(docs)
        self.tables = []
        for k in range(self.order + 1):
            ctx = np.concatenate([context_ids(d, k, self.B, self.bos) for d in docs])
            self.tables.append(_Table(ctx, nxt, self.sigma))
        
        self.n_train = len(nxt)
        return self


    def dist(self, hist: tuple[int, ...]) -> np.ndarray:
        """Probability vector over the next symbol. hist: the last `order` symbols, oldest first."""
        sigma, B = self.sigma, self.B
        p = np.full(sigma, 1.0 / sigma)
        
        for k in range(self.order + 1):
            c = 0
            for s in hist[len(hist) - k:]:
                c = c * B + s
        
            row = self.tables[k].lookup(c)
        
            if row is None:
                continue                   # unseen context: keep the lower-order estimate
        
            nxt, cnt, C, T = row
            v = np.zeros(sigma)
            v[nxt] = cnt
            p = (v + T * p) / (C + T)
        
        return p / p.sum()


    def decode_ctx(self, c: int) -> tuple[int, ...]:
        out = []
        
        for _ in range(self.order):
            out.append(c % self.B)
            c //= self.B
        
        return tuple(reversed(out))



def observed_contexts(model: NGramLM, docs: list[np.ndarray]):
    """
    Distinct full-order contexts in `docs`, each with the symbols that followed it.
    Returns a list of (hist, next_ids, counts, weight), sorted by weight (descending).
    """
    sigma = model.sigma
    ctx = np.concatenate([context_ids(d, model.order, model.B, model.bos) for d in docs])
    nxt = np.concatenate(docs)

    up, cnt = np.unique(ctx * sigma + nxt, return_counts=True)
    c, x = up // sigma, up % sigma
    uc, start = np.unique(c, return_index=True)

    end = np.append(start[1:], len(c))
    out = []

    for ci, s, e in zip(uc, start, end):
        out.append((model.decode_ctx(int(ci)), x[s:e], cnt[s:e], int(cnt[s:e].sum())))

    out.sort(key=lambda t: -t[3])
    return out


def cross_entropy_bits(model: NGramLM, docs: list[np.ndarray]) -> float:
    """Average -log2 p(next symbol) over all positions of `docs` (bits per symbol)."""
    total, n = 0.0, 0

    for hist, x, cnt, w in observed_contexts(model, docs):
        p = model.dist(hist)
        total += float(np.dot(cnt, -np.log2(p[x])))
        n += w

    return total / n