import math
from collections import Counter, defaultdict

import numpy as np
import pytest

from ngram import NGramLM, cross_entropy_bits, observed_contexts
from run_tier1 import excess_bits
from runner_core import overhead_bits
from quantizers import threshold_quantizer
from urdu_text import (DELIM, build_alphabet, encode, encode_all, read_documents, split_contiguous)

DOCS = ["یہ ایک جملہ ہے۔\nدوسری سطر", "ایک اور دستاویز، چھوٹی سی", "جملہ جملہ جملہ ہے", "آخری دستاویز یہاں ہے۔"] * 3


# ------------------------------------------------------------------ data layer

def test_read_documents_splits_on_marker_and_strips(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text(f"  alpha\nbeta \n\n{DELIM}\n\n{DELIM}gamma{DELIM}\n", encoding="utf-8")
    assert read_documents(f) == ["alpha\nbeta", "gamma"]


def test_read_documents_applies_nfc(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("e\u0301", encoding="utf-8")                      # e + combining acute
    assert read_documents(f) == ["\u00e9"]


def test_split_contiguous_is_a_partition_at_document_boundaries():
    docs = ["x" * 10] * 100
    a, b = split_contiguous(docs, 0.9)
    assert a + b == docs and len(a) == 90 and len(b) == 10
    assert split_contiguous(docs, 0.0)[0] == docs[:1]              # never returns an empty counting set


def test_split_contiguous_keeps_both_parts_non_empty_when_the_last_document_is_huge():
    docs = ["x" * 10] * 5 + ["y" * 1000]
    a, b = split_contiguous(docs, 0.9)
    assert a + b == docs and a and b
    assert split_contiguous(["only one"], 0.9) == (["only one"], [])


def test_alphabet_rare_characters_become_unk_and_eos_is_appended():
    a = build_alphabet(["aaaa bbbb", "aaaa z"], min_count=3)
    assert "z" not in a.symbols and "a" in a.symbols and "b" in a.symbols
    ids = encode("az", a)
    assert ids[0] == a.symbols.index("a") and ids[1] == a.unk_id and ids[2] == a.eos_id
    assert a.symbols[-2:] == ["<unk>", "<eos>"] and a.sigma == len(a.symbols)


# ------------------------------------------------------------------ model vs an independent slow implementation

def ref_dist(docs_ids, order, sigma, hist):
    counts = [defaultdict(Counter) for _ in range(order + 1)]
    for ids in docs_ids:
        for k in range(order + 1):
            padded = [sigma] * k + list(ids)
            for j in range(len(ids)):
                counts[k][tuple(padded[j:j + k])][int(ids[j])] += 1
    p = [1.0 / sigma] * sigma
    for k in range(order + 1):
        row = counts[k].get(tuple(hist[len(hist) - k:]) if k else ())
        if not row:
            continue
        C, T = sum(row.values()), len(row)
        p = [(row.get(x, 0) + T * p[x]) / (C + T) for x in range(sigma)]
    s = sum(p)
    return [x / s for x in p]


@pytest.fixture(scope="module")
def encoded():
    a = build_alphabet(DOCS, min_count=1)
    return a, encode_all(DOCS, a)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_model_matches_reference_on_seen_and_unseen_contexts(encoded, order):
    a, ids = encoded
    m = NGramLM(order, a.sigma).fit(ids)
    rng = np.random.default_rng(0)
    hists = [h for h, *_ in observed_contexts(m, ids)]
    hists += [tuple(int(x) for x in rng.integers(0, a.sigma + 1, order)) for _ in range(20)]   # mostly unseen
    for h in hists:
        got, want = m.dist(h), ref_dist(ids, order, a.sigma, h)
        assert np.allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_distributions_are_strictly_positive_and_sum_to_one(encoded, order):
    a, ids = encoded
    m = NGramLM(order, a.sigma).fit(ids)
    for h, *_ in observed_contexts(m, ids)[:30]:
        p = m.dist(h)
        assert (p > 0).all() and abs(p.sum() - 1) < 1e-12


def test_observed_contexts_weights_cover_every_position(encoded):
    a, ids = encoded
    m = NGramLM(2, a.sigma).fit(ids)
    ctxs = observed_contexts(m, ids)
    assert sum(w for *_, w in ctxs) == sum(len(d) for d in ids)
    assert all(ctxs[i][3] >= ctxs[i + 1][3] for i in range(len(ctxs) - 1))      # sorted by weight


def test_cross_entropy_matches_a_direct_computation(encoded):
    a, ids = encoded
    m = NGramLM(2, a.sigma).fit(ids)
    total, n = 0.0, 0
    for d in ids:
        padded = [a.sigma] * 2 + [int(x) for x in d]
        for j, x in enumerate(d):
            total -= math.log2(ref_dist(ids, 2, a.sigma, tuple(padded[j:j + 2]))[int(x)])
            n += 1
    assert cross_entropy_bits(m, ids) == pytest.approx(total / n, abs=1e-9)


def test_higher_order_fits_training_data_better(encoded):
    a, ids = encoded
    ce = [cross_entropy_bits(NGramLM(k, a.sigma).fit(ids), ids) for k in (0, 1, 2)]
    assert ce[0] > ce[1] > ce[2]


# ------------------------------------------------------------------ realized excess vs expected overhead

def test_realized_excess_converges_to_expected_overhead():
    p = [0.5, 0.3, 0.15, 0.05]
    M = 16
    f = threshold_quantizer(p, M)
    n = 10_000_000
    cnt = np.array([round(pi * n) for pi in p])
    realized = excess_bits(p, f, M, np.arange(4), cnt) / cnt.sum()
    assert realized == pytest.approx(overhead_bits(p, f, M), rel=1e-4)