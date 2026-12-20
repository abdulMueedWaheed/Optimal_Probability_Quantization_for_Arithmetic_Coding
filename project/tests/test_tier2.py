import csv
import json
import random
import sys

import numpy as np
import pytest

from quantizers import naive_quantizer
from run.run_tier2 import distributions, followers, main, tokens, unigrams


def test_chunk_boundary_pairs_and_last_symbol():
    ids = np.array([0, 1, 0, 2, 1, 2, 0], dtype=np.uint16)
    assert unigrams(ids, 3, chunk=2).tolist() == [3, 2, 2]
    assert followers(ids, [1, 0], 3, chunk=2).tolist() == [[1, 0, 1], [0, 1, 1]]


def test_training_selection_and_interpolation():
    train = np.array([2, 1, 2, 0, 2, 1, 0, 2], dtype=np.uint16)
    test = np.array([1, 1, 1, 0, 2], dtype=np.uint16)
    base, ctx = distributions(train, test, 4, eos=2, top=1)
    assert ctx[:3] == (1, 0, 2)
    np.testing.assert_allclose(base[3], (np.array([2, 2, 4, 0]) + .75) / 11)
    np.testing.assert_allclose(ctx[3], (np.array([0, 0, 2, 0]) + base[3]) / 3)
    assert ctx[4].tolist() == [0, 0, 1, 0]


def test_bad_stream(tmp_path):
    path = tmp_path / "tokens.bin"
    for data in (b"", b"x", b"\xff\xff"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            tokens(path, 4)


def test_run(tmp_path, monkeypatch):
    tok = tmp_path / "tokenizer.json"
    tok.write_text(json.dumps(dict(vocab_size=4, special_tokens={"<|endoftext|>": 3})))
    train, test = tmp_path / "train.bin", tmp_path / "test.bin"
    np.array([0, 1, 2, 0, 3], dtype=np.uint16).tofile(train)
    np.array([0, 0, 1, 3, 0, 3], dtype=np.uint16).tofile(test)
    monkeypatch.setattr(sys, "argv", ["run/run_tier2", "--tokenizer", str(tok), "--train", str(train),
                                      "--test", str(test), "--out-dir", str(tmp_path), "--kmax", "4"])
    assert main() == 0
    with (tmp_path / "tier2.summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24
    for r in rows:
        assert float(r["coverage"]) == pytest.approx(1 if r["order"] == "0" else 4/6)
        assert float(r["overhead_bits"]) >= 0
        if r["M"] == "4":
            assert float(r["test_cross_entropy"]) + float(r["realized_excess_bits"]) == pytest.approx(2)


def test_naive_repair_matches_repeated_scan():
    rng = random.Random(3)
    for _ in range(300):
        M = 1 << rng.randint(3, 8)
        counts = [rng.randint(0, 4) ** 4 for _ in range(rng.randint(2, M))]
        counts[0] += 1
        p = [c / sum(counts) for c in counts]
        f = [max(1, int(x * M + .5)) for x in p]
        while sum(f) != M:
            f[f.index(max(f))] += 1 if sum(f) < M else -1
        assert naive_quantizer(p, M) == f
