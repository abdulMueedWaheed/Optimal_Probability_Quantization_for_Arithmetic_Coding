import math
import random

import numpy as np
import pytest

from arithmetic import decode, encode
from roundtrip import run, vocabulary
from runner_core import QUANTIZERS


def test_known_binary_stream():
    # Equal halves write the symbols themselves, then the termination bits 01.
    assert encode([1, 0, 1, 0, 1, 1], [1, 1]) == (b"\xad", 8)
    assert list(decode(b"\xad", [1, 1], 6)) == [1, 0, 1, 0, 1, 1]


@pytest.mark.parametrize("f,ids", [
    ([1], []), ([1], [0]*100), ([1, 2, 1], [1]*5000 + [0, 2]),
    ([1, (1 << 24) - 1], [1]*10000 + [0, 0]), ([1]*50000, [49999, 0, 256, 128]),
])
def test_extremes(f, ids):
    data, used = encode(ids, f)
    assert list(decode(data, f, len(ids))) == ids
    assert 0 <= 8 * len(data) - used <= 7


def test_random_tables():
    rng = random.Random(23)
    for _ in range(80):
        f = [rng.randint(1, 5000) for _ in range(rng.randint(2, 50))]
        ids = rng.choices(range(len(f)), weights=f, k=500)
        data, used = encode(ids, f)
        assert list(decode(data, f, len(ids))) == ids
        assert abs(used - sum(math.log2(sum(f)/f[i]) for i in ids)) < 2.01


@pytest.mark.parametrize("f", [[], [1, 0], [-1, 2], [1 << 46, 1]])
def test_bad_table(f):
    with pytest.raises(ValueError):
        encode([], f)


@pytest.mark.parametrize("name", QUANTIZERS)
def test_urdu_bpe_bytes(name, tmp_path):
    model = {"special_tokens": {"<|endoftext|>": 256}, "vocab_size": 259,
             "merges": [[216, 167], [257, 32]]}
    vocab = vocabulary(model)
    ids = np.array([258, 256, 13, 10, 0, 257], dtype=np.uint16)
    original = "ا <|endoftext|>\r\n\x00ا".encode()
    payload = tmp_path / "test.ac"
    result = run(original, ids, np.ones(len(vocab)), vocab, 10, name, payload)
    assert result["verified"] and result["payload_bytes"] == payload.stat().st_size
    with pytest.raises(AssertionError, match="bytes"):
        run(original[:-1], ids, np.ones(len(vocab)), vocab, 10, name)
