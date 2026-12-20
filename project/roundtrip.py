"""Check an entire Urdu BPE file against its original bytes, or run a tiny byte demo."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from arithmetic import decode, encode
from run.run_tier2 import smooth, tokens, unigrams
from runner_core import QUANTIZERS, overhead_bits


def vocabulary(model):
    # The sibling Urdu tokenizer reserves 0..255 for bytes and 256 for EOS.
    if model["special_tokens"] != {"<|endoftext|>": 256}:
        raise ValueError("expected the Urdu byte BPE format")
    vocab = [bytes([i]) for i in range(256)] + [b"<|endoftext|>"]
    for left, right in model["merges"]:
        if not (0 <= left < len(vocab) and 0 <= right < len(vocab)):
            raise ValueError("invalid BPE merge")
        vocab.append(vocab[left] + vocab[right])
    if len(vocab) != model["vocab_size"]:
        raise ValueError("vocabulary size mismatch")
    return vocab


def run(original, ids, counts, vocab, bits, quantizer, payload=None):
    sigma = len(vocab)
    if not 0 < bits <= 46 or 1 << bits < sigma:
        raise ValueError("precision must support the alphabet and be at most 46 bits")
    p = smooth(counts, np.full(sigma, 1 / sigma)).tolist()
    M = 1 << bits
    f = QUANTIZERS[quantizer](p, M)
    packed, used = encode(ids, f)
    if payload is not None:
        with payload.open("xb") as fh:
            fh.write(packed)
        packed = payload.read_bytes()
    # The decoder receives no source text or source IDs.
    recovered = np.fromiter(decode(packed, f, len(ids)), dtype=np.uint16)
    if not np.array_equal(recovered, ids):
        raise AssertionError("decoded symbols differ")
    rebuilt = b"".join(vocab[int(i)] for i in recovered)
    if rebuilt != original:
        raise AssertionError("decoded bytes differ from the original file")
    observed = unigrams(ids, sigma)
    ideal = math.fsum(int(n) * math.log2(M / fi) for n, fi in zip(observed, f))
    return dict(verified=True, quantizer=quantizer, precision=bits, vocabulary=sigma,
                symbols=len(ids), original_bytes=len(original), payload_bytes=len(packed),
                payload_bits=used, padding_bits=len(packed)*8-used, ideal_table_bits=ideal,
                coder_excess_bits=used-ideal, expected_kl_bits_per_symbol=overhead_bits(p, f, M))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "test", "tokenizer", "original", "payload"):
        ap.add_argument("--" + key, type=Path)
    ap.add_argument("--bits", type=int, default=18)
    ap.add_argument("--quantizer", choices=QUANTIZERS, default="threshold")
    args = ap.parse_args()
    inputs = (args.train, args.test, args.tokenizer, args.original)
    if all(inputs):
        vocab = vocabulary(json.loads(args.tokenizer.read_bytes()))
        counts = unigrams(tokens(args.train, len(vocab)), len(vocab))
        ids = tokens(args.test, len(vocab))
        original = args.original.read_bytes()
    elif not any(inputs):
        text = "اردو زبان خوبصورت ہے۔"
        print(text)
        original = text.encode()
        ids = np.frombuffer(original, dtype=np.uint8)
        vocab = [bytes([i]) for i in range(256)]
        counts = unigrams(np.frombuffer("یہ اردو کا ایک جملہ ہے۔".encode(), dtype=np.uint8), 256)
    else:
        ap.error("supply --train, --test, --tokenizer and --original together")
    print(json.dumps(run(original, ids, counts, vocab, args.bits, args.quantizer, args.payload),
                     indent=2))


if __name__ == "__main__":
    main()
