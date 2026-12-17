#!/usr/bin/env python3
"""
Draw a random sample of documents from a huge text file, streaming (nothing is loaded whole), and
drop any sampled document that shares a long line with the files you want kept separate.

    python sample_train.py --train data/train.txt --out data/train_sample.txt --max-mb 100 \
                           --exclude data/val.txt data/test.txt

Why random documents and not "the first 100 MB": the file may be ordered by source (Wikipedia first,
then web text), and a prefix would then be one genre.  Documents are separated by <|endoftext|>.
The sample is deterministic for a given --seed.  The overlap filter is exact-match only: it catches
verbatim repeated lines (>= 30 characters) but not near-duplicates.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys

DELIM = "<|endoftext|>"
MIN_CHARS = 30


def iter_docs(path):
    buf = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            while DELIM in line:
                head, line = line.split(DELIM, 1)
                buf.append(head)
                yield "".join(buf)
                buf = []
            buf.append(line)
    if buf:
        yield "".join(buf)


def line_hash(line: str) -> bytes:
    return hashlib.blake2b(line.strip().encode("utf-8"), digest_size=8).digest()


def long_lines(text: str):
    for line in text.split("\n"):
        if len(line.strip()) >= MIN_CHARS:
            yield line


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-mb", type=float, default=100.0, help="target size of the sample (approximate)")
    ap.add_argument("--exclude", nargs="*", default=[], help="files whose lines must not appear in the sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    banned = set()
    for path in args.exclude:
        for doc in iter_docs(path):
            banned.update(line_hash(l) for l in long_lines(doc))
    print(f"excluded-line set: {len(banned):,} distinct lines from {len(args.exclude)} file(s)")

    fraction = min(1.0, args.max_mb * 1e6 / os.path.getsize(args.train))
    rng = random.Random(args.seed)
    scanned = picked = dropped = written = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for doc in iter_docs(args.train):
            doc = doc.strip()
            if not doc:
                continue
            scanned += 1
            if rng.random() >= fraction:
                continue
            picked += 1
            if banned and any(line_hash(l) in banned for l in long_lines(doc)):
                dropped += 1
                continue
            out.write(doc + "\n\n" + DELIM + "\n\n")
            written += len(doc.encode("utf-8"))
            if scanned % 200_000 == 0:
                print(f"\r  scanned {scanned:,} documents", end="", flush=True)
    print(f"\nscanned {scanned:,} documents, sampled {picked:,}, dropped {dropped:,} for sharing a line with the "
          f"excluded files, wrote {written / 1e6:.1f} MB -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())