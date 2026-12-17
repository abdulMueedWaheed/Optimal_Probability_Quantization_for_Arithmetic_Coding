"""
Loading, splitting and encoding the Urdu corpus.

File format: documents are separated by the literal marker <|endoftext|>. Text inside a document is
kept as-is except for Unicode NFC normalisation and stripping whitespace at document edges. Nothing
else is cleaned (mixed punctuation, ZWNJ, stray symbols all stay): the alphabet absorbs them.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

DELIM = "<|endoftext|>"
UNK = "<unk>"
EOS = "<eos>"


def read_documents(path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    docs = []
    for raw in text.split(DELIM):
        d = unicodedata.normalize("NFC", raw).strip()
        if d:
            docs.append(d)
    return docs


def split_contiguous(docs: list[str], fraction: float) -> tuple[list[str], list[str]]:
    """
    First `fraction` of the characters (cut at a document boundary) and the rest. Never random.
    With two or more documents both parts are non-empty, even if the last document is huge.
    """
    total = sum(len(d) for d in docs)
    run = 0
    for i, d in enumerate(docs):
        run += len(d)
        if run >= fraction * total:
            cut = min(i + 1, len(docs) - 1) if len(docs) > 1 else len(docs)
            return docs[:cut], docs[cut:]
    return docs, []


@dataclass(frozen=True)
class Alphabet:
    symbols: list[str]            # id -> symbol; the last two are UNK and EOS
    lut: np.ndarray               # code point -> id (unseen characters map to UNK)

    @property
    def sigma(self) -> int:
        return len(self.symbols)

    @property
    def unk_id(self) -> int:
        return self.sigma - 2

    @property
    def eos_id(self) -> int:
        return self.sigma - 1


def build_alphabet(docs: list[str], min_count: int = 5) -> Alphabet:
    """Characters seen at least min_count times, most frequent first, plus UNK and EOS."""
    counts: Counter = Counter()
    for d in docs:
        counts.update(d)
    chars = [c for c, n in counts.most_common() if n >= min_count]
    symbols = chars + [UNK, EOS]
    lut = np.full(0x110000, len(chars), dtype=np.uint16)          # default: UNK
    for i, c in enumerate(chars):
        lut[ord(c)] = i
    return Alphabet(symbols, lut)


def encode(doc: str, a: Alphabet) -> np.ndarray:
    """Document -> int64 symbol ids, followed by one EOS."""
    cps = np.frombuffer(doc.encode("utf-32-le"), dtype=np.uint32)
    return np.append(a.lut[cps].astype(np.int64), a.eos_id)


def encode_all(docs: list[str], a: Alphabet) -> list[np.ndarray]:
    return [encode(d, a) for d in docs]


def describe(docs: list[str], name: str) -> str:
    chars = sum(len(d) for d in docs)
    nbytes = sum(len(d.encode("utf-8")) for d in docs)
    return f"{name}: {len(docs):,} documents, {chars:,} characters, {nbytes:,} UTF-8 bytes"