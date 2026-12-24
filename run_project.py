"""Run a live four-tier comparison on a UTF-8 file and save a Markdown report."""
import argparse
from contextlib import closing
import heapq
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "project"
sys.path.insert(0, str(PROJECT))

from arithmetic import decode, encode
from ngram import NGramLM, observed_contexts
from probe_tier3 import MODEL, predict, resolve_model
from run.run_tier2 import smooth, tokens, unigrams
from runner_core import QUANTIZERS, consistency_errors, run_group
from urdu_text import build_alphabet, encode_all, read_documents


def huffman_lengths(weights):
    """Binary tree depths, breaking ties by symbol ID then creation order."""
    n = len(weights)
    heap = [(w, i) for i, w in enumerate(weights)]
    heapq.heapify(heap)
    children = []
    while len(heap) > 1:
        a, left = heapq.heappop(heap)
        b, right = heapq.heappop(heap)
        heapq.heappush(heap, (a + b, n + len(children)))
        children.append((left, right))
    depth = [0] * (2*n - 1)
    for i in reversed(range(len(children))):
        left, right = children[i]
        depth[left] = depth[right] = depth[n+i] + 1
    return depth[:n]


def table(header, rows):
    data = [header, *rows]
    widths = [max(map(len, col)) for col in zip(*data)]
    data.insert(1, ["-" * w for w in widths])
    return "\n".join("| " + " | ".join(v.ljust(w) for v, w in zip(row, widths)) + " |"
                     for row in data)


def compare(distributions, bits, output):
    """Weight expected bit costs by context frequency. Return the last tables."""
    totals = {name: np.zeros(3) for name in QUANTIZERS}
    weight = entropy = 0
    for p, count in distributions:
        p = list(map(float, p))
        rows, costs, tables = run_group(p, 1 << bits, QUANTIZERS, 1, bits, return_f=True)
        errors = [r["error"] for r in rows if r["error"]] + consistency_errors(costs)
        if errors:
            raise RuntimeError(", ".join(errors))
        weight += count
        entropy -= count * math.fsum(x * math.log2(x) for x in p if x)
        for row in rows:
            name = row["quantizer"]
            lengths = huffman_lengths(tables[name])
            huff = math.fsum(x*d for x, d in zip(p, lengths))
            totals[name] += (count * costs[name], count * huff, float(row["runtime_ms"]))
    entropy /= weight
    output.append(f"{bits}-bit tables · {len(p):,} symbols · model entropy {entropy:.5f} bits/symbol")
    output.append(table(["Quantizer", "Extra bits (KL)", "Arithmetic*", "Huffman*", "Quantize ms"],
                        [[name, f"{kl/weight:.7g}", f"{entropy+kl/weight:.5f}",
                          f"{h/weight:.5f}", f"{ms:.3f}"]
                         for name, (kl, h, ms) in totals.items()]))
    best = min(v[0] for v in totals.values()) / weight
    winners = [k for k,v in totals.items() if math.isclose(v[0]/weight, best, abs_tol=1e-10)]
    output.append("Lowest expected overhead — " + ", ".join(winners) + ".")
    return tables


def synthetic(output):
    output.append("## Tier 0 · Synthetic check")
    output.append("A, B and C have probabilities 75%, 20% and 5%. Each gets at least one tick.")
    tables = compare([([.75, .2, .05], 1)], 3, output)
    output.append("Ticks for A, B and C — " + ", ".join(f"{k} {v}" for k,v in tables.items()))


def characters(path, train, output):
    output.append("## Tier 1 · Previous-character model")
    with train.open(encoding="utf-8") as stream:
        sample = stream.read(200_000)
    docs = [d.strip() for d in sample.split("<|endoftext|>") if d.strip()]
    test = read_documents(path)
    if not docs or not test:
        raise ValueError("Need at least one nonblank training and test document")
    alphabet = build_alphabet(docs)
    lm = NGramLM(1, alphabet.sigma).fit(encode_all(docs, alphabet))
    ids = encode_all(test, alphabet)
    contexts = observed_contexts(lm, ids)[:32]
    total = sum(map(len, ids))
    covered = sum(w for _, _, _, w in contexts)
    unknown = sum(np.count_nonzero(d == alphabet.unk_id) for d in ids)
    output.append(f"Training sample from {train.name} ({len(sample):,} characters). "
                  f"The {len(contexts)} most frequent contexts cover {covered:,}/{total:,} "
                  f"positions ({covered/total:.2%}), including document ends. "
                  f"Unknown symbols in test data — {unknown:,}.")
    compare(((lm.dist(hist), w) for hist, _, _, w in contexts), 13, output)


def roundtrip(ids, frequencies, tokenizer, original):
    packed, bits = encode(ids, frequencies)
    recovered = list(decode(packed, frequencies, len(ids)))
    if recovered != ids or tokenizer.decode(recovered).encode("utf-8") != original:
        raise RuntimeError("Decoded tokens or bytes differ from the input")
    return bits, len(packed)


def bpe(text, original, llm, bits, output):
    output.append("## Tier 2 · Full-file BPE compression")
    if not (llm / "src/bpe_tokenizer.py").is_file():
        raise ValueError(f"Missing {llm}/src/bpe_tokenizer.py. Use --llm-dir for the Urdu BPE project.")
    sys.path.insert(0, str(llm / "src"))
    try:
        from bpe_tokenizer import BPETokenizer
    finally:
        sys.path.pop(0)

    tokenizer = BPETokenizer.load(llm / "models/tokenizer.json")
    n = len(tokenizer.vocabulary)
    ids = tokenizer.encode(text)
    if not ids or tokenizer.decode(ids).encode("utf-8") != original:
        raise ValueError("Tokenizer did not preserve the input")
    train = unigrams(tokens(llm / "data/encoded/train.bin", n), n)
    obs = unigrams(np.array(ids), n)
    p = smooth(train, np.full(n, 1/n))
    # Exact integer weights proportional to the smoothed training probabilities.
    weights = train*n + np.count_nonzero(train)
    baseline = int(obs @ huffman_lengths(weights.tolist()))
    fixed = len(ids) * (n-1).bit_length()
    output.append(f"{len(ids):,} tokens · fixed-width IDs {fixed:,} bits · "
                  f"Huffman from original training weights {baseline:,} bits · "
                  f"ideal model cost {-float(obs @ np.log2(p)):,.2f} bits")
    tables = compare([(p, 1)], bits, output)
    results = {}
    rows = []
    payloads = {}
    for name, f in tables.items():
        key = tuple(f)
        if key not in results:
            print(f"  Encoding and verifying {name}…", file=sys.stderr, flush=True)
            used, size = roundtrip(ids, f, tokenizer, original)
            huff = int(obs @ huffman_lengths(f))
            results[key] = used, size, huff
        used, size, huff = results[key]
        payloads[name] = used
        rows.append([name, f"{huff:,}", f"{used:,}", f"{huff-used:+,}", f"{size:,}",
                     f"{used/len(ids):.4f}", f"{1-size/len(original):.2%}"])
    used, size, _ = results[tuple(tables["threshold"])]
    shortest = min(payloads.values())
    winners = [name for name, value in payloads.items() if value == shortest]
    output.append("### Measured file sizes")
    output.append(table(["Quantizer", "Huff bits", "AC bits", "Huff − AC", "AC bytes",
                         "AC bits/token", "Saved vs UTF-8"], rows))
    output.append("Positive Huff − AC means arithmetic saved bits using the same table. "
                  "Huffman totals sum actual token code lengths. AC bits include termination. "
                  "AC bytes include padding. Shared tables, tokenizer and token count are excluded.")
    output.append(f"Shortest arithmetic payload ({shortest:,} bits) — " + ", ".join(winners)
                  + ". KL averages over the training model. This file can have different token frequencies.")
    output.append(f"**Verified** every distinct arithmetic table recovered all {len(original):,} "
                  f"original bytes. Threshold used {size:,} bytes ({size/len(original):.2%} of input, "
                  f"{len(original)/size:.2f}× compression), with {8*size-used} padding bits. "
                  f"Original-weight Huffman minus threshold AC was {baseline-used:+,} bits.")


def neural(text, model_name, samples, output):
    output.append("## Tier 3 · Live next-token predictions")
    path = resolve_model(model_name)
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise ImportError("Tier 3 requires llama-cpp-python in this Python environment") from exc

    # Evenly spaced prefix endpoints keep inference bounded for long files.
    count = min(len(text), samples)
    ends = [len(text)*i//count for i in range(1, count+1)]
    with closing(Llama(model_path=str(path), n_ctx=128, n_batch=128,
                       logits_all=True, verbose=False)) as model:
        masses = []

        def distributions():
            for end in ends:
                ids = model.tokenize(text[max(0, end-512):end].encode(), add_bos=False)
                p = predict(model, ids[-64:])
                masses.append(np.partition(p, -20)[-20:].sum())
                yield p, 1

        output.append(f"Model `{model_name}` · Prompts sampled from this file — {count}. "
                      "Each has equal weight and uses up to 64 tokens from the preceding 512 characters. "
                      "These are prediction costs, not a neural file compression ratio.")
        compare(distributions(), 18, output)
        output.append(f"Mean probability mass of the top 20 tokens — {np.mean(masses):.2%}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="UTF-8 text file")
    parser.add_argument("--out", type=Path, help="Markdown destination (default: project/results/demo/FILE.md)")
    parser.add_argument("--llm-dir", type=Path, default=ROOT.parent / "llm",
                        help="Urdu BPE project with src, models and data/encoded")
    parser.add_argument("--train", type=Path, default=PROJECT / "data/train_sample.txt")
    parser.add_argument("--model", default=MODEL, help="Ollama tag or GGUF path")
    parser.add_argument("--samples", type=int, default=1, help="Qwen prompts (default: 1)")
    parser.add_argument("--bits", type=int, choices=range(16, 21), default=18,
                        help="BPE table precision (default: 18)")
    args = parser.parse_args()
    dest = args.out or PROJECT / "results/demo" / (args.file.stem + ".md")
    if args.samples < 1:
        parser.error("--samples must be positive")
    if dest.suffix.lower() != ".md" or (dest.exists() and dest.samefile(args.file)):
        parser.error("choose a .md report path different from the input")
    try:
        raw = args.file.read_bytes()
        text = raw.decode("utf-8")
        if not text.strip():
            parser.error("provide a nonblank UTF-8 file")
        dest.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    start = perf_counter()
    ascii_bits = f"{7*len(raw):,} bits" if raw.isascii() else "cannot represent this text"
    report = [f"# Compression demo for {args.file.name}",
              f"{len(text):,} characters · {len(raw):,} UTF-8 bytes · {len(raw)*8:,} bits · "
              f"packed ASCII {ascii_bits}",
              "Columns marked with * show expected bits per symbol under the model. "
              "Arithmetic coding (AC) uses entropy plus KL for its expected cost. Huffman uses the same rounded frequencies. "
              "Lower KL means less rounding overhead. Quantize ms totals the time to build all tables in that section."]
    failures = []
    for tier, (func, params) in enumerate([
        (synthetic, ()),
        (characters, (args.file, args.train)),
        (bpe, (text, raw, args.llm_dir, args.bits)),
        (neural, (text, args.model, args.samples)),
    ]):
        print(f"Running Tier {tier}…", file=sys.stderr, flush=True)
        section = []
        try:
            func(*params, section)
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            failures.append(str(tier))
            section = [section[0], f"**Incomplete** — {exc}"]
        report.extend(section)
    status = "Incomplete tiers " + ", ".join(failures) if failures else "All four tiers completed"
    report.append(f"**{status}** in {perf_counter()-start:.2f} seconds.")
    result = "\n\n".join(report) + "\n"
    print(result, end="")
    try:
        dest.write_text(result, encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))
    print(f"Report saved to {dest}", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
