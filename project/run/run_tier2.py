"""Quantize Urdu BPE unigrams and selected next-token distributions from uint16 streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import csv
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))


import numpy as np

from runner_core import QUANTIZERS, consistency_errors, excess_split, git_commit, m_values, run_group


def tokens(path, sigma):
    size = path.stat().st_size
    if not size or size % 2:
        raise ValueError(f"{path}: expected a nonempty uint16 stream")
    ids = np.memmap(path, mode="r", dtype=np.uint16)
    if ids.max() >= sigma:
        raise ValueError(f"{path}: token outside vocabulary")
    return ids


def unigrams(ids, sigma, chunk=2_000_000):
    counts = np.zeros(sigma, dtype=np.int64)
    for start in range(0, len(ids), chunk):
        counts += np.bincount(ids[start:start + chunk], minlength=sigma)
    return counts


def followers(ids, contexts, sigma, chunk=2_000_000):
    """Count only selected rows. Each chunk owns pairs by their starting index."""
    counts = np.zeros((len(contexts), sigma), dtype=np.int64)
    if not contexts:
        return counts
    lookup = np.full(sigma, -1, dtype=np.int64)
    lookup[contexts] = np.arange(len(contexts))
    for start in range(0, len(ids) - 1, chunk):
        end = min(start + chunk, len(ids) - 1)
        row = lookup[ids[start:end]]
        keep = row >= 0
        pairs = row[keep] * sigma + ids[start + 1:end + 1][keep]
        counts += np.bincount(pairs, minlength=counts.size).reshape(counts.shape)
    return counts


def smooth(counts, prior):
    """Tier 1 Witten-Bell interpolation, with a uniform prior at order zero."""
    distinct = np.count_nonzero(counts)
    if not distinct:
        return prior
    return (counts + distinct * prior) / (counts.sum() + distinct)


def distributions(train, test, sigma, eos, top):
    counts = unigrams(train, sigma)
    base = smooth(counts, np.full(sigma, 1 / sigma))
    yield 0, None, int(counts.sum()), base, unigrams(test, sigma)
    # Never condition across a document boundary. Ties prefer lower token IDs.
    contexts = [int(i) for i in np.argsort(-counts, kind="stable") if i != eos and counts[i]][:top]
    fit = followers(train, contexts, sigma)
    held = followers(test, contexts, sigma)
    for token, row, obs in zip(contexts, fit, held):
        yield 1, token, int(row.sum()), smooth(row, base), obs


def measure_context(item, *, n_test, args):
    order, token, n, prob, obs = item
    sigma = len(prob)
    rows = []
    p = prob.tolist()
    x = np.flatnonzero(obs)
    weight = int(obs.sum())
    ce = float(-np.dot(obs[x], np.log2(prob[x])) / weight) if weight else None
    model = dict(order=order, context_id=token, train_count=n, weight=weight,
                 coverage=weight / n_test, test_cross_entropy=ce)
    for M in m_values(sigma, args.kmax):
        group, overheads, tables = run_group(p, M, args.quantizers, 1, args.greedy_kmax,
                                             return_f=True)
        problems = consistency_errors(overheads)
        for row in group:
            error = row["error"] or ", ".join(problems)
            rare = common = total = nrare = None
            if not row["error"]:
                rare, common, nrare = excess_split(p, tables[row["quantizer"]], M, x, obs[x])
                total = rare + common
            rows.append(dict(tier=2, **model, sigma=sigma, M=M, **row,
                             excess_bits_total=total, excess_rare_bits=rare,
                             excess_common_bits=common, n_rare_obs=nrare))
            rows[-1]["error"] = error
    return model, rows


def measure(train, test, sigma, eos, args):
    items = distributions(train, test, sigma, eos, args.top)
    worker = partial(measure_context, n_test=len(test), args=args)
    if args.workers == 1:
        return collect(map(worker, items))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        return collect(pool.map(worker, items))


def collect(results):
    rows, models = [], []
    for model, group in results:
        models.append(model)
        rows.extend(group)
        print(f"order {model['order']}, context {model['context_id']}, "
              f"test positions {model['weight']:,}", flush=True)
    return rows, models


def summarize(rows, n_test):
    groups = {}
    for r in rows:
        key = r["order"], r["M"], r["quantizer"]
        groups.setdefault(key, []).append(r)
    for (order, M, name), group in groups.items():
        w = sum(r["weight"] for r in group)
        if not w or any(r["error"] for r in group):
            continue
        def avg(field):
            return math.fsum(r["weight"] * float(r[field]) for r in group if r["weight"]) / w
        ce = avg("test_cross_entropy")
        kl = avg("overhead_bits")
        yield dict(order=order, M=M, quantizer=name, coverage=w / n_test,
                   test_cross_entropy=ce, overhead_bits=kl, pct_of_model_cost=100 * kl / ce if ce else None,
                   realized_excess_bits=sum(r["excess_bits_total"] for r in group) / w,
                   floor_mass=avg("floor_mass"), runtime_ms=avg("runtime_ms"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "tokenizer"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--top", type=int, default=100, help="number of training contexts, 0 for unigram only")
    ap.add_argument("--workers", type=int, default=1, help="parallel contexts, use 1 for timing studies")
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--greedy-kmax", type=int, default=18)
    ap.add_argument("--quantizers", nargs="+", choices=QUANTIZERS, default=list(QUANTIZERS))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/tier2")
    ap.add_argument("--label", default="tier2")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    raw = args.tokenizer.read_bytes()
    tokenizer = json.loads(raw)
    sigma = tokenizer["vocab_size"]
    eos = tokenizer["special_tokens"]["<|endoftext|>"]
    if not 0 <= eos < sigma <= 65536 or args.top < 0 or args.kmax < (sigma - 1).bit_length():
        ap.error("invalid vocabulary, context count or precision")
    if args.quantizers == ["greedy"] and (1 << args.greedy_kmax) < sigma:
        ap.error("greedy cap below vocabulary size")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.out_dir / (args.label + suffix) for suffix in (".csv", ".summary.csv", ".meta.json")]
    if not args.overwrite and any(path.exists() for path in paths):
        ap.error("output exists, change --label or pass --overwrite")
    train, test = (tokens(path, sigma) for path in (args.train, args.test))
    meta = dict(args=vars(args), git_commit=git_commit(), python=platform.python_version(),
                started_utc=datetime.now(timezone.utc), sigma=sigma, eos=eos,
                tokenizer_sha256=hashlib.sha256(raw).hexdigest(), train_tokens=len(train),
                test_tokens=len(test))
    rows, models = measure(train, test, sigma, eos, args)
    summary = list(summarize(rows, len(test)))
    for path, data in zip(paths, (rows, summary)):
        with path.open("w", newline="") as fh:
            if data:
                writer = csv.DictWriter(fh, data[0].keys())
                writer.writeheader()
                writer.writerows(data)
    errors = sum(bool(r["error"]) for r in rows)
    meta.update(models=models, error_rows=errors, finished_utc=datetime.now(timezone.utc))
    paths[-1].write_text(json.dumps(meta, indent=2, default=str))
    print(f"{len(rows)} rows, {errors} errors -> {paths[1]}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
