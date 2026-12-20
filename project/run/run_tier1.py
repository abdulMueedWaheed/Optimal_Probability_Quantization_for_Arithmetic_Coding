#!/usr/bin/env python3
"""
Tier 1: Urdu character n-gram distributions -> quantizers.
 
    python run/run_tier1.py --val data/val.txt --test data/test.txt
    python run/run_tier1.py --val data/val.txt --test data/test.txt --orders 1 2 --kmax 16 --label t1_main
 
Data roles:  first 90% of val.txt (cut at a document boundary) = counting,  last 10% = tuning,
             test.txt = final numbers.  With --train FILE, FILE is used for counting and all of val.txt for tuning. Each distinct context in the test text is quantized once
             and weighted by how often it occurs.
 
Per (order, context, M, quantizer) one row goes to results/tier1/<label>.csv:
  weight             how many test positions have this context
  overhead_bits      KL(p || f/M): expected extra bits per symbol in this context
  excess_bits_total  realized extra bits over the symbols that actually followed (summed over the context)
    excess_rare_bits    ... the part from symbols with p*M < 1 (clamped by the one-tick floor); can be negative
    excess_common_bits  ... the part from all other symbols;  total = rare + common
    n_rare_obs          how many test positions in this context had a clamped symbol as the true next symbol
Aggregate as  sum(weight * overhead_bits) / sum(weight)  and  sum(excess_*) / sum(weight).
results/tier1/<label>.models.csv holds each model's cross-entropy (bits per symbol) on tuning and test text.
"""
from __future__ import annotations
 
import argparse
import csv
import io
import json
import math
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

 
import numpy as np
 
from ngram import NGramLM, cross_entropy_bits, observed_contexts
from runner_core import QUANTIZERS, consistency_errors, excess_split, git_commit, m_values, run_group
from urdu_text import build_alphabet, describe, encode_all, read_documents, split_contiguous
 
FIELDS = ["tier", "order", "context_id", "weight", "sigma", "M", "quantizer", "overhead_bits",
          "excess_bits_total", "excess_rare_bits", "excess_common_bits", "n_rare_obs",
          "n_below_floor", "floor_mass", "runtime_ms", "error"]
MODEL_FIELDS = ["order", "sigma", "n_train_symbols", "n_test_symbols", "tune_cross_entropy",
                "test_cross_entropy", "distinct_test_contexts", "quantized_contexts", "coverage"]
 
 
def prepare(args, verbose=True):
    """Read, split, build the alphabet and encode. Shared with diagnose_tier1.py."""
    val_docs, test_docs = read_documents(args.val), read_documents(args.test)
    if args.train:
        fit_docs, tune_docs = read_documents(args.train), val_docs
    else:
        fit_docs, tune_docs = split_contiguous(val_docs, args.fit_fraction)
    if verbose:
        for name, d in (("counting", fit_docs), ("tuning", tune_docs), ("test", test_docs)):
            print(describe(d, name))
    alphabet = build_alphabet(fit_docs, args.min_count)
    fit_ids, tune_ids, test_ids = (encode_all(d, alphabet) for d in (fit_docs, tune_docs, test_docs))
    n_unk = sum(int((d == alphabet.unk_id).sum()) for d in test_ids)
    n_test = sum(len(d) for d in test_ids)
    if verbose:
        print(f"alphabet: {alphabet.sigma} symbols (min_count={args.min_count})")
        print(f"test positions: {n_test:,}  ({100 * n_unk / n_test:.3f}% are <unk>)")
    return {"alphabet": alphabet, "fit_ids": fit_ids, "tune_ids": tune_ids, "test_ids": test_ids,
            "n_test": n_test, "n_unk": n_unk, "n_docs": (len(fit_docs), len(tune_docs), len(test_docs))}
 
 
def select_contexts(ctxs, n_test, coverage, max_contexts):
    """The most frequent contexts (list is sorted by weight) covering `coverage` of test positions."""
    chosen, run_w = [], 0
    for item in ctxs:
        if run_w >= coverage * n_test or len(chosen) >= max_contexts:
            break
        chosen.append(item)
        run_w += item[3]
    return chosen, run_w
 
 
def add_data_args(ap):
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", help="optional text for counting (e.g. a sample of train.txt made with sample_train.py); "
                                    "if given, all of val.txt is used for tuning instead of being split")
    ap.add_argument("--fit-fraction", type=float, default=0.9, help="share of val.txt used for counting (ignored with --train)")
    ap.add_argument("--min-count", type=int, default=5, help="characters rarer than this become <unk>")
    ap.add_argument("--coverage", type=float, default=0.99, help="quantize the most frequent contexts covering this share of test positions")
    ap.add_argument("--max-contexts", type=int, default=20000)
 
 
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--kmax", type=int, default=16, help="largest M is 2^kmax")
    ap.add_argument("--quantizers", nargs="+", choices=QUANTIZERS, default=list(QUANTIZERS))
    ap.add_argument("--greedy-kmax", type=int, default=12)
    ap.add_argument("--label", default="tier1")
    ap.add_argument("--out-dir", default=str(ROOT / "results/tier1"))
    ap.add_argument("--overwrite", action="store_true")
    
    return ap.parse_args()
 
 
def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = out_dir / f"{args.label}.csv"
    models_path = out_dir / f"{args.label}.models.csv"
    meta_path = out_dir / f"{args.label}.meta.json"
    
    if csv_path.exists() and not args.overwrite:
        print(f"{csv_path} exists; use --overwrite to replace it.")
        return 2
 
    # ---- data ----
    prep = prepare(args)
    alphabet, fit_ids, tune_ids, test_ids = prep["alphabet"], prep["fit_ids"], prep["tune_ids"], prep["test_ids"]
    sigma, n_test, n_unk = alphabet.sigma, prep["n_test"], prep["n_unk"]
    n_fit_docs, n_tune_docs, n_test_docs = prep["n_docs"]
 
    Ms = m_values(sigma, args.kmax)
    
    if not Ms:
        print(f"kmax={args.kmax} is below the smallest feasible M for sigma={sigma}")
        return 2
    
    print(f"M = {Ms[0]} .. {Ms[-1]}  ({len(Ms)} values)")
 
    meta = {"label": args.label, "started_utc": datetime.now(timezone.utc).isoformat(),
            "args": vars(args), "sigma": sigma, "git_commit": git_commit(),
            "python": sys.version, "platform": platform.platform(),
            "n_fit_docs": n_fit_docs, "n_tune_docs": n_tune_docs, "n_test_docs": n_test_docs,
            "test_positions": n_test, "test_unk_fraction": n_unk / n_test}
    
    meta_path.write_text(json.dumps(meta, indent=2))
 
    agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])          # (order, M, q) -> w, w*overhead, excess, w*floor_mass
    cov_weight, model_info = {}, {}
    n_errors, t_start = 0, time.time()
 
    with open(csv_path, "w", newline="") as fh, open(models_path, "w", newline="") as mh:
        fw = csv.DictWriter(fh, FIELDS, lineterminator="\n"); fw.writeheader()
        mw = csv.DictWriter(mh, MODEL_FIELDS, lineterminator="\n"); mw.writeheader()
 
        for order in args.orders:
            t0 = time.time()
            model = NGramLM(order, sigma).fit(fit_ids)
            tune_ce = cross_entropy_bits(model, tune_ids)
            ctxs = observed_contexts(model, test_ids)
            test_ce = sum(float(np.dot(c, -np.log2(model.dist(h)[x]))) for h, x, c, w in ctxs) / n_test
            chosen, run_w = select_contexts(ctxs, n_test, args.coverage, args.max_contexts)
            cov_weight[order] = run_w
            model_info[order] = (tune_ce, test_ce)
            mw.writerow({"order": order, "sigma": sigma, "n_train_symbols": model.n_train,
                         "n_test_symbols": n_test, "tune_cross_entropy": f"{tune_ce:.6f}",
                         "test_cross_entropy": f"{test_ce:.6f}", "distinct_test_contexts": len(ctxs),
                         "quantized_contexts": len(chosen), "coverage": f"{run_w / n_test:.6f}"})
    
            mh.flush()
    
            print(f"\norder {order}: tune CE {tune_ce:.4f}  test CE {test_ce:.4f} bits/symbol | "
                  f"{len(ctxs):,} distinct contexts, quantizing {len(chosen):,} "
                  f"(coverage {100 * run_w / n_test:.2f}%)  [{time.time() - t0:.0f}s]")
 
            for cid, (hist, nxt, cnt, w) in enumerate(chosen):
                p = model.dist(hist).tolist()
    
                for M in Ms:
                    rows, overheads, tables = run_group(p, M, args.quantizers, 1, args.greedy_kmax, return_f=True)
                    problems = consistency_errors(overheads)
                    buf = io.StringIO()
                    bw = csv.DictWriter(buf, FIELDS, lineterminator="\n")
    
                    for row in rows:
                        err = row["error"] or ("consistency: " + "; ".join(problems) if problems else "")
                        n_errors += bool(err)
                        rare = common = tot = n_rare = ""
    
                        if not row["error"]:
                            rb, cb, n_rare = excess_split(p, tables[row["quantizer"]], M, nxt, cnt)
                            rare, common, tot = repr(rb), repr(cb), repr(rb + cb)
                            a = agg[(order, M, row["quantizer"])]
                            a[0] += w; a[1] += w * float(row["overhead_bits"])
                            a[2] += rb + cb; a[3] += w * float(row["floor_mass"])
    
                        bw.writerow({"tier": 1, "order": order, "context_id": cid, "weight": w, "sigma": sigma,
                                     "M": M, **{k: row[k] for k in ("quantizer", "overhead_bits", "n_below_floor",
                                                                      "floor_mass", "runtime_ms")},
                                     "excess_bits_total": tot, "excess_rare_bits": rare,
                                     "excess_common_bits": common, "n_rare_obs": n_rare, "error": err})
                    fh.write(buf.getvalue())
    
                if (cid + 1) % 200 == 0:
                    print(f"\r  order {order}: {cid + 1}/{len(chosen)} contexts, {time.time() - t_start:.0f}s elapsed",
                          end="", flush=True)
            print()
 
    # ---- summary ----
    for order in args.orders:
        tune_ce, test_ce = model_info[order]
        print(f"\n=== order {order}: model cross-entropy on test = {test_ce:.4f} bits/symbol "
              f"(covered positions: {100 * cov_weight[order] / n_test:.1f}%) ===")
    
        print(f"{'M':>8} {'optimal':>12} {'LR':>12} {'naive':>12} {'excess(opt)':>12} {'opt / CE':>10} {'floor mass':>11}")
    
        for M in Ms:
            opt = agg.get((order, M, "threshold")) or agg.get((order, M, "greedy"))
            lr, nv = agg.get((order, M, "largest_remainder")), agg.get((order, M, "naive"))
    
            if not opt:
                continue
    
            f = lambda a: f"{a[1] / a[0]:12.3e}" if a else f"{'-':>12}"
    
            print(f"{M:>8} {f(opt)} {f(lr)} {f(nv)} {opt[2] / opt[0]:12.3e} {100 * (opt[1] / opt[0]) / test_ce:9.4f}% {opt[3] / opt[0]:11.3e}")
 
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["error_rows"] = n_errors
    meta_path.write_text(json.dumps(meta, indent=2))
    
    print(f"\ndone in {time.time() - t_start:.0f}s -> {csv_path}  ({n_errors} error rows)")
    
    return 1 if n_errors else 0
 
 
if __name__ == "__main__":
    sys.exit(main())
