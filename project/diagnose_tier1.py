#!/usr/bin/env python3
"""
Diagnostic for the Tier 1 results. It answers two puzzles.
 
  Puzzle 1  The realized excess (extra bits on the characters that really occurred) can come out
            NEGATIVE, while the expected overhead is positive. Why?
            -> Part 1 splits it into symbols the floor of one tick CLAMPS (p*M < 1) and all others,
               for the optimal quantizer and for both heuristics.
 
  Puzzle 2  Why is largest remainder (and sometimes naive) so much worse than the optimum?
            -> Part 2 attributes each heuristic's extra cost to classes of symbols (clamped, small,
               large) and shows how many ticks it gives or takes there compared with the optimum.
            -> Part 3 prints the tick tables of the contexts where each heuristic loses most.
 
    python diagnose_tier1.py --val data/val.txt --test data/test.txt --order 2 --M 1024 4096 65536
    python diagnose_tier1.py --val data/val.txt --test data/test.txt --train data/train_sample.txt
 
Uses exactly the same data pipeline as run_tier1.py (same flags), and the same quantizers.
Writes <out-dir>/<label>.md as well as printing.
"""
from __future__ import annotations
 
import argparse
import heapq
import math
from collections import defaultdict
from pathlib import Path
 
from ngram import NGramLM, observed_contexts
from run.run_tier1 import add_data_args, prepare, select_contexts
from runner_core import QUANTIZERS, excess_split, overhead_terms
 
OPT = "threshold"
HEUR = ["naive", "largest_remainder"]
SHORT = {"threshold": "optimal", "naive": "naive", "largest_remainder": "largest rem."}
 
 
def class_names(hi):
    return [f"clamped (p*M < 1)", f"small (1 <= p*M < {hi:g})", f"large (p*M >= {hi:g})"]
 
 
def classify(x, hi):
    return 0 if x < 1.0 else (1 if x < hi else 2)
 
 
def sym_name(alphabet, i):
    return "<bos>" if i >= alphabet.sigma else alphabet.symbols[i]
 
 
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--M", type=int, nargs="+", default=[1024, 4096, 65536], help="powers of two, each >= alphabet size")
    ap.add_argument("--detail-M", type=int, help="M for the tick tables (default: the middle value of --M)")
    ap.add_argument("--top", type=int, default=3, help="worst contexts to print per heuristic")
    ap.add_argument("--rows", type=int, default=10, help="symbols shown per tick table")
    ap.add_argument("--large-from", type=float, default=16.0, help="p*M at which a symbol counts as 'large'")
    ap.add_argument("--label", default="tier1_diagnostic")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results/tier1"))
    return ap.parse_args()
 
 
def analyse_M(M, model, chosen, alphabet, hi, top):
    names = [OPT] + HEUR
    acc = defaultdict(float)
    class_w = defaultdict(float)                       # weighted symbol counts per class
    heaps = {h: [] for h in HEUR}
    total_w = 0
    for cid, (hist, nxt, cnt, w) in enumerate(chosen):
        p = model.dist(hist).tolist()
        f = {n: QUANTIZERS[n](p, M) for n in names}
        terms = {n: overhead_terms(p, f[n], M) for n in names}
        tot = {n: math.fsum(terms[n]) for n in names}
        cls = [classify(pi * M, hi) for pi in p]
        total_w += w
        for c in cls:
            class_w[c] += w
        for n in names:
            rb, cb, nr = excess_split(p, f[n], M, nxt, cnt)
            acc["exp", n] += w * tot[n]
            acc["rare", n] += rb
            acc["common", n] += cb
            acc["nrare", n] += nr
        for h in HEUR:
            for i, c in enumerate(cls):
                acc["cost", h, c] += w * (terms[h][i] - terms[OPT][i])
                acc["ticks", h, c] += w * (f[h][i] - f[OPT][i])
            if top:
                score = w * (tot[h] - tot[OPT])
                item = (score, cid, hist, p, f, terms, w, nxt, cnt)
                if len(heaps[h]) < top:
                    heapq.heappush(heaps[h], item)
                elif score > heaps[h][0][0]:
                    heapq.heapreplace(heaps[h], item)
    return acc, class_w, heaps, total_w
 
 
def fmt(x, w=10):
    return f"{x:{w}.3e}"
 
 
def report_M(M, order, acc, class_w, total_w, n_test, hi, chosen_w):
    L = [f"=== M = {M}, order {order}: {total_w / n_test * 100:.1f}% of test positions covered ===", ""]
    L += ["Part 1. Realized excess, bits per test character  (clamped = true next symbol has p*M < 1)", "",
          f"  {'quantizer':14} {'expected':>10} {'realized':>10} {'from clamped':>13} {'from others':>12} {'positions clamped':>18}"]
    for n in [OPT] + HEUR:
        rare, common = acc["rare", n] / total_w, acc["common", n] / total_w
        L.append(f"  {SHORT[n]:14} {fmt(acc['exp', n] / total_w)} {fmt(rare + common)} {fmt(rare, 13)} {fmt(common, 12)} "
                 f"{100 * acc['nrare', n] / total_w:17.3f}%")
    L += ["", "  expected = overhead if the text followed the model exactly (never negative).",
          "  realized = extra bits on the characters that actually occurred; a negative 'from clamped' part means the",
          "  floor gave rare characters that do occur MORE probability than the model did, which pays off if the",
          "  model's tail is too thin.", ""]
 
    names = class_names(hi)
    L += ["Part 2. Where each heuristic loses to the optimum (per test character; ticks are per context)", "",
          f"  {'heuristic':14} {'symbol class':22} {'extra cost':>11} {'share of gap':>13} {'symbols/ctx':>12} {'net ticks vs optimum':>21}"]
    for h in HEUR:
        gap = sum(acc["cost", h, c] for c in range(3))
        for c in range(3):
            share = 100 * acc["cost", h, c] / gap if gap > 0 else float("nan")
            L.append(f"  {SHORT[h]:14} {names[c]:22} {fmt(acc['cost', h, c] / total_w, 11)} {share:12.1f}% "
                     f"{class_w[c] / total_w:12.1f} {acc['ticks', h, c] / total_w:+21.2f}")
        L.append(f"  {'':14} {'total gap':22} {fmt(gap / total_w, 11)}")
    L += ["", "  net ticks: positive means the heuristic gives that class MORE ticks than the optimum (the balance goes the",
          "  other way in the other classes). 'extra cost' sums to the heuristic's total gap to the optimum.", ""]
    return L
 
 
def report_tables(M, heaps, alphabet, hi, rows, n_test):
    L = [f"Part 3. Worst contexts for each heuristic at M = {M}", ""]
    for h in HEUR:
        L += [f"--- {SHORT[h]} ---", ""]
        for score, cid, hist, p, f, terms, w, nxt, cnt in sorted(heaps[h], key=lambda t: -t[0]):
            ctx = "".join(sym_name(alphabet, s) for s in hist)
            fl = [i for i, pi in enumerate(p) if pi * M < 1]
            L.append(f"context {ctx!r}  weight {w:,} ({100 * w / n_test:.2f}% of positions)   "
                     f"overhead: optimal {sum(terms[OPT]):.3e}, naive {sum(terms['naive']):.3e}, "
                     f"largest rem. {sum(terms['largest_remainder']):.3e}")
            L.append(f"  clamped symbols: {len(fl)} of {len(p)}; ticks they hold: optimal {sum(f[OPT][i] for i in fl)}, "
                     f"naive {sum(f['naive'][i] for i in fl)}, largest rem. {sum(f['largest_remainder'][i] for i in fl)}  (budget M = {M})")
            order = sorted(range(len(p)), key=lambda i: -max(abs(terms['naive'][i] - terms[OPT][i]),
                                                              abs(terms['largest_remainder'][i] - terms[OPT][i])))[:rows]
            L.append(f"  {'symbol':>8} {'p':>10} {'p*M':>10} {'optimal':>8} {'naive':>8} {'lg.rem.':>8} {'d.cost naive':>13} {'d.cost lg.rem.':>15}")
            for i in order:
                L.append(f"  {alphabet.symbols[i]!r:>8} {p[i]:10.3e} {p[i] * M:10.2f} {f[OPT][i]:8d} {f['naive'][i]:8d} "
                         f"{f['largest_remainder'][i]:8d} {terms['naive'][i] - terms[OPT][i]:13.2e} "
                         f"{terms['largest_remainder'][i] - terms[OPT][i]:15.2e}")
            L.append("")
    return L
 
 
def main():
    args = parse_args()
    prep = prepare(args)
    alphabet, n_test = prep["alphabet"], prep["n_test"]
    sigma = alphabet.sigma
    Ms = []
    for M in args.M:
        if M < sigma or M & (M - 1):
            print(f"skipping M = {M}: must be a power of two >= the alphabet size ({sigma})")
        else:
            Ms.append(M)
    if not Ms:
        return 2
 
    model = NGramLM(args.order, sigma).fit(prep["fit_ids"])
    ctxs = observed_contexts(model, prep["test_ids"])
    chosen, run_w = select_contexts(ctxs, n_test, args.coverage, args.max_contexts)
    print(f"order {args.order}: {len(ctxs):,} distinct contexts, using {len(chosen):,} "
          f"({100 * run_w / n_test:.2f}% of test positions)\n")
 
    detail_M = args.detail_M or Ms[len(Ms) // 2]
    lines = [f"# Tier 1 diagnostic (order {args.order}, alphabet {sigma})", ""]
    for M in Ms:
        acc, class_w, heaps, total_w = analyse_M(M, model, chosen, alphabet, args.large_from, args.top if M == detail_M else 0)
        block = report_M(M, args.order, acc, class_w, total_w, n_test, args.large_from, run_w)
        if M == detail_M:
            block += report_tables(M, heaps, alphabet, args.large_from, args.rows, n_test)
        print("\n".join(block))
        lines += ["```", *block, "```", ""]
 
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.label}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / (args.label + '.md')}")
    return 0
 
 
if __name__ == "__main__":
    raise SystemExit(main())
 