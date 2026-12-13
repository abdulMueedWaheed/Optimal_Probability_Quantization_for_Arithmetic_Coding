#!/usr/bin/env python3
"""
Tier 0 experiment runner: synthetic distributions x M x quantizers -> results/<label>.csv

    python run_tier0.py --preset quick                   # a minute or so, for checking things work
    python run_tier0.py --preset full --label full_s0    # long run; add --resume after a crash

One CSV row per (distribution, M, quantizer). A sidecar <label>.meta.json records the exact
configuration, so any results file can be regenerated and traced later.

Notes on what is measured
  overhead_bits   KL(p || f/M) in bits per symbol: the extra cost of coding with the quantized
                  table instead of the true p. Computed in a numerically stable form (see below).
  n_below_floor   number of symbols with p_i * M < 1, i.e. the ones the f_i >= 1 floor inflates.
  floor_mass      extra probability the table gives those symbols beyond their true p_i.
  runtime_ms      wall time of the quantizer call (min over --timing-repeats). It includes any
                  validation your quantizers do internally, so compare quantizers with each
                  other, not with an outside benchmark.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ----- adjust these imports to match your project layout -----------------------------------
from distributions.synthetic import DEFAULT_GRID, iter_distributions
from quantizers import (greedy_quantizer, largest_remainder_quantizer,
                        naive_quantizer, threshold_quantizer)
# --------------------------------------------------------------------------------------------

QUANTIZERS = {
    "naive": naive_quantizer,
    "largest_remainder": largest_remainder_quantizer,
    "greedy": greedy_quantizer,
    "threshold": threshold_quantizer,
}

PRESETS = {
    "quick": {"sigmas": [2, 16, 256], "kmax": 16, "instances": 5},
    "full": {"sigmas": [2, 16, 256, 4096], "kmax": 24, "instances": 50},
}

FIELDS = ["dist_id", "family", "params", "sigma", "index", "M", "quantizer",
          "overhead_bits", "n_below_floor", "floor_mass", "runtime_ms", "error"]

TOL = 1e-10          # tolerance for the optimality cross-checks between quantizers
LN2 = math.log(2.0)


# ------------------------------------------------------------------------------ measurements

def overhead_bits(p, f, M) -> float:
    """
    KL(p || f/M) in bits, computed term by term in a form where every term is >= 0:

        KL = sum over ALL symbols of  q * ((1+u) * ln(1+u) - u),   q = f/M,  u = p*M/f - 1

    (the identity holds because sum(p) = sum(q) = 1; a symbol with p = 0 contributes q).
    For symbols with p/q < 0.5 the term is evaluated as q*(1 - r + r*ln r), r = p/q, because the
    u-form would hit log1p(-1) when p/q rounds to nothing.
    The textbook sum of p*log(p/q) subtracts nearly equal numbers and falls into float noise
    around 1e-16, which is exactly where the 1/M^2 behaviour at large M would be measured.
    p*M is exact when M is a power of two.
    """
    terms = []
    for pi, fi in zip(p, f):
        q = fi / M
        r = pi * M / fi                                # = p/q; exactly 0.0 if p underflows
        if r < 0.5:                                    # far below its share: no cancellation here,
            terms.append(q * (1.0 - r + (r * math.log(r) if r > 0.0 else 0.0)))
        else:                                          # near or above its share: use the u-form
            u = (pi * M - fi) / fi
            terms.append(q * ((1.0 + u) * math.log1p(u) - u))
    return max(0.0, math.fsum(terms)) / LN2


def floor_stats(p, f, M) -> tuple[int, float]:
    n = 0
    extra = []
    for pi, fi in zip(p, f):
        if pi * M < 1.0:
            n += 1
            extra.append(fi / M - pi)
    return n, math.fsum(extra)


def m_values(sigma: int, kmax: int) -> list[int]:
    """Powers of two from the smallest M >= sigma up to 2^kmax."""
    kmin = max(1, math.ceil(math.log2(sigma)))
    return [1 << k for k in range(kmin, kmax + 1)]


# ------------------------------------------------------------------------------ one (p, M) group

def run_group(p, M, names, repeats, greedy_kmax):
    """Run every selected quantizer on (p, M). Returns (rows, {name: overhead})."""
    rows, overheads = [], {}
    for name in names:
        if name == "greedy" and M > (1 << greedy_kmax):
            continue                                   # O(M log sigma): too slow at this M
        row = {"quantizer": name, "overhead_bits": "", "n_below_floor": "",
               "floor_mass": "", "runtime_ms": "", "error": ""}
        try:
            best = math.inf
            for _ in range(repeats):
                t0 = time.perf_counter()
                f = QUANTIZERS[name](p, M)
                best = min(best, time.perf_counter() - t0)
            if len(f) != len(p) or sum(f) != M or min(f) < 1:
                raise AssertionError("output violates the quantizer contract")
            ov = overhead_bits(p, f, M)
            nb, fm = floor_stats(p, f, M)
            row.update(overhead_bits=repr(ov), n_below_floor=nb, floor_mass=repr(fm),
                       runtime_ms=f"{best * 1000:.4f}")
            overheads[name] = ov
        except Exception as e:                         # record and continue; reported at the end
            row["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:200]
        rows.append(row)
    return rows, overheads


def consistency_errors(overheads: dict) -> list[str]:
    """Free correctness checks: greedy == threshold, and nobody beats the optimum."""
    errs = []
    opt = overheads.get("threshold", overheads.get("greedy"))
    if "greedy" in overheads and "threshold" in overheads:
        if abs(overheads["greedy"] - overheads["threshold"]) > TOL:
            errs.append("greedy and threshold overheads differ")
    if opt is not None:
        for name, v in overheads.items():
            if v < opt - TOL:
                errs.append(f"{name} beat the optimum")
    return errs


# ------------------------------------------------------------------------------ driver

def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"


def load_done(csv_path: Path) -> set:
    done = set()
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            done.add((r["dist_id"], int(r["M"])))
    return done


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--label", help="output name; default tier0_<preset>_seed<seed>")
    ap.add_argument("--sigmas", type=int, nargs="+", help="override the preset's alphabet sizes")
    ap.add_argument("--kmax", type=int, help="largest M is 2^kmax")
    ap.add_argument("--instances", type=int, help="draws per random family and cell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quantizers", nargs="+", choices=QUANTIZERS, default=list(QUANTIZERS))
    ap.add_argument("--greedy-kmax", type=int, default=18, help="skip greedy above M = 2^this")
    ap.add_argument("--timing-repeats", type=int, default=1, help="calls per measurement; min is kept")
    ap.add_argument("--out-dir", default="results")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true", help="continue an interrupted run")
    g.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = dict(PRESETS[args.preset])
    for key in ("sigmas", "kmax", "instances"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    label = args.label or f"tier0_{args.preset}_seed{args.seed}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = out_dir / f"{label}.csv", out_dir / f"{label}.meta.json"

    done: set = set()
    if csv_path.exists():
        if args.resume:
            done = load_done(csv_path)
        elif args.overwrite:
            csv_path.unlink()
        else:
            print(f"{csv_path} already exists. Use --resume to continue it or --overwrite to replace it.")
            return 2

    # materialise the work list so progress and ETA are meaningful
    jobs = []
    for inst in iter_distributions(cfg["sigmas"], DEFAULT_GRID, cfg["instances"], args.seed):
        for M in m_values(inst.sigma, cfg["kmax"]):
            jobs.append((inst, M))
    total = len(jobs)
    print(f"{label}: {total} (distribution, M) groups, {len(done)} already done, "
          f"quantizers = {', '.join(args.quantizers)}")

    started = datetime.now(timezone.utc).isoformat()
    meta = {"label": label, "started_utc": started, "args": vars(args), "config": cfg,
            "grid": DEFAULT_GRID, "git_commit": git_commit(), "python": sys.version,
            "platform": platform.platform(), "n_groups": total}
    meta_path.write_text(json.dumps(meta, indent=2))

    n_errors, t_start, t_print = 0, time.time(), 0.0
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        if new_file:
            csv.DictWriter(fh, FIELDS, lineterminator="\n").writeheader()
        for n, (inst, M) in enumerate(jobs, 1):
            if (inst.dist_id, M) in done:
                continue
            rows, overheads = run_group(inst.p, M, args.quantizers, args.timing_repeats, args.greedy_kmax)
            problems = consistency_errors(overheads)
            buf = io.StringIO()                         # one write per group, so a crash cannot split it
            w = csv.DictWriter(buf, FIELDS, lineterminator="\n")
            for row in rows:
                if problems and not row["error"]:
                    row["error"] = "consistency: " + "; ".join(problems)
                n_errors += bool(row["error"])
                w.writerow({"dist_id": inst.dist_id, "family": inst.family,
                            "params": json.dumps(inst.params, sort_keys=True), "sigma": inst.sigma,
                            "index": inst.index, "M": M, **row})
            fh.write(buf.getvalue())
            fh.flush()
            if time.time() - t_print > 2.0:
                t_print = time.time()
                elapsed = t_print - t_start
                eta = elapsed / max(1, n - len(done)) * (total - n)
                print(f"\r  {n}/{total} groups  elapsed {elapsed:6.0f}s  eta {eta:6.0f}s  errors {n_errors}",
                      end="", flush=True)

    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["error_rows"] = n_errors
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\ndone in {time.time() - t_start:.0f}s -> {csv_path}  ({n_errors} error rows)")
    return 1 if n_errors else 0


if __name__ == "__main__":
    sys.exit(main())