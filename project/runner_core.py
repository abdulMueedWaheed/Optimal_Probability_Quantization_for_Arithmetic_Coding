"""
Shared pieces of the experiment runners: the quantizer registry, the overhead measurement, and
run_group() which runs every selected quantizer on one (p, M). Used by run_tier0.py, run_tier1.py, ...
"""
from __future__ import annotations
 
import math
import subprocess
import time
 
# ----- adjust these imports to match your project layout -----------------------------------
from quantizers import (greedy_quantizer, largest_remainder_quantizer,
                        naive_quantizer, threshold_quantizer)
# --------------------------------------------------------------------------------------------
 
QUANTIZERS = {
    "naive": naive_quantizer,
    "largest_remainder": largest_remainder_quantizer,
    "greedy": greedy_quantizer,
    "threshold": threshold_quantizer,
}
 
TOL = 1e-10          # tolerance for the optimality cross-checks between quantizers
LN2 = math.log(2.0)
 
 
# ------------------------------------------------------------------------------ measurements
 
def overhead_terms(p, f, M) -> list[float]:
    """
    Per-symbol contributions to the overhead KL(p || f/M), in bits. Every term is >= 0 and they sum
    to overhead_bits(). Computed in a form with no cancellation:
 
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
            t = q * (1.0 - r + (r * math.log(r) if r > 0.0 else 0.0))
        else:                                          # near or above its share: use the u-form
            u = (pi * M - fi) / fi
            t = q * ((1.0 + u) * math.log1p(u) - u)
        terms.append(t / LN2)
    return terms
 
 
def overhead_bits(p, f, M) -> float:
    """KL(p || f/M) in bits per symbol (see overhead_terms)."""
    return max(0.0, math.fsum(overhead_terms(p, f, M)))
 
 
def excess_split(p, f, M, nxt, cnt):
    """
    Realized extra bits on the symbols that actually occurred, where symbol nxt[i] occurred cnt[i] times:
    sum of cnt * log2(p / q), q = f / M. Split by whether the symbol is "clamped": p*M < 1, meaning the
    floor of one tick gives it MORE than its model probability. Returns (rare_bits, common_bits, n_rare).
    The first part can be negative (clamped symbols that really occur are cheaper than the model said).
    """
    rare = common = 0.0
    n_rare = 0
    for x, c in zip(nxt, cnt):
        x, c = int(x), int(c)
        r = p[x] * M / f[x]
        v = c * (math.log(r) if r < 0.5 else math.log1p((p[x] * M - f[x]) / f[x]))
        if p[x] * M < 1.0:
            rare += v
            n_rare += c
        else:
            common += v
    return rare / LN2, common / LN2, n_rare
 
 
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
 
def run_group(p, M, names, repeats, greedy_kmax, return_f=False):
    """
    Run every selected quantizer on (p, M). Returns (rows, {name: overhead}), or
    (rows, {name: overhead}, {name: f}) when return_f=True.
    """
    rows, overheads, tables = [], {}, {}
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
            tables[name] = f
        except Exception as e:                         # record and continue; reported at the end
            row["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:200]
        rows.append(row)
    return (rows, overheads, tables) if return_f else (rows, overheads)
 
 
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
 
 
 
 
def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"
 