#!/usr/bin/env python3
"""
Analysis of the experiment results: figures and tables for the report.

    python analyze.py --tier0 results/tier0/tier0_full_seed0.csv --tier1 results/tier1/tier1.csv
    python analyze.py --tier0 results/tier0/tier0_full_seed0.csv --out results/analysis --sigma 256

Any tier can be given alone. Use --tier2 with the per-context CSV. Needs pandas, numpy, matplotlib.
Writes  <out>/figures/*.png,  <out>/tables/*.csv  and  <out>/summary.md  (the key tables, ready to paste).

Questions the outputs answer
  Tier 0   Does overhead follow 1/M^2, and where does it stop?        fig_overhead_vs_M, fig_local_slope, tier0_slopes
           Do curves for different alphabet sizes collapse onto one?   fig_collapse
           How far from optimal are the heuristics?                    fig_heuristic_ratio, tier0_heuristics, tier0_naive_vs_lr
           Is overhead ~ floor_mass / ln 2 ?                           fig_floor_tax, tier0_floor_ratio
           How do speeds compare, and where do they cross over?        fig_runtime, tier0_runtime_crossover
  Tier 1   What does quantization cost on real Urdu, per symbol and as a share of the model's own cost?
                                                                       fig_tier1_overhead, tier1_summary
           Which contexts hurt the heuristics most?                    tier1_worst_contexts

  Tier 2   How does BPE overhead vary with precision and context coverage?   fig_tier2_overhead, fig_tier2_contexts

Cautions built into the numbers
  * Nothing is averaged across families: the grid is a mixture we chose, so a grand mean has no meaning.
  * Overheads are heavy-tailed over random draws, so medians and percentiles are reported, not means.
  * "Optimal" means the threshold quantizer (equal to greedy; the runner cross-checks them on every group).
  * Pairs (same distribution at many M) are not independent, so win/loss counts are descriptive only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LN2 = math.log(2.0)
TOL = 1e-12
BAND_EDGES = [1, 2, 8, 64, np.inf]
BAND_LABELS = ["1-2", "2-8", "8-64", "64+"]            # bands of M / sigma
HEURISTICS = ["naive", "largest_remainder"]
FOCUS = ["zipf(s=1.0)", "dirichlet(alpha=1.0)", "softmax_logits(scale=3.0)",
         "head_tail(head_mass=0.9)", "geometric(r=0.9)", "near_deterministic(dominant=0.999)"]
COLORS = {"naive": "#d95f02", "largest_remainder": "#7570b3", "greedy": "#e7298a", "threshold": "#1b9e77"}


# ------------------------------------------------------------------------------ small helpers

def q(p):
    return lambda s: s.quantile(p)


def save(fig, out: Path, name: str, formats):
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(out / "figures" / f"{name}.{fmt}", dpi=150)
    plt.close(fig)
    print(f"  figure  {name}")


def save_table(df: pd.DataFrame, out: Path, name: str, index=False):
    (out / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tables" / f"{name}.csv", index=index)
    print(f"  table   {name}  ({len(df)} rows)")


def md_table(df: pd.DataFrame) -> str:
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [" ".join(str(x) for x in c if str(x) != "") for c in d.columns]
    named = any(n is not None for n in d.index.names)
    d = d.reset_index(drop=not named)                       # keep meaningful indices (pivots), drop plain row numbers

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if pd.isna(v) else f"{v:.3g}"
        return str(v)

    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "|".join("---" for _ in d.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def make_label(family: str, params: str) -> str:
    p = json.loads(params) if isinstance(params, str) else {}
    return family + ("(" + ",".join(f"{k}={v}" for k, v in sorted(p.items())) + ")" if p else "")


def set_log2_axis(ax, which="x"):
    (ax.set_xscale if which == "x" else ax.set_yscale)("log", base=2 if which == "x" else 10)


# ------------------------------------------------------------------------------ Tier 0

def load_tier0(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    bad = int(df["error"].notna().sum())
    if bad:
        print(f"  WARNING: {bad} error rows in {path.name}; they are excluded")
    df = df[df["error"].isna()].copy()
    for c in ("overhead_bits", "floor_mass", "runtime_ms"):
        df[c] = pd.to_numeric(df[c])
    uniq = df[["family", "params"]].drop_duplicates().copy()
    uniq["label"] = [make_label(f, p) for f, p in zip(uniq["family"], uniq["params"])]
    df = df.merge(uniq, on=["family", "params"])
    df["ratio"] = df["M"] / df["sigma"]
    df["band"] = pd.cut(df["ratio"], BAND_EDGES, labels=BAND_LABELS, right=False)
    return df


def optimal_name(df: pd.DataFrame) -> str:
    for n in ("threshold", "greedy"):
        if n in set(df["quantizer"]):
            return n
    raise SystemExit("need threshold or greedy rows to define the optimum")


def fig_overhead_vs_M(opt, sigma, out, fmts):
    d = opt[opt["sigma"] == sigma]
    if d.empty:
        raise SystemExit(f"no rows with sigma = {sigma}; available: {sorted(int(x) for x in opt['sigma'].unique())}")
    fams = sorted(d["family"].unique())
    ncol = 4
    nrow = math.ceil(len(fams) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.5 * nrow), squeeze=False)
    for ax, fam in zip(axes.ravel(), fams):
        first = None
        for lab, g in d[d["family"] == fam].groupby("label"):
            st = g.groupby("M")["overhead_bits"].agg(med="median", lo=q(0.05), hi=q(0.95))
            st = st[st["med"] > 0]
            if st.empty:
                continue
            ax.plot(st.index, st["med"], marker="o", ms=3, label=lab.replace(fam, "").strip("()") or fam)
            if g["index"].nunique() > 1:
                lo = st["lo"].where(st["lo"] > 0)
                ax.fill_between(st.index, lo, st["hi"], alpha=0.15)
            first = first if first is not None else st
        if first is None:
            ax.text(0.5, 0.5, "overhead is exactly 0\nat every M", ha="center", va="center", transform=ax.transAxes)
        else:
            x0 = first.index[len(first) // 2]
            y0 = first.loc[x0, "med"]
            xs = np.array([first.index.min(), first.index.max()], dtype=float)
            for k, ls in ((1, ":"), (2, "--")):
                ax.plot(xs, y0 * (xs / x0) ** (-k), ls, color="gray", lw=1, label=f"slope -{k}")
            set_log2_axis(ax, "x"); ax.set_yscale("log")
            ax.legend(fontsize=6)
        ax.set_title(fam, fontsize=10)
        ax.set_xlabel("M"); ax.set_ylabel("bits / symbol")
    for ax in axes.ravel()[len(fams):]:
        ax.axis("off")
    fig.suptitle(f"Overhead of the optimal quantizer vs M  (sigma = {sigma}; median, 5-95% band)")
    save(fig, out, "fig_overhead_vs_M", fmts)


def fig_collapse(opt, out, fmts):
    labels = [l for l in FOCUS[:4] if l in set(opt["label"])]
    if not labels:
        return
    fig, axes = plt.subplots(1, len(labels), figsize=(4.3 * len(labels), 3.6), squeeze=False)
    for ax, lab in zip(axes[0], labels):
        for sg, g in opt[opt["label"] == lab].groupby("sigma"):
            st = g.groupby("M")["overhead_bits"].median()
            st = st[st > 0]
            ax.plot(st.index / sg, st.values, marker="o", ms=3, label=f"sigma={sg}")
        set_log2_axis(ax, "x"); ax.set_yscale("log")
        ax.set_title(lab, fontsize=9); ax.set_xlabel("M / sigma"); ax.set_ylabel("bits / symbol"); ax.legend(fontsize=7)
    fig.suptitle("Do curves for different alphabet sizes collapse when plotted against M / sigma?")
    save(fig, out, "fig_collapse", fmts)


def local_slopes(opt, sigma):
    """Slope of the median overhead curve between consecutive doublings of M (positive = overhead falls)."""
    rows = []
    d = opt[opt["sigma"] == sigma]
    for lab, g in d.groupby("label"):
        st = g.groupby("M")["overhead_bits"].median().sort_index()
        Ms = st.index.to_list()
        for a, b in zip(Ms[:-1], Ms[1:]):
            if b == 2 * a and st[a] > 0 and st[b] > 0:
                rows.append((lab, a / sigma, math.log2(st[a] / st[b])))
    return pd.DataFrame(rows, columns=["label", "M_over_sigma", "slope"])


def fig_local_slope(opt, sigma, out, fmts):
    ls = local_slopes(opt, sigma)
    if ls.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for lab, g in ls.groupby("label"):
        if lab in FOCUS:
            ax.plot(g["M_over_sigma"], g["slope"], marker="o", ms=3, label=lab)
    ax.axhline(1, color="gray", ls=":"); ax.axhline(2, color="gray", ls="--")
    ax.set_ylim(0, 4)                                   # single discrete jumps at tiny overheads would otherwise squash the scale
    ax.text(ax.get_xlim()[0], 2.05, " 1/M^2", color="gray", fontsize=8); ax.text(ax.get_xlim()[0], 1.05, " 1/M", color="gray", fontsize=8)
    set_log2_axis(ax, "x")
    ax.set_xlabel("M / sigma"); ax.set_ylabel("local slope  log2(overhead(M) / overhead(2M))")
    ax.set_title(f"Where does the 1/M^2 law start to hold?  (sigma = {sigma}; y clipped to 0-4)"); ax.legend(fontsize=7)
    save(fig, out, "fig_local_slope", fmts)


def table_slopes(opt, rmin, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for (lab, sg), g in opt.groupby(["label", "sigma"]):
        pv = g.pivot_table(index="index", columns="M", values="overhead_bits")
        pv = pv[[m for m in pv.columns if m / sg >= rmin]]
        if pv.shape[1] < 3:
            continue
        xs = np.log2(np.array(pv.columns, dtype=float))
        med = pv.median(axis=0).to_numpy()
        if (med <= 0).any():
            continue
        slope = -np.polyfit(xs, np.log2(med), 1)[0]
        lo = hi = np.nan
        if len(pv) > 1 and n_boot:
            vals = pv.to_numpy()
            bs = []
            for _ in range(n_boot):
                m = np.median(vals[rng.integers(0, len(vals), len(vals))], axis=0)
                if (m > 0).all():
                    bs.append(-np.polyfit(xs, np.log2(m), 1)[0])
            if bs:
                lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append((lab, sg, pv.shape[1], int(pv.columns.min()), slope, lo, hi))
    return pd.DataFrame(rows, columns=["label", "sigma", "n_points", "M_min", "slope", "ci_lo", "ci_hi"])


def heuristic_pairs(df, opt_name):
    opt = df[df["quantizer"] == opt_name][["dist_id", "M", "overhead_bits"]].rename(columns={"overhead_bits": "ov_opt"})
    h = df[df["quantizer"].isin(HEURISTICS)].merge(opt, on=["dist_id", "M"])
    h["gap"] = h["overhead_bits"] - h["ov_opt"]
    h["match"] = h["gap"] <= TOL
    h["ratio"] = np.where(h["ov_opt"] > 1e-12, h["overhead_bits"] / h["ov_opt"], np.nan)
    return h


def table_heuristics(h):
    g = h.groupby(["family", "band", "quantizer"], observed=True)
    t = g.agg(n=("gap", "size"), match_rate=("match", "mean"), median_gap=("gap", "median"),
              p95_gap=("gap", q(0.95)), max_gap=("gap", "max"),
              median_ratio=("ratio", "median"), p95_ratio=("ratio", q(0.95))).reset_index()
    return t


def fig_heuristic_ratio(h, out, fmts):
    import matplotlib.ticker as mt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey="row")
    for row, (stat, title) in enumerate(((0.5, "median"), (0.95, "95th percentile"))):
        for ax, name in zip(axes[row], HEURISTICS):
            for fam, g in h[h["quantizer"] == name].groupby("family"):
                st = g.groupby("band", observed=True)["ratio"].agg(q(stat)).reindex(BAND_LABELS)
                ax.plot(BAND_LABELS, st.values, marker="o", label=fam)
            ax.axhline(1, color="gray", lw=0.8); ax.set_yscale("log")
            for axis in (ax.yaxis,):
                axis.set_major_formatter(mt.FormatStrFormatter("%.2f")); axis.set_minor_formatter(mt.FormatStrFormatter("%.2f"))
            ax.tick_params(axis="y", which="minor", labelsize=6)
            ax.set_title(f"{name}: {title} of overhead / optimal"); ax.set_xlabel("band of M / sigma")
        axes[row][0].set_ylabel("ratio (1 = optimal)")
    axes[0][1].legend(fontsize=7)
    save(fig, out, "fig_heuristic_ratio", fmts)


def table_naive_vs_lr(df):
    w = df[df["quantizer"].isin(HEURISTICS)].pivot_table(index=["dist_id", "family", "band", "M"], columns="quantizer",
                                                         values="overhead_bits", observed=True).reset_index()
    w = w.dropna(subset=HEURISTICS)
    d = w["largest_remainder"] - w["naive"]
    w["outcome"] = np.where(d < -TOL, "LR better", np.where(d > TOL, "naive better", "tie"))
    t = w.groupby(["family", "band", "outcome"], observed=True).size().unstack(fill_value=0)
    for c in ("LR better", "naive better", "tie"):
        if c not in t:
            t[c] = 0
    t["n"] = t[["LR better", "naive better", "tie"]].sum(axis=1)
    t["frac_LR_better"] = t["LR better"] / t["n"]
    t["frac_naive_better"] = t["naive better"] / t["n"]
    return t.reset_index()[["family", "band", "n", "LR better", "naive better", "tie", "frac_LR_better", "frac_naive_better"]]


def fig_floor_tax(opt, out, fmts):
    d = opt[(opt["floor_mass"] > 0) & (opt["overhead_bits"] > 0)].copy()
    d["tax"] = d["floor_mass"] / LN2
    if d.empty:
        return None
    if len(d) > 30000:
        d = d.sample(30000, random_state=0)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for b in BAND_LABELS:
        s = d[d["band"] == b]
        ax.scatter(s["tax"], s["overhead_bits"], s=3, alpha=0.4, label=f"M/sigma {b}")
    lim = [d["tax"].min(), d["tax"].max()]
    ax.plot(lim, lim, "k--", lw=1, label="overhead = floor_mass / ln 2")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("floor mass / ln 2"); ax.set_ylabel("overhead of the optimal quantizer (bits)"); ax.legend(fontsize=7, markerscale=3)
    ax.set_title("Is overhead  ~  floor mass / ln 2 ?")
    save(fig, out, "fig_floor_tax", fmts)


def table_floor_ratio(opt):
    d = opt[(opt["floor_mass"] > 0) & (opt["overhead_bits"] > 0)].copy()
    d["r"] = d["overhead_bits"] * LN2 / d["floor_mass"]
    return d.groupby("band", observed=True)["r"].agg(n="size", median="median", p5=q(0.05), p95=q(0.95)).reset_index()


def fig_runtime(df, sigma, runtime_M, out, fmts):
    rt = df.groupby(["quantizer", "sigma", "M"])["runtime_ms"].median().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, g in rt[rt["sigma"] == sigma].groupby("quantizer"):
        axes[0].plot(g["M"], g["runtime_ms"], marker="o", ms=3, label=name, color=COLORS.get(name))
    axes[0].set_title(f"runtime vs M  (sigma = {sigma})"); axes[0].set_xlabel("M")
    for name, g in rt[rt["M"] == runtime_M].groupby("quantizer"):
        axes[1].plot(g["sigma"], g["runtime_ms"], marker="o", ms=4, label=name, color=COLORS.get(name))
    axes[1].set_title(f"runtime vs sigma  (M = {runtime_M})"); axes[1].set_xlabel("sigma")
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylabel("median ms per call"); ax.legend(fontsize=8)
    fig.suptitle("Median over all distributions; includes the quantizers' own validation; pure Python")
    save(fig, out, "fig_runtime", fmts)


def table_crossover(df):
    """From which M on is threshold faster than greedy at every M where both ran (median runtimes)?"""
    rt = df.groupby(["sigma", "M", "quantizer"])["runtime_ms"].median().unstack()
    rows = []
    for sg, g in rt.groupby(level="sigma"):
        g = g.droplevel("sigma")
        if not {"greedy", "threshold"} <= set(g.columns):
            continue
        both = g.dropna(subset=["greedy", "threshold"]).sort_index()
        faster = (both["threshold"] < both["greedy"]).to_numpy()
        start = np.nan
        for i in range(len(faster)):
            if faster[i:].all():
                start = int(both.index[i])
                break
        last = both.iloc[-1] if len(both) else None
        rows.append((int(sg), start, int(both.index.max()) if len(both) else np.nan,
                     (last["greedy"] / last["threshold"]) if last is not None else np.nan))
    return pd.DataFrame(rows, columns=["sigma", "threshold_always_faster_from_M", "largest_M_both_ran",
                                       "greedy_over_threshold_at_that_M"])


def table_zero_fraction(opt):
    t = opt.assign(zero=opt["overhead_bits"] <= 0).groupby("label")["zero"].mean().reset_index(name="frac_exactly_zero")
    return t[t["frac_exactly_zero"] > 0]


def analyse_tier0(path, out, fmts, args):
    print(f"Tier 0: {path}")
    df = load_tier0(path)
    optn = optimal_name(df)
    opt = df[df["quantizer"] == optn]
    sigmas = sorted(int(s) for s in df["sigma"].unique())
    sigma = args.sigma or (256 if 256 in sigmas else sigmas[-1])
    Ms = sorted(int(m) for m in df["M"].unique())
    runtime_M = args.runtime_M or (65536 if 65536 in Ms else Ms[len(Ms) // 2])
    print(f"  {len(df):,} rows, sigma in {sigmas}, optimum = '{optn}', figures use sigma = {sigma}")

    fig_overhead_vs_M(opt, sigma, out, fmts)
    fig_collapse(opt, out, fmts)
    fig_local_slope(opt, sigma, out, fmts)
    sl = table_slopes(opt, args.slope_min_ratio, args.n_boot)
    save_table(sl, out, "tier0_slopes")
    h = heuristic_pairs(df, optn)
    th = table_heuristics(h)
    save_table(th, out, "tier0_heuristics")
    fig_heuristic_ratio(h, out, fmts)
    nl = table_naive_vs_lr(df)
    save_table(nl, out, "tier0_naive_vs_lr")
    fig_floor_tax(opt, out, fmts)
    fr = table_floor_ratio(opt)
    save_table(fr, out, "tier0_floor_ratio")
    fig_runtime(df, sigma, runtime_M, out, fmts)
    co = table_crossover(df)
    save_table(co, out, "tier0_runtime_crossover")
    zf = table_zero_fraction(opt)
    save_table(zf, out, "tier0_zero_fraction")

    md = ["## Tier 0 (synthetic distributions)", "",
          f"Rows: {len(df):,}. Optimum = `{optn}`. Alphabet sizes: {sigmas}. Bands are M / sigma.", "",
          f"### Fitted slope of log2(overhead) vs log2(M) for M/sigma >= {args.slope_min_ratio} (sigma = {sigma})",
          "A slope of 2 means overhead ~ 1/M^2; 1 means ~ 1/M (the floor-dominated regime). CI: bootstrap over draws.", "",
          md_table(sl[sl["sigma"] == sigma].drop(columns=["sigma"])), "",
          "### Overhead / (floor mass / ln 2) for the optimal quantizer, by band", "", md_table(fr), "",
          "### Median (overhead / optimal) of each heuristic, by family and band",
          "Only counted where the optimum is above 1e-12 bits.", ""]
    piv = th.pivot_table(index="family", columns=["quantizer", "band"], values="median_ratio", observed=True)
    md += [md_table(piv), "", "### Share of cases where each heuristic exactly matches the optimum", ""]
    pm = th.pivot_table(index="family", columns=["quantizer", "band"], values="match_rate", observed=True)
    md += [md_table(pm), "", "### naive vs largest remainder (descriptive; pairs are not independent)", "",
           md_table(nl.groupby("band", observed=True)[["n", "LR better", "naive better", "tie"]].sum().reset_index()), "",
           "### Runtime crossover (median over all distributions)", "", md_table(co), ""]
    return md


# ------------------------------------------------------------------------------ Tier 1

def load_tier1(path: Path):
    t = pd.read_csv(path)
    bad = int(t["error"].notna().sum())
    if bad:
        print(f"  WARNING: {bad} error rows in {path.name}; they are excluded")
    t = t[t["error"].isna()].copy()
    for c in ("overhead_bits", "excess_bits_total", "floor_mass", "weight", "excess_rare_bits", "excess_common_bits", "n_rare_obs"):
        if c in t:                                       # the last three exist only in results made after the diagnostic was added
            t[c] = pd.to_numeric(t[c])
    models = pd.read_csv(Path(str(path)[:-4] + ".models.csv"))
    return t, models


def tier1_summary(t, models):
    g = t.assign(w_ov=t["weight"] * t["overhead_bits"], w_fm=t["weight"] * t["floor_mass"])
    has_split = {"excess_rare_bits", "excess_common_bits", "n_rare_obs"} <= set(t.columns)
    spec = dict(w=("weight", "sum"), w_ov=("w_ov", "sum"), ex=("excess_bits_total", "sum"),
                w_fm=("w_fm", "sum"), n_ctx=("context_id", "nunique"))
    if has_split:
        spec.update(rare=("excess_rare_bits", "sum"), common=("excess_common_bits", "sum"), nrare=("n_rare_obs", "sum"))
    a = g.groupby(["order", "M", "quantizer"]).agg(**spec).reset_index()
    a["overhead_bits"] = a["w_ov"] / a["w"]
    a["realized_excess_bits"] = a["ex"] / a["w"]
    a["floor_mass"] = a["w_fm"] / a["w"]
    cols_extra = []
    if has_split:
        a["realized_from_clamped"] = a["rare"] / a["w"]
        a["realized_from_others"] = a["common"] / a["w"]
        a["share_positions_clamped"] = a["nrare"] / a["w"]
        cols_extra = ["realized_from_clamped", "realized_from_others", "share_positions_clamped"]
    a = a.merge(models[["order", "test_cross_entropy", "coverage"]], on="order")
    a["pct_of_model_cost"] = 100 * a["overhead_bits"] / a["test_cross_entropy"]
    a["overhead_over_floor_tax"] = a["overhead_bits"] * LN2 / a["floor_mass"].where(a["floor_mass"] > 0)
    return a[["order", "M", "quantizer", "n_ctx", "coverage", "overhead_bits", "realized_excess_bits", *cols_extra,
              "floor_mass", "pct_of_model_cost", "overhead_over_floor_tax", "test_cross_entropy"]]


def fig_tier1(s, out, fmts):
    optn = "threshold" if "threshold" in set(s["quantizer"]) else "greedy"
    orders = sorted(s["order"].unique())
    styles = dict(zip(orders, ["-", "--", ":", "-."]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for order in orders:
        for name in [optn] + HEURISTICS:
            g = s[(s["order"] == order) & (s["quantizer"] == name)]
            if g.empty:
                continue
            axes[0].plot(g["M"], g["overhead_bits"], styles[order], marker="o", ms=3, color=COLORS.get(name),
                         label=f"{'optimal' if name == optn else name}, order {order}")
        g = s[(s["order"] == order) & (s["quantizer"] == optn)]
        axes[1].plot(g["M"], g["pct_of_model_cost"], styles[order], marker="o", ms=3, label=f"order {order}")
        ok = g[g["floor_mass"] > 0]
        axes[2].plot(ok["M"], ok["overhead_over_floor_tax"], styles[order], marker="o", ms=3, label=f"order {order}")
    axes[0].set_title("expected overhead (bits / character)")
    axes[1].axhline(1, color="gray", lw=0.8); axes[1].set_title("optimal overhead as % of the model's own cost")
    axes[2].axhline(1, color="gray", lw=0.8); axes[2].set_title("optimal overhead / (floor mass / ln 2)")
    for ax in axes:
        set_log2_axis(ax, "x"); ax.set_xlabel("M"); ax.legend(fontsize=7)
    axes[0].set_yscale("log"); axes[1].set_yscale("log")
    save(fig, out, "fig_tier1_overhead", fmts)


def fig_tier1_heuristics(s, out, fmts):
    optn = "threshold" if "threshold" in set(s["quantizer"]) else "greedy"
    orders = sorted(s["order"].unique())
    styles = dict(zip(orders, ["-", "--", ":", "-."]))
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for order in orders:
        o = s[(s["order"] == order) & (s["quantizer"] == optn)].set_index("M")["overhead_bits"]
        for name in HEURISTICS:
            h = s[(s["order"] == order) & (s["quantizer"] == name)].set_index("M")["overhead_bits"]
            r = (h / o).dropna()
            if len(r):
                ax.plot(r.index, r.values, styles[order], marker="o", ms=3, color=COLORS[name], label=f"{name}, order {order}")
    ax.axhline(1, color="gray", lw=0.8)
    set_log2_axis(ax, "x"); ax.set_xlabel("M"); ax.set_ylabel("expected overhead / optimal  (1 = optimal)")
    ax.set_title("Heuristics on real Urdu contexts"); ax.legend(fontsize=7)
    save(fig, out, "fig_tier1_heuristics", fmts)


def tier1_worst(t, worst_M, optn_pref="threshold", top=10):
    optn = optn_pref if optn_pref in set(t["quantizer"]) else "greedy"
    Ms = np.array(sorted(t["M"].unique()), dtype=float)
    M = int(Ms[np.argmin(np.abs(np.log2(Ms) - math.log2(worst_M)))])
    d = t[t["M"] == M]
    opt = d[d["quantizer"] == optn][["order", "context_id", "overhead_bits"]].rename(columns={"overhead_bits": "ov_opt"})
    rows = []
    for name in HEURISTICS:
        h = d[d["quantizer"] == name].merge(opt, on=["order", "context_id"])
        h["gap"] = h["overhead_bits"] - h["ov_opt"]
        h["weighted_gap"] = h["weight"] * h["gap"]
        for order, g in h.groupby("order"):
            rows.append(g.nlargest(top, "weighted_gap").assign(heuristic=name, M_used=M))
    cols = ["order", "heuristic", "M_used", "context_id", "weight", "ov_opt", "overhead_bits", "gap", "weighted_gap"]
    out = pd.concat(rows)[cols].rename(columns={"overhead_bits": "ov_heuristic"}) if rows else pd.DataFrame(columns=cols)
    return out, M


def analyse_tier1(path, out, fmts, args):
    print(f"Tier 1: {path}")
    t, models = load_tier1(path)
    s = tier1_summary(t, models)
    save_table(s, out, "tier1_summary")
    fig_tier1(s, out, fmts)
    fig_tier1_heuristics(s, out, fmts)
    worst, M = tier1_worst(t, args.worst_M)
    save_table(worst, out, "tier1_worst_contexts")
    optn = "threshold" if "threshold" in set(s["quantizer"]) else "greedy"
    wide = s.pivot_table(index=["order", "M"], columns="quantizer", values="overhead_bits")
    wide = wide[[c for c in (optn, "largest_remainder", "naive") if c in wide.columns]]
    for name, short in (("largest_remainder", "lr_over_opt"), ("naive", "naive_over_opt")):
        if name in wide:
            wide[short] = wide[name] / wide[optn]
    keep = [c for c in ("pct_of_model_cost", "floor_mass", "overhead_over_floor_tax", "realized_excess_bits",
                        "realized_from_clamped", "realized_from_others", "share_positions_clamped") if c in s.columns]
    pct = s[s["quantizer"] == optn].set_index(["order", "M"])[keep]
    summ = wide.join(pct).reset_index()
    smallest = {int(o): int(g.loc[g["pct_of_model_cost"] < 1, "M"].min()) if (g["pct_of_model_cost"] < 1).any() else None
                for o, g in s[s["quantizer"] == optn].groupby("order")}
    md = ["## Tier 1 (real Urdu character n-grams)", "",
          "Expected overhead in bits per character, weighted by how often each test context occurs. "
          "`pct_of_model_cost` is the optimal overhead as a share of the model's own cross-entropy.", "",
          "Models (cross-entropy in bits per symbol, share of test positions covered by the quantized contexts):", "",
          md_table(models[["order", "tune_cross_entropy", "test_cross_entropy", "distinct_test_contexts", "quantized_contexts", "coverage"]]), "",
          md_table(summ), "",
          f"Smallest M with optimal overhead below 1% of the model's cost, per order: {smallest}", "",
          f"Worst contexts for each heuristic at M = {M} are in tables/tier1_worst_contexts.csv.", ""]
    return md


# ------------------------------------------------------------------------------ Tier 2

def load_tier2(path):
    from run.run_tier2 import summarize

    t = pd.read_csv(path, dtype={"context_id": "Int64", "error": "string"})
    if t.empty or not t["tier"].eq(2).all() or t["error"].notna().any():
        raise ValueError("Tier 2 requires a nonempty run without error rows")
    keys = ["order", "M", "quantizer"]
    if t.duplicated(keys + ["context_id"]).any():
        raise ValueError("duplicate Tier 2 context measurements")
    if not t["context_id"].isna().equals(t["order"].eq(0)):
        raise ValueError("expected token IDs only for conditional distributions")
    if 0 not in t["order"].values or not t["order"].isin([0, 1]).all():
        raise ValueError("expected Tier 2 unigram rows and optional bigrams")
    sizes = t.groupby(keys).size()
    contexts = t.drop_duplicates(["order", "context_id"])
    for order, group in contexts.groupby("order"):
        if not sizes.loc[order].index.equals(sizes.loc[0].index) or not sizes.loc[order].eq(len(group)).all():
            raise ValueError("incomplete Tier 2 context group")
    n_test = int(contexts.loc[contexts["order"] == 0, "weight"].item())
    if not np.allclose(t["coverage"], t["weight"] / n_test):
        raise ValueError("inconsistent Tier 2 coverage")
    t["error"] = t["error"].fillna("")
    s = pd.DataFrame(summarize(t.to_dict("records"), n_test))
    s["bits"] = np.log2(s["M"]).astype(int)
    return t, s.sort_values(["order", "bits", "quantizer"])


def fig_tier2(s, out, fmts):
    orders = list(s.groupby("order"))
    fig, axes = plt.subplots(1, len(orders), figsize=(6 * len(orders), 4.4), squeeze=False, sharey=True)
    for ax, (order, group) in zip(axes[0], orders):
        for name, g in group.groupby("quantizer"):
            if name == "greedy" and "threshold" in set(group["quantizer"]):
                continue
            ax.plot(g["bits"], g["overhead_bits"], marker="o", ms=4, color=COLORS[name],
                    label=name.replace("_", " "))
        model = "Unigram" if order == 0 else "Selected bigrams"
        ax.set_title(f"{model} · {group['coverage'].iloc[0]:.1%} of test positions")
        ax.set_xticks(sorted(group["bits"].unique()))
        ax.set_xlabel("Precision (bits)")
        ax.set_ylabel("Expected overhead (bits per token)")
        if s["overhead_bits"].min() > 0:
            ax.set_yscale("log")
        ax.grid(alpha=.22)
        ax.legend()
    save(fig, out, "fig_tier2_overhead", fmts)


def fig_tier2_cost(selected, name, out, fmts):
    fig, (cost, floor) = plt.subplots(1, 2, figsize=(11, 4.2))
    for order, g in selected.groupby("order"):
        label = "Unigram" if order == 0 else f"Selected bigrams ({g['coverage'].iloc[0]:.1%} coverage)"
        cost.plot(g["bits"], g["pct_of_model_cost"], marker="o", ms=4, label=label)
        floor.plot(g["bits"], 100 * g["floor_mass"], marker="o", ms=4, label=label)
    cost.axhline(1, color="gray", ls="--", lw=1, label="1% of model cost")
    cost.set_title(f"Expected overhead · {name}")
    cost.set_ylabel("Share of test cross-entropy (%)")
    floor.set_title("Extra probability assigned below one tick")
    floor.set_ylabel("Share of total probability (%)")
    for ax, column in ((cost, "pct_of_model_cost"), (floor, "floor_mass")):
        if selected[column].min() > 0:
            ax.set_yscale("log")
        ax.set_xticks(sorted(selected["bits"].unique()))
        ax.set_xlabel("Precision (bits)")
        ax.grid(alpha=.22)
        ax.legend(fontsize=8)
    save(fig, out, "fig_tier2_cost", fmts)


def tier2_prefixes(t, name):
    # Preserve training rank from the runner, including its token-ID tie break.
    g = t[(t["order"] == 1) & (t["quantizer"] == name)].copy()
    g["rank"] = pd.factorize(g["context_id"])[0] + 1
    g = g.sort_values(["M", "rank"])
    g["weighted"] = g["weight"] * g["overhead_bits"]
    totals = g.groupby("M")[["weight", "coverage", "weighted"]].cumsum()
    g["prefix_coverage"] = totals["coverage"]
    g["prefix_overhead"] = totals["weighted"] / totals["weight"].replace(0, np.nan)
    return g[["rank", "context_id", "train_count", "weight", "M", "quantizer",
              "overhead_bits", "prefix_coverage", "prefix_overhead"]]


def fig_tier2_prefixes(prefixes, out, fmts):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    first = prefixes.drop_duplicates("rank")
    left.plot(first["rank"], 100 * first["prefix_coverage"], color="#23649a", marker="." if len(first) < 10 else None)
    left.set_ylabel("Test positions covered (%)")
    left.set_ylim(bottom=0)
    left.set_title("Cumulative coverage")
    Ms = sorted(prefixes["M"].unique())
    for M in Ms[:3]:
        g = prefixes[prefixes["M"] == M]
        right.plot(g["rank"], g["prefix_overhead"], label=f"{int(math.log2(M))} bits",
                   marker="." if len(first) < 10 else None)
    right.set_ylabel("Expected overhead (bits per token)")
    right.set_title(f"Weighted overhead · {first['quantizer'].iloc[0]}")
    right.legend()
    for ax in (left, right):
        ax.set_xlabel("Number of contexts in training frequency order")
        if len(first) < 10:
            ax.set_xticks(first["rank"])
        ax.grid(alpha=.22)
    save(fig, out, "fig_tier2_contexts", fmts)


def analyse_tier2(path, out, fmts):
    print(f"Tier 2: {path}")
    t, s = load_tier2(path)
    save_table(s, out, "tier2_summary")
    fig_tier2(s, out, fmts)
    names = set(s["quantizer"])
    name = next(q for q in ("threshold", "greedy", *HEURISTICS) if q in names)
    selected = s[s["quantizer"] == name]
    fig_tier2_cost(selected, name, out, fmts)
    md = ["## Tier 2 (Urdu BPE tokens)", "",
          f"The vocabulary contains {int(t['sigma'].iloc[0]):,} tokens. "
          "Order 0 covers the full test stream. Order 1 uses selected training contexts only. "
          "All averages are weighted by test positions within each order.", ""]
    for order, group in selected.groupby("order"):
        n = t.loc[t["order"] == order, "context_id"].nunique()
        model = "Unigram" if order == 0 else f"Bigram ({n} contexts)"
        first = group.iloc[0]
        md.extend([f"### {model}", "",
                   f"Coverage is {first['coverage']:.2%}. Test cross-entropy is "
                   f"{first['test_cross_entropy']:.4f} bits per token.", ""])
        under = group[group["pct_of_model_cost"] < 1]
        if not under.empty:
            md.extend([f"At {int(under.iloc[0]['bits'])} bits, {name} first falls below 1% "
                       "of cross-entropy among the tested precisions.", ""])
        wide = s[s["order"] == order].pivot(index="bits", columns="quantizer", values="overhead_bits")
        detail = group.set_index("bits")[["pct_of_model_cost", "realized_excess_bits", "floor_mass"]]
        md.extend(["Quantizer columns give expected bits of overhead per token. "
                   f"The last three columns describe {name}.", "", md_table(wide.join(detail)), ""])
    prefixes = tier2_prefixes(t, name)
    if not prefixes.empty:
        save_table(prefixes, out, "tier2_contexts")
        fig_tier2_prefixes(prefixes, out, fmts)
        ranks = [1, 5, 10, 25, 50, prefixes["rank"].max()]
        sample = prefixes[prefixes["rank"].isin(ranks)]
        view = sample.pivot(index=["rank", "prefix_coverage"], columns="M", values="prefix_overhead")
        view.columns = [f"{int(math.log2(M))} bits" for M in view.columns]
        md.extend(["### Effect of expanding the context set", "",
                   f"Each row gives test coverage and {name} overhead in bits per token "
                   "for the most frequent training contexts through that rank.", "",
                   md_table(view), ""])
    return md


# ------------------------------------------------------------------------------ main

def analyse_tier3(path, out, fmts):
    t = pd.read_csv(path)
    if t.empty or not t.tier.eq(3).all() or t.error.notna().any():
        raise ValueError("Tier 3 requires a nonempty run with no errors")
    keys = ["bits", "quantizer"]
    n = t.context_id.nunique()
    if t.duplicated(keys + ["context_id"]).any() or not t.groupby(keys).size().eq(n).all():
        raise ValueError("missing or duplicate Tier 3 context measurements")
    if t.sigma.nunique() != 1 or t.model.nunique() > 1:
        raise ValueError("Tier 3 models must be analysed separately")
    s = t.groupby(keys).agg(
        contexts=("context_id", "size"), mean_kl=("overhead_bits", "mean"),
        median_kl=("overhead_bits", "median"), p10=("overhead_bits", q(.1)),
        p90=("overhead_bits", q(.9)), floor_mass=("floor_mass", "mean"),
        observed=("realized_excess_bits", "count"), realized=("realized_excess_bits", "mean")
    ).reset_index()
    save_table(s, out, "tier3_summary")
    contexts = t.drop_duplicates("context_id")
    save_table(contexts[["context_id", "doc", "pos", "target", "model_bits", "top20_mass"]],
               out, "tier3_contexts")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, g in s.groupby("quantizer"):
        ax.plot(g.bits, g.mean_kl, marker="o" if name != "greedy" else "s",
                ms=9 if name == "greedy" else 5, color=COLORS[name], label=name.replace("_", " "))
    ax.set_xticks(sorted(s.bits.unique()))
    ax.set(xlabel="Table precision (bits)", ylabel="Mean KL (bits per token)",
           title=f"Next-token probabilities across {n} contexts")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, out, "fig_tier3_overhead", fmts)
    return ["## Tier 3 (neural next-token probabilities)", "",
            f"{n} equally weighted contexts with {int(t.sigma.iloc[0]):,} outputs each. "
            f"Mean top-20 mass was {contexts.top20_mass.mean():.2%}.", "",
            "KL is expected overhead in bits per token. The percentiles describe variation "
            "across contexts. Realized excess uses only positions with observed next tokens.", "",
            md_table(s), ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier0", type=Path)
    ap.add_argument("--tier1", type=Path)
    ap.add_argument("--tier2", type=Path)
    ap.add_argument("--tier3", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    ap.add_argument("--sigma", type=int, help="alphabet size used for the single-sigma figures (default 256 if present)")
    ap.add_argument("--runtime-M", type=int, help="M used for the runtime-vs-sigma panel")
    ap.add_argument("--slope-min-ratio", type=float, default=32, help="fit slopes only where M / sigma >= this")
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap resamples for slope intervals (0 = skip)")
    ap.add_argument("--worst-M", type=int, default=4096, help="M for the worst-contexts table (nearest available)")
    ap.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    args = ap.parse_args()
    if not (args.tier0 or args.tier1 or args.tier2 or args.tier3):
        ap.error("give at least one of --tier0, --tier1, --tier2, --tier3")

    args.out.mkdir(parents=True, exist_ok=True)
    md = ["# Analysis summary", "", "Generated by analyze.py. Medians and percentiles, never grand means across families.", ""]
    if args.tier0:
        md += analyse_tier0(args.tier0, args.out, args.formats, args)
    if args.tier1:
        md += analyse_tier1(args.tier1, args.out, args.formats, args)
    if args.tier2:
        md += analyse_tier2(args.tier2, args.out, args.formats)
    if args.tier3:
        md += analyse_tier3(args.tier3, args.out, args.formats)
    (args.out / "summary.md").write_text("\n".join(md))
    print(f"\nwrote {args.out / 'summary.md'}")


if __name__ == "__main__":
    main()
