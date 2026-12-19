# Optimal Probability Quantization for Arithmetic Coding

DAA semester project. Applied to Urdu text.

## The problem

An arithmetic coder works with integers: the range is split into `M = 2^k` ticks and each symbol
gets a whole number of them. A model, however, produces real probabilities `p`.

**Given** a probability vector `p` (length σ) and a total `M ≥ σ`, **find** integers `f_i ≥ 1` with
`Σ f_i = M` that minimize the extra cost of coding with `f/M` instead of `p`:

```
overhead = KL(p ‖ f/M)   bits per symbol
```

Conventions used everywhere: `M` is a power of two, every symbol keeps at least one tick
(including `p_i = 0`), and ties are broken deterministically (lowest index), so a decoder can rebuild
the identical table.

## What the project should do

1. Implement several quantizers and prove which one is optimal.
2. Measure how overhead behaves as a function of `M`, `σ` and the shape of `p`.
3. Compare speed: one-tick-at-a-time greedy vs. a threshold (Lagrange) method.
4. Evaluate on real Urdu distributions: character n-grams, token statistics from a 50k BPE vocabulary.

## Status

| Component | Status |
|---|---|
| Quantizers: naive, largest remainder, greedy (heap), threshold (Lagrange), brute-force oracle | done, tested |
| Tier 0: synthetic distributions + runner (full run: 34,275 groups, 0 errors) | done |
| Tier 1: Urdu character n-grams (`run_tier1.py`), run on val.txt / test.txt, orders 1-2 | done |
| `sample_train.py` and `--train` option (count on a sample of the big train file) | written, tested on synthetic data only |
| `diagnose_tier1.py`: splits the realized excess (clamped vs other symbols) and shows where the heuristics lose, with tick tables | written, tested on synthetic data only; not yet run on the real files |
| `analyze.py`: figures and tables for both tiers | written, tested on small data; not yet run on the full results |
| Tier 2: token-level statistics (50k BPE) | not started |
| Theory write-up, end-to-end coder round trip, literature check, report | not started |

## Layout

```
checks.py                  validators (distribution, quantizer contract)
quantizers.py              naive, largest_remainder, greedy, threshold
runner_core.py             quantizer registry, overhead measurement, run_group()  (shared by the runners)
distributions/synthetic.py Tier 0 generators, DEFAULT_GRID, iter_distributions()
run_tier0.py               Tier 0 runner  -> results/<label>.csv
urdu_text.py               corpus loading, document-level split, alphabet, encoding
ngram.py                   interpolated Witten-Bell character n-gram
run_tier1.py               Tier 1 runner  -> results/<label>.csv, .models.csv
sample_train.py            random document sample of a huge file, with exact-overlap filtering
diagnose_tier1.py          why is realized excess negative? where do the heuristics lose? (prints and writes <label>.md)
analyze.py                 figures, tables and summary.md from the results files
tests/                     pytest suite
results/                   generated (not committed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install pytest numpy pandas matplotlib     # Tier 0 and the quantizers need only the standard library
```

## Run

```bash
python -m pytest                                              # from the project root

# Tier 0
python run_tier0.py --preset quick                            # ~10 s
python run_tier0.py --preset full --label tier0_full_seed0    # ~35 min; add --resume after a crash

# Tier 1 (documents separated by <|endoftext|>)
python run_tier1.py --val data/val.txt --test data/test.txt   # ~2 min

# optional: count on a random sample of the big file instead of val.txt (start with 50 MB; RAM use is roughly 40 MB per million characters)
python sample_train.py --train data/train.txt --out data/train_sample.txt --max-mb 50 --exclude data/val.txt data/test.txt
python run_tier1.py --val data/val.txt --test data/test.txt --train data/train_sample.txt --label tier1_train

# diagnostic: realized-excess split and the heuristics' tick tables (about 1-2 min)
python diagnose_tier1.py --val data/val.txt --test data/test.txt --order 2 --M 1024 4096 65536

# analysis
python analyze.py --tier0 results/tier0_full_seed0.csv --tier1 results/tier1.csv --out results/analysis
```

Results are CSV (one row per distribution or context, M and quantizer) plus a `.meta.json` recording
arguments, git commit and Python version. `analyze.py` writes `figures/`, `tables/` and `summary.md`.

## Known limitations

- `runtime_ms` includes the quantizers' internal validation; compare quantizers with each other, not with outside benchmarks.
- Greedy is O(M log σ) and is not run above M = 2^18; threshold gives identical output, so overhead data is unaffected.
- Everything is pure Python, so speed comparisons are only fair within this codebase.
- Greedy's optimality is verified against brute force on small cases; the written proof is still to do.
- The overlap filter in `sample_train.py` catches verbatim repeated lines only, not near-duplicates.
- Tier 1 quantizes the most frequent test contexts covering ~99% of positions; the coverage is printed and saved.

## Next steps

See the to-do list in the project notes: analysis on the full results, theory write-up, Tier 2,
end-to-end coder check, literature check, report.