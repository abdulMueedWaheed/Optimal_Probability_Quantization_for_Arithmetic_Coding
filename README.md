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
2. Measure how overhead behaves as a function of `M`, `σ` and the shape of `p`
   (expected: overhead ∝ 1/M², breaking down when the `f ≥ 1` floor dominates).
3. Compare speed: one-tick-at-a-time greedy vs. a threshold (Lagrange) method.
4. Evaluate on real Urdu distributions: character n-grams, token statistics from a 50k BPE vocabulary,
   and optionally a neural LM.

## What it currently does

| Component | Status |
|---|---|
| Quantizers: naive, largest remainder, greedy (heap), threshold (Lagrange) | done, tested |
| Brute-force optimum (test oracle, tiny inputs only) | done |
| Comparison harness (random cases, optimality and determinism checks) | done |
| Tier 0: synthetic distributions (uniform, Zipf, geometric, Dirichlet, softmax, head+tail, dyadic, near-deterministic) | done |
| Experiment runner with resume and built-in cross-checks | done |
| Full Tier 0 run (34,275 groups, 0 errors) | done, **not yet analysed** |
| Tier 1 (Urdu character n-grams), Tier 2 (BPE token statistics) | not started |
| Analysis and plots, theory write-up, report | not started |

## Layout

```
checks.py                  input and output validators (distribution, quantizer contract)
quantizers.py              naive, largest_remainder, greedy, threshold quantizers
utils.py                   shared helpers
distributions/synthetic.py Tier 0 generators, registry, DEFAULT_GRID, iter_distributions()
run_tier0.py               experiment runner -> results/
tests/                     pytest suite (contracts, math, properties, comparisons, distributions, runner)
results/                   <label>.csv and <label>.meta.json (generated, not committed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install pytest          # the quantizers and runner use only the standard library (Python 3.10+)
```

## Run

```bash
python -m pytest                                        # run from the project root
python run_tier0.py --preset quick                      # about 10 s, sanity check
python run_tier0.py --preset full --label full_seed0    # about 35 min
python run_tier0.py --preset full --label full_seed0 --resume   # continue after a crash
```

Useful flags: `--sigmas`, `--kmax` (largest M is 2^kmax), `--instances`, `--seed`, `--quantizers`,
`--greedy-kmax` (greedy is skipped above M = 2^this, default 18), `--timing-repeats`, `--overwrite`.

### Output

`results/<label>.csv`, one row per (distribution, M, quantizer):

`dist_id, family, params, sigma, index, M, quantizer, overhead_bits, n_below_floor, floor_mass, runtime_ms, error`

`results/<label>.meta.json` records the arguments, grid, git commit and Python version.
Every group is also checked on the fly: greedy must equal threshold, and no quantizer may beat the optimum.

## Known limitations

- `runtime_ms` includes the quantizers' internal validation; compare quantizers with each other, not with outside benchmarks.
- Greedy is O(M log σ) and is not run above M = 2^18. Threshold gives identical output, so overhead data is unaffected.
- Everything is pure Python, so speed comparisons are only fair within this codebase.
- The optimality of greedy is verified against brute force on small cases; the written proof is still to do.

## Future steps

1. Analysis script: overhead vs M (log-log, slope −2 reference), the knee as a function of M/σ,
   heuristic-vs-optimal gaps (paired), runtime crossover of greedy vs threshold, floor effect.
2. Theory write-up: greedy optimality (exchange argument), threshold correctness and complexity,
   the 1/M² derivation, the feasibility condition `M ≥ σ`.
3. Tier 1: Urdu character n-gram distributions on held-out text, with and without smoothing.
4. Tier 2: unigram and bigram distributions over the 50k BPE vocabulary; vectorized (numpy) threshold for speed.
5. Optional: tail truncation with an escape symbol for large alphabets; a small neural LM as a source of distributions.
6. One end-to-end arithmetic coder round trip on a small file, to confirm the tables encode and decode correctly.
7. Literature check before claiming anything as novel, then the report.