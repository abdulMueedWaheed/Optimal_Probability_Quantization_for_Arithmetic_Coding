# Optimal Probability Quantization for Arithmetic Coding

DAA semester project. Applied to Urdu text.

Start with the [illustrated study report](REPORT.html) or its [Markdown source](REPORT.md).
The HTML includes the figures and can be read offline.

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
| `sample_train.py` and `--train` option (count on a sample of the big train file) | run with a separate training sample |
| `diagnose_tier1.py`: splits the realized excess (clamped vs other symbols) and shows where the heuristics lose, with tick tables | run on Urdu data |
| `analyze.py`: figures and tables for all three tiers | supports individual and combined reports |
| Tier 2: token-level statistics (50k BPE) | unigram and 100 selected bigram contexts |
| Arithmetic coding | full 18-bit BPE unigram round trip verified |
| Theory, related work and study report | drafted in REPORT.md |
| Optional Tier 3 | deferred, pilot design in the report |

## Layout

```
arithmetic.py              static integer arithmetic encoder and decoder
roundtrip.py               byte demo and lossless Urdu BPE check
checks.py                  validators (distribution, quantizer contract)
quantizers.py              naive, largest_remainder, greedy, threshold
runner_core.py             quantizer registry, overhead measurement, run_group()  (shared by the runners)
distributions/synthetic.py Tier 0 generators, DEFAULT_GRID, iter_distributions()
run_tier0.py               Tier 0 runner  -> results/<label>.csv
urdu_text.py               corpus loading, document-level split, alphabet, encoding
ngram.py                   interpolated Witten-Bell character n-gram
run_tier1.py               Tier 1 runner  -> results/<label>.csv, .models.csv
run_tier2.py               BPE token statistics -> results/<label>.csv, .summary.csv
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

cd project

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

## Tier 2 — Urdu BPE

From the repository root with the compressor environment active, use the sibling Urdu BPE
project's trained tokenizer and its existing encoded training file. Both binary streams must
use the same vocabulary and native-endian uint16 format. The runner checks the ID range,
but the binary format has no embedded tokenizer identifier.

```bash
mkdir -p project/results
../llm/.venv/bin/python -B ../llm/src/encode_corpus.py \
    --tok ../llm/models/tokenizer.json --inp project/data/test.txt \
    --out project/data/tier2_test.bin --log project/results/tier2_encoding.log
OPENBLAS_NUM_THREADS=1 python project/run_tier2.py --tokenizer ../llm/models/tokenizer.json \
    --train ../llm/data/encoded/train.bin --test project/data/tier2_test.bin \
    --out-dir project/results --label tier2_top100 --top 100 --workers 7

# Run Tier 2 analysis on its own, or include the other tiers as shown here
python project/analyze.py --tier0 project/results/tier0_full_seed0.csv \
    --tier1 project/results/tier1.csv --tier2 project/results/tier2_top100.csv \
    --out project/results/analysis_top100
```

Order 0 counts every training token, including whitespace and the document marker.
Order 1 selects the 100 most frequent preceding tokens in training, excluding the
document marker. Use `--top 0` for unigrams alone or `--top 5` for the pilot. Counts are accumulated in chunks.
Witten–Bell interpolation backs off to the unigram, then to a uniform distribution.
No neural model is used. All 50,000 IDs receive at least one tick, so M starts at 65,536.

`tier2_top100.csv` contains per-context measurements. `tier2_top100.summary.csv` weights each order
separately by observed test positions. Order 1 represents only the reported share of
positions. Cross-entropy, expected KL overhead and realized excess are in bits per token.
Runtime is the weighted mean time to quantize a distribution once. Use the default
`--workers 1` for timing studies. Concurrent workers compete for CPU time. The naive method now
uses a heap for surplus ticks, so its timings differ from earlier runs.

The analysis writes three figures under `figures/`. The overhead figure compares
quantizers, the cost figure relates overhead to cross-entropy and the one-tick floor,
and the contexts figure shows how the weighted estimates change as more contexts enter.
`tables/tier2_contexts.csv` gives cumulative results at every training rank and precision
for the threshold quantizer. The runner writes rows in training rank order, which the
analysis preserves.

### Results with the original Urdu tokenizer

Training used 278,671,208 tokens. The test stream contained 2,806,022 tokens.
The first five contexts were CRLF (279), ` کے` (285), ` کی` (284), ` میں` (296)
and `۔` (292). Together they covered 14.80% of test positions. The top 100 covered
1,227,454 positions (43.74%). Results for these bigrams describe that subset only.
The table shows
expected overhead in bits per token for the threshold method.

| Precision | All positions, unigram | Selected positions, bigram |
|---|---:|---:|
| 16 bits | 1.07440 | 1.50085 |
| 18 bits | 0.07251 | 0.19100 |
| 19 bits | 0.01622 | 0.08257 |
| 20 bits | 0.00291 | 0.03649 |
| 24 bits | 0.000019 | 0.00111 |

## Lossless check

From the repository root with the virtual environment active, run the short byte demo
or the complete BPE experiment after preparing the test stream above.

```bash
python project/roundtrip.py
python project/roundtrip.py --tokenizer ../llm/models/tokenizer.json \
    --train ../llm/data/encoded/train.bin --test project/data/tier2_test.bin \
    --original project/data/test.txt --bits 18 --quantizer threshold
```

Add `--payload PATH` to write and read back a new payload file. The decoder requires
the shared counts after quantization and the token count. Reconstructing text requires
the same tokenizer vocabulary. The full run matched all 20,192,403 original bytes
and used 3,803,640 payload bytes including two padding bits.

## Known limitations

- `runtime_ms` includes the quantizers' internal validation; compare quantizers with each other, not with outside benchmarks.
- Greedy is O(M log σ) and is not run above M = 2^18; threshold supplies the overhead above that cap.
- Everything is pure Python, so speed comparisons are only fair within this codebase.
- The greedy proof assumes exact arithmetic. Tests compare against brute force on small cases.
- The overlap filter in `sample_train.py` catches verbatim repeated lines only, not near-duplicates.
- Tier 1 quantizes the most frequent test contexts covering ~99% of positions; the coverage is printed and saved.

## Next steps

Review the study report, adapt it to the course submission format and rehearse the demo.
