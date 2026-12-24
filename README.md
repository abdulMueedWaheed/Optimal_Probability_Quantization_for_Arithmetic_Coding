# Optimal probability quantization for arithmetic coding

How much does rounding a language model's probabilities cost? We compared four
ways to allocate integer frequencies for arithmetic coding. On 32 Urdu prompts,
the optimal methods used **35% fewer extra bits than naive rounding** at 18-bit
precision. In a separate lossless test, we recovered **every byte** of the Urdu test file.

Read [the detailed report](REPORT.pdf) or [the offline HTML version](REPORT.html).

## Results

A table with `k` bits of precision has `2^k` slots to divide among the symbols.
Each symbol gets at least one. We measure the expected extra bits per symbol
caused by rounding, using KL divergence from the model to the integer table.
Lower is better. Table precision and the number of bits written per symbol are different quantities.

### Tier 0 · Synthetic distributions

We tested 34,275 combinations of distributions and table sizes. Greedy and
threshold produced the same measured overhead in **all 23,259 comparisons**
where both ran. With 256 symbols and 262,144 slots, greedy took **15.9 times
as long** as threshold by median runtime. Greedy can be faster when only a
few slots remain to allocate.

### Tiers 1 and 2 · Urdu characters and tokens

How many bits of table precision kept expected overhead below 1% of the model's
test cross-entropy? These are the first tested precisions that met that target
with the threshold method.

| Model | Test positions covered | Precision | Overhead at that precision |
|---|---:|---:|---:|
| Tier 1 · Previous character | 99.04% | 13 bits | 0.75% |
| Tier 1 · Previous two characters | 99.00% | 14 bits | 0.51% |
| Tier 2 · One table for all BPE tokens | 100% | 18 bits | 0.67% |
| Tier 2 · 100 most frequent preceding BPE tokens | 43.74% | 19 bits | 0.94% |

The 50,000-token vocabulary explains why precision matters. At 16 bits, the
one-slot minimum leaves only 15,536 of 65,536 slots to reward likely tokens.
On the selected bigram contexts, optimal allocation cost **1.50 extra bits per
token**, compared with 3.23 for naive rounding and 3.27 for largest remainder.
Those results apply only to the covered positions. Tier 1 compares overhead on
covered positions with cross-entropy on the full test set.

### Tier 3 · Qwen2.5-0.5B Base Q8

We sampled one prediction from each of 32 Urdu documents using 64 preceding
tokens. We kept all 151,936 output probabilities. The top 20 accounted for
only 82.53% of the probability mass on average.

| Table precision | Naive | Largest remainder | Greedy | Threshold |
|---|---:|---:|---:|---:|
| 18 bits | 1.792 | 3.729 | 1.169 | 1.169 |
| 20 bits | 0.231 | 0.629 | — | 0.195 |
| 22 bits | 0.043 | 0.120 | — | 0.040 |

Values are mean expected extra bits per token, with equal weight per prediction.
Greedy and threshold agreed on all 32 predictions at 18 bits. We skipped greedy
at higher precisions because it allocates one slot at a time. This small sample
describes one model and does not establish a general rule for language models.

### Lossless round trip

Using the 18-bit Tier 2 unigram table, the decoder recovered all **2,806,022
tokens** and reproduced all **20,192,403 original bytes**. The payload occupied
3,803,640 bytes (18.84% of the original size). This assumes the decoder already
has the tokenizer, frequency table and token count. The size reduction reflects
the entire compression pipeline. The arithmetic coder added just 1.25 bits above
the integer table's ideal cost for the whole file, before two padding bits.

## Run all four tiers on a text file

From the repository root, run the included Urdu example with the project environment.

```bash
.venv/bin/python run_project.py demo_urdu.txt
```

For a fresh virtual environment, install the live demo dependencies in that
same environment with `.venv/bin/python -m pip install numpy regex llama-cpp-python==0.3.38`.
On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

Replace `demo_urdu.txt` with any nonblank UTF-8 file. The console and
`project/results/demo/<file-stem>.md` receive the same report. Repeating the
command replaces that report. To choose a different destination, sample three
Qwen prompts and try 20-bit BPE tables, run

```bash
python run_project.py demo_urdu.txt --samples 3 --bits 20 --out results/demo20.md
```

This is a short live experiment. The full research runs use larger grids and samples.

- **Tier 0** uses the presentation's three-symbol example and eight ticks.
- **Tier 1** fits a previous-character model on the first 200,000 characters of
  `project/data/train_sample.txt` (override with `--train`). It weights up to 32
  frequent contexts by their occurrence in the input and reports coverage.
- **Tier 2** uses the sibling Urdu BPE project at `../llm` (override with
  `--llm-dir`). It needs `src/bpe_tokenizer.py` and its modules,
  `models/tokenizer.json` and `data/encoded/train.bin`. Each distinct 18-bit
  table gets a full encode, decode and byte comparison. Use a small file on
  stage because the full test corpus takes longer.
- **Tier 3** runs the local `qwen2.5:0.5b-base-q8_0` model (override with
  `--model` and an Ollama tag or GGUF path). By default it predicts after the
  end of the text using up to 64 tokens. More samples spread the prompts across
  the file. The model stays local.

Start with **Measured file sizes**. A positive Huff − AC means arithmetic coding
saved bits against Huffman with the same table. Huffman sizes come from code
lengths. The arithmetic payload includes termination, and its byte size includes
padding. Both assume shared metadata. Compare these results with **Extra bits
(KL)**, which measures expected rounding cost under the model. A short file can
favor a different quantizer. If a tier lacks resources the runner marks it
incomplete, saves the available results and exits with status 1.

## Interactive Streamlit demo

With the project environment set up, run **Launch Demo.command** on Linux or macOS,
or **Launch Demo.bat** on Windows. If the file manager opens the launcher in a text
editor, run `.venv/bin/python -m streamlit run project/demo.py` from the repository
root. The browser interface uses the actual Python quantizers and coder. It binds
to the local computer only. Stop the server with Ctrl+C in its launch window.

### A three-minute walkthrough

1. **Allocate ticks.** Start with the default eight ticks. Ask who should get the
   last one. Press **Next tick** to show why B wins, then expand the exhaustive
   check. Choose **Exact fractions** to make all four methods reach zero overhead.
2. **Compare experiments.** Select Qwen. Compare 18 and 22 bits, then use
   **Run at 18 bits** to recompute a single cached distribution. The main chart
   shows a mean over 32 contexts. The live example uses just one. Switch to the
   BPE tier to show how 50,000 mandatory ticks affect the 16-bit result.
3. **Encode & decode.** Enter an Urdu sentence, change precision and inspect
   the recovered text and encoded bytes. The live example uses a fixed byte model.
   The full-file BPE measurement is displayed separately.

## Setup and command-line checks

Run the commands below from the repository root using Python 3.12. The submission
ZIP includes the measurements, figures and one cached Qwen distribution. The
`project/results/` directory is excluded from Git, so a fresh clone needs those
files from the ZIP for the neural demo and analysis commands. The short byte demo
and tests work without them.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell users can run .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run project/demo.py
```

For optional checks after stopping the demo, run

```bash
python project/roundtrip.py
python project/run/run_tier3.py --inputs project/results/tier3/tier3_contexts/context_000.npz --bits 18 --label demo
python -m pytest -q
```

The first command verifies a short Urdu sentence using a byte alphabet. The second
compares four quantizers on one full Qwen distribution. Open
`project/results/tier3/demo.csv` and compare `overhead_bits`. Greedy and threshold
should agree. Use another label when repeating a run to preserve existing files.

## Rebuild all figures and tables

Each runner lives under `project/run/`. Results live under `project/results/`.
Each tier has its own `analysis/` containing a summary, figures and CSV tables.
The commands below use the included measurements.

```bash
python project/analyze.py --tier0 project/results/tier0/tier0_full_seed0.csv --out project/results/tier0/analysis
python project/analyze.py --tier1 project/results/tier1/tier1.csv --out project/results/tier1/analysis
python project/analyze.py --tier2 project/results/tier2/tier2_top100.csv --out project/results/tier2/analysis
python project/analyze.py --tier3 project/results/tier3/tier3.csv --out project/results/tier3/analysis
```

## Repeat the experiments

Tier 0 generates synthetic inputs. Tiers 1–3 require external data for fresh runs.
Use UTF-8 files with documents separated by `<|endoftext|>`. The corpus combined
HumSub, Urdu Wikipedia and CC-100 Urdu. The tokenizer was trained in a separate
Urdu BPE project, assumed here to be a sibling directory named `llm`.

```bash
python project/run/run_tier0.py --preset full --label repeat0
python project/run/run_tier1.py --val project/data/val.txt --test project/data/test.txt --label repeat1
../llm/.venv/bin/python ../llm/src/encode_corpus.py --tok ../llm/models/tokenizer.json \
  --inp project/data/test.txt --out project/data/tier2_test.bin --log project/results/tier2/encoding.log
python project/run/run_tier2.py --tokenizer ../llm/models/tokenizer.json \
  --train ../llm/data/encoded/train.bin --test project/data/tier2_test.bin --top 100 --label repeat2
python project/roundtrip.py --tokenizer ../llm/models/tokenizer.json \
  --train ../llm/data/encoded/train.bin --test project/data/tier2_test.bin \
  --original project/data/test.txt --bits 18
```

The BPE binary streams are native uint16 token IDs from the same 50,000-token
vocabulary. The full-file verification record is in `project/results/roundtrip/`.
Decoding requires the same integer table and symbol count, plus the tokenizer
for restoring bytes. The compressed corpus and model files are excluded.

### Tier 3 · Local Qwen model

Only fresh inference requires llama-cpp-python (tested with 0.3.38) and the
Qwen2.5 0.5B Base Q8 GGUF. Use an interpreter with NumPy and llama-cpp-python.
The runner accepts a GGUF path or an installed Ollama tag. It reads logits directly
to avoid truncating the probability vector. It does not contact a remote API.

```bash
python project/run/run_tier3.py --test project/data/test.txt --model qwen2.5:0.5b-base-q8_0 \
  --samples 32 --seed 0 --label repeat3
python project/probe_tier3.py --out project/results/tier3/example.txt
python project/run/run_tier3.py --inputs project/results/tier3/example.txt --label example
```

The main run sampled one position per eligible document using 64 previous tokens,
then measured the 32 cached vectors with six workers. Tier 2 used seven workers.
Use a single worker for timing comparisons. The separate probe has no observed
next token. Its expected KL can still be measured. Cached inputs can be passed
together after `--inputs`. Only the first vector is bundled to keep the ZIP small.
The original run metadata records paths at the time of collection.

## Code map

- `demo.py` provides the interactive GUI with live calculations and saved measurements.

- `quantizers.py` and `runner_core.py` implement allocation and cost measurement.
- `ngram.py` and `urdu_text.py` implement the character models.
- `arithmetic.py` and `roundtrip.py` encode and verify lossless recovery.
- `probe_tier3.py` extracts the full distribution from one prompt.
- `analyze.py` generates the four analyses. The tests are under `project/tests/`.

The report uses the existing synthetic and Urdu measurements, plus a new neural
experiment. The naive rounding repair now uses a heap, so historical runtime
figures for that baseline describe the earlier implementation.
