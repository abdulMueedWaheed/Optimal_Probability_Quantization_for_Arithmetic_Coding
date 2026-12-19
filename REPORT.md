---
title: "Optimal probability quantization for arithmetic coding"
subtitle: "A worked guide to the algorithms and Urdu experiments"
lang: en
---

## Start here

**What did we build?** A way to convert a model's probabilities into whole numbers while wasting as few bits as possible. We tested it on artificial distributions, Urdu characters and Urdu tokens. We then compressed and recovered a complete Urdu test file.

**What should you remember?** If a symbol already has five slots, a sixth helps less than the second slot helped. The greedy algorithm gives each remaining slot to whichever symbol saves the most bits *now*. That diminishing benefit is why we can prove it works.

**What is the evidence?** For 100 common Urdu token contexts, a 16-bit table cost about 1.50 extra bits per token with the optimal method and over 3.22 with either rounding method. Increasing precision to 19 bits brought optimal overhead below 1% of model cost on those contexts. The separate lossless check recovered every byte of a 20,192,403-byte file.

Read sections 1–4 with a pencil. Reproduce the last choice in the eight-slot example. Then use the experimental sections to see why the choice matters at 50,000 tokens.

## 1. Follow one message through the system

Imagine sending a message to someone who has the same probability model as you.

1. **Tokenize.** Turn the text into symbols. A symbol could be a byte, a character or a chunk of text. Byte-pair encoding (BPE) starts with bytes and repeatedly merges common pairs. A frequent word can become a single ID.
2. **Predict.** Estimate how likely each possible next symbol is. A unigram model uses the same distribution everywhere. A bigram model uses the previous symbol to choose a distribution.
3. **Quantize.** Allocate a fixed number of integer slots, called ticks, among the symbols. This is the algorithmic problem we study.
4. **Encode.** Use the ticks to split a numerical interval. Each observed symbol narrows that interval. Send bits that identify a point inside the final interval.
5. **Decode.** The receiver uses the same divisions to identify each symbol and reverses tokenization to recover the original bytes.

The model sets the probabilities. The quantizer decides how accurately to represent them. The arithmetic coder turns the resulting choices into bits. We can improve any of these independently.

| Symbol | Plain meaning | Example |
|---|---|---|
| σ (sigma) | Number of possible symbols | 3 |
| p | Model probabilities | (0.75, 0.20, 0.05) |
| k | Precision of the frequency table | 3 bits |
| M = 2ᵏ | Total ticks to distribute | 8 |
| f | Integer frequency table | (5, 2, 1) |
| q = f/M | Probabilities the coder actually uses | (0.625, 0.25, 0.125) |

We require every frequency to be at least one, including for zero-probability symbols, and all frequencies to sum to M. Thus **M must be at least σ**. If M equals σ, there is exactly one table. When k is 18, it describes the precision of the table. It does not mean the coder writes 18 bits for every token.

## 2. Why measure the cost in bits?

An event with probability 1/2 costs one ideal bit to identify. At 1/4 it costs two, and at 1/8 it costs three. In general its ideal cost is −log₂(probability). Arithmetic coding lets us approach fractional average costs across a whole sequence.

If A has probability 0.75 but we give it only 5/8 of the interval, A becomes more expensive. C becomes cheaper when its probability rises from 0.05 to 1/8. Weight these changes by how often the model expects each event.

| Symbol | p | q | Change when it occurs, log₂(p/q) | Weighted change |
|---|---:|---:|---:|---:|
| A | 0.75 | 0.625 | +0.2630 | +0.1973 |
| B | 0.20 | 0.250 | −0.3219 | −0.0644 |
| C | 0.05 | 0.125 | −1.3219 | −0.0661 |
| **Total** | **1** | **1** | | **+0.0668** |

This weighted sum is the **Kullback–Leibler divergence**, or KL, in bits per symbol.

> D(p ‖ q) = Σᵢ pᵢ log₂(pᵢ / qᵢ). A term with pᵢ = 0 contributes zero.

Equivalently, subtract the ideal average cost under p from the average cost of using q when events follow p. The first cost is entropy H(p). The second is cross-entropy H(p,q). Their difference is nonnegative. One short proof uses −ln x ≥ 1 − x with x = qᵢ/pᵢ, then sums over positive pᵢ. The lower bound in natural units is 1 minus the sum of q over that support, which is at least zero.

**Expected versus realized.** The table above assumes the model is right about how often A, B and C occur. If the test message happens to contain only C, the realized change is −1.3219 bits per occurrence. This explains how a test-set result can be negative while KL stays nonnegative.

## 3. Solve the eight-tick problem by hand

The desired fractional counts are (6, 1.6, 0.4). The third count must become at least one. Something has to give.

- **Naive rounding** rounds to the nearest integer, applies the minimum and gets (6, 2, 1). That sums to nine. Removing one from the largest gives (5, 2, 1).
- **Largest remainder** rounds down and applies the minimum, giving (6, 1, 1). That already totals eight. When short, it rewards the largest remaining deficits. When over, this implementation removes ticks from eligible symbols with the smallest residuals and updates those residuals.
- **Brute force** checks every valid table. Here there are only 21. The number grows too fast to use on large alphabets.

How do we know which table wins? In the objective, Σ pᵢ log₂ pᵢ and log₂ M are fixed. Minimizing KL therefore means **maximizing Σ pᵢ log₂ fᵢ**. Increasing a count from j to j + 1 improves that sum by

> gain(i, j) = pᵢ log₂((j + 1)/j) = pᵢ log₂(1 + 1/j).

Start with one tick each. There are five decisions left. The values below are the savings from the *next* tick.

| Before | A | B | C | Winner |
|---|---:|---:|---:|---|
| (1, 1, 1) | 0.7500 | 0.2000 | 0.0500 | A |
| (2, 1, 1) | 0.4387 | 0.2000 | 0.0500 | A |
| (3, 1, 1) | 0.3113 | 0.2000 | 0.0500 | A |
| (4, 1, 1) | 0.2414 | 0.2000 | 0.0500 | A |
| (5, 1, 1) | 0.1973 | **0.2000** | 0.0500 | **B** |

The last choice is the important one. A is still the most likely symbol, but giving B its second tick saves slightly more. The final table (5, 2, 1) costs 0.066794 extra bits per symbol. The largest-remainder table costs 0.069518. Naive rounding happened to win a tie with the optimum here. It has no general guarantee.

### Why greedy is optimal

Think of a separate list of possible gains for each symbol. Every list decreases or stays flat because 1/j decreases. You may take only a prefix of each list, since a fourth tick requires having assigned the third.

1. Any feasible table takes exactly R = M − σ gains. Their sum telescopes to the objective above because log₂ 1 = 0.
2. The largest remaining gain in any list is at its front. So the largest front across all lists is the largest remaining gain anywhere.
3. Greedy repeatedly takes this front, revealing the next one in that list. After R steps it has taken the R largest gains with a feasible prefix in every list.
4. Even if we ignored the prefix requirement, no R gains could have a larger sum. Greedy attains that upper bound, proving optimality.

A tie can give multiple optimal tables. The heap uses the lower symbol index for equal computed gains. The proof uses exact arithmetic. Floating-point comparisons near ties deserve separate tests.

### Why threshold can be faster

Greedy makes one decision per spare tick. Instead, ask how many gains exceed a proposed cutoff λ. The code uses natural logarithms, which multiply every gain by the same positive constant and preserve the ordering. For a positive pᵢ and λ,

> pᵢ ln(1 + 1/j) > λ exactly when j < 1 / (exp(λ/pᵢ) − 1).

So the number of extra ticks above the cutoff is the ceiling of that right-hand side minus one, bounded below by zero. A symbol with pᵢ = 0 gets no extra ticks. The code uses `expm1` to evaluate exp(x) − 1 accurately near zero and caps unneeded counts.

Raising λ can only reduce the total. The implementation halves a trial cutoff to bracket the target, then bisects. It keeps the feasible side and allocates any remaining ticks greedily. **Why this works:** every gain already taken strictly exceeds the cutoff, and every remaining one is at most the cutoff. Finishing with greedy therefore completes the same top-R selection in exact arithmetic. The cutoff need not split a tie perfectly.

### Time and space

Let D be the absolute number of ticks to repair after rounding, B the number of full threshold scans and L the leftover ticks after threshold selection. These costs concern one distribution and assume fixed-cost arithmetic.

| Method | Time | Working storage including output |
|---|---|---|
| Brute force | O(σ × choose(M−1, σ−1)) | O(σ) when streaming tables |
| Naive with heap repair | O(σ + D log(σ+1)) worst case | O(σ) |
| Largest remainder | O(σ log(σ+1) + D log(σ+1)) upper bound | O(σ) |
| Greedy heap | O(σ + R log(σ+1)) | O(σ) |
| Threshold plus cleanup | O((B+1)σ + L log(σ+1)) | O(σ) |

Heap construction is linear. Replacing the winner costs logarithmic time. Threshold scans the entire alphabet repeatedly, even if few ticks are spare. This explains why greedy can win for small M and threshold can win at high precision. The implementation limits bisection to 200 steps and normally stops earlier at floating-point resolution.

## 4. Watch the arithmetic coder work

Use (5, 2, 1) to encode **AB**. The cumulative boundaries are (0, 5, 7, 8). A occupies the first five eighths, B the next two, C the last one.

| Step | Interval still possible |
|---|---|
| Start | [0, 1) |
| Read A | [0, 5/8) |
| Read B | [25/64, 35/64) |

The point 7/16 = 28/64 lies inside the final interval. Its binary fraction is 0.0111. The decoder sees that point inside A first. Relative to A's interval, it sits at (7/16)/(5/8) = 0.7, which lies inside B's share [5/8, 7/8). Knowing there are two symbols, it stops. The actual implementation emits those four meaningful bits for this example, padded with zeros to one byte.

Real files would exhaust ordinary decimal precision. `arithmetic.py` keeps inclusive integer endpoints in a 48-bit range. With width W = high − low + 1, symbol s and cumulative counts C, it updates both endpoints from the old low.

```text
new_low  = low + floor(W × C[s]   / M)
new_high = low + floor(W × C[s+1] / M) − 1
```

When the interval lies entirely in one half, the first bit is settled. The coder emits it and doubles the remaining range. When the interval straddles the midpoint but lies inside the middle half, the coder doubles that middle region and defers a bit. Each deferred bit becomes the complement of the next settled bit. This prevents the range from collapsing. The decoder mirrors the rescaling and uses binary search on C. The coder limits M to 2⁴⁶ so every positive count can retain an integer interval.

**Three different numbers matter.** The frequency table has 18-bit precision in the full run. The arithmetic state has 48 bits. The resulting message averages about 10.84 meaningful bits per token.

## 5. How the experiments answer different questions

The [Urdu corpus data card](../llm/DATA_CARD.md) records HumSub, Urdu Wikipedia and CC-100 Urdu as sources. The files contain document separators. All reported costs refer to the processed corpus. Restoring that file does not undo cleaning performed before the project.

| Experiment | What changes? | What it can establish |
|---|---|---|
| Tier 0 | Shape of p, alphabet size, table precision | When rounding is expensive and when each algorithm is fast |
| Tier 1 | Previous one or two Urdu characters | How prediction context changes quantization cost |
| Tier 2 | One fixed token model or one preceding BPE token | How a large vocabulary affects the minimum tick requirement |
| Round trip | Actual bits written and recovered | Whether a real coder can use the resulting table losslessly |

### Tier 0 — controlled distributions

The full grid covers σ = 2, 16, 256 and 4,096. It includes uniform distributions, power-law tails (Zipf), geometric decay, one dominant outcome, Dirichlet draws, softmax probabilities, head-and-tail mixtures and powers-of-two probabilities. These let us isolate the effect of distribution shape without changing the text. There were 34,275 distribution/precision groups and 126,084 measurement rows with zero recorded errors. Greedy was skipped beyond 2¹⁸ ticks.

**Why can one extra precision bit help by different amounts?** Doubling M halves a tick's width. Write qᵢ = pᵢ + δᵢ. When every pᵢ is positive and errors are small relative to pᵢ, expanding the logarithm gives

> D(p ‖ q) ≈ Σᵢ δᵢ² / (2 pᵢ ln 2).

The linear terms cancel because the errors sum to zero. If errors scale like 1/M for a fixed alphabet, the cost then scales roughly like 1/M². One extra bit can cut overhead to a quarter.

That approximation breaks down for tiny probabilities. For example, if p = (1, 0), the best table is (M−1, 1). The cost is exactly −log₂(1−1/M), approximately 1/(M ln 2). Doubling M now roughly halves the cost. Across the tested range for σ = 256 and M/σ ≥ 32, fitted decay exponents were about 2.05 for Dirichlet α = 1 and 1.10 for α = 0.1. These are empirical slopes over a finite range. They are not universal bounds.

![Read across each curve as precision increases. Steeper falls indicate faster declines in overhead.](project/results/analysis_top100/figures/fig_overhead_vs_M.png)

**Speed.** For σ = 256 the threshold method stayed faster in the measured median from M = 16,384 onward over the shared grid. At M = 262,144 greedy took about 15.9 times as long. For σ = 4,096 at that same M the ratio was only 1.63. Timing includes validation and depends on the implementation. The naive repair code later changed, so earlier naive timings describe an older version.

![Runtime comparisons from the synthetic sweep. The crossover depends on alphabet size.](project/results/analysis_top100/figures/fig_runtime.png)

### Tier 1 — Urdu characters

Order means the number of preceding symbols used here. Order 1 conditions on the previous character. Order 2 uses the previous two. This is why a conventional bigram is called order 1 in the code.

In a context c, let N count all observations and T count the distinct symbols seen next. The Witten–Bell estimate mixes the observed counts with a shorter context.

> P(x given c) = (count(c,x) + T × P(x given shorter context)) / (N + T).

For example, if 8 of 10 observations were A, two different symbols occurred and the shorter context gives A probability 0.5, the result is (8 + 2 × 0.5)/12 = 0.75. For unseen contexts, use the shorter context directly. The base case mixes unigram counts with a uniform distribution. This gives unseen symbols positive probability.

The primary run fit counts on the first roughly 90% of validation text at a document boundary, held out the rest for tuning and evaluated on the test file. The alphabet contains 243 symbols including unknown and end-of-document IDs. About 99% of test positions were covered by the most frequent test contexts. Contexts are weighted by their occurrence counts, so a context seen 1,000 times matters 1,000 times as much as one seen once.

| History | Test cross-entropy | Contexts evaluated | KL at 12 bits | First tested precision below 1% |
|---|---:|---:|---:|---:|
| One character | 3.7862 | 69 | 0.0608 | 13 bits |
| Two characters | 3.1577 | 1,699 | 0.0691 | 14 bits |

Units are bits per modeled character position, including special symbols. The percentage compares covered-context KL to full-test model cross-entropy. More context helped prediction here while making the table slightly more expensive to approximate at 12 bits.

![Character experiments. The middle panel compares overhead to the model's own cost.](project/results/analysis_top100/figures/fig_tier1_overhead.png)

At 16 bits for order 2, expected KL was +0.00379. Realized excess was about −0.00175. Observed rare symbols below the tick floor contributed roughly −0.00565 while other symbols contributed +0.00390. This is the example from section 2 happening in the corpus.

**Limits.** The main fitting split shares 2,357 distinct stripped lines of at least 30 characters with the test split. This could favor repeated text. A separate training sample had no matches under that check. Its order-2 test cross-entropy was 3.1712 and 16-bit KL was 0.00561. Its alphabet also changed to 329, so the difference cannot be attributed to overlap alone. The character pipeline normalizes, trims and maps rare characters to an unknown ID. Those steps lose information, which is why the exact file test uses BPE.

### Tier 2 — 50,000 BPE tokens

The trained tokenizer has 256 byte IDs, a document marker and 49,743 merged IDs. Training used 278,671,208 tokens. The test stream has 2,806,022 tokens. The unigram sees the full stream. For bigrams we chose the 100 most frequent training tokens excluding the document marker, then counted their followers. The leading context was a line break. The five most common contexts cover 14.80% of test positions. With 100 we cover 1,227,454 positions, or 43.74%.

**Why is 16-bit precision expensive?** There are 65,536 ticks. Giving every ID one consumes 50,000, about 76.3% of the budget, leaving only 15,536 to distribute. This compulsory allocation differs from the *extra* probability given to symbols whose target is below a tick. The latter is measured as the sum of qᵢ − pᵢ over pᵢ < 1/M and is called floor mass in the tables.

| Precision | Unigram KL | Selected bigram KL | Bigram KL as % of model cost |
|---|---:|---:|---:|
| 16 | 1.07440 | 1.50085 | 17.09% |
| 17 | 0.26579 | 0.47155 | 5.37% |
| 18 | 0.07251 | 0.19100 | 2.17% |
| 19 | 0.01622 | 0.08257 | 0.94% |
| 20 | 0.00291 | 0.03649 | 0.42% |
| 24 | 0.000019 | 0.00111 | 0.013% |

At 16 bits the selected bigrams cost 3.22635 extra bits per token with naive rounding, 3.26936 with largest remainder and 1.50085 with either optimal method. All 303 paired greedy/threshold comparisons in Tier 2 agreed in overhead within 10⁻¹⁰. The full run recorded 3,030 measurements and no errors. Seven workers shared the machine, so use a serial run for speed claims.

![Which method wins? Lower curves represent less wasted probability precision.](project/results/analysis_top100/figures/fig_tier2_overhead.png)

![The 1% target is a practical reporting choice. Unigrams cross it at 18 bits and selected bigrams at 19.](project/results/analysis_top100/figures/fig_tier2_cost.png)

![The left panel shows how much test text was covered. The right shows how the weighted estimate changes as more contexts enter.](project/results/analysis_top100/figures/fig_tier2_contexts.png)

The full-stream unigram test cost was 10.7710 bits per token. The selected bigram cost was 8.7832 on its covered subset. A fair model-quality comparison would evaluate both on identical positions. Likewise, bits per character and bits per token cannot be compared directly. Use bits per original byte when comparing complete encodings of the same file.

## 6. The full lossless check

We used the **18-bit unigram table** because it covers every position, is the first tested unigram precision below the 1% target and can be built once for both sides. The input for the encoder is the original tokenizer's test ID stream. The decoder gets the packed bytes, frequency table and number of IDs. It reconstructs the IDs, expands the tokenizer's ordered merges back into bytes, then compares the result with the original test file.

| Measurement | Observed result |
|---|---:|
| Original test file | 20,192,403 bytes |
| Recovered IDs | 2,806,022 of 2,806,022 |
| Frequency total | 262,144 ticks |
| Ideal cost under the integer table, summed over actual tokens | 30,429,116.753 bits |
| Arithmetic output before byte padding | 30,429,118 bits |
| Extra coding cost above the ideal table | 1.247 bits for the entire file |
| Final byte padding | 2 bits |
| Stored payload | 3,803,640 bytes |
| Original bytes matched | Yes, every byte |

**Separate the costs.** The model predicts 10.7710 bits per test token on average. The quantized table adds a realized 0.07321 bits per token. The arithmetic coder then costs about 1.25 more bits over the *entire* stream before padding. The expected KL of 0.07251 uses different weights from the realized 0.07321.

The payload occupies 18.84% of the original byte count, a 5.31× ratio under shared information. This excludes the tokenizer, frequency table and symbol count. The payload is a laboratory stream requiring those inputs. It has no embedded model, corruption detection or file header. The ratio combines modeling, tokenization and coding. Only comparisons at fixed model and precision isolate the quantizer's contribution.

## 7. Related work and what we can claim

- Witten, Neal and Cleary, [Arithmetic Coding for Data Compression](https://doi.org/10.1145/214762.214771) (1987), give the classical arithmetic-coding background. The interval example in section 4 is a way to explain its central idea.
- Geiger and Böcherer, [Greedy Algorithms for Optimal Distribution Approximation](https://arxiv.org/abs/1601.06039), study approximations on the 1/M probability grid, including both directions of KL. Here the model goes first in D(p ‖ q). The project additionally requires a positive tick for every alphabet entry, even a zero-probability one.

Present greedy optimality as an established principle. The project contribution is implementing the methods, explaining their trade-offs, measuring them under the same constraints on Urdu data and verifying the result with a working coder. The experiments establish results for these settings. They do not establish universal precision recommendations.

## 8. Decision on Tier 3

**Defer it for this submission.** The required algorithmic question can already be answered. The local machine has about 16 GB of RAM, integrated Intel graphics and no cached language-model weights for this experiment. Downloading and validating another model adds uncertainty before the demo. No neural results are claimed.

If time becomes available, use the [Qwen2.5-0.5B base model](https://huggingface.co/Qwen/Qwen2.5-0.5B). Its [configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json) specifies 151,936 output entries. Keeping all of them requires at least 18 bits because 2¹⁷ < 151,936 ≤ 2¹⁸. This is a small-model feasibility study, with no assumption that its Urdu predictions are strong.

1. Pin a model revision and use its own tokenizer. The Urdu BPE IDs have different meanings.
2. Select one eligible position from each of 32 distinct test documents with a fixed seed. Use 64 preceding model tokens without crossing document boundaries. Record the actual next token.
3. In evaluation mode, apply softmax to the full next-token logits. Avoid top-k truncation. Check the vector length, finite values and normalization. Keep the full output dimension for the stated experiment.
4. Compare all four quantizers at 18 bits and the baselines plus threshold at 20 and 22 bits. Record KL, floor mass and observed log-ratios. Separate inference time from quantization time.
5. Report per-position values and their spread. Thirty-two examples are exploratory. Avoid comparing raw bits per token across tokenizers or claiming a whole-corpus result.

## 9. What to show tomorrow

**First minute.** Draw eight boxes for A, B and C. Give each one box. Show why B wins the last tick even though A is more likely. Explain diminishing returns.

**Second minute.** Show the Tier 2 cost chart. Point out the 50,000 mandatory ticks and the 1% crossing. State explicitly that the bigram result covers 43.74% of positions.

**Third minute.** From the repository root, run the short example below. It uses raw UTF-8 bytes and a separate example training sentence. It needs NumPy and no external model files. Show the printed Urdu text, the byte count and the verification result. Then show the full BPE run record.

```bash
.venv/bin/python -B project/roundtrip.py
cat project/results/roundtrip18.json
```

To repeat the full check with the existing sibling tokenizer and the test stream prepared by the README, run the following. Omitting the optional payload path avoids replacing an earlier file.

```bash
.venv/bin/python -B project/roundtrip.py \
  --tokenizer ../llm/models/tokenizer.json \
  --train ../llm/data/encoded/train.bin \
  --test project/data/tier2_test.bin \
  --original project/data/test.txt --bits 18
.venv/bin/python -B -m pytest -q
```

The verified suite has 115 passing tests, including brute-force comparisons, known arithmetic bits, long sequences of deferred bits, random tables, all four quantizers and mixed Urdu, marker and newline bytes. The full corpus check is a separate experiment.

### Questions worth practicing

**Why not round each probability independently?** The counts can sum to the wrong total or assign zero to a possible symbol. Repairing the sum still leaves a choice about where ticks are most useful.

**Would more ticks ever make the mathematical optimum worse?** Doubling every count produces the same q at 2M. That table is feasible, so the optimum cannot worsen. Measured realized excess need not follow this rule.

**Why not use the bigram table for the complete file?** The experiment made tables only for 100 preceding tokens. A complete conditional coder needs a deterministic fallback for uncovered histories and start positions, shared by both sides.

**Can greedy and threshold disagree?** Exact arithmetic gives equal optimal cost. Ties can give distinct tables. Floating-point comparisons can also differ. For decoding we share the actual integer table.

**Did we compress a language model?** We quantized next-symbol probabilities for coding text. Model weights were never compressed.

### Where to look in the code

| Question | File under project/ |
|---|---|
| Where is a tick assigned? | quantizers.py |
| Where are KL, floor mass and realized excess calculated? | runner_core.py |
| How are artificial distributions generated? | distributions/synthetic.py and run_tier0.py |
| How does character prediction work? | urdu_text.py, ngram.py and run_tier1.py |
| Why can realized excess be negative? | diagnose_tier1.py |
| How are BPE counts and contexts built? | run_tier2.py |
| Where do the plots and tables come from? | analyze.py and results/analysis_top100/ |
| Where are bits emitted and read back? | arithmetic.py and roundtrip.py |
