# Optimal probability quantization for arithmetic coding

**Design and Analysis of Algorithms · Experiments on Urdu text**

### Abstract

An arithmetic coder divides an interval using integer frequencies. A language model supplies real probabilities. We study how to convert one into the other while minimizing the expected number of extra bits. We compare two rounding rules with two optimal algorithms, prove why the optimal methods work and evaluate them on synthetic, character, BPE and neural distributions.

On 32 Urdu predictions from Qwen, optimal allocation reduced expected overhead by 34.77% relative to naive rounding at 18-bit precision. A separate arithmetic coding experiment recovered all 20,192,403 original bytes using a shared 50,000-token table.

### From text to bits

Imagine sending a message to someone who has the same probability model as you.

1. **Tokenize.** Turn the text into symbols. A symbol could be a byte, a character or a chunk of text. Byte-pair encoding (BPE) starts with bytes and repeatedly merges common pairs. A frequent word can become a single ID.
2. **Predict.** Estimate how likely each possible next symbol is. A unigram model uses the same distribution everywhere. A bigram model uses the previous symbol to choose a distribution.
3. **Quantize.** Allocate a fixed number of integer slots, called ticks, among the symbols. This is the algorithmic problem we study.
4. **Encode.** Use the ticks to split a numerical interval. Each observed symbol narrows that interval. Send bits that identify a point inside the final interval.
5. **Decode.** The receiver uses the same divisions to identify each symbol and reverses tokenization to recover the original bytes.

### Notation

| Symbol | Plain meaning | Example |
|---|---|---|
| σ (sigma) | Number of possible symbols | 3 |
| p | Model probabilities | (0.75, 0.20, 0.05) |
| k | Precision of the frequency table | 3 bits |
| M = 2ᵏ | Total ticks to distribute | 8 |
| f | Integer frequency table | (5, 2, 1) |
| q = f/M | Probabilities the coder actually uses | (0.625, 0.25, 0.125) |

We require every frequency to be at least one, including for zero-probability symbols, and all frequencies to sum to M. Thus **M must be at least σ**. If M equals σ, there is exactly one table. When k is 18, it describes the precision of the table. It does not mean the coder writes 18 bits for every token.

<!-- page -->

## 1. What does a rounding error cost?

An event with probability 1/2 costs one ideal bit to identify. At 1/4 it costs two, and at 1/8 it costs three. In general its ideal cost is −log₂(probability). Arithmetic coding lets us approach fractional average costs across a whole sequence.

Consider three possible symbols with probabilities (0.75, 0.20, 0.05). If A has probability 0.75 but we give it only 5/8 of the interval, A becomes more expensive. C becomes cheaper when its probability rises from 0.05 to 1/8. Weight these changes by how often the model expects each event.

| Symbol | p | q | Change when it occurs, log₂(p/q) | Weighted change |
|---|---:|---:|---:|---:|
| A | 0.75 | 0.625 | +0.2630 | +0.1973 |
| B | 0.20 | 0.250 | −0.3219 | −0.0644 |
| C | 0.05 | 0.125 | −1.3219 | −0.0661 |
| **Total** | **1** | **1** | | **+0.0668** |

This weighted sum is the **Kullback–Leibler divergence**, or KL, in bits per symbol.

> D(p ‖ q) = Σᵢ pᵢ log₂(pᵢ / qᵢ). A term with pᵢ = 0 contributes zero.

Equivalently, subtract the ideal average cost under p from the average cost of using q when events follow p. The first cost is entropy H(p). The second is cross-entropy H(p,q). Their difference is nonnegative. One short proof uses −ln x ≥ 1 − x with x = qᵢ/pᵢ, then sums over positive pᵢ. The lower bound in natural units is 1 minus the sum of q over that support, which is at least zero.

### What the measurements mean

Expected overhead answers a question about the model. Realized excess answers a question about a particular test sequence. At each test position, look up the actual next symbol x and record log₂(pₓ/qₓ). Average those values over the positions in scope. A positive result means the integer table required more ideal bits on that text.

For a conditional model, we also average KL over contexts using the number of test positions in each context as the weight. Inside each context the KL weights come from the model. This distinction matters when a model underestimates rare events.

### The optimization problem

Choose positive integers fᵢ that add to M. We can rewrite the objective because Σᵢ pᵢ = 1 and qᵢ = fᵢ/M.

> D(p ‖ q) = Σᵢ pᵢ log₂ pᵢ + log₂ M − Σᵢ pᵢ log₂ fᵢ

The first two terms are fixed. Every improvement in the final sum saves exactly the same amount of expected coding cost.

<!-- page -->

## 2. Allocating eight ticks

Multiplying p = (0.75, 0.20, 0.05) by eight gives the targets (6, 1.6, 0.4). Symbol C requires at least one tick. We must decide where to take the difference.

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

A remains the most probable symbol, yet giving B its second tick saves slightly more than giving A its sixth. The greedy table (5, 2, 1) costs 0.066794 extra bits per symbol. Largest remainder gives (6, 1, 1) and costs 0.069518. Naive rounding happens to reach the optimum in this example.

### A check that is small enough to do exactly

Every valid table corresponds to choosing two cut points in the seven gaps between eight ticks. That gives 21 possibilities. For σ symbols the number is the binomial coefficient choose(M−1, σ−1). Exhaustive search supplies a reference for small tests, while the large experiments require a more efficient method.

In the interactive demo, choose **The last tick** and press **Next tick**. The completed tables show the cost of each method. Then try **Exact fractions** to see when integer representation is lossless even at low precision.

<!-- page -->

## 3. Proof and running time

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

Raising λ can only reduce the total. The implementation halves a trial cutoff to bracket the target, then bisects. It keeps the feasible side and allocates any remaining ticks greedily. **Correctness.** Every gain already taken strictly exceeds the cutoff, and every remaining one is at most the cutoff. Finishing with greedy therefore completes the same top-R selection in exact arithmetic. The cutoff need not split a tie perfectly.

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

<!-- page -->

## 4. How the decoder finds the message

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

### The information needed for decoding

Both sides use the same cumulative table and the decoder knows how many symbols to recover. For a code value V, the decoder computes an integer position inside the cumulative table.

> position = floor(((V − low + 1) × M − 1) / W)

A binary search finds the symbol with C[s] ≤ position < C[s+1]. The subtraction by one keeps the highest possible V inside the final symbol. Both sides then apply the same interval update. Induction on the symbol position shows why they stay synchronized.

A static table requires one cumulative sum in O(σ) space. The encoder looks up each pair of boundaries directly. The decoder searches in O(log σ) time per symbol, plus the work of reading or emitting individual bits.

<!-- page -->

## 5. Experiment design and timing

The Urdu corpus combines HumSub, Urdu Wikipedia and CC-100 Urdu. The files contain document separators. All reported costs refer to the processed corpus. Restoring that file does not undo cleaning performed before the project.

| Experiment | What changes? | What it can establish |
|---|---|---|
| Tier 0 | Shape of p, alphabet size, table precision | When rounding is expensive and when each algorithm is fast |
| Tier 1 | Previous one or two Urdu characters | How prediction context changes quantization cost |
| Tier 2 | One fixed token model or one preceding BPE token | How a large vocabulary affects the minimum tick requirement |
| Tier 3 | Full neural prediction vectors | Sensitivity to a much larger output vocabulary |
| Round trip | Actual bits written and recovered | Whether a real coder can use the resulting table losslessly |

### Common protocol

All methods receive the same probability vector and the same tick budget within each comparison. Every output must have one count per symbol, positive counts and the requested sum. The runner checks that greedy and threshold agree in KL and that neither rounding rule beats the optimum beyond numerical tolerance. We use 1% of model cost as a practical target for the Urdu count models.

We timed the synthetic runs with validation included. Threshold evaluates many logarithmic or exponential terms but can avoid millions of heap updates. Its advantage therefore depends on how large M is relative to the alphabet.

**Speed.** For σ = 256 the threshold method stayed faster in the measured median from M = 16,384 onward over the shared grid. At M = 262,144 greedy took about 15.9 times as long. For σ = 4,096 at that same M the ratio was only 1.63. Timing includes validation and depends on the implementation. The naive repair code later changed, so earlier naive timings describe an older version.

![Synthetic timing measurements. The speed comparison is limited to pairs where both algorithms ran.](project/results/tier0/analysis/figures/fig_runtime.png)

The synthetic run contains 23,259 paired greedy and threshold comparisons. The two measured overheads agreed throughout. An equal objective value can come from different tables when gains tie.

<!-- page -->

## 6. Synthetic distributions and scaling

The full grid covers σ = 2, 16, 256 and 4,096. It includes uniform distributions, power-law tails (Zipf), geometric decay, one dominant outcome, Dirichlet draws, softmax probabilities, head-and-tail mixtures and powers-of-two probabilities. These let us isolate the effect of distribution shape without changing the text. There were 34,275 distribution/precision groups and 126,084 measurement rows with zero recorded errors. Greedy was skipped beyond 2¹⁸ ticks.

**Why can one extra precision bit help by different amounts?** Doubling M halves a tick's width. Write qᵢ = pᵢ + δᵢ. When every pᵢ is positive and errors are small relative to pᵢ, expanding the logarithm gives

> D(p ‖ q) ≈ Σᵢ δᵢ² / (2 pᵢ ln 2).

The linear terms cancel because the errors sum to zero. If errors scale like 1/M for a fixed alphabet, the cost then scales roughly like 1/M². One extra bit can cut overhead to a quarter.

That approximation breaks down for tiny probabilities. For example, if p = (1, 0), the best table is (M−1, 1). The cost is exactly −log₂(1−1/M), approximately 1/(M ln 2). Doubling M now roughly halves the cost. Across the tested range for σ = 256 and M/σ ≥ 32, fitted decay exponents were about 2.05 for Dirichlet α = 1 and 1.10 for α = 0.1. These are empirical slopes over a finite range. They are not universal bounds.

![When M doubles, a slope of magnitude two means the overhead falls to about a quarter.](project/results/tier0/analysis/figures/fig_overhead_vs_M.png)

### Interpreting the fitted slopes

The analysis fits straight lines on logarithmic axes above the chosen precision cutoff. It summarizes draws within the same distribution family and parameter setting. Pooling all families would make the result depend on the arbitrary number of examples of each type. Exact zeros are excluded from logarithmic fits.

<!-- page -->

## 7. Urdu character prediction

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

![The middle panel marks the 1% target. The last panel compares KL with the probability added below one tick, scaled by 1/ln 2.](project/results/tier1/analysis/figures/fig_tier1_overhead.png)

At 16 bits for order 2, expected KL was +0.00379. Realized excess was about −0.00175. Observed rare symbols below the tick floor contributed roughly −0.00565 while other symbols contributed +0.00390. This follows the expected-versus-realized distinction in Section 1.

**Limits.** The main fitting split shares 2,357 distinct stripped lines of at least 30 characters with the test split. This could favor repeated text. A separate training sample had no matches under that check. Its order-2 test cross-entropy was 3.1712 and 16-bit KL was 0.00561. Its alphabet also changed to 329, so the difference cannot be attributed to overlap alone. The character pipeline normalizes, trims and maps rare characters to an unknown ID. Those steps lose information, which is why the exact file test uses BPE.

<!-- page -->

## 8. A 50,000-token vocabulary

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

At 16 bits the selected bigrams cost 3.22635 extra bits per token with naive rounding, 3.26936 with largest remainder and 1.50085 with either optimal method. All 303 paired greedy/threshold comparisons in Tier 2 agreed in overhead within 1 part in 10 billion. The full run recorded 3,030 measurements and no errors. Seven workers shared the machine, so use a serial run for speed claims.

![The 1% target is crossed at 18 bits for the unigram and at 19 for the selected bigrams.](project/results/tier2/analysis/figures/fig_tier2_cost.png)

The full-stream unigram test cost was 10.7710 bits per token. The selected bigram cost was 8.7832 on its covered subset. A fair model-quality comparison would evaluate both on identical positions. Likewise, bits per character and bits per token cannot be compared directly. Use bits per original byte when comparing complete encodings of the same file.

<!-- page -->

## 9. Neural next-token probabilities

### Sampling the full distribution

We used the pretrained [Qwen2.5-0.5B base model](https://huggingface.co/Qwen/Qwen2.5-0.5B) in the Ollama Q8_0 build. Q8 describes how model weights are stored. Our 18-, 20- and 22-bit settings control the total frequency budget for output probabilities. The two precisions affect different parts of the experiment.

With random seed 0, we shuffled the test document indices and took 32 distinct documents of at least 65 model tokens each. In each document we sampled one target position with 64 preceding tokens. Each context has equal weight. We used the model's own tokenizer and extracted all 151,936 scores using llama-cpp-python 0.3.38. For numerical stability we subtracted the largest score before applying softmax.

> pᵢ = exp(zᵢ − max z) / Σ over all j of exp(z[j] − max z)

The top 20 tokens held 82.53% of the mass on average. Renormalizing only those tokens would discard the rest and remove most of the minimum-tick constraint. Keeping every output requires at least 18 bits because 2¹⁷ < 151,936 ≤ 2¹⁸.

### Results in extra bits per token

| Precision | Naive | Largest remainder | Threshold | Realized excess, threshold |
|---|---:|---:|---:|---:|
| 18 bits | 1.7916 | 3.7294 | 1.1686 | 1.2134 |
| 20 bits | 0.2309 | 0.6290 | 0.1952 | 0.2101 |
| 22 bits | 0.0425 | 0.1200 | 0.0403 | 0.0452 |

The first three method columns give mean expected KL. The last column uses the 32 observed target tokens. Greedy matched threshold on all 32 contexts at 18 bits. We omitted greedy at larger budgets because it processes each extra tick separately. Across all settings the run produced 320 measurements without recorded errors.

At 18 bits, the optimal table reduced overhead by (1.7916 − 1.1686) / 1.7916 ≈ 34.77% relative to naive rounding. At 22 bits the absolute gap fell to about 0.0023 bits per token. The gain depends on the budget.

### What can be inferred

The 10th and 90th percentiles of threshold KL at 18 bits were 1.130 and 1.227. These summarize variation across the sampled predictions. The sample is too small to estimate a general Urdu compression rate. We measured local probability costs with one model and made no neural file-compression claim.

<!-- page -->

## 10. Verification and conclusions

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

### Conclusions

The best next tick goes to the symbol with the largest marginal saving. This gives an exact greedy solution and a threshold method that avoids most per-tick updates at high precision. The experiments show why the choice matters most when a large alphabet uses much of the available budget. A useful precision decision combines the observed overhead curve with the application's cost target.

The working coder provides a separate check of correct reconstruction. A next step would be a complete conditional BPE coder with shared fallback rules for unseen histories, measured on the same positions as the unigram.

### Related work

- Witten, Neal and Cleary, [Arithmetic Coding for Data Compression](https://doi.org/10.1145/214762.214771) (1987), give the classical arithmetic-coding background. The interval example in Section 4 is a way to explain its central idea.
- Geiger and Böcherer, [Greedy Algorithms for Optimal Distribution Approximation](https://arxiv.org/abs/1601.06039), study approximations on the 1/M probability grid, including both directions of KL. Here the model goes first in D(p ‖ q). The project additionally requires a positive tick for every alphabet entry, even a zero-probability one.

The greedy principle is established in prior work. This project contributes implementations, controlled comparisons under a positive minimum frequency and an end-to-end test on Urdu text.
