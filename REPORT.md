# Optimal probability quantization for arithmetic coding

A language model assigns probabilities to possible next symbols. An arithmetic coder uses whole numbers to divide its current interval. How should we round the probabilities to waste the fewest bits?

## The problem

With k bits of precision, we have M = 2^k slots, called ticks. Each symbol gets at least one tick so it can always be encoded. If symbol i receives fᵢ ticks, the coder uses qᵢ = fᵢ / M in place of the model probability pᵢ. The counts must add up to M.

> Expected extra bits per symbol = KL(p ‖ q) = Σᵢ pᵢ log₂(pᵢ / qᵢ).

KL measures the average extra cost if symbols follow the model. A particular message can cost less when rounding gives more probability to symbols that occur unusually often.

## Who gets the last tick?

Suppose A, B and C have probabilities 0.75, 0.20 and 0.05. We have eight ticks. Start with one each. A wins the next four. Now we have (5, 1, 1) and one tick left.

| Symbol | Current ticks | Bits saved by one more tick |
|---|---:|---:|
| A | 5 | 0.1973 |
| B | 1 | 0.2000 |
| C | 1 | 0.0500 |

B wins. The final table (5, 2, 1) costs 0.0668 extra bits per symbol. Giving the last tick to A instead costs 0.0695.

## Why greedy is optimal

Minimizing KL is equivalent to maximizing Σᵢ pᵢ log₂ fᵢ. Increasing a count from j to j + 1 saves pᵢ log₂(1 + 1/j) bits on average. Each symbol's savings decrease as its count grows.

The best remaining gain for each symbol is therefore its next one. Taking the largest of these repeatedly selects the largest available gains overall, in a legal order. No other table can save more with the same number of ticks.

# What the experiments showed

We compared two rounding rules with two optimal methods. Naive rounding fixes the total by adjusting the largest counts. Largest remainder uses the fractional deficits. Greedy uses a heap to find the best next tick. Threshold searches for a cutoff, assigns all gains above it together, then uses greedy for any ticks left.

## Tier 0 · Synthetic distributions

Across 34,275 distribution and precision combinations, greedy and threshold agreed in expected cost wherever both ran. For 256 symbols at 262,144 ticks, threshold was about 15.9 times faster by median runtime. Greedy can win when few ticks remain.

With S symbols, greedy takes O(S + (M − S) log S) time. Threshold takes O(BS + L log S) for B scans and L leftover ticks. Both use O(S) space. For a trial cutoff, count how many gains exceed it. If too many qualify, raise the cutoff. Otherwise lower it. Keep the feasible side and finish any ties greedily.

## Tiers 1 and 2 · Urdu characters and tokens

We mixed observed counts with shorter histories using Witten–Bell smoothing, so even unseen symbols had positive probability. We measured the first tested precision where expected overhead fell below 1% of the model's test cost. A token is a chunk of text learned by byte-pair encoding (BPE).

| Prediction model | Test coverage | First below 1% |
|---|---:|---:|
| Previous Urdu character | 99.04% | 13 bits |
| Previous two characters | 99.00% | 14 bits |
| BPE, same table everywhere | 100% | 18 bits |
| BPE, 100 common previous tokens | 43.74% | 19 bits |

At 16 bits, 50,000 BPE symbols already consume 50,000 of 65,536 ticks. Only 15,536 remain to favor likely tokens. On the selected bigrams, optimal allocation cost 1.50 extra bits per token, compared with 3.23 for naive rounding and 3.27 for largest remainder.

The character model used the first 90% of validation text by approximate length for counts. Some long lines also occur in the test file. The BPE models used training data. The bigram result applies only to the covered positions. A bit per character and a bit per token measure different units.

# Neural predictions and a lossless test

## Tier 3 · Qwen2.5-0.5B Base Q8

We sampled one next-token prediction from each of 32 distinct Urdu test documents using 64 preceding tokens and seed 0. We kept all 151,936 output probabilities. The top 20 held only 82.53% of the probability on average.

Mean expected overhead in bits per token across the 32 predictions is shown below. Lower is better.

| Precision | Naive | Largest remainder | Threshold |
|---|---:|---:|---:|
| 18 bits | 1.792 | 3.729 | 1.169 |
| 20 bits | 0.231 | 0.629 | 0.195 |
| 22 bits | 0.043 | 0.120 | 0.040 |

Greedy matched threshold on all 32 predictions at 18 bits. We skipped greedy at higher precisions because it assigns one tick at a time. These results describe a small sample from one model.

## Could we recover the original file?

Yes. We used a single 18-bit BPE table for the entire file. The encoder narrowed a numerical interval for each token and wrote the bits shared by its endpoints. The decoder repeated those divisions, recovered the token IDs and expanded them back into bytes.

> All 2,806,022 tokens and all 20,192,403 original bytes matched. The payload used 3,803,640 bytes, or 18.84% of the original size.

This assumes a shared tokenizer, frequency table and token count. The ratio includes the effects of modeling and tokenization. The coder itself used just 1.25 bits above the table's ideal cost for the entire stream before two padding bits.

## Conclusion

When many symbols compete for a limited number of ticks, allocating each tick by its expected saving can substantially reduce waste. The threshold method preserves that benefit while avoiding most individual tick decisions at high precision.

## References

Witten, Neal & Cleary (1987). Arithmetic Coding for Data Compression. DOI 10.1145/214762.214771.

Geiger & Böcherer (2016). Greedy Algorithms for Optimal Distribution Approximation. arXiv 1601.06039.
