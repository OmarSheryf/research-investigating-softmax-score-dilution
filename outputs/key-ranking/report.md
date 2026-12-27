# What did compressed keys change?

**The prefix and query interaction replicated on fresh examples.** Compressing the prefix increased accuracy by 14.35 percentage points with ordinary read scoring and 17.90 with compressed scoring. The difference was positive in all ten models, averaging **+3.55 points** (paired 95% t interval +1.94 to +5.16). The [previous exploratory estimate](../causal-pivot/report.md) was +4.75. This meets the [prespecified criterion](protocol.md) using the same ten frozen models.

## Separating keys, values and the read query

Each digit in KVR switches one component from ordinary (0) to compressed (1). K and V select the prefix's key and value vectors before rotation from full donor runs on identical inputs. R controls the positional rotation used to score visible tokens at the first query. That position recomputes its own key, value and residual at each layer. A key-only swap changes the vectors used by the reader. Producing those vectors still requires a compressed donor run in this experiment.

| KVR | Changed components | First-read accuracy | Mean rank ↓ | Ranked first | Mean margin | Mean mass |
|---|---|---:|---:|---:|---:|---:|
| 000 | None | 47.73% | 18.50 | 36.53% | −4.05 | 32.99% |
| 001 | Read scoring | 80.60% | 13.37 | 74.86% | +0.10 | 69.09% |
| 010 | Values | 48.08% | 18.50 | 36.53% | −4.05 | 32.99% |
| 011 | Values and read scoring | 80.03% | 13.37 | 74.89% | +0.10 | 69.09% |
| 100 | Keys | 60.88% | 6.46 | 52.43% | −0.87 | 47.48% |
| 101 | Keys and read scoring | 98.31% | 1.36 | 95.94% | +3.72 | 88.88% |
| 110 | Keys and values | 62.08% | 6.46 | 52.43% | −0.87 | 47.48% |
| 111 | All | 98.50% | 1.36 | 95.93% | +3.72 | 88.88% |

Accuracy is the model prediction. Other columns track the exact target value token in a head selected separately for each seed on 400 calibration examples. Margin is the scaled attention logit for the correct position minus the strongest alternative among the other 257 visible positions. Rank one includes ties. Mass is its softmax weight. Eight selected heads were in layer 3 and two in layer 2. Across all 12 heads, the average top-one rate also rose from 22.33% to 28.26% for 001 → 101. The selected head is a diagnostic, not an average head.

## How much did keys contribute?

- Holding ordinary values fixed, switching keys improved all ten models under both read policies. The gain was +13.15 points with ordinary scoring (95% interval +7.69 to +18.61) and +17.71 with compressed scoring (+11.39 to +24.04).
- With compressed scoring, switching values alone from 001 to 011 changed accuracy by −0.58 points. Switching them after keys from 101 to 111 added +0.19 points (+0.04 to +0.34). The latter is small but measurable.
- Along the keys-first path, the key interaction was +4.56 points. The subsequent value interaction was −1.01 points, giving the total +3.55. This decomposition depends on intervention order.

## When did ranking and answers change together?

For 001 → 101, key swaps corrected 1,465 answers and damaged 48 across 8,000 model-example observations. The selected head ranked the target higher in 1,405 of the corrections. In an exploratory breakdown, the target moved from below first to first in **1,349 of 1,465 corrections (92.1%)**. It fell from first in 33 of 48 newly wrong answers. It also rose to first in 412 cases where the answer was already correct and five where it stayed wrong.

The swaps establish that changing keys can alter accuracy in this setup. Rank, margin and attention mass move together. The counts cannot establish which change caused recovery. This experiment uses the first read of a synthetic lookup, with no internal multi-hop requirement. Intervals measure variation across ten paired training seeds conditional on shared examples. Only the combined interaction was confirmatory.

## Next test

Separate ordering from concentration in a held-out head intervention. Swap the correct position's attention weight with the highest-ranked distractor, keeping the weight distribution and entropy fixed. Compare with swapping two distractors and with rank-preserving temperature changes. Include reverse swaps in successful runs. Known target positions make this an oracle diagnostic, not a deployable retrieval rule.

## Reproduction and data

[Completed run](https://github.com/OmarSheryf/research-investigating-softmax-score-dilution/actions/runs/52043882505) · [Experiment](../key_ranking.py) · [Analysis](../analyze_key_ranking.py) · [Results](results.json)

Run `python outputs/analyze_key_ranking.py` to regenerate results from the ten gzip JSON files using the Python standard library. To repeat inference, dispatch the [workflow](../../.github/workflows/key-ranking.yml) or run `python outputs/key_ranking.py 336` for each seed from 336 through 435 stepping by 11. Each file contains 25 calibration and 50 test batches of 16 examples. In each run, heads are indexed by example, then layer-major head, then rank, margin and mass. All eight conditions share each test input. Both endpoints passed logit checks against the published implementations. The analysis validates aligned labels and target positions, complete grids and diagnostic ranges. Results contain seed-level effects, pooled metrics, per-head summaries and transition counts.
