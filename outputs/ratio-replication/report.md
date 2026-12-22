# Does the ratio rule transfer to newly trained models?

**Yes at four times the training length.** All ten fresh seeds improved when the model trained through 32 records was tested at 128. The model had to retrieve two values and predict their sum modulo eight. Ordinary RoPE yielded 28.5% correct, fixed half-scaling 59.4% and training-span ratio scaling 96.5%. The paired gain over fixed scaling was **37.1 percentage points** (95% t interval 34.0 to 40.2). The smallest seed gain was 33.4 points. The [prespecified criterion](protocol.md) was a positive lower bound.

Both scaling methods preserve the first 16 tokens of query–key distance. Fixed scaling halves the excess. Ratio scaling compresses the excess just enough to fit the maximum separation into the training span. At 32 → 128 the factor is 0.207. All records remain visible under the same causal mask.

| Training records | Test records | Ordinary | Fixed half | Ratio | Ratio gain over fixed, points |
|---:|---:|---:|---:|---:|---:|
| 32 | 48 | 94.5% | 99.5% | 99.0% | −0.5 |
| 32 | 64 | 77.0% | 98.1% | 98.6% | +0.5 |
| 32 | 80 | 55.3% | 94.4% | 98.3% | +3.9 |
| 32 | 96 | 42.6% | 85.6% | 97.7% | +12.1 |
| 32 | 128 | 28.5% | 59.4% | 96.5% | +37.1 |
| 64 | 80 | 94.0% | 97.7% | 96.5% | −1.1 |
| 64 | 96 | 85.5% | 97.1% | 96.4% | −0.7 |
| 64 | 128 | 63.3% | 94.3% | 94.8% | +0.5 |

At 32 → 128, accuracy on both fact readouts rose from 59.5% under fixed scaling to 96.8% with ratio scaling. Each query reached 99.25% when its target was in the first fifth. These readouts share hidden states with the composition head, so the association alone cannot establish mediation.

At 64 → 128 the ratio factor is already close to half (0.471). The difference in composition was uncertain (95% interval −0.21 to +1.18 points). Fixed scaling led at 64 → 80 and 64 → 96. Within the training range, ratio uses the ordinary predictions by construction.

## Scope and reproducibility

All 20 branches passed the short-task check. Each pair shared a prefix, so the independent unit is the training seed. Each length used 800 fresh examples shared across seeds and conditions. Intervals describe training variation conditional on those examples. Secondary comparisons are exploratory. The experiment changes positional scoring while retaining softmax. It cannot establish a denominator-based cause of long-context failure or predict performance in production language models.

The [first launch](https://github.com/OmarSheryf/research-investigating-softmax-score-dilution/actions/runs/51039848986) stopped during acquisition logging because the earlier script expected a 128-record score. The [completed run](https://github.com/OmarSheryf/research-investigating-softmax-score-dilution/actions/runs/51040232123) used the same seeds and protocol after correcting the logging length. Python 3.11.18 and PyTorch 2.13.0+cpu ran on GitHub-hosted Ubuntu runners.

Run `python outputs/analyze_replication.py` from the repository root to regenerate [all metrics](metrics.md) and [seed-level results](results.json) from the per-seed files. Each directory contains the shared and final checkpoints, acquisition results and twelve evaluations. To retrain, run the [workflow](../../.github/workflows/replicate.yml) or use `python outputs/replicate_ratio.py 336 --root fresh` for each protocol seed, replacing 336 each time. The runner requires a new seed directory.

The next test should hold the formula fixed and change the task. A two-hop lookup where the first value selects the next key would test whether the benefit extends to dependent retrieval.
