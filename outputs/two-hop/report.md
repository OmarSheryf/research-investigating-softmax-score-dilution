# Two-pass dependent retrieval

The [prespecified test](protocol.md) passed. At 128 records, ratio scaling improved exact chain accuracy over fixed half-scaling in all ten models. The mean gain was **38.4 percentage points** (paired 95% t interval 34.3 to 42.6). The models were trained through 32 records on the earlier independent-query task and frozen.

| Records | Ordinary | Fixed half | Ratio |
|---:|---:|---:|---:|
| 32 | 99.76% | 99.68% | 99.76% |
| 48 | 94.46% | 99.76% | 99.34% |
| 64 | 77.06% | 98.65% | 99.18% |
| 80 | 55.31% | 95.01% | 98.73% |
| 96 | 40.11% | 85.55% | 98.36% |
| 128 | 24.99% | 58.68% | 97.11% |

Both predictions must be correct. Fixed half-scaling led at 48. At 32 the ratio rule equals ordinary by construction. Every length uses 800 shared examples. Intervals reflect variation across training seeds conditional on this test set. Secondary comparisons are exploratory.

## Where errors arise at 128 records

| Measure | Ordinary | Fixed half | Ratio |
|---|---:|---:|---:|
| Correct first key prediction | 47.91% | 76.71% | 97.99% |
| Correct second answer given true key | 50.66% | 76.44% | 99.09% |
| Correct final answer after routing | 31.49% | 61.30% | 97.33% |
| Both final answers correct across an edit | 10.26% | 42.39% | 95.68% |

An external router copies the first prediction into the final query slot. For example, if key 42 stores 3, the next query should be key 3. A wrong route can still yield the correct answer because values repeat. The correct-key control shows that even with routing errors removed, ordinary RoPE struggles with the second lookup.

Changing just the value under the source key redirected the query to a different key. In 699 of 800 examples the correct answer changed too. The edit metric requires correct final answers before and after that change, restricted to those 699 pairs.

The result supports using the frozen rule for a chain of externally connected retrievals. The router supplies the dependency, and only eight keys can be destinations. This leaves open whether the model can infer the second key internally in a single pass. Test that next by withholding the destination key at inference and training a single-query model on the same chains, retaining the edit check and a short-context acquisition test.

## Reproduction

The [evaluation run](https://github.com/OmarSheryf/research-investigating-softmax-score-dilution/actions/runs/52039352869) reused the [cap-32 checkpoints](../ratio-replication/) without updates. Run `python outputs/two_hop.py 336` for each seed in 336 through 435 stepping by 11, or dispatch the [workflow](../../.github/workflows/two-hop.yml). Run `python outputs/analyze_two_hop.py` to rebuild [results](results.json) from the 60 published prediction files.

Each filename gives seed and length. Each cell stores source and destination regions, replicate and truth tuples (destination, answer, edited destination, edited answer). Policy arrays contain original predictions followed at 128 by edited predictions. Each triple is predicted key, routed answer and correct-key control answer. The control reuses the routed answer when the keys agree.
