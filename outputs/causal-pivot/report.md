# What restored first-hop retrieval?

The [prespecified query swap](protocol.md) produced **no clear net rescue**. With ordinary positional scoring, substituting the compressed run's pre-rotation query vectors across all layers changed accuracy from 48.85% to 49.04%. The mean change was +0.19 percentage points (paired 95% t interval −0.24 to +0.62). It fixed 87 answers and broke 72 across 8,000 model-example observations. Five of ten seeds improved.

## What made a difference

| Intervention in ordinary execution | Accuracy | Change in points | Paired 95% interval |
|---|---:|---:|---:|
| Ordinary baseline | 48.85% | — | — |
| Compressed queries before rotation | 49.04% | +0.19 | [−0.24, +0.62] |
| Compressed keys before rotation | 60.85% | +12.00 | [+7.06, +16.94] |
| Compressed values | 49.04% | +0.19 | [−0.17, +0.55] |
| Incoming query residual at layer 3 | 60.98% | +12.13 | [−6.07, +30.32] |
| Match compressed attention entropy | 47.55% | −1.30 | [−2.04, −0.56] |
| Compressed rotation only for the read query | 80.05% | +31.20 | [+28.58, +33.82] |
| Compressed rotation for every token | 98.29% | +49.44 | [+44.37, +54.50] |

Except where indicated, interventions span all three layers. The read-query rotation change affects how that position scores its visible keys and leaves all earlier token states ordinary. It beat the query transplant on every seed. Transplanting keys also beat transplanting queries on every seed. These interventions interact, so the gains cannot be added to attribute a fraction of the total effect.

Reverse swaps support that distinction. In the compressed run, ordinary queries retained 98.11% accuracy, ordinary keys yielded 79.59% and ordinary read-query rotation yielded 62.34%. Shifting compressed queries to a different example in ordinary execution reduced accuracy to 13.38%. The queries clearly carry example-specific information, but the matched compressed queries alone did little to repair ordinary retrieval.

## Which layers matter?

Compressing all rows in layer 1, 2 or 3 alone yielded 54.00%, 62.79% and 74.56% respectively. Layers 2 and 3 together reached 91.64%. Layer 3 has no later layer in which earlier positions could affect the readout, so changing only its read row gives the same accuracy as changing every row there. Layer 1 input swaps are inert by construction.

The entropy control adjusts a positive scalar for each read head, preserving the ordering of its logits. Average absolute mismatch was 0.00038 nats, with a worst case of 0.94 nats under the finite search range. Matching concentration this way did not reproduce the gain. This leaves open other ways softmax competition could affect retrieval.

## Scope and next experiment

This is a single first lookup on synthetic data with ten reused checkpoints and 800 shared fresh examples. It does not test a latent multi-hop query. The motivating [cross-loop query study](https://arxiv.org/abs/2610.34639) changed reasoning loops in a different architecture. Here we changed positional policy in the same frozen network. Secondary comparisons are exploratory. Intervals describe variation over training seeds conditional on the examples. Head indices are model-local and may perform different functions across seeds.

The reverse geometry control compresses only the prefix. This yields an exploratory 2 × 2 comparison. Compressing the prefix added 13.49 points with ordinary read geometry and 18.24 points with compressed read geometry. The difference was positive for all ten seeds, averaging +4.75 points (paired 95% interval +2.20 to +7.30). This interaction is measured on the accuracy scale.

Next, confirm the interaction on fresh data and swap prefix keys alone under each read policy. Track the correct value token's rank, margin to its strongest competitor and attention mass by head. This would test whether the prefix contributes mainly through key formation or through other changes.

## Reproduction

The [workflow run](https://github.com/OmarSheryf/research-investigating-softmax-score-dilution/actions/runs/52041692891) used all ten [cap-32 checkpoints](../ratio-replication/). Run `python outputs/causal_pivot.py 336` for each seed from 336 through 435 stepping by 11, then `python outputs/analyze_pivot.py`. The latter uses only the standard library. Baseline logits were checked against both published forward passes for every batch.

[All 152 conditions](metrics.md) · [Paired results by seed](results.json) · [Intervention code](../causal_pivot.py) · [Analysis](../analyze_pivot.py)

In each seed JSON, a and b identify the two target regions and rep identifies the batch. Predictions are first-read class IDs aligned with truth. A three-bit policy selects ordinary (0) or ratio (1) in successive whole layers. Rescue and reverse identify direction. A layer number follows the intervention name, with optional one-based head suffix. Repeated residual replacement overwrites earlier read-position changes, so its all-layer row duplicates layer 3.
