---
type: Concept
title: Interpreting train loss and validation BPB
description: Explain the units, reductions, and probability interpretation of the base-training metrics.
tags: [metrics, cross-entropy, bpb]
---

# Interpreting train loss and validation BPB

At each position, the model assigns probability `p` to the actual next token. The prediction cost is `-ln(p)` nats.

## Training loss

The raw loss averages over the batch and token positions of one microbatch, skipping targets marked `-1`. The optimizer accumulates gradients across all microbatches. The trainer logs the bias-corrected exponential moving average of the **final microbatch** loss from each optimizer step, with decay 0.9.

Exponentiating the negative of a mean loss gives the geometric mean probability assigned to the actual target. For the logged moving average, the geometric mean is weighted by recency.

| Loss in nats/token | Geometric mean target probability |
|---:|---:|
| 10.40 | About 0.003%, the uniform reference for a 32,768-token vocabulary |
| 6.78 | About 0.11%, the final logged loss in the 74M CNN timing run |
| 4.61 | 1% |
| 2.30 | 10% |
| 0.693 | 50% |

On representative held-out text, population cross-entropy is the conditional entropy of the targets plus the model's excess prediction cost. A measured held-out cross-entropy near `ln(2)` suggests an upper bound near one bit per token on intrinsic uncertainty for that tokenizer and context, subject to sampling error. Training loss alone cannot establish that bound.

## Validation bits per byte

Validation BPB sums the next-token costs in bits and divides by the total bytes represented by the scored target tokens. Targets marked `-1` and special-token targets are excluded from both sums. Use the same held-out text and scoring settings across runs.

In the 74M CNN run, validation BPB fell from 3.046916 to 1.993916 over 256 steps. Validation scored up to 8,192 target positions before masking at each checkpoint. The [research log](../log.md) records the config, timing, and checkpoint.
