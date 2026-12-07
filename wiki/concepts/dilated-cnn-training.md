---
type: Concept
title: Deeper dilated residual CNNs under a two-minute budget
description: Compare two ten-layer causal CNNs with a 135-token receptive field near 1M and 2M parameters.
tags: [architecture, cnn, mps, throughput]
---

# Deeper dilated residual CNNs under a two-minute budget

Both models reuse the residual causal convolution blocks of the [672K CNN](sparse-attention-throughput.md#shallow-672k-causal-cnn-at-2k-vocabulary). The ten blocks alternate unit dilation with rates 2, 4, 8, 16, and 32. For width-three kernels and stride one, the receptive field is one plus twice the sum of dilations. A prediction can use the current input and up to 134 earlier tokens, compared with six earlier tokens in the three-layer reference. The two recipes vary latent width while holding depth and context fixed.

| Recipe | Width | Total parameters | Estimated training FLOPs/token |
| --- | ---: | ---: | ---: |
| [1M profile](../../experiments/causal-cnn-dilated-1m-vocab-2k.yaml) | 128 | 1,015,808 | 4,521,984 |
| [2M profile](../../experiments/causal-cnn-dilated-2m-vocab-2k.yaml) | 200 | 2,019,200 | 9,657,600 |

Both use the 2K tokenizer, the same packed ClimbMix train and validation shards, 512-token sequences, 4,096 positions per optimizer update, eager FP32, and AdamW on the M1 Pro. Use a 160-update calibration of each size to select about 120 seconds of wall time, including five fixed-sample BPB evaluations at 262,144 validation positions. Each run warms up the learning rate over 5% of its updates and decays it over the final 20%. The 672K reference's early curve uses a longer schedule and its first two minutes precede decay. The budget matches approximate wall time, so models can see different token counts.

Calibration runs used the same data and recorded 160 updates in MLflow runs `5f0f2c7e28a04801a39aea32f867d031` (1M) and `30cbbb9eef584c258125aa6c8c20552c` (2M).

## Results

| Model | Wall time | Training step time | Updates | Tokens | Steady tok/s | Final training loss (nats/token) | Final validation BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.02M dilated | 1:54 | 1:43 | 2,200 | 9.01M | 87,553 | 4.279 | 2.053678 |
| 2.02M dilated | 1:57 | 1:45 | 1,300 | 5.32M | 50,852 | 4.287 | 2.046911 |

The shallow 672K reference reached 2.049240 BPB after 4,500 updates (18.43M positions) at 105.4 seconds of timed training steps. Both dilated CNNs reached a similar early held-out loss after about the same training-step time and fewer model tokens. The 2M model reached 0.007 lower BPB than the 1M model while processing 41% fewer tokens. This is a single-seed comparison. It measures next-token loss and leaves the usefulness of the extra context on long-context tasks open.

MLflow runs `c14954e6de07458eadbdcdb0a4b81f07` (1M) and `2e498873cb3f43108ceda224f2d4e11f` (2M) include the comparison plot and timing summary. Both final checkpoints were saved.
