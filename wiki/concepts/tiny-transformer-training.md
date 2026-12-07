---
type: Concept
title: Tiny Transformers under a two-minute budget
description: Compare approximately 1M and 2M dense Transformers with parameter-matched dilated CNNs.
tags: [architecture, transformer, cnn, mps, throughput]
---

# Tiny Transformers under a two-minute budget

The six-layer Transformers use three query heads sharing one KV head, full causal attention over a 512-token sequence, and no value embeddings. The [dilated CNNs](dilated-cnn-training.md) use ten residual layers with a 135-token receptive field. All four runs use the same 2K tokenizer, ClimbMix shards, 4,096 tokens per update, eager FP32, and AdamW on the M1 Pro. Each uses 5% learning-rate warmup and 20% warmdown, with five fixed-sample validation evaluations on 262,144 positions.

| Recipe | Width | MLP hidden width | Parameters | Estimated training FLOPs/token |
| --- | ---: | ---: | ---: | ---: |
| [1M dense GQA](../../experiments/dense-gpt-gqa-1m-vocab-2k.yaml) | 96 | 400 | 1,001,510 | 8,368,272 |
| [2M dense GQA](../../experiments/dense-gpt-gqa-2m-vocab-2k.yaml) | 144 | 624 | 1,999,910 | 15,538,320 |

The 160-update calibration runs were `350c78aa5ca8416789308a37698adf30` (1M) and `3ad7181ba0b542d393ebc813cf27659c` (2M). The training budgets use the same wall-time estimator as the CNN experiments. Token exposure can differ under that budget.

## Results

| Model | Wall time | Updates | Tokens | Steady tok/s | Final training loss (nats/token) | Final validation BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00M dense GQA | 1:50 | 800 | 3.28M | 34,845 | 4.742 | 2.288666 |
| 1.02M dilated CNN | 1:54 | 2,200 | 9.01M | 87,553 | 4.279 | 2.053678 |
| 2.00M dense GQA | 1:49 | 500 | 2.05M | 23,182 | 4.839 | 2.323039 |
| 2.02M dilated CNN | 1:57 | 1,300 | 5.32M | 50,852 | 4.287 | 2.046911 |

The CNNs processed 2.5 and 2.2 times as many tokens per second and reached lower validation loss at both parameter counts. The fixed count bigram baseline scored 2.190 BPB. Both Transformers were still improving at their final checkpoints and were above that baseline. This is an eager-FP32, single-seed time-budget comparison. Learning at matched token exposure and quality on longer-context tasks remain open.

MLflow runs `6ba5de2f21f94df2883f5e30b8888691` (1M) and `f8727cb540f64df68a29f0213c2e5f95` (2M) include the comparison plot and measured timing. Both final checkpoints were saved.
