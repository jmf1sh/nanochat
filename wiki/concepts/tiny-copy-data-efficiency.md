---
type: Concept
title: Exact-match copying in tiny language models
description: Test whether a dilated CNN learns from fewer ClimbMix bytes when it can retrieve a continuation from a prior matching token.
tags: [cnn, copy, data-efficiency, finite-width, experiments]
timestamp: "2026-12-08"
---

# Exact-match copying in tiny language models

The hypothesis is that a 1M-parameter dilated CNN with a causal copy path will reach lower held-out ClimbMix BPB at matched exposure. The strongest gain should occur when the correct continuation lies beyond the CNN's 135-token receptive field. The copy path retrieves the token after the last earlier occurrence of the current token within the same packed document. A learned scalar gate mixes a point mass on the candidate with the CNN distribution, starting at about 1% copy probability on eligible positions. The gate adds 129 weights at width 128. [Predictive dynamics overview](../documents/llms-epsilon-machines-research-overview.md) · [Taylor, 2026](https://aclanthology.org/2026.babylm-main.3/)

## Comparison protocol

- Use the existing [1M and 2M CNNs](dilated-cnn-training.md), plus a [tiny dense GQA model](tiny-transformer-training.md). At 1M, screen GQA shapes with depth/width pairs 4/128, 6/96, and 8/64 at about 1.0M parameters. Tune peak AdamW learning rate on 256 updates at 0.001 and 0.002. Select recipes by final tuning BPB.
- Reuse the fingerprinted 2K tokenizer and ClimbMix shards, eager MPS FP32, 512-token sequences, and 4,096 positions per update. Train from scratch with seeds 42, 43, and 44 and separate linear schedules for 1,024 and 4,096 updates. Use 5% warmup and 20% decay. The short and long budgets contain 4,194,304 and 16,777,216 packed positions.
- Monitor the first 262,144 packed validation positions. Score the final checkpoints on the next 262,144 positions with [the copy evaluator](../../scripts/copy_eval.py). Report aggregate BPB, candidate-correct positions inside and outside the receptive field, incorrect candidates, and absent candidates. For the copy model, repeat scoring with distant sources suppressed and with the path disabled.
- Use the short-budget held-out paired BPB difference as the primary result. Advance to 2M at a mean improvement of at least 0.02 BPB with an improvement for each of the three seeds. Report the later endpoint, time to 2.00 monitoring BPB if observed, processed bytes, and throughput. Record every attempt in MLflow and identify completed, failed, or pending work in the research log.

## Synthetic width probe

The [width probe](../../scripts/copy_width_probe.py) presents each model with fresh random key–value tables and scores the two later queries whose answers are outside the CNN receptive field. Each query has a deterministic teacher target, so the mean answer-token cross-entropy is its continuation KL in nats per query. Compare each initialized model with its own first-order linearization, at widths 8, 16, 32, and 64 with fixed depth and matched SGD. Measure empirical NTK change on a fixed set of target log probabilities and record the nonlinear and linearized curves. A gap that varies with width motivates testing higher-order approximations.

## Calibration

Each architecture completed a 128-update MPS smoke test. The copy checkpoint reloaded at step 128 and reproduced validation BPB to within 0.000001. The three selected 1M recipes all use a peak learning rate of 0.002. The GQA winner uses four layers, width 128, four query heads, one KV head, and an MLP width of 320.

| Model | 256-update tuning BPB | Training MLflow run |
| --- | ---: | --- |
| Plain CNN | 2.629495 | `116b00d1a023458cbf5865f9a6d5f56c` |
| CNN + copy | 2.497749 | `3e2db130c53145ae8809042e030a82e6` |
| Selected GQA | 2.466897 | `352580cf000846e3b2354f78bf0481e3` |

The training stream contains 12,795,441 text bytes by update 1,024 and 51,123,516 by update 4,096, both before the first wrap. These counts replay the same packer and exclude zero-byte special tokens.

## 1M short-budget result

Completed all nine 1,024-update runs. The separate scoring slice contains 262,030 scored tokens and 798,722 bytes after removing zero-byte special tokens. Values below are means over seeds 42, 43, and 44. Wall time includes setup, validation, and checkpointing.

| Model | Learned parameters | Held-out BPB | Wall seconds |
| --- | ---: | ---: | ---: |
| Plain CNN | 1,015,808 | 2.100341 | 57.4 |
| CNN + copy | 1,015,937 | 1.967565 | 62.9 |
| Tuned GQA | 1,015,842 | 2.063206 | 110.4 |

The copy CNN improved by 0.133, 0.134, and 0.131 BPB in the paired comparisons, clearing the 2M replication threshold. In the trained copy model, restricting retrieval to the receptive field raised aggregate BPB to 1.989730. Disabling retrieval raised it to 2.109394.

| Scoring slice | Tokens | Plain CNN BPB | Copy CNN BPB | Copy CNN with local-only retrieval BPB |
| --- | ---: | ---: | ---: | ---: |
| Correct local candidate | 26,881 | 2.241 | 0.594 | 0.594 |
| Correct distant candidate | 6,073 | 2.009 | 0.509 | 2.059 |
| Incorrect candidate | 94,930 | 2.179 | 2.269 | 2.246 |
| No candidate | 134,146 | 2.020 | 2.023 | 2.023 |

The aggregate improvement came from correct candidates, with a penalty on incorrect candidates. Useful retrieval extends beyond the receptive field, and local retrieval delivers most of the aggregate gain on this slice.

| Model | Training MLflow runs in seed order 42, 43, 44 |
| --- | --- |
| Plain CNN | `825b32911c22427d87808a2b2fed75a7`, `7b39bfe69d0c44b1b93dac022f294166`, `c8353c819d9a4594be5250791cfa7509` |
| CNN + copy | `d8e9b731c58f4b64a399c5b0a4ff05d6`, `6ab624305c43451da5c8af19735201d6`, `20261a33bf764d22b59bd1dd16e12a1f` |
| Tuned GQA | `b615ebdbd2d241ad8e24ee2f7932fcb7`, `39bb04f462674c35a932a12a49cbfc78`, `2c7527ff50234223ad4bd966eabb2d85` |

The training runs store the exact recipes as `experiment.yaml`. Evaluation runs are named `heldout-` followed by the checkpoint tag and store per-slice and ablation results in `copy-heldout.json`.

## 1M long-budget result

After 4,096 updates and 51,123,516 bytes, the copy CNN retained its advantage on the separate scoring slice. Each row is the mean of three seeds. The crossing columns use the first sampled checkpoint at or below 2.00 BPB on the monitoring slice, sampled every 256 updates.

| Model | Final held-out BPB | Bytes at 2.00 BPB | Seconds at 2.00 BPB | Final wall seconds |
| --- | ---: | ---: | ---: | ---: |
| Plain CNN | 1.924344 | 42,600,778 | 180.1 | 217.6 |
| CNN + copy | 1.808805 | 12,795,441 | 60.7 | 242.9 |
| Tuned GQA | 1.839957 | 25,563,784 | 210.8 | 426.0 |

The copy CNN used about 70% fewer bytes than the plain CNN and 50% fewer than tuned GQA at the first measured crossing. It took 11.6% longer than the plain CNN to process the full text budget. The paired endpoint margin over the plain CNN was 0.115 to 0.116 BPB. Disabling copy raised held-out BPB to 1.924603, and restricting it to the receptive field raised BPB to 1.826810.

| Model | Training MLflow runs in seed order 42, 43, 44 |
| --- | --- |
| Plain CNN | `9c2dc54e1f80469ba0add6724f91a86b`, `3b712ac1edd34739a6b3cf182f891d6d`, `ccc78915e3404910b1b1822f1b731ecf` |
| CNN + copy | `fff000e5831949bc8a6a20ad3b97c3b5`, `fa0dfd23429543298c94054d23f9a5e5`, `c77084d1b78f4fc7801a5e77944a96b4` |
| Tuned GQA | `0fc5c1230cc149c4826f61ce646241a6`, `64db3835fa544526b9fce6e19ce374af`, `b9bf60c533bb45b8a8ca83d65f7cfa26` |

## 2M short-budget replication

The replication uses the existing width-200 CNN and six-layer width-144 GQA shape. The 256-update learning-rate screen again selected 0.002 for all three models. The copy gate adds 201 learned parameters. After 12,795,441 text bytes, the copy CNN improved held-out loss by 0.1255 to 0.1264 BPB across the three paired seeds.

| Model | Learned parameters | Held-out BPB | Wall seconds |
| --- | ---: | ---: | ---: |
| Plain CNN | 2,019,200 | 2.022769 | 93.7 |
| CNN + copy | 2,019,401 | 1.896875 | 95.3 |
| GQA | 1,999,910 | 1.967196 | 204.5 |

Disabling the 2M copy path raised loss to 2.026187 BPB. Restricting it to local matches raised loss to 1.917101 BPB. The incorrect-candidate slice rose from 2.128 BPB on the plain CNN to 2.210 with copying, while the distant correct slice fell from 1.886 to 0.496 BPB.

| Model | Training MLflow runs in seed order 42, 43, 44 |
| --- | --- |
| Plain CNN | `5beb8bc68cd64d1d9f7a5571d7696ee6`, `4d8fb84581c24fb0a33d83b234da9402`, `1f6f8a47590f44dbb4b0de33bddb6043` |
| CNN + copy | `742f2576675a46de9f3ab6460ab32578`, `a82f9e2d114649468838a34be41e020d`, `59e3022a4edd41188af7b1c1ed0a0655` |
| GQA | `0dbc28810fb2479aa0fa63deda125773`, `e3a49f7335f4401e9cb466487492e7cd`, `5b690b2f143f4dcfbf72364f3620f227` |

## 2M long-budget progress

Seeds 42 and 43 finished training. The coordinator was suspended before seed 44 after the Mac reported 1–3% battery and discharging while connected to AC. The separate scoring pass for this group is pending.

| Seed | Plain CNN monitoring BPB | Copy CNN monitoring BPB | GQA monitoring BPB | First sampled crossing by GQA |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 1.886545 | 1.776412 | 1.659336 | 22.37 MB |
| 43 | 1.885577 | 1.775566 | 1.674379 | 25.56 MB |

Both seeds reached 2.00 monitoring BPB after 9.59 MB with copying and 15.98 MB with GQA. Plain CNN crossings were 25.56 MB and 22.37 MB. In both seeds, GQA had the lower endpoint loss at 51.12 MB. GQA seed 43 throughput declined from about 23.4K to roughly 10.6–14.5K tokens per second late in training, so wall-time interpretation for this group should account for the changed operating conditions.

| Model | Completed training MLflow runs in seed order 42, 43 |
| --- | --- |
| Plain CNN | `1aad83ed501f4e3684e239d9c303e228`, `9324beb2ba25468bafda9279687213f9` |
| CNN + copy | `5d9d89ea450a4e5090b90edbd617dd70`, `33123692ed264ff6a2bcb6ec1de2d843` |
| GQA | `048f0cddde79469dbd86638b8201738e`, `185d923ef2d7484b9a2a24878096317a` |

## Synthetic results

Means across seeds 42, 43, and 44 after 128 SGD updates on 2,048 fresh tables per seed. Each CNN pair starts with the same backbone weights. The probe uses 256 held-out tables and measures relative Frobenius change in the NTK on the target log probabilities of 16 fixed queries.

| Width | Plain linearized KL | Plain trained KL | Copy linearized KL | Copy trained KL | Copy NTK change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 3.444 | 3.439 | 2.944 | 1.850 | 2.60 |
| 16 | 3.398 | 3.379 | 2.827 | 0.443 | 2.42 |
| 32 | 3.302 | 3.244 | 2.542 | 0.060 | 0.96 |
| 64 | 3.142 | 3.031 | 1.934 | 0.016 | 1.00 |

The frozen-feature copy path improves answer prediction at every tested width. Training the copy model adds a larger gain, and the trained width-32 and width-64 models nearly solve the task. The copy NTK changes by roughly its initial norm or more by the endpoint. These measurements establish deviation from the initialization linearization for this task. Whether a higher-order approximation explains it remains open.
