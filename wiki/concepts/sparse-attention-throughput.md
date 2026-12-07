---
type: Concept
title: Sparse MoE and grouped-query training throughput
description: Compare a two-by-two matrix at equal parameter count and test whether loading data limits training throughput.
tags: [architecture, moe, mps, throughput]
---

# Sparse MoE and grouped-query training throughput

The hypothesis is that activating one expert per token can reduce training time at the same total parameter count. The comparison also measures grouped-query attention (GQA), with three query heads sharing a single KV head. The multi-head attention (MHA) control has three query heads and three KV heads. The normal loader and device-resident replay test how much time end-to-end training could recover by eliminating input work.

All four recipes use six width-384 blocks, 512-token full attention, the same 32,768-token vocabulary and ClimbMix inputs, seed 42, FP32, eager execution, AdamW, two sequences per microbatch, and four accumulation steps. Each runs 32 updates at 4,096 tokens per update. Value embeddings are disabled across the matrix because in Nanochat their parameter count scales with the KV head count. The feed-forward width compensates for the smaller KV projections in the GQA pair. The older dense timing pilot used value embeddings, a smaller MLP, compilation, and a different optimizer.

| Recipe | Total parameters | MLP width per expert or dense block | Estimated training FLOPs/token |
| --- | ---: | ---: | ---: |
| [Dense, MHA](../../experiments/dense-gpt-mha-74m.yaml) | 73,531,430 | 9,728 | 379,846,800 |
| [Dense, GQA](../../experiments/dense-gpt-gqa-74m.yaml) | 73,531,430 | 9,984 | 379,846,800 |
| [MoE, MHA](../../experiments/sparse-moe-mha-74m.yaml) | 73,549,862 | 1,216 | 144,617,616 |
| [MoE, GQA](../../experiments/sparse-moe-gqa-74m.yaml) | 73,549,862 | 1,248 | 138,424,464 |

Each sparse block has eight experts and routes each token to one expert. The FLOP estimate includes the selected expert, the router, attention, and the vocabulary projection. It excludes dispatch and optimizer work. The eager dispatch groups tokens before each expert matmul and synchronizes to retrieve group sizes. The training objective includes a load-balancing term while validation uses next-token loss for BPB.

Throughput is total model-token positions divided by the sum of synchronized step durations over logged step indices 11–31. Those timings include forward, backward, gradient accumulation, AdamW, and the usual in-step calls to the loader. For replay, materialize and clone the same packed input and target batches on MPS during setup, then substitute an iterator over the clones for training. Validation and the remainder of the trainer use the regular pipeline. Batch preparation, validation, and checkpoint writes outside the timed steps are excluded from both columns.

## Measurements on the M1 Pro

| Recipe | Streaming tokens/s | Device-resident replay tokens/s |
| --- | ---: | ---: |
| Dense, MHA | 3,904 | 3,885 |
| Dense, GQA | 3,997 | 3,957 |
| MoE, MHA | 3,365 | 3,307 |
| MoE, GQA | 3,221 | 3,492 |

The GQA MoE row pools two runs per input mode. The first pair was 2,897 streaming and 3,423 preloaded tokens/s. Repeating the pair in reverse order yielded 3,627 streaming and 3,563 preloaded tokens/s. The other cells changed by at most 2%. The sparse models reduced estimated training FLOPs/token by 62–64%. They were slower than the paired dense models in both input modes. In this short timing window, the MoE timings varied more than the dense timings.

| Recipe | Streaming MLflow run | Replay MLflow run |
| --- | --- | --- |
| Dense, MHA | `4b999c30f179408098f3eacc63607a97` | `c98188da984244eabe6b8704039043c6` |
| Dense, GQA | `2005cafa81354cd68b96c8bdba5e6eaa` | `0ab05e9a91e248fbb6f779854bab516b` |
| MoE, MHA | `3ba51e18ae15430580678402e60bbf3a` | `dd7ad889e1394481ab0f31756e0360bc` |
| MoE, GQA | `f293dbaa5f18481f802b4b7d7de50ba0` | `9a3dda17bd37441990124e89ac20b30f` |
| MoE, GQA repeat | `d9b8f747bb9c4e3cb294688971000f4c` | `84ed33d225e34bde8b852b5e5a6d4828` |

The first MoE attempt, `48380a80ad0041a997385a5adc342a7f`, failed because Metal could not backpropagate through an expert with a zero-sized batch. Dispatch now skips those experts. The GQA MoE checkpoint from the first streaming run reloaded in the base evaluator and reached validation BPB 2.295111 on 8,192 positions. MLflow evaluation run `bd54eb5ca2ff48af8aacb78be9013042`.

## Input pipeline ceiling

Run the [input benchmark](../../dev/benchmark_input_pipeline.py) with the experiment's `NANOCHAT_BASE_DIR`.

```bash
python -m dev.benchmark_input_pipeline --device mps --steps 512 --profile
```

The benchmark uses the same two 512-token sequences per microbatch and 4,096 positions per optimizer step. After 16 warmup steps, it times 2,097,152 positions. The tiny network uses a four-channel token embedding and an eight-class output. It computes a next-token classification loss and runs backward and AdamW while keeping model work small.

| Work measured | Tokens/s |
| --- | ---: |
| Loader through CPU staging | 1,536,910 |
| Loader through MPS batch transfer | 1,034,451 |
| Tiny network with the real loader | 437,709 |
| Tiny network with device-resident batches | 972,162 |

The normal loader fed the tiny network about 110 times faster than the fastest full-model run. A CPU profile over 2,048 measured microbatches on the warm local shard attributed most host time to best-fit packing and waiting on tokenizer workers. Six Parquet row-group reads took 20 ms of the 2.03 s profile. Preloading helps when the network is tiny. At the rates in the full-model matrix, these measurements point away from the loader as the current limit. Cold storage and throughput over the full corpus were outside this test.

## Metal step profile

Replayed device-resident batches through the two GQA models in eager FP32. The short probe used a constant AdamW learning rate and measured 16 updates after eight warmup updates. Each measurement synchronized Metal at the forward, backward, and optimizer boundaries. These barriers perturb throughput, so the phase measurements are for diagnosis and the training matrix above supplies the end-to-end rates.

| Mean milliseconds per 4,096-token step | Dense GQA | MoE GQA |
| --- | ---: | ---: |
| Forward including loss | 359 | 536 |
| Backward | 618 | 1,134 |
| AdamW and gradient reset | 59 | 60 |
| Total | 1,036 | 1,730 |

Backward accounts for about three-quarters of the additional MoE time in the synchronized probe. In a separate forward pass with per-module barriers, the feed-forward blocks together averaged 48 ms per 1,024-token microbatch for dense and 82 ms for MoE. The MoE expert calls took 48 ms within that region. Routing, grouping, restoring token order, gating, and the timing barriers between expert calls were included in the remaining MoE block time.

Module-level backward hooks on the step-32 streaming checkpoints localized the gap further. All six feed-forward blocks together took 80 ms per microbatch for dense and 313 ms for MoE, accounting for 233 ms of the 250 ms difference in the instrumented backward pass. The vocabulary projection backward was 29 ms for dense and 27 ms for MoE. The feed-forward timings include router and expert gradients, token movement, and hook synchronization. They locate the extra work at the block boundary and leave individual kernel costs unresolved.

Both models produce 33.6M FP32 logits per microbatch, or 128 MiB in the logits tensor alone. A standalone Metal benchmark with the same shapes put the vocabulary projection at 7 ms, soft cap plus cross-entropy at 16 ms, and their combined backward pass at 46 ms per microbatch. The four microbatches make this shared path a substantial cost even when the expert matmul estimate falls. GQA also keeps the three query heads, and the parameter-matched recipes move the KV projection savings into the feed-forward blocks.

### Vocabulary-size sweep

The isolated output path used width 384, 1,024 positions, and eager FP32 on the same M1 Pro. Each size ran in three different sweep orders, with 24 timed microbatches after eight warmup batches per run. Each time includes the projection, soft cap, cross-entropy, backward, and the Metal phase barriers. The throughput estimate uses the median of the 72 combined times. Full-model training throughput also depends on the trunk, optimizer, and tokenizer.

| Vocabulary | Output path ms per microbatch | Estimated ceiling in tok/s |
| ---: | ---: | ---: |
| 32,768 | 67.08 | 15,266 |
| 16,384 | 30.36 | 33,730 |
| 8,192 | 15.05 | 68,021 |
| 4,096 | 8.08 | 126,656 |
| 2,048 | 4.40 | 232,689 |

At width 384, the untied input and output matrices each use 12,582,912 parameters at 32K, or a combined 33.6% of a 75M budget. Halving the vocabulary frees 12.58M parameters. The input embedding is a lookup, so the estimated training matmul savings come from shrinking the output head (37.75M FLOPs per token). Spending all the freed capacity on dense MLPs raises the net estimate by 37.75M FLOPs per token. Spending it on eight top-1 experts lowers the net estimate by 28.31M. This accounting holds width and attention geometry fixed and breaks even when the new weights activate for half the tokens. Compare packed text bytes/s across tokenizer sizes, since model tokens can represent different amounts of text.

### Full dense training at 2K vocabulary

The [2K dense GQA recipe](../../experiments/dense-gpt-gqa-74m-vocab-2k.yaml) increases the MLP hidden width from 9,984 to 15,104 to preserve the 73,531,430-parameter budget. The 2K tokenizer was fitted on the same 30M-character training slice. Both runs use the normal ClimbMix loader, eager FP32, AdamW, and the same timing window on the M1 Pro.

| Vocabulary | Training tok/s | Mean bytes per target position | Target text bytes/s | Estimated training FLOPs/token |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 3,997 | 4.71 | 18,843 | 379,846,800 |
| 2,048 | 3,782 | 3.02 | 11,434 | 450,625,680 |

Target text throughput counts UTF-8 bytes represented by the packed training targets, with special tokens counted as zero bytes. It uses a CPU replay of the same loader positions through the step 11–31 window. The smaller vocabulary reduced text throughput by 39%. The 2K run completed 32 updates, saved a checkpoint, and ended at 3.178196 validation BPB. The 32K run ended at 2.300240 after the same number of model tokens and saw more text. MLflow runs `0fe9c5cf494648aba88f04ac72321214` (2K) and `2005cafa81354cd68b96c8bdba5e6eaa` (32K).

### Shallow 672K causal CNN at 2K vocabulary

The [tiny CNN recipe](../../experiments/causal-cnn-672k-vocab-2k.yaml) has 671,744 parameters, with three width-128 causal convolutions, width-three kernels, and a seven-token receptive field. It uses the same 2K tokenizer, normal loader, batch sizes, eager FP32, and AdamW as the 2K dense run. It completed 128 updates and 524,288 model tokens. Across steps 11–127 it trained at 187,436 tok/s and represented 571,739 packed target bytes/s. The median step took 20.83 ms. In the common steps 11–31 window it reached 188,388 tok/s, about 50 times the 2K dense rate. Validation BPB moved from 3.686644 to 3.060151. MLflow run `f0d37cad93cc466a85634caca7b49a62` includes the throughput summary.

### Ten-minute CNN learning curve

The [longer CNN recipe](../../experiments/causal-cnn-672k-vocab-2k-10min.yaml) budgets 26,000 optimizer updates, or 106,496,000 token positions. At the short-run rate this leaves roughly half a minute out of ten for validation and saves. The peak AdamW learning rate is 0.001 after 250 warmup steps. Linear decay starts at step 20,800. Training reports an EMA of minibatch loss. The run evaluates validation BPB on the same first 262,144 packed positions every 500 updates. The practical plateau check looks for less than 0.01 BPB of improvement in each of two successive 2,500-update windows.

The [count baseline script](../../dev/count_loss_baselines.py) fitted frequencies to 35.60M packed target positions before the training loader's first epoch rollover. The unigram uses add-one smoothing, and the bigram uses the fitted unigram as a prior with strength 32. Validation includes 262,144 positions. Nats/token includes special targets, while BPB uses the trainer's mask for byte-free special targets.

| Baseline | Validation nats/token | Validation BPB |
| --- | ---: | ---: |
| Uniform over 2,048 tokens | 7.625 | 3.640 |
| Unigram | 6.624 | 3.162 |
| Bigram | 4.589 | 2.190 |

The CNN completed 26,000 updates in 10:03 of timed training steps and 11:31 of wall time including evaluation and checkpointing. Training loss declined from 7.624 to 3.970 nats/token. Validation went from 3.640211 to its best value, 1.914658, at the final step. It first beat the bigram at the 2,000-step check (47 seconds of training steps). The first measured points with at least 90% and 95% of the observed validation gain were step 3,500 (1:22) and step 8,000 (3:07), respectively. Validation changed by only 0.015 BPB from step 14,500 to step 19,500, satisfying the practical plateau check over that interval. After the learning rate decayed, the final two windows improved by 0.017 and 0.014 BPB, so that plateau did not persist. MLflow run `20f8431fd2e04e83b6ffd36a78f1db0d` includes the full curve, count baseline values, and all 53 held-out measurements.

### Reproducing and finding the runs

Prepare each tokenizer in a separate `NANOCHAT_BASE_DIR` containing the same two ClimbMix shards. Train with `python -m scripts.tok_train --max-chars 30000000 --vocab-size 32768` or `--vocab-size 2048`. The recipes check both tokenizer files and both shard fingerprints. Run them with `python -m scripts.experiment <recipe>` and use a distinct attempt tag on repeats.

The 32K timing matrix uses the 32K data directory's MLflow store. The 2K dense and CNN runs, [dilated CNNs](dilated-cnn-training.md), and [small Transformers](tiny-transformer-training.md) use the 2K directory's store. Each directory keeps its SQLite database at `mlflow/tracking.db`, its artifacts at `mlflow/artifacts`, and its model checkpoints at `base_checkpoints`. Open a specific store by passing its SQLite URI to `mlflow server --backend-store-uri` on a free local port. The 2K store was served at `localhost:5051` during the session.

The standalone input, Metal phase, and vocabulary sweep outputs are attached under `diagnostics/` in the 32K dense GQA streaming run `2005cafa81354cd68b96c8bdba5e6eaa`.
