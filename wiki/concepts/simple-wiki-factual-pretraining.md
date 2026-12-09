---
type: Concept
title: Simple English Wikipedia pretraining with 2M attention
description: Two passes through Simple English Wikipedia with a 2M GQA model, a frozen 2K tokenizer, and rolling resumable checkpoints.
tags: [experiments, wikipedia, factual-recall, transformer]
timestamp: "2026-12-08"
---

# Simple English Wikipedia pretraining with 2M attention

Train the six-layer width-144 GQA model from random initialization for one pass through Simple English Wikipedia. Use the frozen 2,048-token tokenizer from the [ClimbMix copy comparison](tiny-copy-data-efficiency.md), eager MPS FP32, context 512, batch 4,096 positions, seed 42, and AdamW at peak learning rate 0.002. The goal is to establish a small factual-domain baseline. Architecture, tokenizer, and schedule are pinned in the [experiment recipe](../../experiments/simple-wiki-gqa-2m-epoch1.yaml).

## Corpus and epoch

The [preparation script](../../scripts/prepare_simple_wiki.py) reads the pinned `20231101.simple` Wikimedia Parquet snapshot, holds out articles by a deterministic hash of page ID, and encodes the training text once. The split has 239,364 training articles with 266,520,101 UTF-8 text bytes and 2,423 validation articles. The training file contains 117,163,366 token IDs, including a BOS marker per article. The first marker is input context, leaving 117,163,365 targets. The fixed windows cover every target in 28,605 updates. The final update masks padding and uses 1,381 real targets. [Pinned Wikimedia source](https://huggingface.co/datasets/wikimedia/wikipedia/blob/3e1f92c331f318af862b87e2319ed5dc26d80f5d/20231101.simple/train-00000-of-00001.parquet)

Validation BPB uses 262,144 positions from the held-out article split through the regular evaluator. Training uses the contiguous token stream so each article tail remains in the epoch.

The export preserves source order. A title scan found 186 training articles beginning “List of minor planets” with 22,968,791 text bytes, or 8.6% of training text. Probing token offsets in the corresponding late-epoch region found repeated table markup and catalogue rows. During that region validation BPB rose from 1.434 at update 19,708 to 1.904 at update 22,528. This is an observed association within the source-order run.

## Checkpoints and recovery

Timed saves occur about every 600 seconds and retain the newest two complete weight, optimizer, and metadata sets in this attempt. A normal interrupt requests a save at the next update boundary. The cursor records the next packed target, and an in-place resume uses the same YAML and data hashes. In a CPU smoke run, the process stopped after six updates, resumed, and finished with bit-for-bit identical weights to an uninterrupted reference, with two checkpoints retained.

```bash
python -m scripts.experiment experiments/simple-wiki-gqa-2m-epoch1.yaml \
  --data-dir dev-ignore/simple-wiki/epoch-data --resume
```

The first full MPS invocation is MLflow run `ab3f03eef3134226b6320547fc46ddd6`, attempt `simple-wiki-gqa-2m-epoch1`. The local wrapper checks power status and requests a save and stop if the Mac is discharging at or below 12%.

## Result

The run finished all 28,605 updates and consumed exactly 117,163,365 targets, with 87m 38s total tracked wall time and 86m 01s measured training time. Final held-out BPB was 1.452938, down from 4.487727 at initialization. The lowest observed BPB was 1.433626 at update 19,708. It preceded the long block of repetitive tables and was later removed by the requested rotating retention.

At the end of the first epoch, steps 26,299 and 28,605 were retained, for about 46 MiB total including AdamW state and metadata. Their held-out BPB values were 1.713587 and 1.452938. Both reloaded for CPU inference. On the earlier prompt “The capital of France is”, the final checkpoint began with “a region in Italy” and assigned probability 0.00001986 to the exact continuation “ Paris”.

## Second epoch

Resume from step 28,605 with `--resume --next-epoch`. The second pass keeps the source order, model weights, AdamW moments, and cumulative update count. It resets the packed cursor at the completed epoch boundary and runs another 28,605 updates. The learning rate warms up from the prior floor of 0.0002 toward the same 0.002 peak, then decays over the final 20% of the pass. Checkpoint retention stays at two in the same attempt directory. MLflow run `4160aa68a9b8454cb17e65a48ceb2f79` reproduced 1.452938 BPB immediately after reloading the source checkpoint.

The second pass finished at step 57,210 after processing another 117,163,365 targets in 93m 13s of wall time. Final held-out loss was 1.390218 BPB, 4.3% lower than at the end of the first pass. The best observed score was 1.365961 BPB at step 43,008. Held-out loss briefly rose to 1.994023 BPB at step 53,317 before recovering. The checkpoint directory retains steps 56,427 and 57,210, with held-out scores of 1.406716 and 1.390218 BPB.
