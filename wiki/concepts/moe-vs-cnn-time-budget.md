---
type: Concept
title: Small sparse MoE and causal CNN at a 30-minute training budget
description: Compare similarly sized models on the same M1 Pro by wall time and by the amount of training data seen.
tags: [architecture, moe, cnn, mps, throughput]
---

# Small sparse MoE and causal CNN at a 30-minute training budget

| Recipe | Parameters | Context | Estimated training FLOPs/token |
| --- | ---: | ---: | ---: |
| [Sparse MoE](../../experiments/moe-2m-vocab-2k-30min.yaml) | 2,019,878 | 512 tokens | 6,737,040 |
| [Dilated causal CNN](../../experiments/cnn-2m-vocab-2k-30min.yaml) | 2,019,200 | 135 tokens | 9,657,600 |

The sparse model has six width-96 attention blocks, three query heads per KV head, and eight width-160 experts per block with top-1 routing. Its training objective adds a router load-balancing term with weight 0.01. The CNN reuses the [ten-layer width-200 residual and dilated model](dilated-cnn-training.md). The two models share the 2K tokenizer, local ClimbMix shards, 512-token sequences, 4,096 tokens per AdamW update, eager FP32, and seed 42. Each validation evaluation uses the same first 262,144 packed held-out positions. The validation BPB comparison uses next-token loss for both models. Logged training loss includes the auxiliary term for MoE.

The hypothesis is that the CNN's measured throughput will let it reach lower held-out loss in the same amount of wall time. Plot loss both against elapsed time and against model tokens to see whether any gap persists at similar token exposure. The architectures have different receptive fields. A held-out BPB comparison does not independently test their ability to use long context.

The training loop uses `training.wall_time_seconds: 1800` with an iteration limit as a backstop. The timer includes setup and scheduled evaluation. It stops at an update boundary and runs final validation and checkpointing afterward. Learning-rate decay uses the final 20% of the deadline, and warmup is specified in updates. The models train sequentially, starting with MoE. The 100-update MoE calibration is MLflow run `14ac2b6bae4a44578314294afd031cb9`. The [earlier CNN timing](dilated-cnn-training.md#results) estimated the CNN evaluation and checkpoint cadence.

## Results

| Model | Updates | Tokens seen | Effective tok/s | Final training objective (nats/token) | Final held-out BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse MoE | 4,476 | 18,333,696 | 10,185 | 3.802 | 1.852851 |
| Dilated CNN | 21,175 | 86,732,800 | 48,183 | 3.643 | 1.772810 |

Effective throughput divides tokens by elapsed time at the deadline, including setup and intermediate evaluations. The CNN processed 4.73 times more tokens and reached 1.850118 BPB at the first check below the MoE's final loss, at 16:01. At about 18.33M tokens, the CNN curve brackets 1.919 BPB by linear interpolation (1.924239 at 17.20M and 1.898315 at 22.94M). The MoE reached 1.852851 at that exposure while at the end of its learning-rate decay. At comparable token exposure the CNN still had its full learning rate. The experiment matches time and parameter budget and leaves a matched-token schedule comparison open.

Measured time through the final update was 1800.05 s for MoE and 1800.06 s for CNN. Including final validation and saving, the runs took 1812.20 s and 1802.71 s, respectively. The host system clock changed during MoE training, producing spurious per-step durations in the legacy console totals. Both deadline and plotted timestamps use monotonic elapsed time. Per-step duration logging also uses the monotonic clock starting with the CNN run.

The final checkpoints are `moe-2m-vocab-2k-30min` step 4,476 and `cnn-2m-vocab-2k-30min` step 21,175. MLflow runs `466a61b168cb4e11a47eb58163ae47ba` and `9688904930ae48bbb5a0945b56132e14` contain the training curves, validation results, comparison figure, and example completions. Samples were generated from the saved checkpoints on CPU, with temperature 0.8, top-k 40, seed 42, and at most 40 new tokens per prompt.

## Ten-minute CNN continuation

The [continuation recipe](../../experiments/cnn-2m-vocab-2k-resume-10min.yaml) restores model weights, AdamW moments and counters, loss EMA, and the data cursor from `cnn-2m-vocab-2k-30min` step 21,175 into a fresh output tag. It holds the learning rate at 0.0001, close to the source checkpoint's terminal rate at 0.000100065. The loader resumes at epoch three, row group 36 and reconstructs its document buffer. Validation at the resumed checkpoint reproduced 1.772810 BPB before any new updates. Subsequent checks use the same 262,144 held-out positions.

```bash
python -m scripts.experiment experiments/cnn-2m-vocab-2k-resume-10min.yaml \
  --resume-from cnn-2m-vocab-2k-30min --resume-from-step 21175
```

The continuation ran for 600.02 s to its last update and 602.68 s through final evaluation and saving. It added 6,749 updates and 27,643,904 token positions at an effective 46,072 tok/s. Held-out loss improved from 1.772810 to 1.762935 BPB. Most of the gain appeared during the first half of the continuation. The new checkpoint at step 27,924 had AdamW step counters of 27,924 and a saved learning rate of 0.0001. The source checkpoint still held step 21,175. MLflow run `363ab452aad04ec2a73799fee31a5852` includes the continuation curve and checkpoint summary.

### Sample after continuation

Prompting the step-27,924 checkpoint with “The capital of France is” yielded the following 40-token continuation at temperature 0.8, top-k 40, and seed 42:

> a California, Psanan and the City-Learned for the UK. The Amazon Raced Breakfast and F

The sample contains several place names and drifts away from the prompt. It illustrates the gap between the improved held-out loss and factual completion on this one prompt. The exact prompt and sample are stored as `france-completion.json` in the continuation run.
