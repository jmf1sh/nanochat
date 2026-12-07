---
type: Concept
title: Consumer-hardware research protocol
description: Define comparable training experiments and what counts as beating the GPT-2 CORE reference.
tags: [mps, core, experiments]
---

# Consumer-hardware research protocol

The research target is a base checkpoint trained on modest consumer hardware that scores **strictly above 0.256525** on the full upstream DCLM CORE evaluation. The upstream speedrun also measures training time on eight H100s. Here we report time and resource use for the consumer machine. [Upstream leaderboard rules](https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md)

## Define the test before training

1. Create a hypothesis note from the [template](../documents/experiment-template.md). Give it a stable ID and record the proposed mechanism, control, predicted effect, and what would count against it.
2. Pick the comparison budget in advance. Match tokens, dataset, tokenizer, and evaluation settings when comparing learning behavior. Match wall time or memory when testing a hardware constraint. Record chip, RAM, precision, context length, timeout, and storage budget for any claim of feasibility.
3. Start with a small baseline to measure throughput and validation bits per byte (BPB). Keep one variable moving where feasible. Use additional seeds when a difference is small enough to plausibly be run-to-run noise. Record the actual inputs and any deviations from the plan.
4. Use validation BPB and fixed-sample CORE to screen variants. Compare BPB on the same held-out data. Run the full CORE suite on a checkpoint selected by the planned criteria before making a threshold claim. The decision uses the unrounded full score. Record the evaluation device and any protocol changes.
5. Record every attempt in the [research log](../log.md), including crashes, cancellations, inconclusive results, and scores below threshold. Use `unavailable` when a score was never measured. Link to the hypothesis and record the training and evaluation MLflow run IDs. Include an interpretation and the next decision.

See [loss calibration](loss-calibration.md) for the units and reductions behind the training and validation curves. At equal parameter count, distinguish measured throughput from estimated FLOPs per token and optimizer cost.

## Evidence

A tracked run writes configuration, metrics, status, and an `attempt.md` artifact to local MLflow. CORE evaluation also saves per-task raw and chance-normalized results to JSON. The wiki carries forward scores and findings so the research record survives changes to the local database. Keep unique checkpoint tags and copy the step and run IDs into the log. Checkpoints stay in the nanochat data directory and can be large.

The first controlled experiment should establish a small ClimbMix baseline on MPS within an explicit time and RAM budget. Its throughput, validation BPB, and full CORE will help size a follow-up and expose whether the hardware, the model, or the training budget is the first constraint. If the project stops below target, summarize the best full score and its gap, the largest budget actually tested, the hypotheses ruled out within that budget, and the unresolved bottlenecks.
