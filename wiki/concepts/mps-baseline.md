---
type: Concept
title: MPS baseline hypothesis
description: Establish a feasible, repeatable ClimbMix pilot and quantify the cost of a longer run.
tags: [mps, baseline, climbmix]
---

# MPS baseline hypothesis

**Proposed.** A six-layer nanochat model trained on ClimbMix with 512-token sequences and gradient accumulation can complete the pilot documented in the repository README on a 16 GiB Apple Silicon machine and improve validation BPB relative to its step-zero checkpoint.

Use the README configuration with a fixed tokenizer, seed, shard set, and validation split. Record the time limit before starting, along with wall time, steady-state tokens per second, observed MPS allocation, and validation BPB at each evaluation. Log one fixed-cap screening score and the full CORE score if the evaluation budget allows. An out-of-memory error, sustained swapping, exceeding the time limit, or a flat or worsening validation BPB would weaken the case for increasing this configuration's training budget.

Use the pilot to choose a fixed budget for a matched training or architecture comparison. See the [protocol](research-protocol.md) and [research log](../log.md).
