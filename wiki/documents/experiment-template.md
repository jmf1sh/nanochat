---
type: Reference
title: Hypothesis and attempt template
description: Fields to record before and after a training or architecture experiment.
tags: [experiments, template]
---

# Hypothesis and attempt template

Copy these fields into a hypothesis note and link the note from the [research log](../log.md). Add a dated log entry for each attempt tracked under the hypothesis.

## Before running

- Hypothesis ID and research question
- Mechanism, predicted outcome, and minimum effect worth following up
- Baseline, intervention, and quantities held fixed
- Hardware and limits on RAM, wall time, training tokens, and storage
- Code revision, seed, exact command, dataset version and shards, validation split, tokenizer identity
- Evaluation plan and which outcome would weaken the hypothesis

## After running

- Attempt ID, status, training and evaluation MLflow run IDs, checkpoint tag and step
- Full CORE and gap from 0.256525, or sampled CORE and per-task cap, or score unavailable
- Validation BPB, tokens processed, elapsed training and wall time, throughput, observed memory
- Deviations, failure details, per-task evidence, interpretation, and next decision
