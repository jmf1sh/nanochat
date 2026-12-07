---
type: Concept
title: Dense GPT and causal CNN baselines
description: Compare two architecture families with versioned YAML and common training and evaluation.
tags: [architecture, mps, baselines]
---

# Dense GPT and causal CNN baselines

The hypothesis is that a local-context CNN can provide a fast and compact next-token baseline under a small consumer-hardware budget. It sees a shorter effective context than the dense Transformer. Later runs can test whether that tradeoff holds after a longer training horizon and on broader evaluation.

The initial configs are `experiments/dense-gpt-pilot.yaml` and `experiments/causal-cnn-pilot.yaml`. They fix the tokenizer and shard contents, seed 42, context length 512, width 384, six blocks, AdamW settings, and 24,576 training tokens. The CNN has width-three kernels and omits the optional MLP. Its receptive field spans 13 tokens. The models differ in parameter count, so this comparison matches tokens. A follow-up would need a separately defined parameter, wall-time, or memory budget to test efficiency at equal resources.

The YAML runner logs the source config and its SHA-256 alongside the Git revision in MLflow. Checkpoints store the family ID and resolved dimensions. Refer to the config path and attempt tag as well as the MLflow run IDs when recording an outcome in the [research log](../log.md). Keep prior configs available at their Git revisions.
