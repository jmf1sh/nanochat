---
type: Concept
title: MPS mixed-precision hypothesis
description: Check whether BF16 or FP16 lowers memory or improves throughput in matched Apple Silicon base-training pilots.
tags: [mps, precision, experiments]
---

# MPS mixed-precision hypothesis

Explicit BF16 or FP16 compute may lower MPS memory use or improve training throughput while keeping validation BPB comparable over a short pilot.

Compare against the [FP32 timing pilot](../log.md#2026-12-06) with the same model architecture, seed, tokenizer, ClimbMix shards, and token budget. Use steps 11–31 for throughput. Record the MPS driver allocation snapshot, validation BPB, checkpoint integrity, and any skipped FP16 optimizer updates. FP16 uses device-local gradient scaling. BF16 uses reduced-precision embeddings and preserves FP32 master weights for the linear layers.

A finite validation result and real parameter updates establish basic support. Throughput and memory vary with sequence length, microbatch size, and the mix of kernels. Treat a single short run as a screen for performance and feasibility.
