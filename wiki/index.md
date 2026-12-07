---
okf_version: "0.1"
---

# Nanochat Research

Can a model trained on modest consumer hardware exceed GPT-2's **0.256525** DCLM CORE score? This wiki records the hypotheses, evidence, and limits of the attempt.

- [Research protocol](concepts/research-protocol.md) defines the benchmark, compute budget, and experiment workflow.
- [MPS baseline hypothesis](concepts/mps-baseline.md) proposes the first controlled ClimbMix pilot.
- [MPS mixed-precision hypothesis](concepts/mps-mixed-precision.md) compares FP32, BF16, and FP16 base training.
- [Dense GPT and causal CNN baselines](concepts/architecture-baselines.md) describes the versioned architecture comparison.
- [Interpreting train loss and validation BPB](concepts/loss-calibration.md) explains the logged metrics and calibrates the numbers against target-token probabilities.
- [Hypothesis and attempt template](documents/experiment-template.md) captures comparable plans and results.
- [Research log](log.md) lists every attempt and what we learned from it.
