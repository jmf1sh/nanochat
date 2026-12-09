---
okf_version: "0.1"
---

# Nanochat Research

Can a model trained on modest consumer hardware exceed GPT-2's **0.256525** DCLM CORE score? This wiki records the hypotheses, evidence, and limits of the attempt.

- [Research protocol](concepts/research-protocol.md) defines the benchmark, compute budget, and experiment workflow.
- [MPS baseline hypothesis](concepts/mps-baseline.md) proposes the first controlled ClimbMix pilot.
- [MPS mixed-precision hypothesis](concepts/mps-mixed-precision.md) compares FP32, BF16, and FP16 base training.
- [Dense GPT and causal CNN baselines](concepts/architecture-baselines.md) describes the versioned architecture comparison.
- [Sparse MoE and grouped-query attention](concepts/sparse-attention-throughput.md) compares training throughput at about 73.5M parameters.
- [Dilated residual CNNs](concepts/dilated-cnn-training.md) compares deeper causal CNNs at approximately 1M and 2M parameters.
- [Tiny Transformers](concepts/tiny-transformer-training.md) compares dense attention with the dilated CNNs at those parameter budgets.
- [Small MoE and CNN over 30 minutes](concepts/moe-vs-cnn-time-budget.md) measures training progress at similar parameter counts and equal wall time.
- [Interpreting train loss and validation BPB](concepts/loss-calibration.md) explains the logged metrics and calibrates the numbers against target-token probabilities.
- [LLMs, ε-machines, and efficient predictive dynamics](documents/llms-epsilon-machines-research-overview.md) proposes experiments in predictive compression, local-context models, and distillation.
- [Exact-match copying in tiny language models](concepts/tiny-copy-data-efficiency.md) tests data efficiency on ClimbMix and compares nonlinear and linearized dynamics on a synthetic copy task.
- [Simple English Wikipedia pretraining with 2M attention](concepts/simple-wiki-factual-pretraining.md) records the factual-domain corpus, results across two epochs, and rolling checkpoints.
- [Hypothesis and attempt template](documents/experiment-template.md) captures comparable plans and results.
- [Research log](log.md) lists every attempt and what we learned from it.
