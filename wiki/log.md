# Research Log

## 2026-12-06

- Established the [research protocol](concepts/research-protocol.md) and [hypothesis and attempt template](documents/experiment-template.md).
- **Tracked MPS training smoke test** on an M1 Pro with 16 GiB RAM completed 20 steps and 10,240 tokens on the existing tiny fixture. Validation BPB moved from **5.209474** to **5.114990** in about 12 s of tracked wall time. Checkpoint `setup-smoke`, step 20. MLflow training run `e49efe698acc4880befdc0f7ccefc9d4`. CORE was evaluated separately.
- **Initial sampled CORE** failed before scoring because the cap of two rows starved tasks that need up to ten few-shot examples. CORE was unavailable. MLflow evaluation run `281d6498fa304c2bbbfb115518d30adc`.
- **Sampled CORE retry** scored **-0.109016165** on CPU with up to two examples per task. The evaluator now caps scored rows while retaining the upstream few-shot pool. MLflow evaluation run `7937678a2a5c4851910ef2d571d02248`. This verifies the sampled scoring path and its artifacts. The sample is too small for a model-quality conclusion.
- **Full CORE on MPS** was stopped after 213 s during Jeopardy. The first task, HellaSwag zero-shot, took 198 s for 10,042 examples at 25.83% accuracy. Full CORE was unavailable. MLflow evaluation run `9dcf2f60214440bab0fd70d4a37cb233`.
- **Full CORE on CPU** was stopped after 118 s while scoring the first task. Full CORE was unavailable. MLflow evaluation run `0ac9a9c25376486cbf6a8c3379697f59`. The official bundle has 91,037 examples across 22 tasks. Budget time for full evaluation separately from training and reserve it for selected checkpoints.

## 2026-11-28

- **Compiled MPS smoke test** completed 20 steps on the tiny local fixture and saved checkpoint `mps-smoke` at step 20. Validation BPB was **4.119481**. CORE was unavailable. This established that the compiled training path could produce a checkpoint. Evidence is in the local `dev-ignore/mps-smoke/train-compiled.log` and checkpoint metadata.
- **Eager MPS smoke test** failed in the AdamW update with a CPU tensor passed to an MPS operation. CORE was unavailable. Keep optimizer compilation enabled for MPS runs. Evidence is in the local `dev-ignore/mps-smoke/train.log`.
