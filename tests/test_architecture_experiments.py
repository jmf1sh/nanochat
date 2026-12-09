from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from nanochat.architectures import build_model_meta
from nanochat import checkpoint_manager, dataset
from nanochat.causal_cnn import copy_candidates
from nanochat.dataloader import packed_token_batches
from nanochat.experiment import data_fingerprints, load_experiment


MODEL_DIMENSIONS = dict(sequence_len=8, vocab_size=64, n_layer=2, n_embd=32)


def build_model(family, **params):
    model = build_model_meta(family, {**MODEL_DIMENSIONS, **params}).to_empty(device="cpu")
    model.init_weights()
    return model


@pytest.mark.parametrize("mlp_ratio,dilations", [(0, None), (2, None), (0, [1, 2])])
def test_cnn_prefix_is_causal(mlp_ratio, dilations):
    model = build_model("causal_cnn", mlp_ratio=mlp_ratio, normalization="layernorm", dilations=dilations)
    original = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    changed = original.clone()
    changed[:, 4:] = 21
    torch.testing.assert_close(model(original)[:, :4], model(changed)[:, :4])
    assert model(original, changed, loss_reduction="none").numel() == original.numel()
    model(original, changed).backward()
    assert model.blocks[0].conv.weight.grad.abs().sum().item() > 0


def test_dilated_cnn_uses_its_configured_receptive_field():
    model = build_model("causal_cnn", sequence_len=12, dilations=[1, 3])
    assert model.config.receptive_field == 9
    tokens = torch.arange(12).view(1, -1)
    model(tokens)[0, -1, 0].backward()
    gradients = model.embedding.weight.grad[:12].abs().sum(dim=1)
    assert torch.all(gradients[:3] == 0)
    assert torch.all(gradients[3:] > 0)


def test_copy_cnn_uses_only_the_latest_match_in_the_current_document():
    tokens = torch.tensor([[0, 3, 2, 3, 1, 3, 0, 3], [0, 2, 2, 3, 0, 2, 3, 2]])
    candidate, distance = copy_candidates(tokens, bos_token_id=0)
    torch.testing.assert_close(distance, torch.tensor([
        [-1, -1, -1, 1, -1, 1, -1, -1],
        [-1, -1, 0, -1, -1, -1, -1, 1],
    ]))
    torch.testing.assert_close(candidate[distance >= 0], torch.tensor([2, 1, 2, 3]))
    model = build_model("causal_cnn", copy_bos_token_id=0)
    log_probs = model(tokens)
    target = torch.tensor([[3, 2, 3, 2, 3, 0, 3, -1], [2, 2, 3, 0, 2, 3, 2, 3]])
    loss = model(tokens, target, loss_reduction="none")
    expected = torch.nn.functional.nll_loss(log_probs.flatten(0, 1), target.flatten(), ignore_index=-1, reduction="none")
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(log_probs.exp().sum(-1), torch.ones_like(tokens, dtype=torch.float32))
    for end in range(1, tokens.size(1) + 1):
        torch.testing.assert_close(model(tokens[:, :end])[:, -1], log_probs[:, end - 1])
    assert model(tokens, target, copy_max_distance=0) != model(tokens, target)
    model(tokens, target).backward()
    assert model.copy_gate.bias.grad.abs().item() > 0


@pytest.mark.parametrize("family", ["legacy", "dense_gpt", "causal_cnn", "dilated_cnn", "copy_cnn", "sparse_moe"])
def test_checkpoint_loads_its_model_family(tmp_path, monkeypatch, family):
    if family == "causal_cnn":
        model = build_model(family, kernel_size=5, mlp_ratio=2)
    elif family == "dilated_cnn":
        model = build_model("causal_cnn", dilations=[1, 3])
    elif family == "copy_cnn":
        model = build_model("causal_cnn", copy_bos_token_id=0)
    else:
        model = build_model("dense_gpt" if family == "legacy" else family,
                            n_head=2, n_kv_head=1, window_pattern="L")
    metadata = {"model_config": asdict(model.config)}
    if family == "legacy":
        metadata["model_config"].pop("normalization")
        metadata["model_config"].pop("window_pattern")
        metadata["model_config"].pop("mlp_hidden_size")
        metadata["model_config"].pop("use_value_embeddings")
    else:
        if family == "causal_cnn":
            metadata["model_config"].pop("dilations")
        metadata["architecture_family"] = "causal_cnn" if family in ("dilated_cnn", "copy_cnn") else family
    checkpoint_manager.save_checkpoint(tmp_path, 1, model.state_dict(), None, metadata)
    tokenizer = SimpleNamespace(get_vocab_size=lambda: MODEL_DIMENSIONS["vocab_size"], get_bos_token_id=lambda: 0)
    monkeypatch.setattr(checkpoint_manager, "get_tokenizer", lambda: tokenizer)
    loaded, _, _ = checkpoint_manager.build_model(tmp_path, 1, torch.device("cpu"), "eval")
    assert type(loaded) is type(model)
    tokens = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(model(tokens), loaded(tokens))


def test_moe_routes_tokens_without_dropping_them_and_balances_only_training_loss():
    model = build_model("sparse_moe", n_head=2, n_kv_head=1, n_experts=3, mlp_hidden_size=16)
    mlp = model.transformer.h[0].mlp
    with torch.no_grad():
        mlp.router.weight.zero_()
        mlp.router.weight[:2, 0] = torch.tensor([1.0, -1.0])
        for expert in mlp.experts:
            expert.c_proj.weight.normal_()

    x = torch.randn(1, 3, MODEL_DIMENSIONS["n_embd"])
    x[0, :, 0] = torch.tensor([1.0, -2.0, 3.0])
    gates = mlp.router(x).softmax(dim=-1)
    expected = torch.stack([mlp.experts[e](x[0, i]) * gates[0, i, e] for i, e in enumerate((0, 1, 0))])
    torch.testing.assert_close(mlp(x)[0], expected)

    tokens = torch.tensor([[1, 2, 3]])
    targets = torch.tensor([[2, 3, 4]])
    train_loss = model(tokens, targets)
    train_loss.backward()
    assert mlp.router.weight.grad.abs().sum() > 0
    assert mlp.experts[2].c_proj.weight.grad is None
    per_token = model(tokens, targets, loss_reduction="none")
    assert train_loss > per_token.mean()
    torch.testing.assert_close(model.eval()(tokens, targets), per_token.mean())


def test_throughput_matrix_matches_parameter_budget():
    root = Path(__file__).resolve().parents[1] / "experiments"
    for attention, kv_heads in (("mha", 3), ("gqa", 1)):
        models = []
        for family in ("dense_gpt", "sparse_moe"):
            recipe = load_experiment(root / f"{family.replace('_', '-')}-{attention}-74m.yaml")
            model = build_model_meta(recipe.family, recipe.model_params)
            assert model.config.n_kv_head == kv_heads
            assert 73_500_000 <= model.num_scaling_params()["total"] <= 74_000_000
            models.append(model)
        dense, moe = models
        assert moe.estimate_flops() < dense.estimate_flops() / 2


def test_fingerprints_reject_changed_dataset(tmp_path, monkeypatch):
    data_dir = tmp_path / "base_data_climbmix"
    data_dir.mkdir()
    (tmp_path / "tokenizer").mkdir()
    files = ["base_data_climbmix/shard_00000.parquet", "base_data_climbmix/shard_06542.parquet",
             "tokenizer/tokenizer.pkl", "tokenizer/token_bytes.pt"]
    for name in files:
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(dataset, "DATA_DIR", str(data_dir))
    fingerprints = data_fingerprints()
    assert data_fingerprints(fingerprints) == fingerprints
    (tmp_path / files[0]).write_bytes(b"different")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        data_fingerprints(fingerprints)


def test_shared_tokenizer_preserves_manifest_keys_and_rejects_checkpoint_mismatch(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    data_dir = root / "base_data_climbmix"
    data_dir.mkdir(parents=True)
    for name in ("train.parquet", "val.parquet"):
        (data_dir / name).write_bytes(name.encode())
    shared = tmp_path / "shared-tokenizer"
    shared.mkdir()
    (shared / "tokenizer.pkl").write_bytes(b"tokenizer")
    (shared / "token_bytes.pt").write_bytes(b"token bytes")
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(root))
    monkeypatch.setenv("NANOCHAT_TOKENIZER_DIR", "../shared-tokenizer")
    monkeypatch.setattr(dataset, "DATA_DIR", str(data_dir))

    fingerprints = data_fingerprints()
    assert fingerprints.keys() == {
        "base_data_climbmix/train.parquet", "base_data_climbmix/val.parquet",
        "tokenizer/tokenizer.pkl", "tokenizer/token_bytes.pt",
    }
    model = build_model("causal_cnn")
    metadata = {"model_config": asdict(model.config), "architecture_family": "causal_cnn",
                "tokenizer_sha256": fingerprints["tokenizer/tokenizer.pkl"]}
    checkpoint_manager.save_checkpoint(root, 1, model.state_dict(), None, metadata)
    (shared / "tokenizer.pkl").write_bytes(b"different tokenizer")
    with pytest.raises(ValueError, match="fingerprint mismatch.*tokenizer.pkl"):
        data_fingerprints(fingerprints)
    with pytest.raises(ValueError, match="does not match the checkpoint tokenizer"):
        checkpoint_manager.build_model(root, 1, torch.device("cpu"), "eval")


def test_packed_epoch_cursor_and_partial_batch():
    tokens = np.arange(12, dtype="<u2")
    first, second = list(packed_token_batches(tokens, 2, 3, 0, "cpu"))
    assert first[2] == {"packed_position": 0}
    assert second[2] == {"packed_position": 6}
    torch.testing.assert_close(first[1].flatten(), torch.arange(1, 7))
    torch.testing.assert_close(second[1].flatten(), torch.tensor([7, 8, 9, 10, 11, -1]))
    resumed, = packed_token_batches(tokens, 2, 3, 0, "cpu", start=second[2]["packed_position"])
    torch.testing.assert_close(resumed[0], second[0])
    torch.testing.assert_close(resumed[1], second[1])


def test_checkpoint_retention_keeps_latest_complete_training_saves(tmp_path):
    checkpoints = checkpoint_manager
    for step in (10, 20, 30):
        checkpoints.save_checkpoint(tmp_path, step, {"weight": torch.tensor(step)}, {}, {"step": step})
    (tmp_path / "model_000040.pt").touch()  # A write that did not reach the completion marker.
    assert checkpoints.resumable_checkpoint_steps(tmp_path) == [10, 20, 30]
    checkpoints.prune_training_checkpoints(tmp_path, keep_last=2)
    assert checkpoints.resumable_checkpoint_steps(tmp_path) == [20, 30]
    assert not list(tmp_path.glob("*000010*"))


def test_committed_recipes_load_and_duplicate_keys_fail(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for family in ("dense_gpt", "causal_cnn"):
        source = root / "experiments" / f"{family.replace('_', '-')}-pilot.yaml"
        assert load_experiment(source).family == family
    bad = tmp_path / "duplicate.yaml"
    bad.write_text("version: 1\nversion: 2\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_experiment(bad)


@pytest.mark.parametrize("budget", [1800, 0, -1, True, 1.5])
def test_experiment_wall_time_budget_requires_a_positive_integer(tmp_path, budget):
    source = Path(__file__).resolve().parents[1] / "experiments" / "causal-cnn-pilot.yaml"
    config = yaml.safe_load(source.read_text())
    config["training"]["wall_time_seconds"] = budget
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    if budget == 1800:
        assert load_experiment(path).config["training"]["wall_time_seconds"] == budget
    else:
        with pytest.raises(ValueError, match="training.wall_time_seconds must be a positive integer"):
            load_experiment(path)


def test_experiment_runner_resumes_latest_into_a_distinct_attempt(tmp_path, monkeypatch):
    from scripts import base_train, experiment

    recipe = Path(__file__).resolve().parents[1] / "experiments" / "causal-cnn-pilot.yaml"
    source = tmp_path / "base_checkpoints" / "source"
    source.mkdir(parents=True)
    for step in (2, 7):
        (source / f"model_{step:06d}.pt").touch()
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(experiment, "data_fingerprints", lambda _: None)
    monkeypatch.setattr(base_train, "main", lambda args, card: inspected.extend(args))
    monkeypatch.setattr(sys, "argv", ["experiment", str(recipe), "--resume-from", "source", "--attempt", "continuation"])
    inspected = []
    experiment.main()
    options = dict(zip(inspected[::2], inspected[1::2]))
    assert options["--model-tag"] == "continuation"
    assert options["--resume-from-tag"] == "source"
    assert options["--resume-from-step"] == "7"
