from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nanochat.architectures import build_model_meta
from nanochat import checkpoint_manager, dataset
from nanochat.experiment import data_fingerprints, load_experiment


MODEL_DIMENSIONS = dict(sequence_len=8, vocab_size=64, n_layer=2, n_embd=32)


def build_model(family, **params):
    model = build_model_meta(family, {**MODEL_DIMENSIONS, **params}).to_empty(device="cpu")
    model.init_weights()
    return model


@pytest.mark.parametrize("mlp_ratio", [0, 2])
def test_cnn_prefix_is_causal(mlp_ratio):
    model = build_model("causal_cnn", mlp_ratio=mlp_ratio, normalization="layernorm")
    original = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    changed = original.clone()
    changed[:, 4:] = 21
    torch.testing.assert_close(model(original)[:, :4], model(changed)[:, :4])
    assert model(original, changed, loss_reduction="none").numel() == original.numel()
    model(original, changed).backward()
    assert model.blocks[0].conv.weight.grad.abs().sum().item() > 0


@pytest.mark.parametrize("family", ["legacy", "dense_gpt", "causal_cnn"])
def test_checkpoint_loads_its_model_family(tmp_path, monkeypatch, family):
    if family == "causal_cnn":
        model = build_model(family, kernel_size=5, mlp_ratio=2)
    else:
        model = build_model("dense_gpt", n_head=2, n_kv_head=1, window_pattern="L")
    metadata = {"model_config": asdict(model.config)}
    if family == "legacy":
        metadata["model_config"].pop("normalization")
        metadata["model_config"].pop("window_pattern")
    else:
        metadata["architecture_family"] = family
    checkpoint_manager.save_checkpoint(tmp_path, 1, model.state_dict(), None, metadata)
    tokenizer = SimpleNamespace(get_vocab_size=lambda: MODEL_DIMENSIONS["vocab_size"])
    monkeypatch.setattr(checkpoint_manager, "get_tokenizer", lambda: tokenizer)
    loaded, _, _ = checkpoint_manager.build_model(tmp_path, 1, torch.device("cpu"), "eval")
    assert type(loaded) is type(model)
    tokens = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(model(tokens), loaded(tokens))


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


def test_committed_recipes_load_and_duplicate_keys_fail(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for family in ("dense_gpt", "causal_cnn"):
        source = root / "experiments" / f"{family.replace('_', '-')}-pilot.yaml"
        assert load_experiment(source).family == family
    bad = tmp_path / "duplicate.yaml"
    bad.write_text("version: 1\nversion: 2\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_experiment(bad)
