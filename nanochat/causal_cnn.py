"""Minimal causal convolutional language model with optional tokenwise MLPs."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from nanochat.common import COMPUTE_DTYPE
from nanochat.model_layers import Linear, activation_norm


@dataclass
class CausalCNNConfig:
    sequence_len: int
    vocab_size: int
    n_layer: int
    n_embd: int
    kernel_size: int = 3
    mlp_ratio: int = 0
    normalization: str = "rmsnorm"
    dilations: tuple[int, ...] | None = None
    copy_bos_token_id: int | None = None

    def __post_init__(self):
        for name in ("sequence_len", "vocab_size", "n_layer", "n_embd", "kernel_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.mlp_ratio) is not int or self.mlp_ratio < 0:
            raise ValueError("mlp_ratio must be a nonnegative integer")
        if self.normalization not in {"rmsnorm", "layernorm", "none"}:
            raise ValueError("normalization must be rmsnorm, layernorm, or none")
        if self.copy_bos_token_id is not None and (
            type(self.copy_bos_token_id) is not int or not 0 <= self.copy_bos_token_id < self.vocab_size
        ):
            raise ValueError("copy_bos_token_id must be a token in the vocabulary")
        if self.dilations is not None:
            if (not isinstance(self.dilations, (list, tuple)) or len(self.dilations) != self.n_layer
                    or any(type(dilation) is not int or dilation < 1 for dilation in self.dilations)):
                raise ValueError("dilations must contain one positive integer per layer")
            self.dilations = tuple(self.dilations)

    @property
    def receptive_field(self):
        dilation_sum = self.n_layer if self.dilations is None else sum(self.dilations)
        return 1 + (self.kernel_size - 1) * dilation_sum


class CausalConvBlock(nn.Module):
    def __init__(self, config, dilation=1):
        super().__init__()
        width = config.n_embd
        self.conv = nn.Conv1d(width, width, config.kernel_size, dilation=dilation, bias=False)
        self.left_padding = (config.kernel_size - 1) * dilation
        self.normalization = config.normalization
        hidden = width * config.mlp_ratio
        self.mlp = nn.Sequential(
            Linear(width, hidden, bias=False), nn.GELU(), Linear(hidden, width, bias=False)
        ) if hidden else None

    def forward(self, x):
        channels = activation_norm(x, self.normalization).transpose(1, 2)
        channels = F.pad(channels, (self.left_padding, 0))
        conv = F.conv1d(channels, self.conv.weight.to(dtype=x.dtype), dilation=self.conv.dilation)
        x = x + F.gelu(conv.transpose(1, 2))
        if self.mlp is not None:
            x = x + self.mlp(activation_norm(x, self.normalization))
        return x


def copy_candidates(idx, bos_token_id):
    """Return the token after the last same-document match and its lookback distance.

    An unavailable candidate has distance -1. Sort by token then position so
    adjacent occurrences are in causal order, then scatter back to row order.
    """
    length = idx.size(1)
    positions = torch.arange(length, device=idx.device)
    order = (idx * length + positions).argsort(dim=1)
    previous = F.pad(order[:, :-1], (1, 0))
    matching = (idx.gather(1, order) == idx.gather(1, previous)) & (positions > 0)
    previous = torch.empty_like(order).scatter(1, order, torch.where(matching, previous, -1))
    doc_start = torch.where(idx == bos_token_id, positions, 0).cummax(dim=1).values
    available = (previous >= doc_start) & (idx != bos_token_id)
    source = previous + 1
    distance = torch.where(available, positions - source, -1)
    return idx.gather(1, source), distance


class CausalCNN(nn.Module):
    supports_kv_cache = False

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.n_embd)
        dilations = config.dilations if config.dilations is not None else (1,) * config.n_layer
        self.blocks = nn.Sequential(*(CausalConvBlock(config, dilation) for dilation in dilations))
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)
        self.copy_gate = nn.Linear(config.n_embd, 1) if config.copy_bos_token_id is not None else None

    @torch.no_grad()
    def init_weights(self):
        self.embedding.reset_parameters()
        for block in self.blocks:
            block.conv.reset_parameters()
            if block.mlp is not None:
                block.mlp[0].reset_parameters()
                block.mlp[2].reset_parameters()
        nn.init.normal_(self.lm_head.weight, std=0.001)
        if self.copy_gate is not None:
            nn.init.zeros_(self.copy_gate.weight)
            nn.init.constant_(self.copy_gate.bias, -4.6)

    def get_device(self):
        return self.embedding.weight.device

    def num_scaling_params(self):
        embedding = self.embedding.weight.numel()
        output = self.lm_head.weight.numel()
        total = sum(param.numel() for param in self.parameters())
        return {"wte": embedding, "lm_head": output, "backbone": total - embedding - output, "total": total}

    def estimate_flops(self):
        counts = self.num_scaling_params()
        return 6 * (counts["total"] - counts["wte"])

    def forward(self, idx, targets=None, loss_reduction="mean", *, copy_max_distance=None):
        x = self.embedding(idx).to(COMPUTE_DTYPE)
        x = self.blocks(x)
        x = activation_norm(x, self.config.normalization)
        logits = self.lm_head(x).float()
        if self.copy_gate is None or copy_max_distance == -1:
            if targets is None:
                return logits
            return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1, reduction=loss_reduction)

        candidate, distance = copy_candidates(idx, self.config.copy_bos_token_id)
        available = distance >= 0
        if copy_max_distance is not None:
            available = available & (distance <= copy_max_distance)
        gate = self.copy_gate(x.to(self.copy_gate.weight.dtype)).squeeze(-1).float()
        log_generate = torch.where(available, F.logsigmoid(-gate), 0.0)
        log_copy = F.logsigmoid(gate)
        if targets is None:
            log_probs = logits.log_softmax(dim=-1) + log_generate.unsqueeze(-1)
            candidate = candidate.unsqueeze(-1)
            base = log_probs.gather(-1, candidate).squeeze(-1)
            mixed = torch.where(available, torch.logaddexp(base, log_copy), base)
            return log_probs.scatter(-1, candidate, mixed.unsqueeze(-1))

        base_nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1, reduction="none")
        base = log_generate - base_nll.view_as(targets)
        mixed = torch.where(available & (candidate == targets), torch.logaddexp(base, log_copy), base)
        valid = targets != -1
        loss = torch.where(valid, -mixed, 0.0).flatten()
        if loss_reduction == "none":
            return loss
        if loss_reduction == "sum":
            return loss.sum()
        if loss_reduction == "mean":
            return loss.sum() / valid.sum()
        raise ValueError(f"Unsupported loss reduction: {loss_reduction!r}")
