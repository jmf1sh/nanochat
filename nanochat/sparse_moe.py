"""GPT with dropless top-1 expert routing in each feed-forward block."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from nanochat.gpt import Block, GPT, GPTConfig, MLP
from nanochat.model_layers import Linear


@dataclass
class SparseMoEConfig(GPTConfig):
    n_experts: int = 8
    router_aux_loss_weight: float = 0.01

    def __post_init__(self):
        super().__post_init__()
        if type(self.n_experts) is not int or self.n_experts < 2:
            raise ValueError("n_experts must be an integer >= 2")
        weight = self.router_aux_loss_weight
        if type(weight) not in (int, float) or not 0 <= weight < math.inf:
            raise ValueError("router_aux_loss_weight must be finite and nonnegative")


class SparseMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = Linear(config.n_embd, config.n_experts, bias=False)
        self.experts = nn.ModuleList(MLP(config) for _ in range(config.n_experts))

    def init_weights(self, scale):
        nn.init.uniform_(self.router.weight, -scale, scale)
        for expert in self.experts:
            expert.init_weights(scale)

    @torch.compiler.disable
    def dispatch(self, tokens, expert_ids, counts):
        # Group tokens with one host transfer of the split sizes per layer.
        active = [(expert, count) for expert, count in zip(self.experts, counts.tolist()) if count]
        experts, sizes = zip(*active)
        order = expert_ids.argsort()
        groups = tokens.index_select(0, order).split(sizes)
        updates = torch.cat([expert(group) for expert, group in zip(experts, groups)])
        return updates.index_select(0, order.argsort())

    def forward(self, x, with_aux=False):
        tokens = x.flatten(0, -2)
        probabilities = self.router(tokens).float().softmax(dim=-1)
        gates, expert_ids = probabilities.max(dim=-1)
        expert_range = torch.arange(len(self.experts), device=x.device)
        counts = (expert_ids[:, None] == expert_range).sum(dim=0)
        updates = self.dispatch(tokens, expert_ids, counts)
        updates = (updates * gates.to(updates.dtype)[:, None]).view_as(x)
        if with_aux:
            fractions = counts / tokens.size(0)
            balance_loss = len(self.experts) * (fractions * probabilities.mean(dim=0)).sum()
            return updates, balance_loss
        return updates


class SparseMoEBlock(Block):
    mlp_type = SparseMLP


class SparseMoEGPT(GPT):
    block_type = SparseMoEBlock

    def __init__(self, config):
        super().__init__(config)
        self.router_aux_loss_weight = config.router_aux_loss_weight

    def num_matmul_params(self):
        # GPT counts all Linear weights. Only one expert's weights act per token.
        inactive_experts = (self.config.n_experts - 1) * sum(
            p.numel() for block in self.transformer.h for p in block.mlp.experts[0].parameters()
        )
        return super().num_matmul_params() - inactive_experts
