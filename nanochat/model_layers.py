"""Shared activation and precision operations for language models."""

from torch import nn
from torch.nn import functional as F


class Linear(nn.Linear):
    """Cast weights for the matmul while keeping master weights at their stored dtype."""

    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def activation_norm(x, kind):
    if kind == "rmsnorm":
        return norm(x)
    if kind == "layernorm":
        return F.layer_norm(x, (x.size(-1),))
    return x
