"""Architecture IDs and checkpoint construction."""

import torch

from nanochat.causal_cnn import CausalCNN, CausalCNNConfig
from nanochat.gpt import GPT, GPTConfig


DEFAULT_ARCHITECTURE = "dense_gpt"
ARCHITECTURES = {
    DEFAULT_ARCHITECTURE: (GPTConfig, GPT),
    "causal_cnn": (CausalCNNConfig, CausalCNN),
}


def build_model_meta(family, config_values):
    if family not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {family!r}. Choose from {', '.join(ARCHITECTURES)}")
    config_class, model_class = ARCHITECTURES[family]
    config = config_class(**config_values)
    with torch.device("meta"):
        return model_class(config)
