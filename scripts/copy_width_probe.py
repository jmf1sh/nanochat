"""Compare trained and linearized tiny CNNs on a synthetic copy task."""

import argparse
import json

import torch
from torch import nn
from torch.func import functional_call, jvp
from torch.nn import functional as F

from nanochat.causal_cnn import CausalCNN, CausalCNNConfig


BOS = 0
KEYS = 16
PAIRS = 8
QUERY_POSITIONS = (1 + 2 * PAIRS, 3 + 2 * PAIRS)


def sample(count, rng):
    keys = torch.rand(count, KEYS, generator=rng).argsort(dim=1)[:, :PAIRS] + 1
    values = torch.randint(1 + KEYS, 1 + 2 * KEYS, keys.shape, generator=rng)
    # Read two different keys from the first half of the table, beyond the local receptive field.
    choices = torch.rand(count, PAIRS // 2, generator=rng).argsort(dim=1)[:, :2]
    queries = torch.stack((keys.gather(1, choices), values.gather(1, choices)), dim=-1)
    table = torch.stack((keys, values), dim=-1)
    sequence = torch.cat((torch.full((count, 1), BOS), table.flatten(1), queries.flatten(1)), dim=1)
    return sequence[:, :-1], queries[:, :, 1]


def readout(model, params, tokens):
    logits = functional_call(model, params, (tokens,))[:, QUERY_POSITIONS]
    return logits.log_softmax(dim=-1)


def probe_kernel(model, params, tokens, targets):
    outputs = readout(model, params, tokens).gather(-1, targets.unsqueeze(-1)).flatten()
    rows = []
    for index, output in enumerate(outputs):
        gradients = torch.autograd.grad(output, tuple(params.values()), retain_graph=index + 1 < len(outputs))
        rows.append(torch.cat(tuple(gradient.flatten() for gradient in gradients)))
    jacobian = torch.stack(rows)
    return (jacobian @ jacobian.T).detach()


def fit(tokens, targets, test_tokens, test_targets, width, seed, use_copy, batch, lr):
    torch.manual_seed(seed)
    config = CausalCNNConfig(
        sequence_len=tokens.size(1), vocab_size=1 + 2 * KEYS, n_layer=2, n_embd=width,
        copy_bos_token_id=BOS if use_copy else None,
    )
    with torch.device("meta"):
        model = CausalCNN(config)
    model.to_empty(device="cpu")
    model.init_weights()
    initial = {name: param.detach().clone() for name, param in model.named_parameters()}
    delta = {name: nn.Parameter(torch.zeros_like(param)) for name, param in initial.items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    linear_optimizer = torch.optim.SGD(delta.values(), lr=lr)

    def linearized(inputs):
        baseline, tangent = jvp(lambda params: readout(model, params, inputs), (initial,), (delta,))
        return baseline + tangent

    def loss(logits, labels):
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten())

    probe_tokens, probe_targets = test_tokens[:8], test_targets[:8]
    start_kernel = probe_kernel(model, dict(model.named_parameters()), probe_tokens, probe_targets)
    scores = []
    steps = len(tokens) // batch
    for step, (inputs, labels) in enumerate(zip(tokens.split(batch), targets.split(batch)), 1):
        optimizer.zero_grad(set_to_none=True)
        loss(readout(model, dict(model.named_parameters()), inputs), labels).backward()
        optimizer.step()
        linear_optimizer.zero_grad(set_to_none=True)
        loss(linearized(inputs), labels).backward()
        linear_optimizer.step()
        if step in (steps // 4, steps):
            with torch.no_grad():
                nonlinear = loss(readout(model, dict(model.named_parameters()), test_tokens), test_targets).item()
                linear = loss(linearized(test_tokens), test_targets).item()
            kernel = probe_kernel(model, dict(model.named_parameters()), probe_tokens, probe_targets)
            scores.append({
                "step": step,
                "nonlinear_kl_nats_per_query": nonlinear,
                "linearized_kl_nats_per_query": linear,
                "relative_ntk_drift": ((kernel - start_kernel).norm() / start_kernel.norm()).item(),
            })
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(2)
    test_inputs, test_targets = sample(256, torch.Generator().manual_seed(20261208))
    results = []
    for seed in args.seeds:
        inputs, targets = sample(args.steps * args.batch_size, torch.Generator().manual_seed(seed))
        for width in args.widths:
            for use_copy in (False, True):
                scores = fit(inputs, targets, test_inputs, test_targets, width, seed, use_copy,
                             args.batch_size, args.lr)
                results.append({"seed": seed, "width": width, "copy": use_copy, "scores": scores})
    print(json.dumps({"config": vars(args), "runs": results}, indent=2))


if __name__ == "__main__":
    main()
