"""Measure the packed-token input ceiling, with optional host-side profiling.

Run from the repo root with NANOCHAT_BASE_DIR set to the desired local data:
python -m dev.benchmark_input_pipeline --device mps --profile
"""

import argparse
import cProfile
import json
import pstats
from statistics import median
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


def measure(batches, steps, warmup, accumulation, tokens_per_batch, synchronize, model=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3) if model is not None else None
    times = []
    for step in range(steps + warmup):
        start = perf_counter()
        for _ in range(accumulation):
            inputs, targets = next(batches)
            if model is not None:
                # A small next-token classification task keeps the usual forward,
                # backward, and optimizer cadence while minimizing model compute.
                logits = model(inputs).flatten(0, 1)
                loss = F.cross_entropy(logits, targets.flatten().remainder(logits.size(-1)))
                (loss / accumulation).backward()
        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        synchronize()
        if step >= warmup:
            times.append(perf_counter() - start)
    seconds = sum(times)
    return {
        "tokens_per_second": steps * accumulation * tokens_per_batch / seconds,
        "seconds": seconds,
        "median_step_ms": 1000 * median(times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--profile", action="store_true", help="profile the CPU loader in a separate pass")
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0:
        parser.error("--steps must be positive and --warmup must be nonnegative")

    from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
    from nanochat.tokenizer import get_tokenizer

    tokenizer = get_tokenizer()
    microbatch_size, context, accumulation = 2, 512, 4
    sync = torch.mps.synchronize if args.device == "mps" else lambda: None

    def stream(device):
        return tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, microbatch_size, context, split="train", device=device,
        )

    def tiny_model():
        torch.manual_seed(42)
        return nn.Sequential(nn.Embedding(tokenizer.get_vocab_size(), 4), nn.Linear(4, 8)).to(args.device)

    settings = (args.steps, args.warmup, accumulation, microbatch_size * context)
    loader = stream(args.device)
    batch_count = (args.steps + args.warmup) * accumulation
    preloaded = [(x.clone(), y.clone()) for x, y in (next(loader) for _ in range(batch_count))]
    sync()
    print(json.dumps({
        "device": args.device,
        "steps": args.steps,
        "warmup_steps": args.warmup,
        "tokens_per_step": accumulation * microbatch_size * context,
        "host_loader_only": measure(stream("cpu"), *settings, lambda: None),
        "loader_only": measure(stream(args.device), *settings, sync),
        "tiny_streaming": measure(stream(args.device), *settings, sync, tiny_model()),
        "tiny_preloaded": measure(iter(preloaded), *settings, sync, tiny_model()),
    }, indent=2), flush=True)

    if args.profile:
        loader = stream("cpu")
        for _ in range(args.warmup * accumulation):
            next(loader)
        with cProfile.Profile() as profile:
            for _ in range(args.steps * accumulation):
                next(loader)
        pstats.Stats(profile).strip_dirs().sort_stats("tottime").print_stats(20)


if __name__ == "__main__":
    main()
