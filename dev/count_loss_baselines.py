"""Fit unigram and bigram baselines to the first packed training epoch."""

import argparse
import json
import math

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-tokens", type=int, default=262144)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-len", type=int, default=512)
    args = parser.parse_args()
    microbatch = args.batch_size * args.sequence_len
    if microbatch < 1 or args.batch_size < 1 or args.eval_tokens < 1 or args.eval_tokens % microbatch:
        parser.error("batch dimensions must be positive and eval tokens must be a positive microbatch multiple")

    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    from nanochat.tokenizer import get_token_bytes, get_tokenizer

    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes().numpy()
    vocab = tokenizer.get_vocab_size()

    def batches(split):
        return tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, args.batch_size, args.sequence_len, split, device="cpu",
        )

    counts = np.zeros((vocab, vocab), dtype=np.int64)
    for x, y, state in batches("train"):
        if state["epoch"] > 1:
            break
        np.add.at(counts, (x.numpy().ravel(), y.numpy().ravel()), 1)

    train_tokens = int(counts.sum())
    unigram = (counts.sum(axis=0) + 1) / (train_tokens + vocab)
    context_counts = counts.sum(axis=1)
    strength = 32  # Prior mass from the fitted unigram distribution.
    all_nats = np.zeros(3)
    text_nats = np.zeros(3)
    text_tokens = text_bytes = 0
    validation = batches("val")
    for _ in range(args.eval_tokens // microbatch):
        x, y, _ = next(validation)
        context, target = x.numpy().ravel(), y.numpy().ravel()
        byte_lengths = token_bytes[target]
        text = byte_lengths > 0
        bigram = (counts[context, target] + strength * unigram[target]) / (context_counts[context] + strength)
        losses = np.stack((
            np.full(microbatch, math.log(vocab)), -np.log(unigram[target]), -np.log(bigram),
        ))
        all_nats += losses.sum(axis=1)
        text_nats += losses[:, text].sum(axis=1)
        text_tokens += int(text.sum())
        text_bytes += int(byte_lengths.sum())

    names = ("uniform", "unigram", "bigram")
    print(json.dumps({
        "train_positions": train_tokens,
        "validation_positions": args.eval_tokens,
        "validation_text_positions": text_tokens,
        "validation_text_bytes": text_bytes,
        "bigram_prior_strength": strength,
        "baselines": {name: {"nats_per_token": nats / args.eval_tokens,
                             "bpb": nats_text / (math.log(2) * text_bytes)}
                      for name, nats, nats_text in zip(names, all_nats, text_nats)},
    }, indent=2))


if __name__ == "__main__":
    main()
