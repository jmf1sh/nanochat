"""Evaluate exact-match copy behavior on a held-out Nanochat checkpoint."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

import torch

from nanochat.causal_cnn import copy_candidates
from nanochat.checkpoint_manager import load_model
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.research import add_research_args, tracked_run
from nanochat.tokenizer import get_token_bytes


SLICE_NAMES = ("all", "correct_local", "correct_distant", "incorrect", "absent")


@torch.inference_mode()
def evaluate(model, batches, token_bytes, bos_token_id, receptive_field):
    modes = {"as_trained": {}}
    if getattr(model.config, "copy_bos_token_id", None) is not None:
        modes["local_only"] = {"copy_max_distance": receptive_field - 1}
        modes["disabled"] = {"copy_max_distance": -1}
    totals = torch.zeros(len(SLICE_NAMES), 2, dtype=torch.int32, device=token_bytes.device)
    nats = torch.zeros(len(modes), len(SLICE_NAMES), device=token_bytes.device)
    for inputs, targets in batches:
        candidate, distance = copy_candidates(inputs, bos_token_id)
        byte_counts = token_bytes[targets]
        valid = byte_counts > 0
        available = distance >= 0
        correct = available & (candidate == targets)
        masks = torch.stack((
            valid,
            valid & correct & (distance < receptive_field),
            valid & correct & (distance >= receptive_field),
            valid & available & ~correct,
            valid & ~available,
        ))
        totals[:, 0] += masks.sum(dim=(1, 2), dtype=torch.int32)
        totals[:, 1] += (masks * byte_counts).sum(dim=(1, 2), dtype=torch.int32)
        for index, options in enumerate(modes.values()):
            losses = model(inputs, targets, loss_reduction="none", **options).view_as(targets)
            nats[index] += (masks * losses).sum(dim=(1, 2))
    counts = totals.tolist()
    return {
        mode: {
            name: {
                "tokens": tokens,
                "bytes": byte_count,
                "bpb": loss / (math.log(2) * byte_count) if byte_count else None,
            }
            for name, (tokens, byte_count), loss in zip(SLICE_NAMES, counts, losses)
        }
        for mode, losses in zip(modes, nats.tolist())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_tags", nargs="+")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--receptive-field", type=int, default=135)
    parser.add_argument("--skip-positions", type=int, default=262144)
    parser.add_argument("--positions", type=int, default=262144)
    parser.add_argument("--output", type=Path, help="write the JSON report to this path")
    add_research_args(parser)
    args = parser.parse_args()
    device = torch.device(args.device)
    token_bytes = get_token_bytes(device=device)
    reports = {}
    for tag in args.model_tags:
        model, tokenizer, metadata = load_model("base", device, "eval", model_tag=tag)
        sequence_len = model.config.sequence_len
        if args.skip_positions % sequence_len or args.positions <= 0 or args.positions % sequence_len:
            parser.error("position counts must be multiples of sequence length, with a positive evaluation size")
        # The loader packs rows in the same order independent of batch size.
        skip = args.skip_positions // sequence_len
        rows = args.positions // sequence_len
        loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, 1, sequence_len, split="val", device=device
        )
        scores = evaluate(model, islice(loader, skip, skip + rows), token_bytes,
                          tokenizer.get_bos_token_id(), args.receptive_field)
        run_id = metadata.get("mlflow_run_id")
        report = {"run_id": run_id, "step": metadata["step"], "skip_positions": args.skip_positions,
                  "positions": args.positions, "scores": scores}
        if args.mlflow_run:
            eval_args = argparse.Namespace(**vars(args))
            eval_args.model_tag = tag
            eval_args.mlflow_run = f"{args.mlflow_run}-{tag}"
            with tracked_run(eval_args, "copy-eval", device.type) as tracking:
                tracking.details["training MLflow run"] = run_id
                tracking.artifact("copy-heldout.json", report)
                tracking.metrics(metadata["step"], heldout_bpb=scores["as_trained"]["all"]["bpb"])
        reports[tag] = report
    output = json.dumps(reports, indent=2)
    if args.output:
        args.output.write_text(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
