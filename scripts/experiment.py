"""Run a versioned YAML experiment using nanochat's base train and eval entry points."""

import argparse
import os
from pathlib import Path

import yaml

from nanochat.experiment import MUON_OPTIONS, TRAIN_OPTIONS, check_id, data_fingerprints, load_experiment


def cli_options(values):
    return [arg for key, value in values.items() for arg in ("--" + key.replace("_", "-"), str(value))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", help="path to experiment YAML")
    parser.add_argument("--stage", choices=("train", "eval"), default="train")
    parser.add_argument("--attempt", help="unique checkpoint tag and MLflow run name prefix (default: config ID)")
    parser.add_argument("--resume-from", help="source checkpoint tag for a new training attempt")
    parser.add_argument("--resume-from-step", type=int, help="source step (default: latest checkpoint)")
    parser.add_argument("--resume", action="store_true", help="resume the latest complete checkpoint in this attempt")
    parser.add_argument("--next-epoch", action="store_true", help="start another packed pass from a completed epoch")
    parser.add_argument("--data-dir", type=Path, help="local nanochat data directory (default: NANOCHAT_BASE_DIR)")
    parser.add_argument("--fingerprint", action="store_true", help="print the data section for a config")
    parser.add_argument("--tokenizer-dir", help="tokenizer directory for --fingerprint, relative to the data directory")
    args = parser.parse_args()
    if args.tokenizer_dir is not None and (not args.fingerprint or not args.tokenizer_dir.strip()):
        parser.error("--tokenizer-dir requires --fingerprint and a nonempty path")
    if args.data_dir is not None:
        os.environ["NANOCHAT_BASE_DIR"] = str(args.data_dir.resolve())
    try:
        if args.fingerprint:
            data = {}
            if args.tokenizer_dir is not None:
                os.environ["NANOCHAT_TOKENIZER_DIR"] = args.tokenizer_dir
            tokenizer_dir = os.environ.get("NANOCHAT_TOKENIZER_DIR")
            if tokenizer_dir is not None:
                data["tokenizer_dir"] = tokenizer_dir
            data["files"] = data_fingerprints()
            print(yaml.safe_dump({"data": data}, sort_keys=False), end="")
            return
        if args.config is None:
            parser.error("provide a config path or use --fingerprint")
        experiment = load_experiment(args.config)
        config = experiment.config
        if "tokenizer_dir" in config["data"]:
            os.environ["NANOCHAT_TOKENIZER_DIR"] = config["data"]["tokenizer_dir"]
        attempt = args.attempt or config["id"]
        check_id(attempt, "Attempt ID")
        if args.resume:
            if args.stage != "train" or args.resume_from is not None or args.resume_from_step is not None:
                raise ValueError("--resume requires the train stage and selects its own latest checkpoint")
            if "packed_train" not in config["data"] or not config["training"].get("save_every_seconds"):
                raise ValueError("--resume requires a packed epoch with timed checkpoints")
            args.resume_from = attempt
        if args.next_epoch and not args.resume:
            raise ValueError("--next-epoch requires --resume")
        if args.resume_from_step is not None and (args.resume_from is None or args.resume_from_step < 0):
            raise ValueError("--resume-from-step requires --resume-from and a nonnegative step")
        if args.resume_from and not args.resume and (args.stage != "train" or args.resume_from == attempt):
            raise ValueError("--resume-from requires a new training attempt distinct from the source")
        training = config["training"]
        os.environ["NANOCHAT_DTYPE"] = training["dtype"]
        from nanochat.common import get_dist_info

        if get_dist_info()[3] != training.get("world_size", 1):
            raise ValueError("The launcher world size must match training.world_size")
        if "packed_train" in config["data"]:
            data_fingerprints(config["data"]["files"], packed_train=config["data"]["packed_train"])
        else:
            data_fingerprints(config["data"]["files"])
        if args.resume_from:
            from nanochat.checkpoint_manager import find_last_step, resumable_checkpoint_steps
            from nanochat.common import get_base_dir

            check_id(args.resume_from, "Source checkpoint tag")
            resume_step = args.resume_from_step
            if resume_step is None:
                source = Path(get_base_dir(), "base_checkpoints", args.resume_from)
                if args.resume:
                    steps = resumable_checkpoint_steps(source)
                    if not steps:
                        raise ValueError(f"No complete resume checkpoints in {source}")
                    resume_step = steps[-1]
                else:
                    resume_step = find_last_step(source)
            if args.resume:
                epoch_complete = resume_step > 0 and resume_step % training["num_iterations"] == 0
                if args.next_epoch != epoch_complete:
                    raise ValueError("Use --next-epoch only when the latest packed checkpoint completed its epoch")
            elif resume_step >= training["num_iterations"]:
                raise ValueError("training.num_iterations must exceed the source checkpoint step")
    except (ValueError, OSError, AssertionError, yaml.YAMLError) as error:
        parser.error(str(error))

    shared = ["--model-tag", attempt, "--mlflow-run", f"{attempt}-{args.stage}", "--hypothesis", config["hypothesis"]]
    if args.stage == "train":
        from scripts.base_train import main as train

        values = {key: value for key, value in training.items() if key in TRAIN_OPTIONS}
        values["max_seq_len"] = experiment.model_params["sequence_len"]
        if config["optimizer"]["family"] == "muon_adamw":
            values.update({key: value for key, value in config["optimizer"].items() if key in MUON_OPTIONS})
        if args.resume_from:
            values.update(resume_from_tag=args.resume_from, resume_from_step=resume_step)
        flags = ["--next-epoch"] if args.next_epoch else []
        train(shared + cli_options(values) + ["--core-metric-every", "-1"] + flags, experiment)
    else:
        from scripts.base_eval import main as evaluate

        values = config["evaluation"].copy()
        values["eval"] = ",".join(values.pop("modes"))
        values["device_type"] = training["device_type"]
        if "wall_time_seconds" not in training and "packed_train" not in config["data"]:
            values["step"] = training["num_iterations"]
        evaluate(shared + cli_options(values), experiment)


if __name__ == "__main__":
    main()
