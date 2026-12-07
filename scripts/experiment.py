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
    parser.add_argument("--data-dir", type=Path, help="local nanochat data directory (default: NANOCHAT_BASE_DIR)")
    parser.add_argument("--fingerprint", action="store_true", help="print the data section for a config")
    args = parser.parse_args()
    if args.data_dir is not None:
        os.environ["NANOCHAT_BASE_DIR"] = str(args.data_dir.resolve())
    try:
        if args.fingerprint:
            print(yaml.safe_dump({"data": {"files": data_fingerprints()}}, sort_keys=False), end="")
            return
        if args.config is None:
            parser.error("provide a config path or use --fingerprint")
        experiment = load_experiment(args.config)
        config = experiment.config
        attempt = args.attempt or config["id"]
        check_id(attempt, "Attempt ID")
        training = config["training"]
        os.environ["NANOCHAT_DTYPE"] = training["dtype"]
        from nanochat.common import get_dist_info

        if get_dist_info()[3] != training.get("world_size", 1):
            raise ValueError("The launcher world size must match training.world_size")
        data_fingerprints(config["data"]["files"])
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))

    shared = ["--model-tag", attempt, "--mlflow-run", f"{attempt}-{args.stage}", "--hypothesis", config["hypothesis"]]
    if args.stage == "train":
        from scripts.base_train import main as train

        values = {key: value for key, value in training.items() if key in TRAIN_OPTIONS}
        values["max_seq_len"] = experiment.model_params["sequence_len"]
        if config["optimizer"]["family"] == "muon_adamw":
            values.update({key: value for key, value in config["optimizer"].items() if key in MUON_OPTIONS})
        train(shared + cli_options(values) + ["--core-metric-every", "-1"], experiment)
    else:
        from scripts.base_eval import main as evaluate

        values = config["evaluation"].copy()
        values["eval"] = ",".join(values.pop("modes"))
        values.update(device_type=training["device_type"], step=training["num_iterations"])
        evaluate(shared + cli_options(values), experiment)


if __name__ == "__main__":
    main()
