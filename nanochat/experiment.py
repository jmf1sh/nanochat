"""Versioned experiment configuration and reproducible local data inputs."""

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re

import yaml


TRAIN_OPTIONS = {
    "device_type", "num_iterations", "device_batch_size", "total_batch_size", "seed",
    "eval_every", "eval_tokens", "sample_every", "save_every", "warmup_steps",
    "warmdown_ratio", "final_lr_frac", "save_every_seconds", "keep_last_checkpoints",
}
TRAIN_REQUIRED = {"device_type", "num_iterations", "device_batch_size", "total_batch_size", "seed"}
MUON_OPTIONS = {"embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr", "weight_decay"}
EVAL_OPTIONS = {"modes", "max_per_task", "device_batch_size", "split_tokens"}


def check_keys(values, required, optional, section):
    if not isinstance(values, dict) or any(not isinstance(key, str) for key in values):
        raise ValueError(f"{section} must be a mapping with string keys")
    missing = required - values.keys()
    extra = values.keys() - required - optional
    if missing or extra:
        raise ValueError(f"{section}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def check_id(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", value):
        raise ValueError(f"{label} must be a portable identifier (lowercase letters, digits, _ or -)")


@dataclass(frozen=True)
class Experiment:
    path: Path
    source: str
    digest: str
    config: dict

    @property
    def family(self):
        return self.config["architecture"]["family"]

    @property
    def model_params(self):
        return self.config["architecture"]["params"]

    @property
    def metadata(self):
        repo_root = Path(__file__).resolve().parents[1]
        path = self.path.relative_to(repo_root) if self.path.is_relative_to(repo_root) else self.path.name
        return {"id": self.config["id"], "path": str(path), "sha256": self.digest}

    def track(self, tracking):
        tracking.params(experiment_id=self.config["id"], experiment_sha256=self.digest)
        tracking.details["experiment config"] = self.metadata["path"]
        tracking.text("experiment.yaml", self.source)


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(node.value) != len(mapping):
            raise ValueError("Experiment YAML contains duplicate mapping keys")
        return mapping


def load_experiment(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    source = raw.decode("utf-8")
    config = yaml.load(source, Loader=UniqueKeyLoader)
    check_keys(config, {"version", "id", "hypothesis", "architecture", "training", "optimizer",
                        "evaluation", "data"}, set(), "experiment")
    if type(config["version"]) is not int or config["version"] != 1:
        raise ValueError("Only experiment config version 1 is supported")
    check_id(config["id"], "Experiment ID")
    check_id(config["hypothesis"], "Hypothesis ID")
    architecture = config["architecture"]
    check_keys(architecture, {"family", "params"}, set(), "architecture")
    check_id(architecture["family"], "Architecture family")
    if not isinstance(architecture["params"], dict):
        raise ValueError("architecture.params must be a mapping")
    model_params = architecture["params"]
    required_dimensions = {"sequence_len", "vocab_size", "n_layer", "n_embd"}
    check_keys(model_params, required_dimensions, model_params.keys() - required_dimensions, "architecture.params")
    for key in required_dimensions:
        if type(model_params[key]) is not int or model_params[key] < 1:
            raise ValueError(f"architecture.params.{key} must be a positive integer")
    training = config["training"]
    check_keys(training, TRAIN_REQUIRED | {"dtype", "compile"},
               TRAIN_OPTIONS - TRAIN_REQUIRED | {"world_size", "wall_time_seconds"}, "training")
    if training["device_type"] not in {"cpu", "mps", "cuda"} or training["dtype"] not in {"float32", "bfloat16", "float16"}:
        raise ValueError("Specify an explicit training device and dtype")
    if type(training["compile"]) is not bool:
        raise ValueError("training.compile must be true or false")
    for key in ("num_iterations", "device_batch_size", "total_batch_size"):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if "wall_time_seconds" in training:
        budget = training["wall_time_seconds"]
        if type(budget) is not int or budget < 1:
            raise ValueError("training.wall_time_seconds must be a positive integer")
    for key in ("seed", "eval_every", "eval_tokens", "sample_every", "save_every", "warmup_steps"):
        if key in training and type(training[key]) is not int:
            raise ValueError(f"training.{key} must be an integer")
    if training["seed"] < 0 or training.get("warmup_steps", 40) < 0:
        raise ValueError("training.seed and training.warmup_steps must be nonnegative")
    for key in ("warmdown_ratio", "final_lr_frac"):
        if key in training and (type(training[key]) not in (float, int) or not 0 <= training[key] <= 1):
            raise ValueError(f"training.{key} must be between zero and one")
    world_size = training.get("world_size", 1)
    if type(world_size) is not int or world_size < 1 or (world_size > 1 and training["device_type"] != "cuda"):
        raise ValueError("training.world_size must be positive and multiple ranks require CUDA")
    microbatch_tokens = world_size * training["device_batch_size"] * model_params["sequence_len"]
    if training["total_batch_size"] % microbatch_tokens:
        raise ValueError("training.total_batch_size must be a multiple of the global microbatch tokens")
    if training.get("eval_every", 250) > 0 and training.get("eval_tokens", 80 * 524288) < microbatch_tokens:
        raise ValueError("training.eval_tokens must cover at least one global microbatch")
    optimizer = config["optimizer"]
    if not isinstance(optimizer, dict):
        raise ValueError("optimizer must be a mapping")
    if optimizer.get("family") == "adamw":
        check_keys(optimizer, {"family", "lr", "weight_decay", "betas", "eps"}, set(), "optimizer")
        betas = optimizer["betas"]
        if not isinstance(betas, list) or len(betas) != 2 or any(
            type(value) not in (int, float) or not 0 <= value < 1 for value in betas
        ):
            raise ValueError("optimizer.betas must contain two numbers in [0, 1)")
        for name in ("lr", "eps", "weight_decay"):
            value = optimizer[name]
            if type(value) not in (int, float) or not 0 <= value < float("inf") or (name != "weight_decay" and value == 0):
                raise ValueError(f"Invalid optimizer.{name}")
    elif optimizer.get("family") == "muon_adamw":
        check_keys(optimizer, {"family"}, MUON_OPTIONS, "optimizer")
        if architecture["family"] != "dense_gpt":
            raise ValueError("muon_adamw requires the dense_gpt architecture")
        for name in optimizer.keys() - {"family"}:
            if type(optimizer[name]) not in (int, float) or not 0 <= optimizer[name] < float("inf"):
                raise ValueError(f"Invalid optimizer.{name}")
    else:
        raise ValueError("optimizer.family must be adamw or muon_adamw")
    evaluation = config["evaluation"]
    check_keys(evaluation, EVAL_OPTIONS, set(), "evaluation")
    modes = evaluation["modes"]
    if not isinstance(modes, list) or not modes or any(mode not in ("core", "bpb", "sample") for mode in modes):
        raise ValueError("evaluation.modes must list core, bpb, or sample")
    cap = evaluation["max_per_task"]
    if type(cap) is not int or (cap != -1 and cap < 1):
        raise ValueError("evaluation.max_per_task must be -1 (full) or a positive integer")
    for key in ("device_batch_size", "split_tokens"):
        if type(evaluation[key]) is not int or evaluation[key] < 1:
            raise ValueError(f"evaluation.{key} must be a positive integer")
    if "bpb" in modes and evaluation["split_tokens"] < world_size * evaluation["device_batch_size"] * model_params["sequence_len"]:
        raise ValueError("evaluation.split_tokens must cover at least one global microbatch")
    check_keys(config["data"], {"files"}, {"tokenizer_dir", "packed_train"}, "data")
    tokenizer_dir = config["data"].get("tokenizer_dir", "tokenizer")
    if not isinstance(tokenizer_dir, str) or not tokenizer_dir.strip():
        raise ValueError("data.tokenizer_dir must be a nonempty path")
    if "packed_train" in config["data"]:
        packed_train = config["data"]["packed_train"]
        if (not isinstance(packed_train, str) or not packed_train.strip() or Path(packed_train).is_absolute()
                or ".." in Path(packed_train).parts or Path(packed_train).suffix != ".u16"):
            raise ValueError("data.packed_train must be a relative .u16 token file inside the data directory")
        if world_size != 1 or optimizer["family"] != "adamw" or "wall_time_seconds" in training:
            raise ValueError("Packed epoch training requires one rank, AdamW, and an update budget")
    for key in ("save_every_seconds", "keep_last_checkpoints"):
        if key in training and (type(training[key]) is not int or training[key] < 1 or world_size != 1):
            raise ValueError(f"training.{key} requires a positive integer and one rank")
    files = config["data"]["files"]
    if not isinstance(files, dict) or not files or any(
        not isinstance(name, str) or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        for name, digest in files.items()
    ):
        raise ValueError("data.files must map each input file to its SHA-256 digest")
    return Experiment(path, source, sha256(raw).hexdigest(), config)


def data_fingerprints(expected=None, packed_train=None):
    """Hash the same sorted dataset that the loader sees, plus tokenizer inputs."""
    from nanochat.common import get_base_dir
    from nanochat.dataset import list_parquet_files
    from nanochat.tokenizer import get_tokenizer_dir

    root = Path(os.path.abspath(get_base_dir()))
    shards = [Path(os.path.abspath(shard)) for shard in list_parquet_files()]
    if len(shards) < 2:
        raise ValueError("Expected at least one training shard and one validation shard")
    files = {path.relative_to(root).as_posix(): path for path in shards}
    if packed_train is not None:
        files[Path(packed_train).as_posix()] = root / packed_train
    # Keep tokenizer fingerprint keys stable when the same files are shared across corpora.
    tokenizer_dir = get_tokenizer_dir()
    for name in ("tokenizer.pkl", "token_bytes.pt"):
        files[f"tokenizer/{name}"] = tokenizer_dir / name
    if expected is not None:
        check_keys(expected, files.keys(), set(), "data.files")
    fingerprints = {}
    for name, path in files.items():
        fingerprint = sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(2**20), b""):
                fingerprint.update(chunk)
        fingerprints[name] = fingerprint.hexdigest()
        if expected is not None and fingerprints[name] != expected[name]:
            raise ValueError(f"Dataset fingerprint mismatch for {name}")
    return fingerprints
