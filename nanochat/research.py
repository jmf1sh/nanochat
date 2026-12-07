"""Opt-in local tracking for base-model research runs."""

import logging
import math
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import psutil
import torch

from nanochat.common import COMPUTE_DTYPE, get_base_dir, get_dist_info, print0

GPT2_CORE = 0.256525


def add_research_args(parser):
    parser.add_argument("--mlflow-run", help="enable MLflow tracking with this run name")
    parser.add_argument("--hypothesis", help="wiki hypothesis ID, shared by related runs")


class ResearchRun:
    def __init__(self, client=None, run_id=None):
        self.client = client
        self.run_id = run_id
        self.latest = {}
        self.details = {}

    def params(self, **values):
        if self.run_id:
            for key, value in values.items():
                self.client.log_param(self.run_id, key, value)

    def metrics(self, step, **values):
        if not self.run_id:
            return
        from mlflow.entities import Metric

        timestamp = int(time.time() * 1000)
        metrics = [Metric(key, float(value), timestamp, step) for key, value in values.items()]
        self.client.log_batch(self.run_id, metrics=metrics)
        self.latest.update(values)

    def artifact(self, path, data):
        if self.run_id:
            self.client.log_dict(self.run_id, data, path)

    def text(self, path, data):
        if self.run_id:
            self.client.log_text(self.run_id, data, path)

    def core(self, results, max_per_task, step):
        score = results["core_metric"]
        if not math.isfinite(score):
            raise ValueError(f"Non-finite CORE score at step {step}: {score}")
        if max_per_task == -1:
            passed = score > GPT2_CORE
            print0(f"Full CORE {score:.9f} | GPT-2 threshold > {GPT2_CORE}: {'PASS' if passed else 'BELOW THRESHOLD'}")
            self.metrics(step, core_full=score, core_margin=score - GPT2_CORE, core_pass=int(passed))
        else:
            print0(f"Sampled CORE {score:.9f} | up to {max_per_task} examples per task")
            self.metrics(step, core_sampled=score)
        self.artifact(f"core/step-{step:06d}.json", {"max_per_task": max_per_task, **results})

    def report(self, status, elapsed, error):
        lines = [
            f"# {self.details['name']}",
            "",
            f"- MLflow run: `{self.run_id}`",
            f"- Status: {status}",
            f"- Wall time: {elapsed:.2f} s",
        ]
        for label, value in self.details.items():
            if label != "name" and value is not None:
                lines.append(f"- {label}: {value}")
        lines.append(f"- Full CORE: {self.latest.get('core_full', 'unavailable')}")
        lines.append(f"- Sampled CORE: {self.latest.get('core_sampled', 'unavailable')}")
        if "core_pass" in self.latest:
            lines.append(f"- GPT-2 threshold: {'PASS' if self.latest['core_pass'] else 'BELOW THRESHOLD'}")
            lines.append(f"- Margin from GPT-2: {self.latest['core_margin']:+.9f}")
        if error:
            lines.append(f"- Error: {error}")
        lines.extend(["", "## Interpretation", "", "Record what the result changes about the hypothesis in the wiki.", ""])
        self.client.log_text(self.run_id, "\n".join(lines), "attempt.md")


def git_info(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).resolve().parents[1], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@contextmanager
def tracked_run(args, stage, device_type):
    _, rank, _, world_size = get_dist_info()
    if not args.mlflow_run or rank != 0:
        yield ResearchRun()
        return

    try:
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    except ImportError as error:
        raise RuntimeError("Install the research extra to use --mlflow-run") from error

    directory = Path(get_base_dir(), "mlflow").resolve()
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        directory.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{directory / 'tracking.db'}"
        artifact_location = (directory / "artifacts").as_uri()
    else:
        artifact_location = None
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("nanochat-research")
    if experiment is None:
        try:
            experiment_id = client.create_experiment("nanochat-research", artifact_location)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            experiment_id = client.get_experiment_by_name("nanochat-research").experiment_id
    else:
        experiment_id = experiment.experiment_id

    commit = git_info("rev-parse", "HEAD")
    changes = git_info("status", "--porcelain")
    tags = {"stage": stage}
    if commit:
        tags["mlflow.source.git.commit"] = commit
    if args.hypothesis:
        tags["hypothesis"] = args.hypothesis
    info = client.create_run(experiment_id, tags=tags, run_name=args.mlflow_run).info
    run = ResearchRun(client, info.run_id)
    print0(f"MLflow {stage} run: {run.run_id}")
    run.details.update(name=args.mlflow_run, stage=stage, hypothesis=args.hypothesis,
                       commit=commit, device=device_type, checkpoint=args.model_tag)
    started = time.perf_counter()
    status, error_message = "FINISHED", None
    try:
        run.params(**vars(args))
        run.params(actual_device=device_type, world_size=world_size, compute_dtype=str(COMPUTE_DTYPE),
                   torch_version=torch.__version__, platform=platform.platform(),
                   ram_bytes=psutil.virtual_memory().total, git_dirty=None if changes is None else bool(changes),
                   base_dir=get_base_dir(), torch_compile_disable=os.environ.get("TORCH_COMPILE_DISABLE"),
                   mps_cpu_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"))
        yield run
    except BaseException as error:
        status = "KILLED" if isinstance(error, KeyboardInterrupt) else "FAILED"
        error_message = f"{type(error).__name__}: {error}"
        raise
    finally:
        elapsed = time.perf_counter() - started
        try:
            try:
                run.metrics(0, wall_seconds=elapsed)
                run.report(status, elapsed, error_message)
            except Exception:
                if status == "FINISHED":
                    status = "FAILED"
                raise
            finally:
                client.set_terminated(run.run_id, status=status)
        except Exception:
            if error_message is None:
                raise
            logging.exception("Could not finalize MLflow run %s", run.run_id)
