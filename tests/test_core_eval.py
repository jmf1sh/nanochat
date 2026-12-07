from unittest.mock import Mock

import pytest
import torch

from nanochat import core_eval
from nanochat.research import GPT2_CORE, ResearchRun


def test_sample_cap_keeps_the_full_fewshot_pool(monkeypatch):
    dataset = list(range(20))
    evaluate_example = Mock(side_effect=[True, False])
    monkeypatch.setattr(core_eval, "evaluate_example", evaluate_example)
    device = torch.device("cpu")
    task_meta = {"num_fewshot": 10}

    assert core_eval.evaluate_task(None, None, dataset, device, task_meta, max_per_task=2) == 0.5
    assert [call.args[0] for call in evaluate_example.call_args_list] == [0, 1]
    assert all(call.args[3] is dataset for call in evaluate_example.call_args_list)


@pytest.mark.parametrize(
    "score, cap, expected",
    [
        (GPT2_CORE, -1, {"core_full": GPT2_CORE, "core_margin": 0, "core_pass": 0}),
        (GPT2_CORE + 1e-8, -1, {"core_full": GPT2_CORE + 1e-8, "core_margin": 1e-8, "core_pass": 1}),
        (0.5, 2, {"core_sampled": 0.5}),
    ],
)
def test_core_gate_uses_only_unrounded_full_scores(score, cap, expected, monkeypatch):
    run = ResearchRun()
    log_metrics = Mock()
    monkeypatch.setattr(run, "metrics", log_metrics)

    run.core({"core_metric": score}, max_per_task=cap, step=20)

    assert log_metrics.call_args.args == (20,)
    assert log_metrics.call_args.kwargs == pytest.approx(expected)
