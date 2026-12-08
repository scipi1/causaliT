"""Residual bandwidth events preserve kernel values and gradients."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from causaliT.utils.hsic_bandwidth_logging import (
    log_residual_bandwidths, observe_residual_bandwidths,
    report_residual_bandwidth,
)
from causaliT.utils.hsic_utils import (
    _median_bandwidth, _notime_median_bandwidth, dhsic_residual_independence,
    hsic_pair_matrix, hsic_joint_masked,
)


@pytest.mark.parametrize("kernel", ["rbf", "dirac"])
def test_pairwise_reports_each_computed_residual_sigma(kernel):
    torch.manual_seed(12)
    x = torch.randint(0, 3, (8, 2)).float()
    r = torch.randn(8, 3, requires_grad=True)
    events = []
    with observe_residual_bandwidths(lambda *args: events.append(args)):
        actual = hsic_pair_matrix(x, r, adaptive_bandwidth=True, source_kernel=kernel)
    expected = hsic_pair_matrix(
        x, r, sigma=(torch.stack([_median_bandwidth(c) for c in x.T]),
                     torch.stack([_median_bandwidth(c) for c in r.T])),
        source_kernel=kernel,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), r)[0],
                               torch.autograd.grad(expected.sum(), r)[0])
    assert len(events) == 6
    for context, j, value in events:
        assert context == "pairwise"
        assert not value.requires_grad
        torch.testing.assert_close(value, _median_bandwidth(r[:, j]))


def test_fixed_and_masked_pairs_emit_nothing():
    x, r = torch.randn(8, 2), torch.randn(8, 2)
    callback = Mock()
    with observe_residual_bandwidths(callback):
        hsic_pair_matrix(x, r)
        hsic_pair_matrix(x, r, adaptive_bandwidth=True, pair_weights=torch.zeros(2, 2))
    callback.assert_not_called()


@pytest.mark.parametrize("kind", ["dhsic", "joint"])
def test_other_heuristics_report_actual_sigmas(kind):
    r = torch.randn(8, 3, requires_grad=True)
    events = []
    with observe_residual_bandwidths(lambda *args: events.append(args)):
        if kind == "dhsic":
            dhsic_residual_independence(r)
        else:
            hsic_joint_masked(torch.randn(8, 2), r, torch.ones(3, 2))
    assert len(events) == 3
    heuristic = _notime_median_bandwidth if kind == "dhsic" else _median_bandwidth
    for context, j, value in events:
        assert context == kind
        torch.testing.assert_close(value, heuristic(r[:, j]))


def _forecaster(metric_logger):
    class Forecaster:
        training = True
        _trainer = SimpleNamespace(loggers=[metric_logger], global_step=7,
                                   is_global_zero=True)

        @log_residual_bandwidths
        def step(self, stage="train", fail=False):
            for _ in range(3):
                report_residual_bandwidth(torch.tensor(2.0), 1, "pairwise")
            report_residual_bandwidth(torch.tensor(5.0), 0, "pairwise")
            if fail:
                raise ValueError("test")
            return "ok"

    return Forecaster()


def test_logger_gets_one_batched_call_with_stable_names():
    """One log_metrics call per wrapped call; duplicates averaged; no call_N keys."""
    metric_logger = Mock()
    assert _forecaster(metric_logger).step(stage="test") == "ok"
    metric_logger.log_metrics.assert_called_once_with(
        {"test/hsic_sigma_res/step/pairwise/var_1": 2.0,
         "test/hsic_sigma_res/step/pairwise/var_0": 5.0},
        step=7)


def test_metrics_still_logged_and_observer_restored_on_error():
    metric_logger = Mock()
    with pytest.raises(ValueError, match="test"):
        _forecaster(metric_logger).step(stage="test", fail=True)
    metric_logger.log_metrics.assert_called_once()
    report_residual_bandwidth(torch.tensor(3.0), 1, "pairwise")
    metric_logger.log_metrics.assert_called_once()


def test_csv_logger_gets_one_row_per_call_and_stable_header(tmp_path):
    """Regression test: per-event logging wrote one CSV row per sigma event."""
    import csv
    from pytorch_lightning.loggers.csv_logs import ExperimentWriter

    writer = ExperimentWriter(log_dir=str(tmp_path))
    f = _forecaster(SimpleNamespace(
        log_metrics=lambda m, step=None: writer.log_metrics(m, step)))
    for step in range(5):
        f._trainer.global_step = step
        f.step()
    writer.save()
    rows = list(csv.DictReader(open(tmp_path / "metrics.csv")))
    assert len(rows) == 5, "one CSV row per wrapped call, not per sigma event"
    assert rows[0]["train/hsic_sigma_res/step/pairwise/var_1"] == "2.0"
    assert rows[0]["train/hsic_sigma_res/step/pairwise/var_0"] == "5.0"
    assert not any(k.startswith("call_") or "/call_" in k for k in rows[0])