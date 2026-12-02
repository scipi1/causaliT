"""Paired metric arithmetic without additional model forwards."""
from types import SimpleNamespace

import pytest
import torch

from causaliT.training.forecasters.attention_selector_forecaster import AttentionSelectorForecaster


def test_validation_gap_is_signed_detached_and_nodewise():
    logged = {}
    def log(key, value, **kwargs):
        assert not value.requires_grad
        assert kwargs['batch_size'] == 1
        assert kwargs['on_epoch'] and not kwargs['on_step']
        logged[key] = float(value)
    baseline = torch.tensor([[[1.], [3.]]], requires_grad=True)
    conditioned = torch.tensor([[[2.], [1.]]], requires_grad=True)
    AttentionSelectorForecaster._log_conditioning_gap(
        SimpleNamespace(log=log), baseline, conditioned, torch.zeros(1, 2), 1)
    assert logged['val_recon_baseline_mse'] == 5.
    assert logged['val_recon_conditioned_mse'] == 2.5
    assert logged['val_recon_gap_mse'] == -2.5
    assert logged['val_recon_gap_mae'] == pytest.approx(-0.5)
    assert logged['val_conditioned_mse_S1'] == 4.
    assert logged['val_conditioned_mse_X1'] == 1.
    assert baseline.grad is None and conditioned.grad is None


def test_paired_errors_weight_batches_and_preserve_parameters_and_policy():
    from causaliT.evaluation.eval_funs.conditioning_gap import paired_errors

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
            self.stage = 'recon'
            self.val_idx = 0
            self.homogeneous_nodes = False

        @property
        def model(self):
            return self

        def order_attention(self):
            return self

        def policy_state(self):
            return self.stage

        def restore_policy(self, state):
            self.stage = state

        def set_stage_policy(self, stage, **kwargs):
            self.stage = stage

        def forward(self, S, X):
            return (X * self.weight if self.stage == 'recon' else X * 0), None, {}

    model = Model()
    X = torch.tensor([[[1.]], [[1.]], [[4.]]])
    def batches():
        return [(X[:2], X[:2]), (X[2:], X[2:])]
    saved = model.weight.detach().clone()
    first = paired_errors(model, batches())
    second = paired_errors(model, batches())
    assert first['random_mse'][0] == 0.
    assert first['conditioned_mse'][0] == 6.
    assert first['gap_mae'][0] == 2.
    for key in first:
        assert (first[key] == second[key]).all()
    torch.testing.assert_close(model.weight, saved)
    assert model.weight.grad is None
    assert model.stage == 'recon'