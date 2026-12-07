"""Row-balanced causal aggregation values, gradients and integration."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from causaliT.training.structural_losses.independence import (
    AntiAdjacencyConfig, KernelOpts, anti_adjacency_loss, row_max_rest_mean,
)
from causaliT.training.forecaster_utils.minibatch_aggregation import pairwise_objective


def config():
    return AntiAdjacencyConfig.from_config({
        "order_loss": {"enabled": True, "transform": "linear"},
        "anti_adjacency_nd": "hard",
        "anti_adjacency_aggregation": "row_max_rest",
    })


def test_values_and_gradients():
    x = torch.tensor([[1., 1., 1., 9.]], requires_grad=True)
    loss = row_max_rest_mean(x, torch.ones_like(x))
    assert loss.item() == 5.0
    loss.backward()
    torch.testing.assert_close(x.grad, torch.tensor([[1/6, 1/6, 1/6, 0.5]]))


def test_empty_singleton_and_ties():
    x = torch.tensor([[100., 100.], [3., 100.], [4., 4.]], requires_grad=True)
    mask = torch.tensor([[False, False], [True, False], [True, True]])
    loss = row_max_rest_mean(x, mask)
    assert loss.item() == 3.5
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0].sum() == 0
    assert row_max_rest_mean(x, torch.zeros_like(mask)).item() == 0


@pytest.mark.parametrize("field,value", [("test", "joint"), ("nd", "soft"),
    ("terms", "both"), ("support", "graph")])
def test_reject_incompatible(field, value):
    with pytest.raises(ValueError, match="row_max_rest"):
        replace(config(), **{field: value}).validate()


def test_weight_path_reaches_values_not_support():
    # The support is detached inside row_max_rest_mean: a live order mask
    # only adds the gradient on the values (weight path).
    M = torch.triu(torch.ones(3, 3), diagonal=1).requires_grad_(True)
    values = torch.tensor([[0., 1., 2.], [0., 0., 3.], [0., 0., 0.]]).T
    loss = row_max_rest_mean(values * M.T, M.detach().T > 0.5)
    loss.backward()
    assert M.grad.abs().sum() > 0


def test_exact_and_aggregated_paths_match():
    cfg = config()
    H = torch.tensor([[0., 80., 90., 70.], [2., 0., 80., 90.],
                      [1., 5., 0., 80.], [1., 1., 9., 0.]], requires_grad=True)
    M = torch.triu(torch.ones(4, 4), diagonal=1)
    target = torch.zeros(8, 4)
    expected = torch.tensor((2. + 3. + 5.) / 3)
    aggregate = pairwise_objective(H, torch.ones_like(H), M, cfg)[0]
    with patch("causaliT.training.structural_losses.independence.hsic_cross_per_pair",
               return_value=(None, H)):
        exact, _, paths = anti_adjacency_loss(target, target, M, torch.ones_like(M),
                                             cfg, KernelOpts(), surgery=True)
    torch.testing.assert_close(exact, expected)
    torch.testing.assert_close(aggregate, expected)
    torch.testing.assert_close(paths["c_residual"], expected)
    torch.testing.assert_close(torch.autograd.grad(exact, H, retain_graph=True)[0],
                               torch.autograd.grad(aggregate, H)[0])
    default = replace(cfg, aggregation="pair_mean")
    torch.testing.assert_close(pairwise_objective(H, torch.ones_like(H), M, default)[0],
                               torch.tensor(19. / 6))