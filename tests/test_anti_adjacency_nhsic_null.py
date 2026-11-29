"""anti_adjacency_null=per_pair with normalized HSIC skips the null (nu = 1)."""

import torch

from causaliT.training.structural_losses import (
    AntiAdjacencyConfig,
    KernelOpts,
    anti_adjacency_loss,
)

N, B = 4, 64

_TR = {
    "anti_adjacency_lambda": 1.0, "anti_adjacency_null": "per_pair",
    "anti_adjacency_terms": "causal", "anti_adjacency_nd": "hard",
    "anti_adjacency_mode": "causal_only", "anti_adjacency_transform": "linear",
    "anti_adjacency_aggregation": "row_max_rest", "detach_order_mask": True,
}


def _data():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, N, generator=g)
    x[:, 1] = x[:, 1] + torch.tanh(x[:, 0])
    r = x + 0.3 * torch.randn(B, N, generator=g)
    return x, r


def _run(mode):
    cfg = AntiAdjacencyConfig.from_config({**_TR, "hsic_mode": mode})
    M = torch.triu(torch.ones(N, N), diagonal=1).requires_grad_(True)
    x, r = _data()
    r.requires_grad_(True)
    kernel = KernelOpts(sigma=1.0, adaptive=True, mode=mode, nhsic_epsilon=0.01)
    loss, stats, _ = anti_adjacency_loss(x, r, M, torch.ones(N, N), cfg, kernel)
    return loss, stats, r


def test_normalized_per_pair_validates_and_skips_null():
    loss, stats, r = _run("normalized")
    assert torch.isfinite(loss)
    assert stats["nu"] == 1.0 and stats["nu_a"] == 1.0
    loss.backward()
    assert r.grad is not None and torch.isfinite(r.grad).all()


def test_biased_per_pair_still_uses_closed_form_null():
    loss, stats, _ = _run("biased")
    assert torch.isfinite(loss)
    assert stats["nu"] != 1.0
