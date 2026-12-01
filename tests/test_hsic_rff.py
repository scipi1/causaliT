"""Global (aggregated) RFF-HSIC and its minibatch surrogate gradient."""

import pytest
import torch

from causaliT.training.forecaster_utils.minibatch_aggregation import (
    EpochHSICAggregator,
)
from causaliT.training.structural_losses import AntiAdjacencyConfig
from causaliT.utils.hsic_rff import (
    MultiscaleRFF, cross_covariance, hsic_and_null, surrogate,
)
from causaliT.utils.hsic_utils import hsic

N, n = 4, 400


@pytest.fixture(autouse=True)
def _float64():
    """float64 for this module only (a module-level set_default_dtype leaked
    into every later test of the session)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _data(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, N, generator=g)
    x[:, 1] = x[:, 1] + torch.tanh(2 * x[:, 0])
    x[:, 2] = x[:, 2] + x[:, 1] ** 2
    x[:, 3] = 0.5 * x[:, 3] + torch.sin(x[:, 2])
    return x


def _M():
    return torch.triu(torch.ones(N, N), diagonal=1)      # order 0 < 1 < 2 < 3


def test_rff_hsic_approaches_exact_hsic():
    x = _data()
    sig = torch.ones(2)
    rff = MultiscaleRFF(2, dim_per_scale=4000, multipliers=(1.0,), seed=0)
    u = torch.stack([x[:, 0], x[:, 1]], 1)
    f = rff.features(u, sig)
    C, _, trx, trr = cross_covariance(f[:, :1], f[:, 1:])
    H, _ = hsic_and_null(C, trx, trr, n)
    exact = hsic(x[:, 0], x[:, 1], sigma=1.0) * (n - 1) ** 2 / n ** 2
    assert abs(float(H[0, 0]) - float(exact)) / float(exact) < 0.1


def test_chunked_statistics_equal_single_pass():
    x = _data()
    rff = MultiscaleRFF(2 * N, 8, seed=1)
    sig = torch.ones(N)
    phi, z = rff.features(x, sig), rff.features(x ** 2, sig, offset=N)
    C1 = cross_covariance(phi, z, chunk=n)[0]
    C2 = cross_covariance(phi, z, chunk=37)[0]
    assert torch.allclose(C1, C2)


def _theta_residuals(theta, x):
    # Toy "model": r = x - theta * tanh(x_prev), differentiable in theta.
    prev = torch.roll(x, 1, dims=1)
    return x - theta * torch.tanh(prev)


def _check_sum_of_surrogates_is_global_grad(test):
    x = _data()
    cfg = AntiAdjacencyConfig(lam=1.0, nd="hard", terms="causal", null="per_pair",
                              transform="log_ratio", test=test)
    agg = EpochHSICAggregator(cfg, {"rff_dim_per_scale": 8, "seed": 3})
    theta = torch.full((N,), 0.3, requires_grad=True)
    with torch.no_grad():
        r0 = _theta_residuals(theta, x)
    agg.begin(x, r0, _M())
    st = agg.state
    # Reference: autograd through the GLOBAL objective (nu frozen as in begin).
    from causaliT.training.forecaster_utils.minibatch_aggregation import (
        joint_objective, pairwise_objective)
    r = _theta_residuals(theta, x)
    phi = agg._src_feats(x, st)
    z = agg._res_feats(r, st)
    C, _, _, _ = cross_covariance(phi, z, paired=(test == "joint"))
    H = (C ** 2).sum(dim=(-2, -1))
    if test == "joint":
        L = joint_objective(H, st["nu"], st["valid"], cfg)[0]
    else:
        L = pairwise_objective(H, st["nu"], st["M"], cfg)[0]
    (g_ref,) = torch.autograd.grad(L, theta)
    assert torch.allclose(L.detach(), st["L"])
    # Sum of per-batch surrogate gradients (weights b/n) over one pass.
    g_sum = torch.zeros_like(theta)
    for idx in torch.randperm(n).split(64):
        loss = agg.step_loss(x[idx], _theta_residuals(theta, x[idx]))
        (g,) = torch.autograd.grad(loss, theta)
        g_sum += g * len(idx) / n
    assert torch.allclose(g_sum, g_ref, rtol=1e-6, atol=1e-10)


def test_surrogate_pairwise_sums_to_global_gradient():
    _check_sum_of_surrogates_is_global_grad("pairwise")


def test_surrogate_joint_sums_to_global_gradient():
    _check_sum_of_surrogates_is_global_grad("joint")


def test_step_loss_value_is_global_objective():
    x = _data()
    cfg = AntiAdjacencyConfig(lam=1.0, nd="hard", terms="causal", null="per_pair",
                              transform="linear")
    agg = EpochHSICAggregator(cfg, {"rff_dim_per_scale": 8})
    stats = agg.begin(x, x * 0.5, _M())
    loss = agg.step_loss(x[:32], x[:32] * 0.5)
    assert abs(float(loss) - stats["causal_log_term"]) < 1e-9


def test_epoch_order_fixed_while_relaxed_order_has_gradient():
    from causaliT.core.modules.order_factorized_attention import (
        OrderFactorizedSelfAttention)
    oa = OrderFactorizedSelfAttention(num_nodes=N, order_noise_scale=1.0)
    oa.train()
    oa.resample()
    P = oa.sample_epoch_order()
    oa.set_epoch_order(P)
    with torch.no_grad():
        oa.order_scores.add_(torch.randn(N) * 10.0)      # would flip the sample
    oa.resample()
    q = torch.randn(2, N, 8)
    oa.set_stage_policy("structure", gate_sampling="hard", order_sampling="hard_st")
    oa(q, q, q)
    assert torch.equal(oa._last_M_hard, oa.order_mask(P.to(oa._last_M_hard)))
    assert oa._last_M.requires_grad
    oa.set_epoch_order(None)
    assert oa._epoch_P_hard is None
