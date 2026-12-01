"""Tests for the stage policy and the edge (G_S x order) of
OrderFactorizedSelfAttention."""

import pytest
import torch

from causaliT.core.modules.order_factorized_attention import OrderFactorizedSelfAttention
from causaliT.training.adaptive_utils.stage_policy import parse_stage_policy, resolve_gate_opts

N, E, B = 4, 4, 3


def _qk(seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, N, E, generator=g).expand(B, N, E).clone().requires_grad_(True)
    k = torch.randn(1, N, E, generator=g).expand(B, N, E).clone()
    v = torch.randn(B, N, 2, generator=g)
    return q, k, v


def _mod(**kw):
    torch.manual_seed(0)
    return OrderFactorizedSelfAttention(num_nodes=N, order_r_init="random", **kw)


# ---------------------------------------------------------------------------
# Edge = G_S x order (or M without G_S); G_R is mixing only
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("recon_opt", ["gated", "none"])
def test_edge_is_order_only_without_g_s(recon_opt):
    """Without G_S the edge is the full DAG of the order: the posterior is M
    and independent of q/k; L0 is zero."""
    q, k, v = _qk()
    m = _mod(recon_gate_opt=recon_opt)
    m.train()
    m.set_stage_policy("structure", order_sampling="soft")
    m.resample(torch.Generator().manual_seed(3))
    _, post, aux = m(q, k, v)
    assert torch.allclose(post[0], m._last_M.transpose(0, 1), atol=1e-6)
    assert torch.equal(m._last_pi, 1.0 - torch.eye(N))
    assert float(aux["l0_penalty"]) == 0.0
    # Edge independent of the reconstruction descriptors.
    q2, _, _ = _qk(seed=9)
    m.resample(torch.Generator().manual_seed(3))
    _, post2, _ = m(q2, k, v)
    assert torch.allclose(post[0], post2[0], atol=1e-6)
    # No q/k gradient through the posterior.
    post.sum().backward()
    assert q.grad is None or q.grad.abs().sum() == 0


@pytest.mark.parametrize("recon_opt", ["gated", "none"])
def test_edge_is_pi_s_times_order_with_g_s(recon_opt):
    q, k, v = _qk()
    m = _mod(recon_gate_opt=recon_opt, struct_gate_opt="gated")
    m.train()
    m.set_stage_policy("structure", order_sampling="soft")
    m.resample(torch.Generator().manual_seed(4))
    _, post, aux = m(q, k, v)
    pi_S = m.edge_prob()
    assert torch.allclose(post[0], (pi_S * m._last_M).transpose(0, 1), atol=1e-6)
    assert torch.allclose(m._last_pi, pi_S)
    exp_l0 = torch.triu(pi_S, diagonal=1).sum()
    assert torch.isclose(aux["l0_penalty"], exp_l0)


# ---------------------------------------------------------------------------
# Stage-policy parsing / validation
# ---------------------------------------------------------------------------
def test_parse_defaults_and_overrides():
    pol = parse_stage_policy({})
    assert pol["recon"]["gate_opt"] == "gated" and pol["structure"]["gate_opt"] == "none"
    assert pol["phases"]["warmup"]["order_sampling"] == "none"
    pol = parse_stage_policy({
        "recon": {"gate_opt": "none", "order_sampling": "soft"},
        "warmup": {"order_sampling": "none"},
        "structure": {"gate_opt": "gated", "order_sampling": "hard_st", "max_epochs": 3}})
    assert pol["phases"]["warmup"]["order_sampling"] == "none"
    assert pol["phases"]["reconstruct"]["order_sampling"] == "soft"
    assert pol["phases"]["final_reconstruct"]["order_sampling"] == "soft"
    assert pol["structure"]["order_sampling"] == "hard_st"
    assert resolve_gate_opts({"adaptive_training": {"recon": {"gate_opt": "none"}}}) == \
        {"recon_gate_opt": "none", "struct_gate_opt": "none", "struct_combine": "hard"}


@pytest.mark.parametrize("ad", [
    {"recon": {"gate_opt": "bogus"}},
    {"recon": {"gate_opt": "softmax"}},              # removed
    {"structure": {"gate_sampling": "hard"}},        # removed: structure.combine
    {"structure": {"gate_opt": "softmax"}},
    {"recon": {"order_sampling": "hard_st"}},
    {"structure": {"order_sampling": "oriented"}},
    {"recon": {"unknown": 1}},
    {"reconstruct": {"gate_opt": "gated"}},
    {"recon_gates": "hard"},
    {"structure": {"struct_gates": "hard"}},
    {"recon": {"oriented": {"p_anticausal": 2.0}}},
])
def test_parse_rejects(ad):
    with pytest.raises(ValueError):
        parse_stage_policy(ad)


def test_set_stage_policy_validation():
    m = _mod()
    with pytest.raises(ValueError):
        m.set_stage_policy("bogus")
    with pytest.raises(ValueError):
        m.set_stage_policy("recon", order_sampling="hard_st")
    with pytest.raises(ValueError):
        m.set_stage_policy("structure", gate_sampling="relaxed")


def test_stage_switch_does_not_inherit_incompatible_order():
    m = _mod()
    m.set_stage_policy("recon", order_sampling="oriented")
    m.set_stage_policy("structure")
    assert m.order_sampling == "soft"
    with pytest.raises(ValueError):
        m.set_stage_policy("recon", order_sampling="hard_st")
    assert (m.stage, m.order_sampling) == ("structure", "soft")

