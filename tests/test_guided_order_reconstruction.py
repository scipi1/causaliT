"""Guided reconstruction: random orders or the learned (G_S x order) edge,
with phase-local mixture settings."""
from types import SimpleNamespace

import pytest
import torch

from causaliT.core.modules.order_factorized_attention import OrderFactorizedSelfAttention
from causaliT.training.adaptive_utils.stage_policy import parse_stage_policy
from causaliT.training.forecaster_utils.order_path_training import forward_policy


def test_nested_phase_overrides():
    p = parse_stage_policy({
        "recon": {"order_sampling": {"mode": "guided", "p_random": 0.7}},
        "warmup": {"order_sampling": {"mode": "random"}},
        "joint": {"order_sampling": {"p_random": 0.6}},
        "reconstruct": {"order_sampling": {"p_random": 0.4}},
        "final_reconstruct": {"order_sampling": {"p_random": 0.0}},
    })
    assert p["phases"]["warmup"]["order_options"] == {"mode": "random"}
    for phase, prob in [("joint", 0.6), ("reconstruct", 0.4), ("final_reconstruct", 0.0)]:
        assert p["phases"][phase]["order_options"] == {"mode": "guided", "p_random": prob}
    p = parse_stage_policy({"reconstruct": {"order_sampling": {"mode": "guided", "p_random": 0.2}}})
    assert p["phases"]["final_reconstruct"]["order_options"]["p_random"] == 0.2


@pytest.mark.parametrize("opts", [
    {"mode": "guided", "p_random": -0.1},
    {"mode": "guided", "p_random": float("nan")},
    {"mode": "random", "p_random": 0.5},
    {"mode": "guided", "anneal_epochs": 10},
])
def test_invalid_sampling(opts):
    with pytest.raises(ValueError):
        parse_stage_policy({"joint": {"order_sampling": opts}})


@pytest.mark.parametrize("p_random", [0.0, 1.0])
def test_guided_mask_gradients_and_step_reuse(p_random):
    m = OrderFactorizedSelfAttention(num_nodes=5, batch_key_dropout=0.99,
                                     struct_gate_opt="gated")
    m.train()
    m.set_stage_policy("recon", gate_sampling="soft", order_sampling="guided")
    m.recon_p_random = p_random
    m.resample(torch.Generator().manual_seed(8))
    q = torch.randn(2, 5, 4, requires_grad=True)
    v = torch.randn(2, 5, 3, requires_grad=True)
    out, _, _ = m(q, q, v)
    a = m.last_applied_A.clone()
    mask = m.last_random_reconstruction_mask if p_random else m._last_M_hard
    assert torch.equal(mask + mask.T, 1 - torch.eye(5))
    assert torch.equal(mask.sum(0).sort().values, torch.arange(5).float())
    assert m.last_bkd_keep is None
    assert m.last_recon_random == bool(p_random)
    out.square().sum().backward()
    assert m.order_scores.grad is None
    assert m.struct_gate_logits.grad is None
    assert q.grad is not None and q.grad.abs().sum() > 0
    assert v.grad is not None and v.grad.abs().sum() > 0
    m(q, q, v)
    torch.testing.assert_close(m.last_applied_A, a)


def _guided(struct_gate_opt, combine="hard", train=True):
    """Guided recon module with G_R off (A = E^T) and mixed G_S logits."""
    torch.manual_seed(0)
    m = OrderFactorizedSelfAttention(num_nodes=6, recon_gate_opt="none",
                                     struct_gate_opt=struct_gate_opt,
                                     struct_combine=combine)
    if struct_gate_opt == "gated":
        with torch.no_grad():
            m.struct_gate_logits.copy_(3.0 * torch.randn_like(m.struct_gate_logits))
    m.train(train)
    m.set_stage_policy("recon", order_sampling="guided")
    m.recon_p_random = 0.0
    m.resample(torch.Generator().manual_seed(3))
    return m


@pytest.mark.parametrize("combine", ["hard", "soft"])
def test_guided_uses_gs_edge_when_gs_on(combine):
    m = _guided("gated", combine)
    q = torch.randn(2, 6, 4)
    out, _, _ = m(q, q, torch.randn(2, 6, 3, requires_grad=True))
    A, edge = m.last_applied_A[0], m.score_tensor_for_sparsity
    # Regression set = the step's G_S x order edge (child <- parent) ...
    torch.testing.assert_close(A, edge)
    # ... a strict subset of the order's predecessors (G_S actually prunes).
    assert A.sum() < m._last_M_hard.sum()
    if combine == "hard":
        assert torch.all(A <= m._last_M_hard.T)
    out.square().sum().backward()
    assert m.order_scores.grad is None and m.struct_gate_logits.grad is None


def test_guided_uses_thresholded_edge_in_eval():
    m = _guided("gated", train=False)
    q = torch.randn(2, 6, 4)
    m(q, q, torch.randn(2, 6, 3))
    expected = m._eval_edge(m.edge_prob(), m.deterministic_order_mask()).T
    torch.testing.assert_close(m.last_applied_A[0], expected)


@pytest.mark.parametrize("combine", ["hard", "soft"])
def test_guided_full_order_when_gs_off(combine):
    m = _guided("none", combine)
    q = torch.randn(2, 6, 4)
    m(q, q, torch.randn(2, 6, 3))
    torch.testing.assert_close(m.last_applied_A[0], m._last_M_hard.T)


def test_eval_and_wrapper_restore():
    m = OrderFactorizedSelfAttention(num_nodes=5, recon_gate_opt="none").eval()
    m.recon_p_random = 1.0
    model = SimpleNamespace(order_attention=lambda: m, modules=lambda: [m],
                            training=False, reconstruction_order_sampling="guided")
    old = m.policy_state()
    q, v = torch.randn(2, 5, 4), torch.randn(2, 5, 3)
    with forward_policy(model, structural=False):
        m(q, q, v)
        assert not m.last_recon_random
        torch.testing.assert_close(m.last_applied_A[0], m.deterministic_order_mask().T)
    assert m.policy_state() == old


def test_joint_controller_routes_reconstruction_independently():
    from causaliT.training.adaptive_trainer import PhaseController
    oa = OrderFactorizedSelfAttention(num_nodes=5)
    model = SimpleNamespace(order_attention=lambda: oa, set_stage_policy=oa.set_stage_policy)
    module = SimpleNamespace(model=model, log=lambda *a, **kw: None)
    controller = SimpleNamespace(_stage_policy=parse_stage_policy({
        "recon": {"order_sampling": "random"},
        "joint": {"order_sampling": {"mode": "guided", "p_random": 0.25}},
        "structure": {"order_sampling": "hard_st"},
    }))
    PhaseController._apply_recon_forward_cfg(controller, module, "joint")
    assert oa.stage == "structure" and oa.order_sampling == "hard_st"
    assert model.reconstruction_order_sampling == "guided"
    assert oa.recon_p_random == 0.25
    assert model.prediction_policy == "recon"


@pytest.mark.parametrize("phase,expected", [
    ("warmup", "recon"), ("joint", "recon"), ("reconstruct", "recon"),
    ("structure", "structure"), ("final_reconstruct", "recon")])
def test_prediction_policy_per_phase(phase, expected):
    """Metrics forward of every phase; structure no longer falls back to the
    global (order-free) recon block for its reconstruction sampling."""
    from causaliT.training.adaptive_trainer import PhaseController
    oa = OrderFactorizedSelfAttention(num_nodes=5)
    model = SimpleNamespace(order_attention=lambda: oa, set_stage_policy=oa.set_stage_policy)
    module = SimpleNamespace(model=model, log=lambda *a, **kw: None)
    controller = SimpleNamespace(_stage_policy=parse_stage_policy({
        "recon": {"order_sampling": "none"},
        "reconstruct": {"order_sampling": {"mode": "guided", "p_random": 0.5}},
        "structure": {"order_sampling": "hard_st"},
    }))
    PhaseController._apply_recon_forward_cfg(controller, module, phase)
    assert model.prediction_policy == expected
    if phase == "structure":
        assert model.reconstruction_order_sampling == "guided"


def test_prediction_forward_follows_policy():
    from causaliT.training.forecaster_utils.order_path_training import prediction_forward
    oa = OrderFactorizedSelfAttention(num_nodes=5).eval()
    model = SimpleNamespace(order_attention=lambda: oa, modules=lambda: [oa], training=False,
                            reconstruction_order_sampling="guided",
                            structure_order_sampling="hard_st", prediction_policy="recon")
    with prediction_forward(model):
        assert oa.stage == "recon" and oa.order_sampling == "guided"
    model.prediction_policy = "structure"
    with prediction_forward(model):
        # Eval hard_st forward uses the noiseless hard edge.
        assert oa.stage == "structure" and oa.order_sampling == "hard"
    model.prediction_policy = "bogus"
    with pytest.raises(ValueError):
        with prediction_forward(model):
            pass