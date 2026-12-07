"""FULL_TRAIN v3 features: G_S offset anneal, guided p_random anneal and
minibatch aggregation combined with order-path surgery."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from causaliT.core.modules.order_factorized_attention import OrderFactorizedSelfAttention
from causaliT.training.adaptive_trainer import PhaseController
from causaliT.training.adaptive_utils.stage_policy import parse_stage_policy

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---------------------------------------------------------------- G_S offset
def _gated(logit=0.5):
    torch.manual_seed(0)
    return OrderFactorizedSelfAttention(num_nodes=5, struct_gate_opt="gated",
                                        struct_att_selector_init_logit=logit)


def test_struct_gate_offset_zero_is_identity_and_shifts_logits():
    oa = _gated()
    base = oa.edge_prob().detach().clone()
    oa.set_struct_gate_offset(0.0)
    torch.testing.assert_close(oa.edge_prob(), base)
    oa.set_struct_gate_offset(-4.5)
    off = 1 - torch.eye(5)
    expected = torch.sigmoid(oa._struct_logits() - oa._l0_offset + 4.5) * off
    torch.testing.assert_close(oa.edge_prob(), expected)
    assert float(oa.edge_prob()[0, 1]) == pytest.approx(torch.sigmoid(torch.tensor(5.0)).item())
    with pytest.raises(ValueError):
        oa.set_struct_gate_offset(float("nan"))


def _controller(**ad):
    c = PhaseController.__new__(PhaseController)
    c.struct_gate_offset_init = ad.get("init")
    c.struct_gate_offset_final = ad.get("final", 0.0)
    c.struct_gate_offset_anneal_epochs = ad.get("epochs", 0)
    c.struct_gate_offset_on_alternate = ad.get("start", 0) == "on_alternate"
    c._struct_gate_offset_start = None if c.struct_gate_offset_on_alternate else ad.get("start", 0)
    return c


def test_struct_gate_offset_schedule_on_alternate():
    c = _controller(init=-4.5, final=0.0, epochs=100, start="on_alternate")
    assert c._struct_gate_offset_at(500) == -4.5          # not latched: held
    c._latch_struct_gate_offset_start(200)
    c._latch_struct_gate_offset_start(400)               # latched once
    assert c._struct_gate_offset_start == 200
    assert c._struct_gate_offset_at(200) == -4.5
    assert c._struct_gate_offset_at(250) == pytest.approx(-2.25)
    assert c._struct_gate_offset_at(300) == 0.0
    assert c._struct_gate_offset_at(3000) == 0.0
    assert _controller()._struct_gate_offset_at(10) is None   # schedule off


def test_struct_gate_offset_applied_to_module():
    c = _controller(init=-4.5, final=0.0, epochs=10, start=0)
    oa = _gated()
    module = SimpleNamespace(model=SimpleNamespace(order_attention=lambda: oa),
                             log=lambda *a, **k: None)
    c._update_struct_gate_offset(5, module)
    assert oa.struct_gate_offset == pytest.approx(-2.25)


# ---------------------------------------------------------- guided p_random
def test_p_random_anneal_parse_and_schedule():
    opts = {"mode": "guided", "p_random": 0.5, "p_random_final": 0.1,
            "p_random_anneal_epochs": 100}
    p = parse_stage_policy({"reconstruct": {"order_sampling": opts}})
    o = p["phases"]["reconstruct"]["order_options"]
    assert o == opts
    at = PhaseController._p_random_at
    assert at(o, 50, None) == 0.5                           # not latched
    assert at(o, 10, 10) == 0.5
    assert at(o, 60, 10) == pytest.approx(0.3)
    assert at(o, 1000, 10) == pytest.approx(0.1)
    assert at({"mode": "guided", "p_random": 0.4}, 1000, 0) == 0.4   # constant
    for bad in ({"p_random_final": 1.5}, {"p_random_anneal_epochs": -1}):
        with pytest.raises(ValueError):
            parse_stage_policy({"reconstruct": {"order_sampling": {"mode": "guided", **bad}}})
    with pytest.raises(ValueError):
        parse_stage_policy({"reconstruct": {"order_sampling": {
            "mode": "random", "p_random_final": 0.1}}})


def test_p_random_latched_at_first_guided_entry():
    oa = OrderFactorizedSelfAttention(num_nodes=5)
    model = SimpleNamespace(order_attention=lambda: oa, set_stage_policy=oa.set_stage_policy)
    module = SimpleNamespace(model=model, log=lambda *a, **kw: None, current_epoch=40)
    ctrl = SimpleNamespace(_p_random_start=None, _stage_policy=parse_stage_policy({
        "recon": {"order_sampling": "random"},
        "reconstruct": {"order_sampling": {"mode": "guided", "p_random": 0.5,
                                           "p_random_final": 0.1,
                                           "p_random_anneal_epochs": 20}},
    }))
    PhaseController._apply_recon_forward_cfg(ctrl, module, "warmup")
    assert ctrl._p_random_start is None                     # random: no latch
    PhaseController._apply_recon_forward_cfg(ctrl, module, "reconstruct")
    assert ctrl._p_random_start == 40 and oa.recon_p_random == 0.5
    module.current_epoch = 50
    PhaseController._apply_recon_forward_cfg(ctrl, module, "reconstruct")
    assert ctrl._p_random_start == 40
    assert oa.recon_p_random == pytest.approx(0.3)


# ------------------------------------------- aggregation + order-path surgery
def _agg_surgery_forecaster():
    from test_order_factorized_modes import _dual_forecaster
    m, batch = _dual_forecaster(
        anti_adjacency_nd="hard", anti_adjacency_null="per_pair",
        anti_adjacency_aggregation="row_max_rest", hsic_cross_fit=True,
        aggregate_minibatches=True, separate_structure_forward=True,
        gradient_flow={"path_combine": "protect_weight"})
    m._xfit_loader = [batch]
    m.config.setdefault("adaptive_training", {}).setdefault(
        "structure", {})["order_sampling"] = "hard_st"
    return m, batch


def _structure_state(m):
    for p in m._reconstruction_params:
        p.requires_grad_(False)
    for p in m._structural_params:
        p.requires_grad_(True)
    m.model.set_stage_policy("structure", order_sampling="hard_st")


def test_step_paths_split_matches_step_loss():
    m, batch = _agg_surgery_forecaster()
    assert m.order_path_surgery and m._hsic_agg is not None
    m.train()
    _structure_state(m)
    m._begin_hsic_aggregation_epoch()
    assert m._hsic_agg.active
    m._step(batch=batch, stage="train")
    scores = m.model.order_attention().order_scores
    gw, = torch.autograd.grad(m._c_weight_loss, scores, retain_graph=True)
    gr, = torch.autograd.grad(m._c_residual_loss, scores, retain_graph=True)
    gp, = torch.autograd.grad(m._c_path_loss, scores, retain_graph=True)
    torch.testing.assert_close(gw + gr, gp)
    assert gw.abs().sum() > 0 and gr.abs().sum() > 0
    agg_L = float(m._hsic_agg.state["L"])
    for t in (m._c_weight_loss, m._c_residual_loss, m._c_path_loss):
        assert float(t) == pytest.approx(agg_L, rel=1e-5)
    m._end_hsic_aggregation_epoch()


@pytest.mark.parametrize("mode", ["hsic", "hsic_unrolled"])
def test_aggregation_with_surgery_structural_grads(mode):
    m, batch = _agg_surgery_forecaster()
    m.set_structural_grad(mode)
    m.train()
    _structure_state(m)
    m._begin_hsic_aggregation_epoch()
    oa = m.model.order_attention()
    m._step(batch=batch, stage="train")
    for p in m._structural_params:
        p.grad = None
    if mode == "hsic":
        # No Trainer attached: plain autograd backward.
        m.manual_backward = lambda loss, **kw: loss.backward(**kw)
        m._structural_backward(m._last_loss_components["loss_structural"])
    else:
        m._bi_level_step(batch)
    g = oa.order_scores.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    m._end_hsic_aggregation_epoch()


@pytest.mark.parametrize("detach", [True, False])
def test_aggregation_surgery_rejects_joint_test(detach):
    """Joint test + surgery stays rejected (surgery needs a live mask,
    aggregated joint needs a detached one)."""
    from test_order_factorized_modes import _dual_forecaster
    detach_map = ({"order_scores": ["order_loss.weight", "exclusion"]} if detach
                  else {"order_scores": ["exclusion"]})
    with pytest.raises(ValueError):
        _dual_forecaster(anti_adjacency_nd="hard", anti_adjacency_test="joint",
                         hsic_cross_fit=True, aggregate_minibatches=True,
                         separate_structure_forward=True,
                         gradient_flow={"detach": detach_map,
                                        "path_combine": "protect_weight"})
