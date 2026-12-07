"""training.gradient_flow: schema, single cut point, reachability, fixed
groups and the runtime dead-gradient check.

Run with:  pytest tests/test_gradient_flow.py -v
"""
import sys
from pathlib import Path

import pytest
import torch

from causaliT.core.modules.order_factorized_attention import OrderFactorizedSelfAttention
from causaliT.training.core import gradient_flow as gflow

sys.path.insert(0, str(Path(__file__).resolve().parent))

N, B, E = 5, 4, 8


# ----------------------------------------------------------------- schema
def test_default_detaches_exclusion_only():
    cfg = gflow.resolve_training({})
    assert cfg.fixed == frozenset() and cfg.path_combine == "off"
    assert cfg.model_cuts() == {("order_scores", "exclusion"), ("struct_gate", "exclusion")}


def test_explicit_empty_detach_attaches_everything():
    cfg = gflow.resolve_training({"gradient_flow": {"detach": {}}})
    assert cfg.model_cuts() == frozenset()


@pytest.mark.parametrize("raw", [False, None, "off"])
def test_yaml_off_is_off(raw):
    cfg = gflow.resolve_training({"gradient_flow": {"path_combine": raw}})
    assert cfg.path_combine == "off"


def test_all_expands_to_every_consumer():
    cfg = gflow.resolve_training({"gradient_flow": {"detach": {"struct_gate": "all"}}})
    assert cfg.excluded_from_phase("struct_gate")
    assert cfg.model_cuts() == {("struct_gate", c) for c in gflow.CUTTABLE["struct_gate"]}


def test_phase_block_replaces_not_merges():
    base = gflow.resolve_training({"gradient_flow": {
        "fixed": ["key_projection"],
        "detach": {"order_scores": ["order_loss.weight", "exclusion"]},
        "path_combine": "off"}})
    ph = gflow.resolve_phase(base, "structure", {"gradient_flow": {
        "detach": {"struct_gate": ["exclusion"]}, "path_combine": "and"}})
    assert ph.detach == {"struct_gate": frozenset({"exclusion"})}   # order_scores gone
    assert ph.path_combine == "and" and ph.fixed == base.fixed      # fixed is global
    keep = gflow.resolve_phase(base, "structure", {"gradient_flow": {"path_combine": "and"}})
    assert keep.detach == base.detach                               # missing key -> base
    assert gflow.resolve_phase(base, "structure", {}) is base


@pytest.mark.parametrize("block,match", [
    ({"detach": {"bogus": ["l0"]}}, "unknown group"),
    ({"detach": {"order_scores": ["bogus"]}}, "unknown computation"),
    ({"detach": {"order_scores": ["l0"]}}, "does not consume"),
    ({"detach": {"query_embed": ["exclusion"]}}, "only accepts 'all'"),
    ({"detach": {"struct_gate": ["all", "l0"]}}, "cannot be combined"),
    ({"fixed": ["nope"]}, "unknown group"),
    ({"path_combine": "or"}, "path_combine"),
    ({"freeze": []}, "unknown keys"),
    ({"fixed": ["struct_gate"], "detach": {"struct_gate": ["l0"]}}, "both fixed and detached"),
])
def test_training_block_errors(block, match):
    with pytest.raises(ValueError, match=match):
        gflow.resolve_training({"gradient_flow": block})


def test_fixed_drops_default_detach_entry():
    cfg = gflow.resolve_training({"gradient_flow": {"fixed": ["struct_gate"]}})
    assert "struct_gate" not in cfg.detach


@pytest.mark.parametrize("phase,block,match", [
    ("structure", {"fixed": ["struct_gate"]}, "fixed is global"),
    ("reconstruct", {"detach": {}}, "only"),
    ("joint", {"weight_path": True}, "unknown keys"),
])
def test_phase_block_errors(phase, block, match):
    with pytest.raises(ValueError, match=match):
        gflow.resolve_phase(gflow.resolve_training({}), phase, {"gradient_flow": block})


@pytest.mark.parametrize("config,match", [
    ({"training": {"anti_adjacency_detach_c_residuals": True}}, "structural_forward"),
    ({"training": {"detach_order_mask": True}}, "order_loss.weight"),
    ({"training": {"order_path_surgery": "and"}}, "path_combine"),
    ({"training": {"freeze_structural_params": False}}, "fixed: \\[structural\\]"),
    ({"training": {"freeze_reconstruction_params": False}}, "fixed: \\[reconstruction\\]"),
    ({"experiment": {"order_detach_exclusion": True}}, "gradient_flow.detach"),
    ({"model": {"kwargs": {"order_detach_exclusion": True}}}, "gradient_flow.detach"),
    ({"model": {"kwargs": {"freeze_query_projection": True}}}, "query_projection"),
    ({"model": {"kwargs": {"freeze_key_projection": True}}}, "key_projection"),
    ({"adaptive_training": {"joint": {"train_struct_gate": False}}}, "struct_gate: all"),
    ({"adaptive_training": {"structure": {"weight_path": True}}}, "order_loss.weight"),
    ({"adaptive_training": {"structure": {"path_surgery": "and"}}}, "path_combine"),
])
def test_legacy_keys_rejected_with_replacement(config, match):
    with pytest.raises(ValueError, match=match):
        gflow.reject_legacy_keys(config)


# ------------------------------------------------------- module cut point
def _block():
    torch.manual_seed(0)
    return OrderFactorizedSelfAttention(num_nodes=N, struct_gate_opt="gated",
                                        struct_att_selector_init_logit=0.0,
                                        order_r_init="random")


def _forward(m):
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(B, N, E, generator=g) for _ in range(3))
    m.train()
    m.resample(torch.Generator().manual_seed(2))
    m.set_stage_policy("structure", order_sampling="hard_st")
    return m(q, k, v)


def _grads(m, value):
    m.zero_grad()
    value.backward(retain_graph=True)

    def g(p):
        return torch.zeros_like(p) if p.grad is None else p.grad.clone()
    return g(m.order_scores), g(m.struct_gate_logits)


@pytest.mark.parametrize("group", ["order_scores", "struct_gate"])
def test_structural_forward_cut(group):
    m = _block()
    out, _, _ = _forward(m)
    live = _grads(m, out.square().sum())
    m.set_detach_plan({(group, "structural_forward")})
    out, _, _ = _forward(m)
    cut = _grads(m, out.square().sum())
    i = 0 if group == "order_scores" else 1
    assert live[i].abs().sum() > 0 and cut[i].abs().sum() == 0
    torch.testing.assert_close(live[1 - i], cut[1 - i])     # other group untouched


def test_order_loss_weight_cut_only_hits_last_M():
    m = _block()
    out, _, _ = _forward(m)
    assert m._last_M.requires_grad
    m.set_detach_plan({("order_scores", "order_loss.weight")})
    out2, _, _ = _forward(m)
    assert not m._last_M.requires_grad
    torch.testing.assert_close(out, out2)                     # values unchanged
    assert _grads(m, out2.square().sum())[0].abs().sum() > 0  # residual path live


def test_exclusion_cut():
    m = _block()
    m.set_detach_plan(set())
    _forward(m)
    assert m.exclusion_attached
    gs, gg = _grads(m, m.soft_descendant_scores().sum())
    assert gs.abs().sum() > 0 and gg.abs().sum() > 0
    m.set_detach_plan({("order_scores", "exclusion"), ("struct_gate", "exclusion")})
    _forward(m)
    assert not m.exclusion_attached
    assert not m.soft_descendant_scores().requires_grad


def test_l0_cut():
    m = _block()
    _, _, aux = _forward(m)
    assert _grads(m, aux["l0_penalty"])[1].abs().sum() > 0
    m.set_detach_plan({("struct_gate", "l0")})
    _, _, aux = _forward(m)
    assert not aux["l0_penalty"].requires_grad


def test_cut_never_changes_forward_values():
    m = _block()
    ref = _forward(m)[0].detach()
    m.set_detach_plan({(g, c) for g in ("order_scores", "struct_gate")
                       for c in gflow.CUTTABLE[g]})
    torch.testing.assert_close(_forward(m)[0].detach(), ref)


# ---------------------------------- one cut point covers every loss path
def _forecaster(aggregate, flow):
    from test_order_factorized_modes import _dual_forecaster
    m, batch = _dual_forecaster(
        model_kwargs={"struct_gate_opt": "gated"},
        anti_adjacency_nd="hard", anti_adjacency_null="per_pair",
        aggregate_minibatches=aggregate, gradient_flow=flow)
    m._xfit_loader = [batch]
    for p in m._reconstruction_params:
        p.requires_grad_(False)
    for p in m._structural_params:
        p.requires_grad_(True)
    m.model.set_stage_policy("structure", order_sampling="hard_st")
    m.train()
    return m, batch


@pytest.mark.parametrize("aggregate", [False, True])
@pytest.mark.parametrize("mode", ["hsic", "hsic_unrolled"])
def test_structural_forward_cut_reaches_every_loss_path(aggregate, mode):
    """The v4 failure mode: a cut that one loss path skipped.  The
    residual-path cut of struct_gate must hold for the standard, the
    minibatch-aggregated and the unrolled gradient alike."""
    gates = {}
    for cut in (False, True):
        flow = {"detach": {"struct_gate": ["structural_forward", "exclusion"]}
                if cut else {"struct_gate": ["exclusion"]}}
        m, batch = _forecaster(aggregate, flow)
        m.set_structural_grad(mode)
        if aggregate:
            m._begin_hsic_aggregation_epoch()
        m.model.resample()
        m._step(batch=batch, stage="train")
        for p in m._structural_params:
            p.grad = None
        if mode == "hsic":
            m.manual_backward = lambda loss, **kw: loss.backward(**kw)
            m._structural_backward(m._last_loss_components["loss_structural"])
        else:
            m._bi_level_step(batch)
        g = m.model.order_attention().struct_gate_logits.grad
        gates[cut] = torch.zeros(1) if g is None else g
        if aggregate:
            m._end_hsic_aggregation_epoch()
    assert gates[False].abs().sum() > 0
    assert gates[True].abs().sum() == 0



# --------------------------------------------------------- forecaster rules
def test_path_combine_needs_both_order_paths():
    with pytest.raises(ValueError, match="path_combine: and"):
        _forecaster(False, {"detach": {"order_scores": ["order_loss.weight", "exclusion"]},
                            "path_combine": "and"})


def test_forecaster_installs_plan_on_order_block():
    m, _ = _forecaster(False, {"detach": {"order_scores": ["order_loss.weight"]},
                               "path_combine": "off"})
    assert m.model.order_attention().detach_plan == {("order_scores", "order_loss.weight")}
    assert m.order_path_rule == "off" and not m.order_path_surgery


def test_fixed_groups_leave_routing_and_requires_grad():
    m, _ = _forecaster(False, {"fixed": ["struct_gate"]})
    gate = m.model.order_attention().struct_gate_logits
    assert not gate.requires_grad
    assert all(p is not gate for p in m._structural_params)
    m.apply_fixed()
    assert not gate.requires_grad


# -------------------------------------------------------- reachability
def test_reachability_names_every_dead_source():
    cfg = gflow.resolve_training({"gradient_flow": {"detach": {
        "order_scores": ["structural_forward", "exclusion"],
        "struct_gate": ["structural_forward", "exclusion"]}}})
    ctx = gflow.LossContext(order_loss_on=True, l0_active=False)
    with pytest.raises(ValueError) as err:
        gflow.check_reachability(cfg, ctx, "structure", ["order_scores", "struct_gate"])
    msg = str(err.value)
    assert "'struct_gate'" in msg and "inactive (lambda_l0 = 0)" in msg
    assert "order_loss.pair_weights" in msg


def test_reachability_passes_with_one_live_source():
    cfg = gflow.resolve_training({"gradient_flow": {"detach": {
        "struct_gate": ["structural_forward", "exclusion"]}}})
    gflow.check_reachability(cfg, gflow.LossContext(l0_active=True), "structure",
                             ["struct_gate"])
    excluded = gflow.resolve_training({"gradient_flow": {"detach": {"struct_gate": "all"}}})
    # A group left out of the phase is not trainable: nothing to check.
    gflow.check_reachability(excluded, gflow.LossContext(), "joint", [])


# ------------------------------------------------------ runtime check
def test_dead_gradient_monitor_uses_read_entries_only():
    gate = torch.nn.Parameter(torch.zeros(4, 4))
    gate.grad = torch.zeros(4, 4)
    gate.grad[2, 0] = 1.0                       # lower triangle: never read
    mon = gflow.DeadGradientMonitor()
    named = [("struct_gate", "attention.inner_attention.struct_gate_logits", gate)]
    for _ in range(gflow.DeadGradientMonitor.K - 1):
        mon.observe(named, "structure")
    with pytest.raises(RuntimeError, match="exactly 0"):
        mon.observe(named, "structure")


def test_dead_gradient_monitor_resets_on_any_signal():
    gate = torch.nn.Parameter(torch.zeros(4, 4))
    mon = gflow.DeadGradientMonitor()
    named = [("struct_gate", "x.struct_gate_logits", gate)]
    for step in range(3 * gflow.DeadGradientMonitor.K):
        gate.grad = torch.zeros(4, 4)
        if step % 2:
            gate.grad[0, 1] = 1e-12             # tiny but non-zero: never triggers
        mon.observe(named, "structure")


def test_structural_dynamics_snr_ignores_unread_entries():
    from causaliT.training.forecaster_utils.structural_dynamics import StructuralDynamics
    torch.manual_seed(0)
    gate = torch.nn.Parameter(torch.zeros(6, 6))
    tracker = StructuralDynamics(warmup=2)
    for _ in range(5):
        g = torch.zeros(6, 6)
        g.triu_(1).add_(torch.triu(1.0 + 0.1 * torch.randn(6, 6), 1))
        gate.grad = g
        metrics = tracker.gradients([("inner_attention.struct_gate_logits", gate)])
    assert float(metrics["inner_attention.struct_gate_logits/grad_snr_median"]) > 1.0

