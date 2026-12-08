"""Unit tests for the OrderFactorizedSelfAttention modes (orientation, gate
mode, order path, BKD) and the variable_selection_objective /
anti_adjacency_lambda / stage-policy (gate / order sampling) options."""

import types

import pytest
import torch

from causaliT.core.modules.order_factorized_attention import OrderFactorizedSelfAttention
from causaliT.training.structural_losses import AntiAdjacencyConfig
from causaliT.training.forecasters.attention_selector_forecaster import (
    AttentionSelectorForecaster,
)


N, E, B = 3, 4, 5


# Stage-policy helpers (old order_path / gate_mode vocabulary).
_PATH = {"relaxed": ("structure", "soft"), "hard": ("recon", "hard"),
         "none": ("recon", "none")}


def _set_path(m, p):
    s, o = _PATH[p]
    return m.set_stage_policy(s, order_sampling=o)


def _set_gate(m, g, stage="recon"):
    oa = m.order_attention() if hasattr(m, "order_attention") else m
    keep, order = oa.stage, oa.order_sampling
    oa.set_stage_policy(stage, gate_sampling=g)
    oa.stage, oa.order_sampling = keep, order


def _qk(seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, N, E, generator=g).expand(B, N, E).clone().requires_grad_(True)
    k = torch.randn(1, N, E, generator=g).expand(B, N, E).clone()
    v = torch.randn(B, N, 2, generator=g)
    return q, k, v


def _mod(**kw):
    torch.manual_seed(0)
    return OrderFactorizedSelfAttention(num_nodes=N, order_r_init="random", **kw)


@pytest.mark.parametrize("mode", ["relaxed", "hard"])
def test_anticausal_is_transpose(mode):
    m = _mod()
    m.train()
    _set_path(m, mode)
    q, k, v = _qk()
    m.resample(torch.Generator().manual_seed(1))
    m(q, k, v)
    A_c = m.last_applied_A[0].clone()
    post_c = m._last_M.clone()
    m.set_orientation("anticausal")
    m(q, k, v)
    A_a = m.last_applied_A[0]
    # Same pairs, opposite orientation; stored order stays the causal one.
    assert torch.allclose(A_a, A_c.transpose(0, 1))
    assert torch.allclose(m._last_M, post_c)
    with pytest.raises(ValueError):
        m.set_orientation("sideways")


@pytest.mark.parametrize("path", ["hard", "none"])
def test_hard_gates_are_binary_with_straight_through_gradient(path):
    m = _mod()
    m.train()
    _set_path(m, path)
    _set_gate(m, "hard")
    q, k, v = _qk()
    for s in range(50):
        m.resample(torch.Generator().manual_seed(s))
        out, _, _ = m(q, k, v)
        if m.last_applied_A.abs().sum() > 0:
            break
    A = m.last_applied_A[0]
    assert torch.all((A == 0) | (A == 1))                       # exact 0/1
    out.sum().backward()
    assert q.grad is not None and q.grad.abs().sum() > 0       # ST gradient
    assert m.order_scores.grad is None or m.order_scores.grad.abs().sum() == 0


def test_soft_gates_are_relaxed():
    m = _mod()
    m.train()
    _set_path(m, "none")
    _set_gate(m, "soft")
    q, k, v = _qk()
    vals = []
    for s in range(30):
        m.resample(torch.Generator().manual_seed(s))
        m(q, k, v)
        vals.append(m.last_applied_A[0])
    vals = torch.cat([x.flatten() for x in vals])
    assert ((vals > 0) & (vals < 1)).any()
    with pytest.raises(ValueError):
        _set_gate(m, "relaxed")


def test_no_order_in_recon_is_symmetric():
    """order_path none: each node sees its selected neighbours both ways."""
    m = _mod()
    m.train()
    _set_path(m, "none")
    q, k, v = _qk()
    m.resample(torch.Generator().manual_seed(0))
    m(q, k, v)
    A = m.last_applied_A[0]
    assert torch.equal(A, A.transpose(0, 1))
    assert torch.all(torch.diagonal(A) == 0)
    # Hard graph still uses the order (DAG).
    S = m.score_tensor_for_sparsity
    assert torch.all(S * S.transpose(0, 1) == 0)


def test_bkd_drops_keys_without_gradient():
    m = _mod(batch_key_dropout=0.5, batch_key_dropout_deterministic=True)
    m.train()
    _set_path(m, "none")
    _set_gate(m, "hard")
    q, k, v = _qk()
    m.resample(torch.Generator().manual_seed(1))
    torch.manual_seed(7)
    out, _, _ = m(q, k, v)
    keep = m.last_bkd_keep
    assert keep is not None and keep.sum() < N
    dropped = keep == 0
    assert torch.all(m.last_applied_A[0][:, dropped] == 0)
    # No gradient reaches the dropped keys' values.
    v2 = v.clone().requires_grad_(True)
    m.resample(torch.Generator().manual_seed(1))
    torch.manual_seed(7)
    out, _, _ = m(q, k, v2)
    out.sum().backward()
    assert torch.all(v2.grad[:, dropped] == 0)
    # Phase switch off: no mask, clock still advances.
    step = int(m._bkd_step)
    m.set_bkd_phase_active(False)
    m(q, k, v)
    assert m.last_bkd_keep is None and int(m._bkd_step) == step + 1


def _toy_forecaster(scores):
    """Bare namespace driving _dual_logratio_hsic with a linear oracle head.

    Node 0 -> node 1 (additive noise, nonlinear).  The 'model' regresses
    each node on the applied adjacency through a fitted nonparametric map:
    causal x1 | x0 is exact (residual = noise), anti-causal x0 | x1 is the
    reverse regression (residual dependent on x1).
    """
    torch.manual_seed(0)
    n = 400
    x0 = torch.randn(n)
    e = 0.3 * torch.randn(n)
    x1 = torch.tanh(2.0 * x0) + e
    X = torch.stack([x0, x1], dim=1)

    oa = OrderFactorizedSelfAttention(num_nodes=2, recon_gate_opt=("gated" if False else "none"),
                                order_noise_scale=0.0, order_tau=0.1)
    with torch.no_grad():
        oa.order_scores.copy_(torch.tensor(scores))
    oa.train()
    oa.resample(torch.Generator().manual_seed(0))

    def _knn(target, inp):
        # 1-D Nadaraya-Watson regression (bandwidth 0.2), differentiable in w.
        d = (inp[:, None] - inp[None, :]) ** 2
        K = torch.exp(-d / (2 * 0.2 ** 2))
        return (K @ target) / K.sum(1)

    model = types.SimpleNamespace()
    state = {"orient": "causal"}
    state["seen"] = []

    def _set_orient(o):
        state["orient"] = o
        state["seen"].append(o)
    model.set_order_orientation = _set_orient
    model._orient_state = state
    model.order_attention = lambda: oa

    def _lean_pred(S, Xin, overrides=None):
        q = torch.zeros(1, 2, 2)
        oa.set_orientation(state["orient"])
        oa(q, q, torch.zeros(1, 2, 1))
        A = oa.last_applied_A[0]            # [child, parent], relaxed weights
        oa.set_orientation("causal")
        p1 = A[1, 0] * _knn(x1, x0) + (1 - A[1, 0]) * x1.mean()
        p0 = A[0, 1] * _knn(x0, x1) + (1 - A[0, 1]) * x0.mean()
        return torch.stack([p0, p1], dim=1)

    f = types.SimpleNamespace(
        model=model, val_idx=0, _hsic_bw_frozen_sigmas=None,
        hsic_sigma=1.0, hsic_adaptive_bandwidth=True, hsic_mode="biased",
        nhsic_epsilon=0.01, hsic_kernel_source="rbf",
        hsic_bandwidth_multipliers=None, hsic_null_stats=None,
        anti_adjacency=AntiAdjacencyConfig(lam=1.0, eps=0.1),
        _last_anti_adjacency_stats=None)
    f._lean_pred = _lean_pred
    f._order_residuals = types.MethodType(
        AttentionSelectorForecaster._order_residuals, f)
    S = torch.zeros(n, 0, 1)
    return f, S, X.unsqueeze(-1), oa


def test_dual_logratio_prefers_true_order_and_has_order_gradient():
    vals = {}
    for tag, scores in (("true", [1.0, -1.0]), ("rev", [-1.0, 1.0])):
        f, S, X, oa = _toy_forecaster(scores)
        loss = AttentionSelectorForecaster._anti_adjacency_hsic(f, S, X)
        vals[tag] = float(loss)
        if tag == "true":
            loss.backward()
            assert oa.order_scores.grad is not None
            assert oa.order_scores.grad.abs().sum() > 0
        assert f._last_anti_adjacency_stats["A"] >= 0.0
        # Parents-only regression: no anti-causal forward is ever run.
        assert "anticausal" not in f.model._orient_state["seen"]
    assert vals["true"] < vals["rev"]


# ---------------------------------------------------------------------------
# Forecaster integration (routing, recon-trained selector, unrolled gradient)
# ---------------------------------------------------------------------------
def _dual_forecaster(model_kwargs=None, **training):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_bilevel_probe import _model, _qbatches

    cfg = _model().config
    kw = cfg["model"]["kwargs"]
    kw["homogeneous_nodes"] = True
    kw["self_attention_type"] = "OrderFactorizedSelfAttention"
    kw["free_query_embedding"] = True
    model_kwargs = dict(model_kwargs or {})
    # Selector options live in adaptive_training (stage policy).
    ad = cfg.setdefault("adaptive_training", {})
    if "struct_gate_opt" in model_kwargs:
        ad.setdefault("structure", {})["gate_opt"] = model_kwargs.pop("struct_gate_opt")
    if "recon_gate_opt" in model_kwargs:
        ad.setdefault("recon", {})["gate_opt"] = model_kwargs.pop("recon_gate_opt")
    kw.update(model_kwargs)
    cfg["training"].update(dict(
        use_gradient_routing=True, structural_grad="hsic_unrolled",
        unrolled={"inner_lr": 1e-3, "fd_epsilon": 1e-2},
        hsic_aggregation="plain",
        order_loss={"enabled": True}, hsic_adaptive_bandwidth=True,
        hsic_cross_fit=True))
    # Legacy test vocabulary: anti_adjacency_lambda=0 -> order loss off.
    if "anti_adjacency_lambda" in training:
        on = float(training.pop("anti_adjacency_lambda")) > 0.0
        cfg["training"]["order_loss"] = {"enabled": on}
    cfg["training"].update(training)
    torch.manual_seed(0)
    m = AttentionSelectorForecaster(cfg)
    m.log = lambda *a, **k: None
    batch = _qbatches(1, batch=32)[0]
    # Fold B for the separate structural forward (no datamodule here).
    m._next_cross_fit_batch = lambda: batch
    return m, batch


def test_structural_l0_does_not_enter_reconstruction_loss():
    m, batch = _dual_forecaster(
        model_kwargs={"struct_gate_opt": "gated"},
        lambda_l0=0.1, anti_adjacency_lambda=0.0)
    oa = m.model.order_attention()
    m.model.set_stage_policy("structure", gate_sampling="soft", order_sampling="soft")
    m.model.resample()
    m._step(batch=batch, stage="train")
    penalty = m._last_l0_reg
    grad = torch.autograd.grad(penalty, oa.struct_gate_logits, retain_graph=True)[0]
    assert grad.abs().sum() > 0
    m.lambda_l0 = 0.0
    # Disable cross-fit random splitting for a direct loss comparison.
    m.eval()
    m._step(batch=batch, stage="val")
    recon_zero = m._last_loss_components["loss_recon"].detach()
    m.lambda_l0 = 0.1
    m._step(batch=batch, stage="val")
    assert torch.equal(recon_zero, m._last_loss_components["loss_recon"].detach())


def test_forecaster_routing_and_steps():
    m, batch = _dual_forecaster(lambda_l0=1e-2)
    oa = m.model.order_attention()
    assert oa is not None
    sids = {id(p) for p in m._structural_params}
    rids = {id(p) for p in m._reconstruction_params}
    assert id(oa.order_scores) in sids
    q = [p for n, p in m.model.named_parameters() if "query_embed" in n]
    assert q and all(id(p) in rids and id(p) not in sids for p in q)

    m.train()
    # Reconstruct phase: no order, hard ST gates -> selector gradient.
    _set_path(m.model, "none")
    _set_gate(m.model, "hard")
    m.model.resample()
    m._step(batch=batch, stage="train")
    loss_r = m._last_loss_components["loss_recon"]
    loss_r.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in q)
    for p in m.parameters():
        p.grad = None

    # Structure phase: unrolled anti-adjacency objective -> order gradient.
    _set_path(m.model, "relaxed")
    _set_gate(m.model, "soft")
    m.model.resample()
    m._step(batch=batch, stage="train")
    assert m._last_anti_adjacency_stats is not None
    m._bi_level_step(batch)
    g = oa.order_scores.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert oa.orientation == "causal"


def test_forecaster_config_guards():
    with pytest.raises(ValueError, match="Descendant HSIC options were removed"):
        _dual_forecaster(hsic_exclude_descendants=True)
    for old, value in (("order_exclusion_tnorm", "min"),
                       ("order_exclusion_existence", "sample")):
        with pytest.raises(ValueError, match="removed with descendant exclusion"):
            _dual_forecaster(model_kwargs={old: value})
    for old in ("dual_selector_routing", "order_selection"):
        with pytest.raises(ValueError, match="gate_opt"):
            _dual_forecaster(**{old: "recon"})
    with pytest.raises(ValueError, match="gate_opt"):
        _dual_forecaster(variable_selection_objective="struct")
    _dual_forecaster(variable_selection_objective="recon")
    # Removed model kwargs fail with the replacement.
    for old in ("order_existence_mode", "toggle_on_recon_att_selector",
                "order_straight_through"):
        with pytest.raises(ValueError, match="gate_opt"):
            _dual_forecaster(model_kwargs={old: True})
    m, _ = _dual_forecaster(model_kwargs={"recon_gate_opt": "none"})
    assert not m.model.order_attention().recon_selector_on
    with pytest.raises(ValueError, match="anti_adjacency_lambda"):
        _dual_forecaster(hsic_aggregation="dual_logratio")
    with pytest.raises(ValueError, match="anti_adjacency_eps"):
        _dual_forecaster(order_logratio_eps=0.1)


@pytest.mark.parametrize("struct_sel", [False, True])
@pytest.mark.parametrize("gates", ["hard", "soft"])
@pytest.mark.parametrize("use_order", [False, True])
def test_recon_forward_combinations(struct_sel, gates, use_order):
    """Every structural-selector x recon_gates x use_order_in_recon
    combination runs a reconstruction step and a structure step; G_R gets a
    recon gradient in both gate modes (straight-through for hard)."""
    m, batch = _dual_forecaster(
        model_kwargs={"struct_gate_opt": ("gated" if struct_sel else "none")},
        anti_adjacency_lambda=0.0)
    oa = m.model.order_attention()
    q = [p for n, p in m.model.named_parameters() if "query_embed" in n]
    sids = {id(p) for p in m._structural_params}
    assert q and not any(id(p) in sids for p in q)
    m.train()
    _set_path(m.model, "hard" if use_order else "none")
    _set_gate(m.model, gates)
    m.model.resample()
    m._step(batch=batch, stage="train")
    m._last_loss_components["loss_recon"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in q)
    for p in m.parameters():
        p.grad = None
    _set_path(m.model, "relaxed")
    _set_gate(m.model, "soft")
    m.model.resample()
    m._step(batch=batch, stage="train")
    assert m._last_anti_adjacency_stats is None
    m._bi_level_step(batch)
    g = oa.order_scores.grad
    assert g is not None and torch.isfinite(g).all()
    if struct_sel:
        gs = oa.struct_gate_logits.grad
        assert gs is not None and torch.isfinite(gs).all()


# ---------------------------------------------------------------------------
# Two selectors: each forward applies exactly ONE of them
# ---------------------------------------------------------------------------
def test_struct_selector_off_matches_default_module():
    """struct_gate_opt=("gated" if False is the original module: same
    parameters else "none"), same noise stream, same outputs on every path."""
    q, k, v = _qk()
    a = _mod()
    b = _mod(struct_gate_opt=("gated" if False else "none"))
    assert b.struct_gate_logits is None
    a.train(); b.train()
    for path in ("relaxed", "hard", "none"):
        for m in (a, b):
            _set_path(m, path)
            m.resample(torch.Generator().manual_seed(3))
        oa_, _, _ = a(q, k, v)
        ob_, _, _ = b(q, k, v)
        assert torch.equal(oa_, ob_)


def test_struct_selector_is_used_only_in_structure_forwards():
    q, k, v = _qk()
    m = _mod(struct_gate_opt=("gated" if True else "none"))
    ref = _mod()                       # same seed -> same order scores
    m.train(); ref.train()
    # Reconstruction forward: identical to the module without G_S (G_R only).
    for path in ("hard", "none"):
        for x in (m, ref):
            _set_path(x, path)
            x.resample(torch.Generator().manual_seed(5))
        assert torch.equal(m(q, k, v)[0], ref(q, k, v)[0])
    # Structure forward: G_S only -> the queries (G_R) get no gradient,
    # the structural logits and the order do.
    # (Open Hard-Concrete gates are clamped at 1 for many noise draws, so
    # accumulate over a few steps.)
    _set_path(m, "relaxed")
    for s in range(20):
        m.resample(torch.Generator().manual_seed(s))
        out, post, _ = m(q, k, v)
        out.sum().backward()
    assert q.grad is None or q.grad.abs().sum() == 0
    assert m.struct_gate_logits.grad.abs().sum() > 0
    assert m.order_scores.grad.abs().sum() > 0
    # Learned graph = pi_S (symmetric existence) x order.
    pi_S = m.edge_prob()
    assert torch.allclose(m._last_pi, pi_S)
    assert torch.allclose(post[0], (pi_S * m._last_M).transpose(0, 1))


def test_struct_selector_paired_across_orientations():
    q, k, v = _qk()
    m = _mod(struct_gate_opt=("gated" if True else "none"))
    m.train()
    _set_path(m, "relaxed")
    m.resample(torch.Generator().manual_seed(2))
    m(q, k, v)
    A_c = m.last_applied_A[0].clone()
    m.set_orientation("anticausal")
    m(q, k, v)
    assert torch.allclose(m.last_applied_A[0], A_c.transpose(0, 1))


def test_struct_selector_routing():
    m, _ = _dual_forecaster(model_kwargs={"struct_gate_opt": ("gated" if True else "none")})
    oa = m.model.order_attention()
    sids = {id(p) for p in m._structural_params}
    rids = {id(p) for p in m._reconstruction_params}
    assert id(oa.struct_gate_logits) in sids and id(oa.struct_gate_logits) not in rids
    q = [p for n, p in m.model.named_parameters() if "query_embed" in n]
    assert q and all(id(p) in rids and id(p) not in sids for p in q)



# ---------------------------------------------------------------------------
# struct_att_selector_init="recon": one-off G_S <- G_R copy
# ---------------------------------------------------------------------------
def _trainer(ad=None):
    """Bare PhaseController with only the stage policy parsed."""
    from causaliT.training.adaptive_trainer import PhaseController as _T
    from causaliT.training.adaptive_utils.stage_policy import parse_stage_policy
    t = _T.__new__(_T)
    t._stage_policy = parse_stage_policy(ad or {})
    t._bkd_managed = False
    return t


def test_trainer_applies_recon_forward_and_ladder_phases():
    t = _trainer({"recon": {"gate_sampling": "hard", "order_sampling": "hard"},
                  "reconstruct": {"gate_sampling": "soft"}})
    m, _ = _dual_forecaster(anti_adjacency_lambda=0.0)
    oa = m.model.order_attention()
    t._apply_recon_forward_cfg(m, "warmup")
    assert (oa.stage, oa.order_sampling, oa.gate_mode) == ("recon", "hard", "hard")
    t._apply_recon_forward_cfg(m, "reconstruct")
    assert (oa.stage, oa.order_sampling, oa.gate_mode) == ("recon", "hard", "soft")
    t._apply_recon_forward_cfg(m, "final_reconstruct")      # inherits reconstruct
    assert oa.gate_mode == "soft"
    t._apply_recon_forward_cfg(m, "structure")
    # G_R keeps the recon gate sampling in structure forwards.
    assert (oa.stage, oa.order_sampling, oa.gate_mode) == ("structure", "soft", "hard")


def _unused_plain_hsic():
    m, batch = _dual_forecaster(anti_adjacency_lambda=0.0)
    oa = m.model.order_attention()
    m.train()
    _set_path(m.model, "relaxed")
    m.model.resample()
    m._step(batch=batch, stage="train")
    assert m._last_anti_adjacency_stats is None
    m._bi_level_step(batch)
    g = oa.order_scores.grad
    assert g is not None and torch.isfinite(g).all()
