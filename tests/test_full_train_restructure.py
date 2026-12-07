"""Restructure of the order-factorized block (FULL_TRAIN campaign).

Covers: architecture-independent G_S x order combination (soft / hard),
BKD in reconstruction forwards only, guided BKD driven by ``combine`` with a
deferred (on_structure) start, G_R detached in structure forwards, removed
options, and the stage-policy schema.
"""
import pytest
import torch

from causaliT.core.modules.order_factorized_attention import (
    OrderFactorizedSelfAttention, hard_assignment, log_sinkhorn)
from causaliT.training.adaptive_utils.stage_policy import parse_stage_policy, resolve_gate_opts

N, B, E = 5, 4, 8


def _block(**kw):
    torch.manual_seed(0)
    base = dict(num_nodes=N, struct_gate_opt="gated", struct_att_selector_init_logit=0.0)
    base.update(kw)
    return OrderFactorizedSelfAttention(**base)


def _qkv():
    g = torch.Generator().manual_seed(1)
    return tuple(torch.randn(B, N, E, generator=g) for _ in range(3))


def _is_dag(adj):
    a = (adj > 0.5).float()
    reach = a.clone()
    for _ in range(N):
        reach = ((reach + reach @ a) > 0).float()
    return bool(torch.diagonal(reach).sum() == 0)


def _struct_forward(m, order_sampling="hard_st"):
    q, k, v = _qkv()
    m.resample()
    m.set_stage_policy("structure", order_sampling=order_sampling)
    return m(q, k, v)


@pytest.mark.parametrize("combine", ["soft", "hard"])
def test_combine_expectation_and_binary(combine):
    """Binary draws; mean = pi_S * M (soft) or pi_S * M_hard (hard)."""
    m = _block(struct_combine=combine, order_tau=0.5)
    m.train()
    m.resample()
    noise = m._get_noise()
    pi_S = m.edge_prob()
    pert = m.theta() + m.noise_scale * noise["gumbel"]
    M = m.order_mask(log_sinkhorn(pert / m.perm_tau, m.sinkhorn_iters))
    M_hard = m.order_mask(hard_assignment(pert))
    draws = []
    for s in range(4000):
        u = torch.rand(N, N, generator=torch.Generator().manual_seed(s))
        _, draw = m._combine_edge(pi_S, M, M_hard, dict(noise, edge=u))
        assert set(draw.unique().tolist()) <= {0.0, 1.0}
        draws.append(draw)
    target = pi_S * (M if combine == "soft" else M_hard)
    assert torch.allclose(torch.stack(draws).mean(0), target.detach(), atol=0.05)


def test_hard_combine_is_always_dag():
    m = _block(struct_combine="hard", order_tau=50.0)
    m.train()
    for _ in range(30):
        _struct_forward(m)
        assert _is_dag(m.last_M_actual_hard)


def test_soft_combine_allows_cycles_at_high_tau():
    m = _block(struct_combine="soft", order_tau=50.0, struct_att_selector_init_logit=8.0)
    m.train()
    cyclic = 0
    for _ in range(50):
        _struct_forward(m)
        cyclic += not _is_dag(m.last_M_actual_hard)
    assert cyclic > 0


@pytest.mark.parametrize("combine", ["soft", "hard"])
def test_eval_edge_is_dag(combine):
    m = _block(struct_combine=combine, struct_att_selector_init_logit=8.0)
    m.eval()
    _struct_forward(m)
    assert _is_dag(m.score_tensor_for_sparsity.T)


def test_bkd_only_in_recon_forwards():
    m = _block(batch_key_dropout=0.9)
    m.train()
    _struct_forward(m)
    assert m.last_bkd_keep is None
    q, k, v = _qkv()
    m.set_stage_policy("recon", order_sampling="none")
    m(q, k, v)
    assert m.last_bkd_keep is not None


def test_structure_forward_detaches_g_r_and_trains_g_s_and_order():
    m = _block()
    m.train()
    q, k, v = _qkv()
    q.requires_grad_(True)
    m.resample()
    m.set_stage_policy("structure", order_sampling="hard_st")
    out, _, _ = m(q, k, v)
    out.sum().backward()
    assert q.grad is None or torch.count_nonzero(q.grad) == 0      # G_R detached
    assert m.struct_gate_logits.grad is not None
    assert torch.count_nonzero(m.order_scores.grad) > 0


@pytest.mark.parametrize("combine", ["soft", "hard"])
def test_guided_bkd_deferred_start_and_resume(combine):
    guide = dict(enabled=True, p_selected=0.05, p_unselected=0.95,
                 start_epoch="on_structure", anneal_epochs=0)
    m = _block(struct_combine=combine, batch_key_dropout=0.5, bkd_order_guided=guide)
    assert m.set_bkd_guide_epoch(100.0) == 0.0          # not latched yet
    assert m.set_bkd_guide_start(120.0) is True
    assert m.set_bkd_guide_start(300.0) is False         # latched once
    assert m.set_bkd_guide_epoch(119.0) == 0.0
    assert m.set_bkd_guide_epoch(121.0) == 1.0
    m.train()
    q, k, v = _qkv()
    m.resample()
    m.set_stage_policy("recon", order_sampling="none")
    m(q, k, v)
    assert m.last_bkd_keep is not None and m.last_bkd_keep.dim() == 2
    m2 = _block(struct_combine=combine, batch_key_dropout=0.5, bkd_order_guided=guide)
    m2.load_state_dict(m.state_dict())
    assert float(m2.bkd_guide_start) == 120.0


def test_guided_bkd_source_key_removed():
    with pytest.raises(ValueError, match="source was removed"):
        _block(batch_key_dropout=0.5, bkd_order_guided=dict(enabled=True, source="hard"))


@pytest.mark.parametrize("kw", [dict(shared_att_selector=True),
                                dict(struct_att_selector_init="recon"),
                                dict(order_exclusion_existence="sample")])
def test_removed_module_kwargs(kw):
    with pytest.raises(TypeError):
        _block(**kw)


def test_recon_softmax_removed():
    with pytest.raises(ValueError):
        _block(recon_gate_opt="softmax")


def test_stage_policy_combine_and_removed_gate_sampling():
    pol = parse_stage_policy({"structure": {"gate_opt": "gated", "combine": "soft"}})
    assert pol["structure"]["combine"] == "soft"
    cfg = {"adaptive_training": {"structure": {"combine": "soft"}}}
    assert resolve_gate_opts(cfg)["struct_combine"] == "soft"
    with pytest.raises(ValueError, match="structure.gate_sampling was removed"):
        parse_stage_policy({"structure": {"gate_sampling": "hard"}})
    with pytest.raises(ValueError):
        parse_stage_policy({"structure": {"combine": "both"}})


def _agg_forecaster(aggregate):
    """Forecaster with the causal order loss, DARTS and (optionally)
    minibatch aggregation; fold B = one fixed toy batch."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_order_factorized_modes import _dual_forecaster
    tr = dict(anti_adjacency_nd="hard", anti_adjacency_null="per_pair",
              hsic_cross_fit=True, aggregate_minibatches=aggregate)
    m, batch = _dual_forecaster(**tr)
    m._xfit_loader = [batch]
    return m, batch


def test_darts_with_aggregation_uses_surrogate_and_is_finite():
    """DARTS virtual passes route through the epoch aggregator (causal term)."""
    m, batch = _agg_forecaster(aggregate=True)
    assert m.structural_grad == "hsic_unrolled" and m._hsic_agg is not None
    m.train()
    m._begin_hsic_aggregation_epoch()
    assert m._hsic_agg.active
    calls = []
    orig = m._hsic_agg.step_loss
    m._hsic_agg.step_loss = lambda *a, **k: calls.append(1) or orig(*a, **k)
    oa = m.model.order_attention()
    m.model.set_stage_policy("structure", order_sampling="hard_st")
    m.model.resample()
    m._step(batch=batch, stage="train")
    n_step = len(calls)
    m._bi_level_step(batch)
    assert len(calls) > n_step                  # virtual pass used the surrogate
    g = oa.order_scores.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    m._end_hsic_aggregation_epoch()


def test_aggregation_rejects_anticausal():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_order_factorized_modes import _dual_forecaster
    with pytest.raises(ValueError):
        _dual_forecaster(aggregate_minibatches=True, hsic_cross_fit=True,
                         structural_grad="hsic",
                         order_loss={"enabled": True, "anticausal": True})


def test_trainer_freezes_g_s_per_phase():
    """detach {struct_gate: all}: G_S out of joint, trainable in structure."""
    from types import SimpleNamespace
    from causaliT.training.adaptive_trainer import PhaseController
    from causaliT.training.core import gradient_flow as gflow
    oa = _block()
    t = PhaseController.__new__(PhaseController)
    t.config = {}
    t.joint_cfg = {"gradient_flow": {"detach": {"struct_gate": "all"}}}
    t.struct_cfg = {}
    t.recon_cfg, t.warmup_cfg, t.final_cfg = {}, {}, {}
    mod = SimpleNamespace(model=oa, gradient_flow_base=gflow.resolve_training({}))
    struct = [oa.order_scores, oa.struct_gate_logits]

    def trainable(phase):
        cfg = t._phase_flow(mod, phase)
        return t._phase_trainable(mod, phase, cfg, struct, [])
    assert id(oa.struct_gate_logits) not in trainable("joint")
    assert id(oa.order_scores) in trainable("joint")
    assert id(oa.struct_gate_logits) in trainable("structure")
    assert not trainable("warmup")


def test_legacy_full_train_config_is_rejected():
    """Pre-gradient_flow FULL_TRAIN configs fail fast with the replacement."""
    from pathlib import Path
    from omegaconf import OmegaConf
    from causaliT.training.adaptive_trainer import PhaseController
    p = (Path(__file__).resolve().parents[1] / "experiments" / "6_INVESTIGATIONS"
         / "FULL_TRAIN" / "full_train_v1" / "config.yaml")
    cfg = OmegaConf.to_container(OmegaConf.load(p), resolve=True)
    with pytest.raises(ValueError, match="was removed: use"):
        PhaseController(cfg, data_dir=".", save_dir=".", cluster=False)


def test_directional_free_uses_same_combination():
    m = _block(struct_gate_opt="directional_free", struct_combine="hard")
    m.train()
    _, _, aux = _struct_forward(m)
    D = m.edge_prob()
    assert torch.allclose(D + D.T, 1.0 - torch.eye(N), atol=1e-6)
    assert _is_dag(m.last_M_actual_hard)
    assert float(aux["l0_penalty"]) == 0.0
