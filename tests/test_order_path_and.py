"""Order-path AND surgery and its per-phase switch (fast, no training)."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from causaliT.training.forecaster_utils.order_path_training import (
    combine_paths, protect_weight)
from causaliT.training.structural_losses.independence import AntiAdjacencyConfig


# --- combine_paths -------------------------------------------------------------

def test_and_keeps_only_agreeing_entries():
    gw = torch.tensor([1.0, -2.0, 0.5, -1.0])
    gr = torch.tensor([3.0, 1.0, 0.2, -0.5])
    g, agree = combine_paths(gw, gr, "and")
    torch.testing.assert_close(g, torch.tensor([4.0, 0.0, 0.7, -1.5]))
    assert float(agree) == pytest.approx(0.75)


def test_and_descends_both_paths():
    torch.manual_seed(0)
    for _ in range(20):
        gw, gr = torch.randn(5, 5), torch.randn(5, 5)
        g, _ = combine_paths(gw, gr, "and")
        # Every entry, hence the full inner product, is non-negative.
        assert ((gw * g) >= 0).all() and ((gr * g) >= 0).all()


def test_other_rules_match_previous_behaviour():
    gw, gr = torch.tensor([1.0, 0.0]), torch.tensor([-2.0, 3.0])
    g, agree = combine_paths(gw, gr, "protect_weight")
    torch.testing.assert_close(g, gw + protect_weight(gw, gr))
    assert agree is None
    torch.testing.assert_close(combine_paths(gw, gr, "off")[0], gw + gr)
    with pytest.raises(ValueError):
        combine_paths(gw, gr, "or")


def test_structural_backward_applies_and():
    """Fused backward + correction leaves exactly the AND gradient on scores."""
    from causaliT.training.forecasters.attention_selector_forecaster import (
        AttentionSelectorForecaster as F)
    scores = torch.nn.Parameter(torch.tensor([0.5, -0.3]))
    weight = (scores * torch.tensor([1.0, -1.0])).sum()     # gw = [1, -1]
    residual = (scores * torch.tensor([2.0, 1.0])).sum()    # gr = [2,  1]
    c_path = weight + residual
    loss = 3.0 * c_path                                      # scale = 3
    fm = SimpleNamespace(
        model=SimpleNamespace(order_attention=lambda: SimpleNamespace(order_scores=scores)),
        order_path_surgery=True, order_anticausal_surgery=False, order_path_rule="and",
        _c_weight_loss=weight, _c_residual_loss=residual, _c_path_loss=c_path,
        manual_backward=lambda v: v.backward(), log=lambda *a, **k: None)
    fm._combine_order_paths = lambda gw, gr: F._combine_order_paths(fm, gw, gr)
    F._structural_backward(fm, loss)
    torch.testing.assert_close(scores.grad, torch.tensor([9.0, 0.0]))


# --- per-phase switch (training.gradient_flow) -------------------------------

from causaliT.training.core import gradient_flow as gflow  # noqa: E402

_WEIGHT_OFF = {"order_scores": ["order_loss.weight", "exclusion"]}


def _forecaster(**aa_kw):
    """Stand-in exposing the real set_gradient_flow on a minimal state."""
    from causaliT.training.forecasters.attention_selector_forecaster import (
        AttentionSelectorForecaster as F)
    oa = SimpleNamespace(detach_plan=frozenset())
    oa.set_detach_plan = lambda pairs: setattr(oa, "detach_plan", frozenset(pairs))
    fm = SimpleNamespace(
        anti_adjacency=dataclasses.replace(
            AntiAdjacencyConfig(lam=1.0, terms="causal"), **aa_kw),
        separate_structure_forward=True, aggregate_minibatches=False,
        model=SimpleNamespace(order_attention=lambda: oa), log=lambda *a, **k: None)
    fm.set_gradient_flow = lambda cfg: F.set_gradient_flow(fm, cfg)
    return fm


def _flow(detach=None, combine="off"):
    block = {"path_combine": combine}
    if detach is not None:
        block["detach"] = detach
    return gflow.resolve_training({"gradient_flow": block})


def test_switch_on_and_off():
    fm = _forecaster()
    fm.set_gradient_flow(_flow({}, "and"))
    assert fm.order_path_surgery and fm.order_path_rule == "and"
    assert fm.model.order_attention().detach_plan == frozenset()
    fm.set_gradient_flow(_flow(_WEIGHT_OFF))
    assert not fm.order_path_surgery and fm.order_path_rule == "off"
    assert ("order_scores", "order_loss.weight") in fm.model.order_attention().detach_plan


@pytest.mark.parametrize("detach", [
    _WEIGHT_OFF,                                            # combine needs the M path
    {"order_scores": ["structural_forward"]},               # and the residual path
])
def test_invalid_modes_raise(detach):
    with pytest.raises(ValueError, match="path_combine"):
        _forecaster().set_gradient_flow(_flow(detach, "and"))


def test_anticausal_requires_protect_weight():
    fm = _forecaster(terms="both", mode="legacy_anticausal")
    with pytest.raises(ValueError, match="protect_weight"):
        fm.set_gradient_flow(_flow({}, "and"))
    fm.set_gradient_flow(_flow({}, "protect_weight"))
    assert fm.order_path_rule == "protect_weight"


def test_trainer_applies_structure_block_only():
    from causaliT.training.adaptive_trainer import PhaseController as C
    fm = _forecaster()
    fm.gradient_flow_base = _flow(_WEIGHT_OFF)
    fm.set_gradient_flow(fm.gradient_flow_base)
    blocks = {"structure": {"gradient_flow": {"detach": {}, "path_combine": "and"}}}
    ctl = SimpleNamespace(_phase_cfg=lambda ph: blocks.get(ph, {}), config={},
                          schedule=["joint", "alternate"])
    ctl._phase_flow = lambda m, ph: C._phase_flow(ctl, m, ph)
    ctl._phase_trainable = lambda *a: C._phase_trainable(ctl, *a)
    ctl._loss_context = lambda *a: gflow.LossContext()
    ctl._validate_gradient_flow = lambda *a: None
    ctl._struct_gate_ids = lambda m: set()
    ctl._STRUCT_TRAIN_PHASES = C._STRUCT_TRAIN_PHASES
    ctl._RECON_TRAIN_PHASES = C._RECON_TRAIN_PHASES
    fm.model.named_parameters = lambda: iter(())
    apply = lambda ph: C._apply_gradient_flow(ctl, fm, ph, [], [])
    apply("joint")                                  # no block: training level
    assert fm.order_path_rule == "off"
    apply("structure")
    assert fm.order_path_rule == "and"
    assert fm.model.order_attention().detach_plan == frozenset()
    apply("reconstruct")                            # untouched
    assert fm.order_path_rule == "and"
    apply("joint")
    assert fm.order_path_rule == "off"
