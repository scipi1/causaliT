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


# --- per-phase switch ----------------------------------------------------------

def _forecaster(**aa_kw):
    """Stand-in exposing the real switch methods on a minimal state."""
    from causaliT.training.forecasters.attention_selector_forecaster import (
        AttentionSelectorForecaster as F)
    fm = SimpleNamespace(
        anti_adjacency=dataclasses.replace(
            AntiAdjacencyConfig(lam=1.0, terms="causal"), **aa_kw),
        separate_structure_forward=True, aggregate_minibatches=False,
        order_path_rule="off", order_path_surgery=False)
    fm._parse_path_surgery = F._parse_path_surgery
    fm._validate_order_path_mode = lambda w, r: F._validate_order_path_mode(fm, w, r)
    fm.set_order_path_mode = lambda w, s: F.set_order_path_mode(fm, w, s)
    return fm


def test_switch_on_and_off():
    fm = _forecaster(detach_order_mask=True)
    fm.set_order_path_mode(True, "and")
    assert not fm.anti_adjacency.detach_order_mask
    assert fm.order_path_surgery and fm.order_path_rule == "and"
    fm.set_order_path_mode(False, "off")
    assert fm.anti_adjacency.detach_order_mask and not fm.order_path_surgery
    fm.set_order_path_mode(True, True)                      # legacy bool
    assert fm.order_path_rule == "protect_weight"


@pytest.mark.parametrize("kw,weight_path,surgery", [
    ({}, False, "and"),                                     # surgery needs M path
    ({"detach_c": True}, True, "and"),                      # and both C paths
    ({}, True, "bogus"),
])
def test_invalid_modes_raise(kw, weight_path, surgery):
    with pytest.raises(ValueError):
        _forecaster(**kw).set_order_path_mode(weight_path, surgery)


def test_anticausal_not_supported():
    fm = _forecaster(terms="both", mode="legacy_anticausal")
    with pytest.raises(ValueError, match="not supported"):
        fm.set_order_path_mode(True, "and")


def test_trainer_applies_structure_block_only():
    from causaliT.training.adaptive_trainer import PhaseController as C
    fm = _forecaster(detach_order_mask=True)
    fm.log = lambda *a, **k: None
    blocks = {"structure": {"weight_path": True, "path_surgery": "and"}}
    ctl = SimpleNamespace(_STRUCT_GRAD_PHASES=C._STRUCT_GRAD_PHASES,
                          _ORDER_PATH_KEYS=C._ORDER_PATH_KEYS,
                          _phase_cfg=lambda ph: blocks.get(ph, {}))
    ctl._order_path_mode = lambda ph: C._order_path_mode(ctl, ph)
    apply = lambda ph: C._apply_order_path_cfg(ctl, fm, ph)
    apply("joint")                                  # default: weight path off
    assert fm.anti_adjacency.detach_order_mask and fm.order_path_rule == "off"
    apply("structure")
    assert not fm.anti_adjacency.detach_order_mask and fm.order_path_rule == "and"
    apply("reconstruct")                            # untouched
    assert fm.order_path_rule == "and"
    apply("joint")
    assert fm.anti_adjacency.detach_order_mask and fm.order_path_rule == "off"
