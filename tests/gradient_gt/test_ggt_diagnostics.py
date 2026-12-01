"""Tests for gradient_gt diagnostics, step effect, cache and counterfactual
builders (synthetic data; one checkpoint test skipped when absent)."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaliT.evaluation.eval_funs.gradient_gt import (
    StructGradResult, build_gt_init_checkpoint, flip_rates, gradient_magnitude,
    gt_gate_logits, gt_order_scores, gt_relation, gt_topological_order, load_results,
    node_attribution, order_rank, order_trades, pair_accuracy, pair_status, save_results,
    select_peak_checkpoints, step_effect, trade_summary)

ROOT = Path(__file__).resolve().parents[2]
CKPT = (ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN/results/"
        "full_train_v1_20261130T160942_4e63fb30/k_0/checkpoints/epoch=339-train_loss=0.00.ckpt")

# Chain 0 -> 1 -> 2, node 3 isolated.
A = np.zeros((4, 4), int)
A[0, 1] = A[1, 2] = 1
NODES = ["a", "b", "c", "d"]
MOVE = {"B": np.array([3.0, 2.0, 1.0, 0.0]), "C": np.array([3.0, 0.5, 1.0, 0.0])}


def test_relations_and_topo_order():
    assert gt_relation(A, 0, 1) == "parent" and gt_relation(A, 0, 2) == "ancestor"
    assert gt_relation(A, 2, 1) == "child" and gt_relation(A, 2, 0) == "descendant"
    assert gt_relation(A, 3, 0) == "unrelated"
    rk = {n: i for i, n in enumerate(gt_topological_order(A))}
    assert rk[0] < rk[1] < rk[2]
    with pytest.raises(ValueError):
        gt_topological_order(np.array([[0, 1], [1, 0]]))


def test_rank_and_pair_accuracy():
    np.testing.assert_array_equal(order_rank([0.1, 0.5, 0.3]), [2, 0, 1])
    assert pair_accuracy([3, 2, 1, 0], A) == 1.0
    assert pair_accuracy([1, 2, 3, 0], A) == 0.0


def test_step_effect_direction():
    scores = np.array([1.0, 2.0, 3.0, 0.0])               # chain reversed
    g = -np.array([1.0, 0.0, -1.0, 0.0])                  # -g raises 0, lowers 2
    df = step_effect(scores, g, A, steps=(0.01, 3.0))
    assert df.loc[0, "delta"] == 0 and df.loc[0, "n_swaps"] == 0
    assert df.loc[1, "delta"] > 0 and df.loc[1, "n_swaps"] > 0
    assert (step_effect(scores, -g, A, steps=(3.0,))["delta"] <= 0).all()


def test_order_trades_downstream_buys_inputs():
    tr = order_trades(MOVE, A, NODES)                     # b sinks below its child c
    row = tr[tr.node == "b"].iloc[0]
    assert row.net_inputs == 1 and "c(child)" in row.gained and row.lost == ""
    assert row.desc_up == "0->1"
    assert trade_summary(MOVE, A).loc[("B->C", "gained"), "child"] == 1


def test_pair_status_and_flip_rates():
    st = pair_status(MOVE, A, NODES, {k: np.full((4, 4), 5.0) for k in MOVE})
    assert len(st) == 12 and st[["sel_B", "sel_C"]].all().all()
    r = st[(st.i == "b") & (st.j == "c")].iloc[0]
    assert r.rel == "parent" and r.up_B == 1 and r.up_C == 0 and r.flip_BC
    assert flip_rates(st, "B", "C").loc[(1, "parent"), "sum"] == 1


def test_gradient_magnitude_saturation_and_consistency():
    pb = np.tile(np.array([1.0, -1.0, 0.0, 0.0]), (4, 1))
    L = np.full((4, 4), 5.0)
    r1 = StructGradResult({"order_scores": pb.mean(0)},
                          {"order_scores": np.zeros(4), "struct_gate_logits": L},
                          {"order_scores": pb}, {"epoch": 1})
    L2 = L.copy(); L2[0, 1] = L2[1, 0] = -5.0
    opp = np.stack([pb[0], -pb[0]])
    r2 = StructGradResult({"order_scores": opp.mean(0)},
                          {"order_scores": np.zeros(4), "struct_gate_logits": L2},
                          {"order_scores": opp}, {"epoch": 2})
    m = gradient_magnitude({"A": r1, "B": r2})
    assert m.loc["A", "order_consistency"] == pytest.approx(1.0)
    assert m.loc["B", "order_consistency"] == pytest.approx(0.0)
    assert m.loc["A", "open_pairs"] == 6 and m.loc["B", "toggled_vs_prev"] == 1
    assert m.loc["A", "sigmoid_slope_mean"] == pytest.approx(0.00665, abs=1e-4)


def test_node_attribution_and_peak_selection():
    err = pd.DataFrame({"A": [1, -2], "B": [0, -2], "C": [0, 3]}, index=["x", "y"])
    na = node_attribution(err)
    assert na.loc["x", "improve_A_to_B"] == 1 and na.loc["y", "degrade_B_to_C"] == 1
    ep = np.arange(100)
    metric = pd.Series(np.where(ep < 50, ep / 50, 1 - (ep - 50) / 25), index=ep)
    sel = select_peak_checkpoints(metric, list(range(9, 100, 10)), smooth=1, drop=0.1)
    assert sel == {"A": 39, "B": 49, "C": 59}


def test_cache_round_trip():
    r = StructGradResult({"order_scores": np.arange(3.0)}, {"order_scores": np.ones(3)},
                         {"order_scores": np.arange(6.0).reshape(2, 3)}, {"epoch": 7, "mode": "x"})
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        stem = Path(d) / "struct_grad_test"
        save_results(stem, {"B": r})
        back = load_results(stem, {"B": 7})
        np.testing.assert_array_equal(back["B"].per_batch["order_scores"],
                                      r.per_batch["order_scores"])
        assert back["B"].meta["mode"] == "x"
        assert load_results(stem, {"B": 8}) is None        # other selection -> miss


def test_gt_init_builders():
    s = gt_order_scores(A, current=np.array([0.0, 0.1, 0.2, 0.3]), gap=1.0)
    assert pair_accuracy(s, A) == 1.0 and s.mean() == pytest.approx(0.15)
    L = gt_gate_logits(A, 2.0)
    assert L[0, 1] == L[1, 0] == 2.0 and L[0, 2] == -2.0 and np.all(L == L.T)


@pytest.mark.skipif(not CKPT.exists(), reason="run checkpoint not available")
def test_build_gt_init_checkpoint():
    import torch
    from causaliT.evaluation.eval_funs.gradient_gt import load_gt_adjacency
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        out = Path(d) / "gt_init.ckpt"
        info = build_gt_init_checkpoint(CKPT, out, gate_logit=2.0)
        ck = torch.load(out, map_location="cpu", weights_only=False)
        assert "optimizer_states" not in ck
        r = next(v for k, v in ck["state_dict"].items() if k.endswith("order_scores")).numpy()
        cfg = ck["hyper_parameters"]
        nodes = ["S1", "S2"] + [f"X{i}" for i in range(1, 19)]
        Agt = load_gt_adjacency(Path(cfg["data"]["data_root"]) / cfg["data"]["dataset"], nodes)
        assert pair_accuracy(r, Agt) == 1.0 and info["gap"] > 0
