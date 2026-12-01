"""GradientGTAnalysis on the cached FULL_TRAIN v1 run (eval/ cache only, no
probe recomputation). Skipped when the run or its cache is absent."""
from pathlib import Path

import numpy as np
import pytest

from causaliT.evaluation.eval_funs.gradient_gt import GradientGTAnalysis

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN/results/full_train_v1_20261130T160942_4e63fb30"
CACHE = RUN / "eval" / "struct_grad_hsic_unrolled_K8_bs512.npz"

pytestmark = pytest.mark.skipif(not CACHE.exists(), reason="v1 run cache not available")


@pytest.fixture(scope="module")
def ga():
    return GradientGTAnalysis(RUN, device="cpu")


@pytest.fixture(scope="module")
def sel(ga):
    return ga.select_peak("dag/order_pair_acc_full")


def test_selection_and_cached_gradients(ga, sel):
    assert sel == {"A": 329, "B": 339, "C": 349}
    G = ga.gradients(sel)                       # must load from cache (no recompute)
    assert set(G) == {"A", "B", "C"} and G["B"].meta["epoch"] == 339
    s, per = ga.alignment(G)
    assert s.loc["B", "cos_order"] == pytest.approx(0.4003, abs=1e-3)   # earlier analysis
    assert len(per) == 3 * len(ga.nodes)


def test_diagnostics_reproduce_earlier_findings(ga, sel):
    G = ga.gradients(sel)
    m = ga.magnitude(G)
    assert (m["open_pairs"] == 190).all() and m.loc["C", "toggled_vs_prev"] == 0
    tr = ga.order_trades(G)
    x4 = tr[(tr.step == "B->C") & (tr.node == "X4")].iloc[0]
    assert x4.net_inputs == 3 and "X16(child)" in x4.gained
    se = ga.step_effect(G)
    assert set(se.columns) >= {"ckpt", "step", "pair_acc", "delta", "n_swaps"}
    assert np.isfinite(ga.node_attribution(G).filter(like="degrade_B_to_C")).all().all()


def test_cached_paths_and_pair_terms(ga, sel):
    P = ga.paths(sel)
    assert P["B"]["residual"].grads["order_scores"].shape == (20,)
    T = ga.pair_terms(sel)
    agg = ga.aggregation_summary(T)
    assert agg.loc["B", "pair_mean_mean"] == pytest.approx(32.25, abs=0.05)
    rm = ga.gradients(sel, aggregation="row_max_rest")          # legacy cache name
    s, _ = ga.alignment(rm)
    assert s.loc["B", "cos_order"] == pytest.approx(0.078, abs=2e-3)
