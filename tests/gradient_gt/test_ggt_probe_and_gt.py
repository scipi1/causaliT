"""Tests for gradient_gt: probe, GT targets, alignment, pair terms.

Pure-numpy tests for the GT targets / alignment, plus a smoke test of the
probe on a real checkpoint (skipped when the run folder is absent).
"""
from pathlib import Path

import numpy as np
import pytest

from causaliT.evaluation.eval_funs.gradient_gt import (
    StructuralGradientProbe, aggregate_pair_terms, gradient_gt_alignment, load_gt_adjacency,
    signed_gt_targets)

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN/results/full_train_v1_20261130T160942_4e63fb30"
CKPT = RUN / "k_0/checkpoints/epoch=339-train_loss=0.00.ckpt"


def _ckpt_unusable() -> str:
    """Skip reason: no checkpoint, or one saved before training.gradient_flow
    (its config carries removed keys and cannot be loaded, by design)."""
    if not CKPT.exists():
        return "run checkpoint not available"
    import torch
    from causaliT.training.core.gradient_flow import reject_legacy_keys
    hp = torch.load(CKPT, map_location="cpu", weights_only=False).get("hyper_parameters", {})
    try:
        reject_legacy_keys(hp.get("config", hp))
    except ValueError:
        return "checkpoint predates training.gradient_flow (legacy keys)"
    return ""


_SKIP = _ckpt_unusable()

# Chain 0 -> 1 -> 2 plus 0 -> 2; node 3 isolated.
A = np.zeros((4, 4), int)
A[0, 1] = A[1, 2] = A[0, 2] = 1


def test_signed_targets():
    t = signed_gt_targets(A)
    # ancestors: 0 -> {1, 2}, 1 -> {2}
    assert t["ancestor"][0, 2] == 1 and t["ancestor"][2, 0] == 0
    np.testing.assert_array_equal(t["order"], [2, 0, -2, 0])
    np.testing.assert_array_equal(t["gate_matrix"], t["gate_matrix"].T)
    assert t["gate_matrix"][0, 1] == 1 and t["gate_matrix"][0, 3] == -1
    assert np.all(np.diag(t["gate_matrix"]) == 0)


def test_closure_transitive():
    B = np.zeros((3, 3), int); B[0, 1] = B[1, 2] = 1
    assert signed_gt_targets(B)["ancestor"][0, 2] == 1


def test_alignment_perfect_and_opposite():
    t = signed_gt_targets(A)
    # g = -t -> -g = t -> cos = +1
    g = {"order_scores": -t["order"], "struct_gate_logits": -t["gate_matrix"]}
    s, per = gradient_gt_alignment(g, A, n_source=1)
    for k in ("cos_order", "cos_gate", "cos_gate_cross", "cos_gate_self"):
        assert s[k] == pytest.approx(1.0)
    assert np.allclose(per["gate_cos"], 1.0)
    # nodes with zero order target get 0 alignment, others +1
    np.testing.assert_allclose(per["order_align"], [1, 0, 1, 0])
    s2, _ = gradient_gt_alignment({k: -v for k, v in g.items()}, A, n_source=1)
    assert s2["cos_order"] == pytest.approx(-1.0) and s2["cos_gate"] == pytest.approx(-1.0)


def test_alignment_vector_gates_and_zero_grad():
    t = signed_gt_targets(A)
    s, _ = gradient_gt_alignment({"struct_gate_logits": -t["gate"]}, A, n_source=1)
    assert s["cos_gate"] == pytest.approx(1.0)
    s0, _ = gradient_gt_alignment({"order_scores": np.zeros(4)}, A, n_source=1)
    assert np.isnan(s0["cos_order"])


def test_load_gt_adjacency():
    import tempfile
    import pandas as pd
    names = ["a", "b", "c", "d"]
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        # csv: rows = child, cols = parent, shuffled order
        pd.DataFrame(A.T, index=names, columns=names).loc[["c", "a", "d", "b"], ["b", "d", "a", "c"]] \
            .to_csv(Path(d) / "dag_adj_mask.csv")
        np.testing.assert_array_equal(load_gt_adjacency(d, names), A)


def test_aggregate_matches_library_row_max_rest():
    import torch
    from causaliT.training.structural_losses.independence import row_max_rest_mean
    rng = np.random.default_rng(0)
    T = rng.random((6, 6))
    up = np.tril(np.ones((6, 6)), -1)          # node t has t upstream nodes
    agg = aggregate_pair_terms(T, up)
    ref = float(row_max_rest_mean(torch.tensor(T), torch.tensor(up)))
    assert agg["row_max_rest"] == pytest.approx(ref)
    assert agg["pair_mean"] == pytest.approx((T * up).sum() / 15)
    assert np.isnan(agg["row_max"][0]) and agg["row_count"][5] == 5


def test_row_max_rest_penalises_one_bad_pair():
    # One extra unit on a single (max) pair: pair_mean moves by 1/(N(N-1)/2),
    # row_max_rest by 0.5/(N-1) -> amplification N/4 (5x for N = 20).
    N = 20
    up = np.tril(np.ones((N, N)), -1)
    base = np.full((N, N), 0.1)
    bad = base.copy(); bad[N - 1, 0] = 5.0      # one strongly dependent test
    a0, a1 = aggregate_pair_terms(base, up), aggregate_pair_terms(bad, up)
    d_pair = a1["pair_mean"] - a0["pair_mean"]
    d_row = a1["row_max_rest"] - a0["row_max_rest"]
    assert d_pair > 0 and d_row / d_pair == pytest.approx(N / 4)


@pytest.mark.skipif(bool(_SKIP), reason=_SKIP or "-")
def test_pair_matrix_and_aggregation_override():
    probe = StructuralGradientProbe(CKPT, tau=4.0, device="cpu")
    aa = probe.model.anti_adjacency
    pm = probe.pair_matrix(n_batches=2, batch_size=64)
    assert pm["T"].shape == (2, 20, 20) and pm["up"].shape == (2, 20, 20)
    # hard order: every pair has exactly one direction upstream
    u = pm["up"]
    np.testing.assert_array_equal(u + u.transpose(0, 2, 1), 1 - np.eye(20)[None].repeat(2, 0))
    # recomputed pair_mean equals the loss the model computed in that step
    agg = aggregate_pair_terms(pm["T"][-1], pm["up"][-1])
    assert agg["pair_mean"] == pytest.approx(
        probe.model._last_anti_adjacency_stats["causal_log_term"], rel=1e-4)
    res = probe.gradient(n_batches=1, batch_size=64, aggregation="row_max_rest")
    assert res.meta["aggregation"] == "row_max_rest"
    assert probe.model.anti_adjacency is aa
    assert np.isfinite(res.grads["order_scores"]).all()


@pytest.mark.skipif(bool(_SKIP), reason=_SKIP or "-")
def test_path_gradient_on_checkpoint():
    probe = StructuralGradientProbe(CKPT, tau=4.0, device="cpu")
    flow = probe.model.gradient_flow
    res = probe.path_gradient(n_batches=2, batch_size=64)
    # probe settings restored
    assert probe.model.gradient_flow == flow
    assert set(res) == {"weight", "residual", "surgery_global", "surgery_node"}
    gw, gr = res["weight"].per_batch["order_scores"], res["residual"].per_batch["order_scores"]
    assert np.abs(gw).sum() > 0 and np.abs(gr).sum() > 0
    # per-node surgery: entry = gw + gr where signs agree, gw otherwise
    expect = gw + np.where(gw * gr < 0, 0.0, gr)
    np.testing.assert_allclose(res["surgery_node"].per_batch["order_scores"], expect, rtol=1e-5)
    # global surgery never increases the conflict with the weight path
    gs = res["surgery_global"].per_batch["order_scores"]
    for b in range(2):
        assert (gs[b] - gw[b]) @ gw[b] >= -1e-6 * np.linalg.norm(gw[b]) ** 2


@pytest.mark.skipif(bool(_SKIP), reason=_SKIP or "-")
@pytest.mark.parametrize("mode", ["hsic_unrolled", "hsic"])
def test_probe_on_checkpoint(mode):
    probe = StructuralGradientProbe(CKPT, tau=1.0, device="cpu")
    assert probe.eta > 0
    res = probe.gradient(mode=mode, n_batches=2, batch_size=64)
    assert "order_scores" in res.grads and "struct_gate_logits" in res.grads
    for n, g in res.grads.items():
        assert g.shape == res.values[n].shape and np.isfinite(g).all()
        assert res.per_batch[n].shape[0] == 2
    assert np.abs(res.grads["order_scores"]).sum() > 0
    nodes = probe.node_names()
    dcfg = probe.config["data"]
    A_gt = load_gt_adjacency(Path(dcfg["data_root"]) / dcfg["dataset"], nodes)
    s, per = gradient_gt_alignment(res.grads, A_gt, n_source=2, nodes=nodes)
    assert -1 <= s["cos_order"] <= 1 and len(per) == len(nodes)
