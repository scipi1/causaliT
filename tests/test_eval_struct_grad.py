"""Tests for causaliT.evaluation.eval_funs.eval_struct_grad.

Pure-numpy tests for the GT targets / alignment, plus a smoke test of the
probe on a real checkpoint (skipped when the run folder is absent).
"""
from pathlib import Path

import numpy as np
import pytest

from causaliT.evaluation.eval_funs.eval_struct_grad import (
    StructuralGradientProbe, gradient_gt_alignment, load_gt_adjacency, signed_gt_targets)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN/results/full_train_v1_20261130T160942_4e63fb30"
CKPT = RUN / "k_0/checkpoints/epoch=339-train_loss=0.00.ckpt"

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


@pytest.mark.skipif(not CKPT.exists(), reason="run checkpoint not available")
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
