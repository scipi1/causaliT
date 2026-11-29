"""Sink metrics and per-node signed ordering errors of PeriodicDAGMetrics."""

from types import SimpleNamespace

import numpy as np
import torch

from causaliT.training.callbacks.model_callbacks import PeriodicDAGMetrics


def _gt():
    # 4 nodes: 0 -> 1 -> 3, 0 -> 2 -> 3 (gt[child, parent]). Sinks: only 3.
    gt = np.zeros((4, 4))
    gt[1, 0] = gt[3, 1] = gt[2, 0] = gt[3, 2] = 1.0
    return gt


def _cb():
    cb = PeriodicDAGMetrics.__new__(PeriodicDAGMetrics)
    cb._warned_skip = set()
    cb._true_full = _gt()
    return cb


def _stub_module(order_mask):
    logged = {}
    oa = SimpleNamespace(
        deterministic_order_mask=lambda: torch.tensor(order_mask, dtype=torch.float32))
    return SimpleNamespace(
        log=lambda k, v, **kw: logged.__setitem__(k, v),
        log_dict=lambda d, **kw: logged.update(d),
        model=SimpleNamespace(order_attention=lambda: oa),
        S_seq_len=0,
    ), logged


def test_sink_recall_and_auroc():
    cb = _cb()
    gt = _gt()
    att = gt + 0.1                       # mass follows the true edges
    cb._log_homogeneous_metrics_log_sink = None
    mod, logged = _stub_module(np.zeros((4, 4)))
    cb_mod = SimpleNamespace(log=mod.log, S_seq_len=0)
    # Call the sink part directly via a minimal attention posterior.
    cb._log_sink_metrics(cb_mod, att)
    assert logged["dag/sink_recall"] == 1.0
    assert logged["dag/sink_auroc"] == 1.0


def test_order_errors_signed():
    cb = _cb()
    # Inferred order 0 < 2 < 1 < 3 (swaps 1 and 2 vs any GT-consistent order).
    M = torch.zeros(4, 4)
    for i, j in [(0, 1), (0, 2), (0, 3), (2, 1), (2, 3), (1, 3)]:
        M[i, j] = 1.0
    mod, logged = _stub_module(M.numpy())
    cb._log_order_errors(mod)
    # GT ancestors: node0:0, node1:1, node2:1, node3:3.
    # Inferred: node0:0, node1:2 (0,2), node2:1 (0), node3:3 -> signed (+0,+1,0,0).
    assert logged["dag/order_err_X1"] == 0.0
    assert logged["dag/order_err_X2"] == 1.0
    assert logged["dag/order_err_X3"] == 0.0
    assert logged["dag/order_err_X4"] == 0.0
    assert logged["dag/order_err_mean_abs"] == 0.25
    assert logged["dag/order_err_signed_mean"] == 0.25
