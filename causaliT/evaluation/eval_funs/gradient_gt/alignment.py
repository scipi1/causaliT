"""Gradient-GT alignment: cos(-g, signed GT target)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from .gt import pair_accuracy, signed_gt_targets


def step_effect(scores: np.ndarray, grad: np.ndarray, A: np.ndarray,
                steps: Sequence[float] = (0.01, 0.03, 0.1, 0.3, 1.0)) -> pd.DataFrame:
    """Order pair-accuracy change after a step along ``-grad`` (T3).

    The step is normalised to the typical neighbour gap of the current scores:
    ``r' = r - s * gap * grad / max|grad|`` with ``gap`` = median gap between
    consecutive sorted scores, so ``s = 1`` moves the most-pushed node by about
    one neighbour position.  This measures what the step does to the order
    metric directly, unlike the cosine with the signed target.

    Returns a DataFrame with ``step``, ``pair_acc``, ``delta`` (vs s = 0) and
    ``n_swaps`` (rank changes vs the current order).
    """
    from .gt import order_rank
    r = np.asarray(scores, float)
    g = np.asarray(grad, float)
    mx = np.abs(g).max()
    gap = float(np.median(np.diff(np.sort(r)))) if len(r) > 1 else 1.0
    base, rk0 = pair_accuracy(r, A), order_rank(r)
    rows = []
    for s in steps:
        r2 = r - s * gap * g / mx if mx > 0 else r
        acc = pair_accuracy(r2, A)
        rows.append({"step": s, "pair_acc": acc, "delta": acc - base,
                     "n_swaps": int((order_rank(r2) != rk0).sum())})
    return pd.DataFrame(rows)


def _cos(a, b) -> float:
    a, b = np.ravel(a).astype(float), np.ravel(b).astype(float)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else float("nan")


def gradient_gt_alignment(grads: Dict[str, np.ndarray], A: np.ndarray, n_source: int,
                          nodes: Optional[Sequence[str]] = None
                          ) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Alignment ``cos(-g, t)`` of structural gradients with the signed GT.

    Args:
        grads: short param name -> gradient (``order_scores`` (N,),
            ``struct_gate_logits`` (N, N) symmetric or (N(N-1)/2,) per pair).
        A: GT adjacency (source -> target) in model node order.
        n_source: number of source nodes (first rows); pairs touching a
            source are "cross", the rest "self".
        nodes: node labels for the per-node table (default 0..N-1).

    Returns:
        (summary, per_node): summary has ``cos_order``, ``cos_gate``,
        ``cos_gate_cross``, ``cos_gate_self`` and gradient norms; per_node has
        ``order_align`` (sign(t_i) * -g_i / max|g|, in [-1, 1]) and
        ``gate_cos`` (cos over the pairs touching the node).
    """
    t = signed_gt_targets(A)
    N = len(A)
    nodes = list(nodes) if nodes is not None else list(range(N))
    iu = np.triu_indices(N, k=1)
    cross = (iu[0] < n_source) | (iu[1] < n_source)
    summary: Dict[str, float] = {}
    per = pd.DataFrame(index=pd.Index(nodes, name="node"))

    if "order_scores" in grads:
        go = -np.asarray(grads["order_scores"], dtype=float)
        summary["cos_order"] = _cos(go, t["order"])
        summary["norm_order"] = float(np.linalg.norm(go))
        mx = np.abs(go).max()
        per["order_align"] = np.sign(t["order"]) * go / mx if mx > 0 else np.nan

    if "struct_gate_logits" in grads:
        G = -np.asarray(grads["struct_gate_logits"], dtype=float)
        gv = G[iu] if G.ndim == 2 else G
        Gm = np.zeros((N, N))
        Gm[iu] = gv
        Gm = Gm + Gm.T
        summary["cos_gate"] = _cos(gv, t["gate"])
        summary["cos_gate_cross"] = _cos(gv[cross], t["gate"][cross])
        summary["cos_gate_self"] = _cos(gv[~cross], t["gate"][~cross])
        summary["norm_gate"] = float(np.linalg.norm(gv))
        off = ~np.eye(N, dtype=bool)
        per["gate_cos"] = [_cos(Gm[i, off[i]], t["gate_matrix"][i, off[i]]) for i in range(N)]
    return summary, per
