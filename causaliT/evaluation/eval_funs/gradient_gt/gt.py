"""Ground truth: adjacency loading and signed targets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch


def load_gt_adjacency(data_dir: Union[str, Path], nodes: Sequence[str],
                      filename: str = "dag_adj_mask.csv") -> np.ndarray:
    """GT adjacency ``A[i, j] = 1`` iff ``i -> j`` (source -> target, model
    node order). The csv stores rows = child, cols = parent."""
    df = pd.read_csv(Path(data_dir) / filename, index_col=0)
    df = df.loc[list(nodes), list(nodes)]
    return df.values.T.astype(int)


def signed_gt_targets(A: np.ndarray) -> Dict[str, np.ndarray]:
    """Signed GT targets (see module docstring).

    Returns dict with ``gate`` (upper-triangle vector), ``gate_matrix``
    (symmetric NxN, zero diagonal), ``order`` (N,), ``ancestor`` (closure).
    """
    A = (np.asarray(A) > 0).astype(int)
    N = len(A)
    R = A.copy()
    for _ in range(N):
        R_new = ((R + R @ A) > 0).astype(int)
        if np.array_equal(R_new, R):
            break
        R = R_new
    adj = ((A + A.T) > 0).astype(float)
    T = (2.0 * adj - 1.0) * (1.0 - np.eye(N))
    iu = np.triu_indices(N, k=1)
    return {"gate": T[iu], "gate_matrix": T,
            "order": (R.sum(1) - R.sum(0)).astype(float), "ancestor": R}


RELATIONS = ("parent", "ancestor", "child", "descendant", "unrelated")


def gt_relation(A: np.ndarray, i: int, j: int, R: Optional[np.ndarray] = None) -> str:
    """GT relation of node ``i`` w.r.t. node ``j`` (one of ``RELATIONS``)."""
    R = signed_gt_targets(A)["ancestor"] if R is None else R
    if A[i, j]:
        return "parent"
    if R[i, j]:
        return "ancestor"
    if A[j, i]:
        return "child"
    if R[j, i]:
        return "descendant"
    return "unrelated"


def gt_topological_order(A: np.ndarray) -> np.ndarray:
    """A topological order of the GT DAG (node indices, roots first).

    Ties are broken by node index (Kahn's algorithm, smallest first).
    """
    A = (np.asarray(A) > 0).astype(int)
    indeg = A.sum(0).copy()
    order, ready = [], sorted(np.flatnonzero(indeg == 0).tolist())
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in np.flatnonzero(A[i]):
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(int(j))
                ready.sort()
    if len(order) != len(A):
        raise ValueError("GT adjacency has a cycle")
    return np.array(order)


def order_rank(scores: np.ndarray) -> np.ndarray:
    """Rank of each node in the score order (0 = first; larger score = earlier)."""
    scores = np.asarray(scores, float)
    rank = np.empty(len(scores), int)
    rank[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return rank


def pair_accuracy(scores: np.ndarray, A: np.ndarray) -> float:
    """Fraction of GT ancestor pairs (i anc j) with i ranked before j."""
    R = signed_gt_targets(A)["ancestor"]
    rk = order_rank(scores)
    i, j = np.nonzero(R)
    return float((rk[i] < rk[j]).mean()) if len(i) else float("nan")
