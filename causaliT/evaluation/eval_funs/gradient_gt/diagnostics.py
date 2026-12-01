"""Pure diagnostics on cached gradients / parameter values / logs.

All functions take numpy arrays or DataFrames and return DataFrames, so they
work on cached results without loading any model.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .gt import gt_relation, order_rank, signed_gt_targets
from .probe import StructGradResult


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _upper(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M)
    return M[np.triu_indices(M.shape[-1], k=1)] if M.ndim == 2 else M


def gradient_magnitude(results: Mapping[str, StructGradResult]) -> pd.DataFrame:
    """Gradient norms, batch consistency and G_S saturation per checkpoint.

    batch consistency = |mean over batches| / mean |per batch| (1 = all agree).
    Also: logit range, mean sigmoid slope p(1-p) (gradient attenuation), open
    pairs and, vs the previous checkpoint, toggled pairs and max |dlogit|.
    """
    rows, prev = [], None
    for k, r in results.items():
        row = {"ckpt": k, "epoch": r.meta.get("epoch")}
        for name, short in (("order_scores", "order"), ("struct_gate_logits", "gate")):
            if name not in r.per_batch:
                continue
            pb = r.per_batch[name]
            if pb.ndim == 3:
                iu = np.triu_indices(pb.shape[-1], k=1)
                pb = pb[:, iu[0], iu[1]]
            pb = pb.reshape(len(pb), -1)
            row[f"|g_{short}|"] = float(np.linalg.norm(pb.mean(0)))
            row[f"{short}_consistency"] = float(
                np.linalg.norm(pb.mean(0)) / max(np.linalg.norm(pb, axis=1).mean(), 1e-30))
        if "|g_order|" in row and "|g_gate|" in row:
            row["gate/order ratio"] = row["|g_gate|"] / max(row["|g_order|"], 1e-30)
        if "struct_gate_logits" in r.values:
            L = _upper(r.values["struct_gate_logits"])
            p = _sig(L)
            row.update(logit_min=float(L.min()), logit_max=float(L.max()),
                       sigmoid_slope_mean=float((p * (1 - p)).mean()),
                       open_pairs=int((p > 0.5).sum()), n_pairs=int(len(p)))
            if prev is not None:
                row["toggled_vs_prev"] = int(((_sig(prev) > 0.5) != (p > 0.5)).sum())
                row["max_|dlogit|_vs_prev"] = float(np.abs(L - prev).max())
            prev = L
        rows.append(row)
    return pd.DataFrame(rows).set_index("ckpt")


def order_trades(scores: Mapping[str, np.ndarray], A: np.ndarray,
                 nodes: Sequence[str]) -> pd.DataFrame:
    """Upstream sets gained / lost by every node that changed rank between
    consecutive checkpoints, labelled by GT relation w.r.t. the moved node.

    With G_S fully open the upstream set is the conditioning set: a node moving
    downstream buys inputs (``net_inputs`` > 0).
    """
    R = signed_gt_targets(A)["ancestor"]
    keys = list(scores)
    rank = {k: order_rank(scores[k]) for k in keys}
    N = len(nodes)
    rows = []
    for a, b in zip(keys[:-1], keys[1:]):
        for j in range(N):
            if rank[a][j] == rank[b][j]:
                continue
            upa = {i for i in range(N) if rank[a][i] < rank[a][j]}
            upb = {i for i in range(N) if rank[b][i] < rank[b][j]}

            def lab(S, rk):
                return ", ".join(f"{nodes[i]}({gt_relation(A, i, j, R)})"
                                 for i in sorted(S, key=lambda i: rk[i]))
            rows.append({
                "step": f"{a}->{b}", "node": nodes[j], "rank": f"{rank[a][j]}->{rank[b][j]}",
                "net_inputs": len(upb) - len(upa),
                "parents_up": f"{int(sum(A[i, j] for i in upa))}->{int(sum(A[i, j] for i in upb))}"
                              f"/{int(A[:, j].sum())}",
                "desc_up": f"{int(sum(R[j, i] for i in upa))}->{int(sum(R[j, i] for i in upb))}",
                "gained": lab(upb - upa, rank[b]), "lost": lab(upa - upb, rank[a])})
    return pd.DataFrame(rows)


def trade_summary(scores: Mapping[str, np.ndarray], A: np.ndarray) -> pd.DataFrame:
    """Counts of gained / lost upstream nodes by GT relation, per step."""
    R = signed_gt_targets(A)["ancestor"]
    keys = list(scores)
    rank = {k: order_rank(scores[k]) for k in keys}
    N = len(A)
    rec = []
    for a, b in zip(keys[:-1], keys[1:]):
        for j in range(N):
            for i in range(N):
                if i == j:
                    continue
                ua, ub = rank[a][i] < rank[a][j], rank[b][i] < rank[b][j]
                if ua != ub:
                    rec.append({"step": f"{a}->{b}", "change": "gained" if ub else "lost",
                                "rel": gt_relation(A, i, j, R)})
    if not rec:
        return pd.DataFrame()
    return pd.DataFrame(rec).value_counts().unstack(fill_value=0)


def pair_status(scores: Mapping[str, np.ndarray], A: np.ndarray, nodes: Sequence[str],
                gate_logits: Optional[Mapping[str, np.ndarray]] = None) -> pd.DataFrame:
    """Per ordered pair (i upstream candidate of j): GT relation, upstream and
    G_S-selected status at each checkpoint, and order flips between
    consecutive checkpoints."""
    R = signed_gt_targets(A)["ancestor"]
    keys = list(scores)
    rank = {k: order_rank(scores[k]) for k in keys}
    sel = {}
    for k, L in (gate_logits or {}).items():
        L = np.asarray(L)
        if L.ndim == 2:
            P = np.triu(_sig(L), 1)
            sel[k] = (P + P.T) > 0.5
    N = len(nodes)
    rows = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            r = {"i": nodes[i], "j": nodes[j], "rel": gt_relation(A, i, j, R)}
            for k in keys:
                r[f"up_{k}"] = int(rank[k][i] < rank[k][j])
                if k in sel:
                    r[f"sel_{k}"] = int(sel[k][i, j])
            for a, b in zip(keys[:-1], keys[1:]):
                r[f"flip_{a}{b}"] = r[f"up_{a}"] != r[f"up_{b}"]
            rows.append(r)
    return pd.DataFrame(rows)


def flip_rates(status: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Among pairs upstream at ``a``: fraction flipped by ``b``, by selection
    status at ``a`` (if available) and GT relation."""
    up = status[status[f"up_{a}"] == 1]
    by = ([f"sel_{a}"] if f"sel_{a}" in status else []) + ["rel"]
    return up.groupby(by)[f"flip_{a}{b}"].agg(["mean", "sum", "count"])


def node_attribution(order_err: pd.DataFrame, per_node: Optional[pd.DataFrame] = None
                     ) -> pd.DataFrame:
    """Per-node change of |order error| between consecutive checkpoints.

    Args:
        order_err: index = node, columns = checkpoints (logged order error).
        per_node: optional long table (node, ckpt, <alignment columns>) from
            ``gradient_gt_alignment`` to append per checkpoint.
    ``improve_<a>_to_<b>`` > 0: |error| decreased; ``degrade_..`` > 0: increased.
    """
    keys = list(order_err.columns)
    out = pd.DataFrame(index=order_err.index)
    for a, b in zip(keys[:-1], keys[1:]):
        d = order_err[b].abs() - order_err[a].abs()
        out[f"improve_{a}_to_{b}"] = -d
        out[f"degrade_{a}_to_{b}"] = d
    if per_node is not None:
        cols = [c for c in per_node.columns if c not in ("node", "ckpt")]
        piv = per_node.pivot(index="node", columns="ckpt", values=cols)
        for c in cols:
            for k in keys:
                if (c, k) in piv:
                    out[f"{c}_{k}"] = piv[(c, k)].reindex(out.index)
    return out


def select_peak_checkpoints(metric: pd.Series, ckpt_epochs: Sequence[int],
                            smooth: int = 5, drop: float = 0.02,
                            maximize: bool = True) -> Dict[str, int]:
    """A (before, improving), B (checkpoint closest to the smoothed peak),
    C (first checkpoint after B whose smoothed metric is >= ``drop`` worse).

    Args:
        metric: per-epoch values indexed by epoch.
        ckpt_epochs: epochs with a saved checkpoint.
    """
    m = metric.dropna()
    s = m if maximize else -m
    ms = s.rolling(smooth, center=True, min_periods=1).mean()
    peak = int(ms.idxmax())
    ck = np.array(sorted(ckpt_epochs))
    B = int(ck[np.argmin(np.abs(ck - peak))])
    before = [e for e in ck if e < B and ms.get(e, np.nan) < ms[B]]
    after = [e for e in ck if e > B and ms.get(e, np.inf) <= ms[B] - drop]
    return {"A": int(before[-1]) if before else int(ck[0]), "B": B,
            "C": int(after[0]) if after else int(ck[-1])}
