"""
Structural gradient probe and gradient-GT alignment.

Computes, OUTSIDE a Lightning ``Trainer``, the gradient the structure phase
would apply to the structural parameters (``order_scores``,
``struct_gate_logits``, ...) of a trained ``AttentionSelectorForecaster``
checkpoint, and measures whether it pushes towards the ground-truth DAG.

Alignment convention: ``cos(-g, t)`` with signed targets ``t``
  * gates (symmetric logits, upper triangle read): +1 adjacent pair, -1 otherwise
  * order scores (larger = earlier): ``#descendants - #ancestors`` per node,
    i.e. the direction raising every ancestor above its descendants.
+1 = the descent step moves exactly towards the GT, -1 = exactly away.

Usage:
    >>> probe = StructuralGradientProbe(ckpt_path, tau=27.0)
    >>> res = probe.gradient(mode="hsic_unrolled", n_batches=8)
    >>> A = load_gt_adjacency(data_dir, probe.node_names())
    >>> summary, per_node = gradient_gt_alignment(res.grads, A, n_source=2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

MODES = ("hsic_unrolled", "hsic")


@dataclass
class StructGradResult:
    """Mean structural gradient over the probed batches.

    Attributes:
        grads:  short param name -> mean gradient (numpy).
        values: short param name -> parameter value (numpy).
        per_batch: short param name -> (n_batches, *shape) gradients.
        meta:   mode, tau, inner lr (eta), batches, batch size, checkpoint.
    """
    grads: Dict[str, np.ndarray]
    values: Dict[str, np.ndarray]
    per_batch: Dict[str, np.ndarray]
    meta: Dict = field(default_factory=dict)


def _ckpt_recon_lr(ckpt_path: Union[str, Path]) -> Optional[float]:
    """Live lr of the first (reconstruction) optimizer stored in a checkpoint."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    states = ck.get("optimizer_states") or []
    try:
        return float(states[0]["param_groups"][0]["lr"])
    except (IndexError, KeyError, TypeError):
        return None


class StructuralGradientProbe:
    """Loads a checkpoint in the structure-phase state and probes its
    structural gradient without a ``Trainer``.

    The state mirrors ``PhaseController._apply_phase('structure')``: recon
    params frozen, structural params trainable, BKD off, stage policy
    ``structure`` (hard gate sampling, hard_st order sampling).

    Args:
        ckpt_path: Lightning checkpoint of an ``AttentionSelectorForecaster``.
        tau: Sinkhorn temperature at the probed epoch (NOT in the checkpoint:
            take it from the ``order_tau`` log). None = keep the init value.
        device: torch device (default: cuda if available).
        data: optional ``(S_all, X_all)``; default loads the config dataset.
        train_idx: sample indices to draw batches from (default: all).
        inner_lr: virtual-refit step of ``hsic_unrolled``. None = config value,
            ``recon_live`` resolved to the recon optimizer lr saved in the
            checkpoint (fallback ``training.lr``). Needed because the live lr
            is otherwise read from ``self.optimizers()`` (requires a Trainer).
    """

    def __init__(self, ckpt_path, tau: Optional[float] = None, device=None,
                 data: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                 train_idx: Optional[np.ndarray] = None,
                 inner_lr: Optional[float] = None):
        from causaliT.training.forecasters.attention_selector_forecaster import (
            AttentionSelectorForecaster)

        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model = AttentionSelectorForecaster.load_from_checkpoint(
            str(self.ckpt_path), map_location=self.device).to(self.device)
        self.config = self.model.config
        self.tau = tau
        self.eta = self._resolve_inner_lr(inner_lr)

        if data is None:
            dcfg = self.config["data"]
            fname = dcfg.get("filename_input") or "ds.npz"
            d = np.load(Path(dcfg["data_root"]) / dcfg["dataset"] / fname)
            data = (torch.tensor(d["s"], dtype=torch.float32),
                    torch.tensor(d["x"], dtype=torch.float32))
        self.S_all, self.X_all = data
        self.train_idx = (np.arange(len(self.S_all)) if train_idx is None
                          else np.asarray(train_idx))
        self._set_structure_state()

    def _resolve_inner_lr(self, inner_lr: Optional[float]) -> float:
        if inner_lr is not None:
            return float(inner_lr)
        mode = self.model._unrolled_inner_lr
        if mode == "recon_live":
            lr = _ckpt_recon_lr(self.ckpt_path)
            return float(self.config["training"]["lr"]) if lr is None else lr
        if mode == "recon":
            return float(self.config["training"]["lr"])
        return float(mode)

    def _set_structure_state(self) -> None:
        m = self.model
        m.train()
        self.struct = list(m._structural_params)
        for p in m._reconstruction_params:
            p.requires_grad_(False)
        for p in self.struct:
            p.requires_grad_(True)
        for mod in m.model.modules():
            if hasattr(mod, "set_bkd_phase_active"):
                mod.set_bkd_phase_active(False)
        m.model.set_stage_policy("structure", gate_sampling="hard", order_sampling="hard_st")
        if self.tau is not None:
            m.model.set_order_temperature(tau=float(self.tau))
        # Float inner lr: _unrolled_eta() never calls self.optimizers().
        m._unrolled_inner_lr = self.eta
        ids = {id(p) for p in self.struct}
        self.names = [n.split(".")[-1] for n, p in m.named_parameters() if id(p) in ids]

    def node_names(self) -> List[str]:
        """Node labels S1..Sn, X1..Xm in model order (from the config)."""
        e = self.config["experiment"]
        return ([f"S{i}" for i in range(1, int(e["n_source"]) + 1)]
                + [f"X{i}" for i in range(1, int(e["n_input"]) + 1)])

    def _one(self, mode: str, main, xfit, seed: int) -> List[torch.Tensor]:
        m = self.model
        m.set_structural_grad(mode)
        m._joint_struct_loader = [xfit]
        m._joint_struct_iter = None
        torch.manual_seed(seed)
        m._step(main, stage="train")
        for p in self.struct:
            p.grad = None
        if mode == "hsic_unrolled":
            m._bi_level_step(xfit)
            return [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
                    for p in self.struct]
        g = torch.autograd.grad(m._last_loss_components["loss_structural"], self.struct,
                                allow_unused=True)
        return [torch.zeros_like(p) if x is None else x.detach().clone()
                for x, p in zip(g, self.struct)]

    def gradient(self, mode: str = "hsic_unrolled", n_batches: int = 8,
                 batch_size: int = 512, seed: int = 0) -> StructGradResult:
        """Mean structural gradient over ``n_batches`` paired (main, fit) batches.

        Args:
            mode: ``hsic_unrolled`` (DARTS second order, as in training) or
                ``hsic`` (first-order structural loss).
            n_batches: number of batches averaged.
            batch_size: size of each of the two batches (main, fit).
            seed: RNG seed (batch draw, noise resample, forward noise).
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if 2 * batch_size > len(self.train_idx):
            raise ValueError("2 * batch_size exceeds the number of samples")
        rng = np.random.default_rng(seed)
        dev = self.device
        per = [[] for _ in self.struct]
        for k in range(n_batches):
            idx = rng.choice(self.train_idx, size=2 * batch_size, replace=False)
            a, b = idx[:batch_size], idx[batch_size:]
            main = (self.S_all[a].to(dev), self.X_all[a].to(dev))
            xfit = (self.S_all[b].to(dev), self.X_all[b].to(dev))
            if hasattr(self.model.model, "resample"):
                torch.manual_seed(seed * 100003 + 1000 + k)
                self.model.model.resample()
            for i, g in enumerate(self._one(mode, main, xfit, seed * 100003 + 2000 + k)):
                per[i].append(g.cpu().numpy())
        per_batch = {n: np.stack(v) for n, v in zip(self.names, per)}
        return StructGradResult(
            grads={n: v.mean(0) for n, v in per_batch.items()},
            values={n: p.detach().cpu().numpy() for n, p in zip(self.names, self.struct)},
            per_batch=per_batch,
            meta={"mode": mode, "tau": self.tau, "eta": self.eta, "n_batches": n_batches,
                  "batch_size": batch_size, "ckpt": str(self.ckpt_path)},
        )


# -- ground truth and alignment ------------------------------------------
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
