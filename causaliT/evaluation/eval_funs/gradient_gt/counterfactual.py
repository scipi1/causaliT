"""Counterfactual structural states.

``build_gt_init_checkpoint`` (T4): writes a copy of a checkpoint whose order
scores follow the GT topological order and whose G_S logits encode the GT
skeleton, so training can be restarted AT the ground truth to test whether
the dynamics keep it there.

The T1 / T2 order-loss comparison (forced orders, optional regressor refit)
is not implemented yet; ``StructuralGradientProbe.set_structure`` is the
building block it will use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from .gt import gt_topological_order, load_gt_adjacency

ORDER_KEY = "order_scores"
GATE_KEY = "struct_gate_logits"


def _find_key(state: dict, suffix: str) -> str:
    keys = [k for k in state if k.endswith(suffix)]
    if len(keys) != 1:
        raise KeyError(f"expected exactly one state key ending in {suffix!r}, got {keys}")
    return keys[0]


def gt_order_scores(A: np.ndarray, current: np.ndarray, gap: Optional[float] = None,
                    order: Optional[Sequence[int]] = None) -> np.ndarray:
    """Order scores ranking nodes in the GT topological order.

    Evenly spaced (``gap`` apart; None = median neighbour gap of ``current``),
    same mean as ``current``; larger score = earlier.
    """
    cur = np.asarray(current, float)
    order = gt_topological_order(A) if order is None else np.asarray(order)
    g = float(np.median(np.diff(np.sort(cur)))) if gap is None else float(gap)
    g = g if g > 0 else 1e-2
    N = len(cur)
    vals = g * (np.arange(N)[::-1] - (N - 1) / 2.0) + cur.mean()
    out = np.empty(N)
    out[order] = vals
    return out


def gt_gate_logits(A: np.ndarray, logit: float = 5.0) -> np.ndarray:
    """Symmetric G_S logits: +logit on GT-adjacent pairs, -logit elsewhere."""
    A = np.asarray(A) > 0
    sym = (A | A.T).astype(float)
    L = logit * (2.0 * sym - 1.0)
    np.fill_diagonal(L, -logit)
    return L


def refit_regressors(probe, steps: int = 300, lr: float = 5e-4, batch_size: int = 512,
                     seed: int = 0) -> list:
    """Refit the reconstruction params on the MSE of the CURRENT structural
    forward (forced order / G_S of the probe), with AdamW and fresh moments.

    Uses ``_lean_recon`` (same target layout as training).  The structural
    params are not touched.  Returns the MSE trace (every step).
    """
    m = probe.model
    recon = [p for p in m._reconstruction_params]
    for p in recon:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(recon, lr=lr,
                            weight_decay=float(m.config["training"].get("weight_decay", 0.0)))
    rng = np.random.default_rng(seed)
    dev = probe.device
    trace = []
    try:
        for k in range(steps):
            idx = rng.choice(probe.train_idx, size=batch_size, replace=False)
            S, X = probe.S_all[idx].to(dev), probe.X_all[idx].to(dev)
            if hasattr(m.model, "resample"):
                torch.manual_seed(seed * 100003 + 7000 + k)
                m.model.resample()
            opt.zero_grad(set_to_none=True)
            loss = m._lean_recon(S, X)
            loss.backward()
            opt.step()
            trace.append(loss.item())
    finally:
        for p in recon:
            p.grad = None
            p.requires_grad_(False)
        for p in probe.struct:
            p.grad = None
    return trace


def order_loss_at(probe, orders: dict, A: np.ndarray, gate_adjacency=None,
                  gate_logit: float = 5.0, n_batches: int = 8, batch_size: int = 512,
                  seed: int = 0, refit_steps: int = 0, refit_lr: float = 5e-4):
    """Training order loss at forced orders (T1; T2 with ``gate_adjacency``).

    Each order is imposed with a large score margin and zero Gumbel noise, so
    the tested (hard) order is exactly the forced one.  ``refit_steps`` = 0
    keeps the regressors of the checkpoint (frozen); > 0 refits them on the
    reconstruction MSE under each forced structure first (``refit_regressors``,
    restarted from the checkpoint weights for every order).  All orders use the
    same batches and seeds, so differences are paired.  The probe state
    (scores, G_S, noise, reconstruction weights) is restored afterwards.

    Args:
        probe: ``StructuralGradientProbe``.
        orders: name -> node indices (first = most upstream).
        A: GT adjacency (for the pair accuracy column).
        gate_adjacency: None keeps G_S as trained; a matrix sets G_S to it.

    Returns DataFrame (one row per order) with pair accuracy, pair_mean and
    row_max_rest (mean, sd over batches) and per-batch values in ``per_batch``.
    """
    import pandas as pd
    from .gt import pair_accuracy
    from .pair_terms import aggregate_pair_terms
    oa = probe.model.model.order_attention()
    saved_r = oa.order_scores.detach().clone()
    saved_L = None if oa.struct_gate_logits is None else oa.struct_gate_logits.detach().clone()
    saved_noise = float(oa.noise_scale)
    recon = list(probe.model._reconstruction_params)
    saved_w = [p.detach().clone() for p in recon] if refit_steps > 0 else None
    rows = []
    try:
        probe.set_noise_scale(0.0)
        if gate_adjacency is not None:
            probe.set_structure(gate_adjacency=gate_adjacency, gate_logit=gate_logit)
        for name, order in orders.items():
            probe.set_structure(order=order, gap=1.0)
            r = oa.order_scores.detach().cpu().numpy()
            row = {"order": name, "pair_acc": pair_accuracy(r, A)}
            if refit_steps > 0:
                with torch.no_grad():
                    for p, w in zip(recon, saved_w):
                        p.copy_(w)
                tr = refit_regressors(probe, refit_steps, refit_lr, batch_size, seed)
                row["mse_start"], row["mse_end"] = float(np.mean(tr[:10])), float(np.mean(tr[-20:]))
            pm = probe.pair_matrix(n_batches=n_batches, batch_size=batch_size, seed=seed)
            ag = aggregate_pair_terms(pm["T"], pm["up"])
            row.update(pair_mean=float(ag["pair_mean"].mean()),
                       pair_mean_sd=float(ag["pair_mean"].std()),
                       row_max_rest=float(ag["row_max_rest"].mean()),
                       per_batch=ag["pair_mean"])
            rows.append(row)
    finally:
        with torch.no_grad():
            oa.order_scores.copy_(saved_r)
            if saved_L is not None:
                oa.struct_gate_logits.copy_(saved_L)
            if saved_w is not None:
                for p, w in zip(recon, saved_w):
                    p.copy_(w)
        probe.set_noise_scale(saved_noise)
    return pd.DataFrame(rows).set_index("order")


def build_gt_init_checkpoint(ckpt_in: Union[str, Path], ckpt_out: Union[str, Path],
                             A: Optional[np.ndarray] = None,
                             nodes: Optional[Sequence[str]] = None,
                             order_gap: Optional[float] = None,
                             gate_logit: Optional[float] = 5.0,
                             reset_optimizers: bool = True,
                             resume_phase: Optional[str] = None) -> dict:
    """Copy ``ckpt_in`` with order / G_S set to the ground truth.

    Args:
        A: GT adjacency (source -> target, model node order). None = loaded
            from the checkpoint config's dataset ``dag_adj_mask.csv``.
        nodes: node labels in model order (needed only when A is None;
            default S1..Sn, X1..Xm from the config).
        order_gap: score spacing; None keeps the checkpoint's median gap
            (the trained margin regime).
        gate_logit: |logit| for G_S; None leaves G_S untouched.
        reset_optimizers: drop optimizer / scheduler states so the restart
            does not carry momentum computed at the old structure (weights-only
            start).  Must be False with ``resume_phase``.
        resume_phase: full-state resume (``adaptive_training.resume_from``):
            keep the trainer state (epoch, tau, PhaseController) but set the
            PhaseController to this phase with fresh exit counters, clear the
            STRUCTURAL optimizer moments (last optimizer under gradient
            routing) and drop the checkpoint-callback states (their paths
            belong to the source run).  E.g. ``"reconstruct"`` refits the
            regressors under the forced structure before any structure phase.

    Returns a dict summary (gap used, GT order, keys modified).
    """
    if resume_phase is not None and reset_optimizers:
        raise ValueError("resume_phase needs reset_optimizers=False (full-state resume)")
    ck = torch.load(str(ckpt_in), map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    if A is None:
        cfg = ck["hyper_parameters"]
        if nodes is None:
            e = cfg["experiment"]
            nodes = ([f"S{i}" for i in range(1, int(e["n_source"]) + 1)]
                     + [f"X{i}" for i in range(1, int(e["n_input"]) + 1)])
        d = cfg["data"]
        A = load_gt_adjacency(Path(d["data_root"]) / d["dataset"], nodes)
    rk = _find_key(sd, ORDER_KEY)
    cur = sd[rk].detach().cpu().numpy()
    order = gt_topological_order(A)
    new = gt_order_scores(A, cur, gap=order_gap, order=order)
    sd[rk] = torch.as_tensor(new, dtype=sd[rk].dtype)
    modified = [rk]
    if gate_logit is not None:
        gk = _find_key(sd, GATE_KEY)
        if sd[gk].dim() != 2:
            raise ValueError("GT gate init supports gated (N x N) G_S only")
        sd[gk] = torch.as_tensor(gt_gate_logits(A, gate_logit), dtype=sd[gk].dtype)
        modified.append(gk)
    if reset_optimizers:
        ck.pop("optimizer_states", None)
        ck.pop("lr_schedulers", None)
    if resume_phase is not None:
        cbs = ck.get("callbacks", {})
        pc = cbs.get("PhaseController")
        if pc is None:
            raise KeyError("checkpoint has no PhaseController state (not an adaptive run)")
        pc.update(current_phase=resume_phase, _phase_start_epoch=int(ck["epoch"]) + 1,
                  _phase_best=float("inf"), _plateau_counter=0, _drop_counter=0,
                  _hsic_best=float("inf"), _hsic_plateau_counter=0, _hsic_drop_counter=0)
        ck["callbacks"] = {"PhaseController": pc}
        opts = ck.get("optimizer_states") or []
        if len(opts) > 1:
            opts[-1]["state"] = {}            # fresh Adam moments for order / G_S
        modified.append(f"PhaseController.current_phase={resume_phase}")
    Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, str(ckpt_out))
    gap = float(np.median(np.diff(np.sort(new))))
    return {"gap": gap, "gt_order": order.tolist(), "modified": modified,
            "reset_optimizers": reset_optimizers}
