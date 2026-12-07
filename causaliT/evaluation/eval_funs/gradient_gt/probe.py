"""Trainer-free structural gradient probe (see package docstring)."""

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

    def set_noise_scale(self, noise_scale: float) -> None:
        """Gumbel noise scale of the order sampling (persists for the probe)."""
        self.model.model.order_attention().set_order_temperature(noise_scale=float(noise_scale))

    def set_structure(self, order: Optional[Sequence[int]] = None,
                      gap: Optional[float] = None,
                      gate_adjacency: Optional[np.ndarray] = None,
                      gate_logit: float = 5.0) -> None:
        """Force the structural state (counterfactual probes, GT-init runs).

        Args:
            order: node indices, first = most upstream.  Scores are written as
                evenly spaced values keeping the current mean.
            gap: spacing between consecutive scores; None = the current median
                neighbour gap (same margin regime as the trained model).
            gate_adjacency: symmetric 0/1 (or directed, symmetrised) matrix;
                adjacent pairs get +gate_logit, the rest -gate_logit.
        """
        oa = self.model.model.order_attention()
        with torch.no_grad():
            if order is not None:
                r = oa.order_scores
                cur = r.detach().cpu().numpy()
                g = float(np.median(np.diff(np.sort(cur)))) if gap is None else float(gap)
                g = g if g > 0 else 1e-2
                N = len(cur)
                vals = g * (np.arange(N)[::-1] - (N - 1) / 2.0) + cur.mean()
                new = np.empty(N)
                new[np.asarray(order)] = vals
                r.copy_(torch.as_tensor(new, dtype=r.dtype))
            if gate_adjacency is not None:
                L = oa.struct_gate_logits
                if L is None or L.dim() != 2:
                    raise ValueError("set_structure supports gated (N x N) G_S only")
                Ad = (np.asarray(gate_adjacency) > 0)
                sym = (Ad | Ad.T).astype(float)
                vals = gate_logit * (2.0 * sym - 1.0)
                L.copy_(torch.as_tensor(vals, dtype=L.dtype))

    def _with_aggregation(self, aggregation: Optional[str]):
        """Context manager: temporarily set ``anti_adjacency.aggregation``."""
        import contextlib
        import dataclasses

        @contextlib.contextmanager
        def ctx():
            m = self.model
            saved = m.anti_adjacency
            if aggregation is not None:
                m.anti_adjacency = dataclasses.replace(saved, aggregation=aggregation)
            try:
                yield
            finally:
                m.anti_adjacency = saved
        return ctx()

    def pair_matrix(self, n_batches: int = 8, batch_size: int = 512,
                    seed: int = 0) -> Dict[str, np.ndarray]:
        """Per-pair order-loss terms of the structural forward, per batch.

        Captures the arguments of ``anti_adjacency_loss`` during ``_step`` and
        recomputes the per-pair terms exactly as the loss does:
        ``T[b, t, s] = transform(HSIC(x_s, r_t) / nu[t, s])`` (residual t
        tested against source s), together with the hard order support
        ``up[b, t, s] = 1`` iff s is upstream of t in that batch's forward.

        Returns dict with ``T`` and ``up`` of shape (n_batches, N, N).
        Use :func:`aggregate_pair_terms` to get pair_mean / row_max_rest.
        """
        import causaliT.training.forecasters.attention_selector_forecaster as F
        from causaliT.training.structural_losses.independence import _transform
        from causaliT.utils.hsic_utils import hsic_cross_per_pair, hsic_permutation_null_matrix

        if 2 * batch_size > len(self.train_idx):
            raise ValueError("2 * batch_size exceeds the number of samples")
        m = self.model
        orig = F.anti_adjacency_loss
        captured = {}

        def spy(target, r_c, M, pi, cfg, kernel, **kw):
            captured.update(target=target.detach(), r_c=r_c.detach(), M=M.detach(),
                            cfg=cfg, kernel=kernel, nu_global=kw.get("nu_global", 1.0))
            return orig(target, r_c, M, pi, cfg, kernel, **kw)

        rng = np.random.default_rng(seed)
        dev = self.device
        Ts, Us = [], []
        F.anti_adjacency_loss = spy
        try:
            for k in range(n_batches):
                idx = rng.choice(self.train_idx, size=2 * batch_size, replace=False)
                a, b = idx[:batch_size], idx[batch_size:]
                main = (self.S_all[a].to(dev), self.X_all[a].to(dev))
                xfit = (self.S_all[b].to(dev), self.X_all[b].to(dev))
                if hasattr(m.model, "resample"):
                    torch.manual_seed(seed * 100003 + 1000 + k)
                    m.model.resample()
                m.set_structural_grad("hsic_unrolled")
                m._joint_struct_loader = [xfit]
                m._joint_struct_iter = None
                torch.manual_seed(seed * 100003 + 2000 + k)
                captured.clear()
                m._step(main, stage="train")
                if not captured:
                    raise RuntimeError("anti_adjacency_loss not called: order loss off?")
                c, kern = captured["cfg"], captured["kernel"]
                with torch.no_grad():
                    H = torch.nan_to_num(hsic_cross_per_pair(
                        captured["target"], captured["r_c"], **kern.pair_kwargs())[1])
                    if c.null == "per_pair" and kern.mode == "biased":
                        nu = hsic_permutation_null_matrix(
                            captured["target"], captured["r_c"],
                            **kern.null_kwargs()).clamp_min(1e-12)
                    elif c.null == "per_pair":
                        nu = torch.ones_like(H)
                    else:
                        nu = torch.full_like(H, float(captured["nu_global"]))
                    # H[t, s] = HSIC(x_s, r_t): residual-by-source layout.
                    T = _transform(H / nu, c.eps, c.transform)
                    up = (captured["M"].T > 0.5).to(T.dtype)   # up[t, s]: s before t
                    up = up * (1 - torch.eye(len(up), device=up.device, dtype=up.dtype))
                Ts.append(T.cpu().numpy())
                Us.append(up.cpu().numpy())
        finally:
            F.anti_adjacency_loss = orig
        return {"T": np.stack(Ts), "up": np.stack(Us)}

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

    def _paths(self, main, xfit, seed: int) -> Dict[str, List[torch.Tensor]]:
        """Unrolled HSIC gradient split into weight (through the order mask M,
        residual HSIC detached) and residual (M detached) paths.

        A flow with both order paths live and the path split on is installed
        for the probe, so the split exists even for runs trained with a
        detached weight or residual path.  The run's flow is restored after.
        """
        import dataclasses
        m = self.model
        saved = m.gradient_flow
        detach = {g: frozenset(c - {"order_loss.weight", "structural_forward"})
                  for g, c in saved.detach.items()}
        m.set_gradient_flow(dataclasses.replace(
            saved, detach={g: c for g, c in detach.items() if c},
            path_combine="protect_weight"))
        try:
            m.set_structural_grad("hsic_unrolled")
            m._joint_struct_loader = [xfit]
            m._joint_struct_iter = None
            torch.manual_seed(seed)
            m._step(main, stage="train")
            g_w, g_r = m._darts_second_order_grads(xfit[0], xfit[1], self.struct, paths=True)
        finally:
            m.set_gradient_flow(saved)
        scale = m.lambda_hsic * (1.0 - m.lambda_struct_recon)
        z = lambda g, p: torch.zeros_like(p) if g is None else scale * g.detach().clone()
        return {"weight": [z(g, p) for g, p in zip(g_w, self.struct)],
                "residual": [z(g, p) for g, p in zip(g_r, self.struct)]}

    def path_gradient(self, n_batches: int = 8, batch_size: int = 512,
                      seed: int = 0) -> Dict[str, StructGradResult]:
        """Weight / residual path gradients plus the two surgery variants.

        Returns dict with keys:
          * ``weight``, ``residual``: the two unrolled paths (mean over batches)
          * ``surgery_global``: weight + protect_weight(weight, residual) per
            parameter tensor (as ``_bi_level_step`` does in training)
          * ``surgery_node``: same projection applied per entry (per node for
            ``order_scores``), i.e. only conflicting entries are corrected
        Surgery is applied per batch, then averaged (as in training).
        """
        from causaliT.training.forecaster_utils.order_path_training import protect_weight
        if 2 * batch_size > len(self.train_idx):
            raise ValueError("2 * batch_size exceeds the number of samples")
        rng = np.random.default_rng(seed)
        dev = self.device
        keys = ("weight", "residual", "surgery_global", "surgery_node")
        per = {k: [[] for _ in self.struct] for k in keys}
        for k in range(n_batches):
            idx = rng.choice(self.train_idx, size=2 * batch_size, replace=False)
            a, b = idx[:batch_size], idx[batch_size:]
            main = (self.S_all[a].to(dev), self.X_all[a].to(dev))
            xfit = (self.S_all[b].to(dev), self.X_all[b].to(dev))
            if hasattr(self.model.model, "resample"):
                torch.manual_seed(seed * 100003 + 1000 + k)
                self.model.model.resample()
            out = self._paths(main, xfit, seed * 100003 + 2000 + k)
            for i, (gw, gr) in enumerate(zip(out["weight"], out["residual"])):
                # Per entry: residual component opposing the weight is removed
                # (for a scalar entry this zeroes the residual when signs differ).
                node = torch.where(gw * gr < 0, torch.zeros_like(gr), gr)
                for key, g in (("weight", gw), ("residual", gr),
                               ("surgery_global", gw + protect_weight(gw, gr)),
                               ("surgery_node", gw + node)):
                    per[key][i].append(g.cpu().numpy())
        values = {n: p.detach().cpu().numpy() for n, p in zip(self.names, self.struct)}
        res = {}
        for key in keys:
            pb = {n: np.stack(v) for n, v in zip(self.names, per[key])}
            res[key] = StructGradResult(
                grads={n: v.mean(0) for n, v in pb.items()}, values=values, per_batch=pb,
                meta={"mode": f"paths:{key}", "tau": self.tau, "eta": self.eta,
                      "n_batches": n_batches, "batch_size": batch_size,
                      "ckpt": str(self.ckpt_path)})
        return res

    def gradient(self, mode: str = "hsic_unrolled", n_batches: int = 8,
                 batch_size: int = 512, seed: int = 0,
                 aggregation: Optional[str] = None) -> StructGradResult:
        """Mean structural gradient over ``n_batches`` paired (main, fit) batches.

        Args:
            mode: ``hsic_unrolled`` (DARTS second order, as in training) or
                ``hsic`` (first-order structural loss).
            n_batches: number of batches averaged.
            batch_size: size of each of the two batches (main, fit).
            seed: RNG seed (batch draw, noise resample, forward noise).
            aggregation: override ``anti_adjacency_aggregation`` for the probe
                (``pair_mean`` | ``row_max_rest``); None = as trained.
        """
        with self._with_aggregation(aggregation):
            res = self._gradient(mode, n_batches, batch_size, seed)
        res.meta["aggregation"] = aggregation or self.model.anti_adjacency.aggregation
        return res

    def _gradient(self, mode, n_batches, batch_size, seed) -> StructGradResult:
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
