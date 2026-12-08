"""
Epoch-level aggregation of the order HSIC objective (``aggregate_minibatches``).

Per epoch (``begin``), with the hard order and bandwidths FIXED for the epoch:
    1. RFF features of the whole cross-fit fold B (one detached pass),
    2. global cross-covariances C, HSIC H = ||C||^2 and nulls nu,
    3. global objective L(H) (same formula as ``anti_adjacency_loss`` /
       ``joint_nd_loss``) and its frozen coefficients a = dL/dH (autograd).
Per step (``step_loss``): surrogate (see ``utils.hsic_rff.surrogate``) whose
gradient w.r.t. the residuals estimates grad L without minibatch bias.  The
returned loss VALUE equals the global L (logging); its gradient is the
surrogate's (+ the order-mask path with H frozen when M is not detached).

Supported: anti_adjacency_mode=causal_only, nd=hard, null per_pair|global,
transform linear|log_ratio, ratio floor/cap, terms causal|both, test
pairwise|joint (joint requires gradient_flow.detach
{order_scores: [order_loss.weight]}).  Gradient-flow cuts are applied by the
model before the aggregator is called (the residuals / M arrive cut).
"""

from typing import Any, Dict, Optional

import torch

from causaliT.training.structural_losses.independence import row_max_rest_mean
from causaliT.utils.hsic_bandwidth_logging import report_residual_bandwidth

from causaliT.utils.hsic_rff import (
    DEFAULT_MULTIPLIERS, MultiscaleRFF, cross_covariance, hsic_and_null,
    median_bandwidths, surrogate,
)


def _transform(ratio, eps, transform):
    return ratio if transform == "linear" else torch.log(eps + ratio)


def pairwise_objective(H, nu, M, cfg):
    """Order objective of ``anti_adjacency_loss`` from a GIVEN H (all-kept,
    pi = 1, support=order).  ``H[t, s] = HSIC(x_s, r_t)``, ``M[i, j] = 1``
    iff i before j.  Differentiable in H and M."""
    N = M.shape[0]
    off = 1.0 - torch.eye(N, device=M.device, dtype=M.dtype)
    triu = torch.triu(off, diagonal=1).bool()
    R = H / nu.clamp_min(1e-12)                       # R[t, s]
    rc = R.transpose(0, 1)                            # rc[i, j] = R[j, i]
    Cd, Ad = M * rc, M * R
    C = (Cd + Cd.transpose(0, 1)).clamp_min(0.0)
    A = (Ad + Ad.transpose(0, 1)).clamp_min(0.0)
    if cfg.ratio_floor:
        C = C.clamp_min(1.0)
    if cfg.ratio_cap is not None:
        A = A.clamp_max(cfg.ratio_cap)
    loss = _transform(C, cfg.eps, cfg.transform)[triu].mean()
    if cfg.aggregation == "row_max_rest":
        loss = row_max_rest_mean(_transform(C, cfg.eps, cfg.transform),
                                 (M.detach().T > 0.5) & off.bool())
    if cfg.terms != "causal":
        loss = loss - cfg.lam * _transform(A, cfg.eps, cfg.transform)[triu].mean()
    return loss, C[triu], A[triu]


def joint_objective(T, nu, valid, cfg):
    """``joint_nd_loss`` from GIVEN per-node joint HSIC ``T`` and nulls."""
    ratio = T / nu.clamp_min(1e-12)
    if cfg.ratio_floor:
        ratio = ratio.clamp_min(1.0)
    term = _transform(ratio.clamp_min(0.0), cfg.eps, cfg.transform)
    return (valid * term).sum() / valid.sum().clamp_min(1.0), ratio


class EpochHSICAggregator:
    """Frozen per-epoch global statistics + per-step surrogate."""

    def __init__(self, cfg, opts: Dict[str, Any], features=None):
        self.features = features
        self.cfg = cfg
        self.multipliers = tuple(opts.get("bandwidth_multipliers", DEFAULT_MULTIPLIERS))
        self.dim_per_scale = int(opts.get("rff_dim_per_scale", 32))
        self.seed = int(opts.get("seed", 0))
        self.null = cfg.null
        self.rff: Optional[MultiscaleRFF] = None
        self.state: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    def _rff_for(self, N, device, dtype):
        if self.features is not None:
            self.rff = self.features
            return self.rff
        if self.rff is None or self.rff.omega.shape[0] != 2 * N:
            # Independent draws for sources (rows :N) and residuals (N:).
            self.rff = MultiscaleRFF(2 * N, self.dim_per_scale, self.multipliers,
                                     self.seed, set_dim=N, device=device, dtype=dtype)
        return self.rff

    def _src_feats(self, x, st):
        if self.cfg.test == "joint":
            return self.rff.set_features(x, st["sig_src"], st["W"])
        return self.rff.features(x, st["sig_src"], offset=0)

    def _res_feats(self, r, st):
        if (self.features is not None and "feature_version" in st
                and st["feature_version"] != int(self.features.version)):
            raise RuntimeError("Stale HSIC cache after structural feature update.")
        return self.rff.features(r, st["sig_res"], offset=r.shape[1])

    @property
    def active(self) -> bool:
        return self.state is not None

    def clear(self) -> None:
        self.state = None

    # ------------------------------------------------------------------
    @torch.no_grad()
    def begin(self, target: torch.Tensor, residuals: torch.Tensor,
              M_hard: torch.Tensor, sigmas=None) -> Dict[str, Any]:
        """Freeze the epoch statistics from the WHOLE fold.

        Args:
            target, residuals: ``(n, N)`` node values / causal residuals of
                the detached global pass (epoch order, structural policy).
            M_hard: ``(N, N)`` epoch hard order, ``M[i, j] = 1`` iff i before j.
            sigmas: optional frozen ``(sig_src, sig_res)``; default median
                heuristic per variable on the fold.
        Returns detached logging stats.
        """
        n, N = target.shape
        self._rff_for(N, target.device, target.dtype)
        if self.features is not None and bool(self.features.initialized):
            sigmas = (self.features.sigma[:N], self.features.sigma[N:])
        if sigmas is None:
            sig_src, sig_res = median_bandwidths(target), median_bandwidths(residuals)
            for j, value in enumerate(sig_res):
                report_residual_bandwidth(value, j, "aggregation")
        else:
            sig_src = torch.as_tensor(sigmas[0]).to(target).expand(N).clone()
            sig_res = torch.as_tensor(sigmas[1]).to(target).expand(N).clone()
        M_hard = M_hard.detach().to(target)
        off = 1.0 - torch.eye(N, device=target.device, dtype=target.dtype)
        st = {"sig_src": sig_src, "sig_res": sig_res, "M": M_hard, "n": n,
              "W": M_hard.transpose(0, 1) * off}       # W[t, s]: s before t
        joint = self.cfg.test == "joint"
        phi = self._src_feats(target, st)
        z = self._res_feats(residuals, st)
        C, mu_x, tr_x, tr_r = cross_covariance(phi, z, paired=joint)
        H, nu = hsic_and_null(C, tr_x, tr_r, n, paired=joint)
        # joint_nd_loss always uses the per-node null (cfg.null unused).
        if self.null == "global" and not joint:
            nu = torch.full_like(nu, float(nu.mean()))
        st.update(C=C, mu_x=mu_x, H=H, nu=nu.clamp_min(1e-12))
        with torch.enable_grad():
            Hg = H.clone().requires_grad_(True)
            if joint:
                valid = (st["W"].sum(1) > 0.5).to(H)
                L, ratio = joint_objective(Hg, st["nu"], valid, self.cfg)
                st["valid"] = valid
            else:
                L, _, _ = pairwise_objective(Hg, st["nu"], M_hard, self.cfg)
            (coef,) = torch.autograd.grad(L, Hg)
        st.update(coef=coef.detach(), L=L.detach(),
                  feature_version=int(self.features.version) if self.features is not None else None)
        self.state = st
        return self.stats()

    # ------------------------------------------------------------------
    def step_loss(self, x: torch.Tensor, r: torch.Tensor,
                  M: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Per-step structural loss: value = global L; gradient = surrogate
        (residual path) + order-mask path with H frozen (pairwise, when
        ``M`` carries a gradient)."""
        st = self.state
        if st is None:
            raise RuntimeError("EpochHSICAggregator.begin was not called.")
        joint = self.cfg.test == "joint"
        with torch.no_grad():
            phi_c = self._src_feats(x, st) - st["mu_x"]
        sur = surrogate(st["C"], st["coef"], phi_c, self._res_feats(r, st), paired=joint)
        loss = st["L"].to(sur) + (sur - sur.detach())
        if M is not None and M.requires_grad and not joint:
            L_M, _, _ = pairwise_objective(st["H"], st["nu"], M, self.cfg)
            loss = loss + (L_M - L_M.detach())
        return loss

    def step_paths(self, x: torch.Tensor, r: torch.Tensor,
                   M: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Path split of :meth:`step_loss` for order-path surgery.

        Same keys as ``anti_adjacency_loss(surgery=True)``; every value
        equals the global L, only the gradients differ:

        * ``c_residual``: surrogate (residual path, M not used);
        * ``c_weight``:   order-mask path with the epoch H frozen;
        * ``c_path``:     their sum (= :meth:`step_loss` when M has a grad).

        Pairwise test only (the joint test requires a detached mask).
        """
        st = self.state
        if st is None:
            raise RuntimeError("EpochHSICAggregator.begin was not called.")
        if self.cfg.test == "joint":
            raise ValueError("Order-path surgery with aggregation requires test=pairwise.")
        with torch.no_grad():
            phi_c = self._src_feats(x, st) - st["mu_x"]
        sur = surrogate(st["C"], st["coef"], phi_c, self._res_feats(r, st))
        L = st["L"].to(sur)
        L_M, _, _ = pairwise_objective(st["H"], st["nu"], M, self.cfg)
        residual = L + (sur - sur.detach())
        weight = L + (L_M - L_M.detach())
        path = L + (sur - sur.detach()) + (L_M - L_M.detach())
        return {"c_path": path, "c_weight": weight, "c_residual": residual}

    @torch.no_grad()
    def stats(self) -> Dict[str, Any]:
        """Detached stats with the keys of ``anti_adjacency_loss``."""
        st = self.state
        if self.cfg.test == "joint":
            ratio = st["H"] / st["nu"]
            v = st["valid"]
            rows = torch.where(v > 0, _transform(ratio.clamp_min(0.0), self.cfg.eps,
                                                  self.cfg.transform),
                               torch.zeros_like(ratio))
            C_mean, A_mean, c_pairs, a_pairs = (
                float((v * ratio).sum() / v.sum().clamp_min(1.0)), 0.0, float(v.sum()), 0.0)
        else:
            _, C, A = pairwise_objective(st["H"], st["nu"], st["M"], self.cfg)
            R = st["H"] / st["nu"]
            off = 1.0 - torch.eye(R.shape[0], device=R.device, dtype=R.dtype)
            rows = (st["M"].transpose(0, 1) * off * R).sum(1)
            C_mean, A_mean, c_pairs, a_pairs = (float(C.mean()), float(A.mean()),
                                                float(C.numel()), float(A.numel()))
        return {
            "C": C_mean, "A": A_mean, "causal_log_term": float(st["L"]),
            "anticausal_log_term": 0.0, "nu": float(st["nu"].mean()),
            "nu_a": float(st["nu"].mean()), "c_pairs": c_pairs, "a_pairs": a_pairs,
            "unconnected_pairs": 0.0, "cycle": 0.0, "c_floor_frac": 0.0,
            "a_cap_frac": 0.0, "rows": rows,
            "sigma_src_med": float(st["sig_src"].median()),
            "sigma_res_med": float(st["sig_res"].median()),
        }
