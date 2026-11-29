"""
Full-dataset HSIC via random Fourier features (RFF) and aggregated statistics.

Minibatch HSIC has low test power and a biased gradient
(E||C_B||^2 = ||C||^2 + tr(Sx) tr(Sr) / b).  With RFF, k(u, u') ~ z(u)^T z(u'),
the biased HSIC of a pair (source x, residual r) is

    HSIC = ||C||_F^2,   C = (1/n) sum_i (phi(x_i) - mu_x) z(r_i)^T,

a SUM over samples, so it is accumulated across minibatches.

Gradient trick (stochastic compositional optimisation, Wang et al. 2017):
grad ||C||^2 = 2 <C, grad C>.  C is computed in a detached global pass and
frozen; each minibatch B backpropagates

    l_B = (2/b) sum_{i in B} sum_t <g_{i,t}, z_t(r_{i,t})>,
    g_{i,t} = sum_s a_ts C_ts^T (phi_s(x_{i,s}) - mu_s)       (detached),

whose batch expectation is the gradient of sum_ts a_ts HSIC_ts.

Kernel: multiscale RBF (mean over bandwidths sigma0 * m), realised by one RFF
block per scale weighted 1/sqrt(n_scales).  Null: the permutation-null mean
tr(Kc) tr(Lc) / (n-1)^3 becomes tr(Sx) tr(Sr) / n.
"""

from typing import Optional, Sequence, Tuple

import torch

from causaliT.utils.hsic_utils import _median_bandwidth

DEFAULT_MULTIPLIERS = (0.25, 0.5, 1.0, 2.0, 4.0)


def median_bandwidths(values: torch.Tensor, max_samples: int = 2000,
                      generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Per-column median-heuristic bandwidth ``(V,)`` of ``values (n, V)``.

    A random subsample of ``max_samples`` rows keeps the O(n^2) median cheap.
    """
    v = values.detach()
    if v.shape[0] > max_samples:
        idx = torch.randperm(v.shape[0], generator=generator)[:max_samples]
        v = v[idx.to(v.device)]
    return torch.stack([_median_bandwidth(v[:, j]) for j in range(v.shape[1])])


class MultiscaleRFF:
    """Seeded random Fourier features of a multiscale RBF kernel.

    Frequencies / phases are drawn ONCE; bandwidths only rescale them, so the
    features move smoothly when sigma0 is refreshed.

    Args:
        n_vars: scalar variables (independent draw each).
        dim_per_scale: features per bandwidth scale.
        multipliers: bandwidth multipliers of sigma0.
        seed: RNG seed.
        set_dim: input dimension of the set (joint) features; 0 = disabled.
    """

    def __init__(self, n_vars: int, dim_per_scale: int = 32,
                 multipliers: Sequence[float] = DEFAULT_MULTIPLIERS,
                 seed: int = 0, set_dim: int = 0, device=None,
                 dtype=torch.float32):
        mult = tuple(float(m) for m in multipliers)
        if not mult or any(m <= 0 for m in mult):
            raise ValueError(f"multipliers must be positive, got {mult}.")
        if int(dim_per_scale) < 1:
            raise ValueError("dim_per_scale must be >= 1.")
        g = torch.Generator().manual_seed(int(seed))
        S, Dp = len(mult), int(dim_per_scale)
        self.multipliers = torch.tensor(mult, dtype=dtype, device=device)
        self.dim = S * Dp
        self._scale = (2.0 / Dp) ** 0.5 / S ** 0.5
        self.omega = torch.randn(n_vars, S, Dp, generator=g, dtype=dtype).to(device)
        self.phase = (2 * torch.pi * torch.rand(
            n_vars, S, Dp, generator=g, dtype=dtype)).to(device)
        self.set_omega = self.set_phase = None
        if set_dim > 0:
            self.set_omega = torch.randn(S, Dp, set_dim, generator=g,
                                         dtype=dtype).to(device)
            self.set_phase = (2 * torch.pi * torch.rand(
                S, Dp, generator=g, dtype=dtype)).to(device)

    def features(self, u: torch.Tensor, sigma: torch.Tensor,
                 offset: int = 0) -> torch.Tensor:
        """``(n, V) -> (n, V, D)``, differentiable in ``u``; sigma ``(V,)``.

        ``offset``: first frequency row used (independent draws for sources
        and residuals from one object).
        """
        V = u.shape[1]
        om = self.omega[offset:offset + V].to(u)
        ph = self.phase[offset:offset + V].to(u)
        bw = sigma.to(u).view(-1, 1, 1) * self.multipliers.to(u).view(1, -1, 1)
        arg = u.unsqueeze(-1).unsqueeze(-1) * (om / bw) + ph
        return (self._scale * torch.cos(arg)).flatten(-2)

    def set_features(self, x: torch.Tensor, sigma: torch.Tensor,
                     weights: torch.Tensor) -> torch.Tensor:
        """Features ``(n, T, D)`` of the product-RBF SET kernel per target row

            K_t(a, b) = mean_m exp(-sum_s w_ts (x_as - x_bs)^2 / (2 c_t (m s_s)^2)),

        c_t = max(1, sum_s w_ts), as in ``hsic_joint_masked`` (plus scales).
        ``x``: ``(n, N)``; ``weights``: ``(T, N)`` detached 0/1 ND sets.
        """
        if self.set_omega is None:
            raise RuntimeError("MultiscaleRFF built without set_dim.")
        w = weights.to(x)
        c = w.sum(dim=1).clamp_min(1.0)
        u = x / sigma.to(x).view(1, -1)
        sc = (w / c.view(-1, 1)).sqrt()
        out = []
        for k in range(self.multipliers.numel()):
            Om = self.set_omega[k].to(x) / self.multipliers[k].to(x)
            proj = torch.einsum("in,tn,dn->itd", u, sc, Om)
            out.append(torch.cos(proj + self.set_phase[k].to(x)))
        return self._scale * torch.cat(out, dim=-1)


def cross_covariance(phi: torch.Tensor, z: torch.Tensor, paired: bool = False,
                     chunk: int = 4096):
    """Global centred cross-covariances, accumulated over sample chunks.

    Accumulates the additive statistics SX = sum phi, SR = sum z and
    SXR = sum phi z^T (what per-batch aggregation sums) and returns
    ``C = SXR/n - SX SR^T / n^2``.

    Args:
        phi: source features ``(n, Vs, D)``; z: residual features ``(n, Vt, D)``.
        paired: ``Vs == Vt`` and only pairs (t, t) are formed (joint test).
    Returns:
        ``(C, mu_x, tr_x, tr_r)``: C ``(Vt, Vs, D, D)`` (``(Vt, D, D)`` paired),
        source mean ``(Vs, D)``, per-variable feature-covariance traces.
    """
    n = phi.shape[0]
    mu_x, mu_r = phi.mean(0), z.mean(0)
    eq = "itd,itk->tdk" if paired else "isd,itk->tsdk"
    SXR = None
    for a in range(0, n, chunk):
        part = torch.einsum(eq, phi[a:a + chunk], z[a:a + chunk])
        SXR = part if SXR is None else SXR + part
    outer = "td,tk->tdk" if paired else "sd,tk->tsdk"
    C = SXR / n - torch.einsum(outer, mu_x, mu_r)
    tr_x = (phi ** 2).sum(dim=(0, 2)) / n - (mu_x ** 2).sum(-1)
    tr_r = (z ** 2).sum(dim=(0, 2)) / n - (mu_r ** 2).sum(-1)
    return C, mu_x, tr_x, tr_r


def hsic_and_null(C: torch.Tensor, tr_x: torch.Tensor, tr_r: torch.Tensor,
                  n: int, paired: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """``HSIC = ||C||_F^2`` and the permutation-null mean ``tr_x tr_r / n``.

    Pairwise: ``(Vt, Vs)`` with ``H[t, s] = HSIC(x_s, r_t)``; paired: ``(Vt,)``.
    """
    H = (C ** 2).sum(dim=(-2, -1))
    nu = tr_x * tr_r / n if paired else tr_r.view(-1, 1) * tr_x.view(1, -1) / n
    return H, nu


def surrogate(C: torch.Tensor, coef: torch.Tensor, phi_c: torch.Tensor,
              z: torch.Tensor, paired: bool = False,
              n_total: Optional[int] = None) -> torch.Tensor:
    """Minibatch surrogate of the global objective ``sum coef * ||C||^2``.

    Args:
        C, coef: frozen global cross-covariances and ``d objective / d HSIC``.
        phi_c: batch source features centred with the GLOBAL mean (detached).
        z: batch residual features ``(b, Vt, D)`` (gradient-carrying).
        n_total: if given, normalise by n instead of b (the per-batch
            contributions then SUM exactly to the global gradient over one
            pass); default b gives an unbiased per-step estimate.
    Returns:
        ``(2/b) sum_{i,t} <g_{i,t}, z_{i,t}>`` with g detached.  Only its
        gradient is meaningful.
    """
    with torch.no_grad():
        eq = "t,tdk,itd->itk" if paired else "ts,tsdk,isd->itk"
        g = torch.einsum(eq, coef.to(z), C.to(z), phi_c.to(z))
    denom = z.shape[0] if n_total is None else n_total
    return 2.0 * (g * z).sum() / denom

