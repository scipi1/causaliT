"""Bounded adaptive RFF maps and an alternative-variance power proxy."""

import math

import torch
from torch import nn

from causaliT.utils.hsic_rff import MultiscaleRFF, median_bandwidths


class AdaptiveRFF(nn.Module):
    """Per-variable bandwidth factors and normalized scale weights.

    The baseline and adaptive blocks use the same draws. Concatenation
    represents a convex kernel mixture, not a mixture of feature values.
    """

    def __init__(self, n_vars, dim_per_scale=32, multipliers=(0.25, 0.5, 1., 2., 4.),
                 seed=0, bandwidth_factor_bounds=(0.5, 2.), baseline_weight=0.1,
                 learn_bandwidths=True, learn_scale_weights=True):
        super().__init__()
        lo, hi = map(float, bandwidth_factor_bounds)
        if not (0 < lo < 1 < hi) or not all(map(math.isfinite, (lo, hi))):
            raise ValueError("bandwidth_factor_bounds must satisfy 0 < low < 1 < high.")
        if not 0 < baseline_weight < 1:
            raise ValueError("baseline_weight must be strictly between zero and one.")
        if not (learn_bandwidths or learn_scale_weights):
            raise ValueError("adaptive_rff needs at least one learnable feature family.")
        bank = MultiscaleRFF(n_vars, dim_per_scale, multipliers, seed)
        self.register_buffer("omega", bank.omega)
        self.register_buffer("phase", bank.phase)
        self.register_buffer("multipliers", bank.multipliers)
        self.register_buffer("sigma", torch.ones(n_vars))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("version", torch.tensor(0, dtype=torch.long))
        self.register_buffer("fit_epoch", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("updates", torch.tensor(0, dtype=torch.long))
        self.log_low, self.log_high = math.log(lo), math.log(hi)
        self.initial_logit = math.log(-self.log_low / self.log_high)
        shape = (n_vars, len(multipliers))
        self.bandwidth_logits = nn.Parameter(torch.full(shape, self.initial_logit),
                                             requires_grad=learn_bandwidths)
        self.weight_logits = nn.Parameter(torch.zeros(shape), requires_grad=learn_scale_weights)
        self.learn_bandwidths = bool(learn_bandwidths)
        self.learn_scale_weights = bool(learn_scale_weights)
        self.baseline_weight = float(baseline_weight)
        self.dim = 2 * bank.dim
        self.requires_grad_(False)

    def fitting_parameters(self):
        return ([self.bandwidth_logits] if self.learn_bandwidths else []) + (
            [self.weight_logits] if self.learn_scale_weights else [])

    def factors(self, detached=False):
        logits = self.bandwidth_logits.detach() if detached else self.bandwidth_logits
        return (self.log_low + (self.log_high - self.log_low) * logits.sigmoid()).exp()

    @torch.no_grad()
    def initialize(self, x, r):
        if not bool(self.initialized):
            generator = torch.Generator().manual_seed(0)
            self.sigma.copy_(median_bandwidths(torch.cat((x, r), dim=1),
                                               generator=generator).clamp_min(1e-6))
            self.initialized.fill_(True)
            self.version.add_(1)

    def features(self, u, sigma=None, offset=0, detached=True):
        """Map (n, V) to (n, V, D), optionally cutting only parameter gradients.

        Before fitting, supplied bandwidths allow read-only baseline evaluation.
        """
        end = offset + u.shape[1]
        bw = self.sigma[offset:end] if bool(self.initialized) else sigma
        if bw is None:
            raise RuntimeError("Initialize structural features on reconstruction data first.")
        base = torch.as_tensor(bw).to(u).reshape(-1, 1, 1) * self.multipliers.to(u)[None, :, None]
        arg = u[:, :, None, None] * (self.omega[offset:end].to(u) / base)
        factors = self.factors(detached)[offset:end].to(u)
        logits = self.weight_logits.detach() if detached else self.weight_logits
        weights = logits[offset:end].to(u).softmax(-1)
        scale = math.sqrt(2. / self.omega.shape[-1])
        fixed = torch.cos(arg + self.phase[offset:end].to(u)) * (
            scale * math.sqrt(self.baseline_weight / self.multipliers.numel()))
        learned = torch.cos(arg / factors[None, :, :, None] + self.phase[offset:end].to(u))
        learned = learned * scale * ((1 - self.baseline_weight) * weights).sqrt()[None, :, :, None]
        return torch.cat((fixed.flatten(-2), learned.flatten(-2)), dim=-1)

    def penalty(self):
        weights = self.weight_logits.softmax(-1)
        return self.factors().log().square().mean() + (
            weights * (weights.clamp_min(1e-12) * weights.shape[-1]).log()).sum(-1).mean()


def feature_power(features, x, r, support, variance_floor=1e-6, max_chunk_elems=2 ** 25):
    """Mean H/sqrt(v1 + floor) over supported pairs, without null centering.

    The plug-in v1=4 Var(a_i^T C b_i) is an alternative asymptotic variance,
    not a permutation variance or a calibrated test near independence.
    Pairs are batched; ``max_chunk_elems`` bounds the (P, n, D) intermediates.
    """
    n = x.shape[0]
    if n < 4:
        raise ValueError("Feature power requires at least four samples.")
    phi = features.features(x.detach(), offset=0, detached=False)
    z = features.features(r.detach(), offset=x.shape[1], detached=False)
    phi, z = phi - phi.mean(0), z - z.mean(0)
    support = support.detach()
    pairs = (support > 0).nonzero()
    if not len(pairs):
        raise ValueError("Feature power requires nonempty pair support.")
    t_idx, s_idx = pairs[:, 0], pairs[:, 1]
    w = support[t_idx, s_idx].to(phi)
    chunk = max(1, int(max_chunk_elems) // (n * phi.shape[-1]))
    total = phi.new_zeros(())
    for a0 in range(0, len(pairs), chunk):
        sl = slice(a0, a0 + chunk)
        a = phi[:, s_idx[sl]].transpose(0, 1)          # (P, n, D)
        b = z[:, t_idx[sl]].transpose(0, 1)            # (P, n, D)
        c = torch.bmm(a.transpose(1, 2), b) / n         # (P, D, D)
        h = (torch.bmm(a, c) * b).sum(-1)               # (P, n)
        v = 4 * h.var(dim=1, unbiased=False)
        total = total + (w[sl] * c.square().sum((1, 2)) / (v + variance_floor).sqrt()).sum()
    return total / support.sum()
