"""Detached streaming diagnostics for structural gradients and parameter motion."""

from collections import deque
from copy import deepcopy

import torch

from causaliT.training.core.gradient_flow import read_mask


class StructuralDynamics:
    """O(D) running moments; optional lag history costs O(D * max(lags)).

    SNR is amplitude SNR, not squared SNR. Gradient observations precede
    masking/clipping. Parameter observations follow the completed update.
    Missing/nonfinite gradients break innovation adjacency, not signal history.
    """

    def __init__(self, beta=0.95, warmup=5, eps=1e-8, lags=(1, 10, 100)):
        if not 0 <= beta < 1 or warmup < 2 or eps <= 0:
            raise ValueError("Require 0 <= beta < 1, warmup >= 2, eps > 0.")
        if any(int(lag) != lag or lag < 1 for lag in lags):
            raise ValueError("MSD lags must be positive integers.")
        self.beta, self.warmup, self.eps = beta, warmup, eps
        self.lags = tuple(sorted(set(int(lag) for lag in lags)))
        self.grad = {}
        self.motion = {}

    def state_dict(self):
        return deepcopy(dict(grad=self.grad, motion=self.motion))

    def load_state_dict(self, state):
        self.grad = deepcopy(state["grad"])
        self.motion = deepcopy(state["motion"])

    @staticmethod
    def _move(state, device):
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
            elif isinstance(value, deque):
                state[key] = deque((v.to(device) for v in value), maxlen=value.maxlen)

    @torch.no_grad()
    def gradients(self, named_params):
        metrics, snrs, correlations = {}, [], []
        present = set()
        for name, p in named_params:
            if p.grad is None or not torch.isfinite(p.grad).all():
                continue
            present.add(name)
            g = p.grad.detach().to(dtype=torch.float64)
            if name not in self.grad:
                self.grad[name] = dict(n=0, mean=torch.zeros_like(g),
                                       var=torch.zeros_like(g), prev=None,
                                       cross=g.new_zeros(()), a=g.new_zeros(()),
                                       b=g.new_zeros(()))
            s = self.grad[name]
            self._move(s, g.device)
            innovation = g - s["mean"] if s["n"] else None
            if innovation is not None and s["prev"] is not None:
                for key, value in (("cross", (innovation * s["prev"]).sum()),
                                   ("a", innovation.square().sum()),
                                   ("b", s["prev"].square().sum())):
                    s[key].mul_(self.beta).add_(value, alpha=1 - self.beta)
                correlations.append((s["cross"], s["a"], s["b"]))
                denom = (s["a"] * s["b"]).sqrt()
                if denom > self.eps:
                    metrics[f"{name}/innovation_autocorr_lag1"] = s["cross"] / denom
            s["prev"] = innovation
            s["n"] += 1
            # Normalized exponential weights give bias-corrected mean/variance.
            weight = (1 - self.beta) / (1 - self.beta ** s["n"])
            delta = g - s["mean"]
            s["mean"].add_(delta, alpha=weight)
            s["var"] = (1 - weight) * (s["var"] + weight * delta.square())
            if s["n"] >= self.warmup:
                snr = s["mean"].abs() / (s["var"].clamp_min(0).sqrt() + self.eps)
                # Only the entries the model reads (the gated G_S logits use
                # the strict upper triangle): the never-read entries have an
                # identically zero gradient and would pin the median at 0.
                mask = read_mask(name, p)
                snr = snr[mask] if mask is not None else snr.flatten()
                snrs.append(snr.flatten())
                metrics[f"{name}/grad_snr_median"] = snr.median()
                metrics[f"{name}/grad_snr_std"] = snr.std(unbiased=False)
        for name, s in self.grad.items():
            if name not in present:
                s["prev"] = None
        if snrs:
            values = torch.cat(snrs)
            metrics["grad_snr_median"] = values.median()
            metrics["grad_snr_std"] = values.std(unbiased=False)
        if correlations:
            cross, a, b = (torch.stack(v).sum() for v in zip(*correlations))
            denom = (a * b).sqrt()
            if denom > self.eps:
                metrics["innovation_autocorr_lag1"] = cross / denom
        return metrics

    @torch.no_grad()
    def before_update(self, named_params):
        for name, p in named_params:
            x = p.detach().to(dtype=torch.float64)
            if name not in self.motion:
                self.motion[name] = dict(n=1, mean=x.clone(), initial=x.clone(),
                                         m2=x.new_zeros(()),
                                         history=deque([x.clone()] if self.lags else [],
                                                       maxlen=max(self.lags, default=1)))
            s = self.motion[name]
            self._move(s, x.device)
            s["before"] = x.clone()

    @torch.no_grad()
    def after_update(self, named_params):
        metrics, totals, sizes = {}, {}, {}
        for name, p in named_params:
            s = self.motion[name]
            x = p.detach().to(dtype=torch.float64)
            delta = x - s["mean"]
            values = dict(msd_history=(delta.square().sum() + s["m2"] / s["n"]) / x.numel(),
                          msd_initial=(x - s["initial"]).square().mean(),
                          update_msd=(x - s.pop("before")).square().mean())
            for lag in self.lags:
                if len(s["history"]) >= lag:
                    values[f"msd_lag_{lag}"] = (x - s["history"][-lag]).square().mean()
            for key, value in values.items():
                metrics[f"{name}/{key}"] = value
                totals[key] = totals.get(key, 0) + value * x.numel()
                sizes[key] = sizes.get(key, 0) + x.numel()
            s["n"] += 1
            s["mean"].add_(delta / s["n"])
            s["m2"].add_((delta * (x - s["mean"])).sum())
            if self.lags:
                s["history"].append(x.clone())
        metrics.update({key: value / sizes[key] for key, value in totals.items()})
        return metrics