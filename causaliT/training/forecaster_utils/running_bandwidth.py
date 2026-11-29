"""Running (EMA) median-heuristic HSIC bandwidth shared across batches.

The per-batch median heuristic on structural residuals jumps whenever the
estimated order (hence the conditioning set) changes.  This tracker keeps an
exponential moving average of the per-column medians, computed from a
configurable residual source ("structural" or "reconstruction"), and clamps
the residual bandwidth to [sigma_min, sigma_max].

Config keys (``training:``):
    hsic_bandwidth_source:   "structural" | "reconstruction" (default structural)
    hsic_bandwidth_momentum: EMA momentum in [0, 1); null = legacy per-batch
    hsic_bandwidth_min:      absolute floor on the residual sigma (or null)
    hsic_bandwidth_max:      absolute ceiling on the residual sigma (or null)

With all defaults the tracker is inactive and the legacy path is unchanged.
"""

from typing import Any, Dict, Optional, Tuple

import torch

from causaliT.utils.hsic_utils import _median_bandwidth

_SOURCES = ("structural", "reconstruction")


def _opt_float(value, name: str) -> Optional[float]:
    if value is None or value == "null":
        return None
    value = float(value)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


class RunningBandwidth:
    """EMA of per-column median bandwidths with clamping on the residual side."""

    def __init__(self, source: str = "structural", momentum=None,
                 sigma_min=None, sigma_max=None):
        if source not in _SOURCES:
            raise ValueError(
                f"hsic_bandwidth_source must be one of {_SOURCES}, got {source!r}")
        self.source = source
        self.momentum = None if momentum in (None, "null") else float(momentum)
        if self.momentum is not None and not 0.0 <= self.momentum < 1.0:
            raise ValueError(
                f"hsic_bandwidth_momentum must be in [0, 1), got {self.momentum}")
        self.sigma_min = _opt_float(sigma_min, "hsic_bandwidth_min")
        self.sigma_max = _opt_float(sigma_max, "hsic_bandwidth_max")
        if (self.sigma_min is not None and self.sigma_max is not None
                and self.sigma_min > self.sigma_max):
            raise ValueError("hsic_bandwidth_min must be <= hsic_bandwidth_max")
        self.sig_src: Optional[torch.Tensor] = None
        self.sig_res: Optional[torch.Tensor] = None   # unclamped EMA
        self.last_clamp_frac = 0.0

    @classmethod
    def from_config(cls, training_cfg: Dict[str, Any]) -> "RunningBandwidth":
        return cls(
            source=training_cfg.get("hsic_bandwidth_source", "structural"),
            momentum=training_cfg.get("hsic_bandwidth_momentum", None),
            sigma_min=training_cfg.get("hsic_bandwidth_min", None),
            sigma_max=training_cfg.get("hsic_bandwidth_max", None),
        )

    @property
    def active(self) -> bool:
        """True when any non-legacy option is set."""
        return (self.source != "structural" or self.momentum is not None
                or self.sigma_min is not None or self.sigma_max is not None)

    @property
    def initialized(self) -> bool:
        return self.sig_res is not None

    @staticmethod
    def batch_medians(x: torch.Tensor) -> torch.Tensor:
        """Per-column median-heuristic bandwidths of a (B, d) tensor (detached)."""
        x = x.detach().reshape(-1, x.shape[-1])
        return torch.stack([_median_bandwidth(x[:, j]) for j in range(x.shape[1])])

    def _ema(self, old, new):
        if old is None or self.momentum is None or old.shape != new.shape:
            return new.clone()
        old = old.to(new)
        return self.momentum * old + (1.0 - self.momentum) * new

    def clamp(self, sig: torch.Tensor) -> torch.Tensor:
        if self.sigma_min is None and self.sigma_max is None:
            return sig  # torch.clamp rejects both bounds being None
        return torch.clamp(sig, min=self.sigma_min, max=self.sigma_max)

    @torch.no_grad()
    def update(self, source: torch.Tensor,
               residuals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fold one batch into the EMA.

        Returns ``(raw_batch_sig_res, sig_src, clamped_sig_res)``.
        """
        raw_src = self.batch_medians(source)
        raw_res = self.batch_medians(residuals)
        self.sig_src = self._ema(self.sig_src, raw_src)
        self.sig_res = self._ema(self.sig_res, raw_res)
        sig_src, sig_res = self.get()
        self.last_clamp_frac = float((sig_res != self.sig_res).float().mean())
        return raw_res, sig_src, sig_res

    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Current ``(sig_src, clamped sig_res)``; raises if never updated."""
        if not self.initialized:
            raise RuntimeError("RunningBandwidth queried before the first update")
        return self.sig_src, self.clamp(self.sig_res)

    def state_dict(self) -> Dict[str, Any]:
        return {"sig_src": self.sig_src, "sig_res": self.sig_res}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.sig_src = state.get("sig_src")
        self.sig_res = state.get("sig_res")
