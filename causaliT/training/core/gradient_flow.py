"""
Gradient flow of the order-factorized selector: ONE config, ONE cut point.

Glossary (PyTorch naming)
=========================
* ``fixed``  -- the parameter group is NOT trainable anywhere in the run
  (``requires_grad_(False)``; it never enters a phase's trainable set).
* ``detach`` -- the group stays trainable but receives NO gradient from the
  named computation(s): the group's intermediate tensor is ``.detach()``-ed
  where that computation consumes it.
* ``path_combine`` -- how the two order-score path gradients (weight path
  and residual path) are combined: ``off`` (plain sum) | ``protect_weight``
  | ``and``.  A combination rule, not a cut.

Schema::

    training:
      gradient_flow:
        fixed: [query_projection]
        detach: {order_scores: [order_loss.weight]}
        path_combine: off
    adaptive_training:
      <joint | structure>:
        gradient_flow:                 # REPLACES (no merge) the training
          detach: {struct_gate: all}   # detach map / path_combine
          path_combine: and

Groups (parameter-name substrings)::

    order_scores      order scores (+ learnable Sinkhorn tau)
    struct_gate       G_S logits
    query_embed       free query tables (reconstruction selector G_R)  (fixed / all)
    query_projection  structural W_q                                    (fixed / all)
    key_projection    structural W_K                                    (fixed / all)
    structural        every structural-routing parameter                (fixed / all)
    reconstruction    every reconstruction-routing parameter            (fixed / all)
    structural_features  forecaster-owned adaptive kernel parameters

Structural features accept structural_loss / feature_power cuts. Only their
isolated reconstruction-side optimizer updates them; structural forwards always
use detached feature parameters, retaining derivatives through residual inputs.
Reconstruction phases may override only this group's detach map.

Computations (where an intermediate is consumed)::

    structural_forward  structural forward: applied edge E (M, pi_S), hence
                        the residuals = the RESIDUAL path of the order loss
                        (the unrolled DARTS passes inherit it)
    order_loss.weight   order mask M used directly in the order loss (WEIGHT path)
    l0                  pi_S in the L0 penalty
    all                 the whole phase (group left out of the phase)

Built-in cuts (not configurable, listed by the reachability check): G_R is
detached in every structure forward, and the order-loss pair weights are
always detached, so G_S reaches the order loss only through
``structural_forward``.

Every cut is applied by ``OrderFactorizedSelfAttention`` (M / pi_S at their
consumption sites) or by the forecaster on the residuals, BEFORE any loss
function is called.  Loss functions never see a detach flag, so no loss path
(standard, minibatch-aggregated, unrolled) can skip a cut.

All validation errors are hard errors; legacy keys are rejected with their
replacement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

import torch

# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

#: Group -> parameter-name substrings (matched against named_parameters).
GROUP_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "order_scores": ("order_scores", "order_log_tau", "order_tau_rho"),
    "struct_gate": ("struct_gate_logits", "struct_gate_query", "struct_gate_log_scale"),
    "query_embed": ("query_embed",),
    "query_projection": ("query_projection",),
    "key_projection": ("key_projection",),
    "structural_features": ("structural_features",),
}
#: Routing aliases, resolved from the forecaster's parameter groups.
ROUTING_GROUPS = ("structural", "reconstruction")
GROUPS = tuple(GROUP_PATTERNS) + ROUTING_GROUPS

COMPUTATIONS = ("structural_forward", "order_loss.weight", "l0", "structural_loss", "feature_power")
ALL = "all"

#: Computations that consume each group (others are meaningless for it).
CUTTABLE: Dict[str, Tuple[str, ...]] = {
    "order_scores": ("structural_forward", "order_loss.weight"),
    "struct_gate": ("structural_forward", "l0"),
    "structural_features": ("structural_loss", "feature_power"),
}

PATH_COMBINE = ("off", "protect_weight", "and")

#: No computations are detached by default.
DEFAULT_DETACH: Dict[str, FrozenSet[str]] = {}

#: Phases that may carry a gradient_flow block (the structure-training ones).
STRUCT_PHASES = ("joint", "structure")

# Removed keys -> replacement (no backward compatibility).
LEGACY_TRAINING_KEYS = {
    "anti_adjacency_detach_c_residuals":
        "training.gradient_flow.detach: {order_scores: [structural_forward], "
        "struct_gate: [structural_forward]}",
    "detach_order_mask":
        "training.gradient_flow.detach: {order_scores: [order_loss.weight]}",
    "order_path_surgery": "training.gradient_flow.path_combine",
    "freeze_structural_params": "training.gradient_flow.fixed: [structural]",
    "freeze_reconstruction_params": "training.gradient_flow.fixed: [reconstruction]",
}
LEGACY_PHASE_KEYS = {
    "train_struct_gate": "gradient_flow.detach: {struct_gate: all}",
    "weight_path": "gradient_flow.detach: {order_scores: [order_loss.weight]}",
    "path_surgery": "gradient_flow.path_combine",
}
LEGACY_MODEL_KEYS = {
    "order_detach_exclusion":
        "nothing (descendant exclusion was removed; drop this key)",
    "freeze_query_projection": "training.gradient_flow.fixed: [query_projection]",
    "freeze_key_projection": "training.gradient_flow.fixed: [key_projection]",
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GradientFlowConfig:
    """Resolved gradient flow of one phase (or of the training level)."""

    fixed: FrozenSet[str] = frozenset()
    detach: Mapping[str, FrozenSet[str]] = field(
        default_factory=lambda: dict(DEFAULT_DETACH))
    path_combine: str = "off"

    def cut(self, group: str, computation: str) -> bool:
        """True when ``group`` receives no gradient from ``computation``."""
        cuts = self.detach.get(group, frozenset())
        return ALL in cuts or computation in cuts

    def excluded_from_phase(self, group: str) -> bool:
        """True when ``group`` is left out of the phase (``all``)."""
        return ALL in self.detach.get(group, frozenset())

    def model_cuts(self) -> FrozenSet[Tuple[str, str]]:
        """``(group, computation)`` pairs applied inside the model forward
        (``all`` expands to every computation the group feeds)."""
        out = set()
        for g, cs in self.detach.items():
            if g == "structural_features":
                continue  # Forecaster-owned; never send these cuts to attention.
            for c in (CUTTABLE.get(g, ()) if ALL in cs else cs):
                out.add((g, c))
        return frozenset(out)

    def describe(self) -> str:
        """One-line human summary (logged at each phase entry)."""
        det = ", ".join(f"{g}: {sorted(cs)}" for g, cs in sorted(self.detach.items()))
        return (f"fixed={sorted(self.fixed)} detach={{{det}}} "
                f"path_combine={self.path_combine}")


def _plain(x: Any) -> Any:
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
        if isinstance(x, (DictConfig, ListConfig)):
            return OmegaConf.to_container(x, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    return x


def _as_list(value: Any, where: str) -> List[str]:
    value = _plain(value)
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    raise ValueError(f"{where} must be a name or a list of names, got {value!r}.")


def _parse_fixed(raw: Any, where: str) -> FrozenSet[str]:
    names = _as_list(raw, where)
    unknown = sorted(set(names) - set(GROUPS))
    if unknown:
        raise ValueError(f"{where}: unknown group(s) {unknown}; valid: {list(GROUPS)}.")
    return frozenset(names)


def _parse_detach(raw: Any, where: str) -> Dict[str, FrozenSet[str]]:
    raw = _plain(raw)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a mapping group -> computations, got {raw!r}.")
    out: Dict[str, FrozenSet[str]] = {}
    for group, comps in raw.items():
        group = str(group)
        if group not in GROUPS:
            raise ValueError(f"{where}: unknown group {group!r}; valid: {list(GROUPS)}.")
        names = _as_list(comps, f"{where}.{group}")
        if not names:
            continue
        if ALL in names:
            if len(names) > 1:
                raise ValueError(f"{where}.{group}: 'all' cannot be combined with "
                                 f"other computations, got {names}.")
            out[group] = frozenset([ALL])
            continue
        if group not in CUTTABLE:
            raise ValueError(f"{where}.{group}: this group only accepts 'all' "
                             "(it feeds no per-computation cut point).")
        unknown = sorted(set(names) - set(COMPUTATIONS))
        if unknown:
            raise ValueError(f"{where}.{group}: unknown computation(s) {unknown}; "
                             f"valid: {list(COMPUTATIONS) + [ALL]}.")
        invalid = sorted(set(names) - set(CUTTABLE[group]))
        if invalid:
            raise ValueError(f"{where}.{group}: {invalid} does not consume {group}; "
                             f"valid: {list(CUTTABLE[group]) + [ALL]}.")
        out[group] = frozenset(names)
    return out


def _parse_combine(raw: Any, where: str) -> str:
    # YAML 1.1 reads a bare ``off`` as False.
    value = "off" if raw is None or raw is False else str(raw)
    if value not in PATH_COMBINE:
        raise ValueError(f"{where} must be one of {PATH_COMBINE}, got {raw!r}.")
    return value


def _check_fixed_vs_detach(fixed, detach, where) -> None:
    both = sorted(set(fixed) & set(detach))
    if both:
        raise ValueError(f"{where}: {both} is both fixed and detached; a fixed "
                         "group gets no gradient anywhere, drop the detach entry.")



def reject_legacy_keys(config: Mapping[str, Any]) -> None:
    """Raise on every removed gradient-flow key, naming its replacement."""
    config = _plain(config) or {}
    tr = _plain(config.get("training")) or {}
    for old, new in LEGACY_TRAINING_KEYS.items():
        if old in tr:
            raise ValueError(f"training.{old} was removed: use {new}.")
    model = _plain(config.get("model")) or {}
    blocks = {"experiment": _plain(config.get("experiment")) or {},
              "model.kwargs": _plain(model.get("kwargs")) or {}}
    for where, block in blocks.items():
        for old, new in LEGACY_MODEL_KEYS.items():
            if isinstance(block, Mapping) and old in block:
                raise ValueError(f"{where}.{old} was removed: use {new}.")
    ad = _plain(config.get("adaptive_training")) or {}
    for phase, block in ad.items():
        block = _plain(block)
        if not isinstance(block, Mapping):
            continue
        for old, new in LEGACY_PHASE_KEYS.items():
            if old in block:
                raise ValueError(f"adaptive_training.{phase}.{old} was removed: "
                                 f"use adaptive_training.{phase}.{new}.")


def resolve_training(training: Optional[Mapping[str, Any]]) -> GradientFlowConfig:
    """Training-level gradient flow (defaults applied).  Default detach
    entries of a fixed group are dropped (only explicit ones conflict)."""
    tr = _plain(training) or {}
    block = _plain(tr.get("gradient_flow")) or {}
    where = "training.gradient_flow"
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping.")
    unknown = sorted(set(block) - {"fixed", "detach", "path_combine"})
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}.")
    fixed = _parse_fixed(block.get("fixed"), f"{where}.fixed")
    if "detach" in block:
        detach = _parse_detach(block.get("detach"), f"{where}.detach")
    else:
        detach = {g: c for g, c in DEFAULT_DETACH.items() if g not in fixed}
    _check_fixed_vs_detach(fixed, detach, where)
    return GradientFlowConfig(fixed=fixed, detach=detach,
                              path_combine=_parse_combine(block.get("path_combine"),
                                                          f"{where}.path_combine"))


def resolve_phase(base: GradientFlowConfig, phase: str,
                  phase_block: Optional[Mapping[str, Any]]) -> GradientFlowConfig:
    """Effective gradient flow of ``phase``.  Its block REPLACES the training
    ``detach`` map / ``path_combine`` (no merge); ``fixed`` is global."""
    phase_block = _plain(phase_block) or {}
    block = _plain(phase_block.get("gradient_flow"))
    if block is None:
        return base
    where = f"adaptive_training.{phase}.gradient_flow"
    if phase not in STRUCT_PHASES:
        if (not isinstance(block, Mapping)
                or phase not in ("reconstruct", "warmup", "final_reconstruct")
                or set(block) != {"detach"}
                or not isinstance(block.get("detach"), Mapping)
                or set(block["detach"]) != {"structural_features"}):
            raise ValueError(f"{where}: reconstruction phases only accept structural_features detaches.")
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping.")
    if "fixed" in block:
        raise ValueError(f"{where}.fixed is not allowed: fixed is global "
                         "(training.gradient_flow.fixed).")
    unknown = sorted(set(block) - {"detach", "path_combine"})
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}.")
    detach = (dict(base.detach) if "detach" not in block
              else _parse_detach(block.get("detach"), f"{where}.detach"))
    _check_fixed_vs_detach(base.fixed, detach, where)
    combine = (base.path_combine if "path_combine" not in block
               else _parse_combine(block.get("path_combine"), f"{where}.path_combine"))
    return GradientFlowConfig(fixed=base.fixed, detach=detach, path_combine=combine)


# ---------------------------------------------------------------------------
# Parameter resolution
# ---------------------------------------------------------------------------

def group_params(model: torch.nn.Module, group: str,
                 structural: Iterable[torch.nn.Parameter] = (),
                 reconstruction: Iterable[torch.nn.Parameter] = ()
                 ) -> List[Tuple[str, torch.nn.Parameter]]:
    """``(name, param)`` of ``group``; routing aliases come from the lists.
    Objects without ``named_parameters`` (lightweight stubs) own no group."""
    if group == "structural_features":
        features = getattr(model, "structural_features", None)
        return ([(f"structural_features.{n}", p) for n, p in features.named_parameters()]
                if features is not None else [])
    named = getattr(model, "named_parameters", None)
    if not callable(named):
        return []
    if group in ROUTING_GROUPS:
        ids = {id(p) for p in (structural if group == "structural" else reconstruction)}
        return [(n, p) for n, p in named() if id(p) in ids]
    pats = GROUP_PATTERNS[group]
    return [(n, p) for n, p in named() if any(s in n for s in pats)]


def read_mask(name: str, p: torch.Tensor) -> Optional[torch.Tensor]:
    """Bool mask of the entries the model READS (None = all).  The gated G_S
    stores an (N, N) tensor but only its strict upper triangle is used."""
    if name.endswith("struct_gate_logits") and p.dim() == 2:
        return torch.triu(torch.ones(p.shape, dtype=torch.bool, device=p.device),
                          diagonal=1)
    if name.endswith("struct_gate_query") and p.dim() == 2:
        # Geometric G_S: the self-coordinate of each child is masked out.
        return ~torch.eye(p.shape[0], p.shape[1], dtype=torch.bool, device=p.device)
    return None



# ---------------------------------------------------------------------------
# Reachability (static check)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LossContext:
    """What the run's losses can deliver (independent of the detach map)."""

    order_loss_on: bool = True
    l0_active: bool = False            # lambda_l0 > 0 in this phase
    gate_on: bool = True               # a G_S parameter exists


def live_sources(cfg: GradientFlowConfig, ctx: LossContext, group: str) -> Dict[str, str]:
    """``computation -> status`` of ``group``: 'live' or why it is not."""
    out: Dict[str, str] = {}
    for comp in CUTTABLE.get(group, ()):
        if cfg.cut(group, comp):
            out[comp] = "detached (gradient_flow.detach)"
        elif comp in ("structural_forward", "order_loss.weight") and not ctx.order_loss_on:
            out[comp] = "inactive (order_loss disabled)"
        elif comp == "l0" and not ctx.l0_active:
            out[comp] = "inactive (lambda_l0 = 0)"
        else:
            out[comp] = "live"
    if group == "struct_gate":
        out["order_loss.pair_weights"] = "detached (built-in)"
    return out


def check_reachability(cfg: GradientFlowConfig, ctx: LossContext, phase: str,
                       trainable_groups: Iterable[str]) -> None:
    """Hard error when a trainable group has no live gradient source."""
    for group in trainable_groups:
        if group not in CUTTABLE or (group == "struct_gate" and not ctx.gate_on):
            continue
        status = live_sources(cfg, ctx, group)
        if any(s == "live" for s in status.values()):
            continue
        lines = "\n".join(f"  {c:<24} -> {s}" for c, s in status.items())
        raise ValueError(
            f"[gradient_flow] phase '{phase}': group '{group}' is trainable but "
            f"receives no gradient:\n{lines}\nRemove a detach entry, or add "
            f"'{group}: all' to this phase's gradient_flow.detach.")


# ---------------------------------------------------------------------------
# Runtime check (dead gradient)
# ---------------------------------------------------------------------------

class DeadGradientMonitor:
    """Hard error when a trainable group's gradient, over the entries the
    model reads, is None or exactly zero for ``K`` consecutive structural
    steps.  Exactly zero only: weak or saturated gradients never trigger."""

    K = 5

    def __init__(self):
        self._zero: Dict[str, int] = {}

    def reset(self) -> None:
        self._zero = {}

    def observe(self, named: Iterable[Tuple[str, str, torch.nn.Parameter]],
                phase: str) -> None:
        """``named``: ``(group, param name, param)`` of the trainable groups."""
        zero_by_group: Dict[str, bool] = {}
        for group, name, p in named:
            g = p.grad
            mask = read_mask(name, p)
            if g is not None and mask is not None:
                g = g[mask]
            nonzero = g is not None and bool(torch.count_nonzero(g.detach()))
            zero_by_group[group] = zero_by_group.get(group, True) and not nonzero
        for group, zero in zero_by_group.items():
            self._zero[group] = self._zero.get(group, 0) + 1 if zero else 0
            if self._zero[group] >= self.K:
                raise RuntimeError(
                    f"[gradient_flow] group '{group}' is trainable in phase "
                    f"'{phase}' but its gradient was exactly 0 for {self.K} "
                    "consecutive structural steps.")

