"""Logging levels: minimal | standard | research (``training.log_level``).

Every metric name maps to the lowest level that logs it; a run logs the
metrics whose level is <= the configured one.  Rules are fnmatch patterns,
first match wins; unmatched names are ``research``.  ``{stage}`` prefixes
(train/val/test) are written as ``*_`` so one rule covers all stages.

Monitors (metrics read back by callbacks or the phase controller) are kept
at every level via :func:`required_metrics`.

Level defaults of the legacy expensive-diagnostic flags (an explicit config
value always overrides): see :data:`FLAG_DEFAULTS`.
"""
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Dict, Iterable, Optional, Set

LEVELS = ("minimal", "standard", "research")
DEFAULT_LEVEL = "standard"
_RANK = {name: i for i, name in enumerate(LEVELS)}

# (pattern, level).  Order matters: first match wins.
RULES = (
    # --- minimal: reconstruction fit, phase state, main structural loss ---
    ("*_loss_x", "minimal"),
    ("*_x_mae", "minimal"),
    ("*_x_rmse", "minimal"),
    ("*_x_r2", "minimal"),
    ("val_loss", "minimal"),
    ("*_hsic", "minimal"),
    ("adaptive_phase", "minimal"),
    ("adaptive_phase_epochs", "minimal"),
    ("adaptive_cycle", "minimal"),
    ("order_tau", "minimal"),
    ("struct_gate_offset", "minimal"),
    ("recon_order/p_random", "minimal"),
    ("struct/agg_global_loss", "minimal"),
    ("epoch", "minimal"),
    # --- standard: summaries of structure, regularisers, controller state ---
    ("*_x_r2_endo", "standard"),
    ("*_x_r2_macro", "standard"),
    ("*_x_r2_src", "standard"),
    ("*_hsic_reg", "standard"),
    ("*_hsic_causal", "standard"),
    ("*_hsic_anticausal", "standard"),
    ("*_anti_adjacency_obj", "standard"),
    ("*_l0_penalty", "standard"),
    ("*_l0_reg", "standard"),
    ("*_notears", "standard"),
    ("dag/shd_*", "standard"),
    ("dag/auroc_*", "standard"),
    ("dag/gs_gate_auroc", "standard"),
    ("dag/gs_tc_selectivity", "standard"),
    ("dag/order_kendall_full", "standard"),
    ("dag/order_pair_acc_full", "standard"),
    ("dag/source_auroc", "standard"),
    ("dag/sink_auroc", "standard"),
    ("adaptive_*", "standard"),
    ("adaptive/*", "standard"),
    ("recon_order/*", "standard"),
    ("struct_gate_trainable", "standard"),
    ("structural_grad_unrolled", "standard"),
    ("bkd_p", "standard"),
    ("lambda_*_eff", "standard"),
    ("*_lambda_*_eff", "standard"),
    ("*_kappa_eff", "standard"),
    ("lr*", "standard"),
    ("struct/commit_count", "standard"),
    # --- everything else (per-node, per-pair, dynamics, policy flags,
    #     bandwidths, query norm, hsic_class, ...) is research ---
)

# Legacy expensive-diagnostic flags: default value per level.  An explicit
# value in ``training`` overrides the level.
FLAG_DEFAULTS: Dict[str, Dict[str, object]] = {
    "log_dag_metrics": {"minimal": False, "standard": True, "research": True},
    "log_hsic_rows": {"minimal": False, "standard": False, "research": True},
    "log_l0_hsic_interference": {"minimal": False, "standard": False, "research": True},
    "structural_dynamics": {"minimal": False, "standard": False, "research": True},
}


def check_level(level: Optional[str]) -> str:
    """Validated level name (None -> DEFAULT_LEVEL)."""
    level = DEFAULT_LEVEL if level is None else str(level)
    if level not in _RANK:
        raise ValueError(f"training.log_level must be one of {LEVELS}, got {level!r}.")
    return level


@lru_cache(maxsize=4096)
def metric_level(name: str) -> str:
    """Lowest level that logs ``name``."""
    for pattern, level in RULES:
        if fnmatchcase(name, pattern):
            return level
    return "research"


def allowed(name: str, level: str, required: Iterable[str] = ()) -> bool:
    """True when ``name`` is logged at ``level`` (required names always are)."""
    if name in required:
        return True
    return _RANK[metric_level(name)] <= _RANK[level]


def resolve_level(training_cfg: Optional[dict]) -> str:
    """Level from a ``training`` config block."""
    return check_level((training_cfg or {}).get("log_level"))


def apply_flag_defaults(training_cfg: dict) -> Dict[str, object]:
    """Fill the legacy diagnostic flags absent from ``training_cfg`` with the
    level default (in place).  Returns the values set by the level."""
    level = resolve_level(training_cfg)
    applied = {}
    for flag, defaults in FLAG_DEFAULTS.items():
        if flag not in training_cfg:
            training_cfg[flag] = defaults[level]
            applied[flag] = defaults[level]
    return applied


def apply_level_flags(config) -> None:
    """Fill the legacy diagnostic flags from ``training.log_level`` (in place).

    Idempotent; called by the forecaster and by the trainer before building
    callbacks (``log_dag_metrics`` decides which callbacks exist).  Works on
    plain dicts and on (struct-mode) OmegaConf configs.
    """
    tr = config.get("training") if config is not None else None
    if tr is None:
        return
    try:
        from omegaconf import DictConfig, open_dict
    except ImportError:  # pragma: no cover
        DictConfig = None
    if DictConfig is not None and isinstance(tr, DictConfig):
        with open_dict(tr):
            apply_flag_defaults(tr)
    else:
        apply_flag_defaults(tr)


def required_metrics(config: Optional[dict]) -> Set[str]:
    """Metrics read back by callbacks / the phase controller (never dropped)."""
    config = config or {}
    tr = config.get("training", {}) or {}
    ad = config.get("adaptive_training", {}) or {}
    struct = ad.get("structure", {}) or {}
    es = tr.get("early_stopping", {}) or {}
    # val_hsic_reg / val_hsic: BestCausalCheckpoint priority list.
    names = {"val_x_mae", "val_loss", "val_loss_x", "val_hsic_reg", "val_hsic",
             str(ad.get("monitor", "val_x_mae")),
             str(struct.get("hsic_monitor", "val_hsic")),
             str(es.get("monitor", "val_x_mae"))}
    return {n for n in names if n and n != "None"}
