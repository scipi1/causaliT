"""
Stage policy of the order-factorized selector (single source of truth).

Schema (``adaptive_training``)::

    recon:
      gate_opt: gated | none                # G_R (mixing gate of the regressor)
      gate_sampling: hard | soft            # ST Bernoulli | Hard-Concrete (G_R)
      order_sampling: {mode: guided, p_random: 0.5}
    structure:
      gate_opt: gated | directional_free | none  # G_S architecture
      combine: soft | hard                  # G_S x order edge sampling
      order_sampling: soft | hard | hard_st | none

``gate_opt`` decides which parameters exist and is global.  The recon
sampling keys can be overridden per reconstruction phase block
(``warmup`` / ``joint`` / ``reconstruct`` / ``final_reconstruct``) with the same key
names.  Removed keys raise with the replacement.
"""

from typing import Any, Dict, Optional

RECON_GATE_OPTS = ("gated", "none")
STRUCT_GATE_OPTS = ("gated", "directional_free", "none")
STRUCT_COMBINE = ("soft", "hard")
GATE_SAMPLING = ("hard", "soft")
RECON_ORDER_SAMPLING = ("none", "hard", "soft", "oriented", "random", "guided")
STRUCT_ORDER_SAMPLING = ("soft", "hard", "hard_st", "none")
RECON_PHASES = ("warmup", "joint", "reconstruct", "final_reconstruct")

RECON_DEFAULTS: Dict[str, Any] = {
    "gate_opt": "gated",
    "gate_sampling": "hard",
    "order_sampling": "none",
    "oriented": {"p_anticausal": 0.5, "noise_scale": 1.0},
}
STRUCT_DEFAULTS: Dict[str, Any] = {
    "gate_opt": "none",
    "combine": "hard",
    "order_sampling": "soft",
}
_RECON_SAMPLING_KEYS = ("gate_sampling", "order_sampling", "oriented")

# Removed keys -> replacement (no backward compatibility).
_REMOVED = {
    "recon_gates": "recon.gate_sampling",
    "use_order_in_recon": "recon.order_sampling",
    "recon_order_sampling": "recon.order_sampling: oriented + recon.oriented",
    "struct_gates": "structure.combine",
}
# Removed from the structure block only (G_S is sampled inside the edge).
_REMOVED_STRUCT = {"gate_sampling": "structure.combine (soft | hard)"}


def _plain(x: Any) -> Dict[str, Any]:
    """Shallow plain dict of a mapping / OmegaConf node (None -> {})."""
    if x is None:
        return {}
    try:
        from omegaconf import DictConfig, OmegaConf
        if isinstance(x, DictConfig):
            return dict(OmegaConf.to_container(x, resolve=True))
    except ImportError:  # pragma: no cover
        pass
    return dict(x)


def _check_removed(block: Dict[str, Any], where: str) -> None:
    for old, new in _REMOVED.items():
        if old in block:
            raise ValueError(f"{where}.{old} is not a key: use adaptive_training.{new}.")


def _check(value: Any, allowed: tuple, where: str) -> str:
    if value not in allowed:
        raise ValueError(f"{where} must be one of {allowed}, got {value!r}.")
    return str(value)


def _check_oriented(o: Dict[str, Any], where: str) -> Dict[str, float]:
    unknown = set(o) - {"p_anticausal", "noise_scale"}
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}.")
    p, s = float(o["p_anticausal"]), float(o["noise_scale"])
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{where}.p_anticausal must be in [0, 1], got {p!r}.")
    if s < 0.0:
        raise ValueError(f"{where}.noise_scale must be >= 0, got {s!r}.")
    return {"p_anticausal": p, "noise_scale": s}



def _sampling(value, inherited=None):
    """Normalize nested sampling; scalar legacy modes remain accepted."""
    base = dict(inherited or {"mode": "none"})
    override = {"mode": value} if isinstance(value, str) else _plain(value)
    mode = _check(override.get("mode", base["mode"]), RECON_ORDER_SAMPLING,
                  "reconstruction.order_sampling.mode")
    opts = {**(base if base["mode"] == mode else {}), **override, "mode": mode}
    allowed = {"mode"} | ({"p_random", "p_random_final", "p_random_anneal_epochs"}
                          if mode == "guided" else
                          {"p_anticausal", "noise_scale"} if mode == "oriented" else set())
    if set(opts) - allowed:
        raise ValueError(f"order_sampling {mode}: incompatible keys {sorted(set(opts) - allowed)}")
    if mode == "guided":
        # Optional linear anneal p_random -> p_random_final over
        # p_random_anneal_epochs global epochs from the first guided phase
        # entry (keys absent = constant p_random).
        opts["p_random"] = float(opts.get("p_random", 0.5))
        for key in ("p_random", "p_random_final"):
            if key in opts:
                opts[key] = float(opts[key])
                if not 0 <= opts[key] <= 1:
                    raise ValueError(f"order_sampling.{key} must be in [0, 1].")
        if "p_random_anneal_epochs" in opts:
            opts["p_random_anneal_epochs"] = int(opts["p_random_anneal_epochs"])
            if opts["p_random_anneal_epochs"] < 0:
                raise ValueError("order_sampling.p_random_anneal_epochs must be >= 0.")
    return opts


def parse_stage_policy(ad: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Validate the ``adaptive_training`` stage policy.

    Returns ``{"recon": {...}, "structure": {...}, "phases": {phase: {...}}}``;
    ``phases`` holds the effective recon sampling of every reconstruction
    phase (``final_reconstruct`` inherits ``reconstruct``).
    """
    ad = _plain(ad)
    _check_removed(ad, "adaptive_training")
    recon_in = _plain(ad.get("recon"))
    struct_in = _plain(ad.get("structure"))
    _check_removed(recon_in, "adaptive_training.recon")
    _check_removed(struct_in, "adaptive_training.structure")
    unknown = set(recon_in) - set(RECON_DEFAULTS)
    if unknown:
        raise ValueError(f"adaptive_training.recon: unknown keys {sorted(unknown)}.")

    recon = {**RECON_DEFAULTS, **recon_in}
    recon["gate_opt"] = _check(recon["gate_opt"], RECON_GATE_OPTS,
                               "adaptive_training.recon.gate_opt")
    recon["gate_sampling"] = _check(recon["gate_sampling"], GATE_SAMPLING,
                                    "adaptive_training.recon.gate_sampling")
    recon["order_options"] = _sampling(recon["order_sampling"])
    recon["order_sampling"] = recon["order_options"]["mode"]
    recon["oriented"] = _check_oriented(
        {**RECON_DEFAULTS["oriented"], **_plain(recon_in.get("oriented"))},
        "adaptive_training.recon.oriented")
    if recon["order_sampling"] == "oriented":
        recon["oriented"] = _check_oriented(
            {**recon["oriented"], **{k: v for k, v in recon["order_options"].items()
                                    if k != "mode"}}, "recon.order_sampling")

    # ``structure`` is also the structure phase block: read the policy keys only.
    where = "adaptive_training.structure"
    for old, new in _REMOVED_STRUCT.items():
        if old in struct_in:
            raise ValueError(f"{where}.{old} was removed: use adaptive_training.{new}.")
    structure = {k: struct_in.get(k, v) for k, v in STRUCT_DEFAULTS.items()}
    structure["gate_opt"] = _check(structure["gate_opt"], STRUCT_GATE_OPTS, f"{where}.gate_opt")
    structure["combine"] = _check(structure["combine"], STRUCT_COMBINE, f"{where}.combine")
    structure["order_sampling"] = _check(structure["order_sampling"], STRUCT_ORDER_SAMPLING,
                                         f"{where}.order_sampling")
    # Both gate_opt 'none' is allowed: order-only ablation.

    blocks = {p: _plain(ad.get(p)) for p in RECON_PHASES}
    final_sampling = blocks["final_reconstruct"].get("order_sampling")
    blocks["final_reconstruct"] = {**blocks["reconstruct"], **blocks["final_reconstruct"]}
    blocks["final_reconstruct"]["order_sampling"] = final_sampling
    phases: Dict[str, Dict[str, Any]] = {}
    for phase in RECON_PHASES:
        blk, where = blocks[phase], f"adaptive_training.{phase}"
        parent = phases.get("reconstruct", recon) if phase == "final_reconstruct" else recon
        options = _sampling(blk.get("order_sampling"), parent["order_options"])
        _check_removed(blk, where)
        if "gate_opt" in blk:
            raise ValueError(f"{where}.gate_opt: gate_opt is global (adaptive_training.recon).")
        phases[phase] = {
            "gate_sampling": _check(blk.get("gate_sampling", recon["gate_sampling"]),
                                    GATE_SAMPLING, f"{where}.gate_sampling"),
            "order_sampling": options["mode"],
            "order_options": options,
            "oriented": _check_oriented({**recon["oriented"], **_plain(blk.get("oriented"))},
                                        f"{where}.oriented"),
        }
        if options["mode"] == "oriented":
            phases[phase]["oriented"] = _check_oriented(
                {**phases[phase]["oriented"], **{k: v for k, v in options.items()
                                                if k != "mode"}}, where)
    return {"recon": recon, "structure": structure, "phases": phases}


def resolve_gate_opts(config: Dict[str, Any]) -> Dict[str, str]:
    """Model kwargs ``{recon_gate_opt, struct_gate_opt, struct_combine}``
    from a full config."""
    pol = parse_stage_policy(_plain(config).get("adaptive_training"))
    return {"recon_gate_opt": pol["recon"]["gate_opt"],
            "struct_gate_opt": pol["structure"]["gate_opt"],
            "struct_combine": pol["structure"]["combine"]}
