"""Config and isolated reconstruction-side structural feature fitting."""

import copy
import math

import torch
from torch.utils.data import DataLoader, Subset

from causaliT.training.core import gradient_flow as gflow
from causaliT.training.core.optimizer_factory import make_optimizer, SUPPORTED_OPTIMIZERS
from causaliT.utils.structural_features import AdaptiveRFF, feature_power


DEFAULTS = dict(active=False, objective="power", optimizer="adam", lr=1e-3,
                weight_decay=0., every_n_epochs=1, steps_per_fit=5,
                max_samples=2048, variance_floor=1e-6, regularization=1e-3,
                grad_clip_norm=1., pair_support="current_order", seed=0)
RECON_PHASES = ("reconstruct", "warmup", "final_reconstruct")


def phase_options(config, phase):
    # Do not inherit active from reconstruct into warmup/final_reconstruct.
    raw = dict(config.get("adaptive_training", {}).get(phase, {}).get(
        "optimize_structural_features", {}) or {})
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown optimize_structural_features keys: {sorted(unknown)}")
    opts = {**DEFAULTS, **raw}
    if not isinstance(opts["active"], bool):
        raise ValueError("optimize_structural_features.active must be boolean.")
    if opts["objective"] != "power" or opts["pair_support"] != "current_order":
        raise ValueError("Only objective=power and pair_support=current_order are supported.")
    if opts["optimizer"] not in SUPPORTED_OPTIMIZERS:
        raise ValueError("Unsupported structural feature optimizer.")
    for key in ("every_n_epochs", "steps_per_fit", "max_samples", "seed"):
        if isinstance(opts[key], bool) or not isinstance(opts[key], int):
            raise ValueError(f"{key} must be an integer.")
    if min(opts[k] for k in ("every_n_epochs", "steps_per_fit")) < 1 or opts["max_samples"] < 4:
        raise ValueError("Positive fitting intervals/steps and max_samples >= 4 required.")
    for key in ("lr", "variance_floor", "regularization", "grad_clip_norm", "weight_decay"):
        value = float(opts[key])
        if not math.isfinite(value) or value < 0 or (key in ("lr", "variance_floor", "grad_clip_norm") and value == 0):
            raise ValueError(f"Invalid structural feature {key}: {value}")
        opts[key] = value
    return opts


def setup_features(module, config):
    """Register the feature map before optimizers/checkpoint loading."""
    tr = config["training"]
    raw = dict(tr.get("structural_features", {}) or {})
    backend = raw.pop("backend", "fixed")
    allowed = {"learn_bandwidths", "learn_scale_weights", "bandwidth_factor_bounds", "baseline_weight"}
    if set(raw) - allowed:
        raise ValueError(f"Unknown structural_features keys: {sorted(set(raw) - allowed)}")
    options = {p: phase_options(config, p) for p in RECON_PHASES + ("structure", "joint")}
    for p in ("structure", "joint"):
        if options[p]["active"]:
            raise ValueError("Feature optimization is only supported in reconstruction phases.")
    active = any(o["active"] for o in options.values())
    if backend not in ("fixed", "adaptive_rff"):
        raise ValueError("structural_features.backend must be fixed or adaptive_rff.")
    if backend == "fixed":
        if active or raw:
            raise ValueError("Feature optimization/options require backend=adaptive_rff.")
        return None
    for key in ("learn_bandwidths", "learn_scale_weights"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"structural_features.{key} must be boolean.")
    aa = module.anti_adjacency
    if not module.aggregate_minibatches or aa.test != "pairwise" or aa.terms != "causal":
        raise ValueError("adaptive_rff requires aggregated pairwise causal-only HSIC.")
    if not tr.get("use_gradient_routing", False):
        raise ValueError("adaptive_rff requires gradient routing.")
    from causaliT.training.forecaster_utils.running_bandwidth import RunningBandwidth
    if tr.get("hsic_freeze_bandwidth", False) or RunningBandwidth.from_config(tr).active:
        raise ValueError("adaptive_rff owns bandwidths; disable other bandwidth updates.")
    optimizer_types = {o["optimizer"] for o in options.values() if o["active"]}
    if len(optimizer_types) > 1:
        raise ValueError("Use the same structural feature optimizer type in every enabled phase.")
    base = gflow.resolve_training(tr)
    if active and "structural_features" in base.fixed:
        raise ValueError("Fixed structural_features cannot have active feature optimization.")
    ad = config.get("adaptive_training", {})
    for p, opts in options.items():
        block = ad.get(p, {}) or {}
        flow = gflow.resolve_phase(base, p, block)
        if opts["active"] and flow.cut("structural_features", "feature_power"):
            raise ValueError(f"{p}: feature_power is detached but feature optimization is active.")
        if p in ("structure", "joint") and "structural_features" not in flow.fixed and not flow.cut("structural_features", "structural_loss"):
            raise ValueError(f"{p}: explicitly detach structural_features from structural_loss (or all).")
        if block.get("hsic_freeze_bandwidth", False):
            raise ValueError("adaptive_rff cannot use phase bandwidth refresh/freeze settings.")
    if any(ad.get("structure", {}).get(k, False) for k in ("l0_gate_on_hsic", "kappa_gate_on_hsic")):
        raise ValueError("adaptive_rff does not support cross-cycle HSIC gates; kernels change across cycles.")
    if active and not ad:
        raise ValueError("Feature fitting requires adaptive_training.")
    agg = dict(tr.get("hsic_aggregation_opts", {}) or {})
    return AdaptiveRFF(2 * module.model.order_attention().num_nodes,
                       dim_per_scale=agg.get("rff_dim_per_scale", 32),
                       multipliers=agg.get("bandwidth_multipliers", (0.25, 0.5, 1., 2., 4.)),
                       seed=agg.get("seed", 0), **raw)


def make_feature_optimizer(module):
    if getattr(module, "structural_features", None) is None:
        return None
    opts = next((phase_options(module.config, p) for p in RECON_PHASES
                 if phase_options(module.config, p)["active"]), None)
    if opts is None:
        return None
    return make_optimizer(module.structural_features.fitting_parameters(),
                          optimizer_type=opts["optimizer"], lr=opts["lr"],
                          weight_decay=opts["weight_decay"])



def set_feature_phase(module, phase, resume=False):
    features = getattr(module, "structural_features", None)
    if features is None:
        return
    if phase in ("structure", "joint") and not bool(features.initialized):
        raise ValueError("adaptive_rff must be fitted in reconstruction or loaded from a fitted checkpoint before structure/joint.")
    module._feature_phase = phase
    opts = phase_options(module.config, phase)
    block = module.config.get("adaptive_training", {}).get(phase, {})
    flow = gflow.resolve_phase(gflow.resolve_training(module.config["training"]), phase, block)
    if opts["active"] and ("structural_features" in flow.fixed or flow.cut("structural_features", "feature_power")):
        raise ValueError("Active feature fitting conflicts with fixed/detached feature parameters.")
    features.requires_grad_(False)
    for p in features.parameters():
        p.grad = None
    module._hsic_agg.clear()
    if opts["active"] and not resume:
        optimizers = module.optimizers()
        if len(optimizers) != 3:
            raise RuntimeError("Active structural features require a third optimizer.")
        opt = getattr(optimizers[2], "optimizer", optimizers[2])
        opt.state.clear()
        for group in opt.param_groups:
            group.update(lr=opts["lr"], weight_decay=opts["weight_decay"])


def fit_feature_tensors(features, x, r, support, optimizer, opts, backward=None):
    """Isolated fitting block; rollback parameters and moments on nonfinite steps."""
    if len(x) < 4 or not bool((support > 0).any()):
        return {}
    x, r, support = x.detach(), r.detach(), support.detach()
    if not bool(torch.isfinite(x).all() & torch.isfinite(r).all()):
        return {}
    features.initialize(x, r)
    params = features.fitting_parameters()
    raw_opt = getattr(optimizer, "optimizer", optimizer)
    for p in params:
        p.requires_grad_(True)
    before = None
    accepted = 0
    norm = torch.tensor(0.)
    floor = opts["variance_floor"]
    saved = None  # (params, optimizer state) before the last unverified step

    def rollback():
        with torch.no_grad():
            for p, old in zip(params, saved[0]):
                p.copy_(old)
        raw_opt.load_state_dict(saved[1])

    def accept():
        nonlocal accepted
        features.version.add_(1)
        features.updates.add_(1)
        accepted += 1

    try:
        # The forward of step k also validates the update of step k-1, so
        # every step costs one power evaluation (plus one final check).
        with torch.enable_grad():
            for _ in range(opts["steps_per_fit"]):
                optimizer.zero_grad(set_to_none=True)
                power = feature_power(features, x, r, support, floor)
                loss = -power + opts["regularization"] * features.penalty()
                finite = bool(torch.isfinite(loss)) and all(
                    bool(torch.isfinite(p).all()) for p in params)
                if saved is not None:
                    if not finite:
                        rollback()
                        saved = None
                        break
                    accept()
                    saved = None
                if not finite:
                    break
                if before is None:
                    before = float(power.detach())
                (backward or (lambda value: value.backward()))(loss)
                norm = torch.nn.utils.clip_grad_norm_(params, opts["grad_clip_norm"])
                if not bool(torch.isfinite(norm)):
                    break
                saved = ([p.detach().clone() for p in params],
                         copy.deepcopy(raw_opt.state_dict()))
                optimizer.step()
        if before is None:
            return {}
        with torch.no_grad():
            after = feature_power(features, x, r, support, floor)
            if saved is not None:
                valid = bool(torch.isfinite(after)) and all(
                    bool(torch.isfinite(p).all()) for p in params)
                if valid:
                    accept()
                else:
                    rollback()
                    after = feature_power(features, x, r, support, floor)
        return {"power_before": before, "power_after": float(after),
                "fit_steps": float(accepted), "version": float(features.version),
                "bandwidth_factor_min": float(features.factors(True).min()),
                "bandwidth_factor_max": float(features.factors(True).max()),
                "gradient_norm": float(norm), "updates": float(features.updates),
                "scale_weight_min": float(features.weight_logits.detach().softmax(-1).min()),
                "scale_weight_max": float(features.weight_logits.detach().softmax(-1).max())}
    finally:
        optimizer.zero_grad(set_to_none=True)
        features.requires_grad_(False)


def maybe_fit_features(module):
    """Fit once per enabled epoch, before validation can switch the phase."""
    features = getattr(module, "structural_features", None)
    phase = getattr(module, "_feature_phase", None)
    if (features is None or phase not in RECON_PHASES
            or phase != getattr(module, "_feature_epoch_phase", None)):
        return
    trainer = module.trainer
    if trainer.state.fn != "fit":
        return  # Standalone validate/test must never update feature state.
    opts = phase_options(module.config, phase)
    epoch = int(module.current_epoch)
    if (not opts["active"] or trainer.sanity_checking or int(features.fit_epoch) == epoch
            or (epoch + 1) % opts["every_n_epochs"]):
        return
    if trainer.world_size != 1:
        raise RuntimeError("Structural feature fitting currently supports one process only.")
    if str(trainer.precision) not in ("32-true", "64-true", "32", "64"):
        raise RuntimeError("Structural feature fitting currently requires full precision (32/64).")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Structural feature fitting requires Trainer(inference_mode=False).")
    dm = trainer.datamodule
    ds = getattr(dm, "_xfit_ds_a", None)
    if ds is None:
        ds = dm.train_ds
    generator = torch.Generator().manual_seed(opts["seed"] + epoch)
    indices = torch.randperm(len(ds), generator=generator)[:opts["max_samples"]].tolist()
    if len(indices) < 4:
        return
    loader = DataLoader(Subset(ds, indices), batch_size=min(256, opts["max_samples"]),
                        shuffle=False, num_workers=0)
    from causaliT.training.forecaster_utils.order_path_training import structural_forward
    oa = module.model.order_attention()
    old_order = getattr(oa, "_epoch_P_hard", None)
    old_noise = oa._noise
    modes = [(m, m.training) for m in module.model.modules()]
    targets, residuals = [], []
    try:
        module.model.eval()
        with torch.no_grad(), structural_forward(module.model):
            P = oa.sample_epoch_order()
            oa.set_epoch_order(P)
            for batch in loader:
                t, r = module._order_residuals(batch[0].to(module.device), batch[1].to(module.device))
                targets.append(t.reshape(-1, oa.num_nodes))
                residuals.append(r.reshape(-1, oa.num_nodes))
            # Eval forwards use a noiseless order; use their actual support.
            support = oa._last_M_hard.T.detach().clone()
    finally:
        oa.set_epoch_order(old_order)
        oa._noise = old_noise
        for m, training in modes:
            m.training = training
    if not targets:
        return
    stats = fit_feature_tensors(features, torch.cat(targets), torch.cat(residuals),
                                support, module.optimizers()[2], opts, module.manual_backward)
    features.fit_epoch.fill_(epoch)
    module._hsic_agg.clear()
    for key, value in stats.items():
        module.log(f"features/{key}", value, on_step=False, on_epoch=True)


def evaluate_features(module, x, r, mask):
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False), torch.no_grad():
            return _evaluate_features(module, x.clone(), r.clone(), mask.clone())
    return _evaluate_features(module, x, r, mask)


def _evaluate_features(module, x, r, mask):
    """Direct learned-kernel loss for evaluation and noncached forwards.

    The null scale is detached, matching the aggregated surrogate contract. A
    local aggregator provides logging stats without mutating the training cache.
    """
    from causaliT.training.forecaster_utils.minibatch_aggregation import (
        EpochHSICAggregator, pairwise_objective)
    from causaliT.utils.hsic_rff import cross_covariance
    probe = EpochHSICAggregator(module.anti_adjacency, {}, module.structural_features)
    stats = probe.begin(x.detach(), r.detach(), mask.detach())
    st = probe.state
    phi = probe._src_feats(x.detach(), st)
    z = probe._res_feats(r, st)
    c = cross_covariance(phi, z)[0]
    h = c.square().sum((-1, -2))
    loss = pairwise_objective(h, st["nu"], mask, module.anti_adjacency)[0]
    residual = pairwise_objective(h, st["nu"], mask.detach(), module.anti_adjacency)[0]
    weight = pairwise_objective(h.detach(), st["nu"], mask, module.anti_adjacency)[0]
    return loss, stats, {"c_path": loss, "c_residual": residual, "c_weight": weight}
