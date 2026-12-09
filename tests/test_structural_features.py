"""Adaptive features: numerical and gradient-routing contracts."""
from types import SimpleNamespace
from test_adaptive_joint_schedule import tmp_path  # Workspace-local temporary fixture.
import pytest
import torch
from causaliT.training.core import gradient_flow as gflow
from causaliT.training.forecaster_utils.minibatch_aggregation import EpochHSICAggregator
from causaliT.training.forecaster_utils.structural_feature_optimization import (
    DEFAULTS, evaluate_features, fit_feature_tensors, phase_options, setup_features)
from causaliT.training.structural_losses import AntiAdjacencyConfig
from causaliT.utils.hsic_rff import MultiscaleRFF
from causaliT.utils.structural_features import AdaptiveRFF, feature_power


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(12)
    x = torch.randn(48, 3, generator=g, dtype=torch.float64)
    r = x.square() + 0.2 * torch.randn(48, 3, generator=g, dtype=torch.float64)
    return x, r, torch.triu(torch.ones(3, 3, dtype=x.dtype), diagonal=1)


def bank():
    return AdaptiveRFF(6, dim_per_scale=3, multipliers=(0.5, 1., 2.), seed=4).double()


def cfg():
    return AntiAdjacencyConfig(lam=1., nd="hard", terms="causal", null="per_pair",
                              transform="log_ratio", test="pairwise")


def test_initial_kernel_matches_seeded_baseline(data):
    x, _, _ = data
    f = bank()
    old = MultiscaleRFF(6, 3, (0.5, 1., 2.), seed=4)
    a = f.features(x, torch.ones(3))
    b = old.features(x, torch.ones(3))
    torch.testing.assert_close(a[:, 0] @ a[:, 0].T, b[:, 0] @ b[:, 0].T,
                               rtol=1e-6, atol=1e-8)
    assert not bool(f.initialized)


def test_fit_changes_only_features_and_improves_training_power(data):
    x, r, mask = data
    x.requires_grad_()
    r.requires_grad_()
    f = bank()
    old = [p.clone() for p in f.parameters()]
    opt = torch.optim.Adam(f.fitting_parameters(), lr=0.01)
    report = fit_feature_tensors(f, x, r, mask.T, opt, {**DEFAULTS, "steps_per_fit": 3})
    assert report["power_after"] > report["power_before"]
    assert any(not torch.equal(a, b) for a, b in zip(old, f.parameters()))
    assert x.grad is None and r.grad is None
    assert all(p.grad is None and not p.requires_grad for p in f.parameters())
    assert int(f.updates) == 3


def _loop_feature_power(features, x, r, support, floor):
    """Reference per-pair loop (the pre-vectorization implementation)."""
    phi = features.features(x, offset=0, detached=False)
    z = features.features(r, offset=x.shape[1], detached=False)
    phi, z = phi - phi.mean(0), z - z.mean(0)
    total = phi.new_zeros(())
    for t, s in (support > 0).nonzero():
        a, b = phi[:, s], z[:, t]
        c = a.T @ b / x.shape[0]
        v = 4 * ((a @ c) * b).sum(-1).var(unbiased=False)
        total = total + support[t, s] * c.square().sum() / (v + floor).sqrt()
    return total / support.sum()


@pytest.mark.parametrize("chunk", [2 ** 25, 1])
def test_vectorized_feature_power_matches_loop(data, chunk):
    x, r, mask = data
    f = bank()
    f.initialize(x, r)
    with torch.no_grad():
        f.bandwidth_logits.normal_(0, 0.5, generator=torch.Generator().manual_seed(1))
        f.weight_logits.normal_(0, 0.5, generator=torch.Generator().manual_seed(2))
    support = mask.T * torch.rand(mask.shape, dtype=x.dtype,
                                  generator=torch.Generator().manual_seed(3)).T
    params = f.fitting_parameters()
    for p in params:
        p.requires_grad_(True)
    ref = _loop_feature_power(f, x, r, support, 1e-6)
    g_ref = torch.autograd.grad(ref, params)
    new = feature_power(f, x, r, support, 1e-6, max_chunk_elems=chunk)
    g_new = torch.autograd.grad(new, params)
    torch.testing.assert_close(new, ref, rtol=1e-10, atol=1e-12)
    for a, b in zip(g_new, g_ref):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


def test_frozen_parameters_preserve_first_and_second_input_derivatives(data):
    x, r, _ = data
    f = bank()
    f.initialize(x, r)
    r.requires_grad_()
    value = f.features(r, offset=3).square().sum()
    grad = torch.autograd.grad(value, r, create_graph=True)[0]
    second = torch.autograd.grad(grad.square().sum(), r)[0]
    assert grad.abs().sum() > 0 and torch.isfinite(second).all()
    assert all(p.grad is None for p in f.parameters())


def test_aggregated_surrogate_matches_direct_gradient(data):
    x, r, mask = data
    f = bank()
    f.initialize(x, r)
    agg = EpochHSICAggregator(cfg(), {}, f)
    agg.begin(x, r, mask)
    module = SimpleNamespace(structural_features=f, anti_adjacency=cfg())
    theta = torch.tensor(0., dtype=x.dtype, requires_grad=True)
    direct, _, _ = evaluate_features(module, x, r + theta * x, mask)
    reference = torch.autograd.grad(direct, theta)[0]
    total = torch.zeros_like(theta)
    for ids in torch.arange(len(x)).split(11):
        loss = agg.step_loss(x[ids], r[ids] + theta * x[ids], mask)
        total += torch.autograd.grad(loss, theta)[0] * len(ids) / len(x)
    torch.testing.assert_close(total, reference, rtol=1e-7, atol=1e-9)
    f.version.add_(1)
    with pytest.raises(RuntimeError, match="Stale HSIC"):
        agg.step_loss(x, r, mask)


def test_state_roundtrip_and_readonly_inference(data):
    x, r, mask = data
    f = bank()
    fit_feature_tensors(f, x, r, mask.T, torch.optim.Adam(f.parameters()), DEFAULTS)
    restored = bank()
    restored.load_state_dict(f.state_dict())
    torch.testing.assert_close(restored.features(x), f.features(x))
    before = {k: v.clone() for k, v in restored.state_dict().items()}
    module = SimpleNamespace(structural_features=restored, anti_adjacency=cfg())
    with torch.inference_mode():
        loss, _, _ = evaluate_features(module, x, r, mask)
    assert torch.isfinite(loss)
    assert all(torch.equal(v, before[k]) for k, v in restored.state_dict().items())


def test_constant_and_empty_support(data):
    x, r, mask = data
    f = bank()
    opt = torch.optim.Adam(f.parameters())
    assert fit_feature_tensors(f, x, r, mask * 0, opt, DEFAULTS) == {}
    report = fit_feature_tensors(f, x * 0, r * 0, mask.T, opt, DEFAULTS)
    assert abs(report["power_after"]) < 1e-20


def test_detach_semantics_and_no_phase_inheritance():
    base = gflow.resolve_training({"gradient_flow": {
        "detach": {"structural_features": ["structural_loss"]}}})
    assert base.cut("structural_features", "structural_loss")
    assert not base.cut("structural_features", "feature_power")
    assert not base.model_cuts()
    frozen = gflow.resolve_phase(base, "structure", {"gradient_flow": {
        "detach": {"structural_features": "all"}}})
    assert frozen.cut("structural_features", "feature_power")
    gflow.resolve_phase(base, "reconstruct", {"gradient_flow": {
        "detach": {"structural_features": ["structural_loss"]}}})
    config = {"adaptive_training": {"reconstruct": {"optimize_structural_features": {"active": True}}}}
    assert phase_options(config, "reconstruct")["active"]
    assert not phase_options(config, "warmup")["active"]
    assert not phase_options(config, "final_reconstruct")["active"]


def test_fixed_conflicts_with_active_fitting():
    config = {"training": {"structural_features": {"backend": "adaptive_rff"},
                           "use_gradient_routing": True,
                           "gradient_flow": {"fixed": ["structural_features"]}},
              "adaptive_training": {"reconstruct": {"optimize_structural_features": {"active": True}}}}
    module = SimpleNamespace(aggregate_minibatches=True, anti_adjacency=cfg())
    with pytest.raises(ValueError, match="Fixed structural_features"):
        setup_features(module, config)


def test_real_forecaster_feature_optimizer_and_unrolled_gradients():
    from test_order_factorized_modes import _dual_forecaster
    from causaliT.training.forecasters.attention_selector_forecaster import AttentionSelectorForecaster
    base, batch = _dual_forecaster(
        aggregate_minibatches=True, anti_adjacency_nd="hard",
        anti_adjacency_null="per_pair", hsic_aggregation_opts={"rff_dim_per_scale": 2},
        structural_features={"backend": "adaptive_rff"},
        gradient_flow={"detach": {"structural_features": ["structural_loss"]}})
    config = base.config
    config.setdefault("adaptive_training", {})["reconstruct"] = {
        "optimize_structural_features": {"active": True, "steps_per_fit": 1}}
    m = AttentionSelectorForecaster(config)
    m.log = lambda *a, **k: None
    m.manual_backward = lambda loss, **kw: loss.backward(**kw)
    opts = m.configure_optimizers()
    assert len(opts) == 3
    m.optimizers = lambda: opts
    m.set_structural_feature_phase("reconstruct")
    fids = {id(p) for p in m._structural_feature_params}
    assert not fids.intersection(id(p) for p in m._reconstruction_params + m._structural_params)
    with torch.no_grad():
        x, r = m._order_residuals(batch[0], batch[1])
    f = m.structural_features
    fit_feature_tensors(f, x, r, m.model.order_attention()._last_M_hard.T,
                        opts[2], {**DEFAULTS, "steps_per_fit": 1})
    m.set_structural_feature_phase("structure")
    before = {k: v.clone() for k, v in f.state_dict().items()}
    m._xfit_loader = [batch]
    for p in m._reconstruction_params:
        p.requires_grad_(False)
    m._begin_hsic_aggregation_epoch()
    m.model.resample()
    m._step(batch=batch, stage="train")
    m._bi_level_step(batch)
    grad = m.model.order_attention().order_scores.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert all(torch.equal(v, before[k]) for k, v in f.state_dict().items())
    assert all(p.grad is None for p in f.parameters())
    m._end_hsic_aggregation_epoch()
    with torch.inference_mode():
        m._step(batch=batch, stage="val")
    restored = AttentionSelectorForecaster(config)
    restored.load_state_dict(m.state_dict())
    torch.testing.assert_close(restored.structural_features.sigma, f.sigma)


def test_lightning_reconstruction_fit_and_checkpoint(tmp_path):
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, TensorDataset
    from test_order_factorized_modes import _dual_forecaster
    from causaliT.training.forecasters.attention_selector_forecaster import AttentionSelectorForecaster

    base, batch = _dual_forecaster(
        aggregate_minibatches=True, anti_adjacency_nd="hard",
        anti_adjacency_null="per_pair", structural_grad="hsic",
        hsic_aggregation_opts={"rff_dim_per_scale": 2},
        structural_features={"backend": "adaptive_rff"},
        gradient_flow={"detach": {"structural_features": ["structural_loss"]}})
    config = base.config
    config["adaptive_training"]["reconstruct"] = {
        "optimize_structural_features": {"active": True, "steps_per_fit": 1, "max_samples": 16}}
    m = AttentionSelectorForecaster(config)
    m._next_cross_fit_batch = lambda: batch

    class Data(pl.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.train_ds = TensorDataset(*batch)

        def train_dataloader(self):
            return DataLoader(self.train_ds, batch_size=16)

        def val_dataloader(self):
            return DataLoader(self.train_ds, batch_size=16)

    class Phase(pl.Callback):
        def on_train_start(self, trainer, module):
            for p in module._structural_params:
                p.requires_grad_(False)
            module.set_structural_feature_phase("reconstruct")

        def on_validation_epoch_end(self, trainer, module):
            if not trainer.sanity_checking:
                assert int(module.structural_features.updates) == 1
                module.set_structural_feature_phase("structure")

    trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1,
                         limit_train_batches=1, limit_val_batches=1,
                         num_sanity_val_steps=1, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False,
                         callbacks=[Phase()], default_root_dir=str(tmp_path))
    trainer.fit(m, datamodule=Data())
    assert int(m.structural_features.updates) == 1
    assert all(p.grad is None and not p.requires_grad for p in m.structural_features.parameters())
    path = tmp_path / "features.ckpt"
    trainer.save_checkpoint(path)
    checkpoint = torch.load(path, weights_only=False)
    assert len(checkpoint["optimizer_states"]) == 3
    assert checkpoint["optimizer_states"][2]["state"]
    restored = AttentionSelectorForecaster(config)
    restored.on_load_checkpoint(checkpoint)
    restored.load_state_dict(checkpoint["state_dict"])
    torch.testing.assert_close(restored.structural_features.sigma, m.structural_features.sigma)
    restored_opts = restored.configure_optimizers()
    restored_opts[2].load_state_dict(checkpoint["optimizer_states"][2])
    restored.optimizers = lambda: restored_opts
    restored.set_structural_feature_phase("reconstruct", resume=True)
    assert restored_opts[2].state
    restored.set_structural_feature_phase("reconstruct", resume=False)
    assert not restored_opts[2].state
    # Standalone validation must not fit even with a stale active phase.
    m._feature_phase = m._feature_epoch_phase = "reconstruct"
    m.structural_features.fit_epoch.fill_(-1)
    before = {k: v.clone() for k, v in m.structural_features.state_dict().items()}
    trainer.validate(m, datamodule=Data(), verbose=False)
    assert all(torch.equal(v, before[k]) for k, v in m.structural_features.state_dict().items())


def test_nonfinite_update_rolls_back_parameters_and_moments(data):
    x, r, mask = data
    f = bank()
    f.initialize(x, r)
    before = [p.clone() for p in f.parameters()]

    class BadOptimizer(torch.optim.Adam):
        def step(self, closure=None):
            super().step(closure)
            with torch.no_grad():
                self.param_groups[0]["params"][0].fill_(float("nan"))

    opt = BadOptimizer(f.fitting_parameters())
    report = fit_feature_tensors(f, x, r, mask.T, opt, DEFAULTS)
    assert report["fit_steps"] == 0 and not opt.state
    assert all(torch.equal(a, b) for a, b in zip(before, f.parameters()))
