"""Tests for the bi-level (DARTS second-order) structural gradient.

Covers ``training.structural_grad: hsic_unrolled`` in the
AttentionSelectorForecaster: config guards, the gradient written by
``_bi_level_step`` (scaling, rest-term additivity, no-mutation of theta_R,
determinism), fold-B consumption, and the default first-order path staying
byte-identical.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_bilevel_probe import _model, _qbatches

from causaliT.training.core.gradient_routing import classify_parameters
from causaliT.training.forecasters.attention_selector_forecaster import (
    AttentionSelectorForecaster,
)


def _bilevel_model(**overrides):
    """Toy SVFA forecaster with routing + structural_grad='hsic_unrolled'."""
    m = _model()
    cfg = m.config
    cfg["model"]["kwargs"]["homogeneous_nodes"] = True
    cfg["training"]["use_gradient_routing"] = True
    cfg["training"]["structural_grad"] = "hsic_unrolled"
    cfg["training"]["unrolled"] = {"inner_lr": 1e-3, "fd_epsilon": 1e-2}
    cfg["training"].update(overrides)
    torch.manual_seed(0)
    m2 = AttentionSelectorForecaster(cfg)
    m2.log = lambda *a, **k: None     # no Trainer attached in unit tests
    return m2


def _attach_optimizers(m, lr=1e-3):
    sp, rp = classify_parameters(m.model, verbose=False)
    opt_r = torch.optim.SGD(rp, lr=lr)
    opt_s = torch.optim.SGD(sp, lr=lr)
    m.optimizers = lambda: (opt_r, opt_s)
    m.manual_backward = (
        lambda loss, retain_graph=False: loss.backward(
            retain_graph=retain_graph))
    return sp, rp


class TestConfigGuards:
    def test_default_is_first_order(self):
        m = _model()
        assert m.structural_grad == "hsic"

    def test_invalid_value_raises(self):
        m = _model()
        m.config["training"]["structural_grad"] = "darts"
        with pytest.raises(ValueError, match="structural_grad"):
            AttentionSelectorForecaster(m.config)

    def test_requires_gradient_routing(self):
        m = _model()
        m.config["training"]["use_gradient_routing"] = False
        m.config["training"]["structural_grad"] = "hsic_unrolled"
        with pytest.raises(ValueError, match="use_gradient_routing"):
            AttentionSelectorForecaster(m.config)


class TestBiLevelGrads:
    def test_finite_scaled_and_corrected(self):
        """_bi_level_step writes finite grads = scale * unrolled-HSIC + rest,
        and the correction actually enters (differs from first-order)."""
        m = _bilevel_model()
        batch = _qbatches(1)[0]
        m.train()
        m._step(batch=batch, stage="train")
        struct = [p for p in m._structural_params if p.requires_grad]
        # First-order reference BEFORE _bi_level_step consumes the graph.
        g_first = torch.autograd.grad(
            m._last_hsic_reg, struct, retain_graph=True, allow_unused=True)
        m._bi_level_step(batch)
        any_correction = False
        for p, gf in zip(struct, g_first):
            assert p.grad is not None and torch.isfinite(p.grad).all()
            if gf is None or float(gf.abs().sum()) == 0.0:
                continue
            cos = float((p.grad * gf).sum() / (p.grad.norm() * gf.norm()
                                               + 1e-30))
            if cos < 0.999999:
                any_correction = True
        assert any_correction

    def test_no_mutation_and_determinism(self):
        """theta_R values/version counters untouched; repeated call identical
        after the one-time warm-up (mirrors the shadow-path invariant)."""
        m = _bilevel_model()
        batch = _qbatches(1)[0]
        _, recon = classify_parameters(m.model, verbose=False)
        m.train()
        m._step(batch=batch, stage="train")
        before = [(p.detach().clone(), p._version) for p in recon]
        m._bi_level_step(batch)          # warm-up (consumes the graph)
        for p in m._structural_params:
            p.grad = None
        m._step(batch=batch, stage="train")   # fresh graph for each call
        m._bi_level_step(batch)
        g1 = [p.grad.clone() if p.grad is not None else None
              for p in m._structural_params]
        for p in m._structural_params:
            p.grad = None
        m._step(batch=batch, stage="train")
        m._bi_level_step(batch)
        g2 = [p.grad for p in m._structural_params]
        for (val, ver), p in zip(before, recon):
            assert torch.equal(val, p.detach())
            assert p._version == ver
        for a, b in zip(g1, g2):
            if a is None:
                assert b is None
            else:
                assert torch.allclose(a, b, atol=1e-6)

    def test_registered_tensors_restored(self):
        """Every module must still see its OWN registered Parameter after the
        unrolled passes (functional_call leaked overrides into submodules
        registered under two paths, e.g. the SVFA value embedding), and a
        repeated first-order step must be unchanged."""
        m = _bilevel_model()
        batch = _qbatches(1)[0]
        m.train()
        before = [(mod, name, p) for mod in m.modules()
                  for name, p in mod._parameters.items() if p is not None]
        torch.manual_seed(3)
        m._step(batch=batch, stage="train")
        hsic_ref = float(m._last_hsic_reg)
        m._bi_level_step(batch)
        for mod, name, p in before:
            assert getattr(mod, name) is p, f"{type(mod).__name__}.{name} leaked"
        torch.manual_seed(3)
        m._step(batch=batch, stage="train")
        assert float(m._last_hsic_reg) == hsic_ref

    def test_no_module_registered_twice(self):
        """Every parameter has exactly ONE name (functional_call cannot
        restore a module reachable through two paths)."""
        m = _bilevel_model()
        seen = {}
        for name, p in m.named_parameters(remove_duplicate=False):
            seen.setdefault(id(p), []).append(name)
        dup = [v for v in seen.values() if len(v) > 1]
        assert not dup, f"parameters with several names: {dup}"


    def test_legacy_duplicate_keys_load(self):
        """Checkpoints from before the single-registration fix carry the
        duplicate role-list keys: they must load strictly and drop them."""
        m = _bilevel_model()
        sd = m.state_dict()
        legacy = dict(sd)
        for key, val in sd.items():
            if ".embed_modules_list." in key:
                for alias in ("value_modules_list", "structure_modules_list"):
                    legacy[key.replace("embed_modules_list", alias)] = val
        assert len(legacy) > len(sd)
        fresh = _bilevel_model()
        fresh.load_state_dict(legacy, strict=True)
        for key, val in sd.items():
            assert torch.equal(fresh.state_dict()[key], val)


class TestInnerLr:
    def test_default_is_recon_lr(self):
        m = _bilevel_model(lr=3e-4, unrolled={"fd_epsilon": 1e-2})
        assert m._unrolled_inner_lr == "recon"
        assert m._unrolled_eta() == pytest.approx(3e-4)

    def test_explicit_recon_and_float(self):
        m = _bilevel_model(lr=3e-4, unrolled={"inner_lr": "recon"})
        assert m._unrolled_eta() == pytest.approx(3e-4)
        m = _bilevel_model(unrolled={"inner_lr": 0.05})
        assert m._unrolled_eta() == pytest.approx(0.05)

    def test_recon_live_follows_optimizer(self):
        m = _bilevel_model(lr=3e-4, unrolled={"inner_lr": "recon_live"})
        _attach_optimizers(m, lr=1e-3)
        assert m._unrolled_eta() == pytest.approx(1e-3)
        m.optimizers()[0].param_groups[0]["lr"] = 2e-5   # e.g. a scheduler
        assert m._unrolled_eta() == pytest.approx(2e-5)

    def test_invalid_values_raise(self):
        with pytest.raises(ValueError, match="inner_lr"):
            _bilevel_model(unrolled={"inner_lr": "adam"})
        with pytest.raises(ValueError, match="inner_lr"):
            _bilevel_model(unrolled={"inner_lr": -1.0})

    def test_recon_live_used_in_unrolled_step(self):
        """The unrolled gradient with recon_live (optimizer lr = x) equals the
        one with a fixed inner_lr = x, and differs from inner_lr = 0."""
        batch = _qbatches(1)[0]

        def grads(inner_lr, opt_lr=1e-3):
            m = _bilevel_model(unrolled={"inner_lr": inner_lr, "fd_epsilon": 1e-2})
            _attach_optimizers(m, lr=opt_lr)
            m.train()
            torch.manual_seed(7)
            m._step(batch=batch, stage="train")
            struct = [p for p in m._structural_params if p.requires_grad]
            return [g for g in m._darts_second_order_grads(batch[0], batch[1], struct)
                    if g is not None]

        live = grads("recon_live", opt_lr=0.2)
        fixed = grads(0.2)
        zero = grads(0.0)
        assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(live, fixed))
        assert any(not torch.allclose(a, b, atol=1e-7) for a, b in zip(live, zero))


class TestBiLevelRest:
    def test_rest_terms_added(self):
        """With lambda_l0 > 0 the L0 gradient must ride along (live graph)."""
        m = _bilevel_model(lambda_l0=0.5)
        batch = _qbatches(1)[0]
        m.train()
        m._step(batch=batch, stage="train")
        m._bi_level_step(batch)
        struct = [p for p in m._structural_params if p.requires_grad]
        g_hsic_only = m._darts_second_order_grads(batch[0], batch[1], struct)
        scale = m.lambda_hsic * (1.0 - m.lambda_struct_recon)
        differs = any(
            p.grad is not None and gh is not None
            and not torch.allclose(p.grad, scale * gh, atol=1e-7)
            for p, gh in zip(struct, g_hsic_only)
        )
        assert differs   # the rest terms changed at least one gradient


class TestTrainingStepIntegration:
    @pytest.mark.parametrize("enabled,warmup,masked", [
        (True, 0, True), (True, 10, False), (False, 0, False),
    ])
    def test_standalone_unrolled_uses_main_pair_mask(
            self, monkeypatch, enabled, warmup, masked):
        """Unrolled HSIC honors masking without a commit controller."""
        import causaliT.training.forecasters.attention_selector_forecaster as module

        m = _bilevel_model(
            hsic_aggregation="plain", hsic_exclude_descendants=enabled,
            hsic_descendant_warmup_epochs=warmup,
            hsic_descendant_min_kept_frac=0.0,
        )
        assert not m.centroid_commit_enabled and not m._gate_enabled
        assert m._commit_source == "hsic"
        n = m.model.S_seq_len + m.model.X_seq_len
        score = torch.zeros(n, n)
        score[1, 0] = 1.0
        score[2, 1] = 1.0
        builder = m._build_hsic_descendant_mask
        monkeypatch.setattr(m, "_build_hsic_descendant_mask",
                            lambda *_: builder(score))
        seen = []
        original = module.hsic_cross_per_pair

        def capture(*args, **kwargs):
            seen.append(kwargs.get("pair_mask"))
            return original(*args, **kwargs)

        monkeypatch.setattr(module, "hsic_cross_per_pair", capture)
        batch = _qbatches(1)[0]
        m.train()
        m._step(batch=batch, stage="train")
        main_mask = seen[-1]
        if masked:
            assert main_mask is not None
            assert not main_mask.requires_grad
            assert torch.equal(m._last_probe_pair_mask, main_mask)
            assert bool((main_mask.diagonal() == 0).all())
            assert main_mask[0, 2] == 0  # transitive descendant
            assert main_mask[2, 0] == 1  # ancestor retained
        else:
            assert main_mask is None
            assert m._last_probe_pair_mask is None
        seen.clear()
        m._bi_level_step(batch)
        assert seen, "the unrolled HSIC pass must be exercised"
        for mask in seen:
            if masked:
                assert torch.equal(mask, main_mask)
            else:
                assert mask is None

    def test_end_to_end_routed_step(self):
        """Full routing training_step in bi-level mode: both optimizers step,
        the retained main graph survives the virtual passes."""
        m = _bilevel_model()
        _attach_optimizers(m)
        loss = m.training_step(_qbatches(1)[0], 0)
        assert torch.isfinite(torch.as_tensor(loss))

    def test_fold_b_batch_is_used(self):
        """When cross-fitting yields a fold-B batch, _bi_level_step receives
        THAT batch, not the fold-A training batch."""
        m = _bilevel_model()
        _attach_optimizers(m)
        batch_a, batch_b = _qbatches(2)
        seen = {}
        orig = m._bi_level_step
        m._bi_level_step = lambda b: (seen.setdefault("batch", b), orig(b))[1]
        m._next_cross_fit_batch = lambda: [batch_b[0], batch_b[1]]
        m.training_step(batch_a, 0)
        assert seen["batch"][0] is batch_b[0]

    def test_default_path_ignores_bi_level(self):
        """structural_grad='hsic' (default) never calls _bi_level_step."""
        m = _model()
        cfg = m.config
        cfg["training"]["use_gradient_routing"] = True
        torch.manual_seed(0)
        m2 = AttentionSelectorForecaster(cfg)
        m2.log = lambda *a, **k: None
        _attach_optimizers(m2)
        calls = []
        m2._bi_level_step = lambda b: calls.append(1)
        loss = m2.training_step(_qbatches(1)[0], 0)
        assert torch.isfinite(torch.as_tensor(loss))
        assert calls == []
