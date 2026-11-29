"""Small deterministic checks of streaming structural diagnostics."""

import torch

from causaliT.training.forecaster_utils.structural_dynamics import StructuralDynamics


def test_default_lags_and_explicit_opt_out():
    assert StructuralDynamics().lags == (1, 10, 100)
    tracker = StructuralDynamics(lags=[])
    p = torch.nn.Parameter(torch.zeros(2))
    tracker.before_update([("p", p)])
    metrics = tracker.after_update([("p", p)])
    assert not any("msd_lag_" in key for key in metrics)
    assert len(tracker.motion["p"]["history"]) == 0


def test_gradient_moments_match_explicit_weighted_history():
    tracker = StructuralDynamics(beta=0.5, warmup=2)
    p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    history = []
    for g in ([1., 2., 0.], [3., -1., 0.], [2., 4., 0.]):
        p.grad = torch.tensor(g, dtype=torch.float64)
        original = p.grad.clone()
        history.append(original)
        metrics = tracker.gradients([("p", p)])
        torch.testing.assert_close(p.grad, original)
    weights = torch.tensor([0.25, 0.5, 1.], dtype=torch.float64)
    weights /= weights.sum()
    values = torch.stack(history)
    mean = (values * weights[:, None]).sum(0)
    var = ((values - mean).square() * weights[:, None]).sum(0)
    snr = mean.abs() / (var.sqrt() + tracker.eps)
    torch.testing.assert_close(tracker.grad["p"]["mean"], mean)
    torch.testing.assert_close(tracker.grad["p"]["var"], var)
    torch.testing.assert_close(metrics["grad_snr_median"], snr.median())
    torch.testing.assert_close(metrics["grad_snr_std"], snr.std(unbiased=False))
    assert not tracker.grad["p"]["mean"].requires_grad


def test_innovation_uses_previous_signal_and_breaks_on_missing_gradient():
    tracker = StructuralDynamics(beta=0., warmup=2)
    p = torch.nn.Parameter(torch.zeros(2))
    for value in (0., 1., 2.):
        p.grad = torch.full_like(p, value)
        metrics = tracker.gradients([("p", p)])
    assert metrics["innovation_autocorr_lag1"] == 1
    p.grad = torch.zeros_like(p)
    metrics = tracker.gradients([("p", p)])
    assert metrics["innovation_autocorr_lag1"] == -1
    p.grad = None
    assert tracker.gradients([("p", p)]) == {}
    p.grad = torch.ones_like(p)
    assert "innovation_autocorr_lag1" not in tracker.gradients([("p", p)])


def test_motion_matches_explicit_history_and_resume():
    tracker = StructuralDynamics(lags=[1, 2])
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    history = [p.detach().clone()]
    for step in range(1, 5):
        tracker.before_update([("p", p)])
        with torch.no_grad():
            p.add_(torch.tensor([1., -2.]))
        metrics = tracker.after_update([("p", p)])
        expected = torch.stack([(p.detach() - old).square().mean() for old in history]).mean()
        torch.testing.assert_close(metrics["msd_history"], expected)
        torch.testing.assert_close(metrics["msd_initial"], (p.detach() - history[0]).square().mean())
        assert metrics["update_msd"] == 2.5
        if step >= 2:
            assert metrics["msd_lag_2"] == 10
        history.append(p.detach().clone())
        resumed = StructuralDynamics(lags=[1, 2])
        resumed.load_state_dict(tracker.state_dict())
        tracker = resumed


def test_diagnostics_do_not_change_optimizer_updates():
    a = torch.nn.Parameter(torch.tensor([1., -2.]))
    b = torch.nn.Parameter(a.detach().clone())
    opt_a, opt_b = torch.optim.SGD([a], lr=0.1), torch.optim.SGD([b], lr=0.1)
    tracker = StructuralDynamics()
    for _ in range(3):
        opt_a.zero_grad()
        opt_b.zero_grad()
        a.square().sum().backward()
        b.square().sum().backward()
        tracker.gradients([("a", a)])
        tracker.before_update([("a", a)])
        opt_a.step()
        opt_b.step()
        tracker.after_update([("a", a)])
        torch.testing.assert_close(a, b)