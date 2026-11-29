"""Unit tests for the running (EMA) HSIC bandwidth tracker."""

import pytest
import torch

from causaliT.training.forecaster_utils.running_bandwidth import RunningBandwidth
from causaliT.utils.hsic_bandwidth_logging import observe_residual_bandwidths


def test_defaults_are_inactive():
    rb = RunningBandwidth.from_config({})
    assert not rb.active
    assert not rb.initialized


@pytest.mark.parametrize("cfg", [
    {"hsic_bandwidth_source": "reconstruction"},
    {"hsic_bandwidth_momentum": 0.9},
    {"hsic_bandwidth_min": 0.1},
    {"hsic_bandwidth_max": 2.0},
])
def test_any_option_activates(cfg):
    assert RunningBandwidth.from_config(cfg).active


def test_first_update_equals_batch_median():
    torch.manual_seed(0)
    rb = RunningBandwidth(momentum=0.9)
    src, res = torch.randn(64, 3), torch.randn(64, 2)
    raw, sig_src, sig_res = rb.update(src, res)
    assert torch.allclose(sig_res, RunningBandwidth.batch_medians(res))
    assert torch.allclose(sig_src, RunningBandwidth.batch_medians(src))
    assert torch.allclose(raw, sig_res)


def test_ema_math():
    torch.manual_seed(0)
    m = 0.8
    rb = RunningBandwidth(momentum=m)
    r1, r2 = torch.randn(64, 2), 3.0 * torch.randn(64, 2)
    rb.update(torch.randn(64, 2), r1)
    _, _, sig = rb.update(torch.randn(64, 2), r2)
    expected = (m * RunningBandwidth.batch_medians(r1)
                + (1 - m) * RunningBandwidth.batch_medians(r2))
    assert torch.allclose(sig, expected)


def test_no_momentum_tracks_last_batch():
    rb = RunningBandwidth(sigma_min=1e-6)
    rb.update(torch.randn(32, 2), torch.randn(32, 2))
    r = 5.0 * torch.randn(32, 2)
    _, _, sig = rb.update(torch.randn(32, 2), r)
    assert torch.allclose(sig, RunningBandwidth.batch_medians(r))


def test_clamp_and_clamp_fraction():
    rb = RunningBandwidth(sigma_min=0.5, sigma_max=1.0)
    res = torch.stack([0.01 * torch.randn(64), 100.0 * torch.randn(64),
                       torch.randn(64)], dim=1)
    _, _, sig = rb.update(torch.randn(64, 1), res)
    assert sig[0] == pytest.approx(0.5)
    assert sig[1] == pytest.approx(1.0)
    assert rb.last_clamp_frac >= 2.0 / 3.0 - 1e-6
    # The unclamped EMA is kept internally (clamp is applied on read).
    assert rb.sig_res[1] > 1.0


def test_state_dict_roundtrip():
    rb = RunningBandwidth(momentum=0.5)
    rb.update(torch.randn(32, 2), torch.randn(32, 2))
    rb2 = RunningBandwidth(momentum=0.5)
    rb2.load_state_dict(rb.state_dict())
    for a, b in zip(rb.get(), rb2.get()):
        assert torch.equal(a, b)


def test_get_before_update_raises():
    with pytest.raises(RuntimeError):
        RunningBandwidth(momentum=0.5).get()


@pytest.mark.parametrize("kwargs", [
    {"source": "bogus"}, {"momentum": 1.0}, {"momentum": -0.1},
    {"sigma_min": 0.0}, {"sigma_min": 2.0, "sigma_max": 1.0},
])
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        RunningBandwidth(**kwargs)


def test_update_does_not_emit_bandwidth_events():
    """Reporting is done by the forecaster, not by the tracker."""
    events = []
    with observe_residual_bandwidths(lambda c, i, s: events.append(c)):
        RunningBandwidth(momentum=0.5).update(torch.randn(16, 2), torch.randn(16, 2))
    assert events == []
