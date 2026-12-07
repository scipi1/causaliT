"""training.log_level: registry, cumulative levels, monitors and flag defaults."""
from types import SimpleNamespace

import pytest

from causaliT.training.forecaster_utils import metric_levels as ml

# Representative names taken from a real metrics.csv.
MINIMAL = ["train_loss_x", "val_loss_x", "val_x_mae", "train_x_mae", "val_x_rmse",
           "val_x_r2", "val_loss", "val_hsic", "adaptive_phase", "order_tau",
           "struct_gate_offset", "recon_order/p_random", "struct/agg_global_loss"]
STANDARD = ["val_x_r2_macro", "train_hsic_reg", "dag/shd_total", "dag/auroc_self",
            "adaptive_phase_entry_monitor", "adaptive/struct_recon_mse_structure",
            "recon_order/random_fraction", "bkd_p", "val_l0_reg"]
RESEARCH = ["val_mse_X3", "train_hsic_row_4", "struct/dynamics/update_msd",
            "policy/order_sampling_guided", "query_norm/target_mu", "dag/mass_on_parents_self",
            "dag/order_err_X2", "train/hsic_sigma_res/agg/var_1", "hsic_class/parents_self",
            "grad_norm/model.x", "something_new"]


@pytest.mark.parametrize("names,level", [(MINIMAL, "minimal"), (STANDARD, "standard"),
                                         (RESEARCH, "research")])
def test_metric_level_registry(names, level):
    for name in names:
        assert ml.metric_level(name) == level, name


def test_levels_are_cumulative():
    for name in MINIMAL + STANDARD + RESEARCH:
        got = [ml.allowed(name, lv) for lv in ml.LEVELS]
        # Once allowed at a level, allowed at every higher level.
        assert got == sorted(got), name
        assert ml.allowed(name, "research")


def test_required_metrics_never_dropped():
    cfg = {"training": {"early_stopping": {"monitor": "val_x_rmse"}},
           "adaptive_training": {"monitor": "val_x_r2_macro",
                                 "structure": {"hsic_monitor": "train_hsic"}}}
    req = ml.required_metrics(cfg)
    assert {"val_x_r2_macro", "train_hsic", "val_hsic_reg", "val_x_rmse"} <= req
    assert not ml.allowed("val_x_r2_macro", "minimal")
    assert ml.allowed("val_x_r2_macro", "minimal", req)


def test_check_level_default_and_invalid():
    assert ml.check_level(None) == ml.DEFAULT_LEVEL == "standard"
    with pytest.raises(ValueError):
        ml.check_level("verbose")


@pytest.mark.parametrize("level", ml.LEVELS)
def test_flag_defaults_and_explicit_override(level):
    tr = {"log_level": level, "log_hsic_rows": True}
    ml.apply_level_flags({"training": tr})
    assert tr["log_hsic_rows"] is True                      # explicit wins
    for flag, defaults in ml.FLAG_DEFAULTS.items():
        if flag != "log_hsic_rows":
            assert tr[flag] == defaults[level]
    before = dict(tr)
    ml.apply_level_flags({"training": tr})                   # idempotent
    assert tr == before


def test_flag_defaults_on_struct_omegaconf():
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"training": {"log_level": "minimal"}})
    OmegaConf.set_struct(cfg, True)
    ml.apply_level_flags(cfg)
    assert cfg.training.log_dag_metrics is False


def test_forecaster_log_filter():
    from causaliT.training.forecasters.attention_selector_forecaster import (
        AttentionSelectorForecaster)
    import pytorch_lightning as pl
    logged = []
    orig = pl.LightningModule.log
    pl.LightningModule.log = lambda self, name, value, *a, **k: logged.append(name)
    try:
        # Real instance without __init__ (no model build): only the filter.
        fake = AttentionSelectorForecaster.__new__(AttentionSelectorForecaster)
        object.__setattr__(fake, "log_level", "minimal")
        object.__setattr__(fake, "_required_metrics", frozenset({"val_x_r2_macro"}))
        for name in ("val_x_mae", "val_mse_X1", "dag/shd_total", "val_x_r2_macro"):
            AttentionSelectorForecaster.log(fake, name, 0.0)
    finally:
        pl.LightningModule.log = orig
    assert logged == ["val_x_mae", "val_x_r2_macro"]
    assert AttentionSelectorForecaster.wants(fake, "val_x_mae")
    assert not AttentionSelectorForecaster.wants(fake, "val_mse_X1")
