"""Time the hot spots of the FULL_TRAIN_2 alt_both arms (with / without
adaptive RFF feature learning) at production data, batch and RFF sizes.

Usage: python scripts/profile_feature_cost.py [base|feat|both]

Only the epoch budget is shortened (3 reconstruct + up to 3 structure
epochs). Every timed region is CUDA-synchronized. Output: a table of total
seconds / calls per region and per phase epoch wall-clock.
"""
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from functools import wraps
from pathlib import Path

import pytorch_lightning as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaliT.training.adaptive_trainer import adaptive_trainer
from causaliT.training.core.experiment_control import find_yml_files
from causaliT.training.forecasters import attention_selector_forecaster as asf
from causaliT.training.forecaster_utils import structural_feature_optimization as sfo
from causaliT.training.forecaster_utils import minibatch_aggregation as mba

EXP = ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN_2"
ARMS = {"base": EXP / "joint_both_alt_both", "feat": EXP / "joint_both_alt_both_feat_learn"}
TIMES = defaultdict(float)
CALLS = defaultdict(int)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(name, fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        _sync()
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _sync()
            TIMES[name] += time.perf_counter() - t0
            CALLS[name] += 1
    return wrapper


def patch():
    """Wrap module-level functions (imported lazily at call time) and methods."""
    for name in ("maybe_fit_features", "fit_feature_tensors", "evaluate_features",
                 "feature_power"):
        setattr(sfo, name, timed(name, getattr(sfo, name)))
    cls = asf.AttentionSelectorForecaster
    for name in ("_training_step_body", "validation_step", "_step",
                 "_begin_hsic_aggregation_epoch", "_bi_level_step",
                 "_structural_backward", "_anti_adjacency_hsic"):
        setattr(cls, name, timed(name, getattr(cls, name)))
    agg = mba.EpochHSICAggregator
    for name in ("begin", "step_loss", "step_paths"):
        setattr(agg, name, timed("agg." + name, getattr(agg, name)))


class PhaseClock(pl.Callback):
    def __init__(self):
        self.rows = []
        self.t0 = None

    def on_train_epoch_start(self, trainer, model):
        _sync()
        ctrl = next(c for c in trainer.callbacks if hasattr(c, "current_phase"))
        self.phase = ctrl.current_phase
        self.t0 = time.perf_counter()

    def on_validation_epoch_end(self, trainer, model):
        # Epoch = train + feature fit (on_validation_epoch_start) + validation.
        if self.t0 is None or trainer.sanity_checking:
            return
        _sync()
        self.rows.append(dict(epoch=int(trainer.current_epoch), phase=self.phase,
                              seconds=round(time.perf_counter() - self.t0, 3)))
        self.t0 = None


def build(arm):
    folder = ARMS[arm]
    cfg, _ = find_yml_files(dir=str(folder))
    budget = 6
    cfg["experiment"]["max_epochs"] = budget
    cfg["training"].update(max_epochs=budget, num_workers=0)
    cfg["data"]["data_root"] = str(ROOT / "data")
    cfg["model"]["kwargs"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["evaluation"]["functions"] = []
    ad = cfg["adaptive_training"]
    ad.update(total_epoch_budget=budget, run_final_evaluations=False,
              activate_save_stage_checkpoint=False,
              starting_checkpoint=str(folder / "phase_00_joint_end.ckpt"))
    ad["structure"]["max_epochs"] = 3
    ad["reconstruct"].update(min_epochs=3, max_epochs=3)
    return cfg


def run(arm):
    TIMES.clear()
    CALLS.clear()
    cfg = build(arm)
    out = ROOT / ".smoke_runs" / "profile_feature_cost" / f"{arm}_{datetime.now():%Y%m%dT%H%M%S}"
    out.mkdir(parents=True)
    clock = PhaseClock()
    t0 = time.perf_counter()
    adaptive_trainer(config=cfg, data_dir=str(ROOT / "data"), save_dir=str(out),
                     cluster=False, experiment_tag=f"profile_{arm}", extra_callbacks=[clock])
    total = time.perf_counter() - t0
    report = dict(arm=arm, total_seconds=round(total, 1), epochs=clock.rows,
                  regions={k: dict(seconds=round(TIMES[k], 3), calls=CALLS[k],
                                   ms_per_call=round(1e3 * TIMES[k] / max(CALLS[k], 1), 2))
                           for k in sorted(TIMES, key=TIMES.get, reverse=True)})
    (out / "profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    patch()
    reports = [run(a) for a in (("base", "feat") if which == "both" else (which,))]
    for r in reports:
        print(f"\n===== {r['arm']}  total {r['total_seconds']} s =====")
        for row in r["epochs"]:
            print(f"  epoch {row['epoch']:>2} {row['phase']:<12} {row['seconds']:>8.3f} s")
        print(f"  {'region':<32}{'total [s]':>10}{'calls':>7}{'ms/call':>10}")
        for k, v in r["regions"].items():
            print(f"  {k:<32}{v['seconds']:>10.3f}{v['calls']:>7}{v['ms_per_call']:>10.2f}")


if __name__ == "__main__":
    main()
