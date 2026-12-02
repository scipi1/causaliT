"""Bounded smoke fit for the FULL_TRAIN *_rmr arms (row_max_rest variants).

Runs 2 structure epochs on a 256-sample subset for each arm:
  - full_train_v1_rmr            (row_max_rest, detach_order_mask=true)
  - full_train_v2_surgery_rmr    (row_max_rest + order path surgery)
  - full_train_v1_rmr_agg        (row_max_rest + aggregate_minibatches)
"""

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import pytorch_lightning as pl
import torch

from causaliT.training.adaptive_trainer import adaptive_trainer
from causaliT.training.core.experiment_control import find_yml_files


class CheckArm(pl.Callback):
    def __init__(self, expect_agg):
        self.expect_agg = expect_agg

    def on_train_start(self, trainer, model):
        aa = model.anti_adjacency
        assert aa.aggregation == "row_max_rest", aa.aggregation
        assert bool(model.aggregate_minibatches) == self.expect_agg
        self.before = model.model.order_attention().order_scores.detach().clone()

    def on_train_end(self, trainer, model):
        after = model.model.order_attention().order_scores.detach()
        assert torch.isfinite(after).all()
        self.delta = float((after - self.before).abs().max())
        assert self.delta > 0, "No order update during structural smoke fit"


ARMS = {
    "full_train_v1_rmr": False,
    "full_train_v2_surgery_rmr": False,
    "full_train_v1_rmr_agg": True,
}


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    base = root / "experiments/6_INVESTIGATIONS/FULL_TRAIN"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reports = {}
    for arm, expect_agg in ARMS.items():
        cfg, _ = find_yml_files(dir=str(base / arm))
        cfg["experiment"]["max_epochs"] = 2
        cfg["experiment"]["batch_size"] = 64
        cfg["training"].update(max_epochs=3, batch_size=64, num_workers=0)
        cfg["data"]["max_data_size"] = 512
        cfg["model"]["kwargs"]["device"] = device
        cfg["evaluation"]["functions"] = []
        cfg["adaptive_training"].update(total_epoch_budget=3,
                                        schedule=["joint", "alternate"])
        cfg["adaptive_training"]["joint"]["max_epochs"] = 1
        cfg["adaptive_training"]["joint"]["min_epochs"] = 0
        cfg["adaptive_training"]["joint"]["tau_guard"] = 0.0
        cfg["adaptive_training"]["structure"]["max_epochs"] = 2
        cfg["adaptive_training"]["reconstruct"] = {"max_epochs": 1}
        out = base / f"results/smoke_{arm}"
        out.mkdir(parents=True, exist_ok=True)
        check = CheckArm(expect_agg)
        adaptive_trainer(config=cfg, data_dir=str(root / "data"), save_dir=str(out),
                         cluster=False, experiment_tag=f"smoke_{arm}",
                         extra_callbacks=[check])
        reports[arm] = {"passed": True, "max_order_parameter_change": check.delta,
                        "aggregate_minibatches": expect_agg}
        print(arm, "->", reports[arm])
    out = base / "results/smoke_full_train_rmr"
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_check.json").write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports))


if __name__ == "__main__":
    main()
