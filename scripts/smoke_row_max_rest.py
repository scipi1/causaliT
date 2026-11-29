"""Run a bounded real adaptive fit without modifying the experiment arm."""

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import pytorch_lightning as pl
import torch
import yaml

from causaliT.training.adaptive_trainer import adaptive_trainer
from causaliT.training.core.experiment_control import find_yml_files


class CheckOrderUpdate(pl.Callback):
    """Verify the actual structural optimizer changes order parameters."""

    def on_train_start(self, trainer, model):
        assert model.anti_adjacency.aggregation == "row_max_rest"
        self.before = model.model.order_attention().order_scores.detach().clone()

    def on_train_end(self, trainer, model):
        after = model.model.order_attention().order_scores.detach()
        self.delta = float((after - self.before).abs().max())
        assert torch.isfinite(after).all()
        assert self.delta > 0, "No order update during structural smoke fit"


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    base = root / "experiments/6_INVESTIGATIONS/ORDER_FIRST_5"
    arm = base / "baseline_pairwise_row_max_rest"
    original = yaml.safe_load((base / "baseline_pairwise/config.yaml").read_text())
    actual = yaml.safe_load((arm / "config.yaml").read_text())
    assert actual["training"].pop("anti_adjacency_aggregation") == "row_max_rest"
    assert actual == original, "Arm has changes beyond aggregation"
    cfg, _ = find_yml_files(dir=str(arm))
    cfg["experiment"]["max_epochs"] = 2
    cfg["experiment"]["batch_size"] = 64
    cfg["training"].update(max_epochs=2, batch_size=64, num_workers=0)
    cfg["data"]["max_data_size"] = 256
    cfg["model"]["kwargs"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["evaluation"]["functions"] = []
    cfg["adaptive_training"].update(total_epoch_budget=2, start_phase="structure")
    cfg["adaptive_training"]["structure"]["max_epochs"] = 1
    cfg["adaptive_training"]["reconstruct"] = {"max_epochs": 1}
    out = base / "results/smoke_row_max_rest"
    out.mkdir(parents=True, exist_ok=True)
    check = CheckOrderUpdate()
    adaptive_trainer(config=cfg, data_dir=str(root / "data"), save_dir=str(out),
                     cluster=False, experiment_tag="smoke_row_max_rest",
                     extra_callbacks=[check])
    report = {"passed": True, "max_order_parameter_change": check.delta,
              "epochs": 2, "max_data_size": 256, "batch_size": 64,
              "arm_only_changes_aggregation": True}
    (out / "smoke_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()