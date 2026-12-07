"""Resource-bounded smoke of FULL_TRAIN v4_joint_r_only.

Runs a handful of joint-only epochs warm-started from the full_train_v3
initial warmup checkpoint.  Checks:
- only the joint phase runs (no warmup / structure / reconstruct)
- the warm start loaded (val_x_mae is near the warmup-end value, not from scratch)
- no surgery: path/cosine is NOT logged
- residual-only structural gradient: order scores still move
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaliT.training.adaptive_trainer import adaptive_trainer
from causaliT.training.core.experiment_control import find_yml_files

EXPERIMENT = ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN/full_train_v4_joint_r_only"
OUTPUT_ROOT = ROOT / ".smoke_runs" / EXPERIMENT.name


class CheckV4(pl.Callback):
    def __init__(self):
        self.rows = []

    def on_train_epoch_start(self, trainer, model):
        ctrl = next(c for c in trainer.callbacks if hasattr(c, "current_phase"))
        oa = model.model.order_attention()
        self.phase = ctrl.current_phase
        self.before = oa.order_scores.detach().clone()
        self.start = dict(surgery=getattr(model, "order_path_surgery", None))

    def on_train_epoch_end(self, trainer, model):
        oa = model.model.order_attention()
        scores = oa.order_scores.detach()
        assert torch.isfinite(scores).all()
        self.rows.append(dict(
            epoch=int(trainer.current_epoch), phase=self.phase,
            order_delta=float((scores - self.before).abs().max()),
            structural_grad=model.structural_grad, **self.start))


def build_config():
    cfg, _ = find_yml_files(dir=str(EXPERIMENT))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    budget = 6
    cfg["experiment"].update(max_epochs=budget, batch_size=64)
    cfg["training"].update(max_epochs=budget, batch_size=64, num_workers=0)
    cfg["data"]["max_data_size"] = 512
    cfg["data"]["data_root"] = str(ROOT / "data")
    cfg["model"]["kwargs"]["device"] = device
    cfg["evaluation"]["functions"] = []
    ad = cfg["adaptive_training"]
    ad["total_epoch_budget"] = budget
    ad["run_final_evaluations"] = False
    ad["joint"].update(min_epochs=0, max_epochs=budget, hsic_patience=0,
                       recon_patience=0)
    return cfg, device


def validate(out, rows, cfg):
    phases = {r["phase"] for r in rows}
    assert phases == {"joint"}, f"expected joint only, got {sorted(phases)}"
    assert all(r["surgery"] is False for r in rows), "surgery must be off"
    assert any(r["order_delta"] > 0 for r in rows), "order did not move"
    # Warm start: the starting_checkpoint must be the v3 warmup end.
    assert cfg["adaptive_training"]["starting_checkpoint"].endswith(
        "phase_00_warmup_end.ckpt")
    metrics = pd.read_csv(out / "k_0/logs/csv/version_0/metrics.csv")
    assert "path/cosine" not in metrics.columns, "surgery metric logged"
    assert "val_x_mae" in metrics and metrics["val_x_mae"].notna().any()
    # Warm start evidence: first joint val_x_mae should be far below a
    # from-scratch value (warmup starts ~0.8; warmup-end was ~0.33).
    first_mae = float(metrics["val_x_mae"].dropna().iloc[0])
    assert first_mae < 0.6, f"val_x_mae too high for a warm start: {first_mae}"
    assert (out / "adaptive_training_summary.json").exists()


def main():
    torch.set_num_threads(2)
    cfg, device = build_config()
    out = OUTPUT_ROOT / datetime.now().strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    check = CheckV4()
    t0 = time.time()
    adaptive_trainer(config=cfg, data_dir=str(ROOT / "data"), save_dir=str(out),
                     cluster=False, experiment_tag="smoke_full_train_v4_joint_r_only",
                     extra_callbacks=[check])
    validate(out, check.rows, cfg)
    report = dict(passed=True, device=device,
                  elapsed_seconds=round(time.time() - t0, 1),
                  epochs=check.rows)
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2),
                                           encoding="utf-8")
    print("SMOKE PASSED")
    print(json.dumps(report, indent=2))
    print(f"Smoke output: {out}")


if __name__ == "__main__":
    main()