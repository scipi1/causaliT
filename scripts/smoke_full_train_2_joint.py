"""Resource-bounded smoke of the FULL_TRAIN_2 joint-stage arms.

Usage: python scripts/smoke_full_train_2_joint.py [experiment folder]
(default: experiments/6_INVESTIGATIONS/FULL_TRAIN_2/joint_both)

Runs a handful of joint-only epochs warm-started from the full_train_v3
initial warmup checkpoint.  Checks:
- only the joint phase runs (no warmup / structure / reconstruct)
- the warm start loaded (first val_x_mae far below a from-scratch value)
- the INSTALLED gradient flow equals the arm's config (detach map and
  path_combine): the loading run enforces its own config, nothing is
  inherited from the checkpoint
- order scores move (every arm has one live order path)
- surgery metrics: path/cosine is logged iff path_combine == 'and', and
  order_path_combine_and matches the config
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
from causaliT.training.core import gradient_flow as gflow

# Optional argv[1]: experiment folder relative to the repo root.
_EXP_REL = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "experiments/6_INVESTIGATIONS/FULL_TRAIN_2/joint_both"
)
EXPERIMENT = ROOT / _EXP_REL
OUTPUT_ROOT = ROOT / ".smoke_runs" / EXPERIMENT.name


class CheckJointArm(pl.Callback):
    """Observe the phase, the order-score movement and the installed flow."""

    def __init__(self, expected_flow):
        self.expected_flow = expected_flow  # resolved joint GradientFlowConfig
        self.rows = []

    def on_train_epoch_start(self, trainer, model):
        ctrl = next(c for c in trainer.callbacks if hasattr(c, "current_phase"))
        oa = model.model.order_attention()
        self.phase = ctrl.current_phase
        self.before = oa.order_scores.detach().clone()
        installed = getattr(model, "gradient_flow", None)
        assert installed is not None, "no gradient flow installed on the module"
        assert installed == self.expected_flow, (
            f"installed flow '{installed.describe()}' != config "
            f"'{self.expected_flow.describe()}'")

    def on_train_epoch_end(self, trainer, model):
        oa = model.model.order_attention()
        scores = oa.order_scores.detach()
        assert torch.isfinite(scores).all()
        self.rows.append(dict(
            epoch=int(trainer.current_epoch), phase=self.phase,
            order_delta=float((scores - self.before).abs().max())))


def resolve_joint_flow(cfg):
    """Flow the controller must install at the joint phase entry."""
    base = gflow.resolve_training(cfg.get("training"))
    return gflow.resolve_phase(base, "joint", cfg["adaptive_training"]["joint"])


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


def validate(out, rows, cfg, flow):
    phases = {r["phase"] for r in rows}
    assert phases == {"joint"}, f"expected joint only, got {sorted(phases)}"
    assert any(r["order_delta"] > 0 for r in rows), "order did not move"
    # Warm start: the starting_checkpoint must be the v3 warmup end.
    assert cfg["adaptive_training"]["starting_checkpoint"].endswith(
        "phase_00_warmup_end.ckpt")
    metrics = pd.read_csv(out / "k_0/logs/csv/version_0/metrics.csv")
    surgery = flow.path_combine != "off"
    # Lightning suffixes the logged name: path/cosine_step, path/cosine_epoch.
    has_path_metrics = any(c.startswith("path/cosine") for c in metrics.columns)
    assert has_path_metrics == surgery, (
        f"path/cosine_* columns and path_combine={flow.path_combine!r} disagree")
    if "order_path_combine_and" in metrics.columns:
        logged = bool(metrics["order_path_combine_and"].dropna().iloc[-1])
        assert logged == (flow.path_combine == "and"), (
            f"order_path_combine_and={logged} != {flow.path_combine == 'and'}")
    assert "val_x_mae" in metrics and metrics["val_x_mae"].notna().any()
    # Warm start evidence: first joint val_x_mae should be far below a
    # from-scratch value (warmup starts ~0.8; warmup-end was ~0.33).
    first_mae = float(metrics["val_x_mae"].dropna().iloc[0])
    assert first_mae < 0.6, f"val_x_mae too high for a warm start: {first_mae}"
    assert (out / "adaptive_training_summary.json").exists()
    return first_mae


def main():
    torch.set_num_threads(2)
    cfg, device = build_config()
    flow = resolve_joint_flow(cfg)
    out = OUTPUT_ROOT / datetime.now().strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    check = CheckJointArm(flow)
    t0 = time.time()
    adaptive_trainer(config=cfg, data_dir=str(ROOT / "data"), save_dir=str(out),
                     cluster=False, experiment_tag=f"smoke_{EXPERIMENT.name}",
                     extra_callbacks=[check])
    first_mae = validate(out, check.rows, cfg, flow)
    report = dict(passed=True, device=device, experiment=EXPERIMENT.name,
                  installed_flow=flow.describe(), first_val_x_mae=first_mae,
                  elapsed_seconds=round(time.time() - t0, 1),
                  epochs=check.rows)
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2),
                                           encoding="utf-8")
    print("SMOKE PASSED")
    print(json.dumps(report, indent=2))
    print(f"Smoke output: {out}")


if __name__ == "__main__":
    main()
