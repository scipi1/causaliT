"""Resource-bounded smoke for the v4_alter_r_only continuation experiment.

Adapted from smoke_guided_order_alternate.py: the experiment folder is passed
as argv[1] (default below) and the warm-start checkpoint is ``last.ckpt``.
"""

from __future__ import annotations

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

# Optional argv[1]: experiment folder relative to the repo root.
_EXP_REL = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "experiments/6_INVESTIGATIONS/FULL_TRAIN/full_train_v4_alter_r_only"
)
EXPERIMENT = ROOT / _EXP_REL
OUTPUT_ROOT = ROOT / ".smoke_runs" / EXPERIMENT.name


class CheckGuidedAlternation(pl.Callback):
    """Observe phase switching and guided order-sampling behavior."""

    def __init__(self):
        self.rows = []
        self.guided_seen = False
        self.phase = None
        self.before = None
        self.hook = None
        self.flow = None

    def on_train_start(self, trainer, model):
        order_attention = model.model.order_attention()

        def check_forward(module, inputs, output):
            if not module.training or module.stage != "recon":
                return
            if getattr(module, "last_bkd_keep", None) is not None:
                raise AssertionError("Guided alternate smoke unexpectedly used legacy BKD.")
            mode = getattr(module, "order_sampling_mode", None)
            if mode is None:
                mode = getattr(module, "order_sampling", None)
            if isinstance(mode, str) and mode.startswith("guided"):
                self.guided_seen = True

        self.hook = order_attention.register_forward_hook(check_forward)

    def on_train_epoch_start(self, trainer, model):
        controller = next(c for c in trainer.callbacks if hasattr(c, "current_phase"))
        self.phase = controller.current_phase
        self.before = model.model.order_attention().order_scores.detach().clone()
        if self.phase == "structure":
            # This arm: residual path only for order_scores and G_S, no surgery.
            flow = model.gradient_flow
            ok = (flow.cut("order_scores", "order_loss.weight")
                  and not flow.cut("order_scores", "structural_forward")
                  and not flow.cut("struct_gate", "structural_forward")
                  and not flow.excluded_from_phase("struct_gate")
                  and flow.path_combine == "off")
            if not ok:
                raise AssertionError(f"Unexpected structure gradient flow: {flow.describe()}")
            self.flow = flow.describe()

    def on_train_epoch_end(self, trainer, model):
        scores = model.model.order_attention().order_scores.detach()
        if not torch.isfinite(scores).all():
            raise AssertionError("Non-finite order scores during smoke run.")
        delta = float((scores - self.before).abs().max())
        self.rows.append(
            dict(
                epoch=int(trainer.current_epoch),
                phase=self.phase,
                order_delta=delta,
                train_loss=float(trainer.callback_metrics.get("train_loss", torch.nan)),
                val_loss=float(trainer.callback_metrics.get("val_loss_x", torch.nan)),
            )
        )

    def on_train_end(self, trainer, model):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None


def build_config():
    cfg, _ = find_yml_files(dir=str(EXPERIMENT))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["experiment"].update(max_epochs=4, batch_size=32)
    cfg["training"].update(max_epochs=4, batch_size=32, num_workers=0)
    cfg["data"]["max_data_size"] = 256
    # The config stores a Windows data_root; point it at this checkout.
    cfg["data"]["data_root"] = str(ROOT / "data")
    cfg["model"]["kwargs"]["device"] = device
    cfg["evaluation"]["functions"] = []
    adaptive = cfg["adaptive_training"]
    adaptive["total_epoch_budget"] = 4
    adaptive["run_final_evaluations"] = False
    # v4_alter_r_only warm-starts from the continuation checkpoint last.ckpt.
    adaptive["starting_checkpoint"] = str(EXPERIMENT / "last.ckpt")
    adaptive["structure"]["max_epochs"] = 2
    adaptive["reconstruct"].update(min_epochs=2, max_epochs=2)
    return cfg, device


def validate_output(out, check, device, elapsed):
    phases = {row["phase"] for row in check.rows}
    missing = {"structure", "reconstruct"} - phases
    if missing:
        raise AssertionError(f"Smoke run missed phases: {sorted(missing)}")
    structure = [r["order_delta"] for r in check.rows if r["phase"] == "structure"]
    reconstruct = [r["order_delta"] for r in check.rows if r["phase"] == "reconstruct"]
    if not structure or max(structure) <= 0:
        raise AssertionError("Structure phase did not update order scores.")
    if any(delta != 0 for delta in reconstruct):
        raise AssertionError("Reconstruct phase unexpectedly updated order scores.")
    metrics_path = out / "k_0/logs/csv/version_0/metrics.csv"
    if not metrics_path.exists():
        raise AssertionError(f"Metrics file was not written: {metrics_path}")
    if pd.read_csv(metrics_path).empty:
        raise AssertionError("Metrics file is empty.")
    summary_path = out / "adaptive_training_summary.json"
    if not summary_path.exists():
        raise AssertionError(f"Adaptive summary was not written: {summary_path}")
    return dict(
        passed=True,
        device=device,
        elapsed_seconds=round(elapsed, 2),
        guided_reconstruction_seen=check.guided_seen,
        structure_gradient_flow=check.flow,
        epochs=check.rows,
        artifacts=sorted(p.name for p in out.rglob("*") if p.is_file()),
    )


def main():
    torch.set_num_threads(2)
    cfg, device = build_config()
    out = OUTPUT_ROOT / datetime.now().strftime("%Y%m%dT%H%M%S")
    if out.exists():
        raise RuntimeError(f"Smoke output already exists: {out}")
    out.mkdir(parents=True)
    check = CheckGuidedAlternation()
    started = time.time()
    print("SMOKE_PROGRESS: invoking adaptive_trainer", flush=True)
    adaptive_trainer(
        config=cfg,
        data_dir=str(ROOT / "data"),
        save_dir=str(out),
        cluster=False,
        experiment_tag="smoke_v4_alter_r_only",
        extra_callbacks=[check],
    )
    report = validate_output(out, check, device, time.time() - started)
    report_path = out / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SMOKE PASSED")
    print(json.dumps(report, indent=2))
    print(f"Smoke output: {out}")


if __name__ == "__main__":
    main()

