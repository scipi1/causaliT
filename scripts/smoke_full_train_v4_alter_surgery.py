"""Resource-bounded smoke for the v4_alter_surgery continuation experiment.

Reuses smoke_full_train_v4_alter_r_only (same warm start / budget overrides)
on the surgery folder and additionally checks that the structure phases run
with the weight path on and the AND surgery (and the reconstruct phases do
not change the mode).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pytorch_lightning as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.argv[1:] = [sys.argv[1] if len(sys.argv) > 1 else
                "experiments/6_INVESTIGATIONS/FULL_TRAIN/full_train_v4_alter_surgery"]

import smoke_full_train_v4_alter_r_only as base  # noqa: E402  (reads argv[1])
from causaliT.training.adaptive_trainer import adaptive_trainer  # noqa: E402


class CheckPathMode(pl.Callback):
    """Record (phase, weight_path, rule) at every train epoch start."""

    def __init__(self):
        self.rows = []

    def on_train_epoch_start(self, trainer, model):
        controller = next(c for c in trainer.callbacks if hasattr(c, "current_phase"))
        flow = model.gradient_flow
        self.rows.append((controller.current_phase,
                          not flow.cut("order_scores", "order_loss.weight"),
                          flow.path_combine))


def main():
    torch.set_num_threads(2)
    cfg, device = base.build_config()
    out = base.OUTPUT_ROOT / datetime.now().strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    check, mode = base.CheckGuidedAlternation(), CheckPathMode()
    started = time.time()
    adaptive_trainer(config=cfg, data_dir=str(ROOT / "data"), save_dir=str(out),
                     cluster=False, experiment_tag="smoke_v4_alter_surgery",
                     extra_callbacks=[check, mode])
    report = base.validate_output(out, check, device, time.time() - started)
    structure = {(w, r) for ph, w, r in mode.rows if ph == "structure"}
    if structure != {(True, "and")}:
        raise AssertionError(f"Structure phases ran with {structure}, expected weight path + and.")
    report["path_modes"] = mode.rows
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SMOKE PASSED")
    print(json.dumps({k: report[k] for k in ("elapsed_seconds", "path_modes")}, indent=2))
    print(f"Smoke output: {out}")


if __name__ == "__main__":
    main()
