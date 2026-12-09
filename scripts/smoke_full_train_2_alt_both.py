"""Resource-bounded smoke of FULL_TRAIN_2 joint_both_alt_both.

Usage: python scripts/smoke_full_train_2_alt_both.py [experiment folder]
(default: experiments/6_INVESTIGATIONS/FULL_TRAIN_2/joint_both_alt_both)

Runs a handful of structure/reconstruct epochs warm-started from the
joint_both joint-end checkpoint (phase_00_joint_end.ckpt).  Checks:
- both alternating phases run (structure + reconstruct)
- the installed structure-phase gradient flow is the arm's: no cuts
  (both order paths live), struct_gate trainable, no surgery
- order scores move in structure, frozen in reconstruct
- G_S logits move in structure (the gate trains now; it was frozen in
  the joint stage)
- guided order sampling is used in reconstruct phases
- the warm start loaded (first val_x_mae far below a from-scratch value)
- the G_S offset anneal latched (struct_gate_offset rises above -4.5)
- the order tau re-anneal latched (order_tau < 50)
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

_EXP_REL = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "experiments/6_INVESTIGATIONS/FULL_TRAIN_2/joint_both_alt_both"
)
EXPERIMENT = ROOT / _EXP_REL
OUTPUT_ROOT = ROOT / ".smoke_runs" / EXPERIMENT.name


class CheckAltBoth(pl.Callback):
    """Observe phases, order-score and G_S movement, guided sampling."""

    def __init__(self):
        self.rows = []
        self.guided_seen = False
        self.phase = None
        self.scores_before = None
        self.logits_before = None
        self.hook = None
        self.flow = None

    def on_train_start(self, trainer, model):
        order_attention = model.model.order_attention()

        def check_forward(module, inputs, output):
            if not module.training or module.stage != "recon":
                return
            if getattr(module, "last_bkd_keep", None) is not None:
                raise AssertionError("Smoke unexpectedly used legacy BKD.")
            mode = getattr(module, "order_sampling_mode", None)
            if mode is None:
                mode = getattr(module, "order_sampling", None)
            if isinstance(mode, str) and mode.startswith("guided"):
                self.guided_seen = True

        self.hook = order_attention.register_forward_hook(check_forward)

    @staticmethod
    def _gate_tensor(oa):
        """G_S parameter to track: free logits, or the geometric query."""
        g = getattr(oa, "struct_gate_logits", None)
        return g if g is not None else oa.struct_gate_query

    def on_train_epoch_start(self, trainer, model):
        ctrl = next(c for c in trainer.callbacks if hasattr(c, "current_phase"))
        oa = model.model.order_attention()
        self.phase = ctrl.current_phase
        self.scores_before = oa.order_scores.detach().clone()
        self.logits_before = self._gate_tensor(oa).detach().clone()
        if self.phase == "structure":
            flow = model.gradient_flow
            ok = (not flow.cut("order_scores", "order_loss.weight")
                  and not flow.cut("order_scores", "structural_forward")
                  and not flow.cut("struct_gate", "structural_forward")
                  and not flow.excluded_from_phase("struct_gate")
                  and flow.path_combine == "off")
            if not ok:
                raise AssertionError(
                    f"Unexpected structure gradient flow: {flow.describe()}")
            self.flow = flow.describe()
            if not self._gate_tensor(oa).requires_grad:
                raise AssertionError(
                    "G_S not trainable in the structure phase")

    def on_train_epoch_end(self, trainer, model):
        oa = model.model.order_attention()
        scores = oa.order_scores.detach()
        logits = self._gate_tensor(oa).detach()
        if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
            raise AssertionError("Non-finite order scores or G_S logits.")
        self.rows.append(dict(
            epoch=int(trainer.current_epoch), phase=self.phase,
            order_delta=float((scores - self.scores_before).abs().max()),
            gate_delta=float((logits - self.logits_before).abs().max())))

    def on_train_end(self, trainer, model):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None


def build_config():
    cfg, _ = find_yml_files(dir=str(EXPERIMENT))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    budget = 4
    cfg["experiment"].update(max_epochs=budget, batch_size=64)
    cfg["training"].update(max_epochs=budget, batch_size=64, num_workers=0)
    cfg["data"]["max_data_size"] = 512
    cfg["data"]["data_root"] = str(ROOT / "data")
    cfg["model"]["kwargs"]["device"] = device
    cfg["evaluation"]["functions"] = []
    ad = cfg["adaptive_training"]
    ad["total_epoch_budget"] = budget
    ad["run_final_evaluations"] = False
    ad["structure"]["max_epochs"] = 2
    ad["reconstruct"].update(min_epochs=2, max_epochs=2)
    return cfg, device


def validate(out, rows, cfg, check):
    phases = {r["phase"] for r in rows}
    assert {"structure", "reconstruct"} <= phases, f"missing phases: {phases}"
    s_delta = [r["order_delta"] for r in rows if r["phase"] == "structure"]
    r_delta = [r["order_delta"] for r in rows if r["phase"] == "reconstruct"]
    assert s_delta and max(s_delta) > 0, "order scores did not move in structure"
    assert not any(d != 0 for d in r_delta), "order scores moved in reconstruct"
    g_delta = [r["gate_delta"] for r in rows if r["phase"] == "structure"]
    assert g_delta and max(g_delta) > 0, "G_S logits did not move in structure"
    assert check.guided_seen, "guided order sampling not observed in reconstruct"
    assert cfg["adaptive_training"]["starting_checkpoint"].endswith(
        "phase_00_joint_end.ckpt")
    metrics = pd.read_csv(out / "k_0/logs/csv/version_0/metrics.csv")
    first_mae = float(metrics["val_x_mae"].dropna().iloc[0])
    assert first_mae < 0.6, f"val_x_mae too high for a warm start: {first_mae}"
    offsets = metrics["struct_gate_offset"].dropna()
    vals = [float(v) for v in offsets.tolist()]
    step = 4.5 / 750.0  # anneal: -4.5 -> 0 linearly over 750 epochs
    assert len(vals) >= 2 and all(-4.5 - 1e-6 <= v <= 0.0 for v in vals) and \
        vals[0] <= -4.5 + step + 1e-6 and vals[-1] > vals[0], \
        f"offset anneal not latched: {vals}"
    taus = metrics["order_tau"].dropna()
    assert len(taus) and float(taus.iloc[0]) == 50.0 and \
        float(taus.iloc[-1]) < 50.0, f"tau anneal not latched: {taus.tolist()}"
    assert (out / "adaptive_training_summary.json").exists()
    return first_mae


def main():
    torch.set_num_threads(2)
    cfg, device = build_config()
    out = OUTPUT_ROOT / datetime.now().strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    check = CheckAltBoth()
    t0 = time.time()
    adaptive_trainer(config=cfg, data_dir=str(ROOT / "data"), save_dir=str(out),
                     cluster=False, experiment_tag=f"smoke_{EXPERIMENT.name}",
                     extra_callbacks=[check])
    first_mae = validate(out, check.rows, cfg, check)
    report = dict(passed=True, device=device, experiment=EXPERIMENT.name,
                  structure_flow=check.flow,
                  guided_reconstruction_seen=check.guided_seen,
                  first_val_x_mae=first_mae,
                  elapsed_seconds=round(time.time() - t0, 1),
                  epochs=check.rows)
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2),
                                           encoding="utf-8")
    print("SMOKE PASSED")
    print(json.dumps(report, indent=2))
    print(f"Smoke output: {out}")


if __name__ == "__main__":
    main()
