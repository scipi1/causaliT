"""Resource-bounded smoke of FULL_TRAIN v3 (all phases, from scratch).

Checks: phase sequence warmup -> joint -> structure -> reconstruct; random
recon order in warmup/joint, guided in reconstruct with p_random annealing;
G_S offset held in warmup/joint and annealing from the first structure
phase; G_S frozen in joint and trained in structure; aggregated HSIC with
surgery active in the structural phases (finite order updates).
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

EXPERIMENT = ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN/full_train_v3"
OUTPUT_ROOT = ROOT / ".smoke_runs" / EXPERIMENT.name


class CheckV3(pl.Callback):
    def __init__(self):
        self.rows = []

    def on_train_epoch_start(self, trainer, model):
        ctrl = next(c for c in trainer.callbacks if hasattr(c, "current_phase"))
        oa = model.model.order_attention()
        self.phase = ctrl.current_phase
        self.before = (oa.order_scores.detach().clone(),
                       oa.struct_gate_logits.detach().clone())
        self.start = dict(offset=float(oa.struct_gate_offset),
                          p_random=float(oa.recon_p_random),
                          recon_order=model.model.reconstruction_order_sampling,
                          agg_active=False)

    def on_train_batch_start(self, trainer, model, batch, batch_idx):
        # Callback epoch-start hooks run before the module's (which begins
        # the epoch aggregation): read the aggregator state per batch.
        if model._hsic_agg is not None and model._hsic_agg.active:
            self.start["agg_active"] = True

    def on_train_epoch_end(self, trainer, model):
        oa = model.model.order_attention()
        scores, gate = oa.order_scores.detach(), oa.struct_gate_logits.detach()
        assert torch.isfinite(scores).all() and torch.isfinite(gate).all()
        self.rows.append(dict(
            epoch=int(trainer.current_epoch), phase=self.phase,
            order_delta=float((scores - self.before[0]).abs().max()),
            gate_delta=float((gate - self.before[1]).abs().max()),
            structural_grad=model.structural_grad, **self.start))


def build_config():
    cfg, _ = find_yml_files(dir=str(EXPERIMENT))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    budget = 14
    cfg["experiment"].update(max_epochs=budget, batch_size=64)
    cfg["training"].update(max_epochs=budget, batch_size=64, num_workers=0)
    cfg["data"]["max_data_size"] = 512
    cfg["data"]["data_root"] = str(ROOT / "data")
    cfg["model"]["kwargs"]["device"] = device
    cfg["evaluation"]["functions"] = []
    ad = cfg["adaptive_training"]
    ad["total_epoch_budget"] = budget
    ad["run_final_evaluations"] = False
    ad["struct_gate_offset_anneal_epochs"] = 6
    ad["warmup"].update(min_epochs=2, max_epochs=2)
    ad["joint"].update(min_epochs=3, max_epochs=3)
    ad["structure"].update(max_epochs=2)
    ad["reconstruct"].update(min_epochs=2, max_epochs=2)
    ad["reconstruct"]["order_sampling"]["p_random_anneal_epochs"] = 6
    return cfg, device


def validate(out, rows):
    by = {}
    for r in rows:
        by.setdefault(r["phase"], []).append(r)
    missing = {"warmup", "joint", "structure", "reconstruct"} - set(by)
    assert not missing, f"missing phases {sorted(missing)}"
    for r in by["warmup"] + by["joint"]:
        assert r["recon_order"] == "random", r
        assert r["offset"] == -4.5, r                       # held before alternate
    for r in by["warmup"] + by["reconstruct"]:
        assert r["order_delta"] == 0 and r["gate_delta"] == 0, r
    assert all(r["gate_delta"] == 0 for r in by["joint"]), "G_S trained in joint"
    assert any(r["order_delta"] > 0 for r in by["joint"]), "joint did not move the order"
    assert all(r["structural_grad"] == "hsic_unrolled" for r in by["structure"])
    assert any(r["order_delta"] > 0 for r in by["structure"]), "structure did not move order"
    assert any(r["gate_delta"] > 0 for r in by["structure"]), "G_S never trained"
    assert all(r["agg_active"] for r in by["joint"] + by["structure"]), "aggregation off"
    offsets = [r["offset"] for r in rows if r["phase"] in ("structure", "reconstruct")]
    assert offsets[-1] > -4.5, f"offset did not anneal: {offsets}"
    assert all(a <= b for a, b in zip(offsets, offsets[1:])), offsets
    pr = [r["p_random"] for r in by["reconstruct"]]
    assert all(r["recon_order"] == "guided" for r in by["reconstruct"])
    assert pr[0] == 0.5 and pr[-1] < 0.5, f"p_random did not anneal: {pr}"
    metrics = pd.read_csv(out / "k_0/logs/csv/version_0/metrics.csv")
    for col in ("struct_gate_offset", "recon_order/p_random", "struct/agg_global_loss"):
        assert col in metrics and metrics[col].notna().any(), f"{col} not logged"
    assert (out / "adaptive_training_summary.json").exists()


def main():
    torch.set_num_threads(2)
    cfg, device = build_config()
    out = OUTPUT_ROOT / datetime.now().strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    check = CheckV3()
    t0 = time.time()
    adaptive_trainer(config=cfg, data_dir=str(ROOT / "data"), save_dir=str(out),
                     cluster=False, experiment_tag="smoke_full_train_v3",
                     extra_callbacks=[check])
    validate(out, check.rows)
    report = dict(passed=True, device=device, elapsed_seconds=round(time.time() - t0, 1),
                  epochs=check.rows)
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SMOKE PASSED")
    print(json.dumps(report, indent=2))
    print(f"Smoke output: {out}")


if __name__ == "__main__":
    main()
