"""Four-epoch feature-learning smoke using the real warm-started experiment.

Only in-memory smoke overrides reduce data, RFF dimensions, and fit steps.
The experiment's architecture and unrolled structural optimizer are retained.
"""
import json
import time
from datetime import datetime
from pathlib import Path

import torch

import smoke_full_train_2_alt_both as baseline

ROOT = Path(__file__).resolve().parents[1]
baseline.EXPERIMENT = ROOT / "experiments/6_INVESTIGATIONS/FULL_TRAIN_2/joint_both_alt_both_feat_learn"


class CheckFeatures(baseline.CheckAltBoth):
    def on_train_epoch_start(self, trainer, model):
        super().on_train_epoch_start(trainer, model)
        f = model.structural_features
        assert f is not None
        self.features_before = [p.detach().clone() for p in f.parameters()]
        self.updates_before = int(f.updates)
        if self.phase == "structure":
            assert bool(f.initialized)
            assert model.gradient_flow.cut("structural_features", "structural_loss")

    def on_train_epoch_end(self, trainer, model):
        super().on_train_epoch_end(trainer, model)
        f = model.structural_features
        delta = max(float((p.detach() - old).abs().max())
                    for p, old in zip(f.parameters(), self.features_before))
        updates = int(f.updates) - self.updates_before
        assert all(not p.requires_grad and p.grad is None for p in f.parameters())
        if self.phase == "structure":
            assert delta == 0 and updates == 0, "Features changed in structure."
        else:
            assert delta > 0 and updates > 0, "Features did not learn in reconstruct."
        self.rows[-1].update(feature_delta=delta, feature_updates=updates,
                             feature_version=int(f.version))


def main():
    torch.set_num_threads(2)
    cfg, device = baseline.build_config()
    cfg["training"]["hsic_aggregation_opts"] = {
        "rff_dim_per_scale": 4, "bandwidth_multipliers": [0.5, 1., 2.], "seed": 0}
    cfg["adaptive_training"]["reconstruct"]["optimize_structural_features"].update(
        steps_per_fit=1, max_samples=128)
    cfg["adaptive_training"]["starting_checkpoint"] = str(
        baseline.EXPERIMENT / "phase_00_joint_end.ckpt")
    out = ROOT / ".smoke_runs" / baseline.EXPERIMENT.name / datetime.now().strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    check = CheckFeatures()
    start = time.time()
    baseline.adaptive_trainer(config=cfg, data_dir=str(ROOT / "data"), save_dir=str(out),
                              cluster=False, experiment_tag="smoke_structural_features",
                              extra_callbacks=[check])
    mae = baseline.validate(out, check.rows, cfg, check)
    report = dict(passed=True, device=device, elapsed_seconds=round(time.time() - start, 1),
                  first_val_x_mae=mae, epochs=check.rows,
                  structure_flow=check.flow, guided_reconstruction_seen=check.guided_seen,
                  smoke_overrides=dict(epochs=4, max_data_size=512, batch_size=64,
                                       rff_dim_per_scale=4, bandwidth_multipliers=[0.5, 1., 2.],
                                       feature_steps=1, feature_max_samples=128))
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("FEATURE SMOKE PASSED")
    print(json.dumps(report, indent=2))
    print(f"Smoke output: {out}")


if __name__ == "__main__":
    main()
