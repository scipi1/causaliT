"""Capped held-out order comparison; no checkpoint or training changes."""

import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from diag_order_checkpoint import load_run, node_values, topo_positions, r2
from causaliT.training.forecaster_utils.minibatch_aggregation import EpochHSICAggregator


def main():
    start = time.perf_counter()
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    results = root / "experiments/6_INVESTIGATIONS/ORDER_FIRST_5/results"
    run = results / "baseline_pairwise_20261125T121141_b8ee10a7"
    ckpt = run / "k_0/checkpoints/epoch=799-train_loss=0.00.ckpt"
    model, S, X, idx, gt = load_run(run, ckpt)
    model.eval()
    V = node_values(model, S, X).numpy()
    rng = np.random.default_rng(42)
    tr = rng.permutation(idx["train"])[:2000]
    te = rng.permutation(idx["test"])[:1000]
    assert not np.intersect1d(tr, te).size
    n = V.shape[1]
    names = ["S1", "S2"] + [f"X{i}" for i in range(1, n - 1)]
    with torch.no_grad():
        learned = model.model.order_attention().deterministic_order_mask().sum(0).long().numpy()
    truth = topo_positions(gt)
    orders = {"learned": learned, "gt_topological": truth}
    for name in ("X2", "X7"):
        node = names.index(name)
        sequence = list(np.argsort(learned))
        sequence.remove(node)
        sequence.insert(int(truth[node]), node)
        pos = np.empty(n, dtype=int)
        pos[sequence] = np.arange(n)
        orders[f"move_{name}_to_gt_position"] = pos
    cache, rows, summaries = {}, [], []
    target = torch.tensor(V[te], dtype=torch.float32)
    for label, pos in orders.items():
        assert sorted(pos.tolist()) == list(range(n))
        residual = np.empty((len(te), n), dtype=np.float32)
        for i in range(n):
            parents = tuple(np.flatnonzero(pos < pos[i]).tolist())
            key = (i, parents)
            if key not in cache:
                if parents:
                    reg = HistGradientBoostingRegressor(max_iter=100, random_state=42)
                    reg.fit(V[tr][:, parents], V[tr, i])
                    pred = reg.predict(V[te][:, parents])
                else:
                    pred = np.full(len(te), V[tr, i].mean())
                cache[key] = V[te, i] - pred
            residual[:, i] = cache[key]
        mask = torch.tensor(pos[:, None] < pos[None, :], dtype=torch.float32)
        scores = []
        for seed in (1, 2, 3):
            agg = EpochHSICAggregator(model.anti_adjacency,
                                     {"rff_dim_per_scale": 32, "seed": seed})
            stats = agg.begin(target, torch.tensor(residual), mask)
            scores.append(stats["causal_log_term"])
            ratios = (agg.state["H"] / agg.state["nu"]).numpy()
            for i in range(n):
                pre = pos < pos[i]
                rows.append({"order": label, "node": names[i], "rff_seed": seed,
                             "position": int(pos[i]), "n_predecessors": int(pre.sum()),
                             "r2": float(r2(V[te, i], V[te, i] - residual[:, i])),
                             "predecessor_ratio_mean": float(ratios[i, pre].mean()) if pre.any() else None,
                             "predecessor_ratio_sum": float(ratios[i, pre].sum())})
        summary = {"order": label, "loss_mean": float(np.mean(scores)),
                   "loss_rff_std": float(np.std(scores)), "loss_by_rff_seed": scores,
                   "sequence": [names[i] for i in np.argsort(pos)]}
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    out = results / "closeup_cond_recon/quick_refit"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "nodes.csv", index=False)
    report = {"run": str(run), "checkpoint": str(ckpt), "train_n": len(tr), "test_n": len(te),
              "max_iter": 100, "seed": 42, "unique_regressions": len(cache),
              "elapsed_seconds": time.perf_counter() - start,
              "evaluation": "Held-out multiscale RFF approximation, per-pair null normalized; not exact minibatch training loss",
              "orders": summaries}
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(out / "sample_indices.npz", train=tr, test=te)
    print(f"Saved {out}; elapsed {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()