"""``GradientGTAnalysis``: notebook entry point for one adaptive-training run.

Discovers logs, GT, checkpoints and the logged order temperature of a run
folder, and exposes every gradient-GT analysis as a method returning a
DataFrame.  Probe computations are cached in ``<run>/eval/``.

    >>> ga = GradientGTAnalysis(run_dir)
    >>> sel = ga.select_peak("dag/order_pair_acc_full")
    >>> G = ga.gradients(sel)
    >>> summary, per_node = ga.alignment(G)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
import yaml

from . import cache
from .alignment import gradient_gt_alignment, step_effect
from .diagnostics import (gradient_magnitude, node_attribution, order_trades, pair_status,
                          select_peak_checkpoints, trade_summary)
from .gt import load_gt_adjacency, signed_gt_targets
from .pair_terms import aggregate_pair_terms
from .probe import StructGradResult

PATH_VARIANTS = ("weight", "residual", "surgery_global", "surgery_node")


class GradientGTAnalysis:
    """Gradient-GT analyses of one run folder (``<run>/k_<fold>/...``).

    Args:
        run_dir: run folder (holds ``config.yaml`` and ``k_<fold>/``).
        fold: fold folder name.
        eval_dir: cache folder (default ``<run>/eval``).
        device: probe device (default cuda if available).
    """

    def __init__(self, run_dir: Union[str, Path], fold: str = "k_0",
                 eval_dir: Optional[Union[str, Path]] = None, device=None):
        self.run = Path(run_dir)
        self.fold = self.run / fold
        self.eval = Path(eval_dir) if eval_dir else self.run / "eval"
        self.device = device
        cfg = yaml.safe_load((self.run / "config.yaml").read_text())
        e, d = cfg["experiment"], cfg["data"]
        self.n_source = int(e["n_source"])
        self.nodes = ([f"S{i}" for i in range(1, self.n_source + 1)]
                      + [f"X{i}" for i in range(1, int(e["n_input"]) + 1)])
        self.data_dir = Path(d["data_root"]) / d["dataset"]
        self.A = load_gt_adjacency(self.data_dir, self.nodes)
        self.R = signed_gt_targets(self.A)["ancestor"]
        raw = pd.read_csv(self.fold / "logs" / "csv" / "version_0" / "metrics.csv")
        self.log = raw.dropna(subset=["epoch"]).groupby("epoch").last()
        self.log.index = self.log.index.astype(int)
        self.ckpts = {int(p.name.split("=")[1].split("-")[0]): p
                      for p in (self.fold / "checkpoints").glob("epoch=*.ckpt")}
        tr = self.fold / "fold_0_train_indices.npy"
        self.train_idx = np.load(tr) if tr.exists() else None

    # -- selection ----------------------------------------------------------
    def tau_at(self, epoch: int) -> Optional[float]:
        """Logged order temperature at (or last before) ``epoch``."""
        if "order_tau" not in self.log:
            return None
        s = self.log["order_tau"].loc[:epoch].dropna()
        return float(s.iloc[-1]) if len(s) else None

    def select_peak(self, metric: str = "dag/order_pair_acc_full", smooth: int = 5,
                    drop: float = 0.02, maximize: bool = True) -> Dict[str, int]:
        """A / B / C checkpoint epochs around the peak of ``metric``."""
        return select_peak_checkpoints(self.log[metric], list(self.ckpts), smooth, drop, maximize)

    def probe(self, epoch: int):
        """``StructuralGradientProbe`` for the checkpoint at ``epoch``."""
        from .probe import StructuralGradientProbe
        return StructuralGradientProbe(self.ckpts[epoch], tau=self.tau_at(epoch),
                                       device=self.device, train_idx=self.train_idx)

    # -- probes (cached in eval/) ---------------------------------------------
    def gradients(self, sel: Mapping[str, int], mode: str = "hsic_unrolled",
                  n_batches: int = 8, batch_size: int = 512,
                  aggregation: Optional[str] = None, noise_scale: Optional[float] = None,
                  recompute: bool = False) -> Dict[str, StructGradResult]:
        """Mean structural gradient at each selected checkpoint (cached).

        ``aggregation`` / ``noise_scale`` override the trained setting for
        the probe only (None = as trained).
        """
        stem = "struct_grad_" + cache.tag(mode, n_batches, batch_size,
                                          agg=aggregation, noise=noise_scale)
        legacy = (f"agg_grad_rowmax_K{n_batches}_bs{batch_size}"
                  if aggregation == "row_max_rest" and noise_scale is None else None)
        if not recompute:
            for s in (stem, legacy):
                res = cache.load_results(self.eval / s, sel) if s else None
                if res is not None:
                    return res
        res = {}
        for k, e in sel.items():
            p = self.probe(e)
            if noise_scale is not None:
                p.set_noise_scale(noise_scale)
            res[k] = p.gradient(mode=mode, n_batches=n_batches, batch_size=batch_size,
                                aggregation=aggregation)
            res[k].meta.update(epoch=e, noise_scale=noise_scale)
            del p
        cache.save_results(self.eval / stem, res)
        return res

    def paths(self, sel: Mapping[str, int], n_batches: int = 8, batch_size: int = 512,
              recompute: bool = False) -> Dict[str, Dict[str, StructGradResult]]:
        """Weight / residual paths and surgery variants: ckpt -> variant -> result.

        Cached in ``path_grad_K{K}_bs{BS}.npz`` (+ .json) with keys
        ``<ckpt>|<variant>|<param>|grad|per_batch`` and ``<ckpt>|value|<param>``.
        """
        stem = self.eval / f"path_grad_K{n_batches}_bs{batch_size}"
        npz, js = stem.with_suffix(".npz"), stem.with_suffix(".json")
        if npz.exists() and js.exists() and not recompute:
            import json
            meta = json.loads(js.read_text())
            if {k: m.get("epoch") for k, m in meta.items()} == dict(sel):
                z = np.load(npz)
                out = {}
                for k in sel:
                    vals = {key.split("|")[2]: z[key] for key in z.files
                            if key.startswith(f"{k}|value|")}
                    out[k] = {}
                    for v in PATH_VARIANTS:
                        g, pb = {}, {}
                        for key in z.files:
                            parts = key.split("|")
                            if parts[0] == k and parts[1] == v:
                                (g if parts[3] == "grad" else pb)[parts[2]] = z[key]
                        out[k][v] = StructGradResult(g, vals, pb, {**meta[k], "mode": f"paths:{v}"})
                return out
        out, arrs, info = {}, {}, {}
        for k, e in sel.items():
            res = self.probe(e).path_gradient(n_batches, batch_size)
            out[k] = res
            for v, r in res.items():
                r.meta["epoch"] = e
                for n in r.grads:
                    arrs[f"{k}|{v}|{n}|grad"] = r.grads[n]
                    arrs[f"{k}|{v}|{n}|per_batch"] = r.per_batch[n]
            for n, val in res["weight"].values.items():
                arrs[f"{k}|value|{n}"] = val
            info[k] = {**res["weight"].meta, "mode": "paths"}
        import json
        self.eval.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, **arrs)
        js.write_text(json.dumps(info, indent=2, default=str))
        return out

    def pair_terms(self, sel: Mapping[str, int], n_batches: int = 8, batch_size: int = 512,
                   recompute: bool = False) -> Dict[str, Dict[str, np.ndarray]]:
        """Per-pair loss terms ``T`` and upstream masks ``up`` (cached npz)."""
        path = self.eval / f"pair_terms_K{n_batches}_bs{batch_size}.npz"
        if path.exists() and not recompute:
            z = np.load(path)
            if all(f"{k}|T" in z.files for k in sel):
                return {k: {"T": z[f"{k}|T"], "up": z[f"{k}|up"]} for k in sel}
        out = {k: self.probe(e).pair_matrix(n_batches, batch_size) for k, e in sel.items()}
        self.eval.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f"{k}|{f}": v[f] for k, v in out.items() for f in ("T", "up")})
        return out

    # -- analyses (no model needed) -------------------------------------------
    def alignment(self, results: Mapping[str, StructGradResult]):
        """(summary, per_node) of cos(-g, signed GT), checkpoints stacked."""
        rows, per = [], []
        for k, r in results.items():
            s, p = gradient_gt_alignment(r.grads, self.A, self.n_source, self.nodes)
            rows.append({"ckpt": k, "epoch": r.meta.get("epoch"), **s})
            p = p.reset_index()
            p["ckpt"] = k
            per.append(p)
        return pd.DataFrame(rows).set_index("ckpt"), pd.concat(per, ignore_index=True)

    def magnitude(self, results: Mapping[str, StructGradResult]) -> pd.DataFrame:
        """Gradient norms, batch consistency and G_S saturation."""
        return gradient_magnitude(results)

    def step_effect(self, results: Mapping[str, StructGradResult],
                    steps: Sequence[float] = (0.01, 0.03, 0.1, 0.3, 1.0)) -> pd.DataFrame:
        """Pair-accuracy change after a step along -g, per checkpoint (T3)."""
        out = []
        for k, r in results.items():
            df = step_effect(r.values["order_scores"], r.grads["order_scores"], self.A, steps)
            df.insert(0, "ckpt", k)
            out.append(df)
        return pd.concat(out, ignore_index=True)

    @staticmethod
    def _scores(results):
        return {k: r.values["order_scores"] for k, r in results.items()}

    def order_trades(self, results: Mapping[str, StructGradResult]) -> pd.DataFrame:
        """Gained / lost upstream nodes of every moved node (GT-labelled)."""
        return order_trades(self._scores(results), self.A, self.nodes)

    def trade_summary(self, results: Mapping[str, StructGradResult]) -> pd.DataFrame:
        """Counts of gained / lost upstream nodes by GT relation."""
        return trade_summary(self._scores(results), self.A)

    def pair_status(self, results: Mapping[str, StructGradResult]) -> pd.DataFrame:
        """Per ordered pair: GT relation, upstream / selected status, flips."""
        gates = {k: r.values["struct_gate_logits"] for k, r in results.items()
                 if "struct_gate_logits" in r.values}
        return pair_status(self._scores(results), self.A, self.nodes, gates)

    def node_attribution(self, results: Mapping[str, StructGradResult]) -> pd.DataFrame:
        """|order error| change between checkpoints + per-node alignment."""
        err = pd.DataFrame(
            {k: [self.log[f"dag/order_err_{n}"].get(r.meta.get("epoch"), np.nan)
                 if f"dag/order_err_{n}" in self.log else np.nan for n in self.nodes]
             for k, r in results.items()}, index=self.nodes)
        return node_attribution(err, self.alignment(results)[1])

    def aggregation_summary(self, terms: Mapping[str, Dict[str, np.ndarray]]) -> pd.DataFrame:
        """pair_mean / row_max_rest per checkpoint (mean and sd over batches)."""
        rows = []
        for k, v in terms.items():
            ag = aggregate_pair_terms(v["T"], v["up"])
            rows.append({"ckpt": k, **{f"{a}_{s}": float(getattr(np, s)(ag[a]))
                                       for a in ("pair_mean", "row_max_rest")
                                       for s in ("mean", "std")}})
        return pd.DataFrame(rows).set_index("ckpt")

    def noise_scan(self, epoch: int, noises: Sequence[float] = (1.0, 0.3, 0.1, 0.03),
                   n_batches: int = 8, batch_size: int = 512,
                   recompute: bool = False) -> pd.DataFrame:
        """Sampled-order agreement / stability and gradient alignment vs the
        Gumbel noise scale at one checkpoint (cached csv)."""
        path = self.eval / f"noise_scan_e{epoch}_K{n_batches}_bs{batch_size}.csv"
        if path.exists() and not recompute:
            df = pd.read_csv(path)
            if set(noises) <= set(df["noise"]):
                return df[df["noise"].isin(noises)].reset_index(drop=True)
        from .alignment import _cos
        t = signed_gt_targets(self.A)["order"]
        p = self.probe(epoch)
        r = p.model.model.order_attention().order_scores.detach().cpu().numpy()
        det = (r[None, :] > r[:, None]).astype(float)       # det[t, s]: s before t
        off = ~np.eye(len(r), dtype=bool)
        rows = []
        for s in noises:
            p.set_noise_scale(s)
            up = p.pair_matrix(n_batches, batch_size)["up"]
            g = p.gradient(mode="hsic_unrolled", n_batches=n_batches, batch_size=batch_size)
            pb = g.per_batch["order_scores"]
            rows.append({
                "noise": s,
                "agree_with_scores": float((up == det[None])[:, off].mean()),
                "stable_across_batches": float(np.all(up == up[0], axis=0)[off].mean()),
                "cosGT": _cos(-g.grads["order_scores"], t),
                "cosGT_per_batch_mean": float(np.mean([_cos(-x, t) for x in pb])),
                "batch_consistency": float(np.linalg.norm(pb.mean(0))
                                           / np.linalg.norm(pb, axis=1).mean()),
                "|g|": float(np.linalg.norm(g.grads["order_scores"]))})
        df = pd.DataFrame(rows)
        self.eval.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df
