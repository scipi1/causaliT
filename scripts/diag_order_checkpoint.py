"""
Order diagnostics of a trained order-factorized checkpoint (read-only).

Test 1 - structural gradient vs ground truth (GT):
    Expected d L_struct / d order_scores over K Gumbel draws (training-time
    structural policy), for the minibatch loss and the aggregated (global
    RFF) loss.  Reports cos(-g, r_GT - r), the fraction of mis-ordered GT
    ancestor pairs that -g pushes the right way, per-node SNR, and the
    Kendall-to-GT of the noiseless order after small steps along -g.
Test 2 - regression conditioned on the learned order:
    R2 of the network under its own noiseless hard order (structural policy,
    eval) vs without order mask (recon policy, ~ the logged R2), and R2 of a
    per-node HistGradientBoosting refit on predecessors in the learned / GT
    order.  The global objective of the refit residuals is reported for both
    orders (identifiability check independent of the network).

Usage:
    python scripts/diag_order_checkpoint.py --exp_dir <results/run> [--K 32]
Writes <exp_dir>/diag_order/{summary.json, nodes.csv}.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

import causaliT.core.modules.order_factorized_attention as ofa
from causaliT import metrics as Mx
from causaliT.training.forecaster_utils.minibatch_aggregation import EpochHSICAggregator
from causaliT.training.forecaster_utils.order_path_training import forward_policy
from causaliT.training.forecasters.attention_selector_forecaster import (
    AttentionSelectorForecaster,
)
from causaliT.utils.hsic_signal_diagnostics import load_ground_truth

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


# ---------------------------------------------------------------- helpers
class FixedOrder:
    """Context: force the order module's hard assignment to permutation P
    (also in eval mode) by patching the module-level ``hard_assignment``."""

    def __init__(self, P):
        self.P = P

    def __enter__(self):
        self._orig = ofa.hard_assignment
        P = self.P
        ofa.hard_assignment = lambda scores: P.to(scores)

    def __exit__(self, *exc):
        ofa.hard_assignment = self._orig


def perm_from_positions(pos):
    """Permutation matrix P[i, k] = 1 iff node i at position k."""
    n = len(pos)
    P = torch.zeros(n, n)
    P[torch.arange(n), torch.as_tensor(pos)] = 1.0
    return P


def topo_positions(gt):
    """GT topological positions (gt[child, parent]); ties by node index."""
    n, left, order = gt.shape[0], set(range(gt.shape[0])), []
    while left:
        ready = sorted(i for i in left if not any(gt[i, j] for j in left))
        order.append(ready[0])
        left.remove(ready[0])
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)
    return pos


def kendall_of_M(Mo, gt):
    """Kendall-to-GT of a hard order mask (upstreamness = #successors)."""
    return Mx.order_agreement(Mo.sum(1).cpu().numpy(), gt)[1]


def r2(y, yhat):
    return 1.0 - np.mean((y - yhat) ** 2) / np.var(y)


def load_run(exp_dir, ckpt):
    model = AttentionSelectorForecaster.load_from_checkpoint(str(ckpt), map_location="cpu")
    cfg = model.config
    ds = DATA_ROOT / cfg["data"]["dataset"]
    d = np.load(ds / cfg["data"].get("filename_input", "ds.npz"))
    k0 = exp_dir / "k_0"
    idx = {s: np.load(k0 / f"fold_0_{s}_indices.npy") for s in ("train", "test")}
    S = torch.tensor(d["s"], dtype=torch.float32)
    X = torch.tensor(d["x"], dtype=torch.float32)
    return model, S, X, idx, load_ground_truth(ds).astype(float)


def node_values(model, S, X):
    v = model.val_idx
    return torch.nan_to_num(torch.cat([S[:, :, v], X[:, :, v]], dim=1)).squeeze(-1)


def residuals(model, S, X, structural, sampling="hard_st", bs=1024):
    """(target, residual) under the given forward policy, no grad."""
    out = []
    with torch.no_grad(), forward_policy(model.model, structural=structural,
                                         order_sampling=sampling):
        for a in range(0, S.shape[0], bs):
            out.append(model._order_residuals(S[a:a + bs], X[a:a + bs]))
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


# ---------------------------------------------------------------- test 1
def _grads(model, S, X, K, K_agg, bs, g):
    """Per-draw d L / d order_scores, minibatch and aggregated losses."""
    oa = model.model.order_attention()
    r = oa.order_scores
    agg = EpochHSICAggregator(model.anti_adjacency, {"rff_dim_per_scale": 32, "seed": 1})
    model._hsic_agg = None
    model.train()
    grads = {"minibatch": [], "aggregated": []}
    for k in range(max(K, K_agg)):
        oa.resample(g)
        if k < K:
            idx = torch.randperm(S.shape[0], generator=g)[:bs]
            with forward_policy(model.model, structural=True, order_sampling="hard_st"):
                loss = AttentionSelectorForecaster._anti_adjacency_hsic(model, S[idx], X[idx])
            grads["minibatch"].append(torch.autograd.grad(loss, r, allow_unused=True)[0])
        if k < K_agg:
            P = oa.sample_epoch_order()
            oa.set_epoch_order(P)
            t, res = residuals(model, S, X, structural=True)
            agg.begin(t, res, oa.order_mask(P))
            gk = torch.zeros_like(r)
            for b in torch.randperm(S.shape[0], generator=g).split(bs):
                with forward_policy(model.model, structural=True, order_sampling="hard_st"):
                    tb, rb = model._order_residuals(S[b], X[b])
                    l = agg.step_loss(tb, rb, None)
                gr = torch.autograd.grad(l, r, allow_unused=True)[0]
                if gr is not None:
                    gk += gr * len(b) / S.shape[0]
            grads["aggregated"].append(gk)
            oa.set_epoch_order(None)
    model.eval()
    return grads



def gradient_test(model, S, X, gt, K, K_agg, bs, seed):
    oa = model.model.order_attention()
    r = oa.order_scores
    N = r.numel()
    grads = _grads(model, S, X, K, K_agg, bs, torch.Generator().manual_seed(seed))
    with torch.no_grad():
        M_learn = oa.deterministic_order_mask()
        u_learn = M_learn.sum(1)                     # #successors: upstreamness
        rc = r - r.mean()
        # Sign linking scores to upstreamness (empirical, robust to convention).
        c = np.corrcoef(rc.numpy(), u_learn.numpy())[0, 1]
        sgn = 1.0 if not np.isfinite(c) or c >= 0 else -1.0
        pos_gt = topo_positions(gt)
        u_gt = torch.tensor(N - 1 - pos_gt, dtype=r.dtype)
        target = sgn * (u_gt - u_gt.mean()) / u_gt.std() * rc.std() + r.mean()
        d_gt = target - r
        anc = Mx._closure(gt > 0.5)                  # anc[i, j]: j ancestor of i
        mis = [(j, i) for i in range(N) for j in range(N)
               if anc[i, j] and M_learn[j, i] < 0.5]
    out = {"kendall_learned": kendall_of_M(M_learn, gt), "score_sign": sgn,
           "n_misordered_ancestor_pairs": len(mis)}
    for name, gl in grads.items():
        gl = [x for x in gl if x is not None]
        if not gl:
            out[name] = "no gradient reaches order_scores"
            continue
        G = torch.stack(gl)
        gm = G.mean(0)
        step = -gm
        cos = float(torch.nn.functional.cosine_similarity(step, d_gt, dim=0))
        fixed = (np.mean([float(sgn * (step[j] - step[i]) > 0) for j, i in mis])
                 if mis else float("nan"))
        snr = (gm.abs() / (G.std(0) / len(gl) ** 0.5).clamp_min(1e-12)).numpy()
        steps = {}
        with torch.no_grad():
            r0 = r.detach().clone()
            for eta in (0.05, 0.2, 0.5, 1.0):
                r.copy_(r0 + eta * rc.norm() * step / step.norm().clamp_min(1e-12))
                steps[str(eta)] = kendall_of_M(oa.deterministic_order_mask(), gt)
            r.copy_(r0)
        out[name] = {"n_draws": len(gl), "cos_to_gt": cos,
                     "frac_misordered_pairs_pushed_right": fixed,
                     "median_node_snr": float(np.median(snr)),
                     "kendall_after_step": steps, "grad_norm": float(gm.norm())}
    return out, M_learn, pos_gt


# ---------------------------------------------------------------- test 2
def refit_r2(V, tr, te, pos, seed):
    """Per-node HGB refit on predecessors; test R2 and test residuals."""
    N = V.shape[1]
    r2s, res = np.zeros(N), np.zeros((len(te), N))
    for i in range(N):
        pa = np.where(pos < pos[i])[0]
        y = V[:, i]
        if pa.size == 0:
            res[:, i] = y[te] - y[tr].mean()
            continue
        m = HistGradientBoostingRegressor(max_iter=300, random_state=seed)
        m.fit(V[tr][:, pa], y[tr])
        p = m.predict(V[te][:, pa])
        r2s[i], res[:, i] = r2(y[te], p), y[te] - p
    return r2s, res


def global_L(model, target, resid, Mo):
    """Global aggregated objective of the run's loss config (test fold)."""
    agg = EpochHSICAggregator(model.anti_adjacency, {"rff_dim_per_scale": 32, "seed": 1})
    return agg.begin(target.float(), resid.float(), Mo.float())["causal_log_term"]


def _r2_rows(t, res):
    return [r2(t[:, i].numpy(), (t - res)[:, i].numpy()) for i in range(t.shape[1])]



def regression_test(model, S, X, idx, M_learn, pos_gt, n_random, seed):
    oa = model.model.order_attention()
    te, tr = idx["test"], idx["train"]
    St, Xt = S[te], X[te]
    model.eval()
    V = node_values(model, S, X).numpy()
    N = V.shape[1]
    rows, summ = {}, {}
    # Network: no order mask (recon policy, ~ logged R2) / own / GT order.
    t, r_rec = residuals(model, St, Xt, structural=False)
    rows["net_noorder"] = _r2_rows(t, r_rec)
    _, r_own = residuals(model, St, Xt, structural=True)
    rows["net_learned"] = _r2_rows(t, r_own)
    P_gt = perm_from_positions(pos_gt)
    with FixedOrder(P_gt):
        _, r_gto = residuals(model, St, Xt, structural=True)
    rows["net_gt"] = _r2_rows(t, r_gto)
    M_gt = oa.order_mask(P_gt)
    summ["L_net_learned"] = global_L(model, t, r_own, M_learn)
    summ["L_net_gt"] = global_L(model, t, r_gto, M_gt)
    # Refit on predecessors (independent of the network).
    pos_learn = M_learn.sum(0).long().numpy()        # #predecessors = position
    rows["refit_learned"], res_l = refit_r2(V, tr, te, pos_learn, seed)
    rows["refit_gt"], res_g = refit_r2(V, tr, te, pos_gt, seed)
    tt = torch.tensor(V[te])
    summ["L_refit_learned"] = global_L(model, tt, torch.tensor(res_l), M_learn)
    summ["L_refit_gt"] = global_L(model, tt, torch.tensor(res_g), M_gt)
    rng = np.random.default_rng(seed)
    Lr, Ln = [], []
    for _ in range(n_random):
        pos = rng.permutation(N)
        Pm = perm_from_positions(pos)
        Mr = oa.order_mask(Pm)
        _, res = refit_r2(V, tr, te, pos, seed)
        Lr.append(global_L(model, tt, torch.tensor(res), Mr))
        with FixedOrder(Pm):
            _, r_rand = residuals(model, St, Xt, structural=True)
        Ln.append(global_L(model, t, r_rand, Mr))
    summ.update(L_refit_random_mean=float(np.mean(Lr)), L_refit_random_min=float(np.min(Lr)),
                L_net_random_mean=float(np.mean(Ln)), L_net_random_min=float(np.min(Ln)))
    for k, v in rows.items():
        summ[f"R2_{k}"] = float(np.mean(v))
    return summ, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--ckpt", default="epoch=799-train_loss=0.00.ckpt")
    ap.add_argument("--K", type=int, default=32, help="draws, minibatch gradient")
    ap.add_argument("--K_agg", type=int, default=8, help="draws, aggregated gradient")
    ap.add_argument("--n_sub", type=int, default=2048, help="train samples for test 1")
    ap.add_argument("--n_random", type=int, default=5, help="random orders, test 2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    torch.manual_seed(a.seed)
    model, S, X, idx, gt = load_run(exp, exp / "k_0" / "checkpoints" / a.ckpt)
    bs = int(model.config["training"]["batch_size"])
    sub = np.random.default_rng(a.seed).permutation(idx["train"])[:a.n_sub]
    t1, M_learn, pos_gt = gradient_test(model, S[sub], X[sub], gt, a.K, a.K_agg, bs, a.seed)
    t2, nodes = regression_test(model, S, X, idx, M_learn, pos_gt, a.n_random, a.seed)
    res = {"run": exp.name, "test1_gradient": t1, "test2_regression": t2}
    out = exp / "diag_order"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    nodes.to_csv(out / "nodes.csv")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

