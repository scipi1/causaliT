"""Frozen, paired validation diagnostic for random versus ordered conditioning.

Run with python -m causaliT.evaluation.eval_funs.conditioning_gap RUN_DIR.
This deliberately uses uniform BKD at every checkpoint, not the later guided
baseline. It measures an operational gap, not excess error versus a refitted
conditional regressor. No optimization or HSIC computation is performed.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
import yaml

from causaliT.training.forecaster_utils.order_path_training import forward_policy


@torch.no_grad()
def paired_errors(model, batches, seed=12345):
    """Return sample-weighted per-node errors on a disposable eval model.

    The caller owns the model: eval counters and forward caches are changed.
    Parameters are never updated. Each invocation resets the BKD sequence.
    """
    model.eval()
    for module in model.model.modules():
        if hasattr(module, 'set_bkd_eval'):
            module.set_bkd_eval(True, seed=seed)
            module.set_bkd_phase_active(True)
            module._bkd_eval_step.zero_()
    sums = {}
    count = 0
    for S, X in batches:
        target = X[:, :, model.val_idx]
        if model.homogeneous_nodes:
            target = torch.cat([S[:, :, model.val_idx], target], dim=1)
        target = torch.nan_to_num(target)
        for name, structural in (("random", False), ("conditioned", True)):
            with forward_policy(model.model, structural=structural, order_sampling='hard_st'):
                pred = model(S, X)[0].squeeze(-1)
            error = pred - target
            for metric, value in (("mae", error.abs()), ("mse", error.square())):
                key = f"{name}_{metric}"
                sums[key] = sums.get(key, 0) + value.double().sum(dim=0).cpu()
        count += len(S)
    if count == 0:
        raise ValueError('Validation batches are empty.')
    result = {key: value.numpy() / count for key, value in sums.items()}
    for metric in ('mae', 'mse'):
        result[f'gap_{metric}'] = result[f'conditioned_{metric}'] - result[f'random_{metric}']
    return result


def evaluate_run(run_dir, epochs=(109, 139, 179, 189), seeds=(12345, 23456, 34567),
                 batch_size=512, max_samples=None, device=None):
    """Evaluate exact saved epochs on saved validation indices; never use train fallback."""
    from causaliT.training.forecasters.attention_selector_forecaster import AttentionSelectorForecaster

    run = Path(run_dir).resolve()
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    cfg_run = yaml.safe_load((run / 'config.yaml').read_text())
    data_cfg = cfg_run['data']
    data_dir = Path(data_cfg['data_root']) / data_cfg['dataset']
    indices = np.load(run / 'k_0' / 'fold_0_val_indices.npy')
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError('max_samples must be positive.')
        indices = indices[:max_samples]
    with np.load(data_dir / (data_cfg.get('filename_input') or 'ds.npz')) as data:
        S = torch.tensor(data['s'][indices], dtype=torch.float32)
        X = torch.tensor(data['x'][indices], dtype=torch.float32)
    log = pd.read_csv(run / 'k_0/logs/csv/version_0/metrics.csv')
    log = log.dropna(subset=['epoch']).groupby('epoch').last()
    transitions = json.loads((run / 'adaptive_training_summary.json').read_text())['transitions']
    rows = []
    for epoch in epochs:
        matches = list((run / 'k_0/checkpoints').glob(f'epoch={epoch}-*.ckpt'))
        if len(matches) != 1:
            raise ValueError(f'Expected one checkpoint for epoch {epoch}, found {len(matches)}.')
        ck = torch.load(matches[0], map_location='cpu', weights_only=False)
        cfg = deepcopy(ck['hyper_parameters'])
        cfg['model']['kwargs']['device'] = str(device)
        cfg['data']['data_root'] = str(data_dir.parent)
        model = AttentionSelectorForecaster(cfg, data_dir=str(data_dir))
        model.load_state_dict(ck['state_dict'], strict=True)
        model.to(device).eval()
        model.model.random_reconstruction_order = False
        model.requires_grad_(False)
        if not model.homogeneous_nodes:
            raise ValueError('This run diagnostic currently requires homogeneous_nodes.')
        oa = model.model.order_attention()
        # Fixed uniform baseline isolates checkpoint quality from BKD guidance.
        oa.bkd_guide = None
        p = float(cfg_run['adaptive_training']['joint']['batch_key_dropout'])
        for module in model.model.modules():
            if hasattr(module, 'set_bkd_schedule'):
                module.set_bkd_schedule(p0=p)
        model.model.set_stage_policy('recon', gate_sampling='hard', order_sampling='none')
        tau = log.loc[:epoch, 'order_tau'].dropna()
        if tau.empty:
            raise ValueError(f'Missing logged temperature at epoch {epoch}.')
        model.model.set_order_temperature(tau=float(tau.iloc[-1]))
        scores = oa.order_scores.detach().cpu()
        ranks = torch.argsort(torch.argsort(-scores, stable=True), stable=True).numpy() + 1
        ns = S.shape[1]
        labels = [f'S{i + 1}' for i in range(ns)] + [f'X{i + 1}' for i in range(X.shape[1])]
        phase = next(t['from_phase'] for t in transitions if epoch <= t['global_epoch'])
        for seed in seeds:
            batches = ((S[i:i + batch_size].to(device), X[i:i + batch_size].to(device))
                       for i in range(0, len(S), batch_size))
            result = paired_errors(model, batches, seed)
            for j, node in enumerate(labels):
                rows.append(dict(epoch=epoch, phase=phase, seed=seed, node=node,
                                 rank=int(ranks[j]), samples=len(S), tau=float(tau.iloc[-1]),
                                 **{key: float(value[j]) for key, value in result.items()}))
        del model, ck
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--epochs', type=int, nargs='+', default=[109, 139, 179, 189])
    parser.add_argument('--seeds', type=int, nargs='+', default=[12345, 23456, 34567])
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--device')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    frame = evaluate_run(**vars(args))
    out = args.run_dir.resolve() / 'eval' / 'conditioning_gap'
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / 'per_node.csv', index=False)
    metrics = ['random_mae', 'conditioned_mae', 'gap_mae', 'random_mse', 'conditioned_mse', 'gap_mse']
    summary = frame.groupby(['epoch', 'phase', 'seed'])[metrics].mean()
    summary.to_csv(out / 'paired.csv')
    (out / 'settings.json').write_text(json.dumps(vars(args), default=str, indent=2))
    print(summary.to_string())
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()