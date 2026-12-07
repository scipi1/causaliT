"""Resource-bounded smoke of random preparation and guided alternation."""
import json
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch

from causaliT.training.adaptive_trainer import adaptive_trainer
from causaliT.training.core.experiment_control import find_yml_files


class CheckPhases(pl.Callback):
    def __init__(self):
        self.rows = []
        self.guided_seen = False

    def on_train_start(self, trainer, model):
        oa = model.model.order_attention()

        def check_forward(module, inputs, output):
            if module.training and module.stage == 'recon':
                if module.order_sampling == 'random':
                    assert module.last_bkd_keep is None
                    counts = module.last_random_reconstruction_mask.sum(0).sort().values
                    torch.testing.assert_close(counts.cpu(), torch.arange(20).float())
                elif float(module.bkd_guide_frac) > 0:
                    assert module.last_bkd_keep is not None
                    assert module.last_bkd_keep.ndim == 2
                    self.guided_seen = True
        self.hook = oa.register_forward_hook(check_forward)

    def on_train_epoch_start(self, trainer, model):
        controller = next(c for c in trainer.callbacks if hasattr(c, 'current_phase'))
        phase = controller.current_phase
        assert model.model.random_reconstruction_order == (phase != 'reconstruct')
        if phase == 'structure':
            assert model.structural_grad == 'hsic_unrolled'
        if phase == 'joint':
            assert model.structural_grad == 'hsic'
        self.phase = phase
        self.before = model.model.order_attention().order_scores.detach().clone()

    def on_train_epoch_end(self, trainer, model):
        scores = model.model.order_attention().order_scores.detach()
        assert torch.isfinite(scores).all()
        delta = float((scores - self.before).abs().max())
        if self.phase in ('warmup', 'reconstruct'):
            assert delta == 0
        self.rows.append(dict(epoch=trainer.current_epoch, phase=self.phase, order_delta=delta))

    def on_train_end(self, trainer, model):
        self.hook.remove()


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    arm = root / 'experiments/6_INVESTIGATIONS/FULL_TRAIN/full_train_v1_random_order_alternate'
    cfg, _ = find_yml_files(dir=str(arm))
    cfg['experiment'].update(max_epochs=8, batch_size=32)
    cfg['training'].update(max_epochs=8, batch_size=32, num_workers=0)
    cfg['data']['max_data_size'] = 256
    cfg['model']['kwargs']['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg['model']['kwargs']['bkd_order_guided']['anneal_epochs'] = 1
    cfg['evaluation']['functions'] = []
    ad = cfg['adaptive_training']
    ad['total_epoch_budget'] = 8
    ad['warmup'].update(min_epochs=1, max_epochs=1)
    ad['joint'].update(min_epochs=2, max_epochs=2)
    ad['structure'].update(max_epochs=2)
    ad['reconstruct'].update(min_epochs=2, max_epochs=2)
    out = root / '.smoke_runs/random_order_alternate'
    if (out / 'adaptive_training_summary.json').exists():
        raise RuntimeError('Smoke output already exists; use a fresh output directory.')
    out.mkdir(parents=True, exist_ok=True)
    check = CheckPhases()
    adaptive_trainer(config=cfg, data_dir=str(root / 'data'), save_dir=str(out),
                     cluster=False, experiment_tag='smoke_random_order_alternate',
                     extra_callbacks=[check])
    assert {'warmup', 'joint', 'structure', 'reconstruct'} <= {r['phase'] for r in check.rows}
    for phase in ('joint', 'structure'):
        assert any(r['order_delta'] > 0 for r in check.rows if r['phase'] == phase)
    assert check.guided_seen, 'Guided pairwise BKD was never used.'
    metrics = pd.read_csv(out / 'k_0/logs/csv/version_0/metrics.csv')
    # Reconstruction metrics are f(Y_hat, Y) of the phase's prediction forward.
    for col in ('val_x_mae', 'val_loss_x', 'train_x_mae'):
        values = torch.tensor(metrics[col].dropna().to_numpy())
        assert len(values) and torch.isfinite(values).all()
    report = dict(passed=True, guided_bkd_seen=check.guided_seen, epochs=check.rows)
    (out / 'policy_check.json').write_text(json.dumps(report, indent=2))
    print('SMOKE PASSED', json.dumps(report))


if __name__ == '__main__':
    main()