"""Bounded warmup -> joint smoke fit; no full experiment training."""
import json
from pathlib import Path

import pytorch_lightning as pl
import torch

from causaliT.training.adaptive_trainer import adaptive_trainer
from causaliT.training.core.experiment_control import find_yml_files


class CheckPolicy(pl.Callback):
    def __init__(self):
        self.epochs = []

    def on_train_epoch_start(self, trainer, model):
        assert model.model.random_reconstruction_order
        self.before = model.model.order_attention().order_scores.detach().clone()

    def on_train_epoch_end(self, trainer, model):
        oa = model.model.order_attention()
        mask = oa.last_random_reconstruction_mask
        assert torch.equal(mask.sum(0).sort().values.cpu(), torch.arange(20).float())
        assert torch.isfinite(oa.order_scores).all()
        delta = float((oa.order_scores.detach() - self.before).abs().max())
        self.epochs.append({'epoch': trainer.current_epoch, 'order_delta': delta})


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    arm = root / 'experiments/6_INVESTIGATIONS/FULL_TRAIN/full_train_v1_random_order'
    cfg, _ = find_yml_files(dir=str(arm))
    cfg['experiment'].update(max_epochs=3, batch_size=64)
    cfg['training'].update(max_epochs=3, batch_size=64, num_workers=0)
    cfg['data']['max_data_size'] = 512
    cfg['model']['kwargs']['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg['evaluation']['functions'] = []
    cfg['adaptive_training']['total_epoch_budget'] = 3
    cfg['adaptive_training']['warmup'].update(min_epochs=1, max_epochs=1)
    cfg['adaptive_training']['joint'].update(min_epochs=2, max_epochs=2)
    out = root / '.smoke_runs/random_order'
    out.mkdir(parents=True, exist_ok=True)
    check = CheckPolicy()
    adaptive_trainer(config=cfg, data_dir=str(root / 'data'), save_dir=str(out),
                     cluster=False, experiment_tag='smoke_random_order',
                     extra_callbacks=[check])
    assert check.epochs[0]['order_delta'] == 0
    assert any(row['order_delta'] > 0 for row in check.epochs[1:])
    (out / 'policy_check.json').write_text(json.dumps(check.epochs, indent=2))
    print('SMOKE PASSED', check.epochs)


if __name__ == '__main__':
    main()