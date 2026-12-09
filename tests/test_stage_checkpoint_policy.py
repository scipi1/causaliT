"""Checkpoint policy of the adaptive trainer.

* stage checkpoints are written only at schedule-stage ends (never at the
  reconstruct <-> structure switches inside ``alternate``);
* ``activate_save_stage_checkpoint: false`` disables them all;
* ``training.save_ckpt_every_n_epochs: none`` disables periodic fold
  checkpoints (last.ckpt only).

Run with:  pytest tests/test_stage_checkpoint_policy.py -v
"""

import shutil
import sys
import tempfile
from pathlib import Path

import pytest
from pytorch_lightning.callbacks import ModelCheckpoint

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from causaliT.training.adaptive_trainer import PhaseController
from causaliT.training.callbacks.training_callbacks import get_checkpoint_callback
from tests.test_adaptive_joint_schedule import _Module, _drive


@pytest.fixture
def tmp_path():
    """Workspace-local temp dir (system temp is not accessible here)."""
    base = project_root / ".pytest_tmp"
    base.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=str(base)))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class _RecordingTrainer:
    """Fake trainer that records the checkpoint paths it is asked to save."""

    def __init__(self, max_epochs=1000):
        self.current_epoch = 0
        self.sanity_checking = False
        self.callback_metrics = {}
        self.optimizers = []
        self.should_stop = False
        self.max_epochs = max_epochs
        self.saved = []

    def save_checkpoint(self, path):
        self.saved.append(Path(path).name)


def _make(tmp_path, **ad):
    base = {"monitor": "val_x_mae", "total_epoch_budget": 1000,
            "reconstruct": {"max_epochs": 2}, "structure": {"max_epochs": 2},
            "eval_dag": False}
    base.update(ad)
    return PhaseController(config={"adaptive_training": base, "model": {}},
                           data_dir=str(tmp_path), save_dir=str(tmp_path),
                           cluster=True)


def _run_joint_alternate(c):
    trainer, m = _RecordingTrainer(), _Module()
    c.on_train_start(trainer, m)
    _drive(c, trainer, m, range(0, 12))
    c.on_train_end(trainer, m)
    return trainer


def test_only_stage_end_checkpoints(tmp_path):
    c = _make(tmp_path, schedule=["joint", "alternate"], joint={"max_epochs": 2})
    trainer = _run_joint_alternate(c)
    phases = [t["from_phase"] for t in c.transitions]
    # joint end, several reconstruct <-> structure switches, final stop.
    assert phases[0] == "joint" and phases.count("structure") >= 2
    assert c.transitions[-1]["to_phase"] == "stop"
    last = c.transitions[-1]
    assert trainer.saved == [
        "phase_00_joint_end.ckpt",
        f"phase_{last['phase_index']:02d}_{last['from_phase']}_end.ckpt",
    ]
    for t in c.transitions[1:-1]:
        assert t["checkpoint"] is None
    assert c.transitions[0]["checkpoint"].endswith("phase_00_joint_end.ckpt")


def test_alternate_only_saves_final_checkpoint(tmp_path):
    c = _make(tmp_path, schedule=["alternate"], alternate_start="reconstruct")
    trainer = _run_joint_alternate(c)
    assert len(c.transitions) > 2
    assert len(trainer.saved) == 1
    assert c.transitions[0]["phase_index"] == 0   # no index shift at start


def test_stage_checkpoints_disabled(tmp_path):
    c = _make(tmp_path, schedule=["joint", "alternate"], joint={"max_epochs": 2},
              activate_save_stage_checkpoint=False)
    trainer = _run_joint_alternate(c)
    assert trainer.saved == []
    assert all(t["checkpoint"] is None for t in c.transitions)
    assert len(c.transitions) > 2          # metadata rows still recorded


def _periodic(callbacks):
    return next(cb for cb in callbacks if isinstance(cb, ModelCheckpoint))


@pytest.mark.parametrize("value", ["none", "None", "NONE"])
def test_save_ckpt_every_none(tmp_path, value):
    ckpt = _periodic(get_checkpoint_callback(str(tmp_path), value))
    assert ckpt.save_top_k == 0 and ckpt.save_last


def test_save_ckpt_every_int(tmp_path):
    ckpt = _periodic(get_checkpoint_callback(str(tmp_path), 10))
    assert ckpt.save_top_k == -1 and ckpt._every_n_epochs == 10


@pytest.mark.parametrize("bad", [0, -1, "never", None, True, 2.5])
def test_save_ckpt_every_invalid(tmp_path, bad):
    with pytest.raises(ValueError):
        get_checkpoint_callback(str(tmp_path), bad)
