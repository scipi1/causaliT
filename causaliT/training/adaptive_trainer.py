"""
Adaptive Trainer: metric-driven alternating Structure/Reconstruct training.

Motivation
----------
The predecessor (the now-removed ANM staged trainer) ran a *rigid* schedule:
each stage trained for a fixed epoch budget, then a fresh ``pl.Trainer`` was
created, a new model built, and the previous stage's checkpoint reloaded from
disk.  The data module was shared, but the per-stage ``fit()`` / checkpoint
serialize-deserialize cycle was pure overhead, and - more importantly - a fixed
epoch budget is almost never the right place to switch phases.  Empirically,
structure optimisation continues *past* the point where the (frozen)
reconstruction is still faithful, so the residuals used for structural signals
degrade.

This module implements an **adaptive, in-memory** alternative:

- A single ``pl.Trainer.fit()`` call (one model, one optimizer, one data module).
- A :class:`PhaseController` callback that switches between two mutually
  exclusive phases at validation boundaries by toggling ``requires_grad`` on the
  gradient-routing parameter groups:

    * **reconstruct** - train ``_reconstruction_params`` only (structure frozen).
      Re-adapts the predictor to the *current* structure.  Stops on a validation
      reconstruction plateau (rate-of-improvement) or an epoch-budget cap.

    * **structure** - train ``_structural_params`` only (reconstruction frozen).
      Keeps learning structure against a *frozen, currently-good* predictor.  As
      structure drifts, the frozen predictor goes stale and the reconstruction
      monitor rises.  Stops when the drift probe (reconstruction MSE under the
      structure-phase forward, measured on the model handed over by the
      previous phase) exceeds its STRUCTURE-PHASE-ENTRY value by a
      configurable fraction (default 20%) sustained for ``drop_patience``
      validation epochs (``struct_recon_drift``); OR, when ``hsic_drop_pct``
      is set, when the structural objective itself rises that fraction over
      its entry value (``struct_hsic_drift``);
      OR when the structural signal itself (``val_hsic``) stops improving for
      ``hsic_patience`` validation epochs (an early switch that frees budget for
      an earlier reconstruction update instead of wasting epochs on a stalled
      HSIC); OR a safety epoch cap.

The schedule alternates reconstruct <-> structure, starting (by default) with a
reconstruction warmup so structure always begins from a good predictor.  The run
is bounded by a **single resource budget** - the global epoch budget
(``total_epoch_budget`` -> ``pl.Trainer.max_epochs``) - and does as many
reconstruct/structure cycles as fit within it.  ``max_cycles`` is an *optional*
safety guard (default: unbounded), not a budget: it only exists to cap
degenerate fast cycling (phases that exit almost immediately, each incurring a
checkpoint + DAG-diagnostics write).

An optional **final reconstruction-only phase** (``final_reconstruct``) can be
appended AFTER the alternating schedule: the structural parameters stay frozen
at their learned values, the cross-fit data split is disabled (the full
training set is used), and the predictor is refined against the frozen
structure - empirically useful for polishing the reconstruction before the
model is used to estimate the ATE.  Its epochs are ADDED ON TOP of
``total_epoch_budget`` (``pl.Trainer.max_epochs = total_epoch_budget +
final_reconstruct.max_epochs``), so the alternating schedule keeps its full
budget.  The phase exits on a validation reconstruction plateau (same
rate-of-improvement trigger as the reconstruct phase) or its own epoch cap,
then the run stops.


Declarative schedule
--------------------
``adaptive_training.schedule`` lists the stages of the run, in this order
(each at most once)::

    schedule: [warmup, joint, alternate, final_reconstruct]

* ``warmup``: reconstruction only, exits on ``warmup.max_epochs``.
* ``joint``: structure AND reconstruction train in the SAME step.  Both
  gradients are computed against the pre-step regressor, so the structural
  loss sees a frozen copy that is updated after every step.  With
  cross-fitting (``data_split_ratio``) the MSE uses the reconstruct split and
  the HSIC residual a batch from the structure split (side loader), so the
  residual stays out-of-sample.  ``lambda_l0`` defaults to 0 (node selection
  waits for the order).  Not compatible with
  ``training.structural_grad: hsic_unrolled``.  Exits on an HSIC plateau
  (``hsic_patience``), a monitor plateau (``recon_patience``) or
  ``max_epochs``.
* ``alternate``: the reconstruct <-> structure loop below; first phase
  ``alternate_start`` (default: ``structure`` after warmup/joint, else
  ``start_phase``).  Leaves on ``max_cycles`` or the global budget.
* ``final_reconstruct``: see below.

Without ``schedule`` the legacy keys are translated (``start_phase: warmup``
-> ``[warmup, alternate]``; ``final_reconstruct.enabled`` appends the final
stage), so existing configs run unchanged.  Example joint block::

    joint:
      max_epochs: 300
      min_epochs: 20
      hsic_patience: 10        # 0 = off
      hsic_min_delta: 1.0e-3
      recon_patience: 0        # 0 = off
      lambda_hsic: 1.0         # any lambda_* / kappa override
      lambda_l0: 0.0           # default 0 in joint

Every phase applies its own ``lambda_*`` / ``kappa`` keys on top of the
training-level values, so no phase inherits the weights of the previous one.

Structural gradient order per phase: the ``joint`` and ``structure`` blocks
accept ``structural_grad`` (``hsic`` = first order, ``hsic_unrolled`` = DARTS
second order), overriding ``training.structural_grad``.  ``joint`` must stay
``hsic``.  All configured modes are validated on the first phase entry::

    training:   {structural_grad: hsic}
    joint:      {structural_grad: hsic}
    structure:  {structural_grad: hsic_unrolled}   # alternate stage

Gradient flow per phase (``causaliT.training.core.gradient_flow``): the
``joint`` and ``structure`` blocks accept a ``gradient_flow`` block whose
``detach`` map / ``path_combine`` REPLACE the training-level ones (no merge;
``fixed`` is global).  Typical use: weight path off and G_S out in joint,
both paths with the AND combination when G_S starts training::

    training:
      gradient_flow: {detach: {order_scores: [order_loss.weight, exclusion]}}
    joint:
      gradient_flow: {detach: {order_scores: [order_loss.weight, exclusion],
                               struct_gate: all}}
    structure:
      gradient_flow: {detach: {order_scores: [exclusion]}, path_combine: and}

Every configured phase is validated at startup (hard error when a trainable
group receives no gradient).


Requirements
------------
The controller performs a *true* freeze via ``requires_grad_(False)`` on the
pre-classified parameter groups, so it requires ``use_gradient_routing=True``
(``AttentionSelectorForecaster`` exposes ``_structural_params`` /
``_reconstruction_params`` in that mode).

Example ``config['adaptive_training']`` block::

    adaptive_training:
      total_epoch_budget: 800          # THE budget: global cap = pl.Trainer max_epochs
      start_phase: reconstruct         # warm up the predictor first
      max_cycles: null                 # optional safety cap on # cycles
                                       # (null = unbounded: as many as fit the budget)

      starting_checkpoint: null        # optional warm-start (weights only)
      reset_optimizer_state_on_switch: false
      monitor: val_x_mae               # metric driving both triggers
      eval_dag: true                   # capture DAG diagnostics at each switch
      data_split_ratio: null           # cross-fit: fraction of train samples for
                                       # the reconstruct phase (null = off)
      swap_splits: false               # exchange the recon/structure subsets after
                                       # each completed cycle (needs data_split_ratio);
                                       # structure always stays disjoint from the
                                       # previous reconstruct split
      run_final_evaluations: true      # run the standard post-training evaluation
                                       # suite on <save_dir> once the fit ends
                                       # (the functions themselves are selected by
                                       # the top-level ``evaluation.functions``)

      final_reconstruct:               # OPTIONAL final reconstruction-only phase
        enabled: false                 # appended AFTER the alternating schedule
        max_epochs: 100                # (Trainer max_epochs = total_epoch_budget
                                       # + these epochs).  Structure stays frozen,
                                       # cross-fit split OFF (full training set).
        min_epochs: 0                  # floor: suppress plateau exit before N epochs
        plateau_patience: 5            # stop after N val epochs w/o rel. improvement
                                       # (falls back to the reconstruct values)
        plateau_min_delta: 1.0e-4      # relative improvement threshold (ditto)

      # Prior-softmax gain (GainSoftmax modules; see
      # causaliT/core/modules/gain_softmax.py).  The interpolation weight lambda
      # ramps 0 -> gain_lambda_final DURING the alternating schedule, driven by
      # the GLOBAL epoch (phase-agnostic): the gate's role morphs from the
      # multiplicative weight to the softmax support while the trainer keeps
      # alternating reconstruct <-> structure.  No separate final phase.
      gain_lambda_start: null          # global epoch where the turn-on begins
                                       # (null -> 0.5 * total_epoch_budget)
      gain_lambda_ramp: 0              # epochs to ramp 0 -> final (0 = jump)
      gain_lambda_final: 1.0           # ramp target (1.0 = full prior-softmax)

      # Order-factorized selector temperature anneal (phase-agnostic, global
      # epoch; no-op unless order_tau_final / order_noise_final is set).
      # tau interpolates GEOMETRICALLY order_tau -> order_tau_final, the
      # Gumbel noise LINEARLY -> order_noise_final, both over [start, end].
      order_tau_final: null            # anneal target (null = constant tau)
      order_tau_anneal_start: null     # (null -> warmup end / 0;
                                       #  "on_structure" -> first structural
                                       #  phase entry, latched at runtime)
      order_tau_sharp_fraction: 0.8    # on_structure: end = start + f*(budget-start)
      order_tau_anneal_end: null       # (null -> 0.8 * total_epoch_budget)
      order_noise_final: null          # optional noise target, same window

      reconstruct:
        max_epochs: 100                # per-phase safety cap
        min_epochs: 0                  # floor: suppress plateau exit before N epochs
                                       # (applies to every reconstruct phase)
        warmup_min_epochs: 0           # larger floor for the INITIAL warmup phase
                                       # (falls back to min_epochs when unset)
        plateau_patience: 5            # stop after N val epochs w/o rel. improvement
        plateau_min_delta: 1.0e-4      # relative improvement threshold

      structure:
        max_epochs: 200                # per-phase safety cap
        lambda_hsic_cross: 0.1
        lambda_hsic_self: 0.0
        drop_pct: 0.20                 # switch when the drift probe rises 20% over its phase-entry value
        drop_patience: 5
        probe_mode: structure          # drift probe forward: structure (sees order changes) | relaxed
        probe_split: train             # drift probe data: train | val (works without cross-fitting)
        probe_max_batches: null        # cap probe batches (null = whole split)
        hsic_drop_pct: null            # switch when hsic_monitor rises this fraction over its
                                       # value at phase entry (null = disabled)
        hsic_drop_patience: 5          # consecutive epochs (defaults to drop_patience)
        drift_min_epochs: 0            # floor for BOTH damage exits (recon + HSIC drift)
        hsic_monitor: val_hsic         # structural signal watched for a plateau
        hsic_patience: 0               # switch after N val epochs w/o HSIC improvement
                                       # (0 = disabled; no behaviour change)
        hsic_min_delta: 1.0e-4         # relative HSIC improvement threshold
        min_epochs: 0                  # floor: suppress BOTH structure early-exits
                                       # (drop AND HSIC plateau) before N epochs
                                       # (max_epochs still wins)
        # HSIC-progress gates: disarm a regularizer entirely once the run-best
        # HSIC has stalled for <reg>_gate_patience consecutive structure phases
        # (re-armed on improvement).  Both gates share the run-best HSIC
        # progress signal but close independently at their own patience.
        l0_gate_on_hsic: false         # gate the L0 weight lambda_l0
        kappa_gate_on_hsic: false      # gate the NOTEARS weight kappa
"""


import copy
import glob
import json
import logging
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import Callback
from torch.utils.data import DataLoader

from causaliT.training.callbacks import KFoldResultsTracker
from causaliT.training.adaptive_utils.stage_policy import parse_stage_policy
from causaliT.training.core import gradient_flow as gflow

# Plain-container coercion, score-margin helper, cross-fit partitioner and JSON
# serializer shared with the rest of the staged-training utilities.
from causaliT.training.adaptive_utils.staging_utils import (
    _to_plain_container,
    _compute_score_margin,
    _json_default,
    _partition_train_indices,
)

logger = logging.getLogger(__name__)

# Numeric encoding of the active phase so it can be logged as a CSV metric
# alongside the loss curves (strings cannot be logged via ``self.log``).
# reconstruct -> 0, structure -> 1, final_reconstruct -> 2.
_PHASE_CODE = {"reconstruct": 0, "structure": 1, "final_reconstruct": 2,
               "warmup": 3, "joint": 4}

# Declarative schedule: stages in canonical order.  ``alternate`` is the
# reconstruct <-> structure loop; every other stage is a single phase.
_SCHEDULE_STAGES = ("warmup", "joint", "alternate", "final_reconstruct")


def _improved(current: float, best: float, min_delta: float) -> bool:
    """Sign-safe relative improvement test (lower is better).

    ``best`` non-finite (first epoch) always counts as an improvement.
    """
    if not np.isfinite(best):
        return True
    return current <= best - min_delta * abs(best)


def resolve_schedule(ad: Dict[str, Any]) -> List[str]:
    """Resolve ``adaptive_training.schedule`` into a validated stage list.

    Without an explicit ``schedule`` the legacy keys are translated:
    ``start_phase: warmup`` -> ``[warmup, alternate]``, otherwise
    ``[alternate]``; ``final_reconstruct.enabled`` (with max_epochs > 0)
    appends ``final_reconstruct``.  An explicit schedule must be a
    duplicate-free subsequence of ``_SCHEDULE_STAGES``.
    """
    final = _to_plain_container(ad.get("final_reconstruct", {})) or {}
    final_on = bool(final.get("enabled", False))
    final_max = int(final.get("max_epochs", 100))
    sched = ad.get("schedule", None)
    if sched is None:
        start = str(ad.get("start_phase", "reconstruct")).lower()
        out = (["warmup"] if start == "warmup" else []) + ["alternate"]
        if final_on and final_max > 0:
            out.append("final_reconstruct")
        elif final_on:
            logger.warning(
                "[adaptive] final_reconstruct.enabled=true but max_epochs=%d "
                "<= 0 - disabling the final phase.", final_max)
        return out
    out = [str(s).lower() for s in _to_plain_container(sched)]
    unknown = [s for s in out if s not in _SCHEDULE_STAGES]
    if unknown or not out:
        raise ValueError(
            f"adaptive_training.schedule must be a non-empty list of "
            f"{_SCHEDULE_STAGES}, got {out}.")
    if len(set(out)) != len(out) or out != [s for s in _SCHEDULE_STAGES if s in out]:
        raise ValueError(
            f"adaptive_training.schedule must list each stage at most once, in "
            f"the order {_SCHEDULE_STAGES}; got {out}.")
    if "final_reconstruct" in out and final_max <= 0:
        raise ValueError("schedule lists final_reconstruct but its max_epochs <= 0.")
    return out


def _alternate_start(ad: Dict[str, Any], schedule: List[str]) -> str:
    """First phase of the ``alternate`` stage.

    ``alternate_start`` wins; otherwise ``start_phase`` when ``alternate`` is
    the first stage (legacy), else ``structure`` (the predictor was already
    trained by warmup / joint).
    """
    val = ad.get("alternate_start", None)
    if val is None:
        start = str(ad.get("start_phase", "reconstruct")).lower()
        if schedule and schedule[0] == "alternate" and start in ("reconstruct", "structure"):
            val = start
        else:
            val = "structure" if schedule and schedule[0] != "alternate" else "reconstruct"
    val = str(val).lower()
    if val not in ("reconstruct", "structure"):
        raise ValueError(
            f"adaptive_training.alternate_start must be reconstruct|structure, got {val!r}.")
    return val


def _first_phase(stage: str, alternate_start: str) -> str:
    """Concrete phase that opens a schedule stage."""
    return alternate_start if stage == "alternate" else stage


# =============================================================================
# PHASE CONTROLLER CALLBACK
# =============================================================================


class PhaseController(Callback):
    """
    Metric-driven state machine alternating reconstruct <-> structure phases.

    The controller mutates the *in-memory* module at validation boundaries;
    nothing is reloaded from disk.  Freezing is a true ``requires_grad`` freeze
    on the gradient-routing parameter groups, so exactly one group trains per
    phase.

    Cross-fitting (optional):
        When ``dm`` and ``stage_splits`` are supplied, the controller swaps the
        data module's training subset at each phase switch - the reconstruct
        phase trains on the ``reconstruct`` subset and the structure phase on
        the disjoint ``structure`` subset (DML/DARTS-style honesty: residual-HSIC
        is measured out-of-sample w.r.t. the reconstruction fit).  This requires
        the ``pl.Trainer`` to be created with ``reload_dataloaders_every_n_epochs=1``
        so Lightning re-queries ``dm.train_dataloader()`` after each switch.

        With ``swap_splits`` enabled the two subsets are additionally exchanged
        after each completed recon+structure cycle (recon_1(I_1), struct_1(I_2),
        recon_2(I_2), struct_2(I_1), ...).  Within every recon->struct pairing
        the subsets stay disjoint - structure never reuses the split of the
        reconstruction that preceded it - so the honesty property is preserved
        while each sample serves both roles across the run.

    Args:
        config:          Full configuration dict (``adaptive_training`` block read).
        data_dir:        Root data directory (for DAG diagnostics).
        save_dir:        Parent save directory (transition checkpoints go under
                         ``<save_dir>/stage_checkpoints/``).
        cluster:         Suppress console prints when True.
        dm:              Data module to swap training subsets on (cross-fitting).
                         ``None`` disables cross-fitting.
        stage_splits:    Mapping ``{"reconstruct": idx, "structure": idx}`` of the
                         per-phase local training indices.  ``None`` disables
                         cross-fitting.
        val_local_idx:   Shared validation indices (kept constant across phases).
        test_idx:        Test indices (kept constant across phases).
    """

    def __init__(
        self,
        config: dict,
        data_dir: str,
        save_dir: str,
        cluster: bool,
        dm=None,
        stage_splits: Optional[Dict[str, np.ndarray]] = None,
        val_local_idx=None,
        test_idx=None,
    ):
        super().__init__()
        self.config = config
        self.data_dir = data_dir
        self.save_dir = save_dir
        self.cluster = cluster

        # --- Cross-fit data-swap state ---
        self.dm = dm
        self.stage_splits = stage_splits
        self.val_local_idx = val_local_idx
        self.test_idx = test_idx
        self.cross_fitting: bool = dm is not None and bool(stage_splits)

        # Gradient flow: removed keys raise; every phase block parses.
        gflow.reject_legacy_keys(config)
        _gf_base = gflow.resolve_training(config.get("training"))
        _ad = _to_plain_container(config.get("adaptive_training", {})) or {}
        for _ph, _blk in _ad.items():
            if isinstance(_blk, dict) and "gradient_flow" in _blk:
                gflow.resolve_phase(_gf_base, _ph, _blk)

        ad = _to_plain_container(config.get("adaptive_training", {})) or {}
        self.adaptive_cfg: Dict[str, Any] = ad

        self.monitor: str = str(ad.get("monitor", "val_x_mae"))
        self.start_phase: str = str(ad.get("start_phase", "reconstruct")).lower()
        # ``max_cycles`` is NOT a budget - ``total_epoch_budget`` (-> Trainer
        # max_epochs) is the single authoritative resource cap.  ``max_cycles``
        # is an OPTIONAL safety guard against degenerate fast cycling (phases
        # that exit almost immediately, each incurring a checkpoint + DAG
        # diagnostics write).  Default ``None`` => unbounded: the run does as
        # many reconstruct/structure cycles as fit within the epoch budget.
        _mc = ad.get("max_cycles", None)
        self.max_cycles: Optional[int] = None if _mc is None else int(_mc)

        self.reset_opt_on_switch: bool = bool(
            ad.get("reset_optimizer_state_on_switch", False)
        )
        self.eval_dag: bool = bool(ad.get("eval_dag", True))

        # Cross-fit split swapping: exchange the reconstruct/structure training
        # subsets at every completed recon+structure cycle (i.e. at each
        # structure -> reconstruct transition).  Within every recon->struct
        # pairing the two subsets stay disjoint, so residual-HSIC remains
        # out-of-sample w.r.t. the reconstruction fit (DML/DARTS honesty
        # preserved) while each sample serves both roles across the run.
        # Requires cross-fitting; forced off (with a warning) when no split is
        # active.
        self.swap_splits: bool = bool(ad.get("swap_splits", False))
        if self.swap_splits and not self.cross_fitting:
            logger.warning(
                "[adaptive] swap_splits=true but cross-fitting is disabled "
                "(data_split_ratio not in (0, 1)) - ignoring swap_splits."
            )
            self.swap_splits = False

        self.recon_cfg: Dict[str, Any] = _to_plain_container(ad.get("reconstruct", {})) or {}
        self.struct_cfg: Dict[str, Any] = _to_plain_container(ad.get("structure", {})) or {}

        # Dedicated warmup phase (Arm 1): one big reconstruction-only phase
        # under the periodic (cosine) BKD curriculum with BKD-coupled open
        # gates, run ONCE before the alternating schedule.  Exits purely on
        # its epoch budget (the schedule must complete).
        self.warmup_cfg: Dict[str, Any] = _to_plain_container(ad.get("warmup", {})) or {}
        self.warmup_max_epochs: int = int(self.warmup_cfg.get("max_epochs", 100))
        # Optional plateau exit (default off: budget only, so a periodic BKD
        # curriculum still runs to completion).  Suppressed before min_epochs.
        self.warmup_min_epochs: int = int(self.warmup_cfg.get("min_epochs", 0))
        self.warmup_plateau_patience: int = int(
            self.warmup_cfg.get("plateau_patience", 0))
        self.warmup_plateau_min_delta: float = float(
            self.warmup_cfg.get("plateau_min_delta", 1e-4))
        if (ad.get("schedule", None) is None and self.start_phase == "warmup"
                and not bool(self.warmup_cfg.get("enabled", False))):
            raise ValueError(
                "start_phase='warmup' requires "
                "adaptive_training.warmup.enabled=true"
            )

        # Declarative schedule (see resolve_schedule): the ordered stages of
        # the run.  ``start_phase`` becomes the first concrete phase.
        self.schedule: List[str] = resolve_schedule(ad)
        self.alternate_start: str = _alternate_start(ad, self.schedule)
        self.start_phase = _first_phase(self.schedule[0], self.alternate_start)
        self.warmup_enabled: bool = "warmup" in self.schedule

        # Joint phase: structure AND reconstruction train in the same step.
        # The regressor is evaluated before its own update, so the structural
        # gradient sees a frozen (pre-step) copy; with cross-fitting the MSE
        # uses the reconstruct split and the HSIC residual the structure split.
        self.joint_cfg: Dict[str, Any] = _to_plain_container(ad.get("joint", {})) or {}
        self.joint_max_epochs: int = int(self.joint_cfg.get("max_epochs", 200))
        self.joint_min_epochs: int = int(self.joint_cfg.get("min_epochs", 0))
        self.joint_hsic_patience: int = int(self.joint_cfg.get("hsic_patience", 0))
        self.joint_hsic_min_delta: float = float(
            self.joint_cfg.get("hsic_min_delta", 1e-4))
        self.joint_recon_patience: int = int(self.joint_cfg.get("recon_patience", 0))
        self.joint_recon_min_delta: float = float(
            self.joint_cfg.get("recon_min_delta", 1e-4))
        # Forced exit once the annealed order tau drops below this value
        # (None = off): keeps G_S / DARTS from starting on a near-hard order.
        _tg = self.joint_cfg.get("tau_guard", None)
        self.joint_tau_guard: Optional[float] = None if _tg is None else float(_tg)
        self._order_tau_current: Optional[float] = None

        # Reconstruct-phase triggers
        self.recon_max_epochs: int = int(self.recon_cfg.get("max_epochs", 100))
        self.plateau_patience: int = int(self.recon_cfg.get("plateau_patience", 5))
        self.plateau_min_delta: float = float(self.recon_cfg.get("plateau_min_delta", 1e-4))
        # Minimum-epoch floors: suppress the plateau-based early exit until the
        # phase has run at least this many epochs.  ``warmup_min_epochs`` applies
        # only to the INITIAL warmup reconstruct phase (phase_index 0 when the run
        # starts on reconstruct); ``min_epochs`` applies to every later reconstruct
        # phase.  ``warmup_min_epochs`` falls back to ``min_epochs`` when unset.
        self.recon_min_epochs: int = int(self.recon_cfg.get("min_epochs", 0))
        self.recon_warmup_min_epochs: int = int(
            self.recon_cfg.get("warmup_min_epochs", self.recon_min_epochs)
        )


        # Structure-phase triggers
        self.struct_max_epochs: int = int(self.struct_cfg.get("max_epochs", 200))
        self.drop_pct: float = float(self.struct_cfg.get("drop_pct", 0.20))
        self.drop_patience: int = int(self.struct_cfg.get("drop_patience", 5))
        # HSIC-plateau early switch: watch the structural signal (``hsic_monitor``,
        # lower is better) and switch back to reconstruct when it stops improving.
        # ``hsic_patience == 0`` disables it entirely (no behaviour change).
        self.struct_hsic_monitor: str = str(
            self.struct_cfg.get("hsic_monitor", "val_hsic")
        )
        self.struct_hsic_patience: int = int(self.struct_cfg.get("hsic_patience", 0))
        self.struct_hsic_min_delta: float = float(
            self.struct_cfg.get("hsic_min_delta", 1e-4)
        )
        # Reconstruction drift probe of the structure phase:
        #   probe_mode:   forward the probe measures.  "structure" (default) =
        #                 the structure-phase forward (sees order changes);
        #                 "relaxed" = legacy soft-order probe.
        #   probe_split:  "train" (default) or "val" - deterministic loader the
        #                 probe runs on; independent of cross-fitting.
        #   probe_max_batches: cap on probe batches (None = whole split).
        self.struct_probe_mode: str = str(self.struct_cfg.get("probe_mode", "structure"))
        if self.struct_probe_mode not in ("structure", "relaxed"):
            raise ValueError("structure.probe_mode must be 'structure' or 'relaxed', "
                             f"got {self.struct_probe_mode!r}.")
        self.struct_probe_split: str = str(self.struct_cfg.get("probe_split", "train"))
        if self.struct_probe_split not in ("train", "val"):
            raise ValueError("structure.probe_split must be 'train' or 'val', "
                             f"got {self.struct_probe_split!r}.")
        _pmb = self.struct_cfg.get("probe_max_batches", None)
        self.struct_probe_max_batches: Optional[int] = None if _pmb is None else int(_pmb)
        # HSIC-degradation exit: leave when the structural objective rises
        # more than hsic_drop_pct over its value at structure-phase entry for
        # hsic_drop_patience epochs (null = disabled).  Same additive,
        # sign-safe form as the reconstruction drift.
        _hdp = self.struct_cfg.get("hsic_drop_pct", None)
        self.struct_hsic_drop_pct: Optional[float] = None if _hdp is None else float(_hdp)
        self.struct_hsic_drop_patience: int = int(
            self.struct_cfg.get("hsic_drop_patience", self.struct_cfg.get("drop_patience", 5)))
        # Shared floor (legacy) and per-trigger overrides.  ``drift_min_epochs``
        # gates the reconstruction-drift exit, ``hsic_min_epochs`` gates the
        # HSIC-plateau exit; both fall back to ``min_epochs``.  The
        # ``max_epochs`` safety cap always takes precedence over the floors.
        self.struct_min_epochs: int = int(self.struct_cfg.get("min_epochs", 0))
        self.struct_drift_min_epochs: int = int(
            self.struct_cfg.get("drift_min_epochs", self.struct_min_epochs)
        )
        self.struct_hsic_min_epochs: int = int(
            self.struct_cfg.get("hsic_min_epochs", self.struct_min_epochs)
        )

        # Late L0 turn-on: ``lambda_l0`` from the structure block is applied as
        # 0.0 while global_epoch < lambda_l0_start_epoch (default 0 = active
        # from the first structure phase, i.e. unchanged behaviour).  Lets the
        # selector stay over-complete while the order is still rough, then
        # prunes once the graph has co-adapted.
        self.struct_l0_start_epoch: int = int(
            self.struct_cfg.get("lambda_l0_start_epoch", 0)
        )

        # Null-distribution estimation of the structural objective at
        # structure-phase entry (Monte Carlo permutation null, H0: "residuals
        # independent of the sources").  Diagnostic only: the estimated
        # mean/std are logged to CSV; training is unaffected.
        null_cfg: Dict[str, Any] = (
            _to_plain_container(self.struct_cfg.get("null_estimation", {})) or {}
        )
        self.null_est_enabled: bool = bool(null_cfg.get("run_bool", False))
        self.null_est_num_samples: int = int(null_cfg.get("num_samples", 100))
        self.null_est_distribution: str = str(
            null_cfg.get("distribution", "gaussian")
        )
        self.null_est_seed: int = int(null_cfg.get("seed", 20240817))
        # Mask-consistent diagnostic: also log the permutation null through
        # the CURRENT descendant mask (hsic/null_mean_masked).
        self.null_est_mask_consistent: bool = bool(
            null_cfg.get("mask_consistent", False)
        )

        # HSIC-progress gates ("regularizers trim after HSIC ranks"): an armed
        # regularizer is applied only while the structural signal
        # (``hsic_monitor``, lower is better) still improves at RUN level.
        # Once ``<reg>_gate_patience`` consecutive structure phases have failed
        # to beat the run-best HSIC by ``<reg>_gate_min_delta`` (relative), the
        # regularizer's coefficient is applied as 0 on structure-phase entry,
        # so it can never act as the SOLE structure force (e.g. uniform gate
        # deflation once HSIC is exhausted, or NOTEARS driving structure into
        # the ill region).  A later improvement re-arms it.  Both gates share
        # the same run-best HSIC progress signal and stall counter, but close
        # independently at their own patience.  ``<reg>_gate_on_hsic: false``
        # (default) is a no-op (backward-compatible).
        self.l0_gate_on_hsic: bool = bool(self.struct_cfg.get("l0_gate_on_hsic", False))
        self.l0_gate_patience: int = int(self.struct_cfg.get("l0_gate_patience", 1))
        self.l0_gate_min_delta: float = float(
            self.struct_cfg.get("l0_gate_min_delta", self.struct_hsic_min_delta)
        )
        # NOTEARS gate: same mechanism applied to the acyclicity weight kappa.
        self.kappa_gate_on_hsic: bool = bool(
            self.struct_cfg.get("kappa_gate_on_hsic", False)
        )
        self.kappa_gate_patience: int = int(
            self.struct_cfg.get("kappa_gate_patience", 1)
        )
        self.kappa_gate_min_delta: float = float(
            self.struct_cfg.get("kappa_gate_min_delta", self.struct_hsic_min_delta)
        )

        # Final reconstruction-only phase (optional, APPENDED after the
        # alternating schedule): structure stays frozen, cross-fit split OFF
        # (full training set).  Refines the predictor against the frozen,
        # learned structure before the model is used for ATE estimation.
        self.final_cfg: Dict[str, Any] = _to_plain_container(
            ad.get("final_reconstruct", {})
        ) or {}
        self.final_enabled: bool = "final_reconstruct" in self.schedule
        self.final_max_epochs: int = int(self.final_cfg.get("max_epochs", 100))
        self.final_min_epochs: int = int(self.final_cfg.get("min_epochs", 0))
        # Plateau triggers fall back to the reconstruct-phase values so the
        # final phase behaves like a regular reconstruct phase unless
        # explicitly overridden.
        self.final_plateau_patience: int = int(
            self.final_cfg.get("plateau_patience", self.plateau_patience)
        )
        self.final_plateau_min_delta: float = float(
            self.final_cfg.get("plateau_min_delta", self.plateau_min_delta)
        )
        # Prior-softmax gain schedule (GainSoftmax modules; see
        # causaliT/core/modules/gain_softmax.py).  The interpolation weight
        # lambda ramps 0 -> gain_lambda_final DURING the alternating schedule,
        # driven by the GLOBAL epoch (phase-agnostic).  No-op when the model
        # owns no gain module (``set_gain_lambda`` returns 0).
        #   gain_lambda_start:  global epoch where the turn-on begins
        #                       (None -> 0.5 * total_epoch_budget)
        #   gain_lambda_ramp:   epochs to ramp 0 -> final (0 = jump)
        #   gain_lambda_final:  ramp target (1.0 = full prior-softmax)
        _gain_start = ad.get("gain_lambda_start", None)
        _total_budget = ad.get("total_epoch_budget", None)
        if _gain_start is None and _total_budget is not None:
            _gain_start = int(0.5 * int(_total_budget))
        self.gain_lambda_start: Optional[int] = (
            None if _gain_start is None else int(_gain_start)
        )
        self.gain_lambda_ramp: int = int(ad.get("gain_lambda_ramp", 0))
        self.gain_lambda_final: float = float(ad.get("gain_lambda_final", 1.0))

        # Order-factorized selector temperature anneal (phase-agnostic, driven
        # by the GLOBAL epoch; mirrors the gain-lambda ramp).  Off when
        # ``order_tau_final`` is unset.  tau is interpolated GEOMETRICALLY
        # (temperature convention) from the model's initial order_tau to
        # ``order_tau_final`` over [start, end]; the Gumbel noise scale is
        # interpolated LINEARLY to ``order_noise_final`` over the same window.
        #   order_tau_final:        anneal target (None -> constant tau)
        #   order_tau_anneal_start: global epoch where the anneal begins
        #                           (None -> warmup end / 0)
        #   order_tau_anneal_end:   global epoch where the target is reached
        #                           (None -> 0.8 * total_epoch_budget)
        #   order_noise_final:      optional noise target over the same window
        _tau_final = ad.get("order_tau_final", None)
        self.order_tau_final: Optional[float] = (
            None if _tau_final is None else float(_tau_final)
        )
        _tau_start = ad.get("order_tau_anneal_start", None)
        # "on_structure": the anneal starts at the FIRST structural phase
        # entry (adaptive, latched at runtime); tau is held at its initial
        # value before.  The end is then start + order_tau_sharp_fraction *
        # (total_epoch_budget - start), unless order_tau_anneal_end is set.
        self.order_tau_on_structure: bool = (_tau_start == "on_structure")
        self.order_tau_sharp_fraction: float = float(
            ad.get("order_tau_sharp_fraction", 0.8))
        self._order_tau_budget: Optional[int] = (
            None if _total_budget is None else int(_total_budget))
        self._order_tau_latched: bool = False
        if self.order_tau_on_structure:
            if _total_budget is None and ad.get("order_tau_anneal_end") is None:
                raise ValueError(
                    "order_tau_anneal_start='on_structure' requires "
                    "total_epoch_budget or order_tau_anneal_end.")
            if not (0.0 < self.order_tau_sharp_fraction <= 1.0):
                raise ValueError(
                    "order_tau_sharp_fraction must be in (0, 1], got "
                    f"{self.order_tau_sharp_fraction}.")
            # Placeholder start far ahead: tau stays at its initial value
            # until the latch in _apply_phase.
            _tau_start = 10 ** 9
        if _tau_start is None:
            # Warmup end; ``warmup.enabled`` alone (legacy) also anchors it.
            _warm = self.warmup_enabled or bool(self.warmup_cfg.get("enabled", False))
            _tau_start = self.warmup_max_epochs if _warm else 0
        self.order_tau_anneal_start: int = int(_tau_start)
        _tau_end = ad.get("order_tau_anneal_end", None)
        if self.order_tau_on_structure:
            self._order_tau_end_cfg = _tau_end   # None -> computed at latch
            if _tau_end is None:
                _tau_end = 10 ** 9 + 1           # placeholder until latch
        elif _tau_end is None and _total_budget is not None:
            _tau_end = int(0.8 * int(_total_budget))
        self.order_tau_anneal_end: Optional[int] = (
            None if _tau_end is None else int(_tau_end)
        )
        _noise_final = ad.get("order_noise_final", None)
        self.order_noise_final: Optional[float] = (
            None if _noise_final is None else float(_noise_final)
        )
        # Cyclic tau schedules (pre-defined, no ground-truth trigger):
        #   order_tau_schedule:  "geometric" (default, monotone), "cosine"
        #                        (smooth log-space oscillation, C troughs,
        #                        ends at tau_final) or "restart" (SGDR: cosine
        #                        decay per cycle, then jump back to the peak)
        #   order_tau_cycles:    number of cycles C in [start, end]
        #   order_tau_peak_decay: peak shrink factor per cycle, in (0, 1]
        #                        (1.0 -> every peak at tau_init)
        #   order_noise_follows_cycle: noise reheats with tau (True) or stays
        #                        linear (False)
        self.order_tau_schedule: str = str(ad.get("order_tau_schedule", "geometric"))
        if self.order_tau_schedule not in ("geometric", "cosine", "restart"):
            raise ValueError(
                "order_tau_schedule must be one of ('geometric', 'cosine', "
                f"'restart'), got {self.order_tau_schedule!r}.")
        self.order_tau_cycles: int = int(ad.get("order_tau_cycles", 1))
        if self.order_tau_cycles < 1:
            raise ValueError(
                f"order_tau_cycles must be >= 1, got {self.order_tau_cycles}.")
        self.order_tau_peak_decay: float = float(ad.get("order_tau_peak_decay", 1.0))
        if not (0.0 < self.order_tau_peak_decay <= 1.0):
            raise ValueError(
                "order_tau_peak_decay must be in (0, 1], got "
                f"{self.order_tau_peak_decay}.")
        self.order_noise_follows_cycle: bool = bool(
            ad.get("order_noise_follows_cycle", True))
        if self.order_tau_schedule != "geometric" and (
                self.order_tau_final is None or self.order_tau_anneal_end is None):
            raise ValueError(
                f"order_tau_schedule={self.order_tau_schedule!r} requires "
                "order_tau_final and order_tau_anneal_end (or a total budget).")
        self._order_tau_init: Optional[float] = None   # latched at first update
        # G_S temperature anneal (gated G_S only; global epoch, geometric):
        #   struct_gate_tau_init / _final, struct_gate_tau_anneal_start / _end.
        # Off when struct_gate_tau_init is unset (gate untempered, tau=1).
        # struct_gate_logit_reset: value written into every G_S logit once,
        # at the start of a fresh (non-resumed) run, after the warm start.
        _gt0 = ad.get("struct_gate_tau_init", None)
        self.struct_gate_tau_init: Optional[float] = None if _gt0 is None else float(_gt0)
        self.struct_gate_tau_final: float = float(
            ad.get("struct_gate_tau_final", self.struct_gate_tau_init or 1.0))
        self.struct_gate_tau_anneal_start: int = int(ad.get("struct_gate_tau_anneal_start", 0))
        self.struct_gate_tau_anneal_end: int = int(ad.get(
            "struct_gate_tau_anneal_end", self.struct_gate_tau_anneal_start))
        if self.struct_gate_tau_init is not None and not (
                self.struct_gate_tau_init > 0.0 and self.struct_gate_tau_final > 0.0):
            raise ValueError("struct_gate_tau_init / _final must be > 0.")
        if self.struct_gate_tau_anneal_end < self.struct_gate_tau_anneal_start:
            raise ValueError("struct_gate_tau_anneal_end must be >= _start.")
        _reset = ad.get("struct_gate_logit_reset", None)
        self.struct_gate_logit_reset: Optional[float] = (
            None if _reset is None else float(_reset))
        # G_S offset anneal (gated G_S only; global epoch, linear):
        #   pi_S = sigmoid((logit - l0_offset - offset) / tau_S).
        # Held at _init before the start, linear to _final over
        # _anneal_epochs, then constant.  _anneal_start: int epoch or
        # "on_alternate" (latched at the first structure-phase entry).
        # Off when struct_gate_offset_init is unset.
        _go0 = ad.get("struct_gate_offset_init", None)
        self.struct_gate_offset_init: Optional[float] = None if _go0 is None else float(_go0)
        self.struct_gate_offset_final: float = float(
            ad.get("struct_gate_offset_final", self.struct_gate_offset_init or 0.0))
        self.struct_gate_offset_anneal_epochs: int = int(
            ad.get("struct_gate_offset_anneal_epochs", 0))
        if self.struct_gate_offset_anneal_epochs < 0:
            raise ValueError("struct_gate_offset_anneal_epochs must be >= 0.")
        _gos = ad.get("struct_gate_offset_anneal_start", 0)
        self.struct_gate_offset_on_alternate: bool = (_gos == "on_alternate")
        if not self.struct_gate_offset_on_alternate and not isinstance(_gos, int):
            raise ValueError("struct_gate_offset_anneal_start must be an int or "
                             f"'on_alternate', got {_gos!r}.")
        # Latched start epoch (None until latched for on_alternate).
        self._struct_gate_offset_start: Optional[int] = (
            None if self.struct_gate_offset_on_alternate else int(_gos))
        # Guided recon order: global epoch of the first guided phase entry
        # (start of the p_random anneal); None until latched.
        self._p_random_start: Optional[int] = None
        self._order_noise_init: Optional[float] = None
        if self.final_enabled and self.final_max_epochs <= 0:
            logger.warning(
                "[adaptive] final_reconstruct.enabled=true but max_epochs=%d "
                "<= 0 - disabling the final phase.",
                self.final_max_epochs,
            )
            self.final_enabled = False


        # Model object (for per-arch lambda translation)
        self.model_obj: str = config.get("model", {}).get("model_object", "")

        # Output dir for transition checkpoints
        self.out_dir = Path(save_dir) / "stage_checkpoints"
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # --- Runtime state ---
        self.current_phase: str = self.start_phase
        self._phase_start_epoch: int = 0
        self._phase_best: float = float("inf")
        # Structure-phase drift probe: monitor value at structure-phase entry
        # (the recon quality the regressor had when structure learning began).
        self._phase_entry_monitor: Optional[float] = None
        self._plateau_counter: int = 0   # consecutive no-improve epochs (recon)
        self._drop_counter: int = 0      # consecutive over-threshold epochs (struct)
        # HSIC-degradation exit: entry value and consecutive over-threshold count.
        self._hsic_entry: Optional[float] = None
        self._hsic_drop_counter: int = 0
        self._hsic_best: float = float("inf")   # best (lowest) HSIC this struct phase
        self._hsic_plateau_counter: int = 0     # consecutive no-improve epochs (HSIC)
        self._cycle_count: int = 0       # completed structure phases
        self._phase_index: int = 0       # 0-based phase counter across the run
        self._struct_phase_count: int = 0  # STARTED structure phases (1 = first)
        # HSIC-progress gate run state (used only when a ``*_gate_on_hsic``).
        self._l0_base: Optional[float] = None  # configured lambda_l0 (lazy)
        self._l0_active: bool = True
        self._kappa_base: Optional[float] = None  # configured kappa (lazy)
        self._kappa_active: bool = True
        self._hsic_run_best: float = float("inf")
        self._hsic_stall_cycles: int = 0
        self._hsic_phase_best_gate: float = float("inf")
        # Split key the ACTIVE phase is actually training on (may differ from
        # the phase name when ``swap_splits`` swaps the subsets each cycle).
        # ``None`` until the first cross-fit swap / when cross-fitting is off.
        self._active_split_key: Optional[str] = None

        # Per-phase batch-key dropout (BKD warmup curriculum).  Managed only
        # when at least one phase block sets ``batch_key_dropout``: the
        # reconstruct phases then run with (heavy, annealing) BKD while the
        # structure phases run with BKD disabled - the value paths specialize
        # on sparse key subsets during warmup instead of absorbing the signal
        # into a dense readout.  When unmanaged, BKD keeps whatever schedule
        # the model was built with (backward compatible).
        # A phase block may also set ``batch_key_dropout_min_keys`` (with
        # optional ``batch_key_dropout_deterministic``) INSTEAD of
        # ``batch_key_dropout``: that activates BKD at p=1 with the given
        # key budget, i.e. "learn from exactly min_keys keys per batch"
        # (in deterministic mode the kept count is exactly min_keys; in
        # Bernoulli mode p=1 plus the top-up safeguard gives the same).
        self._bkd_managed: bool = any(
            ("batch_key_dropout" in cfg) or ("batch_key_dropout_min_keys" in cfg)
            for cfg in (self.recon_cfg, self.struct_cfg, self.final_cfg,
                        self.warmup_cfg, self.joint_cfg)
        )

        # BKD ladder (constant within a cycle, discrete decrease per cycle).
        # When set, rung k = ladder[min(cycle, len-1)] is applied IDENTICALLY
        # to the reconstruct AND structure phases of cycle k (warmup = rung 0),
        # overriding any static per-phase batch_key_dropout.  Rationale: the
        # frozen-regressor structure phase must test independence under the
        # SAME key-availability regime the regressor was just trained on.
        lad = ad.get("bkd_ladder", None)
        self._bkd_ladder: Optional[list] = (
            [float(v) for v in lad] if lad is not None else None
        )
        if self._bkd_ladder is not None:
            if not self._bkd_ladder or any(p < 0.0 or p > 1.0 for p in self._bkd_ladder):
                raise ValueError(
                    f"adaptive_training.bkd_ladder must be a non-empty list of "
                    f"probabilities in [0, 1], got {self._bkd_ladder}"
                )
            self._bkd_managed = True

        # Count-based BKD ladder (min-keys budget per cycle).  Mutually
        # exclusive with the p-based ``bkd_ladder``: rung k sets
        # ``batch_key_dropout_min_keys`` for cycle k (and activates BKD at
        # p=1 when no p key is set - see _apply_bkd_cfg), so the curriculum
        # reads "exactly k keys per batch in cycle k".  Combine with
        # ``batch_key_dropout_deterministic: true`` in a phase block (or the
        # model kwargs) for exact counts without Binomial noise.
        klad = ad.get("bkd_min_keys_ladder", None)
        self._bkd_min_keys_ladder: Optional[list] = (
            [int(v) for v in klad] if klad is not None else None
        )
        if self._bkd_min_keys_ladder is not None:
            if self._bkd_ladder is not None:
                raise ValueError(
                    "adaptive_training: bkd_ladder and bkd_min_keys_ladder "
                    "are mutually exclusive - choose one curriculum axis."
                )
            if not self._bkd_min_keys_ladder or any(
                k < 0 for k in self._bkd_min_keys_ladder
            ):
                raise ValueError(
                    f"adaptive_training.bkd_min_keys_ladder must be a non-empty "
                    f"list of non-negative integers, got {self._bkd_min_keys_ladder}"
                )
            self._bkd_managed = True

        # Phases the BKD ladders apply to (default: all, legacy behaviour).
        # Phases not listed fall back to their own phase-block BKD keys, so
        # e.g. [warmup, reconstruct, final_reconstruct] keeps structure free.
        _all_phases = ["warmup", "reconstruct", "final_reconstruct", "structure",
                       "joint"]
        lph = ad.get("bkd_ladder_phases", None)
        self._bkd_ladder_phases = set(_all_phases if lph is None else [str(v) for v in lph])
        if not self._bkd_ladder_phases <= set(_all_phases):
            raise ValueError(
                f"adaptive_training.bkd_ladder_phases must be a subset of "
                f"{_all_phases}, got {sorted(self._bkd_ladder_phases)}.")

        # Stage policy of the order-factorized selector (see
        # causaliT/training/stage_policy.py): recon.{gate_opt, gate_sampling,
        # order_sampling, oriented}, structure.{gate_opt, gate_sampling,
        # order_sampling}; recon sampling keys overridable per recon phase.
        self._stage_policy = parse_stage_policy(ad)
        # BKD drops keys of the REGRESSOR only: the structural forward
        # realises its own key subset (the edge).  BKD keys are rejected in
        # the structure block and in the structure-phase ladder.
        for _k in ("batch_key_dropout", "batch_key_dropout_min_keys"):
            if _k in self.struct_cfg:
                raise ValueError(
                    f"adaptive_training.structure.{_k}: BKD applies to "
                    "reconstruction forwards only; remove it from the structure block.")
        if (self._bkd_ladder is not None or self._bkd_min_keys_ladder is not None) \
                and "structure" in self._bkd_ladder_phases:
            self._bkd_ladder_phases.discard("structure")
            logger.info("[adaptive] BKD ladder: 'structure' dropped from "
                        "bkd_ladder_phases (BKD is reconstruction-only).")
        for _old in ("reconstruct_gate", "dense_gate_mode"):
            if _old in ad:
                raise ValueError(
                    f"adaptive_training.{_old} is not a key: use recon.gate_sampling.")

        # Per-phase direction-gate bias (GatedSelfAttention direction gate).
        # Managed only when at least one phase block sets ``dir_bias``:
        # reconstruct phases then run with a positive bias (both directions
        # open, E[d] = sigmoid(dir_bias) at the symmetric centroid init) so
        # the X->X path is calibrated near full per-edge magnitude during the
        # BKD warmup; structure phases should omit it (-> 0.0, the legacy
        # coupled gate) so direction discrimination is live while theta_S
        # trains.  Unmanaged runs keep the model default (0.0).
        self._dir_bias_managed: bool = any(
            "dir_bias" in cfg
            for cfg in (self.recon_cfg, self.struct_cfg, self.final_cfg,
                        self.warmup_cfg, self.joint_cfg)
        )

        # Deterministic existence-gate offset drift (GatedSelfAttention).
        # Managed only when the STRUCTURE block sets ``edge_offset_step``:
        # at every structure-phase entry the offset grows by that step
        # (capped at ``edge_offset_max``), starting from the module's init
        # value.  Reconstruct phases leave it untouched: the predictor
        # re-fits under the current budget.
        self._edge_offset_managed: bool = "edge_offset_step" in self.struct_cfg
        if self._edge_offset_managed and "edge_offset_max" not in self.struct_cfg:
            raise ValueError(
                "adaptive_training.structure.edge_offset_max is required when "
                "edge_offset_step is set (the drift must be capped so closed "
                "gates stay within gradient reach)."
            )



        # Schedule runtime state: index of the active stage in ``schedule``,
        # whether the run already recorded its terminal transition, and the
        # training-level loss weights (snapshotted at the first phase entry so
        # every phase can apply its block ON TOP of them).
        self._stage_idx: int = 0
        self._stopped: bool = False
        self._base_lambdas: Optional[Dict[str, float]] = None
        # STARTED structure-training phases (structure + joint); 1 = first.
        self._struct_entry_count: int = 0
        # Split key the joint side loader serves (None outside joint).
        self._joint_struct_key: Optional[str] = None
        # Joint-phase plateau trackers (HSIC and reconstruction monitor).
        self._joint_recon_best: float = float("inf")
        self._joint_recon_counter: int = 0

        # Records
        self.transitions: List[Dict[str, Any]] = []
        self.phase_rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Phase application
    # ------------------------------------------------------------------
    def _apply_bkd_cfg(self, pl_module: pl.LightningModule, phase: str) -> None:
        """Apply the per-phase batch-key-dropout curriculum (no-op when the
        run does not manage BKD - i.e. no phase block sets
        ``batch_key_dropout``).

        Semantics:
          * warmup / reconstruct / joint / final_reconstruct: if the (merged)
            phase block sets ``batch_key_dropout``, configure the schedule
            (``*_final`` / ``*_annealing_batches`` optional) and ACTIVATE BKD;
            otherwise deactivate it.  In joint it acts on the reconstruction
            forward only (the order-factorized block never applies BKD in
            structural forwards).
          * structure: always off (rejected in the structure block).

        The annealing step counter is never reset, so p follows the GLOBAL
        training progress even though dropout is applied only in the active
        phases.  Handles both BKD implementations:
        :class:`~causaliT.core.modules.extra_layers.BatchConsistentKeyDropout`
        sub-modules and the inline variant in the gated attention classes.
        """
        if not self._bkd_managed:
            return

        cfg = self._phase_cfg(phase, warmup_inherits=False)
        on_ladder = phase in self._bkd_ladder_phases
        if self._bkd_ladder is not None and on_ladder:
            # Constant p for the whole cycle (recon + structure alike);
            # _cycle_count counts COMPLETED structure phases, so both phases
            # of cycle k see rung k.
            p_rung = self._bkd_ladder[min(self._cycle_count,
                                          len(self._bkd_ladder) - 1)]
            cfg = {**cfg,
                   "batch_key_dropout": p_rung,
                   "batch_key_dropout_final": p_rung,
                   "batch_key_dropout_annealing_batches": None}
        if self._bkd_min_keys_ladder is not None and on_ladder:
            # Constant key budget for the whole cycle (same rung semantics as
            # the p ladder); overrides any static per-phase min_keys.  The
            # p=1 default below activates BKD when no p key is set.
            k_rung = self._bkd_min_keys_ladder[min(
                self._cycle_count, len(self._bkd_min_keys_ladder) - 1)]
            cfg = {**cfg, "batch_key_dropout_min_keys": k_rung}
        # Count-based curriculum: a phase that sets ONLY
        # ``batch_key_dropout_min_keys`` activates BKD at p=1 so exactly
        # ``min_keys`` keys survive (deterministic mode) or are topped up
        # to (Bernoulli mode).  Combine with batch_key_dropout_deterministic
        # in the same phase block for the exact-count variant.
        # An explicit ``batch_key_dropout: null`` means BKD off (same as absent).
        if cfg.get("batch_key_dropout", None) is None and "batch_key_dropout_min_keys" in cfg:
            cfg = {**cfg, "batch_key_dropout": 1.0}
        active = phase != "structure" and cfg.get("batch_key_dropout", None) is not None

        # Optional per-phase sampling overrides (min-keys floor / mode).
        samp_kw = {}
        if "batch_key_dropout_min_keys" in cfg:
            samp_kw["min_keys"] = int(cfg["batch_key_dropout_min_keys"])
        if "batch_key_dropout_deterministic" in cfg:
            samp_kw["deterministic"] = bool(cfg["batch_key_dropout_deterministic"])

        from causaliT.core.modules.extra_layers import BatchConsistentKeyDropout

        n_mod = 0
        for mod in pl_module.modules():
            if isinstance(mod, BatchConsistentKeyDropout):
                if active:
                    mod.set_schedule(
                        p_init=float(cfg["batch_key_dropout"]),
                        p_final=cfg.get("batch_key_dropout_final", None),
                        annealing_batches=cfg.get(
                            "batch_key_dropout_annealing_batches", None
                        ),
                    )
                mod.set_phase_active(active)
                if samp_kw:
                    mod.set_sampling(**samp_kw)
                n_mod += 1
            elif hasattr(mod, "set_bkd_phase_active"):
                # Inline variant (GatedCrossAttention / GatedSelfAttention).
                if active:
                    shape_kw = {}
                    if "bkd_schedule" in cfg:
                        shape_kw["schedule"] = str(cfg["bkd_schedule"])
                    if "bkd_p_base" in cfg:
                        shape_kw["p_base"] = float(cfg["bkd_p_base"])
                    if "bkd_amplitude" in cfg:
                        shape_kw["amp"] = float(cfg["bkd_amplitude"])
                    if "bkd_cycles" in cfg:
                        shape_kw["cycles"] = float(cfg["bkd_cycles"])
                    mod.set_bkd_schedule(
                        p0=float(cfg["batch_key_dropout"]),
                        p1=cfg.get("batch_key_dropout_final", None),
                        annealing_batches=cfg.get(
                            "batch_key_dropout_annealing_batches", None
                        ),
                        **shape_kw,
                    )
                mod.set_bkd_phase_active(active)
                if samp_kw:
                    mod.set_bkd_sampling(**samp_kw)
                n_mod += 1

        if active and n_mod == 0:
            logger.warning(
                "[adaptive] batch_key_dropout set in the '%s' phase config but "
                "the model owns no BKD module - set model kwargs "
                "batch_key_dropout to a non-null value so the modules exist.",
                phase,
            )
        if n_mod > 0:
            pl_module.log(
                "bkd_phase_active", float(active), on_step=False, on_epoch=True
            )

    def _apply_open_gate_cfg(self, pl_module: pl.LightningModule, phase: str) -> None:
        """Toggle the BKD-coupled open-gate override (warmup phase only).

        Active exactly when the phase is ``warmup`` and the warmup block sets
        ``open_gate_bkd_coupled: true``.  The constant c_end is auto-measured
        by the gated module on its first forward (the frozen learned-gate
        init value), so the warmup -> structure switch is continuous.
        """
        active = phase == "warmup" and bool(
            self.warmup_cfg.get("open_gate_bkd_coupled", False)
        )
        n_mod = 0
        for mod in pl_module.modules():
            if hasattr(mod, "set_open_gate_mode"):
                mod.set_open_gate_mode(active)
                n_mod += 1
        if active and n_mod == 0:
            logger.warning(
                "[adaptive] warmup.open_gate_bkd_coupled set but no gated "
                "attention module (GatedSelfAttention) found."
            )
        if n_mod:
            pl_module.log(
                "open_gate_active", float(active), on_step=False, on_epoch=True
            )

    def _phase_cfg(self, phase: str, warmup_inherits: bool = True) -> dict:
        """Effective config block of ``phase`` (single resolver).

        Inheritance:
          * final_reconstruct: reconstruct block + final block (always);
          * warmup: reconstruct block + warmup block when ``warmup_inherits``
            (descendant / bandwidth / dir_bias knobs), the warmup block
            alone otherwise (BKD and dense-gate curricula, which are designed
            per warmup);
          * structure / joint / reconstruct: their own block.
        """
        if phase == "warmup":
            return ({**self.recon_cfg, **self.warmup_cfg} if warmup_inherits
                    else self.warmup_cfg)
        return {"reconstruct": self.recon_cfg, "structure": self.struct_cfg,
                "joint": self.joint_cfg,
                "final_reconstruct": {**self.recon_cfg, **self.final_cfg}}.get(phase, {})

    def _apply_recon_forward_cfg(self, pl_module: pl.LightningModule, phase: str) -> None:
        """Order-factorized selector stage policy for ``phase`` (no-op otherwise).

        structure / joint: ``structure.order_sampling`` (G_S is sampled
        inside the edge per ``structure.combine``); G_R keeps the recon
        ``gate_sampling`` (same regressor in both stages).
        warmup / reconstruct / final_reconstruct: the phase's effective
        ``recon.{gate,order}_sampling`` (``oriented`` also sets the recon
        Gumbel scale and the per-step orientation draw).
        """
        model = getattr(pl_module, "model", None)
        if model is None or not callable(getattr(model, "set_stage_policy", None)):
            return
        pol = self._stage_policy
        # Reconstruction sampling of the phase.  structure has no recon
        # block of its own: its reconstruction forward is not used for
        # prediction (see prediction_policy below), so it inherits the
        # reconstruct phase instead of the order-free global recon default.
        # Only the ORDER sampling is inherited: G_R gate sampling and the
        # p_random schedule keep their previous (global recon) source.
        sp = pol["phases"].get(phase, pol["recon"])
        if phase == "structure":
            recon_policy = pol["phases"]["reconstruct"]["order_sampling"]
        else:
            recon_policy = sp["order_sampling"]
        model.reconstruction_order_sampling = recon_policy
        # Prediction forward of the phase: every reconstruction metric is
        # f(Y_hat, Y) with Y_hat from this forward.  structure predicts with
        # the structural edge it trains; every other phase (joint included)
        # with its reconstruction forward.
        model.prediction_policy = "structure" if phase == "structure" else "recon"
        oa = model.order_attention()
        epoch = int(getattr(pl_module, "current_epoch", 0) or 0)
        start = getattr(self, "_p_random_start", None)
        if sp["order_options"]["mode"] == "guided" and start is None:
            # Latch the p_random anneal at the first guided phase entry.
            start = self._p_random_start = epoch
        oa.recon_p_random = PhaseController._p_random_at(sp["order_options"], epoch, start)
        if phase in ("structure", "joint"):
            gates = sp["gate_sampling"]
            osamp = pol["structure"]["order_sampling"]
            ok = model.set_stage_policy("structure", gate_sampling=gates,
                                        order_sampling=osamp)
            oriented = phase == "joint" and recon_policy == "oriented"
            if callable(getattr(model, "set_recon_noise_scale", None)):
                model.set_recon_noise_scale(sp["oriented"]["noise_scale"] if oriented else None)
            if callable(getattr(pl_module, "set_recon_order_sampling", None)):
                pl_module.set_recon_order_sampling(oriented, sp["oriented"]["p_anticausal"])
        else:
            sp = pol["phases"].get(phase, pol["phases"]["reconstruct"])
            gates, osamp = sp["gate_sampling"], sp["order_sampling"]
            oriented = osamp == "oriented"
            ok = model.set_stage_policy("recon", gate_sampling=gates,
                                        order_sampling=osamp)
            if callable(getattr(model, "set_recon_noise_scale", None)):
                model.set_recon_noise_scale(
                    sp["oriented"]["noise_scale"] if oriented else None)
            if callable(getattr(pl_module, "set_recon_order_sampling", None)):
                pl_module.set_recon_order_sampling(
                    oriented, sp["oriented"]["p_anticausal"])
        if ok:
            pl_module.log("policy/gate_sampling_hard", float(gates == "hard"),
                          on_step=False, on_epoch=True)
            pl_module.log("policy/order_sampling_" + osamp, 1.0,
                          on_step=False, on_epoch=True)

    def _dense_gate_expected(self, phase: str) -> Tuple[bool, bool]:
        """Expected ``(train_dense, eval_dense)`` gate flags for a phase.

        Structure-training phases (structure, joint) default the EVAL probe to
        True independently of the train flag; all other phases default it to
        False.  A phase block may override either explicitly with
        ``dense_adjacency_edge_dropout`` / ``dense_gate_eval``.
        """
        cfg = self._phase_cfg(phase, warmup_inherits=False)
        eval_default = phase in ("structure", "joint")
        active = bool(cfg.get("dense_adjacency_edge_dropout", False))
        eval_mode = bool(cfg.get("dense_gate_eval", eval_default))
        return active, eval_mode

    def _apply_dense_gate_cfg(self, pl_module: pl.LightningModule, phase: str) -> None:
        """Apply the per-phase dense-gate flags from ``_dense_gate_expected``.

        Train override and eval probe are independent: a structure phase may
        train on the relaxed gate while validating under the binary sample.
        """
        active, eval_mode = self._dense_gate_expected(phase)

        n_mod = 0
        for mod in pl_module.modules():
            if hasattr(mod, "set_dense_gate_mode"):
                mod.set_dense_gate_mode(active, eval_mode=eval_mode)
                n_mod += 1
        if active and n_mod == 0:
            logger.warning(
                "[adaptive] dense_adjacency_edge_dropout set in the '%s' "
                "phase config but no gated attention module "
                "(GatedCrossAttention/GatedSelfAttention) found.",
                phase,
            )
        if n_mod:
            pl_module.log(
                "dense_gate_active", float(active), on_step=False, on_epoch=True
            )

    def _log_bkd_p(self, pl_module: pl.LightningModule) -> None:
        """Log the current (annealed) BKD drop probability, run-level mean."""
        if not self._bkd_managed:
            return
        from causaliT.core.modules.extra_layers import BatchConsistentKeyDropout

        ps = [
            float(m.p)
            for m in pl_module.modules()
            if isinstance(m, BatchConsistentKeyDropout)
        ]
        ps += [
            float(p)
            for m in pl_module.modules()
            if hasattr(m, "_current_bkd_p")
            for p in [m._current_bkd_p()]
            if p is not None
        ]
        if ps:
            pl_module.log(
                "bkd_p", float(np.mean(ps)), on_step=False, on_epoch=True
            )
        # Explicit min-keys ladder column: run-level mean of the current
        # key budget over all BKD modules (submodule ``min_keys`` / inline
        # gated ``_bkd_min_keys``).  This is THE column to watch for the
        # count-based ladder (bkd_min_keys_ladder): it steps one rung per
        # completed structure phase.
        mks = [
            float(m.min_keys)
            for m in pl_module.modules()
            if isinstance(m, BatchConsistentKeyDropout)
        ]
        mks += [
            float(m._bkd_min_keys)
            for m in pl_module.modules()
            if hasattr(m, "_bkd_min_keys")
        ]
        if mks:
            pl_module.log(
                "bkd_min_keys", float(np.mean(mks)), on_step=False, on_epoch=True
            )

    def _apply_dir_bias_cfg(self, pl_module: pl.LightningModule, phase: str) -> None:
        """Apply the per-phase direction-gate bias (no-op when the run does
        not manage it, i.e. no phase block sets ``dir_bias``).

        A phase block that omits ``dir_bias`` gets 0.0 (the legacy coupled
        direction gate, ``d_ij + d_ji == 1``).  Warmup inherits the
        reconstruct value.  Applies to every module exposing ``set_dir_bias``
        (GatedSelfAttention, including the homogeneous single block, which
        lives in ``model.attention``).
        """
        if not self._dir_bias_managed:
            return
        cfg = self._phase_cfg(phase)
        value = float(cfg.get("dir_bias", 0.0) or 0.0)

        n_mod = 0
        for mod in pl_module.modules():
            if hasattr(mod, "set_dir_bias"):
                mod.set_dir_bias(value)
                n_mod += 1
        if n_mod == 0:
            logger.warning(
                "[adaptive] dir_bias set in the '%s' phase config but the "
                "model owns no direction-gated module (GatedSelfAttention).",
                phase,
            )
        else:
            pl_module.log("dir_bias", value, on_step=False, on_epoch=True)

    def _apply_edge_offset_cfg(self, pl_module: pl.LightningModule, phase: str) -> None:
        """Drift the deterministic existence-gate offset at structure entries.

        No-op unless the structure block sets ``edge_offset_step``.  The
        current value is read back from the module (so a resumed run
        continues the accumulated drift instead of restarting it), increased
        by ``edge_offset_step`` at every structure-phase entry and capped at
        ``edge_offset_max``.  Applies to every module exposing
        ``set_edge_offset`` (GatedSelfAttention; the homogeneous single
        block lives in ``model.attention``).
        """
        if not self._edge_offset_managed or phase != "structure":
            return
        step = float(self.struct_cfg.get("edge_offset_step") or 0.0)
        vmax = float(self.struct_cfg.get("edge_offset_max"))

        n_mod = 0
        value = None
        for mod in pl_module.modules():
            if hasattr(mod, "set_edge_offset"):
                value = min(float(mod.edge_offset) + step, vmax)
                mod.set_edge_offset(value)
                n_mod += 1
        if n_mod == 0:
            logger.warning(
                "[adaptive] edge_offset_step set in the structure phase "
                "config but the model owns no existence-gated module "
                "(GatedSelfAttention)."
            )
        else:
            pl_module.log("edge_offset", value, on_step=False, on_epoch=True)

    def _resolve_param_groups(self, pl_module: pl.LightningModule):
        struct = getattr(pl_module, "_structural_params", None)
        recon = getattr(pl_module, "_reconstruction_params", None)
        if struct is None or recon is None:
            raise RuntimeError(
                "PhaseController requires use_gradient_routing=True so that the "
                "forecaster exposes _structural_params / _reconstruction_params. "
                "Set training.use_gradient_routing: true in the config."
            )
        return struct, recon

    def _apply_lambdas(self, pl_module: pl.LightningModule, lambdas: Dict[str, Any]) -> None:
        """Set loss-weight attributes on the module, translating per-arch names.

        Recognised keys: ``lambda_*`` plus ``kappa`` (the NOTEARS weight, the
        only non-lambda loss coefficient) - the latter lets the structure
        phase and the HSIC-progress gate steer NOTEARS too.
        """
        for key, val in lambdas.items():
            if not (str(key).startswith("lambda") or str(key) == "kappa"):
                continue
            fval = float(val)
            if self.model_obj == "AttentionSelectorLayer" and key == "lambda_hsic_cross":
                # Unified HSIC weight for AttentionSelectorLayer
                setattr(pl_module, "lambda_hsic", fval)
            elif hasattr(pl_module, key):
                setattr(pl_module, key, fval)

    # Descendant-excluding HSIC knobs that may be overridden PER PHASE.
    # See causaliT.utils.descendant_mask and
    # AttentionSelectorForecaster._build_hsic_descendant_mask.
    #
    # Why per phase: the mask is derived from the adjacency that the masked HSIC
    # is itself training, so it carries a self-confirmation risk - turning it on
    # while the graph is still ~random can delete exactly the parent signal we
    # are looking for and lock in a wrong orientation.  The adaptive schedule
    # gives a much better curriculum handle than a raw epoch count: leave it OFF
    # for the first structure phase(s) and switch it ON once the predictor and
    # adjacency have co-adapted.  Only keys actually PRESENT in the phase block
    # are touched, so omitting them keeps the ``training:``-level value.
    _DESCENDANT_MASK_KEYS = (
        "hsic_exclude_descendants",
        "hsic_descendant_threshold",
        "hsic_descendant_hops",
        "hsic_descendant_exclude_self",
        "hsic_descendant_weight",
        "hsic_descendant_warmup_epochs",
        "hsic_descendant_min_kept_frac",
        "hsic_descendant_ema",
        "hsic_descendant_confident_score",
    )

    def _gated_struct_cfg(self, pl_module: pl.LightningModule) -> Dict[str, Any]:
        """Structure-phase loss weights with the HSIC-progress gates applied.

        "Regularizers trim after HSIC ranks": once the run-level structural
        signal has failed to improve for ``<reg>_gate_patience`` consecutive
        structure phases, that regularizer's coefficient is applied as 0 so it
        never acts as the SOLE structure force.  L0 (``l0_gate_on_hsic``) and
        NOTEARS (``kappa_gate_on_hsic``) share the same run-best HSIC progress
        signal but close independently at their own patience.  No-op (the raw
        ``struct_cfg``) when both gates are off.
        """
        if not (self.l0_gate_on_hsic or self.kappa_gate_on_hsic):
            return self.struct_cfg
        cfg = dict(self.struct_cfg)
        if self.l0_gate_on_hsic:
            if self._l0_base is None:
                # Base = the configured structure-phase value, falling back to
                # the module's current (training-level) lambda_l0.
                self._l0_base = float(self.struct_cfg.get(
                    "lambda_l0", getattr(pl_module, "lambda_l0", 0.0)))
            cfg["lambda_l0"] = self._l0_base if self._l0_active else 0.0
            if not self._l0_active:
                logger.info(
                    "[adaptive] L0 gate CLOSED (HSIC stalled for %d structure "
                    "phase(s)): lambda_l0 applied as 0.0 (base=%.3g).",
                    self._hsic_stall_cycles, self._l0_base,
                )
        if self.kappa_gate_on_hsic:
            if self._kappa_base is None:
                # Base = the configured structure-phase value, falling back to
                # the module's current (training-level) kappa.
                self._kappa_base = float(self.struct_cfg.get(
                    "kappa", getattr(pl_module, "kappa", 0.0)))
            cfg["kappa"] = self._kappa_base if self._kappa_active else 0.0
            if not self._kappa_active:
                logger.info(
                    "[adaptive] NOTEARS gate CLOSED (HSIC stalled for %d "
                    "structure phase(s)): kappa applied as 0.0 (base=%.3g).",
                    self._hsic_stall_cycles, self._kappa_base,
                )
        return cfg

    def _apply_descendant_mask_cfg(
        self, pl_module: pl.LightningModule, phase_cfg: Dict[str, Any]
    ) -> None:
        """Apply per-phase descendant-HSIC overrides (no-op when unspecified).

        ``hsic_descendant_hops`` is intentionally allowed to be ``None`` (=full
        transitive closure), so it is cast separately from the numeric keys.

        The ``hsic_descendant_warmup_epochs`` value set here is interpreted
        relative to the anchor installed by
        :meth:`_apply_descendant_warmup_anchor` - see that method for why a raw
        global-epoch threshold is meaningless under the adaptive schedule.
        """
        if not any(k in phase_cfg for k in self._DESCENDANT_MASK_KEYS):
            return
        if not hasattr(pl_module, "hsic_exclude_descendants"):
            logger.warning(
                "[adaptive] descendant-HSIC keys present in the phase config but "
                "the forecaster (%s) does not support them - ignoring.",
                type(pl_module).__name__,
            )
            return

        applied: Dict[str, Any] = {}
        for key in self._DESCENDANT_MASK_KEYS:
            if key not in phase_cfg:
                continue
            raw = phase_cfg[key]
            if key == "hsic_descendant_hops":
                val: Any = None if raw is None else int(raw)
            elif key == "hsic_descendant_confident_score":
                val = None if raw is None else float(raw)
            elif key in ("hsic_exclude_descendants", "hsic_descendant_exclude_self"):
                val = bool(raw)
            else:
                val = float(raw)
            setattr(pl_module, key, val)
            applied[key] = val

        # Changing the mask invalidates any smoothed adjacency accumulated under
        # the previous phase's settings, so drop the EMA state at the switch.
        if hasattr(pl_module, "_descendant_ema_score"):
            setattr(pl_module, "_descendant_ema_score", None)

        logger.info("[adaptive] descendant-HSIC overrides applied: %s", applied)

    def _apply_hsic_bw_cfg(
        self, pl_module: pl.LightningModule, phase_cfg: Dict[str, Any]
    ) -> None:
        """Per-phase HSIC bandwidth freeze (``hsic_freeze_bandwidth: true``).

        Mirrors :meth:`_apply_descendant_mask_cfg`.  When a phase block enables it
        (typically ``structure``), the forecaster lazily latches the
        per-variable median-heuristic bandwidths on the phase's first train
        batch and runs the whole phase with them fixed (restores the
        residual-magnitude channel of the HSIC gradient and makes the HSIC
        metric comparable within the phase).  Entering a phase without the key
        restores the previous (adaptive) setting.
        """
        if not hasattr(pl_module, "hsic_freeze_bandwidth"):
            return
        want = bool(phase_cfg.get("hsic_freeze_bandwidth", False))
        current = bool(getattr(pl_module, "hsic_freeze_bandwidth", False))
        if want == current:
            return
        pl_module.hsic_freeze_bandwidth = want
        if want:
            # Force a re-latch on this phase's first train batch.
            pl_module._hsic_bw_frozen_sigmas = None
            logger.info("[adaptive] HSIC bandwidth freeze ENABLED for this "
                        "phase (latches on the first train batch).")
        else:
            pl_module.restore_hsic_bandwidth()
            logger.info("[adaptive] HSIC bandwidth freeze disabled; previous "
                        "(adaptive) bandwidth setting restored.")

    def _apply_descendant_warmup_anchor(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Charge the descendant-mask warmup to the FIRST structure phase only.

        The forecaster counts ``hsic_descendant_warmup_epochs`` from
        ``_descendant_warmup_anchor`` (default 0 = start of the run).  Under the
        adaptive schedule everything runs in ONE ``fit()``, so ``current_epoch``
        is global and a raw threshold is the wrong quantity twice over:

        * it is typically ALREADY EXPIRED when structure first starts - with a
          reconstruct warmup of 100-200 epochs, a 50-epoch guard has long
          elapsed, so the mask goes live on the very first structural step, on a
          still-random adjacency.  That is exactly the self-confirmation risk the
          warmup exists to prevent;
        * and being a one-shot global comparison, it can never re-arm, so it
          cannot express "delay within each phase" either.

        Anchoring it to the first epoch of the FIRST structure phase makes the
        warmup count the epochs that actually TRAIN the structure.  Later
        structure phases set the anchor to ``None`` ("already served"), so the
        delay is paid once instead of being re-paid every cycle - the adjacency
        is no longer random by then, which is what the guard protects against.
        """
        if not hasattr(pl_module, "_descendant_warmup_anchor"):
            return

        if self._struct_phase_count <= 1:
            anchor: Optional[int] = int(trainer.current_epoch)
            warmup = int(getattr(pl_module, "hsic_descendant_warmup_epochs", 0) or 0)
            if warmup > 0:
                logger.info(
                    "[adaptive] descendant-HSIC warmup anchored to the FIRST "
                    "structure phase: %d epoch(s) from global_epoch=%d "
                    "(masking becomes active at global_epoch=%d).",
                    warmup, anchor, anchor + warmup,
                )
        else:
            # Warmup already served in the first structure phase.
            anchor = None

        setattr(pl_module, "_descendant_warmup_anchor", anchor)

    @staticmethod
    def _apply_fanin_phase(pl_module: pl.LightningModule, phase: str) -> None:
        """Tell the fan-in squeeze whether this phase counts as structural time.

        ``query_norm_log_scale`` is a STRUCTURAL parameter, so the squeeze must
        be clocked in structure epochs: a reconstruct phase freezes it, and
        letting the global epoch drive the schedule would spend the whole
        anneal window while nothing structural moves (same failure as the
        descendant-HSIC warmup above).  No-op when the forecaster predates the
        feature or the prior is off.
        """
        schedule = getattr(pl_module, "fanin_schedule", None)
        if schedule is None:
            return
        schedule.in_structure_phase = phase in ("structure", "joint")

    # ------------------------------------------------------------------
    # Prior-softmax gain schedule (GainSoftmax modules)
    # ------------------------------------------------------------------
    @staticmethod
    def _set_gain_lambda(pl_module: pl.LightningModule, value: float) -> int:
        """Set the gain interpolation weight on the model's GainSoftmax modules.

        The forecaster wraps the architecture as ``pl_module.model``; the
        architecture exposes ``set_gain_lambda`` (AttentionSelectorLayer).
        No-op (returns 0) for models without the prior-softmax gain.
        """
        setter = getattr(getattr(pl_module, "model", None), "set_gain_lambda", None)
        if setter is None:
            return 0
        return int(setter(value))

    def _update_gain_lambda(self, trainer: pl.Trainer,
                            pl_module: pl.LightningModule) -> None:
        """Ramp the gain lambda over the alternating schedule (global epoch).

        lambda = clamp((epoch - gain_lambda_start) / gain_lambda_ramp, 0, 1)
                 * gain_lambda_final.
        Before ``gain_lambda_start`` lambda is 0 (the gate-only baseline); a
        ramp of 0 jumps to the target at the start epoch.  No-op when the
        model owns no GainSoftmax module (``_set_gain_lambda`` returns 0) or no
        start is configured.
        """
        if self.gain_lambda_start is None:
            return
        epoch = int(trainer.current_epoch)
        if epoch < self.gain_lambda_start:
            lam = 0.0
        elif self.gain_lambda_ramp <= 0:
            lam = self.gain_lambda_final
        else:
            frac = (epoch - self.gain_lambda_start) / float(self.gain_lambda_ramp)
            lam = min(1.0, frac) * self.gain_lambda_final
        n = self._set_gain_lambda(pl_module, lam)
        if n > 0:
            pl_module.log(
                "gain_lambda", float(lam), on_step=False, on_epoch=True
            )

    # ------------------------------------------------------------------
    # Order-factorized temperature anneal (OrderFactorizedSelfAttention)
    # ------------------------------------------------------------------
    def _cyclic_order_tau(self, frac: float):
        """Cyclic tau at anneal progress ``frac`` in [0, 1] (log space).

        With C cycles, l0 = log tau_init, lf = log tau_final and the peak
        envelope lp(c) = max(lf, l0 + c * log(decay)) (c = cycle index):
          cosine:  w = 0.5 * (1 + cos(pi * (2C - 1) * frac)), continuous
                   envelope c = C * frac; C troughs, ends at tau_final.
          restart: w = 0.5 * (1 + cos(pi * phi)), phi = in-cycle progress,
                   discrete envelope c = cycle index (jump at each restart).
          log tau = lf + (lp - lf) * w.
        Returns (tau, cycle index, heat in [0, 1] relative to l0 - lf).
        """
        C = self.order_tau_cycles
        l0 = math.log(self._order_tau_init)
        lf = math.log(self.order_tau_final)
        ld = math.log(self.order_tau_peak_decay)
        pos = C * frac
        k = min(int(math.floor(pos)), C - 1)
        if self.order_tau_schedule == "cosine":
            w = 0.5 * (1.0 + math.cos(math.pi * (2 * C - 1) * frac))
            c_env = pos
        else:
            w = 0.5 * (1.0 + math.cos(math.pi * (pos - k)))
            c_env = float(k)
        lp = l0 + c_env * ld
        lp = max(lf, lp) if l0 >= lf else min(lf, lp)
        log_tau = lf + (lp - lf) * w
        heat = 0.0 if l0 == lf else (log_tau - lf) / (l0 - lf)
        return math.exp(log_tau), k, heat

    def _latch_order_tau_start(self, epoch: int) -> None:
        """Pin the tau anneal window at the first structural phase entry
        (``order_tau_anneal_start: on_structure``); no-op otherwise or once
        latched.  end = start + sharp_fraction * (budget - start) unless
        ``order_tau_anneal_end`` was given explicitly."""
        if not self.order_tau_on_structure or self._order_tau_latched:
            return
        start = int(epoch)
        end = self._order_tau_end_cfg
        if end is None:
            end = start + int(round(self.order_tau_sharp_fraction
                                    * (self._order_tau_budget - start)))
        self.order_tau_anneal_start = start
        self.order_tau_anneal_end = max(start + 1, int(end))
        self._order_tau_latched = True
        logger.info("[adaptive] order tau anneal latched: epochs [%d, %d].",
                    self.order_tau_anneal_start, self.order_tau_anneal_end)

    def _update_order_temperature(self, trainer: pl.Trainer,
                                  pl_module: pl.LightningModule) -> None:
        """Anneal the order Sinkhorn tau / Gumbel noise over the run (global
        epoch, phase-agnostic; mirrors the gain-lambda ramp).

        tau:   tau_init * (tau_final / tau_init)^frac   (geometric)
        noise: noise_init + (noise_final - noise_init)*frac  (linear)
        with frac = clamp((epoch - start) / (end - start), 0, 1).  The initial
        values are latched from the module at the first update.  No-op when
        ``order_tau_final`` is unset (constant tau, backward compatible) or
        the model owns no order-factorized block.
        """
        if self.order_tau_final is None and self.order_noise_final is None:
            return
        model = getattr(pl_module, "model", None)
        oa = getattr(model, "order_attention", lambda: None)() if model else None
        if oa is None:
            return
        if self._order_tau_init is None:
            self._order_tau_init = float(oa.perm_tau)
            self._order_noise_init = float(oa.noise_scale)
        epoch = int(trainer.current_epoch)
        end = self.order_tau_anneal_end
        span = None if end is None else max(1, end - self.order_tau_anneal_start)
        frac = 0.0 if span is None else min(
            1.0, max(0.0, (epoch - self.order_tau_anneal_start) / float(span))
        )
        tau = None
        heat = None        # cyclic only: (log tau - log tau_f) / (log tau0 - log tau_f)
        if self.order_tau_final is not None:
            if span is None:
                frac_tau = 1.0 if epoch >= self.order_tau_anneal_start else 0.0
            else:
                frac_tau = frac
            if self.order_tau_schedule == "geometric":
                tau = self._order_tau_init * (
                    (self.order_tau_final / self._order_tau_init) ** frac_tau
                )
            else:
                tau, cycle, heat = self._cyclic_order_tau(frac_tau)
                pl_module.log("order_tau_cycle", float(cycle),
                              on_step=False, on_epoch=True)
        noise = None
        if self.order_noise_final is not None:
            if heat is not None and self.order_noise_follows_cycle:
                w = heat
            else:
                w = 1.0 - (frac if span is not None else 1.0)
            noise = self.order_noise_final + (
                self._order_noise_init - self.order_noise_final) * w
        if tau is not None:
            self._order_tau_current = float(tau)
        if model.set_order_temperature(tau=tau, noise_scale=noise):
            if tau is not None:
                pl_module.log("order_tau", float(tau),
                              on_step=False, on_epoch=True)
            if noise is not None:
                pl_module.log("order_noise_scale", float(noise),
                              on_step=False, on_epoch=True)

    def _struct_gate_tau_at(self, epoch: int) -> Optional[float]:
        """Geometric G_S temperature at ``epoch`` (None = schedule off)."""
        if self.struct_gate_tau_init is None:
            return None
        s, e = self.struct_gate_tau_anneal_start, self.struct_gate_tau_anneal_end
        frac = 1.0 if e <= s else min(1.0, max(0.0, (epoch - s) / float(e - s)))
        return self.struct_gate_tau_init * (
            (self.struct_gate_tau_final / self.struct_gate_tau_init) ** frac)

    def _update_struct_gate_tau(self, epoch: int, pl_module: pl.LightningModule,
                                log: bool = True) -> None:
        """Apply the G_S temperature schedule (no-op when off or no G_S)."""
        tau = self._struct_gate_tau_at(epoch)
        model = getattr(pl_module, "model", None)
        oa = getattr(model, "order_attention", lambda: None)() if model else None
        if tau is None or oa is None or not hasattr(oa, "set_struct_gate_tau"):
            return
        oa.set_struct_gate_tau(tau)
        if log:
            pl_module.log("struct_gate_tau", float(tau), on_step=False, on_epoch=True)

    def _struct_gate_offset_at(self, epoch: int) -> Optional[float]:
        """Linear G_S offset at ``epoch`` (None = schedule off)."""
        if self.struct_gate_offset_init is None:
            return None
        s = self._struct_gate_offset_start
        if s is None or epoch <= s:
            return self.struct_gate_offset_init
        n = self.struct_gate_offset_anneal_epochs
        frac = 1.0 if n <= 0 else min(1.0, (epoch - s) / float(n))
        return self.struct_gate_offset_init + frac * (
            self.struct_gate_offset_final - self.struct_gate_offset_init)

    def _update_struct_gate_offset(self, epoch: int, pl_module: pl.LightningModule,
                                   log: bool = True) -> None:
        """Apply the G_S offset schedule (no-op when off or no G_S)."""
        value = self._struct_gate_offset_at(epoch)
        model = getattr(pl_module, "model", None)
        oa = getattr(model, "order_attention", lambda: None)() if model else None
        if value is None or oa is None or not hasattr(oa, "set_struct_gate_offset"):
            return
        oa.set_struct_gate_offset(value)
        if log:
            pl_module.log("struct_gate_offset", float(value), on_step=False, on_epoch=True)

    def _latch_struct_gate_offset_start(self, epoch: int) -> None:
        """Pin the offset anneal start at the first structure-phase entry
        (``struct_gate_offset_anneal_start: on_alternate``); no-op otherwise."""
        if (self.struct_gate_offset_init is None or not self.struct_gate_offset_on_alternate
                or self._struct_gate_offset_start is not None):
            return
        self._struct_gate_offset_start = int(epoch)
        logger.info("[adaptive] G_S offset anneal latched: epochs [%d, %d].",
                    self._struct_gate_offset_start,
                    self._struct_gate_offset_start + self.struct_gate_offset_anneal_epochs)

    @staticmethod
    def _p_random_at(options: Dict[str, Any], epoch: int,
                     start: Optional[int]) -> float:
        """Guided-order p_random at ``epoch``: linear from p_random to
        p_random_final over p_random_anneal_epochs after ``start`` (the
        first guided phase entry; None = not latched -> p_random)."""
        p0 = float(options.get("p_random", 0.5))
        if options.get("mode") != "guided" or start is None:
            return p0
        p1 = float(options.get("p_random_final", p0))
        n = int(options.get("p_random_anneal_epochs", 0))
        frac = 1.0 if n <= 0 else min(1.0, max(0.0, (epoch - start) / float(n)))
        return p0 + frac * (p1 - p0)

    def _update_p_random(self, epoch: int, pl_module: pl.LightningModule) -> None:
        """Refresh the guided p_random of the active recon phase (per epoch)."""
        model = getattr(pl_module, "model", None)
        oa = getattr(model, "order_attention", lambda: None)() if model else None
        if oa is None or self.current_phase in ("structure", "joint", None):
            return
        sp = self._stage_policy["phases"].get(self.current_phase)
        if sp is None or sp["order_options"]["mode"] != "guided":
            return
        oa.recon_p_random = self._p_random_at(sp["order_options"], epoch,
                                              self._p_random_start)

    def _reset_struct_gate_logits(self, pl_module: pl.LightningModule) -> None:
        """Overwrite every G_S logit with ``struct_gate_logit_reset`` (fresh runs)."""
        if self.struct_gate_logit_reset is None:
            return
        model = getattr(pl_module, "model", None)
        oa = getattr(model, "order_attention", lambda: None)() if model else None
        p = getattr(oa, "struct_gate_logits", None) if oa is not None else None
        if p is None:
            raise ValueError("struct_gate_logit_reset requires a gated G_S.")
        with torch.no_grad():
            p.fill_(self.struct_gate_logit_reset)
        logger.info("[adaptive] G_S logits reset to %.4g.", self.struct_gate_logit_reset)

    def _apply_phase(self, trainer: pl.Trainer, pl_module: pl.LightningModule,
                     phase: str, resume: bool = False) -> None:
        """Configure the model / data for ``phase``.

        ``resume=True`` re-applies the phase SETTINGS after a checkpoint
        restore but skips the one-off entry actions (edge-offset drift,
        optimizer reset, order initialization, drift baseline, null estimate)
        and the entry counters, whose effect is already in the checkpoint.
        """
        struct_params, recon_params = self._resolve_param_groups(pl_module)

        # 1. Split selection FIRST: with cross-fitting the phase must not
        # start before the datamodule points at the correct subset.  The
        # Trainer reloads the train dataloader at the next epoch boundary.
        split_key = self._resolve_split_key(phase)
        n_subset = self._swap_train_subset(phase)

        # 2. Phase monitors/logging state: reset before any measurement or
        # model-stage setting so nothing stale crosses the boundary.
        self.current_phase = phase
        self._phase_start_epoch = trainer.current_epoch
        self._phase_best = float("inf")
        self._phase_entry_monitor: Optional[float] = None
        self._plateau_counter = 0
        self._drop_counter = 0
        self._hsic_entry = None
        self._hsic_drop_counter = 0
        self._hsic_best = float("inf")
        self._hsic_plateau_counter = 0
        self._hsic_phase_best_gate = float("inf")
        self._joint_recon_best = float("inf")
        self._joint_recon_counter = 0
        self._joint_struct_key = None

        # 3. Model stage settings.
        self._apply_fanin_phase(pl_module, phase)

        reset_dynamics = getattr(pl_module, "reset_structural_dynamics", None)
        if callable(reset_dynamics) and not resume:
            reset_dynamics()

        # Nodewise query update: the gradient landscape changes at every
        # phase switch (theta_R moved all through the recon phase), so the
        # SNR evidence never crosses a boundary unless configured otherwise.
        if getattr(pl_module, "nodewise_reset_every_stage", False):
            pl_module.nodewise_reset_stats()

        # HSIC constraint: the violation regime shifts at every phase switch
        # (new cross-fit fold, new BKD rung), so the EMA and the rho-escalation
        # memory must not compare across regimes.  The dual variables
        # themselves persist -- they accumulate evidence over the whole run.
        if getattr(pl_module, "hsic_constraint_enabled", False):
            # Pass the phase (dual-ascent gating) and the CURRENT BKD rung
            # (low-rung pause + per-rung tolerance calibration) so the
            # constraint logic sees the regime it is about to train in.
            k_rung = None
            if self._bkd_min_keys_ladder is not None:
                k_rung = int(self._bkd_min_keys_ladder[min(
                    self._cycle_count, len(self._bkd_min_keys_ladder) - 1)])
            pl_module.hsic_constraint_on_phase_switch(
                phase=phase, bkd_min_keys=k_rung
            )

        # Acyclicity constraint (reversed H_CONSTRAINT regime): same reset
        # rationale -- the h(W) regime shifts with the phase / BKD rung, so
        # the EMA and rho-escalation memory must not compare across regimes.
        if getattr(pl_module, "acyclicity_constraint_enabled", False):
            pl_module.acyclicity_constraint_on_phase_switch(phase=phase)


        if phase not in _PHASE_CODE:
            raise ValueError(f"Unknown phase {phase!r}")

        # Structural gradient order (first order 'hsic' / DARTS
        # 'hsic_unrolled'): set BEFORE the joint loader so its guard sees the
        # effective mode of this phase.
        self._apply_structural_grad_cfg(pl_module, phase)

        # Gradient flow of the phase: trainability (phase type, fixed groups,
        # 'all' detaches), the per-computation cuts and the path combination.
        self._apply_gradient_flow(pl_module, phase, struct_params, recon_params)

        # Joint side loader (structure split for the HSIC residual); cleared
        # in every other phase so fold B / the in-batch residual is used.
        self._apply_joint_loader(pl_module, phase)

        # Loss weights: EVERY phase applies its block on top of the
        # training-level values (snapshotted once), so no phase inherits the
        # weights of the previous one.
        self._apply_phase_lambdas(trainer, pl_module, phase)

        # Descendant-HSIC / bandwidth overrides (honoured in every
        # phase; warmup and final inherit the reconstruct block).
        phase_cfg = self._phase_cfg(phase)
        train_struct = phase in self._STRUCT_TRAIN_PHASES
        if train_struct and not resume:
            self._latch_order_tau_start(trainer.current_epoch)
            self._struct_entry_count += 1
        if phase == "structure" and not resume:
            # G_S offset anneal (struct_gate_offset_anneal_start: on_alternate).
            self._latch_struct_gate_offset_start(trainer.current_epoch)
            # Deferred guided-BKD ramp (start_epoch: on_structure): Phase 3.
            latch = getattr(getattr(pl_module, "model", None), "set_bkd_guide_start", None)
            if callable(latch) and latch(float(trainer.current_epoch)):
                logger.info("[adaptive] guided BKD ramp latched at epoch %d.",
                            trainer.current_epoch)
            if phase == "structure":
                self._struct_phase_count += 1
        self._apply_descendant_mask_cfg(pl_module, phase_cfg)
        self._apply_hsic_bw_cfg(pl_module, phase_cfg)
        if train_struct:
            # Anchor AFTER the overrides so the warmup value logged/compared
            # is the one this phase will actually use.
            self._apply_descendant_warmup_anchor(trainer, pl_module)

        # Per-phase BKD curriculum (reconstruct: heavy annealed dropout;
        # structure: off).  No-op unless a phase block sets batch_key_dropout.
        self._apply_bkd_cfg(pl_module, phase)

        # BKD-coupled open gates (dedicated warmup phase only).
        self._apply_open_gate_cfg(pl_module, phase)

        # Dense-adjacency edge-dropout (reconstruct phases only).
        self._apply_dense_gate_cfg(pl_module, phase)

        # Order-factorized selector: gate type and order mask of the forward.
        self._apply_recon_forward_cfg(pl_module, phase)

        # Per-phase direction-gate bias (reconstruct: open both directions;
        # structure: unbiased).  No-op unless a phase block sets dir_bias.
        self._apply_dir_bias_cfg(pl_module, phase)

        # ---- One-off ENTRY actions: skipped when re-applying a phase on
        # resume (the model / optimizer state already contains their effect).
        if not resume:
            self._apply_phase_entry_actions(trainer, pl_module, phase)

        # 5. Hard readiness contract: the phase must not start half-configured.
        self._verify_phase_contract(
            pl_module, phase, split_key, struct_params, recon_params,
            resume=resume,
        )

        # Always emit to the Python logger so the active stage is visible in
        # cluster log files (where console ``print`` is suppressed).
        logger.info(
            "[adaptive] entering phase '%s' @ global_epoch=%d "
            "(phase_index=%d, cycle=%d%s%s)",
            phase, trainer.current_epoch, self._phase_index, self._cycle_count,
            f", n_train={n_subset}" if n_subset is not None else "",
            ", resumed" if resume else "",
        )

        if not self.cluster:
            subset_msg = f" (n_train={n_subset})" if n_subset is not None else ""
            print(f"  [adaptive] -> phase '{phase}' at global epoch "
                  f"{trainer.current_epoch}{subset_msg}")

    def _apply_phase_entry_actions(self, trainer: pl.Trainer,
                                   pl_module: pl.LightningModule, phase: str) -> None:
        """One-off actions of a FRESH phase entry (never repeated on resume).

        Edge-offset drift, optimizer-state reset, HSIC order initialization,
        the structure drift baseline and the permutation-null estimate.
        """
        # Existence-gate offset drift (structure-phase entries only).  No-op
        # unless the structure block sets edge_offset_step.
        self._apply_edge_offset_cfg(pl_module, phase)

        # Optionally clear stale optimizer moment estimates at the switch.
        # Optimizer.state must remain a defaultdict(dict); a plain {} would
        # break the ``self.state[p]`` access pattern inside optimizer.step().
        if self.reset_opt_on_switch:
            for opt in trainer.optimizers:
                opt.state = defaultdict(dict)

        init_cfg = self.config.get("adaptive_training", {}).get("order_initialization", {}) or {}
        if phase in ("structure", "joint") and bool(init_cfg.get("enabled", False)):
            if getattr(pl_module, "_order_initialization_report", None) is None:
                # Must be the FIRST structure-training entry, right after the
                # warmup stage (independent of whether joint is scheduled).
                if (not self.warmup_enabled or self._struct_entry_count != 1
                        or self._phase_index != 1):
                    raise ValueError("Order initialization requires the first post-warmup structure entry.")
                from causaliT.training.adaptive_utils.order_initialization import initialize_order_from_hsic
                get_loader = getattr(self.dm, "hsic_cross_fit_eval_dataloader", None)
                loader = get_loader("b") if callable(get_loader) else None
                report = initialize_order_from_hsic(
                    pl_module, loader, init_cfg, self.out_dir / "order_initialization.json")
                logger.info("[adaptive] HSIC order initialization: %s", report["status"])

        # 4. Structure drift baselines, taken on the model the previous phase
        # handed over, BEFORE any structural update of this phase:
        #   * reconstruction: the drift probe (probe_mode forward);
        #   * structural objective: the last epoch value of hsic_monitor.
        # No backward, so the stage freeze settings are already safe to keep.
        if phase == "structure":
            baseline = self._measure_structure_monitor(pl_module)
            if baseline is not None:
                self._phase_entry_monitor = baseline
                pl_module.log(
                    "adaptive_phase_entry_monitor", float(baseline),
                    on_step=False, on_epoch=True,
                )
            metrics_prev = getattr(trainer, "callback_metrics", None) or {}
            hsic_prev = metrics_prev.get(self.struct_hsic_monitor)
            if hsic_prev is not None and np.isfinite(float(hsic_prev)):
                self._hsic_entry = float(hsic_prev)

        # 4b. Null distribution of the structural objective (permutation null:
        # "residuals independent of the sources"), estimated by Monte Carlo
        # BEFORE any structural update of this phase (eval forward passes, no
        # gradient).  Diagnostic only: the estimated mean/std are logged to
        # CSV; training is unaffected.  No-op unless
        # adaptive_training.structure.null_estimation.run_bool is true and the
        # forecaster implements ``estimate_structural_null``.
        if phase == "structure" and self.null_est_enabled:
            estimate = getattr(pl_module, "estimate_structural_null", None)
            loader = self._structure_monitor_loader()
            if not callable(estimate) or loader is None:
                logger.warning(
                    "[adaptive] null_estimation requested but unavailable "
                    "(forecaster hook or structure loader missing) - skipped."
                )
            else:
                estimate(
                    loader,
                    num_samples=self.null_est_num_samples,
                    distribution=self.null_est_distribution,
                    seed=self.null_est_seed,
                    mask_consistent=self.null_est_mask_consistent,
                )

    @staticmethod
    def _struct_gate_ids(pl_module: pl.LightningModule) -> set:
        """ids of the G_S logits (``struct_gate_logits``); empty without G_S."""
        model = getattr(pl_module, "model", None)
        get = getattr(model, "order_attention", None)
        oa = get() if callable(get) else None
        p = getattr(oa, "struct_gate_logits", None) if oa is not None else None
        return {id(p)} if isinstance(p, torch.nn.Parameter) else set()

    # Phases whose block may carry ``structural_grad`` (the only phases that
    # train the structure; ``alternate`` uses the ``structure`` block).
    _STRUCT_GRAD_PHASES = ("joint", "structure")

    def _apply_structural_grad_cfg(self, pl_module: pl.LightningModule,
                                   phase: str) -> None:
        """Apply the per-phase ``structural_grad`` (``hsic`` = first order,
        ``hsic_unrolled`` = DARTS second order).

        Blocks without the key fall back to ``training.structural_grad``
        (snapshotted on first call), so legacy configs are unchanged.  Pure
        reconstruction phases leave the mode untouched.  On the first call
        every configured mode is validated, so an invalid combination fails
        at startup instead of at the phase switch.
        """
        setter = getattr(pl_module, "set_structural_grad", None)
        if not callable(setter):
            return
        if getattr(self, "_struct_grad_default", None) is None:
            self._struct_grad_default = str(
                getattr(pl_module, "structural_grad", "hsic"))
            check = getattr(pl_module, "_validate_structural_grad", None)
            for ph in self._STRUCT_GRAD_PHASES:
                mode = self._phase_cfg(ph).get("structural_grad")
                if mode is None:
                    continue
                if ph == "joint" and mode == "hsic_unrolled":
                    raise ValueError(
                        "adaptive_training.joint.structural_grad must be "
                        "'hsic': the joint phase is first order only.")
                if callable(check):
                    check(str(mode))
        if phase not in self._STRUCT_GRAD_PHASES:
            return
        mode = str(self._phase_cfg(phase).get(
            "structural_grad", self._struct_grad_default))
        setter(mode)
        pl_module.log("structural_grad_unrolled",
                      float(mode == "hsic_unrolled"),
                      on_step=False, on_epoch=True)

    # Phases whose parameter groups train (by phase type).
    _STRUCT_TRAIN_PHASES = ("structure", "joint")
    _RECON_TRAIN_PHASES = ("warmup", "reconstruct", "final_reconstruct", "joint")

    def _phase_flow(self, pl_module: pl.LightningModule, phase: str):
        """Resolved gradient flow of ``phase`` (training level + phase block)."""
        base = getattr(pl_module, "gradient_flow_base", None)
        if base is None:
            base = gflow.resolve_training(self.config.get("training"))
        block = self._phase_cfg(phase) if phase in gflow.STRUCT_PHASES else None
        return gflow.resolve_phase(base, phase, block)

    def _phase_trainable(self, pl_module, phase, cfg, struct_params, recon_params):
        """ids of the parameters trainable in ``phase``: phase type (structure
        params in structure / joint, recon params in reconstruction phases and
        joint), minus the fixed groups and the groups detached from ``all``."""
        ids = set()
        if phase in self._STRUCT_TRAIN_PHASES:
            ids |= {id(p) for p in struct_params}
        if phase in self._RECON_TRAIN_PHASES:
            ids |= {id(p) for p in recon_params}
        model = getattr(pl_module, "model", pl_module)
        for group in gflow.GROUPS:
            if group in cfg.fixed or cfg.excluded_from_phase(group):
                ids -= {id(p) for _, p in gflow.group_params(
                    model, group, struct_params, recon_params)}
        return ids

    def _loss_context(self, pl_module, phase) -> "gflow.LossContext":
        """What the losses of ``phase`` can deliver (reachability check)."""
        aa = getattr(pl_module, "anti_adjacency", None)
        oa_get = getattr(getattr(pl_module, "model", None), "order_attention", None)
        oa = oa_get() if callable(oa_get) else None
        block = self._phase_cfg(phase)
        l0 = float(block.get("lambda_l0", 0.0 if phase == "joint"
                             else getattr(pl_module, "lambda_l0", 0.0)) or 0.0)
        return gflow.LossContext(
            order_loss_on=bool(getattr(aa, "on", False)),
            l0_active=l0 > 0.0,
            gate_on=getattr(oa, "struct_gate_logits", None) is not None,
            exclusion_consumed=bool(getattr(pl_module, "hsic_exclude_descendants", False)))

    def _validate_gradient_flow(self, pl_module, struct_params, recon_params) -> None:
        """Startup validation of every structure-training phase of the
        schedule: the phase block parses, the module accepts the flow and
        every trainable cuttable group has a live gradient source."""
        setter = getattr(pl_module, "set_gradient_flow", None)
        current = getattr(pl_module, "gradient_flow", None)
        phases = [ph for ph in gflow.STRUCT_PHASES
                  if ph == "joint" and "joint" in self.schedule
                  or ph == "structure" and "alternate" in self.schedule]
        for ph in phases:
            cfg = self._phase_flow(pl_module, ph)
            if callable(setter):
                setter(cfg)
            trainable = self._phase_trainable(pl_module, ph, cfg, struct_params, recon_params)
            model = getattr(pl_module, "model", pl_module)
            groups = [g for g in gflow.CUTTABLE
                      if any(id(p) in trainable for _, p in gflow.group_params(model, g))]
            gflow.check_reachability(cfg, self._loss_context(pl_module, ph), ph, groups)
        if callable(setter) and current is not None:
            setter(current)

    def _apply_gradient_flow(self, pl_module: pl.LightningModule, phase: str,
                             struct_params, recon_params) -> None:
        """Apply the gradient flow of ``phase``: install the cuts / path
        combination on the module and set ``requires_grad`` per the phase
        type, ``fixed`` and the ``all`` detaches.  Every configured phase is
        validated on the first call, so an invalid flow fails at startup."""
        if not getattr(self, "_gradient_flow_validated", False):
            self._validate_gradient_flow(pl_module, struct_params, recon_params)
            self._gradient_flow_validated = True
        cfg = self._phase_flow(pl_module, phase)
        setter = getattr(pl_module, "set_gradient_flow", None)
        if callable(setter) and phase in gflow.STRUCT_PHASES:
            setter(cfg)
        trainable = self._phase_trainable(pl_module, phase, cfg, struct_params, recon_params)
        for p in list(struct_params) + list(recon_params):
            p.requires_grad_(id(p) in trainable)
        self._phase_trainable_ids = trainable
        if phase in gflow.STRUCT_PHASES:
            logger.info("[adaptive] gradient flow '%s': %s", phase, cfg.describe())
            gate_ids = self._struct_gate_ids(pl_module)
            if gate_ids:
                pl_module.log("struct_gate_trainable", float(bool(gate_ids & trainable)),
                              on_step=False, on_epoch=True)
            pl_module.log("order_path_combine_and", float(cfg.path_combine == "and"),
                          on_step=False, on_epoch=True)

    def _apply_joint_loader(self, pl_module: pl.LightningModule, phase: str) -> None:
        """Install the structure-split side loader in ``joint``; clear it otherwise.

        With cross-fitting the Lightning loader serves the reconstruct split
        (MSE) and this side loader the structure split, on which the HSIC
        residual is computed (out-of-sample w.r.t. the regressor fit).
        Without cross-fitting the residual stays on the training batch (the
        forecaster's HSIC fold B, when enabled, still applies).
        """
        setter = getattr(pl_module, "set_joint_structure_loader", None)
        if phase != "joint":
            if callable(setter):
                setter(None)
            return
        if getattr(pl_module, "structural_grad", None) == "hsic_unrolled":
            raise ValueError(
                "The adaptive 'joint' phase does not support "
                "training.structural_grad='hsic_unrolled'.")
        if not self.cross_fitting:
            logger.warning(
                "[adaptive] joint phase without cross-fitting (data_split_ratio "
                "unset): the HSIC residual is measured on the batch the "
                "regressor is fitting.")
            return
        if not callable(setter):
            raise RuntimeError(
                f"[adaptive] joint phase with cross-fitting requires "
                f"{type(pl_module).__name__}.set_joint_structure_loader().")
        get = getattr(self.dm, "stage_split_dataloader", None)
        key = "reconstruct" if self._resolve_split_key("structure") == "reconstruct" \
            else "structure"
        loader = get(key) if callable(get) else None
        if loader is None:
            raise RuntimeError(
                f"[adaptive] joint phase: datamodule has no '{key}' split loader.")
        setter(loader)
        self._joint_struct_key = key

    def _apply_phase_lambdas(self, trainer: pl.Trainer,
                             pl_module: pl.LightningModule, phase: str) -> None:
        """Apply the loss weights of ``phase`` on top of the training-level values.

        The training-level weights are snapshotted at the first call; every
        phase then starts from them and applies its own block (structure: with
        the HSIC-progress gates and the late L0 turn-on; joint: its own block,
        with ``lambda_l0`` defaulting to 0 so node selection waits for the
        order).  Keys absent from the block keep the training-level value.
        """
        if self._base_lambdas is None:
            self._base_lambdas = {
                k: float(v) for k, v in vars(pl_module).items()
                if (k.startswith("lambda_") or k == "kappa")
                and isinstance(v, (int, float)) and not isinstance(v, bool)
            }
        for k, v in self._base_lambdas.items():
            setattr(pl_module, k, v)

        if phase == "structure":
            lambdas = self._gated_struct_cfg(pl_module)
        elif phase == "joint":
            lambdas = {"lambda_l0": 0.0, **self.joint_cfg}
        else:
            lambdas = self._phase_cfg(phase)
        if phase in ("structure", "joint") and \
                int(trainer.current_epoch) < self.struct_l0_start_epoch:
            if float(lambdas.get("lambda_l0", 0.0)) != 0.0:
                logger.info(
                    "[adaptive] lambda_l0 held at 0.0 (global_epoch=%d < "
                    "lambda_l0_start_epoch=%d).",
                    int(trainer.current_epoch), self.struct_l0_start_epoch,
                )
            lambdas = {**lambdas, "lambda_l0": 0.0}
        self._apply_lambdas(pl_module, lambdas)
        pl_module.log(
            "lambda_l0_eff", float(getattr(pl_module, "lambda_l0", 0.0)),
            on_step=False, on_epoch=True,
        )


    def _resolve_split_key(self, phase: str) -> str:
        """Map a phase to its cross-fit split key, swapping per completed cycle.

        With ``swap_splits`` enabled the reconstruct/structure subsets are
        exchanged at every completed recon+structure cycle.  The parity of
        ``_cycle_count`` (completed structure phases) equals the number of swaps
        so far: it is incremented at the end of each structure phase, just
        before the following reconstruct phase is applied, so an odd count makes
        both alternating phases request the *other* subset.  Within every
        recon->struct pairing ``_cycle_count`` is constant, so the two phases
        always train on disjoint subsets - structure never reuses the split of
        the reconstruction that preceded it.  ``final_reconstruct`` (full
        training set) is never swapped.  ``warmup`` always uses the
        reconstruct subset (and is never swapped: it runs before cycle 1).
        """
        if phase == "warmup":
            return "reconstruct"
        if phase == "joint":
            # Lightning loader = reconstruct split (MSE); the structure split
            # is served by the joint side loader (HSIC residual).  joint runs
            # before cycle 1, so it is never swapped.
            return "reconstruct"
        if (
            self.swap_splits
            and phase in ("reconstruct", "structure")
            and self._cycle_count % 2 == 1
        ):
            return "structure" if phase == "reconstruct" else "reconstruct"
        return phase

    def _swap_train_subset(self, phase: str) -> Optional[int]:
        """
        Point the data module at ``phase``'s cross-fit training subset.

        The requested split key is resolved through :meth:`_resolve_split_key`,
        so with ``swap_splits`` enabled a phase may be pointed at the *other*
        phase's subset (the datamodule's static mapping itself is never
        mutated).  Returns the subset size (for logging), or ``None`` when
        cross-fitting is disabled or the phase has no dedicated subset.
        Validation/test indices are kept constant so stage-to-stage metrics
        remain comparable.
        """
        if not self.cross_fitting or self.dm is None:
            return None
        key = self._resolve_split_key(phase)
        self._active_split_key = key
        # Preferred path: the datamodule owns the phase->subset mapping.
        if hasattr(self.dm, "set_active_phase"):
            return self.dm.set_active_phase(key)
        # Fallback for datamodules without the stage-split API.
        if self.stage_splits is None:
            return None
        subset = self.stage_splits.get(key)
        if subset is None:
            return None
        self.dm.update_idx(
            train_idx=subset,
            val_idx=self.val_local_idx,
            test_idx=self.test_idx,
        )
        return int(len(subset))


    # ------------------------------------------------------------------
    # Structure-phase reconstruction monitor (same split, relaxed gates)
    # ------------------------------------------------------------------
    def _structure_monitor_loader(self):
        """Deterministic loader over the split the structure phase optimizes.

        With HSIC cross-fitting this is fold B of the ACTIVE structure split
        (the fold the HSIC residual is measured on); otherwise it is the
        active training split itself.  Returns None when no datamodule is
        attached (unit tests) or the split is unavailable.
        """
        if self.dm is None:
            return None
        if self.struct_probe_split == "val":
            ds = getattr(self.dm, "val_ds", None)
        else:
            eval_loader = getattr(self.dm, "hsic_cross_fit_eval_dataloader", None)
            if callable(eval_loader):
                loader = eval_loader("b")
                if loader is not None:
                    return self._cap_loader(loader)
            ds = getattr(self.dm, "train_ds", None)
        if ds is None:
            return None
        return self._cap_loader(DataLoader(
            ds,
            batch_size=getattr(self.dm, "batch_size", 1024),
            num_workers=0,     # probe-only, in-memory dataset
            shuffle=False,
        ))

    def _cap_loader(self, loader):
        """First ``probe_max_batches`` batches of ``loader`` (no cap = all)."""
        n = self.struct_probe_max_batches
        if n is None:
            return loader
        from itertools import islice
        return list(islice(iter(loader), n))

    def _measure_structure_monitor(self, pl_module: pl.LightningModule) -> Optional[float]:
        """Reconstruction MSE of the structure-phase drift probe.

        Measured under ``probe_mode`` (default: the structure-phase forward,
        which sees order/gate changes) on the deterministic ``probe_split``
        loader.  Returns None only when the module has no
        ``reconstruction_mse`` (unit-test fakes); a module that HAS the probe
        but no loader is a configuration error and raises.
        """
        measure = getattr(pl_module, "reconstruction_mse", None)
        if not callable(measure):
            return None
        loader = self._structure_monitor_loader()
        if loader is None:
            raise RuntimeError(
                "[adaptive] structure drift probe has no data loader: the "
                "controller needs the datamodule (probe_split="
                f"{self.struct_probe_split!r}).")
        value = float(measure(loader, gate_mode=self.struct_probe_mode))
        if not np.isfinite(value):
            raise RuntimeError(f"[adaptive] structure drift probe returned {value}.")
        return value

    def _verify_phase_contract(
        self,
        pl_module: pl.LightningModule,
        phase: str,
        split_key: Optional[str],
        struct_params: List[torch.nn.Parameter],
        recon_params: List[torch.nn.Parameter],
        resume: bool = False,
    ) -> None:
        """Hard readiness check: the phase must not start half-configured."""
        # 1. Split selection happened and matches the request.
        if self.cross_fitting and phase in ("reconstruct", "structure", "joint"):
            if split_key is None or self.stage_splits.get(split_key) is None:
                raise RuntimeError(
                    f"[adaptive] phase '{phase}' requires cross-fit split "
                    f"'{split_key}', but it is not registered."
                )
            if self._active_split_key != split_key:
                raise RuntimeError(
                    f"[adaptive] datamodule split mismatch for phase '{phase}': "
                    f"expected '{split_key}', active '{self._active_split_key}'."
                )
            if hasattr(self.dm, "active_phase"):
                dm_active = getattr(self.dm, "active_phase")
                if dm_active != split_key:
                    raise RuntimeError(
                        f"[adaptive] datamodule active split mismatch for phase "
                        f"'{phase}': expected '{split_key}', datamodule reports "
                        f"'{dm_active}'."
                    )
            xfit_a = getattr(self.dm, "_xfit_ds_a", None)
            if xfit_a is not None and getattr(xfit_a, "dataset", None) is not getattr(self.dm, "train_ds", None):
                raise RuntimeError(
                    "[adaptive] HSIC cross-fit folds are stale: they do not "
                    "belong to the active train_ds.  The datamodule must "
                    "recompute them on split changes."
                )

        # 2. Parameter-group trainability matches the phase's gradient flow
        # (phase type, fixed groups, 'all' detaches).
        want = self._phase_trainable(pl_module, phase, self._phase_flow(pl_module, phase),
                                     struct_params, recon_params)
        for group, params in (("structural", struct_params),
                              ("reconstruction", recon_params)):
            if any(p.requires_grad != (id(p) in want) for p in params):
                raise RuntimeError(
                    f"[adaptive] {group} params trainability mismatch at '{phase}' entry.")

        # 3. Gate mode matches the phase spec on every gated module.
        want_dense, want_eval = self._dense_gate_expected(phase)
        for mod in pl_module.modules():
            if hasattr(mod, "set_dense_gate_mode"):
                if (bool(getattr(mod, "_dense_gate_active", False)) != want_dense
                        or bool(getattr(mod, "_dense_gate_eval", False)) != want_eval):
                    raise RuntimeError(
                        f"[adaptive] dense-gate mismatch at '{phase}' entry: "
                        f"expected (train={want_dense}, eval={want_eval}), got "
                        f"({getattr(mod, '_dense_gate_active', None)}, "
                        f"{getattr(mod, '_dense_gate_eval', None)})."
                    )

        # 4. Joint side loader: with cross-fitting the HSIC residual must be
        # on the split DISJOINT from the one the Lightning loader serves.
        if phase == "joint" and self.cross_fitting:
            if (self._joint_struct_key is None
                    or self._joint_struct_key == self._active_split_key):
                raise RuntimeError(
                    "[adaptive] joint phase requires the structure side loader "
                    "on the split disjoint from the reconstruction split.")

        # 5. Structure drift baseline exists when the probe is available
        # (fresh entries only: on resume it is restored from the checkpoint).
        if (phase == "structure" and not resume
                and hasattr(pl_module, "reconstruction_mse")):
            if self._phase_entry_monitor is None or not np.isfinite(self._phase_entry_monitor):
                raise RuntimeError(
                    "[adaptive] structure phase requires a finite "
                    "reconstruction-drift baseline before training starts."
                )



    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------
    # Runtime state persisted in Lightning checkpoints (pause/resume support).
    _STATE_KEYS = (
        "current_phase", "_phase_start_epoch", "_phase_best", "_phase_entry_monitor",
        "_plateau_counter", "_drop_counter", "_hsic_best", "_hsic_plateau_counter",
        "_hsic_entry", "_hsic_drop_counter",
        "_cycle_count", "_phase_index", "_struct_phase_count", "_l0_base",
        "_l0_active", "_kappa_base", "_kappa_active", "_hsic_run_best",
        "_hsic_stall_cycles", "_hsic_phase_best_gate", "_active_split_key",
        "_order_tau_init", "_order_noise_init", "transitions", "phase_rows",
        "_stage_idx", "_stopped", "_base_lambdas", "_struct_entry_count",
        "_joint_recon_best", "_joint_recon_counter",
        "_order_tau_latched", "order_tau_anneal_start", "order_tau_anneal_end",
        "_struct_gate_offset_start", "_p_random_start",
    )

    def state_dict(self) -> Dict[str, Any]:
        return {key: copy.deepcopy(getattr(self, key)) for key in self._STATE_KEYS}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._restored_state = dict(state_dict)
        for key, value in state_dict.items():
            setattr(self, key, value)

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        # Apply the initial phase after optimizers exist and after the module's
        # own on_fit_start (which honours config freeze flags - left False here).
        restored = getattr(self, "_restored_state", None)
        # G_S temperature of the starting epoch (also on resume).
        self._update_struct_gate_tau(int(trainer.current_epoch), pl_module, log=False)
        if restored is None:
            # Logit reset after the warm start, before the first phase.
            self._reset_struct_gate_logits(pl_module)
            self._apply_phase(trainer, pl_module, self.start_phase)
            self._update_struct_gate_offset(int(trainer.current_epoch), pl_module, log=False)
            return
        # Resumed from a checkpoint: re-apply the active phase SETTINGS
        # (freezing, lambdas, split, model stage) WITHOUT the one-off entry
        # actions, then restore the counters/trackers _apply_phase resets.
        self._apply_phase(trainer, pl_module, restored["current_phase"], resume=True)
        for key, value in restored.items():
            setattr(self, key, value)
        self._restored_state = None
        # Schedules latched before the pause: re-apply with the restored latches.
        self._update_struct_gate_offset(int(trainer.current_epoch), pl_module, log=False)
        self._update_p_random(int(trainer.current_epoch), pl_module)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Record the last phase when the run ends on the global epoch budget.

        Without this the phase active at ``max_epochs`` never gets a
        transition record (no row, no DAG diagnostics, no checkpoint).
        """
        if self._stopped or trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        val = metrics.get(self.monitor)
        monitor_val = float(val) if val is not None else float("nan")
        self._record_transition(
            trainer, pl_module, "global_budget",
            from_phase=self.current_phase, to_phase="stop",
            monitor_val=monitor_val,
        )
        self._stopped = True

    def _capture_dag(self, trainer, pl_module, label: str) -> Dict[str, Any]:
        """Capture the score margin at a phase switch (train mode preserved)."""
        result: Dict[str, Any] = {
            "phase": self.current_phase,
            "phase_index": self._phase_index,
            "epoch": trainer.current_epoch,
            "label": label,
        }
        if not self.eval_dag:
            return result

        was_training = pl_module.training
        try:
            margin = _compute_score_margin(pl_module, self.config, self.data_dir)
            result["score_margin_cross"] = margin.get("cross")
            result["score_margin_self"] = margin.get("self")
        finally:
            if was_training:
                pl_module.train()
        return result

    def _record_transition(self, trainer, pl_module, reason: str,
                           from_phase: str, to_phase: str, monitor_val: float) -> None:
        diag = self._capture_dag(trainer, pl_module, label=f"end_{from_phase}")
        ckpt_path = self.out_dir / (
            f"phase_{self._phase_index:02d}_{from_phase}_end.ckpt"
        )
        try:
            trainer.save_checkpoint(str(ckpt_path))
        except Exception as exc:
            logger.warning(f"PhaseController: failed to save checkpoint: {exc}")

        record = {
            "phase_index": self._phase_index,
            "from_phase": from_phase,
            "to_phase": to_phase,
            "reason": reason,
            "global_epoch": trainer.current_epoch,
            "phase_epochs": trainer.current_epoch - self._phase_start_epoch + 1,
            "monitor": self.monitor,
            "monitor_value": float(monitor_val),
            "phase_best": (None if self._phase_best == float("inf")
                           else float(self._phase_best)),
            "checkpoint": str(ckpt_path),
            # Cross-fit subset the ENDING phase actually trained on (equals the
            # phase name unless swap_splits exchanged the subsets this cycle;
            # None when cross-fitting is disabled).
            "train_split": self._active_split_key,
            "dag_diagnostics": diag,
        }
        self.transitions.append(record)
        self.phase_rows.append({
            "phase_index": self._phase_index,
            "phase": from_phase,
            "end_reason": reason,
            "global_epoch_end": trainer.current_epoch,
            "phase_epochs": record["phase_epochs"],
            f"end_{self.monitor}": float(monitor_val),
            "train_split": self._active_split_key,
            **{f"dag_{k}": v for k, v in diag.items()
               if k not in ("phase", "phase_index", "epoch", "label")},
        })

        if not self.cluster:
            # Structure exits are driven by the drift probe (train-split MSE
            # under the structural forward), not by the validation monitor:
            # print the value under its own name next to the monitor.
            mon = (getattr(trainer, "callback_metrics", None) or {}).get(self.monitor)
            mon_txt = f"{float(mon):.5f}" if mon is not None else "n/a"
            if from_phase == "structure" and self._phase_entry_monitor is not None:
                extra = f" | struct_probe_mse={monitor_val:.5f}"
            else:
                extra = ""
            print(f"  [adaptive] transition ({reason}): {from_phase} -> {to_phase} "
                  f"| {self.monitor}={mon_txt}{extra}")


    def _final_boundary_reached(self, trainer: pl.Trainer) -> bool:
        """True once the alternating schedule's epoch budget is exhausted.

        The final phase is APPENDED on top of ``total_epoch_budget``
        (``Trainer.max_epochs = total_epoch_budget + final_max_epochs``), so
        the alternating schedule owns epochs ``0 .. max_epochs -
        final_max_epochs - 1`` (0-based).  Switching at the validation
        boundary of the last owned epoch hands every remaining epoch to the
        final phase.  With sparse validation (``check_val_every_n_epoch > 1``)
        the switch fires at the first validation epoch past the boundary.
        """
        max_epochs = getattr(trainer, "max_epochs", None)
        if max_epochs is None:
            return False
        alternating_budget = int(max_epochs) - self.final_max_epochs
        return trainer.current_epoch >= alternating_budget - 1

    def _advance_stage(self, trainer: pl.Trainer, pl_module: pl.LightningModule,
                       reason: str, monitor_val: float,
                       target_stage: Optional[str] = None) -> None:
        """Leave the active stage and enter the next one of ``schedule``.

        ``target_stage`` jumps to a specific later stage (used by the
        global-budget switch to ``final_reconstruct``).  When no stage is left
        the transition is recorded with ``to_phase='stop'`` and the trainer
        stops.
        """
        # The active stage is derived from the active phase (reconstruct /
        # structure belong to ``alternate``), so it can never go stale.
        stage = ("alternate" if self.current_phase in ("reconstruct", "structure")
                 else self.current_phase)
        cur = self.schedule.index(stage) if stage in self.schedule else self._stage_idx
        if target_stage is not None:
            nxt = self.schedule.index(target_stage)
        else:
            nxt = cur + 1
        if nxt >= len(self.schedule):
            self._record_transition(
                trainer, pl_module, reason, from_phase=self.current_phase,
                to_phase="stop", monitor_val=monitor_val,
            )
            self._phase_index += 1
            self._stopped = True
            trainer.should_stop = True
            if not self.cluster:
                print(f"  [adaptive] schedule complete ({reason}) - stopping.")
            return
        phase = _first_phase(self.schedule[nxt], self.alternate_start)
        self._record_transition(
            trainer, pl_module, reason, from_phase=self.current_phase,
            to_phase=phase, monitor_val=monitor_val,
        )
        self._phase_index += 1
        self._stage_idx = nxt
        self._apply_phase(trainer, pl_module, phase)

    def _joint_step(self, trainer: pl.Trainer, pl_module: pl.LightningModule,
                    current: float, phase_epochs: int) -> None:
        """Exit triggers of the joint phase (no reconstruction-drift trigger:
        the regressor keeps adapting, so its drift is not a staleness signal).

        Exits on an HSIC plateau (``hsic_patience``), a reconstruction-monitor
        plateau (``recon_patience``; both 0 = off), or the ``max_epochs`` cap.
        Plateau exits are suppressed before ``min_epochs``.
        """
        metrics = trainer.callback_metrics
        hsic_ready = False
        hsic_val = metrics.get(self.struct_hsic_monitor)
        if self.joint_hsic_patience > 0 and hsic_val is not None:
            h = float(hsic_val)
            if np.isfinite(h):
                if _improved(h, self._hsic_best, self.joint_hsic_min_delta):
                    self._hsic_best = h
                    self._hsic_plateau_counter = 0
                else:
                    self._hsic_best = min(self._hsic_best, h)
                    self._hsic_plateau_counter += 1
                hsic_ready = self._hsic_plateau_counter >= self.joint_hsic_patience
        recon_ready = False
        if self.joint_recon_patience > 0:
            if _improved(current, self._joint_recon_best, self.joint_recon_min_delta):
                self._joint_recon_best = current
                self._joint_recon_counter = 0
            else:
                self._joint_recon_best = min(self._joint_recon_best, current)
                self._joint_recon_counter += 1
            recon_ready = self._joint_recon_counter >= self.joint_recon_patience
        if np.isfinite(self._joint_recon_best):
            self._phase_best = self._joint_recon_best
        pl_module.log("adaptive_hsic_plateau", float(self._hsic_plateau_counter),
                      on_step=False, on_epoch=True)

        floor = phase_epochs >= self.joint_min_epochs
        if hsic_ready and floor:
            reason = "joint_hsic_plateau"
        elif recon_ready and floor:
            reason = "joint_recon_plateau"
        elif phase_epochs >= self.joint_max_epochs:
            reason = "joint_budget"
        elif (self.joint_tau_guard is not None
              and self._order_tau_current is not None
              and self._order_tau_current < self.joint_tau_guard):
            reason = "joint_tau_guard"
        else:
            return
        self._advance_stage(trainer, pl_module, reason, current)

    def on_validation_epoch_end(self, trainer: pl.Trainer,
                                pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking or self._stopped:
            return

        metrics = trainer.callback_metrics
        if self.monitor not in metrics:
            return
        current = float(metrics[self.monitor])
        if not np.isfinite(current):
            return

        phase_epochs = trainer.current_epoch - self._phase_start_epoch + 1

        # Log the active stage as numeric CSV metrics so the phase can be
        # aligned with the loss curves (0 = reconstruct, 1 = structure).
        pl_module.log(
            "adaptive_phase",
            float(_PHASE_CODE.get(self.current_phase, -1)),
            on_step=False, on_epoch=True,
        )
        pl_module.log(
            "adaptive_phase_epochs", float(phase_epochs),
            on_step=False, on_epoch=True,
        )
        pl_module.log(
            "adaptive_cycle", float(self._cycle_count),
            on_step=False, on_epoch=True,
        )

        # ---------- Prior-softmax gain ramp (phase-agnostic) ----------
        # lambda ramps 0 -> gain_lambda_final over the alternating schedule,
        # driven by the global epoch: the gate's role morphs from the
        # multiplicative weight to the softmax support while the trainer keeps
        # alternating reconstruct <-> structure.  Runs in EVERY phase (and in
        # the optional final phase), before the phase dispatch.
        self._update_gain_lambda(trainer, pl_module)

        # Order-factorized temperature anneal (phase-agnostic, global epoch).
        self._update_order_temperature(trainer, pl_module)
        # G_S temperature for the NEXT epoch (global epoch, phase-agnostic).
        self._update_struct_gate_tau(int(trainer.current_epoch) + 1, pl_module)
        # G_S offset and guided p_random for the NEXT epoch.  A phase
        # switch below re-applies p_random through _apply_phase.
        self._update_struct_gate_offset(int(trainer.current_epoch) + 1, pl_module)
        self._update_p_random(int(trainer.current_epoch) + 1, pl_module)

        # BKD anneal progress (run-level mean over all BKD modules; no-op
        # unless the run manages per-phase BKD).
        self._log_bkd_p(pl_module)

        # ---------- Final reconstruction-only phase: entry trigger ----------
        # The alternating schedule owns the first ``total_epoch_budget`` epochs;
        # the optional final phase is appended on top of them.  Switch to it at
        # the first validation boundary on/after the alternating budget is
        # exhausted, from whichever phase is currently active.
        if (
            self.final_enabled
            and self.current_phase != "final_reconstruct"
            and self._final_boundary_reached(trainer)
        ):
            self._advance_stage(trainer, pl_module, "alternating_budget",
                                current, target_stage="final_reconstruct")
            return

        # ---------- Warmup phase: fixed budget -> next stage ---------------
        # The cosine BKD curriculum must run to completion, so the ONLY exit
        # is the epoch budget (no plateau early-exit).
        if self.current_phase == "warmup":
            for mod in pl_module.modules():
                if getattr(mod, "last_open_gate_c", None) is not None:
                    pl_module.log("open_gate_c", float(mod.last_open_gate_c),
                                  on_step=False, on_epoch=True)
                    break
            if self.warmup_plateau_patience > 0:
                if _improved(current, self._phase_best,
                             self.warmup_plateau_min_delta):
                    self._phase_best = current
                    self._plateau_counter = 0
                else:
                    self._plateau_counter += 1
            if phase_epochs >= self.warmup_max_epochs:
                self._advance_stage(trainer, pl_module, "warmup_budget", current)
            elif (self.warmup_plateau_patience > 0
                  and phase_epochs >= self.warmup_min_epochs
                  and self._plateau_counter >= self.warmup_plateau_patience):
                self._advance_stage(trainer, pl_module, "warmup_plateau", current)
            return

        # ---------- Joint phase: HSIC / recon plateau / budget -------------
        if self.current_phase == "joint":
            self._joint_step(trainer, pl_module, current, phase_epochs)
            return

        # ---------------- Reconstruct phase: plateau / budget ----------------
        if self.current_phase == "reconstruct":
            # Relative improvement check (sign-safe additive form: identical
            # to ``best * (1 - min_delta)`` for positive metrics, correct for
            # negative ones such as NLL).  The first epoch (best == inf)
            # always counts as an improvement.
            if not np.isfinite(self._phase_best) or (
                current <= self._phase_best - self.plateau_min_delta * abs(self._phase_best)
            ):
                self._phase_best = current
                self._plateau_counter = 0
            else:
                if current < self._phase_best:
                    self._phase_best = current
                self._plateau_counter += 1

            # Minimum-epoch floor: the plateau early-exit is suppressed until the
            # phase has run at least ``effective_min`` epochs.  The initial warmup
            # reconstruct phase (phase_index 0 with start_phase=reconstruct) uses
            # the larger ``warmup_min_epochs`` floor to guarantee a fully-formed
            # predictor before any structure learning begins.  The ``max_epochs``
            # safety cap always takes precedence over the floor.
            is_warmup = self._phase_index == 0 and self.start_phase == "reconstruct"
            effective_min = (
                self.recon_warmup_min_epochs if is_warmup else self.recon_min_epochs
            )
            min_epochs_reached = phase_epochs >= effective_min

            plateaued = (
                self._plateau_counter >= self.plateau_patience
                and min_epochs_reached
            )
            budget_hit = phase_epochs >= self.recon_max_epochs

            if plateaued or budget_hit:
                reason = "recon_plateau" if plateaued else "recon_budget"

                self._record_transition(
                    trainer, pl_module, reason,
                    from_phase="reconstruct", to_phase="structure",
                    monitor_val=current,
                )
                self._phase_index += 1
                self._apply_phase(trainer, pl_module, "structure")

        # ---------- Structure phase: drift / HSIC plateau / budget ----------
        elif self.current_phase == "structure":
            # Reconstruction-drift probe: reconstruction MSE under
            # ``probe_mode`` (default: the structure-phase forward, which sees
            # order changes) on the deterministic ``probe_split`` loader,
            # anchored to the baseline measured at phase entry, i.e. on the
            # model the previous phase handed over, BEFORE any structural
            # update.  Fallback (unit-test fakes without the probe): the
            # global validation monitor with a lazy first-epoch anchor.  The
            # additive form is sign-safe (negative metrics such as NLL).
            probe = self._measure_structure_monitor(pl_module)
            if probe is not None:
                current = probe
                pl_module.log(
                    f"adaptive/struct_recon_mse_{self.struct_probe_mode}", float(current),
                    on_step=False, on_epoch=True,
                )
            if self._phase_entry_monitor is None:
                self._phase_entry_monitor = current
            entry = self._phase_entry_monitor
            pl_module.log(
                "adaptive_phase_entry_monitor", float(entry),
                on_step=False, on_epoch=True,
            )
            if current - entry > self.drop_pct * abs(entry):
                self._drop_counter += 1
            else:
                self._drop_counter = 0

            # HSIC-plateau tracking: watch the structural signal (lower is
            # better) and count consecutive validation epochs without a relative
            # improvement.  Counting is disabled when ``hsic_patience == 0`` or
            # the metric is unavailable / non-finite this epoch.
            hsic_counter_ready = False
            hsic_val = metrics.get(self.struct_hsic_monitor)
            if self.struct_hsic_patience > 0 and hsic_val is not None:
                hsic_current = float(hsic_val)
                if np.isfinite(hsic_current):
                    if _improved(hsic_current, self._hsic_best, self.struct_hsic_min_delta):
                        self._hsic_best = hsic_current
                        self._hsic_plateau_counter = 0
                    else:
                        if hsic_current < self._hsic_best:
                            self._hsic_best = hsic_current
                        self._hsic_plateau_counter += 1
                    hsic_counter_ready = (
                        self._hsic_plateau_counter >= self.struct_hsic_patience
                    )

            pl_module.log(
                "adaptive_hsic_plateau", float(self._hsic_plateau_counter),
                on_step=False, on_epoch=True,
            )

            # HSIC-degradation tracking: the structural objective itself got
            # WORSE than at phase entry (e.g. the order is being pushed away
            # from what the previous phase learned).  Anchor = the monitor's
            # last value before the switch (lazy: first structure epoch when
            # unavailable).  Disabled when hsic_drop_pct is None.
            if self.struct_hsic_drop_pct is not None and hsic_val is not None:
                hsic_current = float(hsic_val)
                if np.isfinite(hsic_current):
                    if self._hsic_entry is None or not np.isfinite(self._hsic_entry):
                        self._hsic_entry = hsic_current
                    rise = hsic_current - self._hsic_entry
                    if rise > self.struct_hsic_drop_pct * abs(self._hsic_entry):
                        self._hsic_drop_counter += 1
                    else:
                        self._hsic_drop_counter = 0
                pl_module.log("adaptive_hsic_entry", float(self._hsic_entry),
                              on_step=False, on_epoch=True)
                pl_module.log("adaptive_hsic_drop", float(self._hsic_drop_counter),
                              on_step=False, on_epoch=True)
            hsic_degraded = (
                self.struct_hsic_drop_pct is not None
                and self._hsic_drop_counter >= self.struct_hsic_drop_patience
            )

            # HSIC-progress gates: track the phase-best HSIC whenever the
            # metric is available (the gates' progress signal), INDEPENDENT of
            # the plateau early-exit counters (which are disabled at
            # ``hsic_patience == 0``), and expose the gate states as CSV
            # metrics so post-mortems can see when each regularizer was armed.
            if (self.l0_gate_on_hsic or self.kappa_gate_on_hsic) and hsic_val is not None:
                hsic_current = float(hsic_val)
                if np.isfinite(hsic_current):
                    self._hsic_phase_best_gate = min(
                        self._hsic_phase_best_gate, hsic_current
                    )
            pl_module.log(
                "adaptive_l0_active", float(self._l0_active),
                on_step=False, on_epoch=True,
            )
            if self.kappa_gate_on_hsic:
                pl_module.log(
                    "adaptive_kappa_active", float(self._kappa_active),
                    on_step=False, on_epoch=True,
                )

            # Per-trigger floors: drift and HSIC-plateau exits can have
            # different minimum runtimes.  The counters keep accumulating
            # during the floor window, so a pending exit fires the moment its
            # floor clears.  The ``max_epochs`` safety cap always takes
            # precedence over the floors.
            drift_min_reached = phase_epochs >= self.struct_drift_min_epochs
            hsic_min_reached = phase_epochs >= self.struct_hsic_min_epochs

            dropped = (
                self._drop_counter >= self.drop_patience and drift_min_reached
            )
            hsic_plateaued = hsic_counter_ready and hsic_min_reached
            # The HSIC-degradation exit shares the drift floor (both are
            # "this phase is doing damage" exits).
            hsic_degraded = hsic_degraded and drift_min_reached
            budget_hit = phase_epochs >= self.struct_max_epochs


            if dropped or hsic_degraded or hsic_plateaued or budget_hit:
                # Reason precedence: a stale predictor (recon drift) first,
                # then a WORSENING structural objective, then a stalled one
                # (HSIC plateau), then the safety cap.
                if dropped:
                    reason = "struct_recon_drift"
                elif hsic_degraded:
                    reason = "struct_hsic_drift"
                elif hsic_plateaued:
                    reason = "struct_hsic_plateau"
                else:
                    reason = "struct_budget"
                self._cycle_count += 1

                # HSIC-progress gates: score this structure phase against the
                # RUN-best HSIC.  An improvement re-arms BOTH gates; otherwise
                # the shared stall counter increments and each gate closes at
                # its own patience (the regularizer is disarmed from the NEXT
                # structure phase on, in ``_gated_struct_cfg``).  The
                # improvement threshold is the smallest min_delta of the
                # enabled gates (the progress signal is shared).
                if self.l0_gate_on_hsic or self.kappa_gate_on_hsic:
                    gate_min_delta = min(
                        d for on, d in (
                            (self.l0_gate_on_hsic, self.l0_gate_min_delta),
                            (self.kappa_gate_on_hsic, self.kappa_gate_min_delta),
                        ) if on
                    )
                    phase_best = self._hsic_phase_best_gate
                    if np.isfinite(phase_best):
                        if phase_best <= self._hsic_run_best * (1.0 - gate_min_delta):
                            self._hsic_run_best = phase_best
                            self._hsic_stall_cycles = 0
                            if not self._l0_active or not self._kappa_active:
                                logger.info(
                                    "[adaptive] HSIC-progress gates RE-ARMED: "
                                    "%s improved to %.6g (new run best).",
                                    self.struct_hsic_monitor, phase_best,
                                )
                            self._l0_active = True
                            self._kappa_active = True
                        else:
                            self._hsic_stall_cycles += 1
                            if self._hsic_stall_cycles >= self.l0_gate_patience:
                                self._l0_active = False
                            if self._hsic_stall_cycles >= self.kappa_gate_patience:
                                self._kappa_active = False


                # Optional safety guard: stop only when an explicit max_cycles is
                # configured and has been reached.  When ``max_cycles is None``
                # (default) the run is bounded solely by ``total_epoch_budget``
                # (Trainer max_epochs) - i.e. it does as many cycles as fit.
                if self.max_cycles is not None and self._cycle_count >= self.max_cycles:
                    # Leave the alternate stage: the next scheduled stage
                    # (e.g. final_reconstruct, whose own cap guarantees
                    # termination) or stop when none is left.
                    if not self.cluster:
                        print(f"  [adaptive] max_cycles={self.max_cycles} reached.")
                    self._advance_stage(trainer, pl_module, f"{reason}_final", current)
                    return

                self._record_transition(
                    trainer, pl_module, reason,
                    from_phase="structure", to_phase="reconstruct",
                    monitor_val=current,
                )
                self._phase_index += 1
                self._apply_phase(trainer, pl_module, "reconstruct")

        # --------- Final reconstruction-only phase: plateau / budget ---------
        elif self.current_phase == "final_reconstruct":
            # Same rate-of-improvement plateau logic as the reconstruct phase,
            # with the final block's own patience / min_delta (which fall back
            # to the reconstruct values) and its own min-epoch floor.  The
            # ``max_epochs`` cap always takes precedence over the floor.
            if not np.isfinite(self._phase_best) or (
                current <= self._phase_best - self.final_plateau_min_delta * abs(self._phase_best)
            ):
                self._phase_best = current
                self._plateau_counter = 0
            else:
                if current < self._phase_best:
                    self._phase_best = current
                self._plateau_counter += 1

            min_epochs_reached = phase_epochs >= self.final_min_epochs
            plateaued = (
                self._plateau_counter >= self.final_plateau_patience
                and min_epochs_reached
            )
            budget_hit = phase_epochs >= self.final_max_epochs

            if plateaued or budget_hit:
                reason = (
                    "final_recon_plateau" if plateaued else "final_recon_budget"
                )
                self._advance_stage(trainer, pl_module, reason, current)
                return


# =============================================================================
# OUTPUT-LAYOUT HELPERS (evaluation-suite compatibility)
# =============================================================================

def _save_config_snapshot(config: dict, save_dir: str) -> Optional[str]:
    """
    Persist the *resolved* run config as ``<save_dir>/config.yaml``.

    The evaluation suite (``eval_attention_scores`` / ``eval_interventions``)
    locates the experiment config by globbing ``config*.yaml`` in the experiment
    root and taking the first hit.  A run launched through the CLI already has a
    hand-written ``config_*.yaml`` there; the sweeper writes ``config.yaml``
    before training.  In both cases a file exists and we must NOT add a second
    candidate (it would make the "first hit" ambiguous), so this is a no-op then.

    When nothing is present (e.g. ``save_dir`` is a fresh scratch directory), we
    write the *resolved* config - sequence lengths populated from the dataset,
    ``k_fold=1`` and the adaptive epoch budget applied - so the run is
    self-describing for offline evaluation.

    Returns the path written, or ``None`` when a config was already present.
    """
    existing = glob.glob(str(Path(save_dir) / "config*.yaml"))
    if existing:
        return None

    config_path = Path(save_dir) / "config.yaml"
    try:
        cfg = OmegaConf.create(_to_plain_container(config))
        OmegaConf.save(config=cfg, f=str(config_path), resolve=True)
    except Exception as exc:
        logger.warning(
            "adaptive_trainer: failed to write config snapshot to %s: %s",
            config_path, exc,
        )
        return None
    return str(config_path)


def _write_kfold_summary(save_dir: str, fold_metrics: dict) -> None:
    """
    Write ``<save_dir>/kfold_summary.json`` for the single adaptive fold.

    The default evaluation suite maintains this file
    (``fix_kfold_summary`` / ``enrich_kfold_summary``) and the experiments
    manifest reads its aggregated statistics.  ``trainer()`` produces it via
    ``KFoldResultsTracker``; the adaptive run does the same for its one fold so
    both trainers leave an identical artefact set behind.

    ``fold_metrics`` is copied before the private ``_best_checkpoint_path`` key
    is popped, so the caller's dict (used for the adaptive summary JSON) is left
    untouched.
    """
    metrics = dict(fold_metrics)
    best_ckpt_path = metrics.pop("_best_checkpoint_path", None)
    try:
        tracker = KFoldResultsTracker(str(save_dir), k_folds=1)
        tracker.add_fold_result(0, metrics, best_ckpt_path)
    except Exception as exc:
        logger.warning("adaptive_trainer: failed to write kfold_summary.json: %s", exc)


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

def adaptive_trainer(
    config: dict,
    data_dir: str,
    save_dir: str,
    cluster: bool,
    experiment_tag: str = "NA",
    debug: bool = False,
    best: bool = False,
    extra_callbacks: Optional[List] = None,
    resume_ckpt: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """
    Adaptive alternating trainer: metric-driven Structure/Reconstruct schedule.

    Runs a single in-memory ``pl.Trainer.fit()`` with a :class:`PhaseController`
    callback that switches phases based on ``config['adaptive_training']``.

    Args:
        config:          Full configuration dict (``adaptive_training`` required,
                         ``training.use_gradient_routing`` must be True).
        data_dir:        Root data directory.
        save_dir:        Parent save directory.  Training output goes directly
                         under ``<save_dir>/k_0/`` (same layout as ``trainer()``)
                         and phase-transition checkpoints under
                         ``<save_dir>/stage_checkpoints/``.
        cluster:         Suppress progress bar / use 1-GPU mode.
        experiment_tag:  Passed to ``train_single_fold`` for the run manifest.
        debug:           Enable anomaly detection, memory logger, etc.
        best:            If True, collect best-checkpoint metrics.
        extra_callbacks: Optional callbacks added after the PhaseController
                         (e.g. euler_funs pause/resume checkpointing).
        resume_ckpt:     Optional full-state checkpoint to resume from; the
                         PhaseController state is restored from it and the
                         dropout pre-flight is skipped (its choice is reused).

    Returns:
        pd.DataFrame: One row per completed phase with end metrics and DAG
        diagnostics.
    """
    # CuBLAS deterministic workspace: the main run's train_single_fold uses
    # pl.Trainer(deterministic=True) (torch.use_deterministic_algorithms), and
    # on CUDA >= 10.2 every CuBLAS GEMM then requires a fixed workspace via
    # this env var.  Set it at the very top: the optional dropout-selection
    # pre-flight below already initializes CuBLAS in this process, so the var
    # must be present before ANY GEMM, not just before train_single_fold.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    from causaliT.training.trainer import (
        get_dataloader,
        _make_fold_splits,
        create_model_instance,
        train_single_fold,
        _run_post_training_evaluations,
        resolve_seeds,
    )
    from causaliT.training.core.config_utils import populate_seq_lengths_from_dataset
    from causaliT.training.core.experiment_control import update_config

    ad_cfg = _to_plain_container(config.get("adaptive_training", {})) or {}
    if not ad_cfg:
        raise ValueError(
            "config['adaptive_training'] is empty or missing. Define the "
            "adaptive schedule block (see module docstring)."
        )

    # Resolve multiplier-derived fields (experiment.d_ff / d_qk) so configs with
    # ``d_ff: null`` / ``d_qk: null`` also work when adaptive_trainer is called
    # directly (the sweeper and the CLI's find_yml_files already do this; the
    # call is idempotent - it only fills nulls).
    config = update_config(config)

    if not config["training"].get("use_gradient_routing", False):
        raise ValueError(
            "adaptive_trainer requires training.use_gradient_routing=True so "
            "that structural/reconstruction parameter groups can be frozen "
            "independently. Enable it in the config."
        )

    # Model seed (weight init) and data seed (splits) are resolved separately;
    # data_seed defaults to seed, so legacy configs are unaffected.  The DAG
    # sweep pins data_seed to the DAG seed so the split stays FIXED while the
    # model seed varies -> per-edge stability across initializations.
    seed, data_seed = resolve_seeds(config)
    seed_everything(seed)
    torch.set_float32_matmul_precision("high")

    config = populate_seq_lengths_from_dataset(config, data_dir)

    # --- Shared data module and fold splits (single fold) ---
    dm = get_dataloader(config, data_dir, cluster, data_seed)
    dm.prepare_data()

    # Force single-fold behaviour for the adaptive run.
    config = copy.deepcopy(config)
    config["training"]["k_fold"] = 1
    fold_splits, test_idx, train_val_idx = _make_fold_splits(
        config, dm, data_seed, data_dir=data_dir
    )
    train_local_idx, val_local_idx = fold_splits[0]

    # --- Global epoch budget -> pl.Trainer max_epochs ---
    total_budget = int(ad_cfg.get("total_epoch_budget",
                                  config["training"].get("max_epochs", 800)))

    # Optional final reconstruction-only phase: its epochs are APPENDED on top
    # of the alternating budget, so the alternating schedule keeps all
    # ``total_budget`` epochs and the refinement runs afterwards (structure
    # frozen, cross-fit split off -> full training set).
    final_cfg = _to_plain_container(ad_cfg.get("final_reconstruct", {})) or {}
    final_max_epochs = int(final_cfg.get("max_epochs", 100))
    # The declarative schedule decides which stages run (legacy keys are
    # translated by resolve_schedule).
    schedule = resolve_schedule(ad_cfg)
    final_enabled = "final_reconstruct" in schedule
    if final_enabled:
        config["training"]["max_epochs"] = total_budget + final_max_epochs
    else:
        config["training"]["max_epochs"] = total_budget
    if config["training"].get("save_ckpt_every_n_epochs") is None:
        config["training"]["save_ckpt_every_n_epochs"] = (
            config["training"]["max_epochs"]
        )

    # Training output goes straight into save_dir (train_single_fold appends the
    # ``k_{fold}`` subfolder), matching the layout produced by ``trainer()``.
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Optional warm-start (weights only)
    starting_ckpt: Optional[str] = _to_plain_container(
        ad_cfg.get("starting_checkpoint", None)
    )

    # --- Cross-fitting (optional) --------------------------------------------
    # When ``data_split_ratio`` is set (in the open interval (0, 1)), partition
    # the fold's training indices into two disjoint subsets: the reconstruct
    # phase trains on ``recon`` and the structure phase on ``struct`` (DML/DARTS
    # honest cross-fit - residual-HSIC is out-of-sample w.r.t. the reconstruction
    # fit).  ``None`` / out-of-range disables it (both phases use the full set).
    data_split_ratio = ad_cfg.get("data_split_ratio", None)
    stage_splits: Optional[Dict[str, np.ndarray]] = None
    reload_every_n = 0
    active_split_ratio: Optional[float] = None
    start_phase = _first_phase(schedule[0], _alternate_start(ad_cfg, schedule))
    # Exchange the recon/structure subsets after each completed cycle (the
    # controller validates it against cross-fitting being active).
    swap_splits = bool(ad_cfg.get("swap_splits", False))

    if data_split_ratio is not None and 0.0 < float(data_split_ratio) < 1.0:
        active_split_ratio = float(data_split_ratio)
        recon_idx, struct_idx = _partition_train_indices(
            train_local_idx, active_split_ratio, data_seed
        )

        stage_splits = {"reconstruct": recon_idx, "structure": struct_idx}
        # Final reconstruction-only phase: data split OFF.  Register the FULL
        # fold training indices under the final phase's key so the controller
        # swaps back to the complete training set when the phase starts
        # (train_local_idx still holds the full fold indices here; it is
        # narrowed to the starting phase's subset only below).
        if final_enabled:
            stage_splits["final_reconstruct"] = np.asarray(train_local_idx)
        # The datamodule OWNS the phase->subset mapping; the controller only
        # requests a phase by name (dm.set_active_phase).  val/test are held
        # constant so stage-to-stage metrics stay comparable.
        dm.set_stage_splits(stage_splits, val_idx=val_local_idx, test_idx=test_idx)
        # Start the shared fit on the subset of the starting phase so the first
        # epoch already trains on the correct partition.
        # warmup / joint train the Lightning loader on the reconstruct split.
        start_key = "reconstruct" if start_phase in ("warmup", "joint") else start_phase
        train_local_idx = stage_splits.get(start_key, train_local_idx)
        # Lightning must re-query dm.train_dataloader() after each phase switch,
        # so reload the train dataloader every epoch.  Reloading every epoch
        # respawns the ENTIRE worker pool each epoch: on Windows (spawn) each
        # worker re-imports the package and re-copies the dataset tensors, which
        # crashes the session at the first epoch boundary; on Linux (fork) it is
        # cheaper but still leaks memory over long runs.  The dataset is an
        # in-memory TensorDataset (batches are index-selects on RAM tensors, no
        # I/O to overlap), so workers add pure overhead and no throughput -
        # force single-process loading (num_workers=0) on the reload path.
        # Correct and faster on BOTH Windows and the cluster.
        reload_every_n = 1
        dm.num_workers = 0
        dm.persistent_workers = False


        if not cluster:
            print(
                f"  Cross-fit data splits (ratio={data_split_ratio}): "
                f"reconstruct={len(recon_idx)}, structure={len(struct_idx)}"
                f"{', swapped after each cycle' if swap_splits else ''}"
            )

    # --- Pre-flight dropout selection (optional) -----------------------------
    # Selects the regressor dropout (expressivity control of the neural
    # regressor, whatever its form) by maximizing the query-perturbation
    # sensitivity of the train HSIC after a short reconstruction-only warmup
    # per candidate (see causaliT/training/dropout_selection.py).  The winning
    # dropout is written into the resolved config (so the main model is built
    # with it) and the main run warm-starts from the winner's warmup weights.
    # Pre-flight epochs are selection overhead and do NOT count against
    # total_epoch_budget.
    ds_cfg = _to_plain_container(ad_cfg.get("dropout_selection", {})) or {}
    choice_path = Path(save_dir) / "dropout_selection_choice.json"
    if bool(ds_cfg.get("enabled", False)) and resume_ckpt is not None:
        # Resuming: rebuild the model with the dropout chosen before the pause.
        from causaliT.training.adaptive_utils.dropout_selection import _set_regressor_dropout
        best_dropout = json.loads(choice_path.read_text())["dropout"]
        if best_dropout is not None:
            _set_regressor_dropout(config, best_dropout)
    elif bool(ds_cfg.get("enabled", False)):
        from causaliT.training.adaptive_utils.dropout_selection import (
            run_dropout_selection,
            _set_regressor_dropout,
        )

        best_dropout, winner_ckpt = run_dropout_selection(
            config=config, data_dir=data_dir, dm=dm, save_dir=save_dir,
            cluster=cluster, seed=seed,
        )
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        choice_path.write_text(json.dumps({"dropout": best_dropout}))
        if best_dropout is not None:
            _set_regressor_dropout(config, best_dropout)
            if starting_ckpt is not None:
                logger.warning(
                    "adaptive_trainer: dropout_selection overrides the "
                    "configured starting_checkpoint (%s) with the winner's "
                    "warmup weights (%s).", starting_ckpt, winner_ckpt,
                )
            starting_ckpt = winner_ckpt

    # Calibration-only jobs reuse the normal data/config setup, then stop.
    if bool(ds_cfg.get("stop_after_selection", False)):
        if not bool(ds_cfg.get("enabled", False)):
            raise ValueError("stop_after_selection requires dropout_selection.enabled.")
        if best_dropout is None:
            raise RuntimeError("Calibration-only job did not select a dropout candidate.")
        _save_config_snapshot(config, save_dir)
        logger.info("Dropout calibration complete; skipping adaptive training.")
        return

    # --- Build model once ---
    seed_everything(seed)
    model = create_model_instance(config, data_dir)

    # --- Phase controller ---
    controller = PhaseController(
        config=config, data_dir=data_dir, save_dir=save_dir, cluster=cluster,
        # Always pass the datamodule: the structure drift probe needs a
        # loader even without cross-fitting (cross_fitting is derived from
        # stage_splits, so the split-swap logic stays off in that case).
        dm=dm,
        stage_splits=stage_splits,
        val_local_idx=val_local_idx,
        test_idx=test_idx,
    )


    if not cluster:
        print("\n" + "=" * 70)
        print("ADAPTIVE ALTERNATING TRAINING")
        print(f"  total_epoch_budget : {total_budget}")
        print(f"  schedule           : {' -> '.join(controller.schedule)}")
        print(f"  start_phase        : {controller.start_phase}")
        if "joint" in controller.schedule:
            print(f"  joint              : cap {controller.joint_max_epochs}, "
                  f"hsic patience {controller.joint_hsic_patience}, "
                  f"recon patience {controller.joint_recon_patience}")
        print(f"  monitor            : {controller.monitor}")
        print(f"  structure trigger  : +{controller.drop_pct:.0%} for "
              f"{controller.drop_patience} epochs (cap {controller.struct_max_epochs}); "
              f"probe {controller.struct_probe_mode} on {controller.struct_probe_split}")
        if controller.struct_hsic_drop_pct is not None:
            print(f"  structure HSIC drift: {controller.struct_hsic_monitor} "
                  f"+{controller.struct_hsic_drop_pct:.0%} for "
                  f"{controller.struct_hsic_drop_patience} epochs")
        print(f"  structure floors   : drift_min_epochs {controller.struct_drift_min_epochs}, "
              f"hsic_min_epochs {controller.struct_hsic_min_epochs} "
              f"(per-trigger early-exit floors)")
        if controller.struct_hsic_patience > 0:
            print(f"  structure HSIC exit: {controller.struct_hsic_monitor} "
                  f"plateau patience {controller.struct_hsic_patience}")


        print(f"  reconstruct trigger: plateau patience "
              f"{controller.plateau_patience} (cap {controller.recon_max_epochs})")
        print(f"  reconstruct floor  : min_epochs {controller.recon_min_epochs}, "
              f"warmup_min_epochs {controller.recon_warmup_min_epochs}")
        print(f"  max_cycles         : "
              f"{'unbounded (epoch-budget only)' if controller.max_cycles is None else controller.max_cycles}")
        if controller.final_enabled:
            print(f"  final reconstruct  : +{controller.final_max_epochs} epochs "
                  f"appended (structure frozen, full training set; "
                  f"plateau patience {controller.final_plateau_patience})")


        print("=" * 70)

    # --- Single in-memory fit ---
    fold_metrics = train_single_fold(
        config=config,
        model=model,
        dm=dm,
        fold=0,
        train_local_idx=train_local_idx,
        val_local_idx=val_local_idx,
        test_idx=test_idx,
        train_val_idx=train_val_idx,
        save_dir=str(save_dir),
        trainable_params=0,
        cluster=cluster,
        resume_ckpt=resume_ckpt,
        # Full resume restores weights; warm start applies to fresh runs only.
        warm_start_ckpt=None if resume_ckpt else starting_ckpt,
        experiment_tag=f"{experiment_tag}_adaptive",
        debug=debug,
        best=best,
        extra_callbacks=[controller, *(extra_callbacks or [])],
        reload_dataloaders_every_n_epochs=reload_every_n,
        # data_dir is required for the PeriodicDAGMetrics callback
        # (training.log_dag_metrics): without it the dag/auroc_* columns
        # are silently skipped on the adaptive path.
        data_dir=data_dir,
    )

    # --- Evaluation-suite artefacts --------------------------------------------
    # The default evaluation suite (causaliT/evaluation/eval_funs) expects the
    # standard experiment layout: a ``config*.yaml`` in the experiment root, one
    # ``k_*`` fold folder with checkpoints (produced by train_single_fold) and a
    # ``kfold_summary.json`` it fixes/enriches.  Emit the two root-level files
    # here so an adaptive run is indistinguishable from a ``trainer()`` run as
    # far as evaluation is concerned.
    _write_kfold_summary(save_dir, fold_metrics)
    _save_config_snapshot(config, save_dir)

    # --- Summary JSON ---
    summary = {
        "experiment_tag": experiment_tag,
        "total_epoch_budget": total_budget,
        "start_phase": controller.start_phase,
        "schedule": list(controller.schedule),
        "monitor": controller.monitor,
        "cross_fitting": stage_splits is not None,
        "data_split_ratio": active_split_ratio,
        "swap_splits": controller.swap_splits,
        "n_train_reconstruct": (int(len(stage_splits["reconstruct"]))
                                if stage_splits is not None else None),
        "n_train_structure": (int(len(stage_splits["structure"]))
                              if stage_splits is not None else None),
        "n_transitions": len(controller.transitions),

        "n_cycles": controller._cycle_count,
        "final_reconstruct": {
            "enabled": controller.final_enabled,
            "max_epochs": (controller.final_max_epochs
                           if controller.final_enabled else None),
            "ran": any(r.get("phase") == "final_reconstruct"
                       for r in controller.phase_rows),
        },
        "final_metrics": {
            k: (v.item() if isinstance(v, torch.Tensor) else v)
            for k, v in fold_metrics.items()
        },
        "transitions": controller.transitions,
    }
    summary_path = Path(save_dir) / "adaptive_training_summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)

    if not cluster:
        print("\n" + "=" * 70)
        print("ADAPTIVE TRAINING COMPLETE")
        print(f"  transitions : {len(controller.transitions)}")
        print(f"  cycles      : {controller._cycle_count}")
        print(f"  summary     : {summary_path}")
        print("=" * 70)

    # --- Post-training evaluations --------------------------------------------
    # Same dispatcher (and same failure isolation) as ``trainer()``: WHICH
    # functions run is controlled by ``config['evaluation']['functions']``;
    # ``adaptive_training.run_final_evaluations: false`` skips the step entirely
    # (useful for long sweeps that evaluate all arms in one later pass).
    if bool(ad_cfg.get("run_final_evaluations", True)):
        _run_post_training_evaluations(config, str(save_dir), data_dir)

    df = pd.DataFrame(controller.phase_rows)
    return df


# =============================================================================
# CONVENIENCE WRAPPER
# =============================================================================

def run_adaptive_trainer_from_config(
    config_path: str,
    data_dir: str,
    save_dir: str,
    cluster: bool = False,
    experiment_tag: str = "NA",
) -> pd.DataFrame:
    """Run adaptive alternating training directly from a YAML config path."""
    from omegaconf import OmegaConf

    config = OmegaConf.load(config_path)
    return adaptive_trainer(
        config=config,
        data_dir=data_dir,
        save_dir=save_dir,
        cluster=cluster,
        experiment_tag=experiment_tag,
    )
