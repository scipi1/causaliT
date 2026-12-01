"""
Gradient-GT analysis: is the structural gradient pushing towards the ground truth?

Trainer-free probes of the structural gradient of an ``AttentionSelectorForecaster``
checkpoint, alignment with the GT, and diagnostics of the order dynamics.

Modules:
    probe:          StructuralGradientProbe (gradient, path split + surgery,
                    per-pair loss terms, aggregation / noise / structure overrides)
    gt:             GT adjacency, signed targets, relations, topological order,
                    order rank and pair accuracy
    alignment:      cos(-g, signed GT) overall / cross / self / per node;
                    step_effect (pair-accuracy change along -g)
    pair_terms:     pair_mean vs row_max_rest aggregation of per-pair terms
    diagnostics:    gradient magnitude / G_S saturation, order trades, pair
                    status and flips, node attribution, peak checkpoint selection
    counterfactual: GT-initialised checkpoints (restart training at the GT)
    cache:          save / load of probe results in <run>/eval
    analysis:       GradientGTAnalysis (notebook entry point for a run folder)

Alignment convention: ``cos(-g, t)`` with signed targets ``t``
  * gates (symmetric logits, upper triangle read): +1 adjacent pair, -1 otherwise
  * order scores (larger = earlier): ``#descendants - #ancestors`` per node.
+1 = the descent step moves exactly towards the GT, -1 = exactly away.
"""

from .alignment import gradient_gt_alignment, step_effect
from .analysis import GradientGTAnalysis
from .cache import load_results, save_results
from .counterfactual import build_gt_init_checkpoint, gt_gate_logits, gt_order_scores
from .diagnostics import (flip_rates, gradient_magnitude, node_attribution, order_trades,
                          pair_status, select_peak_checkpoints, trade_summary)
from .gt import (gt_relation, gt_topological_order, load_gt_adjacency, order_rank,
                 pair_accuracy, signed_gt_targets)
from .pair_terms import aggregate_pair_terms
from .probe import StructGradResult, StructuralGradientProbe

__all__ = [
    "GradientGTAnalysis",
    "StructuralGradientProbe", "StructGradResult",
    "load_gt_adjacency", "signed_gt_targets", "gt_relation", "gt_topological_order",
    "order_rank", "pair_accuracy",
    "gradient_gt_alignment", "step_effect",
    "aggregate_pair_terms",
    "gradient_magnitude", "order_trades", "trade_summary", "pair_status", "flip_rates",
    "node_attribution", "select_peak_checkpoints",
    "build_gt_init_checkpoint", "gt_order_scores", "gt_gate_logits",
    "save_results", "load_results",
]
