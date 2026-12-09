"""
OrderFactorizedSelfAttention: variable SELECTION x global causal ORDER.
Design document: ``docs/ideas/ORDER_FACTORIZED_VISION.md``.

Two selectors with distinct roles:

* ``G_R`` (``adaptive_training.recon.gate_opt``: ``gated`` | ``none``): the
  reconstruction MIXING gate, part of the regressor (Hard-Concrete existence
  from the query/key descriptors, reconstruction parameter group).  It is
  applied in EVERY forward; in structure forwards it is DETACHED.  It never
  enters the edge and is never L0-penalized.
* ``G_S`` (``adaptive_training.structure.gate_opt``): the EDGE existence.
  Each architecture only provides ``pi_S = edge_prob()`` = P(edge open):

  - ``none``: 1 off the diagonal (edge = full DAG of the order);
  - ``gated``: ``sigmoid(logits - l0_offset)`` (L0-penalized), with logits
    either free and symmetric (``struct_gate_param="free"``) or directed
    budgeted cosines of a per-child unit query over the orthonormal node
    frame (``struct_gate_param="geometric"``; the only parametrisation that
    supports the transitive correction, ``transitive_cfg``);
  - ``directional_free``: ``D`` with ``D + D^T = 1`` (no L0).

Edge = G_S x order (architecture-independent, ``struct_combine``)::

    P      = Sinkhorn((Theta(r) + s*E) / tau)    # relaxed permutation
    M      = P T P^T                             # M_ij ~ "i before j"
    prob   = pi_S * M                            # P(i -> j)

* ``soft``: one Bernoulli per DIRECTED pair from ``prob``.  Cycles (incl.
  2-cycles) are possible while M is soft; they vanish as tau anneals and M
  hardens (``M_ij + M_ji = 1``).
* ``hard``: ``B * M_hard`` with ``B ~ Bernoulli(pi_S)`` and the step's hard
  permutation; always a DAG.

The applied structural edge is straight-through: ``draw + prob -
prob.detach()``.  Eval: ``(pi_S > thr) * M_hard`` with the noiseless order
(always a DAG).

Stage policy (``set_stage_policy(stage, gate_sampling, order_sampling)``):

* ``stage="recon"``: ``A = G_R * E_R``, ``E_R`` = recon order mask
  (``none`` | ``hard`` | ``soft`` | ``oriented`` | ``random`` | ``guided``),
  never trained here. Random uses a uniform order independent of scores.
  Guided mixes a uniform order (prob. phase-local recon_p_random) with the
  learned edge: with G_S on, the step's sampled G_S x order edge (eval: the
  thresholded edge), i.e. the parent sets the structure stage tests; with
  G_S off, the full learned hard order. Random and guided bypass BKD.
* ``stage="structure"``: ``A = G_R.detach() * E`` with ``E`` the structural
  edge per ``order_sampling``: ``soft`` (= prob), ``hard_st`` (sampled,
  straight-through), ``hard`` (sampled, detached) or ``none`` (= pi_S).
  The edge realises one key subset of the same regressor, as BKD does; no
  BKD is applied.
* ``gate_sampling`` (G_R): ``"hard"`` = straight-through Bernoulli,
  ``"soft"`` = Hard-Concrete sample.
* ``orientation`` (``set_orientation``): ``"anticausal"`` transposes the
  applied edge (selected LATER nodes), used by the anti-causal term.  Noise,
  existence and stored graphs are always the causal ones.

Guided BKD (``bkd_order_guided``): per-pair drop probability ramped from the
uniform rate towards ``p_selected`` / ``p_unselected`` of the structural
edge (``combine=soft``: ``pi_S * M``; ``hard``: the step's sampled edge).

Conventions
===========
Mathematical matrices (``M``, edge) are SOURCE -> TARGET.  The applied
weight, the returned posterior and ``score_tensor_for_sparsity`` use the
codebase layout ROW = CHILD, COL = PARENT, i.e. the transpose.

Noise is GLOBAL: drawn once per gradient step by :meth:`resample` and reused
by every forward in that step.  Eval mode is deterministic.

Gradient-flow cuts (``training.gradient_flow.detach``)
====================================================
:meth:`set_detach_plan` installs ``(group, computation)`` pairs; the
order mask M (group ``order_scores``) and pi_S (group ``struct_gate``) are
detached where each computation consumes them (see
``causaliT.training.core.gradient_flow``):

* ``structural_forward``: the applied structural edge E (hence residuals);
* ``order_loss.weight``: ``_last_M`` / ``_last_pi`` read by the order loss;
* ``l0``: the L0 penalty.

``score_tensor_for_sparsity`` is always the step's hard (detached) edge.
"""

from typing import Dict, Optional

import math

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from causaliT.core.modules.extra_layers import BKDMixin
from causaliT.utils.query_geometry import correct_query, transitive_weights
from causaliT.utils.query_norm import (
    DEFAULT_GATE_GAMMA,
    DEFAULT_GATE_TAU,
    DEFAULT_GATE_ZETA,
)


__all__ = ["OrderFactorizedSelfAttention", "log_sinkhorn", "hard_assignment"]


_STAGES = ("recon", "structure")
_GATE_MODES = ("hard", "soft")
_RECON_GATE_OPTS = ("gated", "none")
_STRUCT_GATE_OPTS = ("gated", "directional_free", "none")
# Parametrisation of the gated G_S (see the class docstring):
#   free:      free symmetric logits (one per unordered pair)
#   geometric: one unit query per child over the node frame (directed,
#              budgeted; the only one supporting the transitive correction)
_STRUCT_GATE_PARAMS = ("free", "geometric")
_TRANSITIVE_KEYS = ("alpha", "delta", "tnorm", "margin", "symmetric")
# G_S x order combination (any G_S architecture):
#   soft: one Bernoulli per DIRECTED pair from pi_S * M (cycles allowed)
#   hard: Bernoulli(pi_S) x hard permutation order (always a DAG)
_COMBINE = ("soft", "hard")
# Order sampling per stage.  "oriented" is the hard order with a dedicated
# Gumbel scale and a per-step orientation (driven by trainer / forecaster).
_ORDER_SAMPLING = {
    "recon": ("none", "hard", "soft", "oriented", "random", "guided"),
    "structure": ("soft", "hard", "hard_st", "none"),
}
_ORIENTATIONS = ("causal", "anticausal")
_R_INITS = ("flat", "random")


def log_sinkhorn(log_alpha: torch.Tensor, n_iters: int) -> torch.Tensor:
    """Log-domain Sinkhorn normalization; returns an approx. doubly stochastic P."""
    for _ in range(int(n_iters)):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=0, keepdim=True)
    return log_alpha.exp()


def hard_assignment(scores: torch.Tensor) -> torch.Tensor:
    """Maximum-weight assignment of a node-by-position matrix (no gradient).

    Returns a permutation matrix, ``P[i, k] = 1`` iff node i is at position k.
    """
    s = scores.detach().cpu().double().numpy()
    rows, cols = linear_sum_assignment(s, maximize=True)
    P = torch.zeros_like(scores)
    P[torch.as_tensor(rows, device=scores.device),
      torch.as_tensor(cols, device=scores.device)] = 1.0
    return P


class OrderFactorizedSelfAttention(BKDMixin, nn.Module):
    """Dual-orientation order-factorized self-attention (see module docstring).

    Contract (mirrors ``GatedSelfAttention``):
    ``forward(query, key, value, mask_miss_k, mask_miss_q, pos, causal_mask,
    hard_mask=None, oracle=False, value_query=None)`` returns
    ``(out, posterior, aux)`` with ``aux = {"entropy", "l0_penalty"}``.

    Args:
        num_nodes: N, number of nodes (square self-attention).
        attention_dropout: Dropout on the applied weights.
        register_entropy: Return the row entropy of the applied weights.
        layer_name: Optional name (diagnostics).
        init_tau: Hard-Concrete existence temperature (beta).
        gamma, zeta: Hard-Concrete stretch bounds (gamma < 0 < 1 < zeta).
        order_noise_scale: Gumbel noise scale on the order scores.
        order_tau: Sinkhorn relaxation temperature (initial value when learnable).
        order_tau_learnable: Learn tau with the structural loss. The
            parameter ``order_log_tau`` (structural group) is log tau; the
            forward uses tau = exp(clamp(log_tau, log min, log max)) with a
            straight-through clamp (the gradient always reaches the
            parameter), so tau stays in [order_tau_min, order_tau_max], Adam
            moves log tau by about lr per step and tau cannot get stuck at a
            bound.  The parameter itself may drift beyond a bound.
        order_tau_min, order_tau_max: Bounds of the learnable tau.
        order_sinkhorn_iters: Sinkhorn sweeps.
        order_r_init: ``"flat"`` (zeros) or ``"random"`` (N(0, 0.01^2)).
        order_existence_threshold: ``pi`` threshold, in (0, 1), for hard
            graph extraction and evaluation.
        recon_gate_opt: ``G_R`` (``adaptive_training.recon.gate_opt``):
            ``"gated"`` (Hard-Concrete mixing gate) or ``"none"``
            (all-ones; queries frozen).
        struct_gate_opt: ``G_S`` architecture
            (``adaptive_training.structure.gate_opt``): ``"gated"``,
            ``"directional_free"`` or ``"none"``.
        struct_att_selector_init_logit: Initial gated ``G_S`` logit
            (``pi_S = sigmoid(logit - l0_offset)``); e.g. 5 keeps G_S
            practically open until it is trained.
        struct_combine: ``G_S`` x order combination, ``"soft"`` or
            ``"hard"`` (``adaptive_training.structure.combine``; see module
            docstring).
        batch_key_dropout*: BKD settings (see ``BKDMixin``); applied in
            reconstruction forwards only, driven per phase by the trainer.
        struct_gate_param: parametrisation of the gated G_S.
            ``"free"`` (default): free symmetric logits (one per unordered
            pair).  ``"geometric"``: one learnable query per child, unit-
            normalised and scored against the FIXED orthonormal node frame
            (the identity basis of R^N), ``logit_ij = M_i F c_ij`` with
            ``c_ij = <u_i, e_j>``, ``M_i = exp(struct_gate_log_scale_i)``.
            The unit norm is a per-child budget (``sum_j c_ij^2 = 1``), so
            raising one parent's cosine lowers the others'.  Directed:
            ``pi_S[j, i]`` (source -> target) is child i's gate on parent j.
            The self-coordinate is masked (the budget spans the N-1
            candidate parents).  Queries start at the CENTROID of the keys
            (cosine 1/sqrt(N-1) on every candidate) and ``F =
            (struct_att_selector_init_logit + l0_offset) * sqrt(N-1)``, so
            every off-diagonal pair starts at the SAME posterior as the free
            gate, whatever the learned order.
        transitive_cfg: geometric only; ``None`` (default, off) or a dict
            with keys ``alpha``, ``delta``, ``tnorm``, ``margin``,
            ``symmetric`` (see ``causaliT.utils.query_geometry``).  Pass 1
            probes the DETACHED noiseless posterior ``pi_S * M_hard``
            (:meth:`structure_posterior`); every edge ``j -> i`` explained by
            a mediator ``j -> k -> i`` has its frame component removed from
            child i's query (``correct_query``), and the re-normalisation
            hands the freed budget to the surviving parents.  Applied in
            every forward, so reconstruction phases regress on the reduced
            parent sets.  Any other G_S parametrisation raises
            ``NotImplementedError`` ("Not supported").
    """

    def __init__(
        self,
        num_nodes: int,
        attention_dropout: float = 0.0,
        register_entropy: bool = False,
        layer_name: Optional[str] = None,
        init_tau: float = DEFAULT_GATE_TAU,
        gamma: float = DEFAULT_GATE_GAMMA,
        zeta: float = DEFAULT_GATE_ZETA,
        order_noise_scale: float = 1.0,
        order_tau: float = 1.0,
        order_tau_learnable: bool = False,
        order_tau_min: float = 0.1,
        order_tau_max: float = 1.0,
        order_tau_parameterization: str = "clamped_exp",
        order_sinkhorn_iters: int = 20,
        order_r_init: str = "flat",
        order_existence_threshold: float = 0.5,
        recon_gate_opt: str = "gated",
        struct_gate_opt: str = "none",
        struct_att_selector_init_logit: float = 2.0,
        struct_combine: str = "hard",
        batch_key_dropout: Optional[float] = None,
        batch_key_dropout_p_final: Optional[float] = None,
        batch_key_dropout_annealing_batches: Optional[int] = None,
        batch_key_dropout_min_keys: int = 0,
        batch_key_dropout_deterministic: bool = False,
        batch_key_dropout_eval: bool = False,
        batch_key_dropout_eval_seed: int = 12345,
        bkd_order_guided: Optional[Dict] = None,
        order_sinkhorn_window: Optional[int] = None,
        struct_gate_param: str = "free",
        transitive_cfg: Optional[Dict] = None,
    ):
        super().__init__()
        N = int(num_nodes)
        if N < 2:
            raise ValueError(f"num_nodes must be >= 2, got {num_nodes}.")
        if not (gamma < 0.0 < zeta and zeta > 1.0):
            raise ValueError(
                f"HardConcrete stretch bounds require gamma < 0 < 1 < zeta, "
                f"got gamma={gamma}, zeta={zeta}."
            )
        if order_noise_scale < 0.0:
            raise ValueError(f"order_noise_scale must be >= 0, got {order_noise_scale}.")
        if order_tau <= 0.0:
            raise ValueError(f"order_tau must be > 0, got {order_tau}.")
        if order_tau_parameterization not in ('clamped_exp', 'softplus'):
            raise ValueError('order_tau_parameterization must be clamped_exp or softplus.')
        self.tau_parameterization = order_tau_parameterization
        if order_tau_learnable and order_tau_parameterization == 'softplus' and not (
                math.isfinite(order_tau) and math.isfinite(order_tau_min)
                and 0 < order_tau_min < order_tau):
            raise ValueError('Softplus requires finite order_tau > order_tau_min > 0.')
        if order_tau_learnable and order_tau_parameterization == 'clamped_exp' and not (0.0 < order_tau_min < order_tau_max
                                        and order_tau_min <= order_tau <= order_tau_max):
            raise ValueError(
                "order_tau_learnable requires 0 < order_tau_min < order_tau_max and "
                "order_tau in [order_tau_min, order_tau_max], got "
                f"min={order_tau_min}, tau={order_tau}, max={order_tau_max}.")
        if int(order_sinkhorn_iters) < 1:
            raise ValueError(f"order_sinkhorn_iters must be >= 1, got {order_sinkhorn_iters}.")
        if order_r_init not in _R_INITS:
            raise ValueError(f"order_r_init must be one of {_R_INITS}, got {order_r_init!r}.")
        if not (0.0 < float(order_existence_threshold) < 1.0):
            raise ValueError(
                f"order_existence_threshold must be in (0, 1), got {order_existence_threshold!r}."
            )
        if recon_gate_opt not in _RECON_GATE_OPTS:
            raise ValueError(
                f"recon gate_opt must be one of {_RECON_GATE_OPTS}, got {recon_gate_opt!r}.")
        if struct_gate_opt not in _STRUCT_GATE_OPTS:
            raise ValueError(
                f"structure gate_opt must be one of {_STRUCT_GATE_OPTS}, got {struct_gate_opt!r}.")
        if struct_combine not in _COMBINE:
            raise ValueError(
                f"structure combine must be one of {_COMBINE}, got {struct_combine!r}.")
        if struct_gate_param not in _STRUCT_GATE_PARAMS:
            raise ValueError(
                f"struct_gate_param must be one of {_STRUCT_GATE_PARAMS}, "
                f"got {struct_gate_param!r}.")
        if struct_gate_param == "geometric" and struct_gate_opt != "gated":
            raise ValueError(
                "struct_gate_param='geometric' requires structure gate_opt='gated' "
                f"(got {struct_gate_opt!r}).")
        if transitive_cfg is not None and struct_gate_param != "geometric":
            raise NotImplementedError(
                "Not supported: the transitive correction requires "
                "struct_gate_param='geometric' (a budgeted query over the "
                f"orthonormal node frame), got struct_gate_param={struct_gate_param!r} "
                f"with structure gate_opt={struct_gate_opt!r}.")
        # Both 'none' is the order-only ablation (graph = full DAG of the order).
        recon_on = recon_gate_opt != "none"
        struct_on = struct_gate_opt != "none"
        self.directional_free = struct_gate_opt == "directional_free"
        self.selector_transition_m = 0.0

        self.num_nodes = N
        self.dropout = nn.Dropout(attention_dropout)
        self.register_entropy = bool(register_entropy)
        self.layer_name = layer_name

        # Hard-Concrete constants (same semantics as GatedSelfAttention).
        self.beta = float(init_tau)
        self.gamma = float(gamma)
        self.zeta = float(zeta)
        self._l0_offset = float(self.beta * math.log(-self.gamma / self.zeta))
        # Deterministic existence offset (plain attribute, as in GSA).
        self.edge_offset = 0.0
        # G_S temperature: pi_S = sigmoid((logit - l0_offset) / tau_S).
        # 1.0 = untempered gate; annealed by the adaptive trainer.
        self.struct_gate_tau = 1.0
        # G_S offset: pi_S = sigmoid((logit - l0_offset - offset) / tau_S).
        # 0.0 = no shift; negative opens the gate (adaptive-trainer anneal).
        self.struct_gate_offset = 0.0

        self.noise_scale = float(order_noise_scale)
        # Sinkhorn temperature: plain float, or learnable log tau clamped to
        # [log min, log max] with a straight-through gradient (see perm_tau).
        self.tau_learnable = bool(order_tau_learnable)
        if self.tau_learnable:
            self.tau_min, self.tau_max = float(order_tau_min), float(order_tau_max)
            if self.tau_parameterization == 'softplus':
                delta = order_tau - order_tau_min
                # Stable inverse softplus; a distinct key prevents silent
                # reinterpretation of legacy log-temperature checkpoints.
                rho = delta + math.log(-math.expm1(-delta))
                self.order_tau_rho = nn.Parameter(torch.tensor(rho))
            else:
                self.order_log_tau = nn.Parameter(torch.tensor(math.log(order_tau)))
        else:
            self._perm_tau = float(order_tau)
        self.sinkhorn_iters = int(order_sinkhorn_iters)
        self.existence_threshold = float(order_existence_threshold)
        # Gradient-flow cuts: (group, computation) pairs (set_detach_plan).
        self.detach_plan = frozenset()
        self.recon_gate_opt = str(recon_gate_opt)
        self.struct_gate_opt = str(struct_gate_opt)
        self.recon_selector_on = recon_on
        self.struct_selector_on = struct_on
        # How G_S and the order combine into the sampled edge (any G_S).
        self.combine = str(struct_combine)
        # Sampling of the G_R mixing gate (both stages): hard | soft.
        self.gate_mode = "hard"
        self._init_bkd(batch_key_dropout, batch_key_dropout_p_final,
                       batch_key_dropout_annealing_batches,
                       batch_key_dropout_min_keys, batch_key_dropout_deterministic,
                       batch_key_dropout_eval, batch_key_dropout_eval_seed)
        # Order-guided BKD: per-pair drop probability annealed from the
        # uniform BKD rate to p_selected / p_unselected weighted by the
        # detached soft M_actual.  The ramp fraction is a persistent buffer
        # (registered only when enabled) driven by set_bkd_guide_epoch.
        self.bkd_guide = self._parse_bkd_guide(bkd_order_guided)
        if self.bkd_guide is not None:
            if batch_key_dropout is None:
                raise ValueError("bkd_order_guided requires batch_key_dropout (uniform rate).")
            self.register_buffer("bkd_guide_frac", torch.zeros(()))
            # Ramp start (persistent, so a latched start survives a resume).
            self.register_buffer("bkd_guide_start",
                                 torch.tensor(float(self.bkd_guide["start_epoch"])))
        self.orientation = "causal"
        # Banded (top-k) Sinkhorn half-width; None = dense (default).
        self.order_window: Optional[int] = None
        self.set_order_window(order_sinkhorn_window)

        # Learnable node scores (larger = earlier).  The name ``order_scores``
        # is matched by gradient_routing.STRUCTURAL_PATTERNS.
        init = torch.zeros(N) if order_r_init == "flat" else 0.01 * torch.randn(N)
        self.order_scores = nn.Parameter(init)

        # Structural selector G_S: gated = free symmetric logits (only the
        # strict upper triangle is read); directional_free = one logit per
        # unordered pair.  The name ``struct_gate_logits`` is matched by
        # gradient_routing.STRUCTURAL_PATTERNS.
        # The geometric parametrisation owns NO struct_gate_logits: its
        # parameters are the query and the norm budget below.
        self.struct_gate_param = str(struct_gate_param)
        self.geometric = self.struct_gate_param == "geometric"
        # Directed G_S (one Bernoulli per directed pair): directional_free and
        # geometric; the free gated selector is symmetric (upper triangle).
        self.directed_gate = self.directional_free or self.geometric
        self.struct_gate_logits = (
            nn.Parameter(torch.zeros(N * (N - 1) // 2) if self.directional_free else
                         torch.full((N, N), float(struct_att_selector_init_logit)))
            if self.struct_selector_on and not self.geometric else None)

        # Geometric G_S: child i owns a query u_i in R^N scored against the
        # fixed identity frame e_j (any orthonormal frame is isometric to it,
        # so cosines and the budget are exactly those of the orthogonal_fixed
        # key frame).  The self-coordinate is masked before normalising (a
        # node is never its own parent), so the budget spans the N-1
        # candidates.  Centroid init: every off-diagonal cosine is
        # 1/sqrt(N-1) and the logit F/sqrt(N-1) is the same for every pair,
        # independent of the order.
        # ``struct_gate_query`` / ``struct_gate_log_scale`` are structural
        # (gradient_routing STRUCTURAL_PATTERNS / gradient_flow struct_gate).
        if self.geometric:
            # Calibration: at the centroid M F / sqrt(N) - l0_offset must equal
            # the configured init logit, i.e. the SAME start as the free gate.
            x0 = float(struct_att_selector_init_logit) + self._l0_offset
            if x0 <= 0.0:
                raise ValueError(
                    "struct_gate_param='geometric' needs a positive centroid score "
                    "(struct_att_selector_init_logit + l0_offset > 0): a cosine can "
                    f"only carry a positive logit, got {x0:.4g}.")
            self.struct_gate_fanin = x0 * math.sqrt(N - 1)
            self.struct_gate_query = nn.Parameter(torch.full((N, N), 1.0 / math.sqrt(N)))
            self.struct_gate_log_scale = nn.Parameter(torch.zeros(N))
        else:
            self.struct_gate_fanin = None
            self.struct_gate_query = None
            self.struct_gate_log_scale = None

        # Transitive correction (geometric only, validated above).
        self.transitive_cfg = self._parse_transitive(transitive_cfg)
        # Per-forward diagnostics: weights (child <- parent) of the last
        # correction pass and the corrected query (both detached).
        self.last_transitive_W: Optional[torch.Tensor] = None

        # Fixed decreasing, zero-centred position levels and position mask.
        k = torch.arange(1, N + 1, dtype=torch.float32)
        self.register_buffer("mu", (N + 1) / 2.0 - k, persistent=False)
        self.register_buffer("T", torch.triu(torch.ones(N, N), diagonal=1), persistent=False)

        # Stage policy (set_stage_policy): which selector / order mask the
        # forward applies.  Default = structure stage, soft order.
        self.stage = "structure"
        self.order_sampling = "soft"
        # Gumbel scale of the APPLIED hard order in recon forwards
        # (None = use noise_scale; see set_recon_noise_scale).
        self.recon_noise_scale: Optional[float] = None
        self.recon_p_random = 0.5
        self.last_recon_random = False
        self._noise: Optional[Dict[str, torch.Tensor]] = None
        # Epoch hard order (aggregate_minibatches): detached permutation used
        # instead of this step's hard sample in TRAINING forwards; the relaxed
        # P still follows the current scores (straight-through).  None = off.
        self._epoch_P_hard: Optional[torch.Tensor] = None

        # Per-step state / diagnostics (populated by forward).
        self.score_tensor_for_sparsity: Optional[torch.Tensor] = None
        self.last_applied_A: Optional[torch.Tensor] = None
        self.last_sinkhorn_err: float = 0.0
        self.last_score_gap: float = 0.0
        # Order-loss view, cut per ``order_loss.weight``.
        self._last_pi: Optional[torch.Tensor] = None
        self._last_M: Optional[torch.Tensor] = None
        self._last_M_hard: Optional[torch.Tensor] = None
        # M_actual of the last forward (source -> target, detached): soft
        # (relaxed order x G_S existence) and the step's hard sample.
        self.last_M_actual: Optional[torch.Tensor] = None
        self.last_M_actual_hard: Optional[torch.Tensor] = None

    @staticmethod
    def _parse_bkd_guide(cfg: Optional[Dict]) -> Optional[Dict[str, float]]:
        """Validated order-guided BKD settings, or None when disabled."""
        if cfg is None:
            return None
        cfg = dict(cfg)
        if "source" in cfg:
            raise ValueError("bkd_order_guided.source was removed: the guide follows "
                             "adaptive_training.structure.combine (soft: pi_S * M, "
                             "hard: the step's sampled edge).")
        unknown = set(cfg) - {"enabled", "p_selected", "p_unselected",
                              "start_epoch", "anneal_epochs"}
        if unknown:
            raise ValueError(f"bkd_order_guided: unknown keys {sorted(unknown)}.")
        if not cfg.get("enabled", False):
            return None
        start = cfg.get("start_epoch", 0.0)
        # "on_structure": the ramp starts at the first structure-phase entry,
        # latched at runtime by the adaptive trainer (set_bkd_guide_start).
        on_structure = start == "on_structure"
        out = {"p_selected": float(cfg.get("p_selected", 0.05)),
               "p_unselected": float(cfg.get("p_unselected", 0.85)),
               "start_epoch": math.inf if on_structure else float(start),
               "anneal_epochs": float(cfg.get("anneal_epochs", 0.0)),
               "on_structure": on_structure}
        if not 0.0 < out["p_selected"] < out["p_unselected"] < 1.0:
            raise ValueError("bkd_order_guided needs 0 < p_selected < p_unselected < 1, "
                             f"got {out['p_selected']}, {out['p_unselected']}.")
        if out["start_epoch"] < 0 or out["anneal_epochs"] < 0:
            raise ValueError("bkd_order_guided start_epoch / anneal_epochs must be >= 0.")
        return out

    @staticmethod
    def _parse_transitive(cfg: Optional[Dict]) -> Optional[Dict]:
        """Validated transitive-correction settings, or None when disabled."""
        if cfg is None:
            return None
        cfg = dict(cfg)
        unknown = set(cfg) - set(_TRANSITIVE_KEYS)
        if unknown:
            raise ValueError(f"transitive_cfg: unknown keys {sorted(unknown)}.")
        out = {"alpha": float(cfg.get("alpha", 0.5)),
               "delta": float(cfg.get("delta", 0.5)),
               "tnorm": str(cfg.get("tnorm", "min")),
               "margin": bool(cfg.get("margin", True)),
               "symmetric": bool(cfg.get("symmetric", True))}
        if not 0.0 <= out["alpha"] <= 1.0:
            raise ValueError(f"transitive alpha must be in [0, 1], got {out['alpha']}.")
        if not -1.0 < out["delta"] < 1.0:
            raise ValueError(
                f"transitive delta is a target COSINE, must be in (-1, 1), got {out['delta']}.")
        if out["tnorm"] not in ("min", "prod"):
            raise ValueError(f"transitive tnorm must be 'min' or 'prod', got {out['tnorm']!r}.")
        return out

    def set_order_window(self, window: Optional[int]) -> None:
        """Half-width w of the banded Sinkhorn (None = full, dense)."""
        if window is not None and int(window) < 1:
            raise ValueError(f"order window must be >= 1 or None, got {window}.")
        self.order_window = None if window is None else int(window)

    def _window_band(self, P_hard: torch.Tensor) -> torch.Tensor:
        """Bool (N, N) node-by-position band |k - rank_i| <= w around the
        hard sample (always contains the sample, so Sinkhorn is feasible)."""
        N = self.num_nodes
        rank = P_hard.argmax(dim=1)
        pos = torch.arange(N, device=P_hard.device)
        return (pos.view(1, N) - rank.view(N, 1)).abs() <= self.order_window

    def edge_prob(self) -> torch.Tensor:
        """P(edge open) of the G_S architecture, ``(N, N)`` source -> target,
        zero diagonal.  The ONLY architecture-specific quantity of the edge:

        * none: 1 off the diagonal (edge = full DAG of the order);
        * gated: symmetric ``sigmoid((logits - l0_offset - struct_gate_offset)
          / struct_gate_tau)``;
        * directional_free: ``D`` with ``D + D^T = 1`` (annealed from 1 by
          ``selector_transition_m``).
        """
        N = self.num_nodes
        dev, dt = self.order_scores.device, self.order_scores.dtype
        off = 1.0 - torch.eye(N, device=dev, dtype=dt)
        if not self.struct_selector_on:
            return off
        if self.directional_free:
            return self.effective_directional_gate()
        if self.geometric:
            return self._gate_prob(self._struct_logits())
        return torch.sigmoid(
            (self._struct_logits() - self._l0_offset - self.struct_gate_offset)
            / self.struct_gate_tau) * off

    def _combine_edge(self, pi_S, M, M_hard, noise):
        """Sampled edge of a TRAINING structural forward (source -> target).

        Returns ``(prob, draw)``: ``prob`` is the relaxed edge probability
        (carries the gradient of pi_S and M), ``draw`` the detached 0/1
        edge.  The straight-through applied edge is
        ``draw + prob - prob.detach()``.

        * soft: ``prob = pi_S * M``; one independent Bernoulli per DIRECTED
          pair.  Cycles (incl. 2-cycles) are possible while M is soft and
          vanish as M hardens (``M_ij + M_ji = 1``).
        * hard: ``draw = B * M_hard`` with ``B ~ Bernoulli(pi_S)`` (symmetric
          for gated, per direction otherwise); always a DAG.
        """
        prob = pi_S * M
        u = noise["edge"]
        if self.combine == "soft":
            draw = (u < prob.detach()).to(prob.dtype)
        else:
            if self.directed_gate:
                B = (u < pi_S.detach()).to(prob.dtype)
            else:
                B = self._mirror_upper((u < pi_S.detach()).to(prob.dtype))
            draw = B * M_hard
        off = 1.0 - torch.eye(self.num_nodes, device=prob.device, dtype=prob.dtype)
        return prob, draw * off

    def _eval_edge(self, pi_S, M_hard):
        """Deterministic edge: thresholded existence x noiseless hard order."""
        return (pi_S.detach() > self.existence_threshold).to(M_hard.dtype) * M_hard

    def _order_actual(self, M, M_hard, pi_S, edge_draw):
        """(soft, hard) M_actual, source -> target, no orientation applied:
        soft = ``pi_S * M`` (eval: ``pi_S * M_hard``), hard = the step's
        sampled edge in training, the thresholded edge in eval.
        Soft carries the gradient of M and pi_S; callers detach as needed."""
        soft = pi_S * (M if self.training else M_hard)
        hard = edge_draw if edge_draw is not None else self._eval_edge(pi_S, M_hard)
        return soft, hard

    def set_bkd_guide_epoch(self, epoch: float) -> float:
        """Set the guided-BKD ramp from the (fractional) training epoch;
        returns the fraction s in [0, 1].  No-op (0) when disabled."""
        if self.bkd_guide is None:
            return 0.0
        from causaliT.core.modules.extra_layers import bkd_guide_fraction
        start = float(self.bkd_guide_start)
        s = 0.0 if math.isinf(start) else bkd_guide_fraction(
            epoch, start, self.bkd_guide["anneal_epochs"])
        self.bkd_guide_frac.fill_(s)
        return s

    def set_bkd_guide_start(self, epoch: float) -> bool:
        """Latch the guided-BKD ramp start (``start_epoch: on_structure``).
        No-op (False) when disabled, not deferred, or already latched."""
        if (self.bkd_guide is None or not self.bkd_guide["on_structure"]
                or not math.isinf(float(self.bkd_guide_start))):
            return False
        self.bkd_guide_start.fill_(float(epoch))
        return True

    def bkd_guided_drop(self, p_uniform: float, m_actual: torch.Tensor) -> torch.Tensor:
        """Per-pair drop probability (child <- parent) for guided BKD.

        ``m_actual`` is M_actual (hard sample or soft, per ``source``) in
        source -> target layout.
        p = (1 - s) * p_uniform + s * (m * p_sel + (1 - m) * p_unsel).
        """
        g = self.bkd_guide
        s = float(self.bkd_guide_frac)
        m = m_actual.detach().transpose(0, 1).clamp(0.0, 1.0)
        target = m * g["p_selected"] + (1.0 - m) * g["p_unselected"]
        return (1.0 - s) * float(p_uniform) + s * target


    # ------------------------------------------------------------------
    # Phase / noise control
    # ------------------------------------------------------------------
    def set_recon_noise_scale(self, value: Optional[float]) -> None:
        """Gumbel scale of the applied order with ``order_sampling=
        "oriented"`` (training only).  None = structural ``noise_scale``."""
        if value is not None and value < 0.0:
            raise ValueError(f"recon_noise_scale must be >= 0, got {value}.")
        self.recon_noise_scale = None if value is None else float(value)

    def set_stage_policy(
        self,
        stage: str,
        gate_sampling: Optional[str] = None,
        order_sampling: Optional[str] = None,
    ) -> None:
        """Select the forward of a training stage.

        Args:
            stage: ``"recon"`` or ``"structure"`` (see module docstring).
            gate_sampling: ``"hard"`` (straight-through Bernoulli) or
                ``"soft"`` (Hard-Concrete) sampling of the G_R mixing gate;
                None keeps the current value.  G_S is always sampled inside
                the edge (``struct_combine``).
            order_sampling: applied order mask of this stage; None keeps the
                current value.  recon: none | hard | soft | oriented;
                structure: soft | hard | hard_st | none.
        """
        if stage not in _STAGES:
            raise ValueError(f"stage must be one of {_STAGES}, got {stage!r}.")
        if gate_sampling is not None and gate_sampling not in _GATE_MODES:
            raise ValueError(
                f"gate_sampling must be one of {_GATE_MODES}, got {gate_sampling!r}.")
        if order_sampling is None:
            order_sampling = self.order_sampling if stage == self.stage else (
                "none" if stage == "recon" else "soft")
        if order_sampling not in _ORDER_SAMPLING[stage]:
            raise ValueError(
                f"{stage} order_sampling must be one of {_ORDER_SAMPLING[stage]}, "
                f"got {order_sampling!r}.")
        self.stage = stage
        if gate_sampling is not None:
            self.gate_mode = gate_sampling
        self.order_sampling = order_sampling

    def policy_state(self):
        """Snapshot of the stage policy (restore with :meth:`restore_policy`)."""
        return (self.stage, self.order_sampling, self.gate_mode)

    def restore_policy(self, state) -> None:
        self.stage, self.order_sampling, self.gate_mode = state

    def set_orientation(self, mode: str) -> None:
        """Select the applied orientation: ``"causal"`` (G * M) or
        ``"anticausal"`` (G * M^T).  Reset to ``"causal"`` by the caller."""
        if mode not in _ORIENTATIONS:
            raise ValueError(f"orientation must be one of {_ORIENTATIONS}, got {mode!r}.")
        self.orientation = mode

    def set_struct_gate_tau(self, value: float) -> None:
        """Set the gated G_S temperature (> 0; 1.0 = untempered)."""
        if value <= 0.0:
            raise ValueError(f"struct_gate_tau must be > 0, got {value}.")
        self.struct_gate_tau = float(value)

    def set_struct_gate_offset(self, value: float) -> None:
        """Set the gated G_S logit offset (subtracted from the logits)."""
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"struct_gate_offset must be finite, got {value}.")
        self.struct_gate_offset = value

    def set_edge_offset(self, value: float) -> None:
        """Set the deterministic existence offset (adaptive-trainer drift)."""
        self.edge_offset = float(value)

    def set_detach_plan(self, pairs) -> None:
        """Install the gradient-flow cuts: ``(group, computation)`` pairs with
        group in {order_scores, struct_gate} (others are ignored here)."""
        self.detach_plan = frozenset((str(g), str(c)) for g, c in pairs
                                     if g in ("order_scores", "struct_gate"))

    def _cut(self, M: torch.Tensor, pi: torch.Tensor, computation: str):
        """``(M, pi_S)`` as seen by ``computation``: each detached when its
        group is cut there.  The ONLY place a configured cut is applied."""
        if ("order_scores", computation) in self.detach_plan:
            M = M.detach()
        if ("struct_gate", computation) in self.detach_plan:
            pi = pi.detach()
        return M, pi

    def resample(self, generator: Optional[torch.Generator] = None) -> None:
        """Draw the global structural noise for ONE gradient step.

        Gumbel order noise, Hard-Concrete uniforms and Bernoulli uniforms,
        each ``(N, N)``; reused by every forward until the next call.
        """
        N = self.num_nodes
        dev, dt = self.order_scores.device, self.order_scores.dtype

        def _u():
            u = torch.rand(N, N, generator=generator, dtype=dt)
            return u.clamp(1e-6, 1.0 - 1e-6).to(dev)

        self._noise = {
            "gumbel": -torch.log(-torch.log(_u())),
            "hc": _u(),
            "bern": _u(),
            "edge": _u(),       # edge draw of the G_S x order combination
        }
        # Separate draw, independent of the permutation; reused within a step.
        self._noise["recon_choice"] = torch.rand((), generator=generator).item()

    def sample_epoch_order(self) -> torch.Tensor:
        """Hard permutation of the CURRENT noise (draw it first via resample)."""
        with torch.no_grad():
            noise = self._get_noise()
            return hard_assignment(self.theta() + self.noise_scale * noise["gumbel"])

    def set_epoch_order(self, P_hard: Optional[torch.Tensor]) -> None:
        """Fix the hard order of training forwards (None restores sampling)."""
        self._epoch_P_hard = None if P_hard is None else P_hard.detach().clone()

    def _get_noise(self) -> Dict[str, torch.Tensor]:
        if self._noise is None or self._noise["gumbel"].device != self.order_scores.device:
            self.resample()
        return self._noise

    # ------------------------------------------------------------------
    # Building blocks
    # ------------------------------------------------------------------
    def theta(self) -> torch.Tensor:
        """Node-by-position scores ``Theta_ik = -(r_i - mu_k)^2`` (centred r)."""
        r = self.order_scores - self.order_scores.mean()
        return -(r.unsqueeze(1) - self.mu.to(r.dtype).unsqueeze(0)) ** 2

    def order_mask(self, P: torch.Tensor) -> torch.Tensor:
        """``M = P T P^T`` with zero diagonal (source -> target)."""
        M = P @ self.T.to(P.dtype) @ P.transpose(0, 1)
        return M * (1.0 - torch.eye(self.num_nodes, device=P.device, dtype=P.dtype))

    def deterministic_order_mask(self) -> torch.Tensor:
        """Hard noiseless order mask (sort of the scores), source -> target."""
        return self.order_mask(hard_assignment(self.theta()))

    def random_reconstruction_mask(self) -> torch.Tensor:
        """Uniform order independent of learned scores, shared across a batch.

        Training reuses step noise so repeated forwards share the same mask.
        Evaluation uses the resettable BKD seed/counter without global RNG.
        """
        if self.training:
            ranks = self._get_noise()["gumbel"][0].argsort().argsort()
        else:
            gen = torch.Generator(device=self.order_scores.device)
            gen.manual_seed(self._bkd_eval_seed + int(self._bkd_eval_step.item()))
            ranks = torch.randperm(self.num_nodes, device=self.order_scores.device,
                                   generator=gen)
            self._bkd_eval_step += 1
        mask = (ranks[:, None] < ranks[None, :]).to(self.order_scores.dtype)
        self.last_random_reconstruction_mask = mask.detach()
        return mask

    @staticmethod
    def _mirror_upper(x: torch.Tensor) -> torch.Tensor:
        """Copy the strict upper triangle onto the lower one (zero diagonal)."""
        up = torch.triu(x, diagonal=1)
        return up + up.transpose(0, 1)

    def _existence_score(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Symmetric ``(N, N)`` existence score from global descriptors."""
        raw = torch.einsum("bne,bme->bnm", query, key) / math.sqrt(query.shape[-1])
        raw = raw.mean(dim=0)          # identical across the batch (global)
        return 0.5 * (raw + raw.transpose(0, 1))

    def inclusion_prob(self, S_sym: torch.Tensor) -> torch.Tensor:
        """Hard-Concrete inclusion probability ``P(z > 0)``."""
        return torch.sigmoid(S_sym - self._l0_offset - self.edge_offset)

    # ------------------------------------------------------------------
    # Geometric G_S (struct_gate_param="geometric")
    # ------------------------------------------------------------------
    def _geometric_unit_query(self) -> torch.Tensor:
        """``(N, N)`` unit queries, row i = child i, with the self-coordinate
        removed (a node is never its own parent, so its own key carries no
        budget)."""
        off = 1.0 - torch.eye(self.num_nodes, device=self.struct_gate_query.device,
                              dtype=self.struct_gate_query.dtype)
        return nn.functional.normalize(self.struct_gate_query * off, p=2.0, dim=-1, eps=1e-8)

    def _geometric_logits(self, u: torch.Tensor) -> torch.Tensor:
        """Source -> target logits ``l[j, i] = M_i F <u_i, e_j>`` of unit
        queries ``u`` (row = child).  The identity frame makes the cosine
        the query coordinate itself."""
        m = torch.exp(self.struct_gate_log_scale).view(-1, 1)      # (child, 1)
        return (m * self.struct_gate_fanin * u).transpose(0, 1)

    def _gate_prob(self, logits: torch.Tensor) -> torch.Tensor:
        """``sigmoid((l - l0_offset - offset) / tau_S)`` with zero diagonal."""
        off = 1.0 - torch.eye(self.num_nodes, device=logits.device, dtype=logits.dtype)
        return torch.sigmoid(
            (logits - self._l0_offset - self.struct_gate_offset)
            / self.struct_gate_tau) * off

    @torch.no_grad()
    def structure_posterior(self) -> torch.Tensor:
        """DETERMINISTIC structural posterior, ``(N, N)`` child <- parent,
        detached: ``pi_S * M_hard`` of the UNCORRECTED gate and the noiseless
        hard order.  Pass 1 of the transitive correction (no Gumbel noise, no
        dropout, identical in train and eval, consumes no RNG)."""
        if not self.geometric:
            raise NotImplementedError(
                "Not supported: structure_posterior() requires "
                f"struct_gate_param='geometric', got {self.struct_gate_param!r}.")
        pi = self._gate_prob(self._geometric_logits(self._geometric_unit_query()))
        return (pi * self.deterministic_order_mask().to(pi)).transpose(0, 1)

    def _corrected_unit_query(self) -> torch.Tensor:
        """Unit queries after the transitive correction (identity when off).

        ``W`` (child <- parent) comes from the detached posterior; the
        correction pushes each mediated coordinate to ``-delta`` and the
        re-normalisation hands the freed budget to the surviving keys.  The
        result stays differentiable in the query (W is a constant)."""
        u = self._geometric_unit_query()
        cfg = self.transitive_cfg
        if cfg is None:
            self.last_transitive_W = None
            return u
        W = transitive_weights(
            self.structure_posterior(), alpha=cfg["alpha"], tnorm=cfg["tnorm"],
            margin=cfg["margin"], symmetric=cfg["symmetric"])
        self.last_transitive_W = W.detach()
        if not bool((W > 0).any()):
            return u                                   # silent: exact identity
        frame = torch.eye(self.num_nodes, device=u.device, dtype=u.dtype)
        off = 1.0 - frame
        u_c = correct_query(u, frame, W.to(u) * off, delta=cfg["delta"], khat=frame)
        return nn.functional.normalize(u_c * off, p=2.0, dim=-1, eps=1e-8)

    def _struct_logits(self) -> torch.Tensor:
        """Architecture-specific logits: symmetric existence, skew direction
        or (geometric) directed budgeted cosines."""
        if self.geometric:
            return self._geometric_logits(self._corrected_unit_query())
        if self.directional_free:
            logits = self.struct_gate_logits.new_zeros(self.num_nodes, self.num_nodes)
            i, j = torch.triu_indices(self.num_nodes, self.num_nodes, 1,
                                     device=logits.device)
            logits[i, j] = self.struct_gate_logits
            return logits - logits.T
        return self._mirror_upper(self.struct_gate_logits)

    def directional_gate(self) -> torch.Tensor:
        """Complementary source-to-target probabilities; no existence factor."""
        if not self.directional_free:
            raise ValueError("directional_gate requires directional_free.")
        logits = self._struct_logits()
        return logits.sigmoid() * (1 - torch.eye(self.num_nodes, device=logits.device))

    def effective_directional_gate(self):
        """Anneal from no directional modulation to the learned selector."""
        gate = self.directional_gate()
        off = 1 - torch.eye(self.num_nodes, device=gate.device, dtype=gate.dtype)
        m = self.selector_transition_m
        return m * off + (1 - m) * gate

    def _recon_pi(self, query: torch.Tensor, key: torch.Tensor, off: torch.Tensor):
        """``(S_sym, pi_R)``; ``(None, off)`` with the selector off."""
        if not self.recon_selector_on:
            return None, off
        S_sym = self._existence_score(query, key)
        return S_sym, self.inclusion_prob(S_sym) * off

    def _recon_gate(self, S_sym, pi_R, noise, off):
        """G_R mixing gate (both stages): hard = straight-through Bernoulli
        of pi_R, soft = Hard-Concrete sample.  Eval thresholds / is
        deterministic.  All-ones when the recon selector is off."""
        if not self.recon_selector_on:
            return off
        if self.gate_mode == "hard":
            if self.training:
                B = self._mirror_upper((noise["bern"] < pi_R.detach()).to(pi_R.dtype))
                return B + pi_R - pi_R.detach()
            return (pi_R.detach() > self.existence_threshold).to(pi_R.dtype)
        if self.training:
            u = noise["hc"]
            eps = self._mirror_upper(torch.log(u) - torch.log1p(-u))
            s_e = torch.sigmoid((eps + S_sym - self.edge_offset) / self.beta)
        else:
            s_e = torch.sigmoid((S_sym - self.edge_offset) / self.beta)
        return (s_e * (self.zeta - self.gamma) + self.gamma).clamp(0.0, 1.0) * off


    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask_miss_k: Optional[torch.Tensor] = None,
        mask_miss_q: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        causal_mask: bool = False,
        hard_mask: Optional[torch.Tensor] = None,
        oracle: bool = False,
        value_query: Optional[torch.Tensor] = None,
    ):
        if causal_mask or oracle:
            raise NotImplementedError(
                "OrderFactorizedSelfAttention supports neither causal masking nor oracle mode."
            )
        if query.dim() != 3 or key.dim() != 3:
            raise ValueError(
                "OrderFactorizedSelfAttention expects a single structural head "
                "(3-D query/key: (B, N, E)); use shared_dag_across_heads=True."
            )
        B, N, _ = query.shape
        if key.shape[1] != N or N != self.num_nodes:
            raise ValueError(
                f"OrderFactorizedSelfAttention requires square scores with "
                f"N={self.num_nodes}, got L={N}, S={key.shape[1]}."
            )

        off = 1.0 - torch.eye(N, device=query.device, dtype=query.dtype)
        is_struct = self.stage == "structure"
        noise = self._get_noise() if self.training else None

        # G_R: reconstruction mixing gate (part of the regressor, both
        # stages).  In structure forwards it is applied DETACHED: the edge
        # only realises a key subset of the same regressor, as BKD does.
        S_sym, pi_R = self._recon_pi(query, key, off)
        G_R = self._recon_gate(S_sym, pi_R, noise, off)
        if is_struct:
            G_R = G_R.detach()

        # G_S: P(edge open), the only architecture-specific quantity.
        pi_S = self.edge_prob()

        # Order: relaxed Sinkhorn P and the step's hard permutation (same noise).
        theta = self.theta()
        perturbed = theta + self.noise_scale * noise["gumbel"] if self.training else theta
        if self.training and self._epoch_P_hard is not None:
            P_hard = self._epoch_P_hard.to(perturbed)
        else:
            P_hard = hard_assignment(perturbed)
        logits = perturbed / self.perm_tau
        if self.order_window is not None and self.order_window < N - 1:
            # Banded (top-k) Sinkhorn: node i may only occupy positions
            # within +-w of its rank in THIS step's hard sample.
            logits = logits.masked_fill(~self._window_band(P_hard), float("-inf"))
        P = log_sinkhorn(logits, self.sinkhorn_iters)
        M = self.order_mask(P)                              # source -> target
        M_hard = self.order_mask(P_hard)

        # Edge of THIS step (source -> target).  Training: G_S x order
        # combined and sampled per ``combine``; eval: thresholded existence
        # x noiseless hard order.  The structural forward consumes (M, pi_S)
        # through the configured ``structural_forward`` cut; the random draw
        # depends on values only, so cutting never changes the sampled edge.
        M_e, pi_e = self._cut(M, pi_S, "structural_forward") if is_struct else (M, pi_S)
        if self.training:
            prob, edge_draw = self._combine_edge(pi_e, M_e, M_hard, noise)
        else:
            prob, edge_draw = pi_e * M_hard, None
        edge_hard = edge_draw if edge_draw is not None else self._eval_edge(pi_S, M_hard)

        # Applied structure mask (source -> target).
        osamp = self.order_sampling
        if is_struct:
            if osamp == "soft":
                E = prob
            elif osamp == "hard_st":
                E = (edge_hard + prob - prob.detach()) if self.training else edge_hard
            elif osamp == "hard":
                E = edge_hard
            else:                                           # none
                E = pi_e
        else:
            # Recon forwards never train the order or G_S.
            if osamp == "random":
                E = self.random_reconstruction_mask()
            elif osamp == "guided":
                self.last_recon_random = bool(
                    self.training and noise["recon_choice"] < self.recon_p_random)
                if self.last_recon_random:
                    E = self.random_reconstruction_mask()
                elif self.struct_selector_on:
                    # Regress on the G_S x order edge the structure stage
                    # tests (training: this step's detached draw; eval:
                    # thresholded edge).
                    E = edge_hard
                else:
                    E = M_hard
            elif osamp == "soft":
                E = M.detach()
            elif osamp in ("hard", "oriented"):
                if osamp == "oriented" and self.training and self.recon_noise_scale is not None:
                    E = self.order_mask(hard_assignment(
                        theta + self.recon_noise_scale * noise["gumbel"]))
                else:
                    E = M_hard
            else:                                           # none
                E = off
        if self.orientation == "anticausal":
            E = E.transpose(0, 1)

        # M_actual (diagnostics, graph support, guided BKD).
        M_act, M_act_hard = self._order_actual(M, M_hard, pi_S, edge_draw)
        self.last_M_actual = M_act.detach()
        self.last_M_actual_hard = M_act_hard.detach()

        # Batch-key dropout: reconstruction forwards only.  The structural
        # forward realises its own key subset (the edge).
        keep = None
        if not is_struct and osamp not in ("random", "guided"):
            if self.bkd_guide is not None and float(self.bkd_guide_frac) > 0.0:
                # Guide follows the combination: soft -> pi_S * M, hard ->
                # the step's sampled edge.  Child <- parent per orientation.
                m_src = M_act if self.combine == "soft" else M_act_hard
                m_or = m_src.T if self.orientation == "anticausal" else m_src
                keep = self._bkd_keep_pairs(
                    lambda p: self.bkd_guided_drop(p, m_or), N, query.device)
            else:
                keep = self._bkd_keep(N, query.device)
        else:
            self.last_bkd_keep = None
        keep_2d = None
        if keep is not None:
            keep_2d = keep if keep.dim() == 2 else keep.view(1, N).expand(N, N)
        hm = None
        if hard_mask is not None:
            hm = (hard_mask[0] if hard_mask.dim() == 3 else hard_mask).to(query.dtype)

        # Applied weight (child <- parent): A = G_R * E^T, masks remove mass.
        A = G_R.transpose(0, 1) * E.transpose(0, 1)
        # Posterior (child <- parent): relaxed pi_S * M in training, pi_S *
        # noiseless M_hard in eval (threshold-at-0.5 DAG extraction).
        posterior = (pi_S * (M if self.training else M_hard)).transpose(0, 1)
        # Exclusion graph: the step's edge (eval: thresholded).
        excl = edge_hard.transpose(0, 1)
        # L0 of the EDGE existence: gated G_S only (expected open pairs).
        if self.struct_selector_on and not self.directional_free:
            pi_l0 = pi_S
        else:
            pi_l0 = torch.zeros_like(off)
        pi_l0 = self._cut(M, pi_l0, "l0")[1]
        if hm is not None:
            A, posterior, excl, pi_l0 = A * hm, posterior * hm, excl * hm, pi_l0 * hm
        # Expected open gates: one per unordered pair (symmetric gated) or
        # one per directed pair (geometric: each child owns its row).
        l0_penalty = pi_l0.sum() if self.geometric else torch.triu(pi_l0, diagonal=1).sum()

        self.score_tensor_for_sparsity = excl.detach()      # hard graph
        # Order-loss view: the weight path reads _last_M (cut per
        # ``order_loss.weight``).
        self._last_M, self._last_pi = self._cut(M, pi_S, "order_loss.weight")
        self._last_M_hard = M_hard.detach()
        with torch.no_grad():
            self.last_sinkhorn_err = float(torch.maximum(
                (P.sum(0) - 1).abs().max(), (P.sum(1) - 1).abs().max()))
            r_sorted = torch.sort(self.order_scores.detach()).values
            self.last_score_gap = float((r_sorted[1:] - r_sorted[:-1]).min())

        if keep_2d is not None:
            A = A * keep_2d.to(A.dtype)
        A_b = self.dropout(A.unsqueeze(0).expand(B, N, N))
        self.last_applied_A = A_b.detach()
        if value.dim() == 4:
            out = torch.einsum("bnm,bmhd->bnhd", A_b, value)
        elif value.dim() == 3:
            out = torch.einsum("bnm,bmd->bnd", A_b, value)
        else:
            raise ValueError(f"value must be 3-D or 4-D, got {value.dim()}-D.")
        if value_query is not None:
            row_sum = A_b.sum(dim=-1)
            if out.dim() == 4:
                out = out + row_sum[:, :, None, None] * value_query
            else:
                out = out + row_sum[:, :, None] * value_query

        entropy = None
        if self.register_entropy:
            w = A_b / (A_b.sum(dim=-1, keepdim=True) + 1e-8)
            entropy = -(w * torch.log(w.clamp_min(1e-8))).sum(dim=-1)

        aux = {"entropy": entropy, "l0_penalty": l0_penalty}
        return out, posterior.unsqueeze(0).expand(B, N, N), aux


    # ------------------------------------------------------------------
    # Graph sampling
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_graphs(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        n_samples: int,
        seed: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Monte Carlo hard DAG samples from the learned distribution.

        Export always uses the DAG form (existence x sampled hard order),
        independent of ``combine``, so exported graphs are acyclic.

        Args:
            query, key: Projected structural query/key ``(B, N, E)``
                (unused; kept for the shared block interface).
            n_samples: Number of graphs.
            seed: Optional seed of a dedicated generator.

        Returns:
            ``graphs`` ``(n, N, N)`` source -> target binary DAGs,
            ``edge_freq`` ``(N, N)``, and ``order_freq`` ``(N, N)``
            (fraction of samples with i before j).
        """
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))
        N = self.num_nodes
        pi = self.edge_prob()
        theta = self.theta()
        graphs, orders = [], []
        for _ in range(int(n_samples)):
            u = torch.rand(N, N, generator=gen).clamp(1e-6, 1 - 1e-6).to(theta)
            M_h = self.order_mask(hard_assignment(
                theta - self.noise_scale * torch.log(-torch.log(u))))
            ub = torch.rand(N, N, generator=gen).to(theta)
            B = (ub < pi).to(pi.dtype)
            if not self.directed_gate:
                B = self._mirror_upper(B)
            graphs.append(B * M_h)
            orders.append(M_h)
        graphs = torch.stack(graphs)
        return {
            "graphs": graphs,
            "edge_freq": graphs.mean(dim=0),
            "order_freq": torch.stack(orders).mean(dim=0),
        }

    @property
    def perm_tau(self):
        """Sinkhorn temperature: a float, or a 0-d tensor carrying the
        gradient to ``order_log_tau`` when ``tau_learnable``."""
        if self.tau_learnable:
            if self.tau_parameterization == 'softplus':
                return self.tau_min + torch.nn.functional.softplus(self.order_tau_rho)
            s = self.order_log_tau
            s_clamped = s.clamp(math.log(self.tau_min), math.log(self.tau_max))
            # Straight-through: forward value clamped, gradient d tau / d s
            # of the unclamped exp (never zero at or beyond a bound).
            return torch.exp(s + (s_clamped - s).detach())
        return self._perm_tau

    @perm_tau.setter
    def perm_tau(self, value) -> None:
        if self.tau_learnable:
            raise RuntimeError(
                "perm_tau is learnable (order_tau_learnable=True): it cannot be set; "
                "a tau anneal is incompatible with a learnable tau.")
        self._perm_tau = float(value)

    def set_order_temperature(
        self,
        tau: Optional[float] = None,
        noise_scale: Optional[float] = None,
    ) -> None:
        """Anneal the Sinkhorn temperature / Gumbel noise of the order.

        Plain attribute writes (both are re-read at every forward), exposed
        as a setter so the adaptive trainer can anneal them over training.
        Setting tau raises when tau is learnable.
        """
        if tau is not None:
            if tau <= 0.0:
                raise ValueError(f"tau must be > 0, got {tau}.")
            self.perm_tau = float(tau)
        if noise_scale is not None:
            if noise_scale < 0.0:
                raise ValueError(f"noise_scale must be >= 0, got {noise_scale}.")
            self.noise_scale = float(noise_scale)

    def __repr__(self):
        return (
            f"OrderFactorizedSelfAttention(N={self.num_nodes}, beta={self.beta}, "
            f"noise_scale={self.noise_scale}, tau={float(torch.as_tensor(self.perm_tau).detach()):.4g}"
            f"{' (learnable)' if self.tau_learnable else ''}, "
            f"stage={self.stage}, order_sampling={self.order_sampling}, "
            f"recon_gate_opt={self.recon_gate_opt}, struct_gate_opt={self.struct_gate_opt}, "
            f"struct_gate_param={self.struct_gate_param}, "
            f"transitive={'on' if self.transitive_cfg is not None else 'off'}, "
            f"combine={self.combine}, "
            f"detach_plan={sorted(self.detach_plan)}, "
            f"gate_mode={self.gate_mode}, "
            f"orientation={self.orientation})"
        )

