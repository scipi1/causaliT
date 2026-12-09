# Standard library imports
import logging

# Third-party imports
import torch
from pytorch_lightning import Callback, Trainer, LightningModule

from causaliT import metrics as M

logger = logging.getLogger(__name__)


class GradientLogger(Callback):
    """
    Logs ‖∇θ‖₂ and variance layer‑by‑layer.
    Optionally stores raw gradients as .pt files.
    """
    def __init__(self):
        super().__init__()        

    @staticmethod
    def _stats(t: torch.Tensor):
        return dict(
            grad_norm = t.norm().item(),
        )

    def on_after_backward(self, trainer: Trainer, pl_module: LightningModule):
        self.metrics = {}
        for name, p in pl_module.named_parameters():
            if p.grad is None:
                continue
            s = self._stats(p.grad.detach())
            self.metrics[f"grad_norm/{name}"] = s["grad_norm"]
    
    def on_train_epoch_end(self, trainer, pl_module):
        pl_module.log_dict(
                self.metrics,
                on_step=False,
                on_epoch=True
            )
        

class PeriodicDAGMetrics(Callback):
    """Log structure-quality trajectory metrics from the live attention posterior.

    WHY NOT phi / evaluate_dag_from_model: on this architecture the explicit DAG
    parameterisation is DEPRECATED (``phi`` / ``dag_mask`` are gone) and its
    documented fallback reads ``batch_att_mean``, which is never assigned any
    more (zero occurrences repo-wide).  That path therefore returns None at
    EVERY epoch, not merely before the first forward pass.  The attention scores
    arise during the forward pass from the structural embeddings, so the
    batch-mean posterior stashed by ``_step`` (``_last_att_mean``) is the only
    valid soft adjacency -- and it is free, needing no extra forward pass.

    This callback logs the following THRESHOLD-FREE quantities (the primary
    signal):

    * ``dag/auroc_{block}``    -- ranking of attention against the true
      adjacency.  Invariant to any monotone rescaling; 0.5 = chance.  The
      honest answer to "is HSIC buying structure?".
    * ``dag/contrast_{block}`` -- mean attention on true edges minus mean on
      non-edges.  Directly interpretable, and NEGATIVE when the model attends
      to non-parents more than parents.
    * ``dag/mass_on_edges_{block}`` -- fraction of total attention mass sitting
      on true edges; falls when the posterior densifies.
    * ``dag/mass_on_parents_{block}`` -- same mass as ``mass_on_edges`` under
      the causal naming (true-edge cells ARE the direct-parent cells); kept as
      a separate column so the parents/ancestors/descendants/others partition
      is complete in every metrics.csv.
    * ``dag/mass_on_others_{block}`` -- fraction of mass on cells that are
      NEITHER parents/edges, ancestors, nor descendants (the unrelated
      residual).  parents + ancestors + descendants + others (+ diagonal, for
      square blocks) = 1.
    * ``dag/mass_on_ancestors_self`` -- fraction of the X->X attention mass on
      TRANSITIVE ancestors that are not direct parents (transitive closure of
      the true X->X mask minus the mask).  HSIC(res, X_j) is non-zero for
      every ancestor j unless the full parent set is conditioned on, so a
      rising ancestor share is the signature of the ancestor-shortcut regime;
      an effective L0 penalty should drive this share DOWN before it removes
      true-parent mass.
    * ``dag/parent_vs_ancestor_contrast_self`` -- mean attention on true-parent
      cells minus mean on (ancestor, not parent) cells.  Positive = the
      posterior prefers parents over their transitive proxies.

    SHD AND SOURCE RECALL: in addition to the threshold-free quantities above
    the callback also logs the THRESHOLDED metrics, using the exact
    ``metrics.standard_shd`` convention of the end-of-run
    ``eval_attention_scores`` (missing + extra + reversed, binarised at
    ``evaluation.dag_threshold``, default 0.5) so training trajectories are
    directly comparable with the final eval numbers.  Read them with care: a
    hard cut of a near-uniform softmax posterior manufactures structure, so
    early epochs typically read "all missing" -- the threshold-free metrics
    remain the primary signal.

    * ``dag/shd_{block}``        -- standard SHD per block (reversal counting
      active on the square self block only).
    * ``dag/shd_missing_{block}`` / ``dag/shd_extra_{block}`` /
      ``dag/shd_reversed_{block}`` -- the decomposition, so a rising SHD is
      diagnosable as missed edges vs densification vs reversals.
    * ``dag/shd_total``          -- sum over available blocks.
    * ``dag/shd_full``           -- HOMOGENEOUS mode only: SHD of the full
      (N, N) posterior against the full true DAG (S->X and X->X blocks
      combined, S->S / X->S structurally zero), reversal counting active.

    * ``dag/source_recall``      -- HOMOGENEOUS mode only: in homogeneous mode
      the S/X prior is dropped and the model must RE-DISCOVER which nodes are
      exogenous sources.  Using the model's ``source_scores`` (per-node
      incoming-edge mass; low => likely a source), this is recall@L_S: the
      fraction of the true source nodes (indices 0..L_S-1) among the L_S
      nodes with the LOWEST incoming mass.  1.0 = perfect partition
      recovery; chance level ~ L_S/N.
    * ``dag/source_auroc``       -- ranking of true-source labels against
      negated source scores (threshold-free; 0.5 = chance).
    * ``dag/order_pair_acc_full`` / ``dag/order_kendall_full`` --
      HOMOGENEOUS mode only: causal-order agreement of the posterior's
      outgoing-edge mass with the true DAG (ancestor-pair accuracy and
      Kendall-style concordance with the true topological depth).
    * ``dag/gs_*``               -- HOMOGENEOUS + order-factorized G_S only:
      selectivity of the structural gate before the order mask (AUROC, open
      fraction per parent / ancestor / other class, spread of the start
      across nodes) and, with the geometric transitive correction, its mean
      weight per class, ``dag/gs_tc_selectivity`` (ancestor / parent weight)
      and ``dag/gs_tc_parents_cut`` (true parents receiving any weight).  With
      ``causal_order.enabled``, ``dag/order_pair_acc_hsic`` /
      ``dag/order_kendall_hsic`` score the detached residual-HSIC order
      estimate the same way.

    Enabled via ``training.log_dag_metrics: true``; cadence via
    ``training.dag_metrics_every_n_epochs`` (default 50).  Metrics are always
    logged at epoch 0 and at the final epoch (also on early stopping via
    ``on_train_end``), so short runs still produce the full column set.
    Never interrupts training: every failure path degrades to a warning.

    Coding Assistant: this class only loads masks, splits blocks and logs.
    All metric math lives in ``causaliT.metrics`` (imported as ``M``); add or
    change metrics there.

    Args:
        config:         Configuration dictionary (needs ``data.dataset``).
        data_dir:       Root data directory holding the true DAG masks.
        every_n_epochs: Evaluation cadence in epochs.
    """

    def __init__(self, config: dict, data_dir: str, every_n_epochs: int = 50):
        super().__init__()
        self.config = config
        self.data_dir = data_dir
        self.every_n_epochs = max(1, int(every_n_epochs))
        self._true_masks = None   # loaded in setup() {block: ndarray | None}
        self._true_full = None    # homogeneous mode: full (N, N) true DAG
        self._true_full_loaded = False
        # Binarisation threshold for the SHD metrics; same config key and
        # default as the end-of-run eval_attention_scores.
        self._dag_threshold = float(
            self.config.get("evaluation", {}).get("dag_threshold", 0.5)
        )
        self._warned_no_att = False
        self._warned_skip = set()  # blocks already warned about (one-shot)
        self._last_logged_epoch = None  # for the on_train_end fallback

    # -- helpers ---------------------------------------------------------
    def _load_true_masks(self):
        from causaliT.evaluation.eval_funs.helpers.eval_utils import _load_true_dag_mask
        dataset = self.config.get("data", {}).get("dataset")
        masks = {"cross": None, "self": None}
        if not dataset or not self.data_dir:
            logger.warning(
                "PeriodicDAGMetrics: no data.dataset in config or no data_dir "
                "(dataset=%r, data_dir=%r) - dag/* metrics will be absent "
                "from metrics.csv.", dataset, self.data_dir,
            )
            return masks
        for block, mask_type in (("cross", "dec_cross"), ("self", "dec_self")):
            try:
                masks[block] = _load_true_dag_mask(self.data_dir, dataset, mask_type)
            except Exception as e:   # pragma: no cover - diagnostics only
                logger.warning(
                    f"PeriodicDAGMetrics: true-mask load failed [{block}] "
                    f"({mask_type}, dataset={dataset}): {e}"
                )
        return masks

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str = None):
        """Eagerly load the true DAG masks and report, once, which dag/* blocks
        will be (un)available -- so a missing column in metrics.csv always has
        a matching WARNING in the training log."""
        if stage is not None and stage != "fit":
            return
        if self._true_masks is None:
            self._true_masks = self._load_true_masks()
        for block, mask in self._true_masks.items():
            if mask is None:
                logger.warning(
                    f"PeriodicDAGMetrics: no true DAG mask for block "
                    f"'{block}' (dataset="
                    f"{self.config.get('data', {}).get('dataset')!r}) - "
                    f"dag/*_{block} columns will be absent from metrics.csv."
                )

    def _log(self, pl_module: LightningModule, name: str, value) -> None:
        """Epoch-level log shorthand."""
        pl_module.log(name, float(value), on_step=False, on_epoch=True)

    # -- thresholded metrics (SHD) ---------------------------------------
    def _log_shd(self, pl_module: LightningModule, learned: "np.ndarray",
                 true: "np.ndarray", tag: str, is_cross: bool) -> int:
        """Log ``metrics.standard_shd`` + decomposition for one block.

        Same function as the end-of-run eval, so numbers are comparable.
        Returns the integer SHD (for ``dag/shd_total``).
        """
        res = M.standard_shd(learned, true, threshold=self._dag_threshold,
                             is_cross=is_cross)
        pl_module.log(f"dag/shd_{tag}", float(res["shd"]),
                      on_step=False, on_epoch=True)
        pl_module.log(f"dag/shd_missing_{tag}", float(res["missing"]),
                      on_step=False, on_epoch=True)
        pl_module.log(f"dag/shd_extra_{tag}", float(res["extra"]),
                      on_step=False, on_epoch=True)
        if not is_cross:
            pl_module.log(f"dag/shd_reversed_{tag}", float(res["reversed"]),
                          on_step=False, on_epoch=True)
        return int(res["shd"])

    def _log_homogeneous_metrics(self, pl_module: LightningModule,
                                 att_full: "np.ndarray"):
        """Homogeneous-mode-only metrics on the full (N, N) posterior.

        * ``dag/source_recall`` / ``dag/source_auroc`` -- did the model
          re-discover the S/X partition it was not given?  True sources are
          the first ``S_seq_len`` nodes; a node looks like a source when its
          incoming-edge mass (the model's ``source_scores``) is low.
        * ``dag/shd_full`` -- SHD of the full posterior against the full true
          DAG (S->X and X->X combined), reversal counting active.
        * ``dag/order_pair_acc_full`` / ``dag/order_kendall_full`` --
          causal-ORDER agreement of the posterior with the true DAG (see
          ``_log_order_metrics``).
        """
        import numpy as np
        n = att_full.shape[0]

        # --- source recall / auroc --------------------------------------
        L_S = getattr(pl_module, "S_seq_len", None)
        if L_S is not None and 0 < int(L_S) < n:
            L_S = int(L_S)
            try:
                sc = pl_module.source_scores(
                    torch.as_tensor(att_full)
                ).detach().cpu().numpy().ravel()
            except Exception:   # pragma: no cover - diagnostics only
                # Fallback: incoming-edge mass is all source_scores computes.
                sc = att_full.sum(axis=-1)
            if sc.shape[0] == n:
                true_src = np.zeros(n, dtype=float)
                true_src[:L_S] = 1.0
                # recall@L_S: fraction of true sources among the L_S nodes
                # with the LOWEST incoming-edge mass.
                pred_src = np.argsort(sc, kind="mergesort")[:L_S]
                pl_module.log("dag/source_recall",
                              float(true_src[pred_src].mean()),
                              on_step=False, on_epoch=True)
                pl_module.log("dag/source_auroc",
                              M.auroc(-sc, true_src),
                              on_step=False, on_epoch=True)

        # --- full-matrix SHD --------------------------------------------
        if not self._true_full_loaded:
            self._true_full_loaded = True
            dataset = self.config.get("data", {}).get("dataset")
            try:
                from causaliT.evaluation.eval_funs.helpers.eval_utils import (
                    _load_full_true_dag,
                )
                self._true_full = _load_full_true_dag(self.data_dir, dataset)
            except Exception as e:   # pragma: no cover - diagnostics only
                logger.warning(
                    f"PeriodicDAGMetrics: full true-DAG load failed "
                    f"(dataset={dataset}): {e}"
                )
            if self._true_full is None:
                logger.warning(
                    f"PeriodicDAGMetrics: no full true DAG mask (dataset="
                    f"{dataset!r}) - dag/shd_full will be absent from "
                    f"metrics.csv."
                )
        if self._true_full is not None:
            if self._true_full.shape == att_full.shape:
                self._log_shd(pl_module, att_full, self._true_full,
                              "full", is_cross=False)
                self._log_order_metrics(pl_module, att_full)
                self._log_sink_metrics(pl_module, att_full)
                self._log_order_errors(pl_module)
                self._log_gate_selectivity(pl_module)
            elif "full" not in self._warned_skip:
                self._warned_skip.add("full")
                logger.warning(
                    f"PeriodicDAGMetrics: shape mismatch [full] "
                    f"{att_full.shape} vs true {self._true_full.shape}; "
                    f"skipping dag/shd_full."
                )

    # -- sink discovery (mirror of the source metrics) --------------------
    def _log_sink_metrics(self, pl_module: LightningModule,
                          att_full: "np.ndarray"):
        """``dag/sink_recall`` (recall@K, K = #true sinks) and
        ``dag/sink_auroc``.  True sinks = nodes with no outgoing GT edge; a
        node looks like a sink when its OUTGOING-edge mass is low."""
        import numpy as np
        gt = np.asarray(self._true_full) > 0.5
        is_sink = gt.sum(axis=0) == 0                 # nobody has j as parent
        if is_sink.any() and not is_sink.all():
            out_mass = att_full.sum(axis=0)
            k = int(is_sink.sum())
            pred_sink = np.argsort(out_mass, kind="mergesort")[:k]
            pl_module.log("dag/sink_recall",
                          float(is_sink[pred_sink].mean()),
                          on_step=False, on_epoch=True)
            pl_module.log("dag/sink_auroc",
                          M.auroc(-out_mass, is_sink.astype(float)),
                          on_step=False, on_epoch=True)

    # -- per-node ordering error -----------------------------------------
    def _log_order_errors(self, pl_module: LightningModule):
        """SIGNED per-node ancestor-count error of the noiseless hard order.

        ``dag/order_err_{node} = #inferred ancestors - #true ancestors``
        (>0 = placed too late, <0 = too early), ancestors via transitive
        closure, from the order module's ``deterministic_order_mask``.
        Plus ``dag/order_err_mean_abs`` and ``dag/order_err_signed_mean``.
        """
        try:
            oa_get = getattr(pl_module.model, "order_attention", None)
            oa = oa_get() if callable(oa_get) else None
            if oa is None:
                return
            import numpy as np
            M_hard = oa.deterministic_order_mask().detach().cpu().numpy()
            n = M_hard.shape[0]
            if self._true_full.shape != (n, n):
                return
            anc_t = M._closure(self._true_full > 0.5).sum(1)
            anc_i = M._closure((M_hard.T > 0.5)).sum(1)   # M[i,j]: i before j
            err = anc_i - anc_t
            L_S = getattr(pl_module, "S_seq_len", 0) or 0
            names = ([f"S{k + 1}" for k in range(int(L_S))]
                     + [f"X{k + 1}" for k in range(n - int(L_S))])
            pl_module.log_dict(
                {f"dag/order_err_{names[i]}": float(err[i]) for i in range(n)},
                on_step=False, on_epoch=True)
            pl_module.log("dag/order_err_mean_abs", float(np.abs(err).mean()),
                          on_step=False, on_epoch=True)
            pl_module.log("dag/order_err_signed_mean", float(err.mean()),
                          on_step=False, on_epoch=True)
        except Exception as e:   # pragma: no cover - diagnostics only
            if "order_err" not in self._warned_skip:
                self._warned_skip.add("order_err")
                logger.warning(f"PeriodicDAGMetrics: order-error metrics failed: {e}")

    # -- G_S selectivity (order-factorized selector) -----------------------
    def _log_gate_selectivity(self, pl_module: LightningModule):
        """``dag/gs_*``: selectivity of the structural gate G_S itself.

        Reads ``pi_S`` (P(gate open), BEFORE the order mask) of the order
        block, child <- parent, and the last transitive-correction weights
        when the geometric G_S has the correction on (see
        ``metrics.gate_selectivity_metrics``).  No-op without G_S.
        """
        try:
            oa_get = getattr(pl_module.model, "order_attention", None)
            oa = oa_get() if callable(oa_get) else None
            if oa is None or not getattr(oa, "struct_selector_on", False):
                return
            with torch.no_grad():
                gate = oa.edge_prob().detach().cpu().numpy().T     # child <- parent
            W = getattr(oa, "last_transitive_W", None)
            W = None if W is None else W.detach().cpu().numpy()
            if gate.shape != self._true_full.shape:
                return
            res = M.gate_selectivity_metrics(gate, self._true_full, W,
                                             threshold=getattr(oa, "existence_threshold", 0.5))
            for key, value in res.items():
                self._log(pl_module, f"dag/gs_{key}", value)
        except Exception as e:   # pragma: no cover - diagnostics only
            if "gate_sel" not in self._warned_skip:
                self._warned_skip.add("gate_sel")
                logger.warning(f"PeriodicDAGMetrics: G_S selectivity metrics failed: {e}")

    # -- causal-order agreement ------------------------------------------
    def _log_order_metrics(self, pl_module: LightningModule,
                           att_full: "np.ndarray"):
        """Log causal-order agreement of the posterior (and of the diagnostic
        HSIC order estimate, when ``causal_order.enabled``) with the true DAG.

        * ``dag/order_pair_acc_full`` / ``dag/order_kendall_full`` -- order
          implied by the posterior's OUTGOING-edge mass (att[i, j] = P(j->i),
          so column sums measure how much j is attended to as a parent).
        * ``dag/order_pair_acc_hsic`` / ``dag/order_kendall_hsic`` -- same
          agreement for the detached residual-HSIC order scores
          (``pl_module._last_causal_order.scores``); scores the ordering the
          key-scale prior ACTS on, separately from the posterior it tilts.
        """
        import numpy as np
        try:
            up_post = att_full.sum(axis=0)      # outgoing-edge mass
            pair_acc, kendall = M.order_agreement(up_post, self._true_full)
            pl_module.log("dag/order_pair_acc_full", pair_acc,
                          on_step=False, on_epoch=True)
            pl_module.log("dag/order_kendall_full", kendall,
                          on_step=False, on_epoch=True)
        except Exception as e:   # pragma: no cover - diagnostics only
            if "order" not in self._warned_skip:
                self._warned_skip.add("order")
                logger.warning(
                    f"PeriodicDAGMetrics: order metrics failed: {e}")
        co = getattr(pl_module, "_last_causal_order", None)
        scores = getattr(co, "scores", None) if co is not None else None
        if scores is None:
            return
        try:
            s = scores.detach().cpu().numpy().astype(float).ravel()
            if s.shape[0] != self._true_full.shape[0]:
                return
            pair_acc, kendall = M.order_agreement(s, self._true_full)
            pl_module.log("dag/order_pair_acc_hsic", pair_acc,
                          on_step=False, on_epoch=True)
            pl_module.log("dag/order_kendall_hsic", kendall,
                          on_step=False, on_epoch=True)
        except Exception as e:   # pragma: no cover - diagnostics only
            if "order_hsic" not in self._warned_skip:
                self._warned_skip.add("order_hsic")
                logger.warning(
                    f"PeriodicDAGMetrics: HSIC order metrics failed: {e}")


    # -- lifecycle -------------------------------------------------------
    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch
        max_epochs = getattr(trainer, "max_epochs", None)
        is_final = max_epochs is not None and epoch == max_epochs - 1
        if epoch % self.every_n_epochs != 0 and not is_final:
            return
        self._log_dag_metrics(trainer, pl_module)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule):
        # Fallback for early stopping / cadence misses: guarantee one final
        # log so the dag/* columns always end the run with a value.
        if trainer.sanity_checking:
            return
        if self._last_logged_epoch == trainer.current_epoch:
            return
        try:
            self._log_dag_metrics(trainer, pl_module)
        except Exception as e:  # pragma: no cover - diagnostics only
            logger.warning(f"PeriodicDAGMetrics: final-epoch log failed: {e}")

    # Train-epoch end: ``_last_att_mean`` is stashed by ``_step`` on every
    # forward pass, so it is guaranteed fresh here.
    def _log_dag_metrics(self, trainer: Trainer, pl_module: LightningModule):
        import numpy as np

        att = getattr(pl_module, "_last_att_mean", None)
        if att is None:
            if not self._warned_no_att:
                self._warned_no_att = True
                logger.warning(
                    "PeriodicDAGMetrics: no attention posterior stashed on the "
                    "module (_last_att_mean is None) - dag/* metrics will be "
                    "absent from metrics.csv."
                )
            return
        self._last_logged_epoch = trainer.current_epoch

        if self._true_masks is None:
            self._true_masks = self._load_true_masks()

        # Split the posterior into the canonical S->X / X->X blocks using the
        # model's own shape-aware splitter (handles homogeneous (N, N) too).
        try:
            blocks = pl_module.split_attention_blocks(att.unsqueeze(0))
            learned = {
                "cross": blocks.get("s_to_x"),
                "self": blocks.get("x_to_x"),
            }
        except Exception as e:   # pragma: no cover - diagnostics only
            logger.warning(f"PeriodicDAGMetrics: attention split failed: {e}")
            return

        shd_total = 0
        n_shd_blocks = 0
        for block, mat in learned.items():
            true = self._true_masks.get(block)
            if mat is None or true is None:
                continue
            arr = mat.detach().cpu().numpy()
            arr = arr[0] if arr.ndim == 3 else arr
            if arr.shape != true.shape:
                logger.warning(
                    f"PeriodicDAGMetrics: shape mismatch [{block}] "
                    f"{arr.shape} vs true {true.shape}; skipping."
                )
                continue

            # Threshold-free quality (see metrics.attention_mass_metrics).
            mass = M.attention_mass_metrics(arr, true)
            if not mass:
                continue
            for key, value in mass.items():
                self._log(pl_module, f"dag/{key}_{block}", value)
            # Thresholded SHD: noisy on a near-uniform posterior early in
            # training, but directly comparable with eval_attention_scores.
            shd_total += self._log_shd(pl_module, arr, true, block,
                                       is_cross=(block == "cross"))
            n_shd_blocks += 1

        # Aggregate SHD over the blocks that produced one.
        if n_shd_blocks:
            pl_module.log("dag/shd_total", float(shd_total),
                          on_step=False, on_epoch=True)

        # Homogeneous mode only: full-(N, N)-matrix SHD and source recall
        # (split mode keeps the S/X prior, so "did we learn the sources?"
        # is only meaningful when the model had to re-discover them).
        if bool(getattr(pl_module, "homogeneous_nodes", False)):
            arr_full = att.detach().cpu().numpy()
            arr_full = arr_full[0] if arr_full.ndim == 3 else arr_full
            if arr_full.ndim == 2 and arr_full.shape[0] == arr_full.shape[1]:
                self._log_homogeneous_metrics(pl_module, arr_full)


class HSICClassMetrics(PeriodicDAGMetrics):
    """Log PRE-WEIGHTING HSIC nodal contributions split by causal class.

    Reads the raw pair HSIC matrix stashed by the forecaster
    (``_last_hsic_pair_mat``, detached, NaN = excluded pair) and reports,
    per block, the NaN-safe MEAN of the raw HSIC over each class of the
    true-DAG partition -- the same parents/ancestors/descendants/others
    partition as ``dag/mass_on_*``, but for the EVIDENCE (the H values the
    weighting rules tilt by), not the attention mass:

    * ``hsic_class/parents_self``      -- should fall to the independence
      floor as parents get fitted (coverage signal under a growing top-k);
    * ``hsic_class/descendants_self``  -- must stay strictly ABOVE the floor
      (irreducible under an ANM): the quantitative "reintroducing a
      descendant is expensive" check;
    * ``hsic_class/ancestors_self`` / ``hsic_class/others_self`` -- the
      transitive-proxy and unrelated floors;
    * ``hsic_class/parents_cross`` / ``hsic_class/others_cross`` -- the S->X
      block has no transitive structure, parents vs others only;
    * ``hsic_class/n_*``               -- cell counts, logged once.

    Block extraction mirrors ``split_attention_blocks``: split mode
    ``(n_X, L_S + L_X)`` cuts columns at ``L_S``; homogeneous mode
    ``(N, N)`` takes X-child rows first (``[L_S:]``), then S/X columns.

    Same gating/cadence as ``PeriodicDAGMetrics`` (``training.log_dag_metrics``,
    ``dag_metrics_every_n_epochs``), epoch 0 + final-epoch guarantee, and it
    never interrupts training: a missing matrix (non-softmax aggregation)
    warns once and produces no columns.
    """

    def __init__(self, config: dict, data_dir: str, every_n_epochs: int = 50):
        super().__init__(config, data_dir, every_n_epochs)
        self._warned_no_mat = False
        self._counts_logged = False

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch
        max_epochs = getattr(trainer, "max_epochs", None)
        is_final = max_epochs is not None and epoch == max_epochs - 1
        if epoch % self.every_n_epochs != 0 and not is_final:
            return
        self._log_hsic_class_metrics(trainer, pl_module)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.sanity_checking:
            return
        if self._last_logged_epoch == trainer.current_epoch:
            return
        try:
            self._log_hsic_class_metrics(trainer, pl_module)
        except Exception as e:  # pragma: no cover - diagnostics only
            logger.warning(f"HSICClassMetrics: final-epoch log failed: {e}")

    def _log_hsic_class_metrics(self, trainer: Trainer, pl_module: LightningModule):
        import numpy as np

        H = getattr(pl_module, "_last_hsic_pair_mat", None)
        if H is None:
            if not self._warned_no_mat:
                self._warned_no_mat = True
                logger.warning(
                    "HSICClassMetrics: no pair HSIC matrix stashed on the "
                    "module (_last_hsic_pair_mat is None) - hsic_class/* "
                    "metrics need an attw_softmax aggregation branch; "
                    "columns will be absent from metrics.csv."
                )
            return
        self._last_logged_epoch = trainer.current_epoch

        if self._true_masks is None:
            self._true_masks = self._load_true_masks()

        arr = H.detach().cpu().numpy().astype(float)
        arr = arr[0] if arr.ndim == 3 else arr
        homogeneous = bool(getattr(pl_module, "homogeneous_nodes", False))
        L_S = getattr(pl_module, "S_seq_len", None)
        if L_S is None:
            if not self._warned_no_mat:
                self._warned_no_mat = True
                logger.warning(
                    "HSICClassMetrics: module has no S_seq_len; cannot split "
                    "the pair matrix into blocks - hsic_class/* absent."
                )
            return
        if homogeneous:
            # (N, N): X-child rows first, then S / X parent columns.
            blocks = {"cross": arr[L_S:, :L_S], "self": arr[L_S:, L_S:]}
        else:
            # (n_X, L_S + L_X): cut columns at L_S.
            blocks = {"cross": arr[:, :L_S], "self": arr[:, L_S:]}

        for block, mat in blocks.items():
            true = self._true_masks.get(block)
            if true is None:
                continue   # setup() already warned about the missing mask
            if mat.shape != true.shape:
                if block not in self._warned_skip:
                    self._warned_skip.add(block)
                    logger.warning(
                        f"HSICClassMetrics: shape mismatch [{block}] "
                        f"{mat.shape} vs true {true.shape}; skipping."
                    )
                continue
            for cls, (mean, count) in M.class_means(mat, true).items():
                self._log(pl_module, f"hsic_class/{cls}_{block}", mean)
                if not self._counts_logged:
                    self._log(pl_module, f"hsic_class/n_{cls}_{block}", count)
        self._counts_logged = True


class MetricsAggregator(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        trainer.logger.log_metrics(
            trainer.callback_metrics,
            step=trainer.current_epoch
        )
