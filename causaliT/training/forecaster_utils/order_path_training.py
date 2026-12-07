"""Independent forward policies and weight-protected order-score surgery.

Policy source of truth (set once per phase by the adaptive trainer, or at
model build time):

* ``model.structure_order_sampling``: sampling of every structural forward
  (``adaptive_training.structure.order_sampling``; soft | hard_st).
* ``model.reconstruction_order_sampling``: sampling of reconstruction
  forwards in the current phase (none | random | guided | ...).
* ``model.prediction_policy``: which of the two the PREDICTION forward of
  the current phase uses ("recon" | "structure").  All reconstruction
  metrics are computed on that prediction (Y_hat = f(X)).

Call sites use :func:`structural_forward` / :func:`prediction_forward`
instead of reading the config themselves.
"""
from contextlib import contextmanager

import torch

PREDICTION_POLICIES = ("recon", "structure")


def structure_sampling(model):
    """Structural forward sampling of ``model`` (default: soft)."""
    sampling = getattr(model, 'structure_order_sampling', 'soft')
    return sampling if sampling in ('soft', 'hard_st') else 'soft'


def structural_forward(model):
    """Context of a structural forward under the model's structure sampling."""
    return forward_policy(model, structural=True, order_sampling=structure_sampling(model))


def prediction_is_structural(model):
    """True when the current phase predicts with the structural forward."""
    policy = getattr(model, 'prediction_policy', 'recon')
    if policy not in PREDICTION_POLICIES:
        raise ValueError(f"prediction_policy must be one of {PREDICTION_POLICIES}, "
                         f"got {policy!r}.")
    return policy == 'structure'


def prediction_forward(model):
    """Context of THE prediction forward of the current phase."""
    if prediction_is_structural(model):
        return structural_forward(model)
    return forward_policy(model, structural=False)


@contextmanager
def forward_policy(model, structural, order_sampling='soft'):
    """Switch the stage policy temporarily, retaining this forward's caches.

    The order-factorized block applies BKD in reconstruction forwards only,
    so no BKD toggling is needed for it; other BKD modules of the model
    (e.g. the cross block) are disabled in structural forwards and their
    annealing clock is restored afterwards.  The G_R sampling mode is left
    unchanged (G_R is the same regressor in both stages).
    """
    if order_sampling not in ('soft', 'hard_st'):
        raise ValueError('Separate structure forward supports soft or hard_st.')
    oa = model.order_attention()
    policy = oa.policy_state()
    modules = [m for m in model.modules()
               if hasattr(m, 'set_bkd_phase_active') and m is not oa]
    states = [(m, getattr(m, '_bkd_phase_active', True),
               (m._bkd_step.clone() if torch.is_tensor(getattr(m, '_bkd_step', None))
                else getattr(m, '_bkd_step', None))) for m in modules]
    try:
        # Hard-ST evaluation uses the noiseless hard edge (eval forward).
        sampling = ('hard' if order_sampling == 'hard_st' and not model.training
                    else order_sampling) if structural else 'none'
        if not structural and getattr(model, 'random_reconstruction_order', False):
            sampling = 'random'
        if not structural:
            sampling = getattr(model, 'reconstruction_order_sampling', sampling)
        oa.set_stage_policy('structure' if structural else 'recon',
                            order_sampling=sampling)
        for m, _, _ in states:
            m.set_bkd_phase_active(not structural and sampling not in ('random', 'guided'))
        yield
    finally:
        oa.restore_policy(policy)
        for m, active, clock in states:
            m.set_bkd_phase_active(active)
            if structural and clock is not None:
                m._bkd_step = clock


@torch.no_grad()
def graph_supports(edges):
    """Detached loss supports from a hard edge matrix (source -> target).

    Returns ``(unconnected, selected, has_cycle)``, each ``(N, N)``:

    * ``unconnected[i, j]`` = 1 if no directed path joins i and j in either
      direction (full transitive closure).  Both are non-descendants of each
      other, so both directed C tests are valid and order-free.
    * ``selected[i, j]`` = 1 if the pair carries a selected edge in either
      direction (support of the anti-causal term).
    * ``has_cycle``: True if the closure has a non-zero diagonal (possible
      for directional_free draws); cycle members count as connected.
    """
    n = edges.shape[0]
    off = 1.0 - torch.eye(n, device=edges.device, dtype=edges.dtype)
    e = (edges.detach() > 0.5).to(edges.dtype) * off
    reach = e.clone()
    for _ in range(max(1, (n - 1).bit_length())):
        nxt = ((reach + reach @ reach) > 0).to(edges.dtype)
        if torch.equal(nxt, reach):
            break
        reach = nxt
    has_cycle = bool((torch.diagonal(reach) > 0).any())
    connected = ((reach + reach.T) > 0).to(edges.dtype)
    unconnected = (1.0 - connected) * off
    selected = ((e + e.T) > 0).to(edges.dtype)
    return unconnected, selected, has_cycle


def protect_weight(weight, residual):
    """Remove only the residual projection opposing the weight gradient."""
    dot = (weight * residual).sum()
    norm2 = weight.square().sum()
    if dot < 0 and norm2 > 1e-24:
        return residual - dot / norm2 * weight
    return residual


# Order-path combination rules (training.gradient_flow.path_combine /
# adaptive_training.<phase>.gradient_flow.path_combine).  'off' = g_w + g_r.
PATH_SURGERY_RULES = ("off", "protect_weight", "and")


def combine_paths(weight, residual, rule):
    """Combine the weight- and residual-path gradients of the order scores.

    Rules:
        off             g_w + g_r (plain sum)
        protect_weight  g_w + protect_weight(g_w, g_r) (global, one-sided)
        and             element-wise AND: an entry moves only where both
                        paths push it in the same direction (sign(g_w) ==
                        sign(g_r)), by g_w + g_r; disagreeing entries get 0.
                        Each kept entry descends both path losses (first
                        order), so neither path loss is increased.

    Returns ``(gradient, agree_frac)``; ``agree_frac`` is the fraction of
    kept entries for ``and`` and None otherwise.
    """
    if rule == "off":
        return weight + residual, None
    if rule == "protect_weight":
        return weight + protect_weight(weight, residual), None
    if rule == "and":
        agree = (torch.sign(weight) == torch.sign(residual)).to(weight.dtype)
        return agree * (weight + residual), agree.mean()
    raise ValueError(f"path surgery rule must be one of {PATH_SURGERY_RULES}, got {rule!r}.")