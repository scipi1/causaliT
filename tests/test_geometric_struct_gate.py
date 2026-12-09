"""Geometric G_S and its transitive correction (OrderFactorizedSelfAttention).

Covers
------
1. Start state: the geometric gate reproduces the free gate's posterior on
   EVERY pair, at any offset and for ANY order (equal start across nodes).
2. Budget: one unit query per child, so raising one parent lowers the rest.
3. Transitive correction: silent at the centroid init; on a posterior that
   resembles the truth it suppresses mediated edges and spares the parents;
   it is a strict no-op when off; non-geometric G_S raises "Not supported".
4. Wiring: parameter routing, gradient-flow group, layer integration.
5. Metric: ``metrics.gate_selectivity_metrics``.
"""

import math

import numpy as np
import pytest
import torch

from causaliT import metrics as M
from causaliT.core.modules.order_factorized_attention import OrderFactorizedSelfAttention
from causaliT.training.core import gradient_flow as gflow
from causaliT.training.core.gradient_routing import _is_structural_param

N, E, B = 5, 4, 3
TC = {"alpha": 0.5, "delta": 0.5, "tnorm": "min", "margin": True, "symmetric": True}


def _module(param="geometric", tc=None, n=N, init_logit=0.5, **kw):
    torch.manual_seed(0)
    return OrderFactorizedSelfAttention(
        num_nodes=n, struct_gate_opt="gated", struct_gate_param=param,
        struct_att_selector_init_logit=init_logit, order_r_init="random",
        transitive_cfg=tc, **kw)


def _qkv(n=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, n, E, generator=g).expand(B, n, E).clone()
    k = torch.randn(1, n, E, generator=g).expand(B, n, E).clone()
    v = torch.randn(B, n, 2, generator=g)
    return q, k, v


def _set_order(m, order):
    """Fix the noiseless order: ``order`` lists nodes earliest first."""
    s = torch.zeros(m.num_nodes)
    for rank, node in enumerate(order):
        s[node] = float(m.num_nodes - rank)
    with torch.no_grad():
        m.order_scores.copy_(s)


def _set_queries(m, parents):
    """Child i's query points at ``parents[i]`` (child <- parent), plus noise.

    A parent given as ``(j, w)`` gets component ``w`` (default 1.0)."""
    q = torch.full((m.num_nodes, m.num_nodes), 0.02)
    for child, ps in parents.items():
        for p in ps:
            j, w = p if isinstance(p, tuple) else (p, 1.0)
            q[child, j] = w
    with torch.no_grad():
        m.struct_gate_query.copy_(q)


# A chain 0 -> 1 -> 2 (true), with a WEAKER leaked indirect edge 0 -> 2 (as
# in the real X5 row: true edges 0.80 / 0.65, the indirect one 0.44).  A leak
# as strong as the chain's weakest link is left alone by the margin gate.
CHAIN = {1: [0], 2: [1, (0, 0.5)]}


# =============================================================================
# 1. Start state
# =============================================================================

@pytest.mark.parametrize("n", [3, 5, 20])
@pytest.mark.parametrize("offset", [0.0, -4.5, -1.3])
def test_geometric_start_matches_free_gate_on_every_pair(n, offset):
    geo, free = _module(n=n), _module(param="free", n=n)
    geo.set_struct_gate_offset(offset)
    free.set_struct_gate_offset(offset)
    with torch.no_grad():
        assert torch.allclose(geo.edge_prob(), free.edge_prob(), atol=1e-6)


def test_start_is_independent_of_the_order():
    """The centroid init gives every allowed edge the same posterior,
    whatever the order (no dependence on the number of upstream nodes)."""
    m = _module()
    vals = []
    for order in ([0, 1, 2, 3, 4], [4, 2, 0, 3, 1]):
        _set_order(m, order)
        with torch.no_grad():
            P = m.structure_posterior()                  # child <- parent
        allowed = P[P > 0]
        assert torch.allclose(allowed, allowed[0].expand_as(allowed), atol=1e-6)
        vals.append(float(allowed[0]))
    assert vals[0] == pytest.approx(vals[1], abs=1e-6)


def test_geometric_owns_no_free_logits_and_rejects_bad_configs():
    m = _module()
    assert m.struct_gate_logits is None
    assert m.struct_gate_query.shape == (N, N)
    assert m.struct_gate_log_scale.shape == (N,)
    with pytest.raises(ValueError, match="requires structure gate_opt='gated'"):
        OrderFactorizedSelfAttention(num_nodes=N, struct_gate_opt="none",
                                     struct_gate_param="geometric")
    with pytest.raises(ValueError, match="positive centroid score"):
        _module(init_logit=-5.0)
    with pytest.raises(ValueError, match="struct_gate_param must be one of"):
        _module(param="banana")


# =============================================================================
# 2. Budget
# =============================================================================

def test_budget_raising_one_parent_lowers_the_others():
    m = _module()
    with torch.no_grad():
        before = m.edge_prob()[:, 0].clone()            # child 0's gates
        m.struct_gate_query[0, 1] += 2.0                 # push parent 1
        after = m.edge_prob()[:, 0]
    assert after[1] > before[1]
    others = [j for j in range(N) if j not in (0, 1)]
    assert torch.all(after[others] < before[others])


def test_directed_gate_rows_are_independent():
    """Unlike the free symmetric gate, child i's gate on j is not child j's on i."""
    m = _module()
    with torch.no_grad():
        m.struct_gate_query[0, 1] += 2.0
        p = m.edge_prob()                                # source -> target
    assert p[1, 0] > p[0, 1] + 1e-3


# =============================================================================
# 3. Transitive correction
# =============================================================================

def test_correction_is_silent_at_the_centroid_init():
    m = _module(tc=TC)
    off = _module()
    _set_order(m, list(range(N)))
    _set_order(off, list(range(N)))
    with torch.no_grad():
        p_on, p_off = m.edge_prob(), off.edge_prob()
    assert float(m.last_transitive_W.max()) == 0.0
    assert torch.equal(p_on, p_off)


def test_correction_suppresses_the_mediated_edge_and_spares_parents():
    m, ref = _module(tc=TC), _module()
    for x in (m, ref):
        _set_order(x, [0, 1, 2, 3, 4])
        _set_queries(x, CHAIN)
        x.set_struct_gate_offset(-1.0)
    with torch.no_grad():
        p_on, p_off = m.edge_prob(), ref.edge_prob()     # source -> target
        W = m.last_transitive_W                          # child <- parent
    assert float(W[2, 0]) > 0.0                          # 0 -> 2 mediated by 1
    assert float(W[1, 0]) == 0.0 and float(W[2, 1]) == 0.0   # parents untouched
    assert float(p_on[0, 2]) < float(p_off[0, 2])        # indirect edge lowered
    assert float(p_on[1, 2]) > float(p_off[1, 2])        # freed budget -> parent


def test_margin_spares_a_direct_edge_as_strong_as_its_path():
    """A shielded edge (direct AND mediated) is kept while it is no weaker
    than the chain's weakest link: the only protection of real shortcuts."""
    m = _module(tc=TC)
    _set_order(m, [0, 1, 2, 3, 4])
    _set_queries(m, {1: [0], 2: [1, 0]})
    m.set_struct_gate_offset(-1.0)
    with torch.no_grad():
        m.edge_prob()
    assert float(m.last_transitive_W[2, 0]) == 0.0


def test_correction_keeps_the_query_gradient():
    m = _module(tc=TC)
    _set_order(m, [0, 1, 2, 3, 4])
    _set_queries(m, CHAIN)
    m.set_struct_gate_offset(-1.0)
    m.edge_prob()[1, 2].backward()
    g = m.struct_gate_query.grad
    assert g is not None and float(g.abs().sum()) > 0.0


def test_oracle_posterior_never_cuts_true_parents():
    """Transitively reduced DAG, posterior at the truth: W hits only the
    ancestor (non-parent) pairs."""
    n = 6
    parents = {1: [0], 2: [1], 3: [2], 4: [1, 3], 5: [4]}
    m = _module(tc={**TC, "symmetric": False}, n=n)
    _set_order(m, list(range(n)))
    _set_queries(m, parents)
    m.set_struct_gate_offset(-1.0)
    with torch.no_grad():
        m.edge_prob()
        W = m.last_transitive_W.numpy()
    true = np.zeros((n, n), bool)
    for c, ps in parents.items():
        true[c, ps] = True
    closure = M._closure(true)
    assert (W[true] == 0).all()
    assert (W[~closure] == 0).all()                      # nothing outside ancestors
    assert (W[closure & ~true] > 0).any()


def test_correction_off_is_bit_identical_to_the_plain_geometric_gate():
    q, k, v = _qkv()
    a, b = _module(), _module()
    for x in (a, b):
        x.train()
        x.set_stage_policy("structure", order_sampling="hard_st")
        x.resample(torch.Generator().manual_seed(3))
    a._noise = b._noise
    oa, pa, _ = a(q, k, v)
    ob, pb, _ = b(q, k, v)
    assert torch.equal(oa, ob) and torch.equal(pa, pb)
    assert a.last_transitive_W is None


@pytest.mark.parametrize("opt", ["gated", "directional_free", "none"])
def test_non_geometric_gate_raises_not_supported(opt):
    with pytest.raises(NotImplementedError, match="Not supported"):
        OrderFactorizedSelfAttention(num_nodes=N, struct_gate_opt=opt,
                                     struct_gate_param="free", transitive_cfg=TC)
    m = OrderFactorizedSelfAttention(num_nodes=N, struct_gate_opt="gated")
    with pytest.raises(NotImplementedError, match="Not supported"):
        m.structure_posterior()


def test_transitive_cfg_validation():
    with pytest.raises(ValueError, match="unknown keys"):
        _module(tc={"eta": 4.0})
    with pytest.raises(ValueError, match="target COSINE"):
        _module(tc={"delta": 2.1})


def test_forward_runs_in_every_stage_and_eval_is_a_dag():
    q, k, v = _qkv()
    m = _module(tc=TC)
    for stage, osamp in (("structure", "hard_st"), ("structure", "soft"),
                         ("recon", "guided"), ("recon", "hard")):
        m.train()
        m.set_stage_policy(stage, order_sampling=osamp)
        m.resample(torch.Generator().manual_seed(1))
        out, post, aux = m(q, k, v)
        assert out.shape == (B, N, 2) and post.shape == (B, N, N)
        assert torch.isfinite(aux["l0_penalty"])
    m.eval()
    m.set_stage_policy("recon", order_sampling="hard")
    with torch.no_grad():
        m(q, k, v)
    adj = (m.last_applied_A[0] > 0).transpose(0, 1).float()
    assert float(torch.linalg.matrix_power(adj, N).abs().sum()) == 0.0



# =============================================================================
# 4. Wiring
# =============================================================================

def test_geometric_parameters_are_structural_and_in_the_struct_gate_group():
    for name in ("model.attention.inner_attention.struct_gate_query",
                 "model.attention.inner_attention.struct_gate_log_scale"):
        assert _is_structural_param(name)
    names = [n for n, _ in gflow.group_params(_module(), "struct_gate")]
    assert set(names) == {"struct_gate_query", "struct_gate_log_scale"}
    mask = gflow.read_mask("x.struct_gate_query", torch.zeros(N, N))
    assert mask is not None and not bool(mask.diagonal().any())


def test_layer_integration_homogeneous():
    from tests.test_atsel_homogeneous import _forward, _make_model

    model = _make_model(self_attention_type="OrderFactorizedSelfAttention",
                        struct_gate_opt="gated", struct_gate_param="geometric",
                        struct_att_selector_init_logit=0.5,
                        transitive_correction=True)
    oa = model.order_attention()
    assert oa.geometric and oa.transitive_cfg is not None
    # The layer runs the correction inside the block, never via the probe.
    assert model._transitive_in_order_block
    model.train()
    oa.set_stage_policy("structure", order_sampling="hard_st")
    model.resample()
    pred = _forward(model)[0]
    pred.sum().backward()
    assert oa.last_transitive_W is not None
    assert oa.struct_gate_query.grad is not None


def test_layer_integration_free_gate_with_correction_raises():
    from tests.test_atsel_homogeneous import _make_model

    with pytest.raises(NotImplementedError, match="Not supported"):
        _make_model(self_attention_type="OrderFactorizedSelfAttention",
                    struct_gate_opt="gated", transitive_correction=True)


# =============================================================================
# 5. Metric
# =============================================================================

def test_gate_selectivity_metrics_classes():
    true = np.zeros((3, 3))
    true[1, 0] = true[2, 1] = 1                          # 0 -> 1 -> 2
    gate = np.full((3, 3), 0.4)
    gate[1, 0] = gate[2, 1] = 0.9                        # parents open
    gate[2, 0] = 0.6                                     # ancestor open
    W = np.zeros((3, 3))
    W[2, 0] = 0.2
    res = M.gate_selectivity_metrics(gate, true, W)
    assert res["gate_open_parent"] == 1.0
    assert res["gate_open_ancestor"] == 1.0
    assert res["gate_open_other"] == 0.0
    assert res["gate_auroc"] == pytest.approx(1.0)
    assert res["tc_w_ancestor"] == pytest.approx(0.2)
    assert res["tc_parents_cut"] == 0.0
    assert math.isnan(res["tc_selectivity"])             # no weight on parents
    assert M.gate_selectivity_metrics(np.zeros((2, 3)), np.zeros((2, 3))) == {}

