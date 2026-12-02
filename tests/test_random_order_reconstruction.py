"""Uniform random-order reconstruction and separate-forward routing."""
import torch

from causaliT.core.modules.order_factorized_attention import OrderFactorizedSelfAttention
from causaliT.training.forecaster_utils.order_path_training import forward_policy
from causaliT.training.adaptive_utils.stage_policy import parse_stage_policy


def test_random_mask_counts_scores_and_step_reuse():
    m = OrderFactorizedSelfAttention(num_nodes=20)
    m.train()
    m.resample(torch.Generator().manual_seed(3))
    mask = m.random_reconstruction_mask()
    assert torch.equal(mask.sum(0).sort().values, torch.arange(20).float())
    assert torch.equal(mask + mask.T, 1 - torch.eye(20))
    assert not mask.requires_grad
    with torch.no_grad():
        m.order_scores.add_(torch.arange(20) * 100)
    torch.testing.assert_close(mask, m.random_reconstruction_mask())
    m.resample(torch.Generator().manual_seed(4))
    assert not torch.equal(mask, m.random_reconstruction_mask())


def test_eval_seed_reproducible_without_global_rng():
    m = OrderFactorizedSelfAttention(num_nodes=20).eval()
    before = torch.random.get_rng_state().clone()
    mask = m.random_reconstruction_mask()
    m._bkd_eval_step.zero_()
    torch.testing.assert_close(mask, m.random_reconstruction_mask())
    assert torch.equal(before, torch.random.get_rng_state())


def test_forward_bypasses_bkd_and_structural_gradients():
    m = OrderFactorizedSelfAttention(num_nodes=5, batch_key_dropout=0.99)
    m.train()
    m.set_stage_policy('recon', gate_sampling='soft', order_sampling='random')
    q = torch.randn(2, 5, 4, requires_grad=True)
    v = torch.randn(2, 5, 3, requires_grad=True)
    out, _, _ = m(q, q, v)
    out.square().sum().backward()
    assert m.last_bkd_keep is None
    assert m.order_scores.grad is None
    assert v.grad is not None and v.grad.abs().sum() > 0


def test_policy_parser_and_separate_forward():
    pol = parse_stage_policy({'recon': {'order_sampling': 'random'}})
    assert pol['phases']['warmup']['order_sampling'] == 'random'
    from types import SimpleNamespace
    oa = OrderFactorizedSelfAttention(num_nodes=5)
    model = SimpleNamespace(order_attention=lambda: oa, modules=lambda: [oa],
                            training=True, random_reconstruction_order=True)
    original = oa.policy_state()
    with forward_policy(model, structural=False):
        assert oa.order_sampling == 'random'
    assert oa.policy_state() == original
    with forward_policy(model, structural=True, order_sampling='hard_st'):
        assert oa.order_sampling == 'hard_st'