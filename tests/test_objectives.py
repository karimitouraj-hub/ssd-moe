"""CPU checks for router objectives, corpus statistics, and disk order."""

import json
import math

import pytest
import torch

from ssd_moe.losses import (
    LossWeights,
    balance_loss,
    coactivation_loss,
    lookahead_loss,
    sticky_loss,
    unified_loss,
    working_set_loss,
)
from ssd_moe.packer import RoutingStats, greedy_permutation


def test_partial_windows_keep_sequences_separate():
    p = torch.tensor(
        [[[[0.1, 0.9], [0.3, 0.7], [0.5, 0.5], [0.9, 0.1]],
          [[0.4, 0.6], [0.6, 0.4], [0.7, 0.3], [0.8, 0.2]]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    # With width 3 and phase 1, each sequence has two windows of length 2.
    expected = (1 - (1 - p.reshape(4, 2, 2)).prod(1)).sum(-1).mean()
    actual = working_set_loss(p, window=3, phase=1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, p)[0], torch.autograd.grad(expected, p)[0])
    assert sticky_loss(p.detach()).item() == pytest.approx((0.2 + 0.2 + 0.4 + 0.2 + 0.1 + 0.1) / 6)
    assert sticky_loss(p[:, :, :1]).item() == 0
    with pytest.raises(ValueError):
        working_set_loss(p, window=1, phase=1)


def test_probability_endpoints_and_kl_target():
    p = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.bfloat16, requires_grad=True)
    q = torch.tensor([[[[0.0, 1.0]]]], dtype=torch.bfloat16, requires_grad=True)
    loss = working_set_loss(p) + lookahead_loss(p, q)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()

    p = torch.tensor([[[[0.3, 0.7]]]], requires_grad=True)
    q = torch.tensor([[[[0.6, 0.4]]]], requires_grad=True)
    kl = lookahead_loss(p, q, lambda_surprise=0.0)
    assert kl.item() == pytest.approx(0.3 * math.log(0.5) + 0.7 * math.log(1.75))
    kl.backward()
    assert not p.grad.any() and q.grad.any()
    lookahead_loss(p, q).backward()
    torch.testing.assert_close(p.grad, 1 - q)


def test_coactivation_and_unified_loss():
    p = torch.arange(1, 9, dtype=torch.float32).reshape(1, 1, 1, 8) / 36
    p.requires_grad_()
    grouped = torch.tensor([[[[0.25] * 4 + [0.0] * 4]]])
    assert coactivation_loss(grouped).item() == 0
    assert coactivation_loss(p).item() > 0
    ids = p.topk(4).indices
    assert balance_loss(grouped, grouped.topk(4).indices).item() == 2
    logits = torch.zeros(1, 1, 5, requires_grad=True)
    targets = torch.tensor([[2]], dtype=torch.uint16)
    weights = LossWeights(eta=0.25)
    total, terms = unified_loss(logits, targets, p, ids, None, weights)
    assert total.item() == pytest.approx(
        math.log(5) + weights.beta * balance_loss(p, ids).item() + 0.25 * coactivation_loss(p).item()
    )
    assert not any(value.requires_grad for value in terms.values())
    total.backward()
    assert logits.grad.any() and p.grad.any()
    with pytest.raises(ValueError, match="predictions"):
        unified_loss(logits, targets, p, ids, None, LossWeights.for_arm("ssd_native_full"))


def test_corpus_counts_resume_and_weighted_coactivation():
    probs = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [0.2, 0.8], [0.6, 0.4]]]])
    indices = probs.topk(1).indices
    domains = torch.tensor([[0, 1, 2, 0]], dtype=torch.uint8)
    stats = RoutingStats(1, 2, "cpu")
    stats.update(probs[:, :, :1], indices[:, :, :1], domains[:, :1])
    resumed = RoutingStats(1, 2, "cpu")
    resumed.load_state_dict(stats.state_dict())
    resumed.update(probs[:, :, 1:], indices[:, :, 1:], domains[:, 1:])
    assert stats.tokens == 1
    report = resumed.metrics()
    json.dumps(report, allow_nan=False)
    assert report["tokens"] == 4
    assert report["expert_utilization_entropy"] == pytest.approx(math.log(2))
    assert report["active_expert_fraction"] == 1
    assert report["by_domain"]["prose"]["active_expert_fraction"] == 0.5
    assert report["by_domain"]["code"]["by_layer"]["expert_counts"] == [[0, 1]]
    assert report["by_domain"]["math"]["by_layer"]["expert_counts"] == [[0, 1]]
    reference = torch.einsum("lbte,lbtf->lef", probs.double(), probs.double()) / 4
    torch.testing.assert_close(resumed.coactivation(), reference)
    assert resumed.permutations() == [[0, 1]]


def test_greedy_packing_with_tail_and_ties():
    matrix = torch.zeros(10, 10)
    for members, score in [([0, 2, 4, 6], 2.0), ([1, 3, 5, 7], 1.0)]:
        for i in members:
            matrix[i, members] = score
    matrix[0, 4] = matrix[4, 0] = 3.0
    order = greedy_permutation(matrix)
    assert order == greedy_permutation(matrix)
    assert sorted(order) == list(range(10))
    assert set(order[:4]) == {0, 2, 4, 6}
    assert abs(order.index(0) - order.index(4)) == 1
    assert set(order[4:8]) == {1, 3, 5, 7}
    assert greedy_permutation(torch.zeros(34, 34)) == list(range(34))
