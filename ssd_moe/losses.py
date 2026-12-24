"""Training objectives for SSD router probabilities of shape [layer, batch, time, expert]."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .packer import coactivation_sum


@dataclass(frozen=True)
class LossWeights:
    beta: float = 0.05
    alpha_sticky: float = 0.0
    alpha_ws: float = 0.0
    gamma: float = 0.0
    eta: float = 0.0
    lambda_surprise: float = 0.5

    @classmethod
    def for_arm(cls, arm: str) -> "LossWeights":
        """Keep global collapse net-penalized (7*beta > 24*alpha_ws) while rewarding local windows."""
        if arm == "baseline_moe":
            return cls()
        if arm == "naive_sticky_moe":
            return cls(alpha_sticky=0.15)
        if arm == "workingset_tiered_moe":
            return cls(alpha_ws=0.008)
        if arm == "ssd_native_full":
            return cls(alpha_ws=0.0055, gamma=0.07, eta=0.015, lambda_surprise=0.25)
        raise ValueError(f"Unknown arm {arm!r}.")


def _promote(x: Tensor) -> Tensor:
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def balance_loss(probs: Tensor, indices: Tensor) -> Tensor:
    """Compute the Switch loss per layer. Uniform use gives a loss of 1."""
    p = _promote(probs)
    selected = torch.zeros_like(p).scatter_(-1, indices, 1.0)
    usage = selected.mean(dim=(1, 2)) / indices.size(-1)
    return p.size(-1) * (usage * p.mean(dim=(1, 2))).sum(-1).mean()


def sticky_loss(probs: Tensor) -> Tensor:
    """Measure total variation between adjacent tokens within each sequence."""
    if probs.size(2) < 2:
        return _promote(probs).sum() * 0
    return 0.5 * _promote(probs).diff(dim=2).abs().sum(-1).mean()


def working_set_loss(probs: Tensor, window: int = 64, phase: int = 0) -> Tensor:
    """Estimate the distinct expert count per window, including partial windows.

    A positive phase shortens the first window. Padding has zero log mass.
    """
    if window < 1 or not 0 <= phase < window:
        raise ValueError("The window must be positive. Use a phase from 0 to window - 1.")
    p = _promote(probs)
    # Clamp only the upper limit. A zero probability contributes exactly zero.
    log_absent = torch.log1p(-p.clamp_max(1 - torch.finfo(p.dtype).eps))
    right = -(phase + p.size(2)) % window
    padded = F.pad(log_absent, (0, 0, phase, right))
    log_product = padded.unflatten(2, (-1, window)).sum(dim=3)
    return -torch.expm1(log_product).sum(-1).mean()


def lookahead_loss(probs: Tensor, predictions: Tensor, lambda_surprise: float = 1.0) -> Tensor:
    """Detach the KL target. The surprise term trains both routers."""
    if predictions.shape != probs.shape:
        raise ValueError("Supply one lookahead distribution for each router distribution.")
    p, q = _promote(probs), _promote(predictions)
    log_q = q.clamp_min(torch.finfo(q.dtype).tiny).log()
    kl = F.kl_div(log_q, p.detach(), reduction="none").sum(-1).mean()
    surprise = (p * (1 - q)).sum(-1).mean()
    return kl + lambda_surprise * surprise


def coactivation_loss(probs: Tensor) -> Tensor:
    """Penalize coactivation outside each expert's three strongest peers.

    This optional penalty favors four-expert clusters without a fixed disk order.
    The default arms use empirical coactivation only during export.
    """
    scores = coactivation_sum(probs) / (probs.size(1) * probs.size(2))
    eye = torch.eye(scores.size(-1), device=scores.device, dtype=torch.bool)
    pairs = scores.masked_fill(eye, 0)
    nearest = pairs.topk(min(3, pairs.size(-1)), dim=-1).values
    return (pairs.sum(-1) - nearest.sum(-1)).clamp_min(0).sum(-1).mean()


def unified_loss(
    logits: Tensor,
    targets: Tensor,
    probs: Tensor,
    indices: Tensor,
    predictions: Tensor | None,
    weights: LossWeights,
    *,
    window: int = 64,
    phase: int = 0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return the weighted loss and detached, unweighted terms for logging.

    Disabled terms report zero. The total includes all weights.
    """
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.long().reshape(-1)
    if flat_logits.size(0) > 2048 and flat_logits.dtype in (torch.float16, torch.bfloat16):
        chunks = [
            F.cross_entropy(lg.float(), tg, reduction="sum")
            for lg, tg in zip(flat_logits.split(2048), flat_targets.split(2048))
        ]
        ce = torch.stack(chunks).sum() / flat_targets.numel()
    else:
        ce = F.cross_entropy(_promote(flat_logits), flat_targets)
    zero = ce.new_zeros(())
    balance = balance_loss(probs, indices) if weights.beta else zero
    sticky = sticky_loss(probs) if weights.alpha_sticky else zero
    ws = working_set_loss(probs, window, phase) if weights.alpha_ws else zero
    lookahead = zero
    if weights.gamma:
        if predictions is None:
            raise ValueError("The lookahead loss requires predictions.")
        lookahead = lookahead_loss(probs, predictions, weights.lambda_surprise)
    coact = coactivation_loss(probs) if weights.eta else zero
    total = (
        ce
        + weights.beta * balance
        + weights.alpha_sticky * sticky
        + weights.alpha_ws * ws
        + weights.gamma * lookahead
        + weights.eta * coact
    )
    return total, {
        "ce": ce.detach(),
        "balance": balance.detach(),
        "sticky": sticky.detach(),
        "ws": ws.detach(),
        "lookahead": lookahead.detach(),
        "coact": coact.detach(),
        "total": total.detach(),
    }
