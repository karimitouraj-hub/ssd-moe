"""Measure SSD expert use and group related experts on disk."""

import math
from itertools import combinations

import torch
from torch import Tensor


def coactivation_sum(probs: Tensor) -> Tensor:
    """Return the sum of outer products for each layer, before normalization."""
    p = probs.flatten(1, 2)
    # Autocast can round the matrix product to BF16 even with FP32 inputs.
    with torch.autocast(device_type=p.device.type, enabled=False):
        if p.dtype in (torch.float16, torch.bfloat16):
            p = p.float()
        return torch.bmm(p.transpose(1, 2), p)


def greedy_permutation(matrix: Tensor, cluster_size: int = 4) -> list[int]:
    """Return expert IDs in disk order. The final cluster can be shorter."""
    if matrix.ndim != 2 or matrix.size(0) != matrix.size(1) or not matrix.size(0):
        raise ValueError("The coactivation matrix must be square and nonempty.")
    if cluster_size < 1:
        raise ValueError("The cluster size must be positive.")
    scores = matrix.detach().cpu().tolist()
    if not all(math.isfinite(score) for row in scores for score in row):
        raise ValueError("The coactivation matrix contains a nonfinite value.")

    remaining = list(range(len(scores)))
    if cluster_size == 1:
        return remaining
    order = []
    while len(remaining) > 1:
        # Start with the strongest pair. Sorted candidates resolve ties by ID.
        pair = max(combinations(remaining, 2), key=lambda ij: scores[ij[0]][ij[1]])
        group = list(pair)
        for expert in pair:
            remaining.remove(expert)
        while remaining and len(group) < cluster_size:
            expert = max(remaining, key=lambda i: sum(scores[i][j] for j in group))
            remaining.remove(expert)
            # Insert the new member where it maximizes adjacent pair scores.
            def gain(pos: int) -> float:
                left = scores[group[pos - 1]][expert] if pos else 0
                right = scores[expert][group[pos]] if pos < len(group) else 0
                lost = scores[group[pos - 1]][group[pos]] if 0 < pos < len(group) else 0
                return left + right - lost

            group.insert(max(range(len(group), -1, -1), key=gain), expert)
        order.extend(group)
    return order + remaining


class RoutingStats:
    """Track soft coactivation and actual top-k assignments across batches."""

    def __init__(self, layers: int, experts: int, device: torch.device | str):
        self.counts = torch.zeros(layers, 3, experts, device=device, dtype=torch.int64)
        self.products = torch.zeros(layers, experts, experts, device=device, dtype=torch.float64)
        self.tokens = 0

    @torch.no_grad()
    def update(self, probs: Tensor, indices: Tensor, domain_ids: Tensor) -> None:
        """Accumulate [layer, batch, time, expert] probabilities and top-k IDs."""
        layers, batch, time, experts = probs.shape
        if (layers, 3, experts) != self.counts.shape or domain_ids.shape != (batch, time):
            raise ValueError("The router and domain dimensions do not match the tracker.")
        if indices.shape[:-1] != probs.shape[:-1]:
            raise ValueError("The expert IDs and router probabilities must cover the same tokens.")
        # One index identifies both the domain and the SSD expert.
        bins = (indices + domain_ids.long().unsqueeze(-1) * experts).flatten(1)
        self.counts.view(layers, -1).scatter_add_(1, bins, torch.ones_like(bins))
        self.products.add_(coactivation_sum(probs))
        self.tokens += batch * time

    def coactivation(self) -> Tensor:
        """Return the empirical E[p_i p_j] for each layer."""
        return self.products / max(self.tokens, 1)

    def permutations(self) -> list[list[int]]:
        """Return one disk permutation per layer."""
        return [greedy_permutation(matrix) for matrix in self.coactivation().cpu()]

    def metrics(self, detailed: bool = True) -> dict:
        """Report mean layer entropy in nats and the fraction of active experts."""
        counts = self.counts.cpu()

        def summarize(hits: Tensor) -> dict:
            shares = hits.double() / hits.sum(-1, keepdim=True).clamp_min(1)
            entropy = -torch.special.xlogy(shares, shares).sum(-1)
            active = (hits > 0).double().mean(-1)
            result = {
                "expert_utilization_entropy": entropy.mean().item(),
                "active_expert_fraction": active.mean().item(),
            }
            if detailed:
                result["by_layer"] = {
                    "expert_utilization_entropy": entropy.tolist(),
                    "active_expert_fraction": active.tolist(),
                    "expert_counts": hits.tolist(),
                }
            return result

        result = summarize(counts.sum(1))
        if detailed:
            result["tokens"] = self.tokens
            result["by_domain"] = {
                name: summarize(counts[:, i]) for i, name in enumerate(("prose", "math", "code"))
            }
        return result

    def state_dict(self) -> dict:
        return {"counts": self.counts, "products": self.products, "tokens": self.tokens}

    def load_state_dict(self, state: dict) -> None:
        if state["counts"].shape != self.counts.shape or state["products"].shape != self.products.shape:
            raise ValueError("The checkpoint uses different router dimensions.")
        self.counts.copy_(state["counts"])
        self.products.copy_(state["products"])
        self.tokens = int(state["tokens"])
