"""Decoder with identical expert budgets for the four experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ARMS = ("baseline_moe", "naive_sticky_moe", "workingset_tiered_moe", "ssd_native_full")


@dataclass(frozen=True)
class ModelConfig:
    arm: str = ARMS[0]
    n_layers: int = 8
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 256
    vocab_size: int = 50304
    max_seq_len: int = 512
    delta: int = 2

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"Unknown arm {self.arm}")
        if min(self.n_layers, self.d_model, self.n_heads, self.n_kv_heads, self.d_ff,
               self.vocab_size, self.max_seq_len, self.delta) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.d_model % (2 * self.n_heads) or self.n_heads % self.n_kv_heads:
            raise ValueError("Check the rotary dimensions and GQA head counts")

    @classmethod
    def micro(cls, arm: str):
        return cls(arm=arm, n_layers=3, d_model=64, d_ff=32)

    @property
    def tiered(self):
        return self.arm in ARMS[2:]

    @property
    def prefetch(self):
        return self.arm == "ssd_native_full"

    @property
    def n_experts(self):
        return 32 if self.tiered else 34

    @property
    def top_k(self):
        return 4 if self.tiered else 6

    @property
    def d_shared(self):
        return 2 * self.d_ff if self.tiered else 0

    @property
    def expert_params(self):
        return 3 * self.d_model * self.d_ff

    @property
    def expert_bytes(self):
        return 2 * self.expert_params

    @property
    def ffn_params(self):
        return 3 * self.d_model * (self.d_shared + self.n_experts * self.d_ff)

    @property
    def active_ffn_macs(self):
        return 3 * self.d_model * (self.d_shared + self.top_k * self.d_ff)

    @property
    def fast_bytes(self):
        return self.top_k * self.expert_bytes + 6 * self.d_model * self.d_shared


class Output(NamedTuple):
    logits: Tensor
    probs: Tensor
    indices: Tensor
    predictions: Tensor | None


class ExpertStore(Protocol):
    def prefetch(self, layer: int, ids: list[int]) -> None: ...

    def acquire(self, layer: int, ids: list[int]) -> tuple[Tensor, list[int]]: ...


def reroute_topk(probs_1d: list[float], order_1d: list[int], resident: set[int],
                 tau: float, k: int) -> list[int]:
    """Cache-conditional top-k (Skliar et al., 2025; Suram, arXiv:2608.18261):
    substitute the highest-probability resident expert when within (1 - tau) of the best remaining."""
    if tau <= 0.0 or not resident:
        return order_1d[:k]
    chosen: list[int] = []
    remaining = list(order_1d)
    for _ in range(k):
        top = remaining[0]
        thr = (1.0 - tau) * probs_1d[top]
        pick = top
        for e in remaining:
            if e in resident and probs_1d[e] >= thr:
                pick = e
                break
        chosen.append(pick)
        remaining.remove(pick)
    return chosen


@dataclass
class KVCache:
    data: Tensor
    position: int = 0


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h = cfg.n_heads
        self.kv = cfg.n_kv_heads
        self.d = cfg.d_model // self.h
        self.qkv = nn.Linear(cfg.d_model, self.d * (self.h + 2 * self.kv), bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    @staticmethod
    def rotate(x, cos, sin):
        a, b = x.float().chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)

    def forward(self, x, angles, cache, layer):
        b, t, _ = x.shape
        heads = self.qkv(x).view(b, t, -1, self.d).transpose(1, 2)
        q, k, v = heads.split((self.h, self.kv, self.kv), dim=1)
        q = self.rotate(q, *angles)
        k = self.rotate(k, *angles)
        if cache is not None:
            pos = cache.position
            keys, values = cache.data[layer].unbind(0)
            keys[:, :, pos:pos + 1].copy_(k)
            values[:, :, pos:pos + 1].copy_(v)
            k, v = keys[:, :, :pos + 1], values[:, :, :pos + 1]
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=cache is None, enable_gqa=self.h != self.kv
        )
        return self.out(y.transpose(1, 2).reshape(b, t, -1))


def _weights(records, d):
    # One contiguous record contains gate [F,D], up [F,D] and down [D,F].
    first, down = records.split((2 * records.shape[1] // 3, records.shape[1] // 3), 1)
    return first.view(len(records), -1, d), down.view(len(records), d, -1)


def _silu_gate(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def _batched(x, records):
    gate_up, down = _weights(records, x.shape[-1])
    hidden = _silu_gate(torch.bmm(x, gate_up.transpose(1, 2)))
    return torch.bmm(hidden, down.transpose(1, 2))


def _grouped(x, records, ids):
    """Group selected rows by expert. Preserve the original top-k order on return."""
    n, k = ids.shape
    num_experts, d = records.shape[0], x.shape[-1]
    flat = ids.flatten()
    order = flat.argsort()
    sorted_ids = flat[order]
    counts = flat.new_zeros(num_experts).scatter_add_(0, flat, torch.ones_like(flat))
    ends = counts.cumsum(0)
    rows = x.index_select(0, order // k)
    if (x.is_cuda and x.dtype == torch.bfloat16 and hasattr(F, "grouped_mm")
            and torch.cuda.get_device_capability(x.device)[0] >= 8):
        # Jagged GEMM uses exclusive int32 end offsets. No capacity limit drops tokens.
        gate_up, down = _weights(records.to(x.dtype), d)
        offs = ends.int()
        hidden = F.grouped_mm(rows, gate_up.transpose(1, 2), offs=offs)
        result = F.grouped_mm(_silu_gate(hidden), down.transpose(1, 2), offs=offs)
    else:
        # Portable batched GEMM. The padding is local to this batch.
        width = n if n <= 32 else int(counts.max())
        pos = torch.arange(len(order), device=x.device) - (ends - counts)[sorted_ids]
        packed = rows.new_zeros((num_experts, width, d))
        packed[sorted_ids, pos] = rows
        result = _batched(packed, records)[sorted_ids, pos]
    return result.new_empty(result.shape).index_copy_(0, order, result).view(n, k, d)


class MoE(nn.Module):
    def __init__(self, cfg: ModelConfig, resident: bool):
        super().__init__()
        self.cfg = cfg
        # Both projections have the same parameter count and dense MACs in all arms.
        # Only the full arm uses the prediction for supervision and physical reads.
        self.router = nn.Linear(cfg.d_model, 34, bias=False)
        self.predictor = nn.Linear(cfg.d_model, 34, bias=False)
        if resident:
            self.experts = nn.Parameter(torch.empty(cfg.n_experts, cfg.expert_params))
            nn.init.normal_(self.experts, std=0.02)
        else:
            self.register_parameter("experts", None)
        if cfg.tiered:
            self.shared = nn.Parameter(torch.empty(1, 3 * cfg.d_model * cfg.d_shared))
            nn.init.normal_(self.shared, std=0.02)
        else:
            self.register_parameter("shared", None)

    def predict(self, x):
        return self.predictor(x)[..., :self.cfg.n_experts].float().softmax(-1)

    def forward(self, x, layer, store):
        cfg = self.cfg
        scores = self.router(x)[..., :cfg.n_experts].float()
        probs = scores.softmax(-1)
        tol = getattr(store, "reroute_tol", 0.0) if store is not None else 0.0
        if tol > 0.0 and scores.numel() == cfg.n_experts:
            p_flat = probs.flatten()
            order = scores.flatten().argsort(descending=True).tolist()
            avail = store.available(layer) if hasattr(store, "available") else set()
            picked = reroute_topk(p_flat.tolist(), order, avail, tol, cfg.top_k)
            ids = scores.new_tensor(picked, dtype=torch.long).view(*scores.shape[:-1], cfg.top_k)
            values = scores.gather(-1, ids)
        else:
            values, ids = scores.topk(cfg.top_k, dim=-1)
        weights = values.softmax(-1).view(-1, cfg.top_k, 1)
        rows = x.reshape(-1, cfg.d_model)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            rows = rows.to(torch.get_autocast_dtype("cuda"))
        if store is not None or len(rows) == 1:
            order = ids.flatten()
            if store is None:
                records = self.experts.index_select(0, order)
            else:
                records, slots = store.acquire(layer, order.tolist())
            outputs = _batched(rows.expand(cfg.top_k, 1, -1), records).squeeze(1)
            if store is not None:
                # Reorder activations only. Never duplicate the cached weights.
                outputs = outputs.index_select(0, order.new_tensor(slots))
            outputs = outputs.unsqueeze(0)
        else:
            outputs = _grouped(rows, self.experts, ids.reshape(-1, cfg.top_k))
        y = (outputs.float() * weights).sum(1).to(x.dtype)
        if self.shared is not None:
            y = y + _batched(rows.unsqueeze(0), self.shared).squeeze(0)
        return y.view_as(x), probs, ids


class Block(nn.Module):
    def __init__(self, cfg, resident):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.moe = MoE(cfg, resident)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig, *, resident: bool = True):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.layers = nn.ModuleList(Block(cfg, resident) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model, eps=1e-5)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.register_buffer("positions", torch.arange(cfg.max_seq_len), persistent=False)

    def new_cache(self):
        c = self.cfg
        return KVCache(self.embedding.weight.new_empty(
            c.n_layers, 2, 1, c.n_kv_heads, c.max_seq_len, c.d_model // c.n_heads
        ))

    def _angles(self, start, count):
        d = self.cfg.d_model // self.cfg.n_heads
        freq = torch.arange(0, d, 2, device=self.positions.device, dtype=torch.float32)
        theta = self.positions[start:start + count, None] * torch.exp(-math.log(10000) * freq / d)
        return theta.cos(), theta.sin()

    def forward(self, input_ids: Tensor, *, cache: KVCache | None = None,
                store: ExpertStore | None = None) -> Output:
        cfg = self.cfg
        start = cache.position if cache is not None else 0
        if input_ids.ndim != 2 or not 0 < input_ids.shape[1] <= cfg.max_seq_len - start:
            raise ValueError("Use a nonempty sequence within the context limit")
        if (store is not None or cache is not None) and input_ids.shape != (1, 1):
            raise ValueError("Decode one token at a time")
        x = self.embedding(input_ids.long())
        angles = self._angles(start, x.size(1))
        probs, indices, predictions = [], [], []
        for i, block in enumerate(self.layers):
            # h_0 is the embedding. h_i is the input to block i.
            targets = range(min(cfg.delta + 1, cfg.n_layers)) if i == 0 else (i + cfg.delta,)
            for target in targets:
                if target >= cfg.n_layers:
                    break
                pred = self.layers[target].moe.predict(x)
                if cfg.prefetch:
                    predictions.append(pred)
                    if store is not None and target >= cfg.delta:
                        tol = getattr(store, "reroute_tol", 0.0)
                        min_p = getattr(store, "prefetch_min_prob", 0.0)
                        p_flat = pred.flatten()
                        if tol > 0.0 and hasattr(store, "resident"):
                            order = p_flat.argsort(descending=True).tolist()
                            cand = reroute_topk(p_flat.tolist(), order, store.resident(target), tol, cfg.top_k)
                            p_list = p_flat.tolist()
                            ids = [idx for idx in cand if p_list[idx] >= min_p]
                        else:
                            top = p_flat.topk(cfg.top_k)
                            ids = [idx for val, idx in zip(top.values.tolist(), top.indices.tolist()) if val >= min_p]
                        store.prefetch(target, ids)
            x = x + block.attn(block.norm1(x), angles, cache, i)
            y, p, ids = block.moe(block.norm2(x), i, store)
            x = x + y
            probs.append(p)
            indices.append(ids)
        if cache is not None:
            cache.position += 1
        return Output(self.lm_head(self.norm(x)), torch.stack(probs), torch.stack(indices),
                      torch.stack(predictions) if predictions else None)
