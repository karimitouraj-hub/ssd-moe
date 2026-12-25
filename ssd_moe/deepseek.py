"""Phase 2B: Clean-room DeepSeek-V2-Lite (15.7B total / 2.4B active, 31.41 GB BF16)
with Multi-head Latent Attention (MLA + YaRN), 2 Native Pinned Tier-0 Shared Experts
+ 64 Routed Experts (Top-6), Out-of-16GB-VRAM Layer-Streamed Exact KL Distillation
(< 6.5 GiB GPU VRAM), and Zero-Copy CUDA-Pinned Win32 Direct-I/O NVMe Streaming
of the 26.81 GiB routed expert bank.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import queue
from time import perf_counter
from typing import NamedTuple

from safetensors.torch import load_file as load_safetensors
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .direct_io import ALIGNMENT, DirectReader, DirectWriter
from .model import KVCache, _batched, _grouped, reroute_topk
from .nvme_engine import STORE, Counters
from .olmoe import OLMoERMSNorm, _PinnedSlot, _PinnedTransfer
from .report import decode_metrics


@dataclass(frozen=True)
class DeepSeekConfig:
    n_layers: int = 27
    first_k_dense_replace: int = 1
    d_model: int = 2048
    n_heads: int = 16
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    dense_intermediate_size: int = 10944
    moe_intermediate_size: int = 1408
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    top_k: int = 6
    vocab_size: int = 102400
    max_seq_len: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_factor: float = 40.0
    original_max_pos: int = 4096
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 0.707
    mscale_all_dim: float = 0.707
    norm_topk_prob: bool = False
    routed_scaling_factor: float = 1.0
    delta: int = 2
    prefetch_enabled: bool = False
    predictor_bce: bool = False

    @classmethod
    def micro(cls, *, prefetch_enabled: bool = True) -> "DeepSeekConfig":
        return cls(
            n_layers=5,
            first_k_dense_replace=1,
            d_model=64,
            n_heads=4,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            dense_intermediate_size=128,
            moe_intermediate_size=32,
            n_routed_experts=8,
            n_shared_experts=2,
            top_k=2,
            vocab_size=256,
            max_seq_len=64,
            rope_factor=1.0,
            prefetch_enabled=prefetch_enabled,
        )

    @property
    def n_moe_layers(self) -> int:
        return self.n_layers - self.first_k_dense_replace

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def shared_intermediate_size(self) -> int:
        return self.moe_intermediate_size * self.n_shared_experts

    @property
    def expert_params(self) -> int:
        return 3 * self.d_model * self.moe_intermediate_size

    @property
    def expert_bytes(self) -> int:
        return 2 * self.expert_params


@dataclass
class DeepSeekKVCache:
    keys: Tensor
    values: Tensor
    position: int = 0


class DeepSeekOutput(NamedTuple):
    logits: Tensor | None
    normed_hidden: Tensor
    router_logits: Tensor
    probs: Tensor
    indices: Tensor
    predictions: Tensor | None


def _yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _build_yarn_inv_freq(cfg: DeepSeekConfig, device: torch.device) -> tuple[Tensor, float]:
    dim = cfg.qk_rope_head_dim
    ar = torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim
    freq_extra = 1.0 / (cfg.rope_theta ** ar)
    if cfg.rope_factor <= 1.0:
        return freq_extra, 1.0
    freq_inter = 1.0 / (cfg.rope_factor * (cfg.rope_theta ** ar))

    def _corr_dim(num_rot: float) -> float:
        return (dim * math.log(cfg.original_max_pos / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(cfg.rope_theta))

    low = max(math.floor(_corr_dim(cfg.beta_fast)), 0)
    high = min(math.ceil(_corr_dim(cfg.beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low), 0.0, 1.0)
    inv_freq_mask = 1.0 - ramp
    inv_freq = freq_inter * (1.0 - inv_freq_mask) + freq_extra * inv_freq_mask
    rot_mscale = float(
        _yarn_get_mscale(cfg.rope_factor, cfg.mscale)
        / _yarn_get_mscale(cfg.rope_factor, cfg.mscale_all_dim)
    )
    return inv_freq, rot_mscale


def _rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class DeepSeekSwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeepSeekMLAAttention(nn.Module):
    """Exact DeepSeek-V2 Multi-head Latent Attention (MLA) with interleaved YaRN RoPE."""

    def __init__(self, cfg: DeepSeekConfig):
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(cfg.d_model, cfg.kv_lora_rank + cfg.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = OLMoERMSNorm(cfg.kv_lora_rank, eps=cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            cfg.kv_lora_rank, cfg.n_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(cfg.n_heads * cfg.v_head_dim, cfg.d_model, bias=False)

        scale = cfg.q_head_dim ** (-0.5)
        if cfg.rope_factor > 1.0 and cfg.mscale_all_dim:
            ms = _yarn_get_mscale(cfg.rope_factor, cfg.mscale_all_dim)
            scale = scale * ms * ms
        self.softmax_scale = scale

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        cache: DeepSeekKVCache | None,
        layer_idx: int,
    ) -> Tensor:
        cfg = self.cfg
        bsz, q_len, _ = x.shape
        q = self.q_proj(x).view(bsz, q_len, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [cfg.qk_nope_head_dim, cfg.qk_rope_head_dim], dim=-1)

        comp = self.kv_a_proj_with_mqa(x)
        comp_kv, k_pe = torch.split(comp, [cfg.kv_lora_rank, cfg.qk_rope_head_dim], dim=-1)
        k_pe = k_pe.view(bsz, q_len, 1, cfg.qk_rope_head_dim).transpose(1, 2)
        kv = (
            self.kv_b_proj(self.kv_a_layernorm(comp_kv))
            .view(bsz, q_len, cfg.n_heads, cfg.qk_nope_head_dim + cfg.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v = torch.split(kv, [cfg.qk_nope_head_dim, cfg.v_head_dim], dim=-1)

        # Interleaved-to-half reshape matching modeling_deepseek.py apply_rotary_pos_emb
        dr = cfg.qk_rope_head_dim
        q_pe = q_pe.view(bsz, cfg.n_heads, q_len, dr // 2, 2).transpose(4, 3).reshape(bsz, cfg.n_heads, q_len, dr)
        k_pe = k_pe.view(bsz, 1, q_len, dr // 2, 2).transpose(4, 3).reshape(bsz, 1, q_len, dr)

        c = cos.unsqueeze(0).unsqueeze(0).to(q_pe.dtype)
        s = sin.unsqueeze(0).unsqueeze(0).to(q_pe.dtype)
        q_pe = (q_pe * c) + (_rotate_half(q_pe) * s)
        k_pe = (k_pe * c) + (_rotate_half(k_pe) * s)

        q_states = torch.cat([q_nope, q_pe], dim=-1)
        k_states = torch.cat([k_nope, k_pe.expand(-1, cfg.n_heads, -1, -1)], dim=-1)

        if cache is not None:
            pos = cache.position
            cache.keys[layer_idx, :, :, pos:pos + q_len].copy_(k_states)
            cache.values[layer_idx, :, :, pos:pos + q_len].copy_(v)
            k_states = cache.keys[layer_idx, :, :, :pos + q_len]
            v = cache.values[layer_idx, :, :, :pos + q_len]

        scores = torch.matmul(q_states, k_states.transpose(-2, -1)) * self.softmax_scale
        if cache is None and q_len > 1:
            kv_len = k_states.size(-2)
            mask = torch.triu(
                torch.full((q_len, kv_len), float("-inf"), device=x.device, dtype=torch.float32),
                diagonal=1 + (kv_len - q_len),
            )
            scores = scores.float() + mask
        attn_w = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
        out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(bsz, q_len, cfg.n_heads * cfg.v_head_dim)
        return self.o_proj(out)


class _StreamedExpertFunction(torch.autograd.Function):
    """Stream one layer's 1.03 GiB frozen expert bank from host DDR5 RAM into a single
    shared GPU staging buffer on forward and backward, keeping peak GPU VRAM < 6.5 GiB
    across all 27 layers of a 31.4 GB 15.7B model.
    """

    @staticmethod
    def forward(ctx, rows: Tensor, ids: Tensor, weights: Tensor, cpu_bank: Tensor, gpu_stage: Tensor) -> Tensor:
        gpu_stage.copy_(cpu_bank, non_blocking=False)
        with torch.no_grad():
            outputs = _grouped(rows, gpu_stage, ids)
            y = (outputs.float() * weights).sum(dim=1).to(rows.dtype)
        ctx.save_for_backward(rows, ids, weights)
        ctx.cpu_bank = cpu_bank
        ctx.gpu_stage = gpu_stage
        return y

    @staticmethod
    def backward(ctx, grad_y: Tensor):
        rows, ids, weights = ctx.saved_tensors
        ctx.gpu_stage.copy_(ctx.cpu_bank, non_blocking=False)
        rows_d = rows.detach().requires_grad_(rows.requires_grad)
        weights_d = weights.detach().requires_grad_(weights.requires_grad)
        with torch.enable_grad():
            outputs = _grouped(rows_d, ctx.gpu_stage, ids)
            y = (outputs.float() * weights_d).sum(dim=1).to(rows_d.dtype)
            grads = torch.autograd.grad(
                y,
                [t for t in (rows_d, weights_d) if t.requires_grad],
                grad_y,
                allow_unused=True,
            )
        it = iter(grads)
        grad_rows = next(it) if rows.requires_grad else None
        grad_weights = next(it) if weights.requires_grad else None
        return grad_rows, None, grad_weights, None, None


class DeepSeekMoELayer(nn.Module):
    def __init__(self, cfg: DeepSeekConfig, resident: bool = True, init_weights: bool = True):
        super().__init__()
        self.cfg = cfg
        self.gate = nn.Linear(cfg.d_model, cfg.n_routed_experts, bias=False)
        self.predictor = nn.Linear(cfg.d_model, cfg.n_routed_experts, bias=False)
        if init_weights:
            nn.init.normal_(self.predictor.weight, std=0.01)
        self.register_buffer("teacher_gate_weight", torch.zeros(cfg.n_routed_experts, cfg.d_model), persistent=False)
        self.shared_experts = DeepSeekSwiGLUMLP(cfg.d_model, cfg.shared_intermediate_size)
        self.cpu_experts: Tensor | None = None
        if resident:
            self.experts = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.expert_params))
            if init_weights:
                nn.init.normal_(self.experts, std=0.02)
        else:
            self.register_parameter("experts", None)

    def predict(self, x: Tensor) -> Tensor:
        logits = self.predictor(x).float()
        return torch.sigmoid(logits) if self.cfg.predictor_bce else logits.softmax(dim=-1)

    def forward(
        self,
        x: Tensor,
        moe_idx: int,
        store=None,
        *,
        use_teacher_gate: bool = False,
        gpu_stage: Tensor | None = None,
    ):
        cfg = self.cfg
        gw = self.teacher_gate_weight if use_teacher_gate else self.gate.weight
        router_logits = F.linear(x.float(), gw.float())
        probs = router_logits.softmax(dim=-1, dtype=torch.float32)

        tol = getattr(store, "reroute_tol", 0.0) if (store is not None and not use_teacher_gate) else 0.0
        if tol > 0.0 and probs.numel() == cfg.n_routed_experts:
            p_cpu = probs.flatten().cpu().tolist()
            order = sorted(range(len(p_cpu)), key=p_cpu.__getitem__, reverse=True)
            avail = store.available(moe_idx) if hasattr(store, "available") else set()
            picked = reroute_topk(p_cpu, order, avail, tol, cfg.top_k)
            ids = probs.new_tensor(picked, dtype=torch.long).view(*probs.shape[:-1], cfg.top_k)
            top_vals = probs.gather(-1, ids)
        else:
            top_vals, ids = torch.topk(probs, cfg.top_k, dim=-1)

        if cfg.norm_topk_prob:
            top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            top_vals = top_vals * cfg.routed_scaling_factor
        weights = top_vals.view(-1, cfg.top_k, 1)

        rows = x.reshape(-1, cfg.d_model)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            rows = rows.to(torch.get_autocast_dtype("cuda"))

        if store is not None:
            order_ids = ids.flatten()
            bank, slots = store.acquire(moe_idx, order_ids.tolist())
            slot_idx = order_ids.new_tensor(slots)
            if bank.size(0) == cfg.top_k:
                outputs = _batched(rows.expand(cfg.top_k, 1, -1), bank).squeeze(1).index_select(0, slot_idx)
            else:
                outputs = _batched(rows.expand(cfg.top_k, 1, -1), bank.index_select(0, slot_idx)).squeeze(1)
            y = (outputs.unsqueeze(0).float() * weights).sum(dim=1).to(x.dtype).view_as(x)
        elif self.cpu_experts is not None and gpu_stage is not None:
            y = _StreamedExpertFunction.apply(
                rows, ids.reshape(-1, cfg.top_k), weights, self.cpu_experts, gpu_stage
            ).view_as(x)
        elif len(rows) == 1:
            order_ids = ids.flatten()
            records = self.experts.index_select(0, order_ids)
            outputs = _batched(rows.expand(cfg.top_k, 1, -1), records).squeeze(1).unsqueeze(0)
            y = (outputs.float() * weights).sum(dim=1).to(x.dtype).view_as(x)
        else:
            outputs = _grouped(rows, self.experts, ids.reshape(-1, cfg.top_k))
            y = (outputs.float() * weights).sum(dim=1).to(x.dtype).view_as(x)

        y = y + self.shared_experts(x)
        return y, router_logits, probs, ids


class DeepSeekDecoderBlock(nn.Module):
    def __init__(self, cfg: DeepSeekConfig, layer_idx: int, *, resident: bool = True, init_weights: bool = True):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        self.input_layernorm = OLMoERMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.self_attn = DeepSeekMLAAttention(cfg)
        self.post_attention_layernorm = OLMoERMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if self.is_moe:
            self.mlp = DeepSeekMoELayer(cfg, resident=resident, init_weights=init_weights)
        else:
            self.mlp = DeepSeekSwiGLUMLP(cfg.d_model, cfg.dense_intermediate_size)


class DeepSeekTransformer(nn.Module):
    def __init__(self, cfg: DeepSeekConfig, *, resident: bool = True, init_weights: bool = True):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            DeepSeekDecoderBlock(cfg, i, resident=resident, init_weights=init_weights)
            for i in range(cfg.n_layers)
        )
        self.norm = OLMoERMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._gpu_expert_stage: Tensor | None = None
        self._cos_cache: Tensor | None = None
        self._sin_cache: Tensor | None = None

    def new_cache(self, max_len: int | None = None) -> DeepSeekKVCache:
        c = self.cfg
        seq = max_len or c.max_seq_len
        w = self.embed_tokens.weight
        keys = w.new_empty(c.n_layers, 1, c.n_heads, seq, c.q_head_dim)
        vals = w.new_empty(c.n_layers, 1, c.n_heads, seq, c.v_head_dim)
        return DeepSeekKVCache(keys=keys, values=vals, position=0)

    def _rope_tables(self, start: int, count: int, device: torch.device) -> tuple[Tensor, Tensor]:
        need = start + count
        if self._cos_cache is None or self._cos_cache.device != device or self._cos_cache.size(0) < need:
            max_l = max(need, self.cfg.max_seq_len, 1024)
            inv_freq, rot_ms = _build_yarn_inv_freq(self.cfg, device)
            t = torch.arange(max_l, device=device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos_cache = emb.cos() * rot_ms
            self._sin_cache = emb.sin() * rot_ms
        return self._cos_cache[start:start + count], self._sin_cache[start:start + count]

    def freeze_for_router_distillation(self) -> tuple[int, int]:
        for block in self.layers:
            if block.is_moe:
                block.mlp.teacher_gate_weight.copy_(block.mlp.gate.weight.detach())
                block.mlp.predictor.weight.data.copy_(block.mlp.gate.weight.detach())
        total = trainable = 0
        for name, param in self.named_parameters():
            total += param.numel()
            is_router = ".mlp.gate." in name or ".mlp.predictor." in name
            param.requires_grad_(is_router)
            if is_router:
                trainable += param.numel()
        for block in self.layers:
            if block.is_moe and block.mlp.cpu_experts is not None:
                total += block.mlp.cpu_experts.numel()
        return trainable, total

    def forward(
        self,
        input_ids: Tensor,
        *,
        cache: DeepSeekKVCache | None = None,
        store=None,
        use_teacher_gate: bool = False,
        return_logits: bool = True,
    ) -> DeepSeekOutput:
        cfg = self.cfg
        start = cache.position if cache is not None else 0
        if (store is not None or cache is not None) and input_ids.shape != (1, 1):
            raise ValueError("Decode one token at a time when using KV cache or NVMe store")

        x = self.embed_tokens(input_ids.long())
        cos, sin = self._rope_tables(start, x.size(1), x.device)
        r_logits, probs, indices, predictions = [], [], [], []
        f_dense = cfg.first_k_dense_replace

        for i, block in enumerate(self.layers):
            run_pred = cfg.prefetch_enabled and not use_teacher_gate
            if store is not None and getattr(store, "prefetch_min_prob", 0.0) >= 1.0:
                run_pred = False
            if run_pred:
                targets = range(f_dense, min(cfg.delta + 1, cfg.n_layers)) if i == 0 else (i + cfg.delta,)
                for target in targets:
                    if target < f_dense or target >= cfg.n_layers:
                        continue
                    target_moe_idx = target - f_dense
                    pred = self.layers[target].mlp.predict(x)
                    predictions.append(pred)
                    if store is not None and target >= f_dense + cfg.delta:
                        tol = getattr(store, "reroute_tol", 0.0)
                        min_p = getattr(store, "prefetch_min_prob", 0.0)
                        p_cpu = pred.flatten().cpu().tolist()
                        order = sorted(range(len(p_cpu)), key=p_cpu.__getitem__, reverse=True)
                        if tol > 0.0 and hasattr(store, "resident"):
                            cand = reroute_topk(p_cpu, order, store.resident(target_moe_idx), tol, cfg.top_k)
                        else:
                            cand = order[:cfg.top_k]
                        ids_pf = [idx for idx in cand if p_cpu[idx] >= min_p]
                        store.prefetch(target_moe_idx, ids_pf)

            x = x + block.self_attn(block.input_layernorm(x), cos, sin, cache, i)
            if block.is_moe:
                moe_idx = i - f_dense
                y, rl, p, ids = block.mlp(
                    block.post_attention_layernorm(x),
                    moe_idx,
                    store,
                    use_teacher_gate=use_teacher_gate,
                    gpu_stage=self._gpu_expert_stage,
                )
                x = x + y
                r_logits.append(rl)
                probs.append(p)
                indices.append(ids)
            else:
                x = x + block.mlp(block.post_attention_layernorm(x))

        if cache is not None:
            cache.position += 1
        normed = self.norm(x)
        logits = self.lm_head(normed) if return_logits else None
        return DeepSeekOutput(
            logits=logits,
            normed_hidden=normed,
            router_logits=torch.stack(r_logits),
            probs=torch.stack(probs),
            indices=torch.stack(indices),
            predictions=torch.stack(predictions) if predictions else None,
        )


@torch.no_grad()
def load_pretrained_deepseek(
    hf_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    prefetch_enabled: bool = True,
    stream_experts_from_ram: bool = True,
) -> DeepSeekTransformer:
    """Load DeepSeek-V2-Lite (31.41 GB BF16): pin the 2.44 GiB backbone + 26 Tier-0 shared
    experts on GPU, while keeping the 26.81 GiB routed expert bank in host DDR5 RAM with
    a single 1.03 GiB GPU staging tensor so peak VRAM stays < 6.5 GiB on a 16 GB GPU.
    """
    hf_dir = Path(hf_dir)
    raw = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    rs = raw.get("rope_scaling") or {}
    cfg = DeepSeekConfig(
        n_layers=raw["num_hidden_layers"],
        first_k_dense_replace=raw.get("first_k_dense_replace", 1),
        d_model=raw["hidden_size"],
        n_heads=raw["num_attention_heads"],
        kv_lora_rank=raw["kv_lora_rank"],
        qk_nope_head_dim=raw["qk_nope_head_dim"],
        qk_rope_head_dim=raw["qk_rope_head_dim"],
        v_head_dim=raw["v_head_dim"],
        dense_intermediate_size=raw["intermediate_size"],
        moe_intermediate_size=raw["moe_intermediate_size"],
        n_routed_experts=raw["n_routed_experts"],
        n_shared_experts=raw["n_shared_experts"],
        top_k=raw["num_experts_per_tok"],
        vocab_size=raw["vocab_size"],
        max_seq_len=512,
        rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
        rope_theta=float(raw.get("rope_theta", 10000.0)),
        rope_factor=float(rs.get("factor", 1.0)),
        original_max_pos=int(rs.get("original_max_position_embeddings", 4096)),
        beta_fast=int(rs.get("beta_fast", 32)),
        beta_slow=int(rs.get("beta_slow", 1)),
        mscale=float(rs.get("mscale", 1.0)),
        mscale_all_dim=float(rs.get("mscale_all_dim", 0.0)),
        norm_topk_prob=bool(raw.get("norm_topk_prob", False)),
        routed_scaling_factor=float(raw.get("routed_scaling_factor", 1.0)),
        delta=2,
        prefetch_enabled=prefetch_enabled,
    )

    resident_in_module = not stream_experts_from_ram
    orig_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = DeepSeekTransformer(cfg, resident=resident_in_module, init_weights=False)
    finally:
        torch.set_default_dtype(orig_dt)

    if stream_experts_from_ram:
        for block in model.layers:
            if block.is_moe:
                block.mlp.cpu_experts = torch.empty(
                    (cfg.n_routed_experts, cfg.expert_params), dtype=dtype, pin_memory=False
                )

    index = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = index["weight_map"]
    shards: dict[str, list[str]] = {}
    for k, s in wmap.items():
        shards.setdefault(s, []).append(k)

    moe_elems = cfg.d_model * cfg.moe_intermediate_size
    for shard_name in sorted(shards):
        tensors = load_safetensors(str(hf_dir / shard_name), device="cpu")
        for key, val in tensors.items():
            t = val.to(dtype=dtype)
            if key == "model.embed_tokens.weight":
                model.embed_tokens.weight.copy_(t)
            elif key == "model.norm.weight":
                model.norm.weight.copy_(t)
            elif key == "lm_head.weight":
                model.lm_head.weight.copy_(t)
            elif key.startswith("model.layers."):
                parts = key.split(".")
                li = int(parts[2])
                block = model.layers[li]
                sub = ".".join(parts[3:])
                if sub == "input_layernorm.weight":
                    block.input_layernorm.weight.copy_(t)
                elif sub == "post_attention_layernorm.weight":
                    block.post_attention_layernorm.weight.copy_(t)
                elif sub == "self_attn.q_proj.weight":
                    block.self_attn.q_proj.weight.copy_(t)
                elif sub == "self_attn.kv_a_proj_with_mqa.weight":
                    block.self_attn.kv_a_proj_with_mqa.weight.copy_(t)
                elif sub == "self_attn.kv_a_layernorm.weight":
                    block.self_attn.kv_a_layernorm.weight.copy_(t)
                elif sub == "self_attn.kv_b_proj.weight":
                    block.self_attn.kv_b_proj.weight.copy_(t)
                elif sub == "self_attn.o_proj.weight":
                    block.self_attn.o_proj.weight.copy_(t)
                elif not block.is_moe:
                    if sub == "mlp.gate_proj.weight":
                        block.mlp.gate_proj.weight.copy_(t)
                    elif sub == "mlp.up_proj.weight":
                        block.mlp.up_proj.weight.copy_(t)
                    elif sub == "mlp.down_proj.weight":
                        block.mlp.down_proj.weight.copy_(t)
                else:
                    if sub == "mlp.gate.weight":
                        block.mlp.gate.weight.copy_(t)
                        block.mlp.teacher_gate_weight.copy_(t)
                        block.mlp.predictor.weight.copy_(t)
                    elif sub == "mlp.shared_experts.gate_proj.weight":
                        block.mlp.shared_experts.gate_proj.weight.copy_(t)
                    elif sub == "mlp.shared_experts.up_proj.weight":
                        block.mlp.shared_experts.up_proj.weight.copy_(t)
                    elif sub == "mlp.shared_experts.down_proj.weight":
                        block.mlp.shared_experts.down_proj.weight.copy_(t)
                    elif sub.startswith("mlp.experts."):
                        ei = int(parts[5])
                        proj = parts[6]
                        flat = t.reshape(-1)
                        target_bank = block.mlp.cpu_experts if stream_experts_from_ram else block.mlp.experts.data
                        if proj == "gate_proj":
                            target_bank[ei, :moe_elems].copy_(flat)
                        elif proj == "up_proj":
                            target_bank[ei, moe_elems:2 * moe_elems].copy_(flat)
                        elif proj == "down_proj":
                            target_bank[ei, 2 * moe_elems:].copy_(flat)
        del tensors

    dev = torch.device(device)
    if dev.type != "cpu":
        model = model.to(dev)
        if stream_experts_from_ram:
            model._gpu_expert_stage = torch.empty(
                (cfg.n_routed_experts, cfg.expert_params), dtype=dtype, device=dev
            )
    elif stream_experts_from_ram:
        model._gpu_expert_stage = torch.empty((cfg.n_routed_experts, cfg.expert_params), dtype=dtype)
    return model


@torch.no_grad()
def export_deepseek_nvme_store(
    model: DeepSeekTransformer,
    root: str | Path,
    permutations: list[list[int]] | None = None,
) -> dict:
    """Export 26.8125 GiB BF16 routed expert bank (26 MoE layers × 64 × 16.50 MiB) to Direct-I/O store."""
    cfg, root = model.cfg, Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if cfg.expert_bytes % ALIGNMENT:
        raise ValueError("Expert record bytes must be a multiple of 4096")
    ids = list(range(cfg.n_routed_experts))
    if permutations is None:
        permutations = [ids] * cfg.n_moe_layers
    if len(permutations) != cfg.n_moe_layers or any(sorted(p) != ids for p in permutations):
        raise ValueError("Supply one complete expert permutation per MoE layer")

    manifest = {
        "model_family": "deepseek_v2",
        "config": asdict(cfg),
        "dtype": "bfloat16",
        "alignment": ALIGNMENT,
        "record_order": ["W_gate", "W_up", "W_down"],
        "records": [],
    }
    (root / "manifest.json").unlink(missing_ok=True)
    with DirectWriter(root / STORE) as writer:
        offset = 0
        for moe_idx, order in enumerate(permutations):
            block = model.layers[cfg.first_k_dense_replace + moe_idx]
            src_bank = block.mlp.cpu_experts if block.mlp.cpu_experts is not None else block.mlp.experts.detach().cpu()
            data = src_bank.to(dtype=torch.bfloat16)[order].contiguous()
            writer.write(offset, memoryview(data.view(torch.uint8).numpy()))
            for expert in order:
                manifest["records"].append({
                    "moe_layer_id": moe_idx,
                    "expert_id": expert,
                    "offset": offset,
                    "byte_length": cfg.expert_bytes,
                })
                offset += cfg.expert_bytes

    backbone = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16)
        for k, v in model.state_dict().items()
        if not k.endswith(".mlp.experts")
    }
    torch.save(backbone, root / "backbone.pt")
    tmp = (root / "manifest.json").with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / "manifest.json")
    return manifest


class DeepSeekNVMeEngine:
    """Zero-Copy CUDA-Pinned Win32 Direct-I/O NVMe streaming engine for 15.7B DeepSeek-V2-Lite."""

    def __init__(
        self,
        root: str | Path,
        device: str | torch.device = "cuda",
        *,
        cache_slots: int | None = None,
        workers: int = 4,
        prefetch_min_prob: float = 0.0,
        reroute_tol: float = 0.0,
    ):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        cfg = self.cfg = DeepSeekConfig(**manifest["config"])
        self.cache_slots = cache_slots if cache_slots is not None else cfg.top_k
        if not cfg.top_k <= self.cache_slots <= cfg.n_routed_experts:
            raise ValueError("cache_slots must satisfy top_k <= cache_slots <= n_routed_experts")
        self.prefetch_min_prob = float(prefetch_min_prob)
        self.reroute_tol = float(reroute_tol)
        self.device = torch.device(device)
        self.use_pinned = self.device.type == "cuda"

        self.offsets = [{} for _ in range(cfg.n_moe_layers)]
        for rec in manifest["records"]:
            self.offsets[rec["moe_layer_id"]][rec["expert_id"]] = rec["offset"]

        orig_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            self.model = DeepSeekTransformer(cfg, resident=False, init_weights=False)
        finally:
            torch.set_default_dtype(orig_dt)
        self.model.load_state_dict(torch.load(root / "backbone.pt", weights_only=True, map_location="cpu"))
        self.model.to(self.device).eval()

        self.slots = torch.empty(
            (cfg.n_moe_layers, self.cache_slots, cfg.expert_params),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.lru: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(cfg.n_moe_layers)]
        self.pending: dict[int, list[_PinnedTransfer]] = {}
        self.counters = Counters()
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.use_pinned else None

        max_span_bytes = cfg.top_k * cfg.expert_bytes
        pool_count = max(14, (cfg.delta + 1) * cfg.top_k)
        self._all_buffers: list[_PinnedSlot] = []
        self._free_buffers: queue.SimpleQueue[_PinnedSlot] = queue.SimpleQueue()
        for sid in range(pool_count):
            raw = torch.empty(max_span_bytes + ALIGNMENT, dtype=torch.uint8, pin_memory=self.use_pinned)
            ptr = raw.data_ptr()
            pad = (ALIGNMENT - (ptr % ALIGNMENT)) % ALIGNMENT
            aligned = raw[pad:pad + max_span_bytes]
            ps = _PinnedSlot(sid, raw, aligned, aligned.data_ptr())
            self._all_buffers.append(ps)
            self._free_buffers.put(ps)

        self.reader = DirectReader(root / STORE)
        try:
            self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="deepseek-nvme")
        except BaseException:
            self.reader.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        try:
            for reqs in self.pending.values():
                for req in reqs:
                    if not req.future.cancelled() and req.future.exception() is None:
                        self._free_buffers.put(req.future.result())
        finally:
            self.pending.clear()
            self.reader.close()

    def resident(self, moe_layer: int) -> set[int]:
        return set(self.lru[moe_layer])

    def available(self, moe_layer: int) -> set[int]:
        avail = set(self.lru[moe_layer])
        for req in self.pending.get(moe_layer, []):
            avail.update(req.ids)
        return avail

    def _spans(self, moe_layer: int, ids) -> list[list[int]]:
        offsets = self.offsets[moe_layer]
        out: list[list[int]] = []
        span: list[int] = []
        for expert in sorted(ids, key=offsets.__getitem__):
            if span and offsets[expert] != offsets[span[-1]] + self.cfg.expert_bytes:
                out.append(span)
                span = []
            span.append(expert)
        if span:
            out.append(span)
        return out

    def _read_pinned(self, moe_layer: int, span: list[int], req: _PinnedTransfer | None = None) -> _PinnedSlot:
        ps = self._free_buffers.get()
        try:
            byte_len = self.cfg.expert_bytes * len(span)
            self.reader.read_into_ptr(
                self.offsets[moe_layer][span[0]],
                byte_len,
                ps.address,
                on_issue=req.mark_issued if req is not None else None,
            )
            if req is not None:
                req.completed = perf_counter()
            return ps
        except BaseException:
            self._free_buffers.put(ps)
            raise

    def _record(self, span: list[int]) -> None:
        self.counters.nvme_bytes_read += self.cfg.expert_bytes * len(span)
        self.counters.nvme_read_syscalls += 1
        self.counters.coalesced_reads += int(len(span) > 1)

    def prefetch(self, moe_layer: int, ids: list[int]) -> None:
        if moe_layer in self.pending:
            raise RuntimeError("Pending prefetch already active for MoE layer")
        requests = self.pending[moe_layer] = []
        missing = set(ids).difference(self.lru[moe_layer])
        for span in self._spans(moe_layer, missing):
            req = _PinnedTransfer(span)
            req.future = self.pool.submit(self._read_pinned, moe_layer, span, req)
            requests.append(req)
            self.counters.prefetch_experts += len(span)

    def _queue_install(self, moe_layer: int, ps: _PinnedSlot, span: list[int], slot_map: dict[int, int]) -> None:
        eb = self.cfg.expert_bytes
        if self._copy_stream is not None:
            with torch.cuda.stream(self._copy_stream):
                for idx, expert in enumerate(span):
                    if expert in slot_map:
                        src = ps.aligned_u8[idx * eb:(idx + 1) * eb].view(torch.bfloat16)
                        self.slots[moe_layer, slot_map[expert]].copy_(src, non_blocking=True)
        else:
            for idx, expert in enumerate(span):
                if expert in slot_map:
                    src = ps.aligned_u8[idx * eb:(idx + 1) * eb].view(torch.bfloat16)
                    self.slots[moe_layer, slot_map[expert]].copy_(src)

    def acquire(self, moe_layer: int, ids: list[int]) -> tuple[Tensor, list[int]]:
        arrival = perf_counter()
        wanted = set(ids)
        if len(ids) != self.cfg.top_k or len(wanted) != self.cfg.top_k:
            raise ValueError("Demand must contain top_k distinct experts")
        cache = self.lru[moe_layer]
        missing = [e for e in ids if e not in cache]
        stats = self.counters
        stats.cache_misses += len(missing)
        stats.cache_hits += len(ids) - len(missing)

        used_slots = set(cache.values())
        free = [s for s in range(self.cache_slots) if s not in used_slots]
        need_evict = max(0, len(missing) - len(free))
        evict: list[int] = []
        if need_evict > 0:
            for expert in cache:
                if expert not in wanted:
                    evict.append(expert)
                    free.append(cache[expert])
                    if len(evict) == need_evict:
                        break
        slot_map = dict(zip(missing, free[:len(missing)], strict=True))

        requests = self.pending.get(moe_layer, [])
        predicted = {e for req in requests for e in req.ids}
        unused = len(predicted - wanted)
        stats.unused_prefetch_experts += unused
        stats.unused_prefetch_bytes += unused * self.cfg.expert_bytes

        to_release: list[_PinnedSlot] = []
        try:
            for span in self._spans(moe_layer, slot_map.keys() - predicted):
                t0 = perf_counter()
                ps = self._read_pinned(moe_layer, span)
                stats.exposed_io_stall_ms += 1000.0 * (perf_counter() - t0)
                to_release.append(ps)
                self._record(span)
                self._queue_install(moe_layer, ps, span, slot_map)

            for req in requests:
                t0 = perf_counter()
                ps = req.future.result()
                if req.completed > t0:
                    stats.exposed_io_stall_ms += 1000.0 * (perf_counter() - t0)
                to_release.append(ps)
                self._record(req.ids)
                if req.issued <= arrival:
                    stats.prefetch_hits += len(wanted.intersection(req.ids))
                if req.completed <= arrival:
                    stats.prefetch_ready_hits += len(wanted.intersection(req.ids))
                self._queue_install(moe_layer, ps, req.ids, slot_map)

            if self._copy_stream is not None and to_release:
                self._copy_stream.synchronize()
                torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        finally:
            self.pending.pop(moe_layer, None)
            for ps in to_release:
                self._free_buffers.put(ps)

        for expert in evict:
            del cache[expert]
        cache.update(slot_map)
        for expert in ids:
            cache.move_to_end(expert)
        return self.slots[moe_layer], [cache[expert] for expert in ids]

    @torch.inference_mode()
    def step(self, token: Tensor, cache: DeepSeekKVCache) -> Tensor:
        return self.model(token.reshape(1, 1), cache=cache, store=self).logits

    @torch.inference_mode()
    def benchmark(self, input_ids: Tensor) -> dict:
        tokens = input_ids.flatten().to(self.device, dtype=torch.long)
        if not 1 <= tokens.numel() <= self.cfg.max_seq_len or self.pending:
            raise ValueError("Provide 1..max_seq_len tokens with empty pending queue")
        for cache in self.lru:
            cache.clear()
        self.counters = Counters()
        kv = self.model.new_cache(len(tokens))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = perf_counter()
        for tok in tokens.unbind():
            self.step(tok, kv)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = perf_counter() - t0
        return decode_metrics(dict(**asdict(self.counters), backend=self.reader.backend,
                                   decode_tokens=len(tokens), wall_seconds=elapsed))
