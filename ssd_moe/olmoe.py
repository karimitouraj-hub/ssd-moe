"""Phase 2: Clean-room OLMoE-1B-7B (6.9B) loader, frozen-FFN self-teacher router
KL-distillation with working-set + Δ-layer lookahead losses, and Zero-Copy
CUDA-Pinned Win32 Direct-I/O NVMe streaming engine.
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
from torch.utils.checkpoint import checkpoint

from .direct_io import ALIGNMENT, DirectReader, DirectWriter
from .model import KVCache, _batched, _grouped, reroute_topk
from .nvme_engine import STORE, Counters
from .report import decode_metrics


@dataclass(frozen=True)
class OLMoEConfig:
    n_layers: int = 16
    d_model: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 16
    d_ff: int = 1024
    n_experts: int = 64
    top_k: int = 8
    vocab_size: int = 50304
    max_seq_len: int = 512
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    norm_topk_prob: bool = False
    delta: int = 2
    prefetch_enabled: bool = False
    predictor_bce: bool = False

    @classmethod
    def micro(cls, *, prefetch_enabled: bool = True) -> "OLMoEConfig":
        return cls(
            n_layers=4,
            d_model=64,
            n_heads=4,
            n_kv_heads=4,
            d_ff=32,
            n_experts=8,
            top_k=2,
            vocab_size=256,
            max_seq_len=64,
            prefetch_enabled=prefetch_enabled,
        )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def expert_params(self) -> int:
        return 3 * self.d_model * self.d_ff

    @property
    def expert_bytes(self) -> int:
        return 2 * self.expert_params


class OLMoEOutput(NamedTuple):
    logits: Tensor | None
    normed_hidden: Tensor
    router_logits: Tensor
    probs: Tensor
    indices: Tensor
    predictions: Tensor | None


class OLMoERMSNorm(nn.Module):
    """Exact OLMoE / T5 RMSNorm (rounds normalized hidden state to input dtype before weight multiply)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(dt)


class OLMoEAttention(nn.Module):
    def __init__(self, cfg: OLMoEConfig):
        super().__init__()
        self.cfg = cfg
        self.h = cfg.n_heads
        self.kv = cfg.n_kv_heads
        self.d = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, self.h * self.d, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.kv * self.d, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.h * self.d, cfg.d_model, bias=False)
        # OLMoE applies RMSNorm across full projection dims BEFORE splitting heads
        self.q_norm = OLMoERMSNorm(self.h * self.d, eps=cfg.rms_norm_eps)
        self.k_norm = OLMoERMSNorm(self.kv * self.d, eps=cfg.rms_norm_eps)

    @staticmethod
    def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        a, b = x.float().chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)

    def forward(self, x: Tensor, angles: tuple[Tensor, Tensor], cache: KVCache | None, layer: int) -> Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x)).view(b, t, self.h, self.d).transpose(1, 2)
        k = self.k_norm(self.k_proj(x)).view(b, t, self.kv, self.d).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv, self.d).transpose(1, 2)
        q = self.rotate(q, *angles)
        k = self.rotate(k, *angles)
        if cache is not None:
            pos = cache.position
            keys, values = cache.data[layer].unbind(0)
            keys[:, :, pos:pos + 1].copy_(k)
            values[:, :, pos:pos + 1].copy_(v)
            k, v = keys[:, :, :pos + 1], values[:, :, :pos + 1]
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=(cache is None and t > 1), enable_gqa=(self.h != self.kv)
        )
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1))


class OLMoESparseLayer(nn.Module):
    def __init__(self, cfg: OLMoEConfig, resident: bool = True, init_weights: bool = True):
        super().__init__()
        self.cfg = cfg
        self.gate = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.predictor = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        if init_weights:
            nn.init.normal_(self.predictor.weight, std=0.02)
        # Keep frozen copy of pretrained router weights for zero-extra-VRAM self-teacher distillation
        self.register_buffer("teacher_gate_weight", torch.zeros(cfg.n_experts, cfg.d_model), persistent=False)
        if resident:
            self.experts = nn.Parameter(torch.empty(cfg.n_experts, cfg.expert_params))
            if init_weights:
                nn.init.normal_(self.experts, std=0.02)
        else:
            self.register_parameter("experts", None)

    def predict(self, x: Tensor) -> Tensor:
        logits = self.predictor(x).float()
        return torch.sigmoid(logits) if self.cfg.predictor_bce else logits.softmax(dim=-1)

    def forward(self, x: Tensor, layer: int, store=None, *, use_teacher_gate: bool = False):
        cfg = self.cfg
        gate_w = self.teacher_gate_weight if use_teacher_gate else self.gate.weight
        router_logits = F.linear(x, gate_w).float()
        probs = router_logits.softmax(dim=-1)

        tol = getattr(store, "reroute_tol", 0.0) if (store is not None and not use_teacher_gate) else 0.0
        if tol > 0.0 and probs.numel() == cfg.n_experts:
            p_cpu = probs.flatten().cpu().tolist()
            order = sorted(range(len(p_cpu)), key=p_cpu.__getitem__, reverse=True)
            avail = store.available(layer) if hasattr(store, "available") else set()
            picked = reroute_topk(p_cpu, order, avail, tol, cfg.top_k)
            ids = probs.new_tensor(picked, dtype=torch.long).view(*probs.shape[:-1], cfg.top_k)
            top_vals = probs.gather(-1, ids)
        else:
            top_vals, ids = torch.topk(probs, cfg.top_k, dim=-1)

        if cfg.norm_topk_prob:
            top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True)
        weights = top_vals.view(-1, cfg.top_k, 1)

        rows = x.reshape(-1, cfg.d_model)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            rows = rows.to(torch.get_autocast_dtype("cuda"))

        if store is not None or len(rows) == 1:
            order_ids = ids.flatten()
            if store is None:
                records = self.experts.index_select(0, order_ids)
                outputs = _batched(rows.expand(cfg.top_k, 1, -1), records).squeeze(1)
            else:
                bank, slots = store.acquire(layer, order_ids.tolist())
                slot_idx = order_ids.new_tensor(slots)
                if bank.size(0) == cfg.top_k:
                    outputs = _batched(rows.expand(cfg.top_k, 1, -1), bank).squeeze(1).index_select(0, slot_idx)
                else:
                    outputs = _batched(rows.expand(cfg.top_k, 1, -1), bank.index_select(0, slot_idx)).squeeze(1)
            outputs = outputs.unsqueeze(0)
        else:
            outputs = _grouped(rows, self.experts, ids.reshape(-1, cfg.top_k))

        y = (outputs.float() * weights).sum(dim=1).to(x.dtype)
        return y.view_as(x), router_logits, probs, ids


class OLMoEDecoderBlock(nn.Module):
    def __init__(self, cfg: OLMoEConfig, resident: bool = True, init_weights: bool = True):
        super().__init__()
        self.input_layernorm = OLMoERMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.self_attn = OLMoEAttention(cfg)
        self.post_attention_layernorm = OLMoERMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = OLMoESparseLayer(cfg, resident, init_weights=init_weights)


class OLMoETransformer(nn.Module):
    def __init__(self, cfg: OLMoEConfig, *, resident: bool = True, init_weights: bool = True):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            OLMoEDecoderBlock(cfg, resident, init_weights=init_weights) for _ in range(cfg.n_layers)
        )
        self.norm = OLMoERMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.register_buffer("positions", torch.arange(4096), persistent=False)

    def new_cache(self, max_len: int | None = None) -> KVCache:
        c = self.cfg
        seq = max_len or c.max_seq_len
        return KVCache(self.embed_tokens.weight.new_empty(
            c.n_layers, 2, 1, c.n_kv_heads, seq, c.head_dim
        ))

    def _angles(self, start: int, count: int) -> tuple[Tensor, Tensor]:
        d = self.cfg.head_dim
        freq = torch.arange(0, d, 2, device=self.positions.device, dtype=torch.float32)
        inv_freq = 1.0 / (self.cfg.rope_theta ** (freq / d))
        theta = self.positions[start:start + count, None].float() * inv_freq
        return theta.cos(), theta.sin()

    def freeze_for_router_distillation(self) -> tuple[int, int]:
        """Freeze 99.94% of parameters; train only the 16 gates + lookahead predictors."""
        for block in self.layers:
            block.mlp.teacher_gate_weight.copy_(block.mlp.gate.weight.detach())
            # Warm-start lookahead predictors from pretrained router weights for faster convergence
            block.mlp.predictor.weight.data.copy_(block.mlp.gate.weight.detach())
        total = 0
        trainable = 0
        for name, param in self.named_parameters():
            total += param.numel()
            is_router = ".mlp.gate." in name or ".mlp.predictor." in name
            param.requires_grad_(is_router)
            if is_router:
                trainable += param.numel()
        return trainable, total

    def forward(
        self,
        input_ids: Tensor,
        *,
        cache: KVCache | None = None,
        store=None,
        use_teacher_gate: bool = False,
        return_logits: bool = True,
        grad_checkpoint: bool = False,
    ) -> OLMoEOutput:
        cfg = self.cfg
        start = cache.position if cache is not None else 0
        if (store is not None or cache is not None) and input_ids.shape != (1, 1):
            raise ValueError("Decode one token at a time when using KV cache or NVMe store")
        x = self.embed_tokens(input_ids.long())
        if grad_checkpoint and torch.is_grad_enabled() and store is None and cache is None:
            x = x.requires_grad_(True)
        angles = self._angles(start, x.size(1))
        r_logits, probs, indices, predictions = [], [], [], []

        for i, block in enumerate(self.layers):
            run_pred = cfg.prefetch_enabled and not use_teacher_gate
            if store is not None and getattr(store, "prefetch_min_prob", 0.0) >= 1.0:
                run_pred = False
            if run_pred:
                targets = range(min(cfg.delta + 1, cfg.n_layers)) if i == 0 else (i + cfg.delta,)
                for target in targets:
                    if target >= cfg.n_layers:
                        break
                    pred = self.layers[target].mlp.predict(x)
                    predictions.append(pred)
                    if store is not None and target >= cfg.delta:
                        tol = getattr(store, "reroute_tol", 0.0)
                        min_p = getattr(store, "prefetch_min_prob", 0.0)
                        p_cpu = pred.flatten().cpu().tolist()
                        order = sorted(range(len(p_cpu)), key=p_cpu.__getitem__, reverse=True)
                        if tol > 0.0 and hasattr(store, "resident"):
                            cand = reroute_topk(p_cpu, order, store.resident(target), tol, cfg.top_k)
                        else:
                            cand = order[:cfg.top_k]
                        ids_pf = [idx for idx in cand if p_cpu[idx] >= min_p]
                        store.prefetch(target, ids_pf)

            if grad_checkpoint and torch.is_grad_enabled() and store is None and cache is None:
                def _run_block(h: Tensor, blk: OLMoEDecoderBlock = block, li: int = i):
                    h = h + blk.self_attn(blk.input_layernorm(h), angles, None, li)
                    y_out, rl_out, p_out, id_out = blk.mlp(blk.post_attention_layernorm(h), li, None,
                                                           use_teacher_gate=use_teacher_gate)
                    return h + y_out, rl_out, p_out, id_out

                x, rl, p, ids = checkpoint(_run_block, x, use_reentrant=False)
            else:
                x = x + block.self_attn(block.input_layernorm(x), angles, cache, i)
                y, rl, p, ids = block.mlp(block.post_attention_layernorm(x), i, store,
                                          use_teacher_gate=use_teacher_gate)
                x = x + y
            r_logits.append(rl)
            probs.append(p)
            indices.append(ids)

        if cache is not None:
            cache.position += 1
        normed = self.norm(x)
        logits = self.lm_head(normed) if return_logits else None
        return OLMoEOutput(
            logits=logits,
            normed_hidden=normed,
            router_logits=torch.stack(r_logits),
            probs=torch.stack(probs),
            indices=torch.stack(indices),
            predictions=torch.stack(predictions) if predictions else None,
        )


@torch.no_grad()
def load_pretrained_olmoe(hf_dir: str | Path, *, device: str | torch.device = "cpu",
                          dtype: torch.dtype = torch.bfloat16,
                          prefetch_enabled: bool = True) -> OLMoETransformer:
    """Stream OLMoE-1B-7B weights directly from HuggingFace safetensors shards into our packed layout."""
    hf_dir = Path(hf_dir)
    raw_cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    cfg = OLMoEConfig(
        n_layers=raw_cfg["num_hidden_layers"],
        d_model=raw_cfg["hidden_size"],
        n_heads=raw_cfg["num_attention_heads"],
        n_kv_heads=raw_cfg["num_key_value_heads"],
        d_ff=raw_cfg["intermediate_size"],
        n_experts=raw_cfg["num_experts"],
        top_k=raw_cfg["num_experts_per_tok"],
        vocab_size=raw_cfg["vocab_size"],
        max_seq_len=512,
        rms_norm_eps=raw_cfg.get("rms_norm_eps", 1e-5),
        rope_theta=float(raw_cfg.get("rope_theta", 10000.0)),
        norm_topk_prob=bool(raw_cfg.get("norm_topk_prob", False)),
        delta=2,
        prefetch_enabled=prefetch_enabled,
    )
    # Allocate model directly in target dtype on CPU first to avoid FP32 28 GB peak RAM
    orig_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = OLMoETransformer(cfg, resident=True, init_weights=False)
    finally:
        torch.set_default_dtype(orig_dtype)

    index = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    shards_to_keys: dict[str, list[str]] = {}
    for k, s in weight_map.items():
        shards_to_keys.setdefault(s, []).append(k)

    d_ff_elems = cfg.d_model * cfg.d_ff
    for shard_name in sorted(shards_to_keys):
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
                elif sub == "self_attn.k_proj.weight":
                    block.self_attn.k_proj.weight.copy_(t)
                elif sub == "self_attn.v_proj.weight":
                    block.self_attn.v_proj.weight.copy_(t)
                elif sub == "self_attn.o_proj.weight":
                    block.self_attn.o_proj.weight.copy_(t)
                elif sub == "self_attn.q_norm.weight":
                    block.self_attn.q_norm.weight.copy_(t)
                elif sub == "self_attn.k_norm.weight":
                    block.self_attn.k_norm.weight.copy_(t)
                elif sub == "mlp.gate.weight":
                    block.mlp.gate.weight.copy_(t)
                    block.mlp.teacher_gate_weight.copy_(t)
                    block.mlp.predictor.weight.copy_(t)
                elif sub.startswith("mlp.experts."):
                    ei = int(parts[5])
                    proj = parts[6]
                    flat = t.reshape(-1)
                    if proj == "gate_proj":
                        block.mlp.experts.data[ei, :d_ff_elems].copy_(flat)
                    elif proj == "up_proj":
                        block.mlp.experts.data[ei, d_ff_elems:2 * d_ff_elems].copy_(flat)
                    elif proj == "down_proj":
                        block.mlp.experts.data[ei, 2 * d_ff_elems:].copy_(flat)
        del tensors

    if torch.device(device).type != "cpu":
        model = model.to(device)
    return model


@torch.no_grad()
def export_olmoe_nvme_store(model: OLMoETransformer, root: str | Path,
                            permutations: list[list[int]] | None = None) -> dict:
    """Export 12.0 GiB BF16 expert bank with 4096-byte sector alignment and co-activation LBA order."""
    cfg, root = model.cfg, Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if cfg.expert_bytes % ALIGNMENT:
        raise ValueError("Expert record bytes must be a multiple of 4096")
    ids = list(range(cfg.n_experts))
    if permutations is None:
        permutations = [ids] * cfg.n_layers
    if len(permutations) != cfg.n_layers or any(sorted(p) != ids for p in permutations):
        raise ValueError("Each layer permutation must list every expert ID once")

    manifest = {
        "model_family": "olmoe",
        "config": asdict(cfg),
        "dtype": "bfloat16",
        "alignment": ALIGNMENT,
        "record_order": ["W_gate", "W_up", "W_down"],
        "records": [],
    }
    (root / "manifest.json").unlink(missing_ok=True)
    with DirectWriter(root / STORE) as writer:
        offset = 0
        for layer, order in enumerate(permutations):
            experts = model.layers[layer].mlp.experts
            data = experts.detach().to(device="cpu", dtype=torch.bfloat16)[order].contiguous()
            writer.write(offset, memoryview(data.view(torch.uint8).numpy()))
            for expert in order:
                manifest["records"].append({
                    "layer_id": layer,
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


@dataclass
class _PinnedSlot:
    slot_id: int
    raw: Tensor
    aligned_u8: Tensor
    address: int


@dataclass
class _PinnedTransfer:
    ids: list[int]
    future: Future[_PinnedSlot] = field(init=False)
    issued: float = 0.0
    completed: float = 0.0

    def mark_issued(self) -> None:
        self.issued = perf_counter()


class OLMoENVMeEngine:
    """Zero-copy CUDA-pinned Win32 Direct-I/O streaming engine supporting arbitrary
    LRU cache capacities (cache_slots >= top_k), Δ-layer overlapped prefetching,
    and cache-conditional τ-rerouting.
    """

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
        cfg = self.cfg = OLMoEConfig(**manifest["config"])
        self.cache_slots = cache_slots if cache_slots is not None else cfg.top_k
        if not cfg.top_k <= self.cache_slots <= cfg.n_experts:
            raise ValueError("cache_slots must satisfy top_k <= cache_slots <= n_experts")
        self.prefetch_min_prob = float(prefetch_min_prob)
        self.reroute_tol = float(reroute_tol)
        self.device = torch.device(device)
        self.use_pinned = self.device.type == "cuda"

        self.offsets = [{} for _ in range(cfg.n_layers)]
        for rec in manifest["records"]:
            self.offsets[rec["layer_id"]][rec["expert_id"]] = rec["offset"]

        orig_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            self.model = OLMoETransformer(cfg, resident=False, init_weights=False)
        finally:
            torch.set_default_dtype(orig_dtype)
        self.model.load_state_dict(torch.load(root / "backbone.pt", weights_only=True, map_location="cpu"))
        self.model.to(self.device).eval()

        self.slots = torch.empty(
            (cfg.n_layers, self.cache_slots, cfg.expert_params),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.lru: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(cfg.n_layers)]
        self.pending: dict[int, list[_PinnedTransfer]] = {}
        self.counters = Counters()
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.use_pinned else None

        # Pre-allocate 4096-byte aligned pinned DMA staging slots (capacity >= (delta+1)*top_k)
        max_span_bytes = cfg.top_k * cfg.expert_bytes
        pool_count = max(16, (cfg.delta + 1) * cfg.top_k)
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
            self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="olmoe-nvme")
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

    def resident(self, layer: int) -> set[int]:
        return set(self.lru[layer])

    def available(self, layer: int) -> set[int]:
        avail = set(self.lru[layer])
        for req in self.pending.get(layer, []):
            avail.update(req.ids)
        return avail

    def _spans(self, layer: int, ids) -> list[list[int]]:
        offsets = self.offsets[layer]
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

    def _read_pinned(self, layer: int, span: list[int], req: _PinnedTransfer | None = None) -> _PinnedSlot:
        ps = self._free_buffers.get()
        try:
            byte_len = self.cfg.expert_bytes * len(span)
            self.reader.read_into_ptr(
                self.offsets[layer][span[0]],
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

    def prefetch(self, layer: int, ids: list[int]) -> None:
        if layer in self.pending:
            raise RuntimeError("Pending prefetch already active for layer")
        requests = self.pending[layer] = []
        missing = set(ids).difference(self.lru[layer])
        for span in self._spans(layer, missing):
            req = _PinnedTransfer(span)
            req.future = self.pool.submit(self._read_pinned, layer, span, req)
            requests.append(req)
            self.counters.prefetch_experts += len(span)

    def _queue_install(self, layer: int, ps: _PinnedSlot, span: list[int], slot_map: dict[int, int]) -> None:
        ep = self.cfg.expert_params
        eb = self.cfg.expert_bytes
        if self._copy_stream is not None:
            with torch.cuda.stream(self._copy_stream):
                for idx, expert in enumerate(span):
                    if expert in slot_map:
                        src = ps.aligned_u8[idx * eb:(idx + 1) * eb].view(torch.bfloat16)
                        self.slots[layer, slot_map[expert]].copy_(src, non_blocking=True)
        else:
            for idx, expert in enumerate(span):
                if expert in slot_map:
                    src = ps.aligned_u8[idx * eb:(idx + 1) * eb].view(torch.bfloat16).view(ep)
                    self.slots[layer, slot_map[expert]].copy_(src)

    def acquire(self, layer: int, ids: list[int]) -> tuple[Tensor, list[int]]:
        arrival = perf_counter()
        wanted = set(ids)
        if len(ids) != self.cfg.top_k or len(wanted) != self.cfg.top_k:
            raise ValueError("Demand must contain top_k distinct experts")
        cache = self.lru[layer]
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

        requests = self.pending.get(layer, [])
        predicted = {e for req in requests for e in req.ids}
        unused = len(predicted - wanted)
        stats.unused_prefetch_experts += unused
        stats.unused_prefetch_bytes += unused * self.cfg.expert_bytes

        to_release: list[_PinnedSlot] = []
        try:
            for span in self._spans(layer, slot_map.keys() - predicted):
                t0 = perf_counter()
                ps = self._read_pinned(layer, span)
                stats.exposed_io_stall_ms += 1000.0 * (perf_counter() - t0)
                to_release.append(ps)
                self._record(span)
                self._queue_install(layer, ps, span, slot_map)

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
                self._queue_install(layer, ps, req.ids, slot_map)

            if self._copy_stream is not None and to_release:
                self._copy_stream.synchronize()
                torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        finally:
            self.pending.pop(layer, None)
            for ps in to_release:
                self._free_buffers.put(ps)

        for expert in evict:
            del cache[expert]
        cache.update(slot_map)
        for expert in ids:
            cache.move_to_end(expert)
        return self.slots[layer], [cache[expert] for expert in ids]

    @torch.inference_mode()
    def step(self, token: Tensor, cache: KVCache) -> Tensor:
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


def chunked_teacher_kl(
    student_normed: Tensor,
    teacher_normed: Tensor,
    lm_head_weight: Tensor,
    chunk_tokens: int = 256,
) -> Tensor:
    """Exact full-vocabulary (50,304) KL(P_teacher || P_student) computed in 256-token
    FP32 chunks (~51 MiB temporary VRAM) with zero approximation.
    """
    s_flat = student_normed.reshape(-1, student_normed.size(-1))
    t_flat = teacher_normed.reshape(-1, teacher_normed.size(-1))
    total_tokens = s_flat.size(0)
    kl_chunks = []
    for s_ch, t_ch in zip(s_flat.split(chunk_tokens), t_flat.split(chunk_tokens)):
        with torch.no_grad():
            t_logits = F.linear(t_ch, lm_head_weight).float()
            t_log_probs = F.log_softmax(t_logits, dim=-1)
        s_logits = F.linear(s_ch, lm_head_weight).float()
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        kl_chunks.append(
            F.kl_div(s_log_probs, t_log_probs, log_target=True, reduction="none").sum(dim=-1).sum()
        )
    return (torch.stack(kl_chunks).sum() / total_tokens).clamp_min(0.0)


def topk_margin_mask(router_logits: Tensor, top_k: int = 8, temp: float = 0.18) -> Tensor:
    """Scale-invariant smooth Top-k inclusion mask m_{t,e} = sigmoid((z_{t,e} - theta_t) / temp)
    on per-token z-scored router logits z = (s - mean(s)) / (std(s) + 1e-5).
    Prevents trivial logit-norm inflation while focusing working-set gradients directly
    on the discrete top-k boundary.
    """
    s = router_logits.float()
    z = (s - s.mean(dim=-1, keepdim=True)) / (s.std(dim=-1, keepdim=True) + 1e-5)
    top_kp1 = z.topk(min(top_k + 1, z.size(-1)), dim=-1).values.detach()
    theta = 0.5 * (top_kp1[..., top_k - 1:top_k] + top_kp1[..., -1:])
    return torch.sigmoid((z - theta) / temp)

