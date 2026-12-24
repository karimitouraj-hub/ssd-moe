"""Direct I/O for a single autoregressive stream. The cache holds BF16 weights."""

from __future__ import annotations

import json
import mmap
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from .direct_io import ALIGNMENT, DirectReader, DirectWriter
from .model import KVCache, ModelConfig, Transformer
from .report import decode_metrics


STORE = "weights.nvme_experts"


@torch.no_grad()
def export_nvme_store(model: Transformer, root, permutations=None) -> dict:
    """Write a layer-major BF16 store. Each permutation lists logical IDs in disk order."""
    cfg, root = model.cfg, Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if cfg.expert_bytes % ALIGNMENT:
        raise ValueError("The BF16 expert record must occupy complete 4096-byte sectors")
    ids = list(range(cfg.n_experts))
    if permutations is None:
        permutations = [ids] * cfg.n_layers
    if (len(permutations) != cfg.n_layers or any(sorted(order) != ids for order in permutations)
            or any(block.moe.experts is None for block in model.layers)):
        raise ValueError("Supply all resident experts exactly once per layer")
    manifest = {"config": asdict(cfg), "dtype": "bfloat16", "alignment": ALIGNMENT,
                "record_order": ["W_gate", "W_up", "W_down"], "records": []}
    # Invalidate a previous manifest before replacing its data.
    (root / "manifest.json").unlink(missing_ok=True)
    with DirectWriter(root / STORE) as writer:
        offset = 0
        for layer, order in enumerate(permutations):
            experts = model.layers[layer].moe.experts
            data = experts.to(device="cpu", dtype=torch.bfloat16)[order].contiguous()
            writer.write(offset, memoryview(data.view(torch.uint8).numpy()))
            for expert in order:
                manifest["records"].append(dict(layer_id=layer, expert_id=expert,
                                                offset=offset, byte_length=cfg.expert_bytes))
                offset += cfg.expert_bytes
    backbone = {k: v.to(device="cpu", dtype=torch.bfloat16)
                for k, v in model.state_dict().items() if not k.endswith(".moe.experts")}
    torch.save(backbone, root / "backbone.pt")
    path = root / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return manifest


def _index(root, manifest, cfg):
    offsets = [{} for _ in range(cfg.n_layers)]
    size = cfg.expert_bytes
    total = cfg.n_layers * cfg.n_experts
    if (manifest.get("dtype") != "bfloat16" or size % ALIGNMENT
            or manifest.get("alignment") != ALIGNMENT
            or manifest.get("record_order") != ["W_gate", "W_up", "W_down"]
            or len(manifest["records"]) != total or (root / STORE).stat().st_size != total * size):
        raise ValueError("The expert store size or format is invalid")
    for i, rec in enumerate(manifest["records"]):
        layer, expert = rec["layer_id"], rec["expert_id"]
        if (layer != i // cfg.n_experts or not 0 <= expert < cfg.n_experts
                or expert in offsets[layer] or rec["byte_length"] != size or rec["offset"] != i * size):
            raise ValueError(f"Invalid expert record {i}")
        offsets[layer][expert] = i * size
    return offsets


@dataclass
class _Transfer:
    ids: list[int]
    result: Future[mmap.mmap] = field(init=False)
    issued: float = 0.0
    completed: float = 0.0

    def mark_issued(self):
        self.issued = perf_counter()


@dataclass
class Counters:
    nvme_bytes_read: int = 0
    nvme_read_syscalls: int = 0
    coalesced_reads: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    prefetch_experts: int = 0
    prefetch_hits: int = 0
    prefetch_ready_hits: int = 0
    unused_prefetch_experts: int = 0
    unused_prefetch_bytes: int = 0
    exposed_io_stall_ms: float = 0.0


class NVMeEngine:
    """Keep the backbone and a fixed number of records per layer on the device.

    Workers read into anonymous host pages. Only demanded experts enter the
    device cache. A wrong prediction consumes I/O and never evicts a cache hit.
    """

    def __init__(self, root, device="cuda", workers=4, prefetch_min_prob: float = 0.0,
                 reroute_tol: float = 0.0):
        root = Path(root)
        self.prefetch_min_prob = float(prefetch_min_prob)
        self.reroute_tol = float(reroute_tol)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        cfg = self.cfg = ModelConfig(**manifest["config"])
        self.offsets = _index(root, manifest, cfg)
        self.device = torch.device(device)
        self.model = Transformer(cfg, resident=False).bfloat16()
        self.model.load_state_dict(torch.load(root / "backbone.pt", weights_only=True, map_location="cpu"))
        self.model.to(self.device).eval()
        self.slots = torch.empty((cfg.n_layers, cfg.top_k, cfg.expert_params),
                                 device=device, dtype=torch.bfloat16)
        self.lru = [OrderedDict() for _ in self.offsets]
        self.pending: dict[int, list[_Transfer]] = {}
        self.counters = Counters()
        self.reader = DirectReader(root / STORE)
        try:
            self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="nvme-prefetch")
        except BaseException:
            self.reader.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        self.pool.shutdown(wait=True)
        try:
            for requests in self.pending.values():
                for req in requests:
                    if not req.result.cancelled() and req.result.exception() is None:
                        req.result.result().close()
        finally:
            self.pending.clear()
            self.reader.close()

    def _spans(self, layer, ids):
        """Combine neighboring physical records, regardless of their logical IDs."""
        offsets = self.offsets[layer]
        span = []
        for expert in sorted(ids, key=offsets.__getitem__):
            if span and offsets[expert] != offsets[span[-1]] + self.cfg.expert_bytes:
                yield span
                span = []
            span.append(expert)
        if span:
            yield span

    def _read(self, layer, span, req=None):
        buf = self.reader.read(self.offsets[layer][span[0]], self.cfg.expert_bytes * len(span),
                               on_issue=req.mark_issued if req is not None else None)
        if req is not None:
            req.completed = perf_counter()
        return buf

    def _record(self, span):
        self.counters.nvme_bytes_read += self.cfg.expert_bytes * len(span)
        self.counters.nvme_read_syscalls += 1
        self.counters.coalesced_reads += int(len(span) > 1)

    def resident(self, layer: int) -> set[int]:
        return set(self.lru[layer])

    def available(self, layer: int) -> set[int]:
        avail = set(self.lru[layer])
        for req in self.pending.get(layer, []):
            avail.update(req.ids)
        return avail

    def prefetch(self, layer: int, ids: list[int]):
        if layer in self.pending:
            raise RuntimeError("The previous prediction for this layer is still pending")
        requests = self.pending[layer] = []
        missing = set(ids).difference(self.lru[layer])
        for span in self._spans(layer, missing):
            req = _Transfer(span)
            req.result = self.pool.submit(self._read, layer, span, req)
            requests.append(req)
            self.counters.prefetch_experts += len(span)

    def _install(self, layer, buf, span, slots):
        for index, expert in enumerate(span):
            if expert in slots:
                src = torch.frombuffer(buf, dtype=torch.bfloat16, count=self.cfg.expert_params,
                                       offset=index * self.cfg.expert_bytes)
                # A blocking copy keeps the host page alive until the transfer ends.
                self.slots[layer, slots[expert]].copy_(src)
                del src

    def acquire(self, layer: int, ids: list[int]) -> tuple[Tensor, list[int]]:
        """Reserve existing hits before replacing the least recently used records."""
        arrival = perf_counter()
        wanted = set(ids)
        if len(ids) != self.cfg.top_k or len(wanted) != self.cfg.top_k:
            raise ValueError("Each demand must contain exactly top_k distinct experts")
        cache = self.lru[layer]
        missing = [expert for expert in ids if expert not in cache]
        stats = self.counters
        stats.cache_misses += len(missing)
        stats.cache_hits += len(ids) - len(missing)
        free = list(range(len(cache), self.cfg.top_k))
        evict = [expert for expert in cache if expert not in wanted]
        free.extend(cache[expert] for expert in evict)
        slots = dict(zip(missing, free, strict=True))

        requests = self.pending.get(layer, [])
        predicted = {e for req in requests for e in req.ids}
        unused = len(predicted - wanted)
        stats.unused_prefetch_experts += unused
        stats.unused_prefetch_bytes += unused * self.cfg.expert_bytes
        # Demand reads can overlap outstanding speculative reads.
        for span in self._spans(layer, slots.keys() - predicted):
            start = perf_counter()
            with self._read(layer, span) as buf:
                stats.exposed_io_stall_ms += 1000 * (perf_counter() - start)
                self._record(span)
                self._install(layer, buf, span, slots)
        for req in requests:
            start = perf_counter()
            with req.result.result() as buf:
                if req.completed > start:
                    stats.exposed_io_stall_ms += 1000 * (perf_counter() - start)
                self._record(req.ids)
                if req.issued <= arrival:
                    stats.prefetch_hits += len(wanted.intersection(req.ids))
                if req.completed <= arrival:
                    stats.prefetch_ready_hits += len(wanted.intersection(req.ids))
                self._install(layer, buf, req.ids, slots)
        self.pending.pop(layer, None)
        for expert in evict:
            del cache[expert]
        cache.update(slots)
        for expert in ids:
            cache.move_to_end(expert)
        return self.slots[layer], [cache[expert] for expert in ids]

    @torch.inference_mode()
    def step(self, token: Tensor, cache: KVCache):
        return self.model(token.reshape(1, 1), cache=cache, store=self).logits

    @torch.inference_mode()
    def benchmark(self, input_ids: Tensor) -> dict:
        """Time cold-start, teacher-forced autoregressive decode with a KV cache."""
        tokens = input_ids.flatten().to(self.device, dtype=torch.long)
        if not 1 <= tokens.numel() <= self.cfg.max_seq_len or self.pending:
            raise ValueError("Use one context and complete all pending reads first")
        for cache in self.lru:
            cache.clear()
        self.counters = Counters()
        kv = self.model.new_cache()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        for token in tokens.unbind():
            self.step(token, kv)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = perf_counter() - start
        return decode_metrics(dict(**asdict(self.counters), backend=self.reader.backend,
                                   decode_tokens=len(tokens), wall_seconds=seconds))
