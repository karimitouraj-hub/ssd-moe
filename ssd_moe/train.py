"""Train matched arms, validate resident weights, then benchmark the direct store."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .data import PACKED_DIR, SMOKE_DIR, VAL_SPLITS, PackedSplit, prepare_data, shard_digests
from .losses import LossWeights, unified_loss
from .model import ARMS, ModelConfig, Transformer
from .nvme_engine import NVMeEngine, export_nvme_store
from .packer import RoutingStats
from .report import pool_decode, write_report


@dataclass(frozen=True)
class Schedule:
    batch_size: int
    seq_len: int
    warmup: int
    lr: float = 3e-4
    clip: float = 1.0
    window: int = 64
    random_phase: bool = False
    seed: int = 42
    aux_delay: int = 0
    aux_ramp: int = 0

    def aux_scale(self, step: int) -> float:
        if step < self.aux_delay:
            return 0.0
        if self.aux_ramp <= 0:
            return 1.0
        return min(1.0, (step - self.aux_delay + 1) / self.aux_ramp)

    def learning_rate(self, step, steps):
        warmup = min(self.warmup, steps)
        if step < warmup:
            return self.lr * (step + 1) / warmup
        progress = (step + 1 - warmup) / (steps - warmup)
        return self.lr * (0.55 + 0.45 * math.cos(math.pi * progress))


def _batches(count, batch, length):
    """Cover every next-token target once. Keep the last partial sequence."""
    start = 0
    while start < count - 1:
        remaining = count - start - 1
        b = max(1, min(batch, remaining // length))
        t = min(length, remaining)
        yield start, b, t
        start += b * t


def _checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _resume(path, log, signature, model, optim, stats):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["signature"] != signature:
        raise ValueError(f"The checkpoint configuration or data changed in {path}")
    model.load_state_dict(saved["model"])
    optim.load_state_dict(saved["optimizer"])
    stats.load_state_dict(saved["stats"])
    completed = saved["completed"]
    # A failure after a checkpoint can leave a partial line or duplicate steps.
    with log.open("r+b") as handle:
        for step in range(1, completed + 1):
            line = handle.readline()
            if not line.endswith(b"\n") or json.loads(line).get("step") != step:
                raise ValueError(f"The step log is incomplete in {log}")
        handle.truncate()
    return completed


def train_arm(cfg, schedule, data, output, device, *, smoke, resume=False, save_every=250,
              stop_requested=lambda: False, weights=None):
    """Return a trained model, empirical routing statistics and training metadata."""
    output.mkdir(parents=True, exist_ok=True)
    weights = weights or LossWeights.for_arm(cfg.arm)
    torch.manual_seed(schedule.seed)
    model = Transformer(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=schedule.lr, betas=(0.9, 0.95),
                              weight_decay=0.1, fused=device.type == "cuda")
    train = PackedSplit(data, "train")
    batches = list(_batches(len(train), schedule.batch_size, schedule.seq_len))
    random.Random(schedule.seed).shuffle(batches)
    if smoke:
        if len(batches) < 20:
            raise ValueError("The smoke split needs at least 20 batches")
        batches = batches[:20]
    stats = RoutingStats(cfg.n_layers, cfg.n_experts, device)
    ckpt, log = output / "checkpoint.pt", output / "steps.jsonl"
    signature = dict(schedule=asdict(schedule), model=asdict(cfg), weights=asdict(weights),
                     data=json.loads((data / "manifest.json").read_text(encoding="utf-8")))
    first = 0
    if resume and ckpt.exists():
        first = _resume(ckpt, log, signature, model, optim, stats)
    steps = len(batches)
    with log.open("a" if first else "w", encoding="utf-8") as handle:
        for step in range(first, steps):
            lr = schedule.learning_rate(step, steps)
            optim.param_groups[0]["lr"] = lr
            optim.zero_grad(set_to_none=True)
            x, targets, domains = (v.to(device) for v in train.batch(*batches[step]))
            # The phase depends only on the step. Resume does not change the windows.
            phase = (random.Random(schedule.seed + step).randrange(schedule.window)
                     if schedule.random_phase else 0)
            scale = schedule.aux_scale(step)
            step_weights = (
                weights if scale >= 1.0 else LossWeights(
                    beta=weights.beta,
                    alpha_sticky=weights.alpha_sticky * scale,
                    alpha_ws=weights.alpha_ws * scale,
                    gamma=weights.gamma * scale,
                    eta=weights.eta * scale,
                    lambda_surprise=weights.lambda_surprise,
                )
            )
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda",
                                dtype=torch.bfloat16):
                result = model(x)
                total, terms = unified_loss(
                    result.logits, targets, result.probs, result.indices, result.predictions,
                    step_weights, window=schedule.window, phase=phase,
                )
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), schedule.clip,
                                                  error_if_nonfinite=True)
            optim.step()
            stats.update(result.probs, result.indices, domains)
            values = torch.stack([*terms.values(), norm]).tolist()
            entry = dict(step=step + 1, tokens=stats.tokens, lr=lr, grad_norm=values[-1],
                         **dict(zip(terms, values[:-1])), **stats.metrics(detailed=False))
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
            handle.flush()
            del result, total, terms
            stop = stop_requested()
            if stop or (step + 1) % save_every == 0 or step + 1 == steps:
                _checkpoint(ckpt, dict(signature=signature, completed=step + 1,
                                       model=model.state_dict(), optimizer=optim.state_dict(),
                                       stats=stats.state_dict()))
            if stop:
                raise KeyboardInterrupt
    optim.zero_grad(set_to_none=True)
    return model, stats, dict(steps=steps, weights=asdict(weights), **stats.metrics())


@torch.inference_mode()
def validate(model, data, device, stop_requested=lambda: False):
    """Compute perplexity over every target in each held-out split."""
    model.eval()
    metrics = {}
    stats = RoutingStats(model.cfg.n_layers, model.cfg.n_experts, device)
    for name in VAL_SPLITS:
        split = PackedSplit(data, name)
        nll = torch.zeros((), device=device, dtype=torch.float64)
        for batch in _batches(len(split), 2, model.cfg.max_seq_len):
            if stop_requested():
                raise KeyboardInterrupt
            x, targets, domains = (v.to(device) for v in split.batch(*batch))
            result = model(x)
            nll += F.cross_entropy(result.logits.float().flatten(0, 1),
                                   targets.long().flatten(), reduction="sum")
            stats.update(result.probs, result.indices, domains)
            del result
        count = len(split) - 1
        loss = nll.item()
        metrics[name] = dict(nll_sum=loss, validation_tokens=count, ppl=math.exp(loss / count))
    return metrics, stats.metrics()


def _context_starts(split, size, contexts, mixed):
    """Select nonoverlapping contexts from equally spaced source intervals."""
    count = min(contexts, len(split) // size)
    for i in range(count):
        lo, hi = i * len(split) // count, (i + 1) * len(split) // count
        start = lo
        if mixed:
            changes = np.flatnonzero(split.domains[lo:hi] != split.domains[lo])
            if changes.size:
                start = min(hi - size, max(lo, lo + int(changes[0]) - size // 2))
        yield start


def benchmark_store(store, data, device, decode_tokens, contexts=1, stop_requested=lambda: False,
                    prefetch_min_prob: float = 0.0):
    """Reset the KV and expert caches before each held-out context."""
    output = {}
    with NVMeEngine(store, device, prefetch_min_prob=prefetch_min_prob) as engine:
        for name in VAL_SPLITS:
            split = PackedSplit(data, name)
            count = min(decode_tokens, len(split))
            starts = list(_context_starts(split, count, contexts, name == "val_mixed_switch"))
            samples = []
            for start in starts:
                if stop_requested():
                    raise KeyboardInterrupt
                inputs = torch.from_numpy(split.tokens[start:start + count])
                samples.append(engine.benchmark(inputs))
            output[name] = dict(start_tokens=starts, **pool_decode(samples))
    return output


def run_ablation(preset="micro_smoke", *, data_dir=None, run_dir="runs", device=None,
                 resume=False, seed=42, save_every=250, decode_tokens=None,
                 decode_contexts=None, random_phase=False, only_arm=None,
                 stop_requested=lambda: False):
    if preset not in ("micro_smoke", "full_ablation"):
        raise ValueError("Select micro_smoke or full_ablation")
    smoke = preset == "micro_smoke"
    start = perf_counter()
    device = torch.device(device or ("cpu" if smoke else "cuda"))
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA training requires BF16 support")
    data = Path(data_dir or (SMOKE_DIR if smoke else PACKED_DIR))
    root = Path(run_dir)
    if not (data / "manifest.json").exists():
        if smoke:
            prepare_data(out_dir=data, smoke=True)
        else:
            raise FileNotFoundError("Prepare the full data with scripts/prepare_data.py first")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest["smoke"] != smoke:
        raise ValueError("The selected data and preset do not match")
    if manifest.get("sha256") != shard_digests(data):
        raise ValueError("Packed data differ from the manifest. Prepare the data again.")
    if decode_tokens is None:
        decode_tokens = 6 if smoke else 512
    if decode_contexts is None:
        decode_contexts = 1 if smoke else 8
    if decode_contexts < 1:
        raise ValueError("Use at least one decode context per split")
    if not 2 <= decode_tokens <= 512 or save_every < 1:
        raise ValueError("Use 2 to 512 decode tokens and a positive checkpoint interval")
    schedule = Schedule(
        2 if smoke else 16, 16 if smoke else 512, 2 if smoke else 150,
        random_phase=True if not smoke else random_phase, seed=seed,
        aux_delay=0 if smoke else 750, aux_ramp=0 if smoke else 750,
    )
    results = {}
    selected_arms = ARMS
    if only_arm is not None:
        if only_arm not in ARMS:
            raise ValueError(f"Unknown arm {only_arm!r}")
        existing_path = root / "ablation_report.json"
        if not existing_path.exists():
            raise FileNotFoundError("An existing ablation_report.json is required for --only-arm")
        prev = json.loads(existing_path.read_text(encoding="utf-8"))
        for k in ARMS:
            if k != only_arm:
                arm_copy = dict(prev["arms"][k])
                arm_copy.pop("aggregate", None)
                arm_copy.pop("gate_passed", None)
                arm_copy.pop("all_splits_passed", None)
                results[k] = arm_copy
        selected_arms = (only_arm,)
    for arm in selected_arms:
        cfg = ModelConfig.micro(arm) if smoke else ModelConfig(arm)
        output = root / preset / arm
        model, stats, training = train_arm(
            cfg, schedule, data, output, device, smoke=smoke, resume=resume,
            save_every=save_every, stop_requested=stop_requested,
        )
        total_params = sum(p.numel() for p in model.parameters())
        model.eval().bfloat16()
        store = output / "store"
        export_nvme_store(model, store, stats.permutations() if cfg.prefetch else None)
        # CPU validation uses FP32 arithmetic on the same rounded BF16 weights.
        if device.type == "cpu":
            model.float()
        splits, validation = validate(model, data, device, stop_requested)
        del model, stats
        if stop_requested():
            raise KeyboardInterrupt
        physical = benchmark_store(store, data, device, decode_tokens, decode_contexts,
                                   stop_requested, prefetch_min_prob=0.0 if smoke else 0.085)
        for name, metrics in splits.items():
            metrics.update(physical[name])
        results[arm] = dict(config=asdict(cfg), training=training, validation=validation,
                            splits=splits, total_params=total_params, ffn_params=cfg.ffn_params,
                            active_ffn_macs=cfg.active_ffn_macs, fast_bytes=cfg.fast_bytes,
                            slots=cfg.top_k, expert_bytes=cfg.expert_bytes)
        if stop_requested():
            raise KeyboardInterrupt
    metadata = dict(schedule=asdict(schedule), data=manifest, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    validation_dtype="bfloat16" if device.type == "cuda" else "float32",
                    elapsed_seconds=perf_counter() - start, decode_tokens_per_context=decode_tokens,
                    decode_contexts_per_split=decode_contexts)
    return write_report(root, preset, results, metadata)
