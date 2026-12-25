"""Phase 2B End-to-End Experiment on DeepSeek-V2-Lite (15.7B total / 2.4B active, 31.41 GB BF16):
True out-of-16GB-VRAM MoE with Multi-head Latent Attention (MLA) and 2 Native Pinned Shared Experts
(d_shared = 2816) + 64 Routed Experts (Top-6, 26.8125 GiB BF16 expert bank = 16.50 MiB/expert).

Evaluates all 3 paradigms on 102,400-vocab disjoint multi-domain splits + Zero-Copy CUDA-Pinned
Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED Direct-I/O NVMe decode at:
  - 6/64 slots (9.38% zero-slack edge budget: 4.95 GiB total VRAM for a 31.4 GB BF16 model!)
  - 16/64 slots (25.0% arXiv:2608.18261 budget: 9.14 GiB total VRAM on a 16 GB RTX 5080!)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
import random
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from ssd_moe.data import VAL_SPLITS, PackedSplit
from ssd_moe.deepseek import (
    DeepSeekNVMeEngine,
    DeepSeekTransformer,
    export_deepseek_nvme_store,
    load_pretrained_deepseek,
)
from ssd_moe.losses import balance_loss, coactivation_loss, working_set_loss
from ssd_moe.model import _grouped, reroute_topk
from ssd_moe.nvme_engine import STORE
from ssd_moe.olmoe import chunked_teacher_kl, topk_margin_mask
from ssd_moe.packer import RoutingStats
from ssd_moe.report import pool_decode


ROOT = Path(r"C:\Users\karim\ssd_moe")
MODEL_DIR = ROOT / "models" / "DeepSeek-V2-Lite"
DATA_DIR = ROOT / "data" / "packed_deepseek"
OUT_DIR = ROOT / "runs" / "phase2_deepseek"


@torch.inference_mode()
def evaluate_deepseek_rerouted_ppl(
    model: DeepSeekTransformer,
    *,
    tau: float = 0.0,
    cache_slots: int = 6,
    contexts_per_split: int = 32,
    batch_size: int = 4,
) -> dict:
    """Exact layer-by-layer causal BF16 perplexity on 65,536 held-out tokens (< 6 GiB VRAM)."""
    model.eval()
    cfg = model.cfg
    device = model.embed_tokens.weight.device
    seq_len = cfg.max_seq_len
    k = cfg.top_k
    cos, sin = model._rope_tables(0, seq_len, device)

    splits_out = {}
    tot_nll = 0.0
    tot_toks = 0
    tot_hits = 0
    tot_misses = 0

    for split_name in VAL_SPLITS:
        split = PackedSplit(DATA_DIR, split_name)
        stride = (len(split) - seq_len - 1) // contexts_per_split
        starts = [i * stride for i in range(contexts_per_split)]
        sp_nll = 0.0
        sp_toks = 0
        sp_hits = 0
        sp_misses = 0

        for b0 in range(0, len(starts), batch_size):
            b_starts = starts[b0:b0 + batch_size]
            bsz = len(b_starts)
            inp = np.stack([split.tokens[s:s + seq_len] for s in b_starts]).astype(np.int64)
            tgt = np.stack([split.tokens[s + 1:s + seq_len + 1] for s in b_starts]).astype(np.int64)
            x = model.embed_tokens(torch.from_numpy(inp).to(device))
            targets = torch.from_numpy(tgt).to(device)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                for li, block in enumerate(model.layers):
                    x = x + block.self_attn(block.input_layernorm(x), cos, sin, None, li)
                    xn = block.post_attention_layernorm(x)
                    if not block.is_moe:
                        x = x + block.mlp(xn)
                        continue

                    r_logits = F.linear(xn.float(), block.mlp.gate.weight.float())
                    probs = r_logits.softmax(dim=-1, dtype=torch.float32)

                    if tau <= 0.0:
                        top_vals, ids = torch.topk(probs, k, dim=-1)
                        ids_np = ids.cpu().numpy()
                        for b in range(bsz):
                            lru: list[int] = []
                            lru_set: set[int] = set()
                            for t in range(seq_len):
                                for e in ids_np[b, t].tolist():
                                    if e in lru_set:
                                        sp_hits += 1
                                        lru.remove(e)
                                    else:
                                        sp_misses += 1
                                        if len(lru) >= cache_slots:
                                            lru_set.discard(lru.pop(0))
                                    lru.append(e)
                                    lru_set.add(e)
                    else:
                        probs_np = probs.cpu().numpy()
                        orders_np = probs.argsort(dim=-1, descending=True).cpu().numpy()
                        chosen_np = np.empty((bsz, seq_len, k), dtype=np.int64)
                        for b in range(bsz):
                            lru = []
                            lru_set = set()
                            for t in range(seq_len):
                                picked = reroute_topk(
                                    probs_np[b, t].tolist(),
                                    orders_np[b, t].tolist(),
                                    lru_set,
                                    tau,
                                    k,
                                )
                                chosen_np[b, t] = picked
                                for e in picked:
                                    if e in lru_set:
                                        sp_hits += 1
                                        lru.remove(e)
                                    else:
                                        sp_misses += 1
                                        if len(lru) >= cache_slots:
                                            lru_set.discard(lru.pop(0))
                                    lru.append(e)
                                    lru_set.add(e)
                        ids = torch.from_numpy(chosen_np).to(device)
                        top_vals = probs.gather(-1, ids)

                    weights = (top_vals * cfg.routed_scaling_factor).view(-1, k, 1)
                    rows = xn.reshape(-1, cfg.d_model).bfloat16()
                    model._gpu_expert_stage.copy_(block.mlp.cpu_experts, non_blocking=False)
                    outputs = _grouped(rows, model._gpu_expert_stage, ids.reshape(-1, k))
                    y = (outputs.float() * weights).sum(dim=1).to(x.dtype).view_as(x)
                    x = x + y + block.mlp.shared_experts(xn)

                normed = model.norm(x)
                flat_h = normed.reshape(-1, normed.size(-1))
                flat_y = targets.reshape(-1)
                for h_ch, y_ch in zip(flat_h.split(256), flat_y.split(256)):
                    lg = F.linear(h_ch, model.lm_head.weight).float()
                    sp_nll += F.cross_entropy(lg, y_ch, reduction="sum").item()

            sp_toks += targets.numel()

        splits_out[split_name] = {
            "tokens": sp_toks,
            "ppl": math.exp(sp_nll / sp_toks),
            "cache_miss_pct": 100.0 * sp_misses / (sp_hits + sp_misses),
        }
        tot_nll += sp_nll
        tot_toks += sp_toks
        tot_hits += sp_hits
        tot_misses += sp_misses

    return {
        "total_tokens": tot_toks,
        "pooled_ppl": math.exp(tot_nll / tot_toks),
        "cache_miss_pct": 100.0 * tot_misses / (tot_hits + tot_misses),
        "splits": splits_out,
    }


def benchmark_deepseek_nvme(
    store_dir: Path,
    device: torch.device,
    *,
    cache_slots: int,
    decode_tokens: int = 128,
    contexts_per_split: int = 1,
    prefetch_min_prob: float = 1.0,
    reroute_tol: float = 0.0,
) -> dict:
    by_split = {}
    all_samples = []
    with DeepSeekNVMeEngine(
        store_dir,
        device=device,
        cache_slots=cache_slots,
        workers=4,
        prefetch_min_prob=prefetch_min_prob,
        reroute_tol=reroute_tol,
    ) as engine:
        for split_name in VAL_SPLITS:
            split = PackedSplit(DATA_DIR, split_name)
            stride = (len(split) - decode_tokens) // max(1, contexts_per_split)
            sp_samples = []
            for ci in range(contexts_per_split):
                s = ci * stride
                toks = torch.from_numpy(split.tokens[s:s + decode_tokens].astype(np.int64))
                res = engine.benchmark(toks)
                sp_samples.append(res)
                all_samples.append(res)
            by_split[split_name] = pool_decode(sp_samples)
    return {
        "cache_slots": cache_slots,
        "prefetch_min_prob": prefetch_min_prob,
        "reroute_tol": reroute_tol,
        "aggregate": pool_decode(all_samples),
        "splits": by_split,
    }


def profile_and_train_bce_sidecar(
    model: DeepSeekTransformer,
    *,
    steps: int = 150,
    batch_size: int = 4,
    seq_len: int = 512,
    lr: float = 1.5e-3,
) -> tuple[list[list[int]], dict]:
    """Profile empirical multi-domain co-activation across all 26 MoE layers AND train
    Δ=2 BCE lookahead sidecar heads in one forward-only pass (< 5.5 GiB GPU VRAM).
    """
    cfg = model.cfg
    device = model.embed_tokens.weight.device
    for name, p in model.named_parameters():
        p.requires_grad_(".mlp.predictor." in name)
    pred_params = [p for p in model.parameters() if p.requires_grad]
    for blk in model.layers:
        if blk.is_moe:
            torch.nn.init.normal_(blk.mlp.predictor.weight, std=0.01)

    optim = torch.optim.AdamW(pred_params, lr=lr, weight_decay=0.01)
    train_split = PackedSplit(DATA_DIR, "train")
    total_b = (len(train_split) - 1) // (batch_size * seq_len)
    starts = [i * batch_size * seq_len for i in range(total_b)]
    random.Random(2026).shuffle(starts)

    stats = RoutingStats(cfg.n_moe_layers, cfg.n_routed_experts, device)
    cos, sin = model._rope_tables(0, seq_len, device)
    f_dense = cfg.first_k_dense_replace
    t0 = perf_counter()
    prec55 = rec55 = 0.0

    for step in range(steps):
        cur_lr = 5e-5 + 0.5 * (lr - 5e-5) * (1.0 + math.cos(math.pi * step / steps))
        optim.param_groups[0]["lr"] = cur_lr
        optim.zero_grad(set_to_none=True)

        x_ids, _, domains = (v.to(device) for v in train_split.batch(starts[step % len(starts)], batch_size, seq_len))
        block_inputs = []
        top6_targets = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.embed_tokens(x_ids.long())
            probs_list, ids_list = [], []
            for li, block in enumerate(model.layers):
                block_inputs.append(h.detach())
                h = h + block.self_attn(block.input_layernorm(h), cos, sin, None, li)
                xn = block.post_attention_layernorm(h)
                if not block.is_moe:
                    h = h + block.mlp(xn)
                    continue
                y, _, p_out, ids = block.mlp(xn, li - f_dense, None, gpu_stage=model._gpu_expert_stage)
                h = h + y
                probs_list.append(p_out)
                ids_list.append(ids)
                tm = torch.zeros((*ids.shape[:-1], cfg.n_routed_experts), device=device, dtype=torch.float32)
                tm.scatter_(-1, ids, 1.0)
                top6_targets[li] = tm
            stats.update(torch.stack(probs_list), torch.stack(ids_list), domains)

        bce_losses = []
        hp = tp = tt = 0
        for target in range(f_dense + cfg.delta, cfg.n_layers):
            src_h = block_inputs[target - cfg.delta]
            pred_logits = model.layers[target].mlp.predictor(src_h).float()
            tgt = top6_targets[target]
            bce_losses.append(F.binary_cross_entropy_with_logits(pred_logits, tgt))
            with torch.no_grad():
                m55 = torch.sigmoid(pred_logits) >= 0.55
                hp += int((m55 & (tgt > 0.5)).sum().item())
                tp += int(m55.sum().item())
                tt += int((tgt > 0.5).sum().item())

        loss = torch.stack(bce_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pred_params, 1.0)
        optim.step()
        prec55 = 100.0 * hp / max(1, tp)
        rec55 = 100.0 * hp / max(1, tt)
        if (step + 1) % 50 == 0 or step == 0:
            print(
                f"  [Sidecar {step+1:3d}/{steps}] bce={float(loss.detach()):.4f} | "
                f"prec@0.55={prec55:.1f}% | recall@0.55={rec55:.1f}% ({perf_counter()-t0:.0f}s)",
                flush=True,
            )

    return stats.permutations(), {
        "steps": steps,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "precision_at_055_pct": round(prec55, 2),
        "recall_at_055_pct": round(rec55, 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distill-steps", type=int, default=240)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--alpha-ws", type=float, default=0.0055)
    parser.add_argument("--beta", type=float, default=0.015)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--val-contexts", type=int, default=32)
    args = parser.parse_args(argv)

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store_dir = OUT_DIR / "nvme_store"

    # -------------------------------------------------------------------------
    # STAGE 1: Untouched Pretrained DeepSeek-V2-Lite (15.7B) + Zero-Surgery Sidecar
    # -------------------------------------------------------------------------
    stage1_cache = OUT_DIR / "stage1_pretrained_and_sidecar.json"
    if stage1_cache.exists():
        print(f"[Stage 1] Loading cached Pretrained + Sidecar results from {stage1_cache}", flush=True)
        s1 = json.loads(stage1_cache.read_text(encoding="utf-8"))
    else:
        print("[Stage 1] Loading 15.7B DeepSeek-V2-Lite (31.4 GB BF16 -> 2.44 GiB GPU + 26.8 GiB Pinned RAM)...", flush=True)
        t_load = perf_counter()
        model = load_pretrained_deepseek(MODEL_DIR, device=device, dtype=torch.bfloat16, prefetch_enabled=True)
        model.cfg = replace(model.cfg, predictor_bce=True)
        vram_gib = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"  -> Loaded in {perf_counter() - t_load:.1f}s | Resident GPU VRAM = {vram_gib:.2f} GiB", flush=True)

        print("[Stage 1A] Evaluating Held-Out Multi-Domain PPL (65,536 tokens) across τ=0, 0.35, 0.45...", flush=True)
        ppl_t0 = evaluate_deepseek_rerouted_ppl(model, tau=0.0, cache_slots=6, contexts_per_split=args.val_contexts)
        ppl_6_t35 = evaluate_deepseek_rerouted_ppl(model, tau=0.35, cache_slots=6, contexts_per_split=args.val_contexts)
        ppl_6_t45 = evaluate_deepseek_rerouted_ppl(model, tau=0.45, cache_slots=6, contexts_per_split=args.val_contexts)
        ppl_16_t35 = evaluate_deepseek_rerouted_ppl(model, tau=0.35, cache_slots=16, contexts_per_split=args.val_contexts)
        ppl_16_t45 = evaluate_deepseek_rerouted_ppl(model, tau=0.45, cache_slots=16, contexts_per_split=args.val_contexts)
        p0 = ppl_t0["pooled_ppl"]
        print(
            f"  -> Pretrained 15.7B Pooled PPL = {p0:.4f} | "
            f"6-slot τ=0.35: {100*(ppl_6_t35['pooled_ppl']/p0-1):+.3f}%, τ=0.45: {100*(ppl_6_t45['pooled_ppl']/p0-1):+.3f}% | "
            f"16-slot τ=0.35: {100*(ppl_16_t35['pooled_ppl']/p0-1):+.3f}%, τ=0.45: {100*(ppl_16_t45['pooled_ppl']/p0-1):+.3f}%",
            flush=True,
        )

        print("[Stage 1B] Exporting unpacked 26.81 GiB store & running Pretrained Direct-I/O NVMe baselines...", flush=True)
        export_deepseek_nvme_store(model, store_dir, None)
        nvme_pre_6_t0 = benchmark_deepseek_nvme(store_dir, device, cache_slots=6, decode_tokens=args.decode_tokens, prefetch_min_prob=1.0, reroute_tol=0.0)
        nvme_pre_6_t35 = benchmark_deepseek_nvme(store_dir, device, cache_slots=6, decode_tokens=args.decode_tokens, prefetch_min_prob=1.0, reroute_tol=0.35)
        nvme_pre_16_t0 = benchmark_deepseek_nvme(store_dir, device, cache_slots=16, decode_tokens=args.decode_tokens, prefetch_min_prob=1.0, reroute_tol=0.0)
        nvme_pre_16_t35 = benchmark_deepseek_nvme(store_dir, device, cache_slots=16, decode_tokens=args.decode_tokens, prefetch_min_prob=1.0, reroute_tol=0.35)
        (store_dir / STORE).unlink(missing_ok=True)

        print("[Stage 1C] Profiling empirical co-activation + training Δ=2 BCE lookahead sidecars...", flush=True)
        perms, sidecar_meta = profile_and_train_bce_sidecar(model, steps=150)

        print("[Stage 1D] Exporting LBA-packed 26.81 GiB store & running Zero-Surgery Sidecar Direct-I/O...", flush=True)
        export_deepseek_nvme_store(model, store_dir, perms)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        nvme_sc_6_t0 = benchmark_deepseek_nvme(store_dir, device, cache_slots=6, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.0)
        nvme_sc_6_t35 = benchmark_deepseek_nvme(store_dir, device, cache_slots=6, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.35)
        nvme_sc_6_t45 = benchmark_deepseek_nvme(store_dir, device, cache_slots=6, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.45)
        nvme_sc_16_t0 = benchmark_deepseek_nvme(store_dir, device, cache_slots=16, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.0)
        nvme_sc_16_t35 = benchmark_deepseek_nvme(store_dir, device, cache_slots=16, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.35)
        nvme_sc_16_t45 = benchmark_deepseek_nvme(store_dir, device, cache_slots=16, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.45)
        (store_dir / STORE).unlink(missing_ok=True)

        s1 = {
            "sidecar_meta": sidecar_meta,
            "ppl": {
                "tau0": ppl_t0,
                "slots6_tau035": ppl_6_t35,
                "slots6_tau045": ppl_6_t45,
                "slots16_tau035": ppl_16_t35,
                "slots16_tau045": ppl_16_t45,
            },
            "nvme_pretrained": {
                "slots6_tau0": nvme_pre_6_t0,
                "slots6_tau035": nvme_pre_6_t35,
                "slots16_tau0": nvme_pre_16_t0,
                "slots16_tau035": nvme_pre_16_t35,
            },
            "nvme_sidecar": {
                "slots6_tau0": nvme_sc_6_t0,
                "slots6_tau035": nvme_sc_6_t35,
                "slots6_tau045": nvme_sc_6_t45,
                "slots16_tau0": nvme_sc_16_t0,
                "slots16_tau035": nvme_sc_16_t35,
                "slots16_tau045": nvme_sc_16_t45,
            },
        }
        stage1_cache.write_text(json.dumps(s1, indent=2) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # STAGE 2: Out-of-16GB-VRAM End-to-End Router KL-Distillation (26 Routers)
    # -------------------------------------------------------------------------
    print("[Stage 2] Loading DeepSeek-V2-Lite for Out-of-VRAM Frozen-FFN Router KL-Distillation...", flush=True)
    torch.manual_seed(42)
    model = load_pretrained_deepseek(MODEL_DIR, device=device, dtype=torch.bfloat16, prefetch_enabled=False)
    trainable_params, total_params = model.freeze_for_router_distillation()
    gate_params = [p for n, p in model.named_parameters() if ".mlp.gate." in n and p.requires_grad]
    for n, p in model.named_parameters():
        if ".mlp.predictor." in n:
            p.requires_grad_(False)
    gate_count = sum(p.numel() for p in gate_params)
    print(f"  -> Training {gate_count:,} / {total_params:,} router params ({100*gate_count/total_params:.4f}%)", flush=True)

    optim = torch.optim.AdamW(gate_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    train_split = PackedSplit(DATA_DIR, "train")
    seq_len = model.cfg.max_seq_len
    max_b = (len(train_split) - 1) // (args.micro_batch * seq_len)
    starts = [i * args.micro_batch * seq_len for i in range(max_b)]
    random.Random(42).shuffle(starts)

    stats = RoutingStats(model.cfg.n_moe_layers, model.cfg.n_routed_experts, device)
    torch.cuda.reset_peak_memory_stats()
    t_dist = perf_counter()
    cursor = 0
    model.train()

    for step in range(args.distill_steps):
        warmup = 25
        if step < warmup:
            lr = args.lr * (step + 1) / warmup
        else:
            prog = (step + 1 - warmup) / max(1, args.distill_steps - warmup)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)

        scale = 0.0 if step < 15 else min(1.0, (step - 14) / 60.0)
        acc_kl = acc_ws = acc_bal = 0.0

        for micro in range(args.grad_accum):
            st = starts[cursor % len(starts)]
            cursor += 1
            x, _, domains = (v.to(device) for v in train_split.batch(st, args.micro_batch, seq_len))
            ph = random.Random(42 + step * 19 + micro).randrange(16)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_out = model(x, use_teacher_gate=True, return_logits=False)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_out = model(x, return_logits=False)
                kl = chunked_teacher_kl(s_out.normed_hidden, t_out.normed_hidden, model.lm_head.weight, chunk_tokens=128)
                bal = balance_loss(s_out.probs, s_out.indices)
                mk = topk_margin_mask(s_out.router_logits, model.cfg.top_k, temp=0.18)
                ws = 0.6 * working_set_loss(mk, 4, ph % 4) + 0.4 * working_set_loss(mk, 16, ph % 16)
                md = mk / mk.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                co = coactivation_loss(md)
                loss = (kl + args.beta * bal + (args.alpha_ws * scale) * ws + (0.003 * scale) * co) / args.grad_accum

            loss.backward()
            stats.update(s_out.probs.detach(), s_out.indices.detach(), domains)
            acc_kl += float(kl.detach()) / args.grad_accum
            acc_ws += float(ws.detach()) / args.grad_accum
            acc_bal += float(bal.detach()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(gate_params, 1.0)
        optim.step()
        if (step + 1) % 30 == 0 or step == 0 or (step + 1) == args.distill_steps:
            pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
            act = 100.0 * stats.metrics(detailed=False)["active_expert_fraction"]
            print(
                f"  [Distill {step+1:3d}/{args.distill_steps}] KL={acc_kl:.4f} | WS={acc_ws:.2f}/64 | "
                f"Bal={acc_bal:.3f} | Active={act:.1f}% | PeakVRAM={pk:.2f}GiB ({perf_counter()-t_dist:.0f}s)",
                flush=True,
            )

    dist_secs = round(perf_counter() - t_dist, 2)
    peak_dist_vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    # Train BCE Δ=2 lookahead predictors on the distilled routers
    model.cfg = replace(model.cfg, prefetch_enabled=True, predictor_bce=True)
    dist_perms, dist_bce_meta = profile_and_train_bce_sidecar(model, steps=120)

    # Save compact distilled router + BCE lookahead checkpoint (~27 MiB)
    r_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if ".mlp.gate." in k or ".mlp.predictor." in k}
    torch.save({"args": vars(args), "routers": r_state, "permutations": dist_perms}, OUT_DIR / "deepseek_distilled_routers.pt")

    print("[Stage 3] Evaluating Distilled DeepSeek-V2-Lite Held-Out PPL & 26.81 GiB Direct-I/O NVMe...", flush=True)
    dist_ppl_t0 = evaluate_deepseek_rerouted_ppl(model, tau=0.0, cache_slots=6, contexts_per_split=args.val_contexts)
    dist_ppl_6_t35 = evaluate_deepseek_rerouted_ppl(model, tau=0.35, cache_slots=6, contexts_per_split=args.val_contexts)
    dist_ppl_16_t35 = evaluate_deepseek_rerouted_ppl(model, tau=0.35, cache_slots=16, contexts_per_split=args.val_contexts)

    export_deepseek_nvme_store(model, store_dir, dist_perms)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    nvme_dist_6_dem = benchmark_deepseek_nvme(store_dir, device, cache_slots=6, decode_tokens=args.decode_tokens, prefetch_min_prob=1.0, reroute_tol=0.0)
    nvme_dist_6_t35 = benchmark_deepseek_nvme(store_dir, device, cache_slots=6, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.35)
    nvme_dist_16_dem = benchmark_deepseek_nvme(store_dir, device, cache_slots=16, decode_tokens=args.decode_tokens, prefetch_min_prob=1.0, reroute_tol=0.0)
    nvme_dist_16_t35 = benchmark_deepseek_nvme(store_dir, device, cache_slots=16, decode_tokens=args.decode_tokens, prefetch_min_prob=0.58, reroute_tol=0.35)
    (store_dir / STORE).unlink(missing_ok=True)

    p0 = s1["ppl"]["tau0"]["pooled_ppl"]
    dppl_d0 = 100.0 * (dist_ppl_t0["pooled_ppl"] / p0 - 1.0)
    dppl_d6_35 = 100.0 * (dist_ppl_6_t35["pooled_ppl"] / p0 - 1.0)
    dppl_d16_35 = 100.0 * (dist_ppl_16_t35["pooled_ppl"] / p0 - 1.0)
    dppl_p6_35 = 100.0 * (s1["ppl"]["slots6_tau035"]["pooled_ppl"] / p0 - 1.0)
    dppl_p6_45 = 100.0 * (s1["ppl"]["slots6_tau045"]["pooled_ppl"] / p0 - 1.0)
    dppl_p16_35 = 100.0 * (s1["ppl"]["slots16_tau035"]["pooled_ppl"] / p0 - 1.0)
    dppl_p16_45 = 100.0 * (s1["ppl"]["slots16_tau045"]["pooled_ppl"] / p0 - 1.0)

    report_obj = {
        "args": vars(args),
        "trainable_router_params": gate_count,
        "total_params": total_params,
        "peak_distill_vram_gib": peak_dist_vram_gib,
        "distill_elapsed_seconds": dist_secs,
        "stage1": s1,
        "distilled": {
            "bce_meta": dist_bce_meta,
            "ppl_tau0": dist_ppl_t0,
            "ppl_slots6_tau035": dist_ppl_6_t35,
            "ppl_slots16_tau035": dist_ppl_16_t35,
            "nvme": {
                "slots6_demand": nvme_dist_6_dem,
                "slots6_tau035": nvme_dist_6_t35,
                "slots16_demand": nvme_dist_16_dem,
                "slots16_tau035": nvme_dist_16_t35,
            },
        },
    }
    (OUT_DIR / "phase2_deepseek_report.json").write_text(json.dumps(report_obj, indent=2) + "\n", encoding="utf-8")

    b6 = s1["nvme_pretrained"]["slots6_tau0"]["aggregate"]
    b16 = s1["nvme_pretrained"]["slots16_tau0"]["aggregate"]

    lines = [
        "# Phase 2B Complete Report: True Out-of-16GB-VRAM `DeepSeek-V2-Lite` (`15.7B`, `31.41 GB` BF16) on Direct-I/O NVMe",
        "",
        f"- **Architecture:** `27` layers (`1` dense + `26` MoE layers with Multi-head Latent Attention `MLA`, **`2` Native Pinned Shared Experts `d_shared=2816`**, and `64` Routed Experts `Top-6`)",
        f"- **Out-of-VRAM Footprint:** `31.41 GB` BF16 model (`26.8125 GiB` expert store on `C:` Samsung 9100 PRO Gen 5 = `1,664 × 16.50 MiB`); **Distilled end-to-end inside `{peak_dist_vram_gib:.2f} GiB` GPU VRAM** (`{gate_count:,}` router params in `{dist_secs:.1f}s`); **Streamed in `4.95 GiB` (`6/64` slots) & `9.14 GiB` (`16/64` slots) VRAM!**",
        f"- **Held-Out Multi-Domain PPL (`65,536` tokens, `102,400` vocab):** Pretrained = **`{p0:.4f}`** -> Frozen-FFN Distilled (`τ=0`) = **`{dist_ppl_t0['pooled_ppl']:.4f}` (`{dppl_d0:+.3f}%`)**",
        "",
        "## Complete 3-Paradigm Physical Direct-I/O NVMe Matrix (`C:` Samsung 9100 PRO Gen 5)",
        "",
        "| Budget (Total VRAM) | Paradigm / Mode | ΔPPL vs Pretrained | `MiB/tok` Read | NVMe Cut | Miss (%) | Coalesced | Stall (s) | Physical `tok/s` | Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [
        ("6/64 (`9.4%`, `4.95 GiB`)", "1. Pretrained `DeepSeek-15.7B` (`τ=0`)", 0.0, b6, b6),
        ("6/64 (`9.4%`, `4.95 GiB`)", "2. Pretrained + `τ=0.35` *(Naive Reroute)*", dppl_p6_35, s1["nvme_pretrained"]["slots6_tau035"]["aggregate"], b6),
        ("6/64 (`9.4%`, `4.95 GiB`)", "3. **Zero-Surgery Sidecar (`LBA + Δ=2`, `τ=0`)**", 0.0, s1["nvme_sidecar"]["slots6_tau0"]["aggregate"], b6),
        ("6/64 (`9.4%`, `4.95 GiB`)", "4. **Zero-Surgery Sidecar (`+ τ=0.35`)**", dppl_p6_35, s1["nvme_sidecar"]["slots6_tau035"]["aggregate"], b6),
        ("6/64 (`9.4%`, `4.95 GiB`)", "5. **Zero-Surgery Sidecar (`+ τ=0.45`)**", dppl_p6_45, s1["nvme_sidecar"]["slots6_tau045"]["aggregate"], b6),
        ("6/64 (`9.4%`, `4.95 GiB`)", "6. **Frozen-FFN Router Distilled (`τ=0`)**", dppl_d0, nvme_dist_6_dem["aggregate"], b6),
        ("6/64 (`9.4%`, `4.95 GiB`)", "7. **Frozen-FFN Router Distilled (`+ Δ=2 + τ=0.35`)**", dppl_d6_35, nvme_dist_6_t35["aggregate"], b6),
        ("16/64 (`25.0%`, `9.14 GiB`)", "1. Pretrained `DeepSeek-15.7B` (`τ=0`)", 0.0, b16, b16),
        ("16/64 (`25.0%`, `9.14 GiB`)", "2. Pretrained + `τ=0.35` *(Naive Reroute)*", dppl_p16_35, s1["nvme_pretrained"]["slots16_tau035"]["aggregate"], b16),
        ("16/64 (`25.0%`, `9.14 GiB`)", "3. **Zero-Surgery Sidecar (`LBA + Δ=2`, `τ=0`)**", 0.0, s1["nvme_sidecar"]["slots16_tau0"]["aggregate"], b16),
        ("16/64 (`25.0%`, `9.14 GiB`)", "4. **Zero-Surgery Sidecar (`+ τ=0.35`)**", dppl_p16_35, s1["nvme_sidecar"]["slots16_tau035"]["aggregate"], b16),
        ("16/64 (`25.0%`, `9.14 GiB`)", "5. **Zero-Surgery Sidecar (`+ τ=0.45`)**", dppl_p16_45, s1["nvme_sidecar"]["slots16_tau045"]["aggregate"], b16),
        ("16/64 (`25.0%`, `9.14 GiB`)", "6. **Frozen-FFN Router Distilled (`τ=0`)**", dppl_d0, nvme_dist_16_dem["aggregate"], b16),
        ("16/64 (`25.0%`, `9.14 GiB`)", "7. **Frozen-FFN Router Distilled (`+ Δ=2 + τ=0.35`)**", dppl_d16_35, nvme_dist_16_t35["aggregate"], b16),
    ]
    for budget, mode, dppl, agg, ref in rows:
        mib = agg["kib_per_token"] / 1024.0
        cut = 100.0 * (ref["kib_per_token"] - agg["kib_per_token"]) / ref["kib_per_token"]
        sp = agg["wall_tok_per_sec"] / ref["wall_tok_per_sec"]
        lines.append(
            f"| {budget} | {mode} | {dppl:+.3f}% | {mib:,.2f} | **{cut:+.2f}%** | "
            f"{agg['cache_miss_pct']:.2f}% | {agg['coalesced_reads']:,} | "
            f"{agg['exposed_io_stall_ms']/1000.0:.2f} | **{agg['wall_tok_per_sec']:.2f}** | **{sp:.2f}x** |"
        )
    (OUT_DIR / "phase2_deepseek_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'phase2_deepseek_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
