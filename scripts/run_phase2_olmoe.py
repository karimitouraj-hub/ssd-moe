"""Phase 2 End-to-End Experiment:
1. Evaluate untouched pretrained allenai/OLMoE-1B-7B-0924 (6.9B, 5T-token pretrained)
   on 409,600 held-out multi-domain tokens + cold Zero-Copy Pinned Win32 Direct-I/O NVMe decode
   at both 12.5% (8/64 zero-slack, 2.39 GiB VRAM) and 25.0% (16/64, 3.89 GiB VRAM) budgets.
2. Freeze 99.94% of OLMoE-1B-7B weights and distill ONLY the 16 routers + 16 Δ=2 lookahead
   predictors (4.19M params) using exact 50,304-vocab Self-Teacher KL + L_WS(W=64) + L_lookahead(Δ=2).
3. Export co-activation LBA-packed 12.0 GiB BF16 expert store and evaluate ΔPPL + physical
   NVMe KiB/tok, exposed flash stall, and wall-clock tok/s under identical Direct-I/O budgets.
"""

from __future__ import annotations

import argparse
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
from ssd_moe.losses import balance_loss, coactivation_loss, lookahead_loss, working_set_loss
from ssd_moe.nvme_engine import STORE
from ssd_moe.olmoe import (
    OLMoENVMeEngine,
    OLMoETransformer,
    chunked_teacher_kl,
    export_olmoe_nvme_store,
    load_pretrained_olmoe,
    topk_margin_mask,
)
from ssd_moe.packer import RoutingStats
from ssd_moe.report import pool_decode


ROOT = Path(r"C:\Users\karim\ssd_moe")
MODEL_DIR = ROOT / "models" / "OLMoE-1B-7B-0924"
DATA_DIR = ROOT / "data" / "packed"
OUT_DIR = ROOT / "runs" / "phase2_olmoe"


@torch.inference_mode()
def evaluate_olmoe_ppl(model: OLMoETransformer, contexts_per_split: int = 128,
                       batch_size: int = 4) -> dict:
    """Evaluate exact BF16 perplexity across all 4 disjoint multi-domain splits."""
    model.eval()
    device = next(model.parameters()).device
    seq_len = model.cfg.max_seq_len
    splits_out = {}
    tot_nll = 0.0
    tot_toks = 0

    for split_name in VAL_SPLITS:
        split = PackedSplit(DATA_DIR, split_name)
        stride = (len(split) - seq_len - 1) // contexts_per_split
        starts = [i * stride for i in range(contexts_per_split)]
        sp_nll = 0.0
        sp_toks = 0
        for b0 in range(0, len(starts), batch_size):
            b_starts = starts[b0:b0 + batch_size]
            inp = np.stack([split.tokens[s:s + seq_len] for s in b_starts]).astype(np.int64)
            tgt = np.stack([split.tokens[s + 1:s + seq_len + 1] for s in b_starts]).astype(np.int64)
            x = torch.from_numpy(inp).to(device)
            y = torch.from_numpy(tgt).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, return_logits=False)
                flat_h = out.normed_hidden.reshape(-1, out.normed_hidden.size(-1))
                flat_y = y.reshape(-1)
                for h_ch, y_ch in zip(flat_h.split(512), flat_y.split(512)):
                    lg = F.linear(h_ch, model.lm_head.weight).float()
                    sp_nll += F.cross_entropy(lg, y_ch, reduction="sum").item()
            sp_toks += y.numel()
        splits_out[split_name] = {
            "tokens": sp_toks,
            "nll_sum": sp_nll,
            "ppl": math.exp(sp_nll / sp_toks),
        }
        tot_nll += sp_nll
        tot_toks += sp_toks

    return {
        "total_tokens": tot_toks,
        "pooled_ppl": math.exp(tot_nll / tot_toks),
        "splits": splits_out,
    }


def benchmark_olmoe_nvme(
    store_dir: Path,
    device: torch.device,
    *,
    cache_slots: int,
    decode_tokens: int = 256,
    contexts_per_split: int = 1,
    prefetch_min_prob: float = 0.0,
    reroute_tol: float = 0.0,
) -> dict:
    """Run cold Direct-I/O NVMe decode across all 4 multi-domain splits."""
    by_split = {}
    all_samples = []
    with OLMoENVMeEngine(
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


def lr_schedule(step: int, total_steps: int, peak_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    prog = (step + 1 - warmup) / max(1, total_steps - warmup)
    return peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--aux-delay", type=int, default=40)
    parser.add_argument("--aux-ramp", type=int, default=160)
    parser.add_argument("--beta", type=float, default=0.015)
    parser.add_argument("--alpha-ws", type=float, default=0.0045)
    parser.add_argument("--gamma", type=float, default=0.04)
    parser.add_argument("--eta", type=float, default=0.005)
    parser.add_argument("--lambda-surprise", type=float, default=0.30)
    parser.add_argument("--prefetch-tau", type=float, default=0.035)
    parser.add_argument("--val-contexts", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--decode-contexts", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store_dir = OUT_DIR / "nvme_store"

    # -------------------------------------------------------------------------
    # STAGE 1: Pretrained Baseline Evaluation (PPL + Physical Direct-I/O NVMe)
    # -------------------------------------------------------------------------
    base_json = OUT_DIR / "pretrained_baseline.json"
    if base_json.exists():
        print(f"[Stage 1] Loading cached pretrained baseline from {base_json}", flush=True)
        baseline_data = json.loads(base_json.read_text(encoding="utf-8"))
    else:
        print("[Stage 1] Loading untouched allenai/OLMoE-1B-7B-0924 (prefetch_enabled=False)...", flush=True)
        t0 = perf_counter()
        base_model = load_pretrained_olmoe(MODEL_DIR, device=device, dtype=torch.bfloat16, prefetch_enabled=False)
        print(f"[Stage 1] Evaluating held-out PPL ({args.val_contexts * 4 * args.seq_len:,} tokens)...", flush=True)
        base_ppl = evaluate_olmoe_ppl(base_model, contexts_per_split=args.val_contexts)
        print(f"  -> Pretrained Pooled PPL = {base_ppl['pooled_ppl']:.4f}", flush=True)

        print(f"[Stage 1] Exporting 12.0 GiB BF16 expert store to {store_dir}...", flush=True)
        export_olmoe_nvme_store(base_model, store_dir)
        del base_model
        gc.collect()
        torch.cuda.empty_cache()

        print("[Stage 1] Running Zero-Copy Pinned Direct-I/O NVMe decode (8/64 = 12.5% slots)...", flush=True)
        nvme_8 = benchmark_olmoe_nvme(
            store_dir, device, cache_slots=8,
            decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        )
        print(
            f"  -> Pretrained [8/64 slots]: KiB/tok={nvme_8['aggregate']['kib_per_token']:,.1f} | "
            f"miss={nvme_8['aggregate']['cache_miss_pct']:.2f}% | "
            f"tok/s={nvme_8['aggregate']['wall_tok_per_sec']:.2f}",
            flush=True,
        )
        print("[Stage 1] Running Zero-Copy Pinned Direct-I/O NVMe decode (16/64 = 25.0% slots)...", flush=True)
        nvme_16 = benchmark_olmoe_nvme(
            store_dir, device, cache_slots=16,
            decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        )
        print(
            f"  -> Pretrained [16/64 slots]: KiB/tok={nvme_16['aggregate']['kib_per_token']:,.1f} | "
            f"miss={nvme_16['aggregate']['cache_miss_pct']:.2f}% | "
            f"tok/s={nvme_16['aggregate']['wall_tok_per_sec']:.2f}",
            flush=True,
        )
        # Reclaim 12.0 GiB before distillation; we re-export co-activation-packed store in Stage 3
        (store_dir / STORE).unlink(missing_ok=True)

        baseline_data = {
            "label": "olmoe_1b_7b_pretrained",
            "elapsed_seconds": round(perf_counter() - t0, 2),
            "validation": base_ppl,
            "nvme_slots_8": nvme_8,
            "nvme_slots_16": nvme_16,
        }
        base_json.write_text(json.dumps(baseline_data, indent=2) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # STAGE 2: Frozen-FFN Self-Teacher Router KL-Distillation (0.061% params)
    # -------------------------------------------------------------------------
    print("[Stage 2] Loading OLMoE-1B-7B for frozen-FFN router KL-distillation...", flush=True)
    torch.manual_seed(args.seed)
    model = load_pretrained_olmoe(MODEL_DIR, device=device, dtype=torch.bfloat16, prefetch_enabled=True)
    trainable_params, total_params = model.freeze_for_router_distillation()
    print(
        f"[Stage 2] Frozen 99.94% weights: training {trainable_params:,} / {total_params:,} params",
        flush=True,
    )

    router_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(router_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    train_split = PackedSplit(DATA_DIR, "train")
    max_batches = (len(train_split) - 1) // (args.micro_batch * args.seq_len)
    batch_starts = [i * args.micro_batch * args.seq_len for i in range(max_batches)]
    rng = random.Random(args.seed)
    rng.shuffle(batch_starts)

    stats = RoutingStats(model.cfg.n_layers, model.cfg.n_experts, device)
    log_path = OUT_DIR / "distill_steps.jsonl"
    router_ckpt = OUT_DIR / "distilled_routers.pt"

    t_train = perf_counter()
    model.train()
    cursor = 0
    with log_path.open("w", encoding="utf-8") as log_fh:
        for step in range(args.steps):
            lr = lr_schedule(step, args.steps, args.lr, args.warmup)
            optim.param_groups[0]["lr"] = lr
            optim.zero_grad(set_to_none=True)

            if step < args.aux_delay:
                scale = 0.0
            elif args.aux_ramp <= 0:
                scale = 1.0
            else:
                scale = min(1.0, (step - args.aux_delay + 1) / args.aux_ramp)

            acc_kl = acc_bal = acc_ws = acc_la = acc_co = acc_tot = 0.0
            for micro in range(args.grad_accum):
                start_idx = batch_starts[cursor % len(batch_starts)]
                cursor += 1
                x, _, domains = (v.to(device) for v in train_split.batch(start_idx, args.micro_batch, args.seq_len))
                phase = random.Random(args.seed + step * 17 + micro).randrange(64)

                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_out = model(x, use_teacher_gate=True, return_logits=False)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s_out = model(x, return_logits=False, grad_checkpoint=True)
                    kl = chunked_teacher_kl(s_out.normed_hidden, t_out.normed_hidden, model.lm_head.weight)
                    bal = balance_loss(s_out.probs, s_out.indices)
                    m_topk = topk_margin_mask(s_out.router_logits, model.cfg.top_k, temp=0.18)
                    ws = 0.6 * working_set_loss(m_topk, 4, phase % 4) + 0.4 * working_set_loss(m_topk, 16, phase % 16)
                    m_dist = m_topk / m_topk.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    la = lookahead_loss(m_dist, s_out.predictions, args.lambda_surprise)
                    co = coactivation_loss(m_dist) if args.eta > 0 else kl.new_zeros(())
                    loss = (
                        kl
                        + args.beta * bal
                        + (args.alpha_ws * scale) * ws
                        + (args.gamma * scale) * la
                        + (args.eta * scale) * co
                    ) / args.grad_accum

                loss.backward()
                stats.update(s_out.probs.detach(), s_out.indices.detach(), domains)
                acc_kl += float(kl.detach()) / args.grad_accum
                acc_bal += float(bal.detach()) / args.grad_accum
                acc_ws += float(ws.detach()) / args.grad_accum
                acc_la += float(la.detach()) / args.grad_accum
                acc_co += float(co.detach()) / args.grad_accum
                acc_tot += float(loss.detach())

            gnorm = float(torch.nn.utils.clip_grad_norm_(router_params, 1.0))
            optim.step()

            row = {
                "step": step + 1,
                "lr": lr,
                "scale": round(scale, 4),
                "kl": round(acc_kl, 5),
                "ws": round(acc_ws, 3),
                "lookahead": round(acc_la, 4),
                "balance": round(acc_bal, 4),
                "coact": round(acc_co, 4),
                "total": round(acc_tot, 5),
                "grad_norm": round(gnorm, 4),
                **stats.metrics(detailed=False),
            }
            log_fh.write(json.dumps(row) + "\n")
            if (step + 1) % 25 == 0 or step == 0 or (step + 1) == args.steps:
                log_fh.flush()
                elapsed = perf_counter() - t_train
                print(
                    f"  [Step {step+1:4d}/{args.steps}] KL={acc_kl:.4f} | WS={acc_ws:.2f}/64 | "
                    f"LA={acc_la:.3f} | Bal={acc_bal:.3f} | Active={100*row['active_expert_fraction']:.1f}% | "
                    f"{elapsed:.0f}s",
                    flush=True,
                )

    # Save compact router-only checkpoint (~16 MiB)
    router_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if ".mlp.gate." in k or ".mlp.predictor." in k
    }
    torch.save({"args": vars(args), "routers": router_state, "permutations": stats.permutations()}, router_ckpt)
    train_elapsed = round(perf_counter() - t_train, 2)

    # -------------------------------------------------------------------------
    # STAGE 3: Distilled Validation + Co-Activation Packed Direct-I/O Benchmark
    # -------------------------------------------------------------------------
    print("[Stage 3] Evaluating distilled OLMoE-1B-7B held-out PPL...", flush=True)
    dist_ppl = evaluate_olmoe_ppl(model, contexts_per_split=args.val_contexts)
    base_pooled = baseline_data["validation"]["pooled_ppl"]
    dppl_pct = 100.0 * (dist_ppl["pooled_ppl"] - base_pooled) / base_pooled
    print(f"  -> Distilled Pooled PPL = {dist_ppl['pooled_ppl']:.4f} ({dppl_pct:+.3f}% vs pretrained)", flush=True)

    perms = stats.permutations()
    print(f"[Stage 3] Exporting co-activation LBA-packed 12.0 GiB store to {store_dir}...", flush=True)
    export_olmoe_nvme_store(model, store_dir, perms)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[Stage 3] Running Direct-I/O NVMe decode on distilled store...", flush=True)
    dist_8_dem = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=8,
        decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        prefetch_min_prob=1.0, reroute_tol=0.0,
    )
    dist_8_pf = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=8,
        decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        prefetch_min_prob=args.prefetch_tau, reroute_tol=0.0,
    )
    dist_8_rr = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=8,
        decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        prefetch_min_prob=args.prefetch_tau, reroute_tol=0.35,
    )
    dist_16_dem = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=16,
        decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        prefetch_min_prob=1.0, reroute_tol=0.0,
    )
    dist_16_pf = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=16,
        decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        prefetch_min_prob=args.prefetch_tau, reroute_tol=0.0,
    )
    dist_16_rr = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=16,
        decode_tokens=args.decode_tokens, contexts_per_split=args.decode_contexts,
        prefetch_min_prob=args.prefetch_tau, reroute_tol=0.35,
    )

    summary = {
        "args": vars(args),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_elapsed_seconds": train_elapsed,
        "pretrained": baseline_data,
        "distilled": {
            "validation": dist_ppl,
            "delta_ppl_pct": dppl_pct,
            "training_routing": stats.metrics(detailed=False),
            "permutations": perms,
            "nvme_slots_8_demand": dist_8_dem,
            "nvme_slots_8_prefetch": dist_8_pf,
            "nvme_slots_8_reroute035": dist_8_rr,
            "nvme_slots_16_demand": dist_16_dem,
            "nvme_slots_16_prefetch": dist_16_pf,
            "nvme_slots_16_reroute035": dist_16_rr,
        },
    }
    (OUT_DIR / "phase2_olmoe_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    b8 = baseline_data["nvme_slots_8"]["aggregate"]
    b16 = baseline_data["nvme_slots_16"]["aggregate"]
    lines = [
        "# Phase 2 Report: Upcycling Pretrained `OLMoE-1B-7B` (`6.9B`, `5T` Tokens) for Direct-I/O NVMe Streaming",
        "",
        f"- **Model:** `allenai/OLMoE-1B-7B-0924` (`6,919,094,272` frozen params; **`{trainable_params:,}` (`{100*trainable_params/total_params:.3f}%`)** router + `Δ=2` lookahead params distilled in `{train_elapsed:.1f}s`)",
        f"- **Expert Bank on NVMe (`C:` Samsung 9100 PRO Gen 5):** `12.00 GiB` (`1,024` records × `12.00 MiB` BF16), streamed via Zero-Copy CUDA-Pinned `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`",
        f"- **Held-Out Multi-Domain Validation (`{dist_ppl['total_tokens']:,}` tokens):** Pretrained PPL = **`{base_pooled:.4f}`** -> SSD-Native Distilled PPL = **`{dist_ppl['pooled_ppl']:.4f}` (`{dppl_pct:+.3f}%`)**",
        "",
        "## Held-Out Perplexity by Domain Split",
        "",
        "| Split | Pretrained `OLMoE-1B-7B` PPL | SSD-Native Distilled PPL | ΔPPL (%) |",
        "|---|---:|---:|---:|",
        f"| **Pooled (`{dist_ppl['total_tokens']:,}` tok)** | **{base_pooled:.4f}** | **{dist_ppl['pooled_ppl']:.4f}** | **{dppl_pct:+.3f}%** |",
    ]
    for sp in VAL_SPLITS:
        bp = baseline_data["validation"]["splits"][sp]["ppl"]
        dp = dist_ppl["splits"][sp]["ppl"]
        lines.append(f"| `{sp}` | {bp:.4f} | {dp:.4f} | {100*(dp-bp)/bp:+.3f}% |")

    lines += [
        "",
        "## Physical Zero-Copy Pinned Direct-I/O NVMe Streaming (`C:` Samsung 9100 PRO Gen 5)",
        "",
        "| Configuration | Cache Budget | `MiB/tok` Read | NVMe Traffic Cut | Miss (%) | Hide (%) | Coalesced | Exposed Stall (s) | Physical `tok/s` | Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows_md = [
        ("Pretrained `OLMoE-1B-7B`", "8/64 (`12.5%`, `1.5 GiB`)", b8, b8),
        ("SSD-Native Distilled (Demand + LBA Pack)", "8/64 (`12.5%`, `1.5 GiB`)", dist_8_dem["aggregate"], b8),
        ("SSD-Native Distilled (`+ Δ=2` Prefetch)", "8/64 (`12.5%`, `1.5 GiB`)", dist_8_pf["aggregate"], b8),
        ("SSD-Native (`+ τ=0.35` Reroute)", "8/64 (`12.5%`, `1.5 GiB`)", dist_8_rr["aggregate"], b8),
        ("Pretrained `OLMoE-1B-7B`", "16/64 (`25.0%`, `3.0 GiB`)", b16, b16),
        ("SSD-Native Distilled (Demand + LBA Pack)", "16/64 (`25.0%`, `3.0 GiB`)", dist_16_dem["aggregate"], b16),
        ("SSD-Native Distilled (`+ Δ=2` Prefetch)", "16/64 (`25.0%`, `3.0 GiB`)", dist_16_pf["aggregate"], b16),
        ("SSD-Native (`+ τ=0.35` Reroute)", "16/64 (`25.0%`, `3.0 GiB`)", dist_16_rr["aggregate"], b16),
    ]
    for title, budget, agg, ref in rows_md:
        mib_tok = agg["kib_per_token"] / 1024.0
        cut = 100.0 * (ref["kib_per_token"] - agg["kib_per_token"]) / ref["kib_per_token"]
        sp_up = agg["wall_tok_per_sec"] / ref["wall_tok_per_sec"]
        lines.append(
            f"| {title} | {budget} | {mib_tok:,.2f} | **{cut:+.2f}%** | "
            f"{agg['cache_miss_pct']:.2f}% | {agg['prefetch_hide_pct']:.2f}% | "
            f"{agg['coalesced_reads']:,} | {agg['exposed_io_stall_ms']/1000.0:.2f} | "
            f"**{agg['wall_tok_per_sec']:.2f}** | **{sp_up:.2f}x** |"
        )
    (OUT_DIR / "phase2_olmoe_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'phase2_olmoe_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
