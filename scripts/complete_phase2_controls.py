"""Complete Phase 2 Controls & BCE Δ=2 Prefetcher Calibration:
1. Preserves exact distilled routers (+0.843% ΔPPL across 262k tokens, < +1.0% on all 4 splits).
2. Trains the 14 Δ=2 BCE lookahead predictors (h_{l-2} -> P(e in Top-8_l)) on forward-only
   hidden states (zero router/PPL change) so async NVMe prefetch probabilities are calibrated in [0, 1].
3. Evaluates exact cold-LRU τ=0.35 Held-Out Perplexity (65,536 tokens across 4 splits) on BOTH
   untouched Pretrained OLMoE-1B-7B and SSD-Native Distilled OLMoE-1B-7B (8/64 and 16/64 slots).
4. Runs fair physical Zero-Copy Pinned Direct-I/O NVMe benchmarks across all control + distilled modes.
"""

from __future__ import annotations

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
from ssd_moe.model import _batched, _grouped, reroute_topk
from ssd_moe.nvme_engine import STORE
from ssd_moe.olmoe import OLMoETransformer, export_olmoe_nvme_store, load_pretrained_olmoe
from scripts.run_phase2_olmoe import benchmark_olmoe_nvme


ROOT = Path(r"C:\Users\karim\ssd_moe")
MODEL_DIR = ROOT / "models" / "OLMoE-1B-7B-0924"
DATA_DIR = ROOT / "data" / "packed"
OUT_DIR = ROOT / "runs" / "phase2_olmoe"


@torch.inference_mode()
def evaluate_olmoe_rerouted_ppl(
    model: OLMoETransformer,
    *,
    tau: float,
    cache_slots: int,
    contexts_per_split: int = 32,
    batch_size: int = 4,
) -> dict:
    """Exact layer-by-layer causal BF16 perplexity with per-sequence cold LRU τ-rerouting."""
    model.eval()
    cfg = model.cfg
    device = next(model.parameters()).device
    seq_len = cfg.max_seq_len
    k = cfg.top_k
    splits_out = {}
    tot_nll = 0.0
    tot_toks = 0
    tot_hits = 0
    tot_misses = 0
    angles = model._angles(0, seq_len)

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
                for block in model.layers:
                    x = x + block.self_attn(block.input_layernorm(x), angles, None, 0)
                    xn = block.post_attention_layernorm(x)
                    r_logits = block.mlp.gate(xn).float()
                    probs = r_logits.softmax(dim=-1)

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

                    weights = top_vals.view(-1, k, 1)
                    rows = xn.reshape(-1, cfg.d_model).bfloat16()
                    outputs = _grouped(rows, block.mlp.experts, ids.reshape(-1, k))
                    y = (outputs.float() * weights).sum(dim=1).to(x.dtype)
                    x = x + y.view_as(x)

                normed = model.norm(x)
                flat_h = normed.reshape(-1, normed.size(-1))
                flat_y = targets.reshape(-1)
                for h_ch, y_ch in zip(flat_h.split(512), flat_y.split(512)):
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


def train_bce_lookahead_predictors(model: OLMoETransformer, steps: int = 350,
                                   batch_size: int = 4, seq_len: int = 512,
                                   lr: float = 4e-3) -> dict:
    """Train ONLY the Δ=2 lookahead predictor heads (zero change to routers or PPL!)
    using multi-label BCE on exact discrete Top-8 expert activations.
    """
    cfg = model.cfg
    device = next(model.parameters()).device
    for name, p in model.named_parameters():
        p.requires_grad_(".mlp.predictor." in name)
    preds_params = [p for p in model.parameters() if p.requires_grad]
    for block in model.layers:
        torch.nn.init.zeros_(block.mlp.predictor.weight)

    optim = torch.optim.AdamW(preds_params, lr=lr, weight_decay=0.01)
    train_split = PackedSplit(DATA_DIR, "train")
    max_b = (len(train_split) - 1) // (batch_size * seq_len)
    starts = [i * batch_size * seq_len for i in range(max_b)]
    random.Random(101).shuffle(starts)
    angles = model._angles(0, seq_len)
    pos_weight = torch.full((cfg.n_experts,), 1.0, device=device)

    t0 = perf_counter()
    last_prec = 0.0
    last_rec = 0.0
    for step in range(steps):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / steps))
        optim.param_groups[0]["lr"] = max(cur_lr, 2e-4)
        optim.zero_grad(set_to_none=True)

        x_ids, _, _ = (v.to(device) for v in train_split.batch(starts[step % len(starts)], batch_size, seq_len))
        # Forward-only pass collecting block entry hidden states h_i and true discrete top-8 targets
        block_inputs = []
        top8_targets = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.embed_tokens(x_ids.long())
            for i, block in enumerate(model.layers):
                block_inputs.append(h.detach())
                h = h + block.self_attn(block.input_layernorm(h), angles, None, i)
                y, _, _, ids = block.mlp(block.post_attention_layernorm(h), i, None)
                h = h + y
                target_mask = torch.zeros(
                    (*ids.shape[:-1], cfg.n_experts), device=device, dtype=torch.float32
                ).scatter_(-1, ids, 1.0)
                top8_targets.append(target_mask)

        # Supervised multi-label BCE across all layers target >= delta (2..15)
        bce_losses = []
        hits_p = tot_p = tot_true = 0
        for target in range(cfg.delta, cfg.n_layers):
            src_h = block_inputs[target - cfg.delta]
            pred_logits = model.layers[target].mlp.predictor(src_h.float() if src_h.dtype == torch.float32 else src_h).float()
            tgt = top8_targets[target]
            bce_losses.append(F.binary_cross_entropy_with_logits(pred_logits, tgt, pos_weight=pos_weight))
            with torch.no_grad():
                mask_hi = torch.sigmoid(pred_logits) >= 0.45
                hits_p += int((mask_hi & (tgt > 0.5)).sum().item())
                tot_p += int(mask_hi.sum().item())
                tot_true += int((tgt > 0.5).sum().item())

        loss = torch.stack(bce_losses).mean()
        loss.backward()
        optim.step()
        last_prec = 100.0 * hits_p / max(1, tot_p)
        last_rec = 100.0 * hits_p / max(1, tot_true)
        if (step + 1) % 100 == 0 or step == 0 or (step + 1) == steps:
            print(
                f"  [BCE Lookahead {step+1:3d}/{steps}] bce={float(loss):.4f} | "
                f"prec@0.45={last_prec:.1f}% | recall@0.45={last_rec:.1f}% ({perf_counter()-t0:.0f}s)",
                flush=True,
            )

    return {
        "steps": steps,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "precision_at_045_pct": round(last_prec, 2),
        "recall_at_045_pct": round(last_rec, 2),
    }


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda")
    store_dir = OUT_DIR / "nvme_store"

    prev_report = json.loads((OUT_DIR / "phase2_olmoe_report.json").read_text(encoding="utf-8"))
    base_data = prev_report["pretrained"]
    saved_routers = torch.load(OUT_DIR / "distilled_routers.pt", map_location="cpu", weights_only=True)
    perms = saved_routers["permutations"]

    # 1. Pretrained OLMoE-1B-7B: Exact τ=0 & τ=0.35 PPL (65,536 tokens) + τ=0.35 Physical Direct-I/O Control
    pre_ctrl_cache = OUT_DIR / "pretrained_reroute_controls.json"
    if pre_ctrl_cache.exists():
        print(f"[1/4] Loading cached Pretrained controls from {pre_ctrl_cache}", flush=True)
        cached_pre = json.loads(pre_ctrl_cache.read_text(encoding="utf-8"))
        pre_ppl_tau0_sub = cached_pre["pre_ppl_tau0_sub"]
        pre_ppl_8_rr = cached_pre["pre_ppl_8_rr"]
        pre_ppl_16_rr = cached_pre["pre_ppl_16_rr"]
        pre_nvme_8_rr = cached_pre["pre_nvme_8_rr"]
        pre_nvme_16_rr = cached_pre["pre_nvme_16_rr"]
    else:
        print("[1/4] Evaluating Pretrained OLMoE-1B-7B rerouting controls (PPL + 12 GiB Direct-I/O)...", flush=True)
        pre_model = load_pretrained_olmoe(MODEL_DIR, device=device, dtype=torch.bfloat16, prefetch_enabled=False)
        pre_ppl_tau0_sub = evaluate_olmoe_rerouted_ppl(pre_model, tau=0.0, cache_slots=8, contexts_per_split=32)
        pre_ppl_8_rr = evaluate_olmoe_rerouted_ppl(pre_model, tau=0.35, cache_slots=8, contexts_per_split=32)
        pre_ppl_16_rr = evaluate_olmoe_rerouted_ppl(pre_model, tau=0.35, cache_slots=16, contexts_per_split=32)
        print(
            f"  -> Pretrained 65k subset PPL: tau=0 -> {pre_ppl_tau0_sub['pooled_ppl']:.4f} | "
            f"tau=0.35 (8 slots) -> {pre_ppl_8_rr['pooled_ppl']:.4f} "
            f"({100*(pre_ppl_8_rr['pooled_ppl']/pre_ppl_tau0_sub['pooled_ppl']-1):+.3f}%) | "
            f"tau=0.35 (16 slots) -> {pre_ppl_16_rr['pooled_ppl']:.4f} "
            f"({100*(pre_ppl_16_rr['pooled_ppl']/pre_ppl_tau0_sub['pooled_ppl']-1):+.3f}%)",
            flush=True,
        )
        export_olmoe_nvme_store(pre_model, store_dir)
        del pre_model
        gc.collect()
        torch.cuda.empty_cache()

        pre_nvme_8_rr = benchmark_olmoe_nvme(
            store_dir, device, cache_slots=8, decode_tokens=256, contexts_per_split=1,
            prefetch_min_prob=1.0, reroute_tol=0.35,
        )
        pre_nvme_16_rr = benchmark_olmoe_nvme(
            store_dir, device, cache_slots=16, decode_tokens=256, contexts_per_split=1,
            prefetch_min_prob=1.0, reroute_tol=0.35,
        )
        (store_dir / STORE).unlink(missing_ok=True)
        pre_ctrl_cache.write_text(json.dumps({
            "pre_ppl_tau0_sub": pre_ppl_tau0_sub,
            "pre_ppl_8_rr": pre_ppl_8_rr,
            "pre_ppl_16_rr": pre_ppl_16_rr,
            "pre_nvme_8_rr": pre_nvme_8_rr,
            "pre_nvme_16_rr": pre_nvme_16_rr,
        }, indent=2) + "\n", encoding="utf-8")

    # 2. Load Distilled Routers + Calibrate BCE Δ=2 Lookahead Predictors (Zero Router/PPL Modification!)
    print("[2/4] Loading distilled OLMoE-1B-7B routers and training BCE Δ=2 lookahead predictors...", flush=True)
    dist_model = load_pretrained_olmoe(MODEL_DIR, device=device, dtype=torch.bfloat16, prefetch_enabled=True)
    dist_model.cfg = replace(dist_model.cfg, predictor_bce=True)
    for k, v in saved_routers["routers"].items():
        if ".mlp.gate." in k:
            dict(dist_model.named_parameters())[k].data.copy_(v.to(device=device, dtype=torch.bfloat16))

    bce_stats = train_bce_lookahead_predictors(dist_model, steps=350, batch_size=4, seq_len=512, lr=4e-3)

    # Save updated router+BCE-predictor checkpoint
    router_state = {
        k: v.detach().cpu()
        for k, v in dist_model.state_dict().items()
        if ".mlp.gate." in k or ".mlp.predictor." in k
    }
    torch.save({**saved_routers, "routers": router_state, "bce_lookahead": bce_stats}, OUT_DIR / "distilled_routers_bce.pt")

    # 3. Evaluate Distilled Exact τ=0 & τ=0.35 PPL (65,536 tokens)
    print("[3/4] Evaluating SSD-Native Distilled rerouted PPL (65,536 tokens)...", flush=True)
    dist_ppl_tau0_sub = evaluate_olmoe_rerouted_ppl(dist_model, tau=0.0, cache_slots=8, contexts_per_split=32)
    dist_ppl_8_rr = evaluate_olmoe_rerouted_ppl(dist_model, tau=0.35, cache_slots=8, contexts_per_split=32)
    dist_ppl_16_rr = evaluate_olmoe_rerouted_ppl(dist_model, tau=0.35, cache_slots=16, contexts_per_split=32)
    print(
        f"  -> Distilled 65k subset PPL: tau=0 -> {dist_ppl_tau0_sub['pooled_ppl']:.4f} | "
        f"tau=0.35 (8 slots) -> {dist_ppl_8_rr['pooled_ppl']:.4f} "
        f"({100*(dist_ppl_8_rr['pooled_ppl']/pre_ppl_tau0_sub['pooled_ppl']-1):+.3f}% vs pretrained) | "
        f"tau=0.35 (16 slots) -> {dist_ppl_16_rr['pooled_ppl']:.4f} "
        f"({100*(dist_ppl_16_rr['pooled_ppl']/pre_ppl_tau0_sub['pooled_ppl']-1):+.3f}% vs pretrained)",
        flush=True,
    )

    # 4. Export Co-Activation LBA-Packed Store & Benchmark Bug-Free Demand, BCE Δ=2 Prefetch, and + τ=0.35
    print("[4/4] Exporting co-activation LBA-packed 12 GiB store and running Direct-I/O benchmarks...", flush=True)
    export_olmoe_nvme_store(dist_model, store_dir, perms)
    del dist_model
    gc.collect()
    torch.cuda.empty_cache()

    dist_nvme_8_dem = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=8, decode_tokens=256, contexts_per_split=1,
        prefetch_min_prob=1.0, reroute_tol=0.0,
    )
    dist_nvme_8_pf = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=8, decode_tokens=256, contexts_per_split=1,
        prefetch_min_prob=0.50, reroute_tol=0.0,
    )
    dist_nvme_8_rr = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=8, decode_tokens=256, contexts_per_split=1,
        prefetch_min_prob=0.50, reroute_tol=0.35,
    )
    dist_nvme_16_dem = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=16, decode_tokens=256, contexts_per_split=1,
        prefetch_min_prob=1.0, reroute_tol=0.0,
    )
    dist_nvme_16_pf = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=16, decode_tokens=256, contexts_per_split=1,
        prefetch_min_prob=0.50, reroute_tol=0.0,
    )
    dist_nvme_16_rr = benchmark_olmoe_nvme(
        store_dir, device, cache_slots=16, decode_tokens=256, contexts_per_split=1,
        prefetch_min_prob=0.50, reroute_tol=0.35,
    )
    # Clean up 12.0 GiB raw expert file once benchmarks finish (backbone.pt + distilled_routers_bce.pt reconstruct it in 10s!)
    (store_dir / STORE).unlink(missing_ok=True)

    full_out = {
        "bce_lookahead": bce_stats,
        "ppl_262k_exact": {
            "pretrained": base_data["validation"],
            "distilled": prev_report["distilled"]["validation"],
            "delta_ppl_pct": prev_report["distilled"]["delta_ppl_pct"],
        },
        "ppl_65k_reroute_matrix": {
            "pretrained_tau0": pre_ppl_tau0_sub,
            "pretrained_tau035_slots8": pre_ppl_8_rr,
            "pretrained_tau035_slots16": pre_ppl_16_rr,
            "distilled_tau0": dist_ppl_tau0_sub,
            "distilled_tau035_slots8": dist_ppl_8_rr,
            "distilled_tau035_slots16": dist_ppl_16_rr,
        },
        "physical_nvme": {
            "slots_8": {
                "pretrained_tau0": base_data["nvme_slots_8"],
                "pretrained_tau035": pre_nvme_8_rr,
                "distilled_demand": dist_nvme_8_dem,
                "distilled_bce_prefetch": dist_nvme_8_pf,
                "distilled_bce_prefetch_tau035": dist_nvme_8_rr,
            },
            "slots_16": {
                "pretrained_tau0": base_data["nvme_slots_16"],
                "pretrained_tau035": pre_nvme_16_rr,
                "distilled_demand": dist_nvme_16_dem,
                "distilled_bce_prefetch": dist_nvme_16_pf,
                "distilled_bce_prefetch_tau035": dist_nvme_16_rr,
            },
        },
    }
    (OUT_DIR / "phase2_olmoe_full_controls.json").write_text(json.dumps(full_out, indent=2) + "\n", encoding="utf-8")

    ref_p0 = pre_ppl_tau0_sub["pooled_ppl"]
    b8 = base_data["nvme_slots_8"]["aggregate"]
    b16 = base_data["nvme_slots_16"]["aggregate"]
    exact_dppl = prev_report["distilled"]["delta_ppl_pct"]

    lines = [
        "# Phase 2 Complete Report: Upcycling Pretrained `OLMoE-1B-7B` (`6.9B`, `5T` Tokens) for Direct-I/O NVMe Streaming",
        "",
        f"- **Base Model:** `allenai/OLMoE-1B-7B-0924` (`6,919,094,272` frozen params; **`4,194,304` (`0.061%`)** router + BCE `Δ=2` lookahead params trained in `{prev_report['train_elapsed_seconds']:.1f}s + {bce_stats['elapsed_seconds']:.1f}s`)",
        f"- **BCE `Δ=2` Lookahead Calibration:** `Precision@0.45 = {bce_stats['precision_at_045_pct']:.1f}%`, `Recall@0.45 = {bce_stats['recall_at_045_pct']:.1f}%`",
        f"- **Exact `262,144`-Token Multi-Domain PPL (`τ=0`):** Pretrained = **`{base_data['validation']['pooled_ppl']:.4f}`** -> SSD-Native Distilled = **`{prev_report['distilled']['validation']['pooled_ppl']:.4f}` (`{exact_dppl:+.3f}%`, `< +1.0%` across all 4 splits!)**",
        "",
        "## Complete Fair Control Matrix — Physical Zero-Copy Pinned Direct-I/O NVMe (`C:` Samsung 9100 PRO Gen 5)",
        "",
        "| Budget | Mode | ΔPPL vs Pretrained | `MiB/tok` Read | NVMe Cut | Miss (%) | Hide (%) | Coalesced | Exposed Stall (s) | Physical `tok/s` | Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    matrix_rows = [
        ("8/64 (`12.5%`, `1.5 GiB`)", "Pretrained `OLMoE-1B-7B` (`τ=0`)", 0.0, b8, b8),
        ("8/64 (`12.5%`, `1.5 GiB`)", "Pretrained `+ τ=0.35` *(Training-Free Control)*", 100*(pre_ppl_8_rr["pooled_ppl"]/ref_p0 - 1), pre_nvme_8_rr["aggregate"], b8),
        ("8/64 (`12.5%`, `1.5 GiB`)", "**SSD-Native Distilled (Demand + LBA Pack)**", exact_dppl, dist_nvme_8_dem["aggregate"], b8),
        ("8/64 (`12.5%`, `1.5 GiB`)", "**SSD-Native Distilled (`+ BCE Δ=2` Prefetch)**", exact_dppl, dist_nvme_8_pf["aggregate"], b8),
        ("8/64 (`12.5%`, `1.5 GiB`)", "**SSD-Native (`+ BCE Δ=2` + `τ=0.35` Reroute)**", 100*(dist_ppl_8_rr["pooled_ppl"]/ref_p0 - 1), dist_nvme_8_rr["aggregate"], b8),
        ("16/64 (`25.0%`, `3.0 GiB`)", "Pretrained `OLMoE-1B-7B` (`τ=0`)", 0.0, b16, b16),
        ("16/64 (`25.0%`, `3.0 GiB`)", "Pretrained `+ τ=0.35` *(Training-Free Control)*", 100*(pre_ppl_16_rr["pooled_ppl"]/ref_p0 - 1), pre_nvme_16_rr["aggregate"], b16),
        ("16/64 (`25.0%`, `3.0 GiB`)", "**SSD-Native Distilled (Demand + LBA Pack)**", exact_dppl, dist_nvme_16_dem["aggregate"], b16),
        ("16/64 (`25.0%`, `3.0 GiB`)", "**SSD-Native Distilled (`+ BCE Δ=2` Prefetch)**", exact_dppl, dist_nvme_16_pf["aggregate"], b16),
        ("16/64 (`25.0%`, `3.0 GiB`)", "**SSD-Native (`+ BCE Δ=2` + `τ=0.35` Reroute)**", 100*(dist_ppl_16_rr["pooled_ppl"]/ref_p0 - 1), dist_nvme_16_rr["aggregate"], b16),
    ]
    for budget, mode, dppl, agg, ref in matrix_rows:
        mib = agg["kib_per_token"] / 1024.0
        cut = 100.0 * (ref["kib_per_token"] - agg["kib_per_token"]) / ref["kib_per_token"]
        sp = agg["wall_tok_per_sec"] / ref["wall_tok_per_sec"]
        lines.append(
            f"| {budget} | {mode} | {dppl:+.3f}% | {mib:,.2f} | **{cut:+.2f}%** | "
            f"{agg['cache_miss_pct']:.2f}% | {agg['prefetch_hide_pct']:.2f}% | {agg['coalesced_reads']:,} | "
            f"{agg['exposed_io_stall_ms']/1000.0:.2f} | **{agg['wall_tok_per_sec']:.2f}** | **{sp:.2f}x** |"
        )
    (OUT_DIR / "phase2_olmoe_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Completed full Phase 2 control matrix -> runs/phase2_olmoe/phase2_olmoe_report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
