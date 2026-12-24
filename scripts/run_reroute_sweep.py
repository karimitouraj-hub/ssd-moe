"""Phase 1 Bonus Experiment: Training-Free Cache-Conditional Rerouting (Skliar et al., 2025;
Suram, arXiv:2608.18261 §7.1) stacked on top of our trained checkpoints — evaluated BOTH on:
  1) 131,072 held-out multi-domain validation tokens (exact cold-LRU perplexity + miss curve)
  2) Real Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED physical NVMe decode (KiB/tok + tok/s)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from ssd_moe.data import VAL_SPLITS, PackedSplit
from ssd_moe.model import ModelConfig, Transformer, _batched, _grouped, reroute_topk
from ssd_moe.nvme_engine import NVMeEngine
from ssd_moe.report import pool_decode


ROOT = Path(r"C:\Users\karim\ssd_moe")
DATA_DIR = ROOT / "data" / "packed"
ABL_DIR = ROOT / "runs" / "full_ablation"
OUT_JSON = ROOT / "runs" / "reroute_sweep.json"
OUT_MD = ROOT / "runs" / "reroute_sweep.md"

TAUS = [0.0, 0.15, 0.30, 0.50, 0.70]


def load_resident_from_ckpt(ckpt_path: Path, arm: str, device: torch.device) -> Transformer:
    cfg = ModelConfig(arm)
    model = Transformer(cfg, resident=True).to(device)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    model.eval().bfloat16()
    return model


@torch.inference_mode()
def eval_rerouted_ppl(model: Transformer, tau: float, contexts_per_split: int = 64,
                      batch_size: int = 16) -> dict:
    """Exact layer-by-layer causal evaluation with independent cold per-context LRU caches."""
    cfg = model.cfg
    seq_len = cfg.max_seq_len
    k = cfg.top_k
    n_exp = cfg.n_experts
    device = next(model.parameters()).device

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

        angles = model._angles(0, seq_len)
        for b0 in range(0, len(starts), batch_size):
            b_starts = starts[b0:b0 + batch_size]
            bsz = len(b_starts)
            inp_np = np.stack([split.tokens[s:s + seq_len] for s in b_starts]).astype(np.int64)
            tgt_np = np.stack([split.tokens[s + 1:s + seq_len + 1] for s in b_starts]).astype(np.int64)
            x = model.embedding(torch.from_numpy(inp_np).to(device))
            targets = torch.from_numpy(tgt_np).to(device)

            for block in model.layers:
                x = x + block.attn(block.norm1(x), angles, None, 0)
                xn = block.norm2(x)
                scores = block.moe.router(xn)[..., :n_exp].float()  # (B, T, E)
                if tau <= 0.0:
                    vals, ids = scores.topk(k, dim=-1)
                    ids_np = ids.cpu().numpy()
                    for b in range(bsz):
                        lru: list[int] = []
                        lru_set: set[int] = set()
                        for t in range(seq_len):
                            row = ids_np[b, t].tolist()
                            for e in row:
                                if e in lru_set:
                                    sp_hits += 1
                                    lru.remove(e)
                                else:
                                    sp_misses += 1
                                    if len(lru) >= k:
                                        lru_set.discard(lru.pop(0))
                                lru.append(e)
                                lru_set.add(e)
                else:
                    probs_np = scores.softmax(-1).cpu().numpy()
                    orders_np = scores.argsort(dim=-1, descending=True).cpu().numpy()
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
                                    if len(lru) >= k:
                                        lru_set.discard(lru.pop(0))
                                lru.append(e)
                                lru_set.add(e)
                    ids = torch.from_numpy(chosen_np).to(device)
                    vals = scores.gather(-1, ids)

                weights = vals.softmax(-1).view(-1, k, 1)
                rows = xn.reshape(-1, cfg.d_model).bfloat16()
                outputs = _grouped(rows, block.moe.experts, ids.reshape(-1, k))
                y = (outputs.float() * weights).sum(1).to(x.dtype)
                if block.moe.shared is not None:
                    y = y + _batched(rows.unsqueeze(0), block.moe.shared).squeeze(0)
                x = x + y.view_as(x)

            logits = model.lm_head(model.norm(x))
            flat_lg = logits.reshape(-1, logits.size(-1))
            flat_tg = targets.reshape(-1)
            nll = sum(
                F.cross_entropy(lg.float(), tg, reduction="sum").item()
                for lg, tg in zip(flat_lg.split(2048), flat_tg.split(2048))
            )
            sp_nll += nll
            sp_toks += flat_tg.numel()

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
        "tokens": tot_toks,
        "pooled_ppl": math.exp(tot_nll / tot_toks),
        "cache_miss_pct": 100.0 * tot_misses / (tot_hits + tot_misses),
        "splits": splits_out,
    }


def eval_physical_direct_io(store_dir: Path, device: torch.device, tau: float,
                            prefetch_min_prob: float, contexts_per_split: int = 1) -> dict:
    """Real Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED cold NVMe benchmark."""
    samples = []
    with NVMeEngine(store_dir, device=device, prefetch_min_prob=prefetch_min_prob,
                    reroute_tol=tau) as engine:
        seq_len = engine.cfg.max_seq_len
        for split_name in VAL_SPLITS:
            split = PackedSplit(DATA_DIR, split_name)
            stride = (len(split) - seq_len) // max(1, contexts_per_split)
            for idx in range(contexts_per_split):
                s = idx * stride
                toks = torch.from_numpy(split.tokens[s:s + seq_len].astype(np.int64))
                samples.append(engine.benchmark(toks))
    return pool_decode(samples)


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda")

    arms = [
        ("baseline_moe", "baseline_moe", ABL_DIR / "baseline_moe", 0.0),
        ("tiered_baseline_moe", "workingset_tiered_moe", ABL_DIR / "tiered_baseline_moe", 0.0),
        ("ssd_native_midpoint_prefetch", "ssd_native_full", ABL_DIR / "ssd_native_midpoint", 0.065),
        ("ssd_native_midpoint_demand", "ssd_native_full", ABL_DIR / "ssd_native_midpoint", 1.0),
    ]

    # Cache PPL evaluations by unique checkpoint directory so midpoint PPL runs once
    ppl_cache: dict[tuple[str, float], dict] = {}
    loaded_models: dict[str, Transformer] = {}

    results: dict[str, list[dict]] = {}
    t_all = perf_counter()

    for label, arm_cfg, run_dir, pref_prob in arms:
        results[label] = []
        dir_key = str(run_dir)
        if dir_key not in loaded_models:
            loaded_models[dir_key] = load_resident_from_ckpt(run_dir / "checkpoint.pt", arm_cfg, device)
        model = loaded_models[dir_key]

        for tau in TAUS:
            t0 = perf_counter()
            if (dir_key, tau) not in ppl_cache:
                ppl_cache[(dir_key, tau)] = eval_rerouted_ppl(model, tau, contexts_per_split=64, batch_size=16)
            ppl_res = ppl_cache[(dir_key, tau)]

            phys_res = eval_physical_direct_io(
                run_dir / "store", device, tau=tau, prefetch_min_prob=pref_prob, contexts_per_split=1
            )
            row = {
                "tau": tau,
                "prefetch_min_prob": pref_prob,
                "pooled_ppl": ppl_res["pooled_ppl"],
                "sim_miss_pct": ppl_res["cache_miss_pct"],
                "splits_ppl": ppl_res["splits"],
                "physical": phys_res,
            }
            results[label].append(row)
            print(
                f"[{label}] tau={tau:.2f} | PPL={row['pooled_ppl']:.4f} | "
                f"KiB/tok={phys_res['kib_per_token']:.2f} | "
                f"miss={phys_res['cache_miss_pct']:.2f}% | "
                f"tok/s={phys_res['wall_tok_per_sec']:.2f} ({perf_counter() - t0:.1f}s)",
                flush=True,
            )

    # Compute relative metrics against baseline_moe @ tau=0.0
    ref_ppl = results["baseline_moe"][0]["pooled_ppl"]
    ref_kib = results["baseline_moe"][0]["physical"]["kib_per_token"]

    lines = [
        "# Cache-Conditional Rerouting Sweep (`Skliar et al., 2025` / `arXiv:2608.18261 §7.1`) on Physical Direct-I/O NVMe",
        "",
        f"- **Held-out PPL evaluation:** `131,072` tokens (`64` cold `512`-token contexts × `4` splits)",
        f"- **Physical NVMe evaluation:** `2,048` cold `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` decode tokens (`512` tokens × `4` splits) per point on `C:` (Samsung 9100 PRO PCIe Gen 5)",
        f"- **Reference (`baseline_moe @ τ=0.00`):** Pooled PPL = `{ref_ppl:.4f}`, Physical NVMe = `{ref_kib:,.2f} KiB/tok`",
        "",
        "| Model Mode | `τ_reroute` | Pooled PPL | ΔPPL vs Baseline (%) | Marginal ΔPPL vs Own `τ=0` (%) | Physical `KiB/tok` | NVMe Cut vs Baseline (%) | Miss (%) | Stall (s) | Physical `tok/s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, rows in results.items():
        own_ppl0 = rows[0]["pooled_ppl"]
        for r in rows:
            dppl_base = 100.0 * (r["pooled_ppl"] - ref_ppl) / ref_ppl
            dppl_own = 100.0 * (r["pooled_ppl"] - own_ppl0) / own_ppl0
            ph = r["physical"]
            cut_pct = 100.0 * (ref_kib - ph["kib_per_token"]) / ref_kib
            r["delta_ppl_vs_baseline_pct"] = dppl_base
            r["marginal_delta_ppl_vs_tau0_pct"] = dppl_own
            r["traffic_cut_vs_baseline_pct"] = cut_pct
            lines.append(
                f"| `{label}` | `{r['tau']:.2f}` | {r['pooled_ppl']:.4f} | {dppl_base:+.2f}% | "
                f"{dppl_own:+.2f}% | {ph['kib_per_token']:,.2f} | **{cut_pct:+.2f}%** | "
                f"{ph['cache_miss_pct']:.2f}% | {ph['exposed_io_stall_ms']/1000.0:.2f} | **{ph['wall_tok_per_sec']:.2f}** |"
            )

    payload = {
        "reference_ppl": ref_ppl,
        "reference_kib_per_token": ref_kib,
        "elapsed_seconds": round(perf_counter() - t_all, 2),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed sweep in {payload['elapsed_seconds']}s -> {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
