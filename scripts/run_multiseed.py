"""Multi-seed verification (seeds 43 and 44, pooled with existing seed 42)
for baseline_moe and ssd_native_midpoint under identical 30M-token training,
2M-token held-out validation, and 16,384-token Direct-I/O NVMe decode.
Writes strictly into runs/multi_seed/ without modifying runs/full_ablation/.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ssd_moe.losses import LossWeights
from ssd_moe.model import ModelConfig
from ssd_moe.nvme_engine import export_nvme_store
from ssd_moe.report import _aggregate, _compare, decode_metrics
from ssd_moe.train import Schedule, benchmark_store, train_arm, validate


ROOT = Path(r"C:\Users\karim\ssd_moe")
DATA_DIR = ROOT / "data" / "packed"
MULTI_DIR = ROOT / "runs" / "multi_seed"
SUMMARY_JSON = MULTI_DIR / "multiseed_summary.json"
SUMMARY_MD = MULTI_DIR / "multiseed_summary.md"


def run_one(label: str, cfg: ModelConfig, schedule: Schedule, weights: LossWeights,
            out_dir: Path, device: torch.device, tau: float) -> dict:
    res_path = out_dir / "result.json"
    if res_path.exists():
        print(f"[{label} seed={schedule.seed}] Loading existing {res_path}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    t0 = perf_counter()
    print(f"[{label} seed={schedule.seed}] Starting 30M-token training on {device}...", flush=True)
    model, stats, training = train_arm(
        cfg, schedule, DATA_DIR, out_dir, device, smoke=False, resume=True,
        save_every=250, weights=weights,
    )
    total_params = sum(p.numel() for p in model.parameters())
    model.eval().bfloat16()
    store = out_dir / "store"
    export_nvme_store(model, store, stats.permutations() if cfg.prefetch else None)
    print(f"[{label} seed={schedule.seed}] Validating on 2,000,000 held-out tokens...", flush=True)
    splits, validation = validate(model, DATA_DIR, device)
    del model, stats
    torch.cuda.empty_cache()
    print(f"[{label} seed={schedule.seed}] Running 16,384-token Direct-IO NVMe decode (tau={tau})...", flush=True)
    physical = benchmark_store(store, DATA_DIR, device, 512, 8, prefetch_min_prob=tau)
    for split_name, metrics in splits.items():
        metrics.update(physical[split_name])
    result = dict(
        label=label,
        seed=schedule.seed,
        config=asdict(cfg),
        schedule=asdict(schedule),
        prefetch_min_prob=tau,
        training=training,
        validation=validation,
        splits={k: decode_metrics(v) for k, v in splits.items()},
        total_params=total_params,
        ffn_params=cfg.ffn_params,
        active_ffn_macs=cfg.active_ffn_macs,
        fast_bytes=cfg.fast_bytes,
        slots=cfg.top_k,
        expert_bytes=cfg.expert_bytes,
        elapsed_seconds=round(perf_counter() - t0, 2),
    )
    result["aggregate"] = _aggregate(result["splits"])
    res_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{label} seed={schedule.seed}] DONE in {result['elapsed_seconds']:.1f}s | "
        f"Pooled PPL={result['aggregate']['ppl']:.4f} | "
        f"KiB/tok={result['aggregate']['kib_per_token']:.2f} | "
        f"tok/s={result['aggregate']['wall_tok_per_sec']:.2f}",
        flush=True,
    )
    return result


def load_seed42() -> tuple[dict, dict]:
    rep42 = json.loads((ROOT / "runs" / "ablation_report.json").read_text(encoding="utf-8"))
    par42 = json.loads((ROOT / "runs" / "pareto_controls_summary.json").read_text(encoding="utf-8"))
    base42 = rep42["arms"]["baseline_moe"]
    mid42 = par42["ssd_native_midpoint"]
    return base42, mid42


def _mean_std(vals: list[float]) -> dict:
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    sem = std / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return {"values": vals, "mean": mean, "std": std, "sem": sem}


def write_summary(seeds_data: dict[int, dict[str, dict]]) -> None:
    seed_list = sorted(seeds_data.keys())
    base_ppls, mid_ppls = [], []
    base_kibs, mid_kibs = [], []
    base_tps, mid_tps = [], []
    paired_dppl, paired_cut, paired_gates = [], [], []

    for s in seed_list:
        b_agg = seeds_data[s]["baseline_moe"]["aggregate"]
        m_agg = dict(seeds_data[s]["ssd_native_midpoint"]["aggregate"])
        _compare(m_agg, b_agg, True)
        seeds_data[s]["ssd_native_midpoint"]["paired_vs_same_seed_baseline"] = m_agg
        base_ppls.append(b_agg["ppl"])
        mid_ppls.append(m_agg["ppl"])
        base_kibs.append(b_agg["kib_per_token"])
        mid_kibs.append(m_agg["kib_per_token"])
        base_tps.append(b_agg["wall_tok_per_sec"])
        mid_tps.append(m_agg["wall_tok_per_sec"])
        paired_dppl.append(m_agg["delta_ppl_pct"])
        paired_cut.append(m_agg["traffic_reduction_pct"])
        paired_gates.append(bool(m_agg["gate_passed"]))

    stats = {
        "seeds": seed_list,
        "baseline_ppl": _mean_std(base_ppls),
        "midpoint_ppl": _mean_std(mid_ppls),
        "baseline_kib_per_tok": _mean_std(base_kibs),
        "midpoint_kib_per_tok": _mean_std(mid_kibs),
        "baseline_tok_per_sec": _mean_std(base_tps),
        "midpoint_tok_per_sec": _mean_std(mid_tps),
        "paired_delta_ppl_pct": _mean_std(paired_dppl),
        "paired_traffic_reduction_pct": _mean_std(paired_cut),
        "paired_gate_passes": sum(paired_gates),
        "total_seeds": len(seed_list),
    }

    payload = {"summary": stats, "by_seed": {str(k): v for k, v in seeds_data.items()}}
    MULTI_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Multi-Seed Verification (`seed = 42, 43, 44`)",
        "",
        "| Seed | `baseline_moe` PPL | `ssd_native_midpoint` PPL | Paired ΔPPL (%) | `baseline_moe` KiB/tok | `ssd_native_midpoint` KiB/tok | Paired NVMe Cut (%) | `baseline` tok/s | `midpoint` tok/s | Strict Gate (`≥50% @ ≤+1%`) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, s in enumerate(seed_list):
        lines.append(
            f"| `{s}` | {base_ppls[i]:.4f} | {mid_ppls[i]:.4f} | {paired_dppl[i]:+.3f}% | "
            f"{base_kibs[i]:,.2f} | {mid_kibs[i]:,.2f} | -{paired_cut[i]:.2f}% | "
            f"{base_tps[i]:.2f} | {mid_tps[i]:.2f} | {'**PASS**' if paired_gates[i] else 'FAIL'} |"
        )
    lines.append(
        f"| **Mean ± Std** | **{stats['baseline_ppl']['mean']:.4f} ± {stats['baseline_ppl']['std']:.4f}** | "
        f"**{stats['midpoint_ppl']['mean']:.4f} ± {stats['midpoint_ppl']['std']:.4f}** | "
        f"**{stats['paired_delta_ppl_pct']['mean']:+.3f}% ± {stats['paired_delta_ppl_pct']['std']:.3f}%** | "
        f"**{stats['baseline_kib_per_tok']['mean']:,.2f} ± {stats['baseline_kib_per_tok']['std']:.2f}** | "
        f"**{stats['midpoint_kib_per_tok']['mean']:,.2f} ± {stats['midpoint_kib_per_tok']['std']:.2f}** | "
        f"**-{stats['paired_traffic_reduction_pct']['mean']:.2f}% ± {stats['paired_traffic_reduction_pct']['std']:.2f}%** | "
        f"**{stats['baseline_tok_per_sec']['mean']:.2f} ± {stats['baseline_tok_per_sec']['std']:.2f}** | "
        f"**{stats['midpoint_tok_per_sec']['mean']:.2f} ± {stats['midpoint_tok_per_sec']['std']:.2f}** | "
        f"**{stats['paired_gate_passes']}/{stats['total_seeds']} PASS** |"
    )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {SUMMARY_MD}", flush=True)


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda")
    base42, mid42 = load_seed42()
    seeds_data: dict[int, dict[str, dict]] = {
        42: {"baseline_moe": base42, "ssd_native_midpoint": mid42}
    }

    for seed in (43, 44):
        seed_root = MULTI_DIR / f"seed_{seed}"
        base_cfg = ModelConfig("baseline_moe")
        base_sched = Schedule(16, 512, 150, random_phase=True, seed=seed, aux_delay=0, aux_ramp=0)
        base_weights = LossWeights(beta=0.05, alpha_sticky=0.0, alpha_ws=0.0, gamma=0.0, eta=0.0, lambda_surprise=0.5)
        base_res = run_one("baseline_moe", base_cfg, base_sched, base_weights, seed_root / "baseline_moe", device, tau=0.0)

        mid_cfg = ModelConfig("ssd_native_full")
        mid_sched = Schedule(16, 512, 150, random_phase=True, seed=seed, aux_delay=200, aux_ramp=300)
        mid_weights = LossWeights(beta=0.05, alpha_ws=0.0072, gamma=0.075, eta=0.018, lambda_surprise=0.35)
        mid_res = run_one("ssd_native_midpoint", mid_cfg, mid_sched, mid_weights, seed_root / "ssd_native_midpoint", device, tau=0.065)

        seeds_data[seed] = {"baseline_moe": base_res, "ssd_native_midpoint": mid_res}
        write_summary(seeds_data)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
