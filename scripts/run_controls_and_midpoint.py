"""Run the Reviewer-#2 Tiered-Baseline control arm and the SSD-Native Midpoint checkpoint."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ssd_moe.data import PACKED_DIR
from ssd_moe.losses import LossWeights
from ssd_moe.model import ARMS, ModelConfig
from ssd_moe.nvme_engine import export_nvme_store
from ssd_moe.report import _aggregate, _compare, decode_metrics, write_report
from ssd_moe.train import Schedule, benchmark_store, train_arm, validate


def run_single(name: str, cfg: ModelConfig, schedule: Schedule, weights: LossWeights,
               out_dir: Path, data: Path, device: torch.device, tau: float) -> dict:
    t0 = perf_counter()
    print(f"[{name}] Starting 30M-token training on {device}...", flush=True)
    model, stats, training = train_arm(
        cfg, schedule, data, out_dir, device, smoke=False, resume=True,
        save_every=250, weights=weights,
    )
    total_params = sum(p.numel() for p in model.parameters())
    model.eval().bfloat16()
    store = out_dir / "store"
    export_nvme_store(model, store, stats.permutations() if cfg.prefetch else None)
    print(f"[{name}] Validating on 2,000,000 held-out tokens...", flush=True)
    splits, validation = validate(model, data, device)
    del model, stats
    torch.cuda.empty_cache()
    print(f"[{name}] Running 16,384-token Direct-IO NVMe decode (tau={tau})...", flush=True)
    physical = benchmark_store(store, data, device, 512, 8, prefetch_min_prob=tau)
    for split_name, metrics in splits.items():
        metrics.update(physical[split_name])
    result = dict(
        label=name,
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
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{name}] DONE in {result['elapsed_seconds']:.1f}s | "
        f"Pooled PPL={result['aggregate']['ppl']:.4f} | "
        f"KiB/tok={result['aggregate']['kib_per_token']:.2f} | "
        f"tok/s={result['aggregate']['wall_tok_per_sec']:.2f}",
        flush=True,
    )
    return result


def main() -> int:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda")
    root = Path("runs")
    data = PACKED_DIR

    # 1. Preserve Run #2 checkpoint/report before running new arms
    run2_report = root / "ablation_report_run2.json"
    if not run2_report.exists() and (root / "ablation_report.json").exists():
        shutil.copy2(root / "ablation_report.json", run2_report)
        shutil.copy2(root / "ablation_report.md", root / "ablation_report_run2.md")
    run2_dir = root / "full_ablation" / "ssd_native_run2"
    cur_full = root / "full_ablation" / "ssd_native_full"
    if not run2_dir.exists() and cur_full.exists():
        shutil.copytree(cur_full, run2_dir)

    # 2. Reviewer-#2 Control Arm: Tiered-Baseline (1 shared 512 + 32 SSD Top-4, alpha_ws=0, gamma=0)
    tiered_base_cfg = ModelConfig("workingset_tiered_moe")
    tiered_base_sched = Schedule(16, 512, 150, random_phase=True, seed=42, aux_delay=0, aux_ramp=0)
    tiered_base_weights = LossWeights(beta=0.05, alpha_ws=0.0, gamma=0.0, eta=0.0)
    tiered_ctrl = run_single(
        "tiered_baseline_moe",
        tiered_base_cfg,
        tiered_base_sched,
        tiered_base_weights,
        root / "full_ablation" / "tiered_baseline_moe",
        data,
        device,
        tau=0.0,
    )

    # 3. Midpoint SSD-Native-Full Arm (splitting Run #1 [delay=0, alpha=0.008] and Run #2 [delay=750/750, alpha=0.0055])
    mid_cfg = ModelConfig("ssd_native_full")
    mid_sched = Schedule(16, 512, 150, random_phase=True, seed=42, aux_delay=200, aux_ramp=300)
    mid_weights = LossWeights(beta=0.05, alpha_ws=0.0072, gamma=0.075, eta=0.018, lambda_surprise=0.35)
    mid_dir = root / "full_ablation" / "ssd_native_midpoint"
    midpoint = run_single(
        "ssd_native_midpoint",
        mid_cfg,
        mid_sched,
        mid_weights,
        mid_dir,
        data,
        device,
        tau=0.065,
    )

    # 4. Update official 4-arm report with the midpoint ssd_native_full and write comprehensive 7-row Pareto summary
    base_report = json.loads(run2_report.read_text(encoding="utf-8"))
    four_arms = {}
    for k in ARMS:
        if k == "ssd_native_full":
            arm_entry = {key: val for key, val in midpoint.items() if key not in ("label", "schedule", "prefetch_min_prob", "elapsed_seconds", "aggregate")}
            four_arms[k] = arm_entry
        else:
            arm_copy = dict(base_report["arms"][k])
            arm_copy.pop("aggregate", None)
            arm_copy.pop("gate_passed", None)
            arm_copy.pop("all_splits_passed", None)
            four_arms[k] = arm_copy
    updated = write_report(root, "full_ablation", four_arms, base_report["metadata"])

    # Build full 7-row Pareto table comparing against baseline_moe
    baseline_ref = updated["arms"]["baseline_moe"]
    for extra in (tiered_ctrl, midpoint):
        _compare(extra["aggregate"], baseline_ref["aggregate"], True)
        for s_name, row in extra["splits"].items():
            _compare(row, baseline_ref["splits"][s_name], True)
    pareto_out = {
        "tiered_baseline_moe": tiered_ctrl,
        "ssd_native_midpoint": midpoint,
        "updated_four_arm_gate_passed": updated["arms"]["ssd_native_full"]["gate_passed"],
        "updated_four_arm_all_splits_passed": updated["arms"]["ssd_native_full"]["all_splits_passed"],
    }
    (root / "pareto_controls_summary.json").write_text(json.dumps(pareto_out, indent=2) + "\n", encoding="utf-8")
    print("Saved runs/ablation_report.md and runs/pareto_controls_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
