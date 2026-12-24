"""Cross-drive physical Direct-I/O NVMe scaling benchmark:
Compare PCIe Gen 5 (C: Samsung 9100 PRO) vs PCIe Gen 4 (D: WD Blue SN5000)
on the exact same exported BF16 expert stores under cold FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED decode.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ssd_moe.data import PACKED_DIR
from ssd_moe.report import pool_decode
from ssd_moe.train import benchmark_store


ROOT = Path(r"C:\Users\karim\ssd_moe")
DATA_PACKED_DIR = ROOT / "data" / "packed"
ABLATION_DIR = ROOT / "runs" / "full_ablation"
GEN4_STAGE_DIR = Path(r"D:\ssd_moe_gen4_bench")
OUT_JSON = ROOT / "runs" / "cross_drive_gen4_vs_gen5.json"
OUT_MD = ROOT / "runs" / "cross_drive_gen4_vs_gen5.md"

TARGETS = [
    ("baseline_moe", ABLATION_DIR / "baseline_moe" / "store", 0.0),
    ("tiered_baseline_moe", ABLATION_DIR / "tiered_baseline_moe" / "store", 0.0),
    ("workingset_tiered_moe", ABLATION_DIR / "workingset_tiered_moe" / "store", 0.0),
    ("ssd_native_midpoint", ABLATION_DIR / "ssd_native_midpoint" / "store", 0.065),
]


def _stage_to_gen4() -> dict[str, Path]:
    if GEN4_STAGE_DIR.exists():
        shutil.rmtree(GEN4_STAGE_DIR)
    GEN4_STAGE_DIR.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    for label, src_store, _ in TARGETS:
        dst = GEN4_STAGE_DIR / label / "store"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_store, dst)
        staged[label] = dst
    return staged


def _format_markdown(payload: dict) -> str:
    lines = [
        "# Cross-Drive Physical Direct-I/O Scaling: PCIe Gen 5 (`C:`) vs PCIe Gen 4 (`D:`)",
        "",
        f"- **Backend:** `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on `{payload['device_name']}`",
        f"- **Gen 5 Drive (`C:`):** Samsung 9100 PRO 1TB (PCIe 5.0 x4)",
        f"- **Gen 4 Drive (`D:`):** WD Blue SN5000 2TB (PCIe 4.0 x4)",
        f"- **Protocol:** `{payload['decode_contexts']}` cold contexts/split × `{payload['decode_tokens_per_context']}` tokens × `4` splits = `{payload['total_decode_tokens_per_arm']}` decode tokens/arm/drive",
        "",
        "## Aggregate Physical Performance Across Drives",
        "",
        "| Arm | Drive | KiB/tok | Traffic Cut (%) | Miss (%) | Hide (%) | Ready Hits | Exposed Stall (s) | ms/tok | tok/s | Speedup vs Baseline |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for drive_key, drive_title in [("gen5_c", "Gen 5 (`C:` 9100 PRO)"), ("gen4_d", "Gen 4 (`D:` SN5000)")]:
        base_agg = payload["results"][drive_key]["baseline_moe"]["aggregate"]
        base_kib = base_agg["kib_per_token"]
        base_tps = base_agg["wall_tok_per_sec"]
        for label, _, _ in TARGETS:
            agg = payload["results"][drive_key][label]["aggregate"]
            cut_pct = 100.0 * (base_kib - agg["kib_per_token"]) / base_kib
            speedup = agg["wall_tok_per_sec"] / base_tps
            lines.append(
                f"| `{label}` | {drive_title} | {agg['kib_per_token']:,.2f} | "
                f"{cut_pct:+.2f}% | {agg['cache_miss_pct']:.2f}% | {agg['prefetch_hide_pct']:.2f}% | "
                f"{agg['prefetch_ready_hits']:,} | {agg['exposed_io_stall_ms']/1000.0:.2f} | "
                f"{agg['ms_per_token']:.3f} | **{agg['wall_tok_per_sec']:.2f}** | **{speedup:.2f}x** |"
            )

    lines += [
        "",
        "## Gen 5 -> Gen 4 Penalty & Resilience Comparison",
        "",
        "| Arm | Gen 5 `tok/s` | Gen 4 `tok/s` | Gen 4 Throughput Retention (%) | Gen 5 Exposed Stall (s) | Gen 4 Exposed Stall (s) | Extra Stall Added by Gen 4 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, _, _ in TARGETS:
        g5 = payload["results"]["gen5_c"][label]["aggregate"]
        g4 = payload["results"]["gen4_d"][label]["aggregate"]
        retention = 100.0 * g4["wall_tok_per_sec"] / g5["wall_tok_per_sec"]
        g5_stall = g5["exposed_io_stall_ms"] / 1000.0
        g4_stall = g4["exposed_io_stall_ms"] / 1000.0
        lines.append(
            f"| `{label}` | {g5['wall_tok_per_sec']:.2f} | {g4['wall_tok_per_sec']:.2f} | "
            f"**{retention:.1f}%** | {g5_stall:.2f} | {g4_stall:.2f} | +{g4_stall - g5_stall:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda")
    decode_tokens = 512
    decode_contexts = 2  # 4,096 decode tokens per arm per drive across 4 splits

    print("Staging BF16 expert stores to D:\\ssd_moe_gen4_bench ...", flush=True)
    t0 = perf_counter()
    staged_gen4 = _stage_to_gen4()
    print(f"Staged 4 stores to D: in {perf_counter() - t0:.2f}s", flush=True)

    results: dict[str, dict] = {"gen5_c": {}, "gen4_d": {}}
    try:
        for drive_key, drive_desc in [("gen5_c", "C: Gen5 Samsung 9100 PRO"), ("gen4_d", "D: Gen4 WD Blue SN5000")]:
            for label, gen5_store, tau in TARGETS:
                store_path = gen5_store if drive_key == "gen5_c" else staged_gen4[label]
                print(f"[{drive_desc}] Benchmarking {label} (tau={tau}) ...", flush=True)
                arm_t0 = perf_counter()
                splits = benchmark_store(
                    store_path,
                    DATA_PACKED_DIR,
                    device,
                    decode_tokens,
                    decode_contexts,
                    prefetch_min_prob=tau,
                )
                agg = pool_decode(splits.values())
                elapsed = perf_counter() - arm_t0
                print(
                    f"  -> {label} [{drive_key}]: KiB/tok={agg['kib_per_token']:.2f}, "
                    f"stall={agg['exposed_io_stall_ms']/1000.0:.2f}s, "
                    f"ready_hits={agg['prefetch_ready_hits']}, "
                    f"tok/s={agg['wall_tok_per_sec']:.2f} ({elapsed:.1f}s)",
                    flush=True,
                )
                results[drive_key][label] = {
                    "store": str(store_path),
                    "prefetch_min_prob": tau,
                    "splits": splits,
                    "aggregate": agg,
                }

        # Deterministic traffic parity assertion across physical drives
        parity_checks = {}
        for label, _, _ in TARGETS:
            g5 = results["gen5_c"][label]["aggregate"]
            g4 = results["gen4_d"][label]["aggregate"]
            exact_bytes = g5["nvme_bytes_read"] == g4["nvme_bytes_read"]
            exact_misses = g5["cache_misses"] == g4["cache_misses"]
            parity_checks[label] = {
                "exact_nvme_bytes": exact_bytes,
                "exact_cache_misses": exact_misses,
                "gen5_bytes": g5["nvme_bytes_read"],
                "gen4_bytes": g4["nvme_bytes_read"],
            }
            if not (exact_bytes and exact_misses):
                raise RuntimeError(f"Traffic parity mismatch on {label}: {parity_checks[label]}")

        payload = {
            "device_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "decode_tokens_per_context": decode_tokens,
            "decode_contexts": decode_contexts,
            "total_decode_tokens_per_arm": decode_tokens * decode_contexts * 4,
            "parity_checks": parity_checks,
            "results": results,
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(_format_markdown(payload), encoding="utf-8")
        print(f"Wrote {OUT_JSON} and {OUT_MD}", flush=True)
    finally:
        if GEN4_STAGE_DIR.exists():
            shutil.rmtree(GEN4_STAGE_DIR, ignore_errors=True)
            print("Cleaned up temporary stage directory D:\\ssd_moe_gen4_bench", flush=True)


if __name__ == "__main__":
    main()
