"""Generate zero-dependency publication-grade vector SVG figures directly from
saved JSON experimental telemetry in runs/. Automatically incorporates 3-seed
(42, 43, 44) error bars once runs/multi_seed/multiseed_summary.json is available.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(r"C:\Users\karim\ssd_moe")
RUNS = ROOT / "runs"
FIG_DIR = ROOT / "paper" / "figures"


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def load_all_telemetry() -> dict:
    rep_mid = json.loads((RUNS / "ablation_report.json").read_text(encoding="utf-8"))
    rep_r1 = json.loads((RUNS / "ablation_report_run1.json").read_text(encoding="utf-8"))
    rep_r2 = json.loads((RUNS / "ablation_report_run2.json").read_text(encoding="utf-8"))
    pareto = json.loads((RUNS / "pareto_controls_summary.json").read_text(encoding="utf-8"))
    cross = json.loads((RUNS / "cross_drive_gen4_vs_gen5.json").read_text(encoding="utf-8"))

    # Run #1 with tau=0.06 physical benchmark
    r1_tau006_path = RUNS / "full_ablation" / "ssd_native_run2" / "physical_tau006.json"
    r1_arm = dict(rep_r1["arms"]["ssd_native_full"])
    if r1_tau006_path.exists():
        phys = json.loads(r1_tau006_path.read_text(encoding="utf-8"))["splits"]
        tot_bytes = sum(v["nvme_bytes_read"] for v in phys.values())
        tot_toks = sum(v["decode_tokens"] for v in phys.values())
        tot_wall = sum(v["wall_seconds"] for v in phys.values())
        tot_hits = sum(v["cache_hits"] for v in phys.values())
        tot_miss = sum(v["cache_misses"] for v in phys.values())
        tot_phits = sum(v["prefetch_hits"] for v in phys.values())
        tot_coal = sum(v["coalesced_reads"] for v in phys.values())
        tot_stall = sum(v["exposed_io_stall_ms"] for v in phys.values())
        base_kib = rep_mid["arms"]["baseline_moe"]["aggregate"]["kib_per_token"]
        kib = tot_bytes / (1024.0 * tot_toks)
        r1_arm["aggregate"] = {
            **r1_arm["aggregate"],
            "kib_per_token": kib,
            "traffic_reduction_pct": 100.0 * (base_kib - kib) / base_kib,
            "wall_tok_per_sec": tot_toks / tot_wall,
            "cache_miss_pct": 100.0 * tot_miss / (tot_hits + tot_miss),
            "prefetch_hide_pct": 100.0 * tot_phits / tot_miss,
            "coalesced_reads": tot_coal,
            "exposed_io_stall_ms": tot_stall,
        }

    multiseed_path = RUNS / "multi_seed" / "multiseed_summary.json"
    multiseed = json.loads(multiseed_path.read_text(encoding="utf-8")) if multiseed_path.exists() else None

    return {
        "baseline_moe": rep_mid["arms"]["baseline_moe"],
        "naive_sticky_moe": rep_mid["arms"]["naive_sticky_moe"],
        "tiered_baseline_moe": pareto["tiered_baseline_moe"],
        "workingset_tiered_moe": rep_mid["arms"]["workingset_tiered_moe"],
        "ssd_native_run2": rep_r2["arms"]["ssd_native_full"],
        "ssd_native_midpoint": pareto["ssd_native_midpoint"],
        "ssd_native_run1": r1_arm,
        "cross_drive": cross,
        "multiseed": multiseed,
    }


def make_fig1_pareto(data: dict) -> None:
    w, h = 920, 560
    pad_l, pad_r, pad_t, pad_b = 88, 42, 72, 76
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    # X axis: NVMe Traffic Reduction (%) from -5 to +65
    # Y axis: Delta PPL (%) from -3.0 to +8.5
    x_min, x_max = -2.0, 65.0
    y_min, y_max = -2.8, 8.4

    def sx(val: float) -> float:
        return pad_l + (val - x_min) / (x_max - x_min) * pw

    def sy(val: float) -> float:
        return pad_t + ph - (val - y_min) / (y_max - y_min) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI, Inter, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="32" font-size="18" font-weight="700" fill="#0f172a">Figure 1: Physical Direct-I/O NVMe Traffic Reduction vs. Perplexity Trade-off (139.3M MoE)</text>',
        f'<text x="{pad_l}" y="53" font-size="12.5" fill="#475569">Strict iso-parameter (139.3M), iso-FLOP (2.36M FFN MACs/layer/tok), iso-VRAM (4.50 MiB/layer) cold FILE_FLAG_NO_BUFFERING decode</text>',
    ]

    # Shaded Gate Regions:
    # 1) arXiv:2608.18261 Gate: x >= 30%, y <= +1.0%
    gx30, gx50, gx_end = sx(30.0), sx(50.0), sx(x_max)
    gy_top, gy_bot = sy(1.0), sy(y_min)
    svg.append(f'<rect x="{gx30:.1f}" y="{gy_top:.1f}" width="{gx_end - gx30:.1f}" height="{gy_bot - gy_top:.1f}" fill="#dcfce7" opacity="0.55"/>')
    svg.append(f'<rect x="{gx50:.1f}" y="{gy_top:.1f}" width="{gx_end - gx50:.1f}" height="{gy_bot - gy_top:.1f}" fill="#bbf7d0" opacity="0.85"/>')

    # Gridlines
    for xv in range(0, 65, 10):
        px = sx(xv)
        svg.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{px:.1f}" y="{pad_t + ph + 22}" font-size="12" text-anchor="middle" fill="#334155">{xv}%</text>')
    for yv in [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]:
        py = sy(yv)
        stroke = "#94a3b8" if yv == 0 else "#e2e8f0"
        svg.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="{stroke}" stroke-width="1"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{py + 4:.1f}" font-size="12" text-anchor="end" fill="#334155">{yv:+d}%</text>')

    # Threshold dashed lines
    svg.append(f'<line x1="{pad_l}" y1="{sy(1.0):.1f}" x2="{pad_l + pw}" y2="{sy(1.0):.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>')
    svg.append(f'<text x="{pad_l + 8}" y="{sy(1.0) - 6:.1f}" font-size="11.5" font-weight="600" fill="#dc2626">Max Allowed Quality Tax (ΔPPL ≤ +1.0%)</text>')
    svg.append(f'<line x1="{gx30:.1f}" y1="{pad_t}" x2="{gx30:.1f}" y2="{pad_t + ph}" stroke="#16a34a" stroke-width="1.4" stroke-dasharray="5,4"/>')
    svg.append(f'<text x="{gx30 + 6:.1f}" y="{pad_t + 16}" font-size="11" font-weight="600" fill="#15803d">arXiv:2608.18261 Gate (≥30%)</text>')
    svg.append(f'<line x1="{gx50:.1f}" y1="{pad_t}" x2="{gx50:.1f}" y2="{pad_t + ph}" stroke="#047857" stroke-width="1.8" stroke-dasharray="6,4"/>')
    svg.append(f'<text x="{gx50 + 6:.1f}" y="{pad_t + 16}" font-size="11" font-weight="700" fill="#065f46">Strict Direct-I/O Gate (≥50%)</text>')

    # Reference curve from arXiv:2608.18261 (simulated miss reduction vs delta PPL)
    suram_pts = [(0.0, 0.0), (15.0, 0.3), (23.6, 1.8), (59.5, 2.6)]
    poly_s = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in suram_pts)
    svg.append(f'<polyline points="{poly_s}" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4,4"/>')
    for x, y in suram_pts[1:]:
        svg.append(f'<rect x="{sx(x)-3.5:.1f}" y="{sy(y)-3.5:.1f}" width="7" height="7" fill="#94a3b8"/>')
    svg.append(f'<text x="{sx(23.6) - 8:.1f}" y="{sy(1.8) - 10:.1f}" font-size="11" text-anchor="end" fill="#64748b">arXiv:2608.18261 simulated curve (all fail)</text>')

    # Connect our 3 ssd_native Pareto points
    p_r2 = data["ssd_native_run2"]["aggregate"]
    p_mid = data["ssd_native_midpoint"]["aggregate"]
    p_r1 = data["ssd_native_run1"]["aggregate"]
    pareto_pts = [
        (p_r2["traffic_reduction_pct"], p_r2["delta_ppl_pct"]),
        (p_mid["traffic_reduction_pct"], p_mid["delta_ppl_pct"]),
        (p_r1["traffic_reduction_pct"], p_r1["delta_ppl_pct"]),
    ]
    poly_p = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pareto_pts)
    svg.append(f'<polyline points="{poly_p}" fill="none" stroke="#2563eb" stroke-width="2.8"/>')

    # Optional 3-seed error bars on midpoint if multiseed finished
    ms = data.get("multiseed")
    if ms and ms["summary"]["total_seeds"] >= 2:
        s_cut = ms["summary"]["paired_traffic_reduction_pct"]
        s_ppl = ms["summary"]["paired_delta_ppl_pct"]
        cx, cy = sx(s_cut["mean"]), sy(s_ppl["mean"])
        x1, x2 = sx(s_cut["mean"] - s_cut["std"]), sx(s_cut["mean"] + s_cut["std"])
        y1, y2 = sy(s_ppl["mean"] - s_ppl["std"]), sy(s_ppl["mean"] + s_ppl["std"])
        svg.append(f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" stroke="#1e3a8a" stroke-width="2"/>')
        svg.append(f'<line x1="{cx:.1f}" y1="{y1:.1f}" x2="{cx:.1f}" y2="{y2:.1f}" stroke="#1e3a8a" stroke-width="2"/>')

    points = [
        ("baseline_moe (26.4 MiB/tok)", 0.0, 0.0, "#334155", 6.5, 10, -10, "start"),
        ("naive_sticky_moe (-19.7%, +7.51%)", data["naive_sticky_moe"]["aggregate"]["traffic_reduction_pct"], data["naive_sticky_moe"]["aggregate"]["delta_ppl_pct"], "#dc2626", 6.5, 10, 4, "start"),
        ("tiered_baseline_moe (-27.3%, -1.97% | 78.2% miss)", data["tiered_baseline_moe"]["aggregate"]["traffic_reduction_pct"], data["tiered_baseline_moe"]["aggregate"]["delta_ppl_pct"], "#d97706", 6.5, -10, -10, "end"),
        ("workingset_tiered_moe (-56.1%, +4.57%)", data["workingset_tiered_moe"]["aggregate"]["traffic_reduction_pct"], data["workingset_tiered_moe"]["aggregate"]["delta_ppl_pct"], "#7c3aed", 6.5, -10, -10, "end"),
        ("SSD-Native Run #2 (-38.5%, -1.88% | PASS 30%)", p_r2["traffic_reduction_pct"], p_r2["delta_ppl_pct"], "#2563eb", 7.5, 8, 16, "start"),
        ("SSD-Native Midpoint (-51.2%, +0.95% | PASS 50%)", p_mid["traffic_reduction_pct"], p_mid["delta_ppl_pct"], "#059669", 8.5, -14, 22, "end"),
        ("SSD-Native Run #1 (-57.1%, +1.29%)", p_r1["traffic_reduction_pct"], p_r1["delta_ppl_pct"], "#2563eb", 7.0, -10, -14, "end"),
    ]

    for label, xv, yv, color, rad, dx, dy, anchor in points:
        px, py = sx(xv), sy(yv)
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{color}" stroke="#ffffff" stroke-width="1.8"/>')
        fw = "700" if "PASS" in label else "600"
        svg.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" font-size="11.5" font-weight="{fw}" text-anchor="{anchor}" fill="{color}">{_esc(label)}</text>')

    # Axes frame & labels
    svg.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.5"/>')
    svg.append(f'<text x="{pad_l + pw/2:.1f}" y="{h - 20}" font-size="13.5" font-weight="600" text-anchor="middle" fill="#0f172a">Physical Direct-I/O NVMe Traffic Reduction vs. Baseline (%)  [Higher Right = Less Flash I/O]</text>')
    svg.append(f'<text x="24" y="{pad_t + ph/2:.1f}" font-size="13.5" font-weight="600" text-anchor="middle" fill="#0f172a" transform="rotate(-90 24 {pad_t + ph/2:.1f})">Validation Perplexity Change ΔPPL (%)  [Lower = Better]</text>')
    svg.append("</svg>")
    (FIG_DIR / "fig1_pareto_frontier.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def make_fig2_splits(data: dict) -> None:
    w, h = 940, 500
    splits = ["val_prose", "val_math", "val_code", "val_mixed_switch"]
    split_titles = ["Prose (FineWeb-Edu)", "Math (FineMath-3+)", "Code (GitHub-Clean)", "Mixed Switch (128-256t)"]
    arms = [
        ("tiered_baseline_moe", "Tiered Control (α=0)", "#d97706"),
        ("naive_sticky_moe", "Naive Sticky", "#dc2626"),
        ("ssd_native_run2", "SSD-Native Run #2", "#2563eb"),
        ("ssd_native_midpoint", "SSD-Native Midpoint", "#059669"),
    ]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI, Inter, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="48" y="32" font-size="17.5" font-weight="700" fill="#0f172a">Figure 2: Per-Domain Split Breakdown — Quality Change (ΔPPL) &amp; Physical NVMe Traffic Cut</text>',
        f'<text x="48" y="52" font-size="12" fill="#475569">500,000 held-out validation tokens and 4,096 cold Direct-I/O decode tokens per split (2,000,000 val / 16,384 decode total)</text>',
    ]

    # Legend
    lx = 48
    for _, title, col in arms:
        svg.append(f'<rect x="{lx}" y="66" width="13" height="13" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx + 19}" y="77" font-size="12" font-weight="600" fill="#1e293b">{_esc(title)}</text>')
        lx += 210

    # Left panel: Delta PPL (%) [-4 to +9], Right panel: Traffic Cut (%) [0 to 65]
    # Left panel box
    p1_l, p1_t, p1_w, p1_h = 64, 110, 380, 320
    y1_min, y1_max = -3.5, 9.0
    def sy1(v: float) -> float:
        return p1_t + p1_h - (v - y1_min) / (y1_max - y1_min) * p1_h

    svg.append(f'<text x="{p1_l + p1_w/2:.1f}" y="100" font-size="13.5" font-weight="700" text-anchor="middle" fill="#0f172a">(a) Perplexity Delta ΔPPL (%) [≤ +1.0% Gate]</text>')
    for yv in [-2, 0, 1, 2, 4, 6, 8]:
        py = sy1(yv)
        col = "#dc2626" if yv == 1 else ("#64748b" if yv == 0 else "#e2e8f0")
        dash = ' stroke-dasharray="5,3"' if yv == 1 else ""
        svg.append(f'<line x1="{p1_l}" y1="{py:.1f}" x2="{p1_l + p1_w}" y2="{py:.1f}" stroke="{col}" stroke-width="1.2"{dash}/>')
        svg.append(f'<text x="{p1_l - 8}" y="{py + 4:.1f}" font-size="11" text-anchor="end" fill="#334155">{yv:+d}%</text>')

    zero_y1 = sy1(0.0)
    gw = p1_w / len(splits)
    bw = 16
    for si, sp in enumerate(splits):
        gx = p1_l + si * gw + 14
        for ai, (ak, _, col) in enumerate(arms):
            val = data[ak]["splits"][sp]["delta_ppl_pct"]
            bx = gx + ai * (bw + 3)
            by = min(zero_y1, sy1(val))
            bh = max(1.5, abs(sy1(val) - zero_y1))
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}"/>')
        svg.append(f'<text x="{gx + 34:.1f}" y="{p1_t + p1_h + 22}" font-size="11" font-weight="600" text-anchor="middle" fill="#1e293b">{_esc(split_titles[si].split()[0])}</text>')
        svg.append(f'<text x="{gx + 34:.1f}" y="{p1_t + p1_h + 36}" font-size="10" text-anchor="middle" fill="#64748b">{_esc(" ".join(split_titles[si].split()[1:]))}</text>')
    svg.append(f'<rect x="{p1_l}" y="{p1_t}" width="{p1_w}" height="{p1_h}" fill="none" stroke="#334155" stroke-width="1.3"/>')

    # Right panel box: NVMe Traffic Cut (%)
    p2_l, p2_t, p2_w, p2_h = 516, 110, 380, 320
    y2_min, y2_max = 0.0, 62.0
    def sy2(v: float) -> float:
        return p2_t + p2_h - (v - y2_min) / (y2_max - y2_min) * p2_h

    svg.append(f'<text x="{p2_l + p2_w/2:.1f}" y="100" font-size="13.5" font-weight="700" text-anchor="middle" fill="#0f172a">(b) Physical NVMe Traffic Cut (%) [≥30% &amp; ≥50% Gates]</text>')
    for yv in [0, 15, 30, 45, 50, 60]:
        py = sy2(yv)
        col = "#047857" if yv == 50 else ("#16a34a" if yv == 30 else "#e2e8f0")
        dash = ' stroke-dasharray="5,3"' if yv in (30, 50) else ""
        svg.append(f'<line x1="{p2_l}" y1="{py:.1f}" x2="{p2_l + p2_w}" y2="{py:.1f}" stroke="{col}" stroke-width="1.3"{dash}/>')
        svg.append(f'<text x="{p2_l - 8}" y="{py + 4:.1f}" font-size="11" text-anchor="end" fill="#334155">{yv}%</text>')

    for si, sp in enumerate(splits):
        gx = p2_l + si * gw + 14
        for ai, (ak, _, col) in enumerate(arms):
            val = data[ak]["splits"][sp]["traffic_reduction_pct"]
            bx = gx + ai * (bw + 3)
            by = sy2(val)
            bh = p2_t + p2_h - by
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}"/>')
        svg.append(f'<text x="{gx + 34:.1f}" y="{p2_t + p2_h + 22}" font-size="11" font-weight="600" text-anchor="middle" fill="#1e293b">{_esc(split_titles[si].split()[0])}</text>')
        svg.append(f'<text x="{gx + 34:.1f}" y="{p2_t + p2_h + 36}" font-size="10" text-anchor="middle" fill="#64748b">{_esc(" ".join(split_titles[si].split()[1:]))}</text>')
    svg.append(f'<rect x="{p2_l}" y="{p2_t}" width="{p2_w}" height="{p2_h}" fill="none" stroke="#334155" stroke-width="1.3"/>')

    svg.append("</svg>")
    (FIG_DIR / "fig2_split_breakdown.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def make_fig3_cross_drive(data: dict) -> None:
    cd = data["cross_drive"]["results"]
    w, h = 920, 480
    arms = [
        ("baseline_moe", "Baseline MoE\n(34 Top-6)"),
        ("tiered_baseline_moe", "Tiered Control\n(1 Shared + 32 Top-4)"),
        ("workingset_tiered_moe", "Working-Set Only\n(+L_WS, No Lookahead)"),
        ("ssd_native_midpoint", "SSD-Native Midpoint\n(+L_WS + Δ=2 Prefetch)"),
    ]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI, Inter, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="48" y="32" font-size="17.5" font-weight="700" fill="#0f172a">Figure 3: Cross-Drive Hardware Scaling — PCIe Gen 5 (Samsung 9100 PRO) vs. PCIe Gen 4 (WD SN5000)</text>',
        f'<text x="48" y="52" font-size="12" fill="#475569">SSD-Native Midpoint on budget DRAM-less Gen 4 (55.16 tok/s) beats un-regularized MoEs on flagship Gen 5 (39.44 &amp; 46.89 tok/s)</text>',
        '<rect x="48" y="66" width="14" height="14" rx="2" fill="#1d4ed8"/><text x="68" y="78" font-size="12" font-weight="600" fill="#1e293b">PCIe Gen 5 x4 (C: Samsung 9100 PRO)</text>',
        '<rect x="330" y="66" width="14" height="14" rx="2" fill="#0ea5e9"/><text x="350" y="78" font-size="12" font-weight="600" fill="#1e293b">PCIe Gen 4 x4 (D: WD Blue SN5000)</text>',
    ]

    # Panel A: Wall-clock tok/s
    p1_l, p1_t, p1_w, p1_h = 64, 112, 375, 295
    svg.append(f'<text x="{p1_l + p1_w/2:.1f}" y="100" font-size="13.5" font-weight="700" text-anchor="middle" fill="#0f172a">(a) Cold Direct-I/O Throughput (tok/s) [Higher = Faster]</text>')
    for yv in [0, 15, 30, 45, 60, 70]:
        py = p1_t + p1_h - (yv / 70.0) * p1_h
        svg.append(f'<line x1="{p1_l}" y1="{py:.1f}" x2="{p1_l + p1_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{p1_l - 8}" y="{py + 4:.1f}" font-size="11" text-anchor="end" fill="#334155">{yv}</text>')

    gw = p1_w / 4.0
    for i, (ak, lbl) in enumerate(arms):
        g5 = cd["gen5_c"][ak]["aggregate"]["wall_tok_per_sec"]
        g4 = cd["gen4_d"][ak]["aggregate"]["wall_tok_per_sec"]
        gx = p1_l + i * gw + 18
        for j, (val, col) in enumerate([(g5, "#1d4ed8"), (g4, "#0ea5e9")]):
            bx = gx + j * 30
            bh = (val / 70.0) * p1_h
            by = p1_t + p1_h - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="26" height="{bh:.1f}" fill="{col}"/>')
            svg.append(f'<text x="{bx + 13:.1f}" y="{by - 5:.1f}" font-size="10.5" font-weight="700" text-anchor="middle" fill="{col}">{val:.1f}</text>')
        parts = lbl.split("\n")
        svg.append(f'<text x="{gx + 28:.1f}" y="{p1_t + p1_h + 20}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">{_esc(parts[0])}</text>')
        svg.append(f'<text x="{gx + 28:.1f}" y="{p1_t + p1_h + 34}" font-size="9.5" text-anchor="middle" fill="#64748b">{_esc(parts[1])}</text>')
    svg.append(f'<rect x="{p1_l}" y="{p1_t}" width="{p1_w}" height="{p1_h}" fill="none" stroke="#334155" stroke-width="1.3"/>')

    # Panel B: Exposed NVMe I/O Stall Seconds (4,096 tokens)
    p2_l, p2_t, p2_w, p2_h = 508, 112, 375, 295
    svg.append(f'<text x="{p2_l + p2_w/2:.1f}" y="100" font-size="13.5" font-weight="700" text-anchor="middle" fill="#0f172a">(b) Exposed NVMe I/O Stall Time (s / 4k tok) [Lower = Better]</text>')
    for yv in [0, 10, 20, 30, 40, 50, 60]:
        py = p2_t + p2_h - (yv / 60.0) * p2_h
        svg.append(f'<line x1="{p2_l}" y1="{py:.1f}" x2="{p2_l + p2_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{p2_l - 8}" y="{py + 4:.1f}" font-size="11" text-anchor="end" fill="#334155">{yv}s</text>')

    for i, (ak, lbl) in enumerate(arms):
        g5 = cd["gen5_c"][ak]["aggregate"]["exposed_io_stall_ms"] / 1000.0
        g4 = cd["gen4_d"][ak]["aggregate"]["exposed_io_stall_ms"] / 1000.0
        gx = p2_l + i * gw + 18
        for j, (val, col) in enumerate([(g5, "#1d4ed8"), (g4, "#0ea5e9")]):
            bx = gx + j * 30
            bh = (val / 60.0) * p2_h
            by = p2_t + p2_h - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="26" height="{bh:.1f}" fill="{col}"/>')
            svg.append(f'<text x="{bx + 13:.1f}" y="{by - 5:.1f}" font-size="10.5" font-weight="700" text-anchor="middle" fill="{col}">{val:.1f}s</text>')
        parts = lbl.split("\n")
        svg.append(f'<text x="{gx + 28:.1f}" y="{p2_t + p2_h + 20}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">{_esc(parts[0])}</text>')
        svg.append(f'<text x="{gx + 28:.1f}" y="{p2_t + p2_h + 34}" font-size="9.5" text-anchor="middle" fill="#64748b">{_esc(parts[1])}</text>')
    svg.append(f'<rect x="{p2_l}" y="{p2_t}" width="{p2_w}" height="{p2_h}" fill="none" stroke="#334155" stroke-width="1.3"/>')

    svg.append("</svg>")
    (FIG_DIR / "fig3_gen5_vs_gen4_scaling.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_telemetry()
    make_fig1_pareto(data)
    make_fig2_splits(data)
    make_fig3_cross_drive(data)
    print(f"Generated 3 SVG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
