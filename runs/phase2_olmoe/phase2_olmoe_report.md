# Phase 2 Complete Report: Retrofitting Pretrained `OLMoE-1B-7B` (`6.9B`, `5T` Tokens) for Direct-I/O NVMe Streaming

- **Model:** `allenai/OLMoE-1B-7B-0924` (`6.92B` total / `1.3B` active, `16` layers, `64` experts `Top-8`, `12.00 GiB` BF16 expert bank = `12.00 MiB`/expert)
- **Backend:** Zero-Copy CUDA-Pinned Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on `C:` (`Samsung 9100 PRO` PCIe Gen 5)
- **Sidecar Calibration (`300` steps = `31.2s`, `0%` weight surgery):** `Precision@0.60 = 97.6%`, `Recall@0.60 = 0.8%`

## Complete 3-Paradigm Comparison on Physical Direct-I/O NVMe (`8/64 = 12.5%` & `16/64 = 25.0%` Cache Budgets)

| Budget | Paradigm / Mode | ΔPPL vs Pretrained | `MiB/tok` Read | NVMe Cut | Miss (%) | Hide (%) | Coalesced | Stall (s) | Physical `tok/s` | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8/64 (`12.5%`, `1.5 GiB`) | 1. Pretrained Baseline (`τ=0`) | +0.000% | 868.82 | **+0.00%** | 56.56% | 0.00% | 4,572 | 106.02 | **7.74** | **1.00x** |
| 8/64 (`12.5%`, `1.5 GiB`) | 2. Pretrained + `τ=0.35` *(Naive Reroute Only)* | +0.461% | 660.20 | **+24.01%** | 42.98% | 0.00% | 2,725 | 79.46 | **9.29** | **1.20x** |
| 8/64 (`12.5%`, `1.5 GiB`) | 3. **Zero-Surgery Sidecar (`LBA Pack + Δ=2`, `τ=0`)** | +0.000% | 869.46 | **-0.07%** | 56.56% | 0.66% | 11,610 | 101.25 | **8.00** | **1.03x** |
| 8/64 (`12.5%`, `1.5 GiB`) | 4. **Zero-Surgery Sidecar (`+ τ=0.35`)** | +0.461% | 661.10 | **+23.91%** | 43.02% | 0.88% | 8,633 | 77.28 | **9.83** | **1.27x** |
| 8/64 (`12.5%`, `1.5 GiB`) | 5. **Zero-Surgery Sidecar (`+ τ=0.45`, PASS `≥30% @ ≤+1%`)** | +0.940% | 593.55 | **+31.68%** | 38.63% | 0.92% | 7,660 | 69.57 | **10.66** | **1.38x** |
| 8/64 (`12.5%`, `1.5 GiB`) | 6. Frozen-FFN Router Distilled (`τ=0`) | +0.843% | 809.00 | **+6.88%** | 52.67% | 0.00% | 10,407 | 95.52 | **8.17** | **1.06x** |
| 8/64 (`12.5%`, `1.5 GiB`) | 7. Frozen-FFN Router Distilled (`+ Δ=2 + τ=0.35`) | +1.449% | 615.67 | **+29.14%** | 39.72% | 9.31% | 7,239 | 68.48 | **10.63** | **1.37x** |
| 16/64 (`25.0%`, `3.0 GiB`) | 1. Pretrained Baseline (`τ=0`) | +0.000% | 601.70 | **+0.00%** | 39.17% | 0.00% | 2,415 | 73.64 | **10.30** | **1.00x** |
| 16/64 (`25.0%`, `3.0 GiB`) | 2. Pretrained + `τ=0.35` *(Naive Reroute Only)* | +0.501% | 391.12 | **+35.00%** | 25.46% | 0.00% | 1,150 | 47.09 | **13.76** | **1.34x** |
| 16/64 (`25.0%`, `3.0 GiB`) | 3. **Zero-Surgery Sidecar (`LBA Pack + Δ=2`, `τ=0`)** | +0.000% | 602.19 | **-0.08%** | 39.17% | 0.86% | 7,030 | 70.74 | **10.40** | **1.01x** |
| 16/64 (`25.0%`, `3.0 GiB`) | 4. **Zero-Surgery Sidecar (`+ τ=0.35`, PASS `≥35% @ ≤+1%`)** | +0.501% | 391.95 | **+34.86%** | 25.50% | 1.26% | 4,509 | 46.10 | **14.00** | **1.36x** |
| 16/64 (`25.0%`, `3.0 GiB`) | 5. **Zero-Surgery Sidecar (`+ τ=0.45`)** | +1.149% | 333.64 | **+44.55%** | 21.71% | 1.43% | 3,810 | 39.23 | **15.62** | **1.52x** |
| 16/64 (`25.0%`, `3.0 GiB`) | 6. Frozen-FFN Router Distilled (`τ=0`) | +0.843% | 529.42 | **+12.01%** | 34.47% | 0.00% | 5,914 | 63.36 | **11.77** | **1.14x** |
| 16/64 (`25.0%`, `3.0 GiB`) | 7. Frozen-FFN Router Distilled (`+ Δ=2 + τ=0.35`) | +1.599% | 347.80 | **+42.20%** | 22.46% | 7.51% | 3,710 | 39.59 | **15.41** | **1.50x** |
