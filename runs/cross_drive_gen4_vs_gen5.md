# Cross-Drive Physical Direct-I/O Scaling: PCIe Gen 5 (`C:`) vs PCIe Gen 4 (`D:`)

- **Backend:** `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on `NVIDIA GeForce RTX 5080`
- **Gen 5 Drive (`C:`):** Samsung 9100 PRO 1TB (PCIe 5.0 x4)
- **Gen 4 Drive (`D:`):** WD Blue SN5000 2TB (PCIe 4.0 x4)
- **Protocol:** `2` cold contexts/split × `512` tokens × `4` splits = `4096` decode tokens/arm/drive

## Aggregate Physical Performance Across Drives

| Arm | Drive | KiB/tok | Traffic Cut (%) | Miss (%) | Hide (%) | Ready Hits | Exposed Stall (s) | ms/tok | tok/s | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_moe` | Gen 5 (`C:` 9100 PRO) | 26,178.56 | +0.00% | 71.01% | 0.00% | 0 | 41.43 | 25.357 | **39.44** | **1.00x** |
| `tiered_baseline_moe` | Gen 5 (`C:` 9100 PRO) | 19,033.12 | +27.29% | 77.45% | 0.00% | 0 | 30.05 | 21.325 | **46.89** | **1.19x** |
| `workingset_tiered_moe` | Gen 5 (`C:` 9100 PRO) | 11,496.19 | +56.09% | 46.78% | 0.00% | 0 | 18.87 | 16.979 | **58.90** | **1.49x** |
| `ssd_native_midpoint` | Gen 5 (`C:` 9100 PRO) | 12,686.81 | +51.54% | 47.44% | 29.38% | 18,268 | 12.88 | 17.055 | **58.63** | **1.49x** |
| `baseline_moe` | Gen 4 (`D:` SN5000) | 26,178.56 | +0.00% | 71.01% | 0.00% | 0 | 53.17 | 27.782 | **35.99** | **1.00x** |
| `tiered_baseline_moe` | Gen 4 (`D:` SN5000) | 19,033.12 | +27.29% | 77.45% | 0.00% | 0 | 39.17 | 23.994 | **41.68** | **1.16x** |
| `workingset_tiered_moe` | Gen 4 (`D:` SN5000) | 11,496.19 | +56.09% | 46.78% | 0.00% | 0 | 24.01 | 18.149 | **55.10** | **1.53x** |
| `ssd_native_midpoint` | Gen 4 (`D:` SN5000) | 12,686.81 | +51.54% | 47.44% | 29.38% | 18,268 | 17.46 | 18.128 | **55.16** | **1.53x** |

## Gen 5 -> Gen 4 Penalty & Resilience Comparison

| Arm | Gen 5 `tok/s` | Gen 4 `tok/s` | Gen 4 Throughput Retention (%) | Gen 5 Exposed Stall (s) | Gen 4 Exposed Stall (s) | Extra Stall Added by Gen 4 (s) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_moe` | 39.44 | 35.99 | **91.3%** | 41.43 | 53.17 | +11.74 |
| `tiered_baseline_moe` | 46.89 | 41.68 | **88.9%** | 30.05 | 39.17 | +9.12 |
| `workingset_tiered_moe` | 58.90 | 55.10 | **93.6%** | 18.87 | 24.01 | +5.15 |
| `ssd_native_midpoint` | 58.63 | 55.16 | **94.1%** | 12.88 | 17.46 | +4.57 |
