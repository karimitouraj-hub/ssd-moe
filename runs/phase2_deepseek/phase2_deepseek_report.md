# Phase 2B Complete Report: True Out-of-16GB-VRAM `DeepSeek-V2-Lite` (`15.7B`, `31.41 GB` BF16) on Direct-I/O NVMe

- **Architecture:** `27` layers (`1` dense + `26` MoE layers with Multi-head Latent Attention `MLA`, **`2` Native Pinned Shared Experts `d_shared=2816`**, and `64` Routed Experts `Top-6`)
- **Out-of-VRAM Footprint:** `31.41 GB` BF16 model (`26.8125 GiB` expert store on `C:` Samsung 9100 PRO Gen 5 = `1,664 × 16.50 MiB`); **Distilled end-to-end inside `10.80 GiB` GPU VRAM** (`3,407,872` router params in `820.8s`); **Streamed in `4.95 GiB` (`6/64` slots) & `9.14 GiB` (`16/64` slots) VRAM!**
- **Held-Out Multi-Domain PPL (`65,536` tokens, `102,400` vocab):** Pretrained = **`5.6159`** -> Frozen-FFN Distilled (`τ=0`) = **`5.6402` (`+0.433%`)**

## Complete 3-Paradigm Physical Direct-I/O NVMe Matrix (`C:` Samsung 9100 PRO Gen 5)

| Budget (Total VRAM) | Paradigm / Mode | ΔPPL vs Pretrained | `MiB/tok` Read | NVMe Cut | Miss (%) | Coalesced | Stall (s) | Physical `tok/s` | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6/64 (`9.4%`, `4.95 GiB`) | 1. Pretrained `DeepSeek-15.7B` (`τ=0`) | +0.000% | 1,858.70 | **+0.00%** | 72.21% | 2,433 | 89.18 | **3.44** | **1.00x** |
| 6/64 (`9.4%`, `4.95 GiB`) | 2. Pretrained + `τ=0.35` *(Naive Reroute)* | +0.150% | 1,543.78 | **+16.94%** | 59.98% | 1,708 | 73.96 | **4.03** | **1.17x** |
| 6/64 (`9.4%`, `4.95 GiB`) | 3. **Zero-Surgery Sidecar (`LBA + Δ=2`, `τ=0`)** | +0.000% | 1,881.52 | **-1.23%** | 72.21% | 5,790 | 103.29 | **2.98** | **0.87x** |
| 6/64 (`9.4%`, `4.95 GiB`) | 4. **Zero-Surgery Sidecar (`+ τ=0.35`)** | +0.150% | 1,566.68 | **+15.71%** | 60.50% | 4,690 | 95.36 | **3.19** | **0.93x** |
| 6/64 (`9.4%`, `4.95 GiB`) | 5. **Zero-Surgery Sidecar (`+ τ=0.45`)** | +0.253% | 1,456.12 | **+21.66%** | 56.30% | 4,329 | 95.47 | **3.18** | **0.92x** |
| 6/64 (`9.4%`, `4.95 GiB`) | 6. **Frozen-FFN Router Distilled (`τ=0`)** | +0.433% | 1,722.19 | **+7.34%** | 66.91% | 5,608 | 66.00 | **4.48** | **1.30x** |
| 6/64 (`9.4%`, `4.95 GiB`) | 7. **Frozen-FFN Router Distilled (`+ Δ=2 + τ=0.35`)** | +0.558% | 1,452.86 | **+21.83%** | 55.65% | 4,230 | 53.12 | **5.18** | **1.50x** |
| 16/64 (`25.0%`, `9.14 GiB`) | 1. Pretrained `DeepSeek-15.7B` (`τ=0`) | +0.000% | 1,338.86 | **+0.00%** | 52.01% | 1,323 | 64.52 | **4.40** | **1.00x** |
| 16/64 (`25.0%`, `9.14 GiB`) | 2. Pretrained + `τ=0.35` *(Naive Reroute)* | +0.221% | 945.57 | **+29.38%** | 36.74% | 694 | 45.54 | **5.62** | **1.28x** |
| 16/64 (`25.0%`, `9.14 GiB`) | 3. **Zero-Surgery Sidecar (`LBA + Δ=2`, `τ=0`)** | +0.000% | 1,356.61 | **-1.33%** | 52.01% | 3,574 | 95.51 | **3.22** | **0.73x** |
| 16/64 (`25.0%`, `9.14 GiB`) | 4. **Zero-Surgery Sidecar (`+ τ=0.35`)** | +0.221% | 968.82 | **+27.64%** | 37.31% | 2,491 | 74.60 | **3.87** | **0.88x** |
| 16/64 (`25.0%`, `9.14 GiB`) | 5. **Zero-Surgery Sidecar (`+ τ=0.45`)** | +0.442% | 846.79 | **+36.75%** | 32.64% | 2,149 | 62.13 | **4.46** | **1.01x** |
| 16/64 (`25.0%`, `9.14 GiB`) | 6. **Frozen-FFN Router Distilled (`τ=0`)** | +0.433% | 1,175.07 | **+12.23%** | 45.65% | 3,218 | 50.68 | **4.69** | **1.07x** |
| 16/64 (`25.0%`, `9.14 GiB`) | 7. **Frozen-FFN Router Distilled (`+ Δ=2 + τ=0.35`)** | +0.793% | 848.72 | **+36.61%** | 32.61% | 2,119 | 32.99 | **5.60** | **1.27x** |
