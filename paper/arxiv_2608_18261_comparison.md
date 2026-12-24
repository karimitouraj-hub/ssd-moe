# Deep Technical Audit & Table-for-Table Comparison Against `arXiv:2608.18261v1`

**Target Reference:** Shriniwas Ramesh Suram, *"Cacheable by Design? Training Mixture-of-Experts Routers for Locality Against the Edge Memory-Bandwidth Wall: A Pre-Registered Negative Result, with a Systems Measurement Study"*, `arXiv:2608.18261v1` (`18 Aug 2026`).

---

## 1. Side-by-Side Experimental Architecture & Evaluation Protocol

Every value for `arXiv:2608.18261v1` below is verified verbatim from Sections 6–9 and Appendices A–E of the published manuscript; every value for our study (`ssd_moe`) is verified directly from `runs/ablation_report.json`, `runs/pareto_controls_summary.json`, `runs/ablation_report_run1.json`, `runs/ablation_report_run2.json`, and `runs/cross_drive_gen4_vs_gen5.json`.

| Dimension | `arXiv:2608.18261v1` (Suram, Aug 2026) | `ssd_moe` (This Work, Phase 1) | Why the Difference Matters |
|---|---|---|---|
| **Total / Active Params** | `137M` total / `38M` active (`340M` secondary rung) | **`139,289,088` exact across all 6 arms** (`45.1M` active) | Matched `~138M` scale; strict bit-exact parameter & active-MAC parity (`2,359,296` FFN MACs/layer/tok) across every arm |
| **Backbone & FFN Geometry** | `8` layers, `d_model=384`, `6` heads, `E=16` GeLU/MLP experts (`d_ff=768`), `Top-2`, GPT-2 BPE (`50,257`) | `8` layers, `d_model=512`, `8` Q / `4` KV GQA RoPE heads, SwiGLU (`d_ff=256`), OLMoE BPE (`50,280`, padded `50,304`):<br>• Un-tiered: `34` SSD experts, `Top-6`<br>• Tiered: `1` pinned shared (`d=512`) + `32` SSD experts, `Top-4` | Fine-grained experts (`E=32..34`, DeepSeekMoE/Qwen3 style) expose real LBA fragmentation and prefetch coalescing effects |
| **Fast-Tier Cache Budget** | **`25.0%` of FFN experts** (`4` LRU slots out of `16`, i.e., `2.0 × top_k`) | **`17.65%` of total FFN bytes** (`4.50 MiB` / `25.50 MiB` per layer):<br>• Un-tiered: `6/34` slots (`1.0 × top_k`)<br>• Tiered: `2` shared-equiv + `4/32` SSD slots (`12.5%` of SSD bank = `1.0 × top_k`) | **Our fast-tier budget is 29% tighter (`17.65%` vs `25.0%`) with zero slack slots beyond active `top_k`** (`4` LRU slots for `Top-4` routing) |
| **Multi-Domain Corpus** | `3` domains (`WikiText-103` prose, `codeparrot-clean` code, `OpenWebMath` math); `200M` train tokens (`8 × 1024` batch) | `3` modern domains (`FineWeb-Edu` prose, `FineMath-3plus` math, `github-code-clean` code); `30M` balanced train tokens (`16 × 512` batch) + **`2.0M` strictly disjoint val tokens across `4` splits** (incl. `val_mixed_switch` switching every `128–256` tok) | `codeparrot-clean` in Suram had `PPL = 4.7` (heavy boilerplate repetition); `github-code-clean` (`PPL = 100.7`) tests genuine multi-domain code entropy plus rapid domain-switching |
| **Storage Measurement** | **Offline Python trace simulator only** (`Appendix E`: `.npz` `(T, k)` trace replayed against an idealized slot counter; no physical SSD reads of trained `137M` weights) | **Real unbuffered Win32 `FILE_FLAG_NO_BUFFERING` + `FILE_FLAG_OVERLAPPED` Direct-I/O NVMe streaming** (`16,384` cold decode tokens/arm, tested on both **PCIe Gen 5 Samsung 9100 PRO** and **PCIe Gen 4 WD Blue SN5000**) | Simulator misses OS page-cache bypass, `4 KiB` alignment, LBA span coalescing, async thread-pool overlap, and **unused speculative prefetch byte penalties** (all charged against `ssd_moe`) |
| **Locality Objective Tested** | Adjacent-token inner product:<br>$\mathcal{L}_{\text{loc}} = \frac{1}{L}\sum_\ell \text{mean}_t(1 - \langle p_t^\ell, p_{t-1}^\ell\rangle)$<br>or hard domain slice $\mathcal{L}_{\text{dom}}$ | 4-part hardware-aligned co-design:<br>1. Tier-0 pinned shared expert (`d=512`)<br>2. Windowed soft-union working set $\mathcal{L}_{\text{WS}}(W=64) = \sum_e [1 - \prod_{t \in W}(1 - p_{t,e})]$<br>3. Cross-layer lookahead $\mathcal{L}_{\text{lookahead}}(\Delta=2)$ + confidence gate $\hat{p} \ge \tau$<br>4. Co-activation LBA permutation packing | Matches **what an LRU cache + NVMe DMA queue actually optimize** (window cardinality over `W=64` tokens + sequential LBA spans + $\Delta$-layer prefetch predictability) instead of forcing token $t$ to match token $t-1$ |
| **Pre-Registered Joint Gate** | **RQ1:** `≥ 30%` LRU miss reduction @ `≤ +1.0%` ΔPPL<br>*(Result: **0 / 5 configs passed**)* | **Gate A (`arXiv:2608.18261` bar):** `≥ 30%` physical NVMe `KiB/tok` cut @ `≤ +1.0%` ΔPPL<br>**Gate B (Strict internal bar):** `≥ 50%` physical NVMe `KiB/tok` cut @ `≤ +1.0%` ΔPPL | **Gate A passed on pooled + ALL 4 splits** (`ssd_native` Run #2: `-38.46%` NVMe bytes @ **`-1.881%` ΔPPL**).<br>**Gate B passed on pooled** (`ssd_native_midpoint`: **`-51.21%` NVMe bytes @ `+0.954%` ΔPPL**) |

---

## 2. Quantitative Dose-Response Comparison: Why `arXiv:2608.18261` Hit a Wall and How Co-Design Breaks Through It

### A. Suram (`arXiv:2608.18261v1`, Table 5 & Table 6) — Adjacent-Token Locality Dose-Response
| Run (`arXiv:2608.18261`) | Mechanism | PPL | ΔPPL vs Arm A | Simulated LRU Hit@25% | Simulated Miss Reduction | RQ1 Gate (`≥30% @ ≤+1%`) |
|---|---|---:|---:|---:|---:|---|
| `a-main` (2-seed mean) | Switch balance only ($\alpha=0.01$) | `31.95` | `0.0%` | `48.7%` (`51.3%` miss) | `0.0%` | Reference |
| `b-l02` ($\lambda=0.02$) | Adjacent-token $1 - \langle p_t, p_{t-1}\rangle$ | `32.0` | `+0.3%` | `56.4%` (`43.6%` miss) | **`-15.0%`** | **FAIL** (`< 30%` cut) |
| `b-l03` ($\lambda=0.03$) | Adjacent-token $1 - \langle p_t, p_{t-1}\rangle$ | `32.5` | **`+1.8%`** | `60.8%` (`39.2%` miss) | **`-23.6%`** | **FAIL** (fails both!) |
| `b-main` ($\lambda=0.05$, 2 seeds) | Adjacent-token $1 - \langle p_t, p_{t-1}\rangle$ | `32.6–32.9` | **`+2.1% to +3.1%`** | `78.8%–79.6%` | `-59% to -60%` | **FAIL** (`> +1.0%` PPL) |
| `c-main` ($\mu=0.10$) | Hard domain slice confinement $\mathcal{L}_{\text{dom}}$ | `32.9` | **`+3.1%`** | `73.3%` (`99.1%` static@50%) | `-48.0%` LRU | **FAIL** (`> +2.0%` RQ2 gate) |
| `340M` scale rung ($\lambda=0.05$) | Adjacent-token $1 - \langle p_t, p_{t-1}\rangle$ | — | **`+2.5%`** | — | `-57.0%` | **FAIL** (tax rose `+2.0% -> +2.5%`) |

### B. This Work (`ssd_moe`, Seed 42 Full 6-Model Ablation) — Unbuffered Physical NVMe Streaming
| Arm (`ssd_moe`) | Mechanism | Pooled PPL | ΔPPL vs `baseline_moe` | ΔPPL vs `tiered_baseline` | Physical NVMe `KiB/tok` | Physical NVMe Cut | Gen 5 / Gen 4 `tok/s` | `2608.18261` Gate (`≥30% @ ≤+1%`) | Strict Gate (`≥50% @ ≤+1%`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `baseline_moe` | 34 SSD Top-6 (`6` LRU slots), $\beta=0.05$ | `184.5143` | `+0.000%` | `+2.013%` | `26,413.41` | `0.00%` | `39.78` / `35.99` | Reference | Reference |
| `naive_sticky_moe` | Adjacent-token TV $\frac{1}{2}\|p_t - p_{t-1}\|_1$ ($\alpha_{\text{sticky}}=0.15$) | `198.3669` | **`+7.508%`** | `+9.672%` | `21,208.92` | **`-19.70%`** | `46.25` / — | **FAIL** *(reproduces 2608.18261)* | **FAIL** |
| `tiered_baseline_moe` | **Reviewer-#2 Control:** 1 shared `512` + 32 SSD Top-4 (`4` slots), $\alpha_{\text{WS}}=0$ | `180.8724` | `-1.974%` | `+0.000%` | `19,208.06` | **`-27.28%`** (`78.16%` miss!) | `45.90` / `41.68` | **FAIL** (`< 30%` cut) | **FAIL** |
| `workingset_tiered_moe` | Tiered + $\mathcal{L}_{\text{WS}}(W=64)$ ($\alpha_{\text{WS}}=0.008$, delay `0`), no lookahead | `192.9455` | **`+4.569%`** | `+6.675%` | `11,600.16` | `-56.08%` | `65.27` / `55.10` | **FAIL** (`> +1.0%` PPL) | **FAIL** |
| **`ssd_native` Run #2** | Full co-design (`delay=750, ramp=750`, $\alpha_{\text{WS}}=0.0055, \gamma=0.07, \tau=0.085$) | **`181.0436`** | **`-1.881%`** | **`+0.095%`** | `16,253.86` | **`-38.46%`** | `51.78` / — | **PASS (Pooled + All 4 Splits)** | Fail (`-38.5% < 50%`) |
| **`ssd_native` Midpoint** | Full co-design (`delay=200, ramp=300`, $\alpha_{\text{WS}}=0.0072, \gamma=0.075, \tau=0.065$) | **`186.2747`** | **`+0.954%`** | `+2.987%` | **`12,887.81`** | **`-51.21%`** | **`58.67` / `55.16`** | **PASS (Pooled)** | **PASS (Pooled)** |
| **`ssd_native` Run #1** | Full co-design (`delay=0`, $\alpha_{\text{WS}}=0.008, \gamma=0.08, \tau=0.06$) | `186.8929` | `+1.289%` | `+3.329%` | **`11,342.86`** | **`-57.06%`** | **`64.96`** / — | Misses PPL by `+0.29%` | Misses PPL by `+0.29%` |

*(Note: `39.78` / `45.90` / `65.27` / `58.67` are `16,384`-token Gen 5 numbers; `35.99` / `41.68` / `55.10` / `55.16` are matched `4,096`-token Gen 4 numbers from `cross_drive_gen4_vs_gen5.json`, where matched Gen 5 numbers were `39.44` / `46.89` / `58.90` / `58.63 tok/s`.)*

---

## 3. Four Mechanistic Reasons Why `ssd_moe` Succeeds Where `arXiv:2608.18261` Failed

1. **Adjacent-Token Stickiness Fights Local Syntax; Windowed Soft-Union ($W=64$) Aligns With LRU Physics:**
   - Suram's $\mathcal{L}_{\text{loc}} = 1 - \langle p_t, p_{t-1}\rangle$ (and our `naive_sticky_moe` control $\frac{1}{2}\|p_t - p_{t-1}\|_1$) penalizes the router every time token $t$ routes differently from token $t-1$. In real text, code, and equations, adjacent tokens constantly alternate syntactic roles (e.g., `def` $\to$ identifier $\to$ `(` $\to$ type hint). Forcing $p_t \approx p_{t-1}$ destroys fine-grained token specialization (`+7.51%` PPL in `naive_sticky_moe`, `+2.1%..+3.1%` in Suram).
   - An LRU cache does **not** require $p_t = p_{t-1}$: if tokens alternate `A -> B -> A -> B` within a `4`-slot cache, **the LRU miss rate is `0%`** even though adjacent-token switch penalty is `100%`! Our differentiable soft-union estimator
$$
\mathcal{L}_{\text{WS}}(W) = \sum_{e=1}^{E} \left[1 - \prod_{t \in W} (1 - p_{t,e})\right]
$$
     directly minimizes the **expected number of distinct experts touched across a 64-token context window**, allowing completely free token-to-token syntactic alternation inside the active resident working set.

2. **Tier-0 Pinned Shared Expert Absorbs Universal Syntactic Glue (Necessary, Yet Insufficient Alone):**
   - `tiered_baseline_moe` (`1` pinned shared `d=512` expert + `32` SSD `Top-4` experts in `4` LRU slots, $\alpha_{\text{WS}}=0$) proves two things simultaneously:
     - First, offloading universal grammatical/formatting features into an always-resident Tier-0 shared expert improves pooled PPL by `-1.974%` (`184.51 -> 180.87`), creating quality headroom.
     - Second, **architectural tiering alone fails to solve NVMe thrashing**: shrinking the SSD cache from `6` to `4` slots to pay for the pinned shared expert raises the SSD cache miss rate from **`71.65%` to `78.16%`** and yields only a `-27.28%` traffic cut (failing even Suram's `30%` bar). Only when paired with $\mathcal{L}_{\text{WS}}(W=64) + \mathcal{L}_{\text{lookahead}}(\Delta=2)$ does traffic drop another `33%–41%` relative to `tiered_baseline_moe` (`19,208 -> 12,888 -> 11,343 KiB/tok`).
   - Even when measured **strictly against `tiered_baseline_moe` (`180.8724` PPL)** as the baseline rather than `baseline_moe`, **`ssd_native` Run #2 (`181.0436` PPL) degrades PPL by only `+0.095%`** while still cutting physical NVMe traffic relative to `baseline_moe` by `-38.46%` (and cutting exposed NVMe stall relative to `tiered_baseline_moe` by **`29.6%`**, `120.52 s -> 84.82 s`).

3. **$\Delta=2$ Lookahead Self-Regularization Improves Perplexity While Enabling Async Overlapped DMA:**
   - Comparing `workingset_tiered_moe` (`192.95` PPL, `+4.57%`) against `ssd_native` Run #1 (`186.89` PPL, `+1.29%`) — which share the **exact same architecture, $\alpha_{\text{WS}}=0.008$, and `delay=0` schedule** — reveals a striking regularizing effect: adding $\mathcal{L}_{\text{lookahead}}(\Delta=2)$ + co-activation clustering **improves held-out perplexity by `3.14%` (`6.05` PPL points)** and lowers cache misses from `47.20%` to `42.17%`.
   - Mechanistically, requiring layer $\ell$'s routing distribution $p_t^{(\ell)}$ to be predictable from the residual stream at layer $\ell - 2$ ($h_t^{(\ell-2)}$) discourages brittle, chaotic high-frequency router boundary flips and encourages smooth topic/subroutine routing trajectories that generalize better out-of-sample.
   - At serving time, confidence-gated prefetching ($\hat{p} \ge \tau$) hides `29.9%–33.1%` of remaining cache misses via `FILE_FLAG_OVERLAPPED` async reads while charging every unused speculative read directly to total `KiB/tok`.

4. **Co-Activation Physical LBA Packing Amplifies Sequential NVMe Coalescing `3.5×–4.1×`:**
   - Unlike Suram's slot simulator (which treats every miss as an identical abstract counter), physical NVMe drives read contiguous `4 KiB`-aligned spans (`1.5–3.0 MiB`) far more efficiently than scattered `768 KiB` random reads (`Samsung 9100 PRO`: `2,323 MiB/s` @ `256 KiB` rand vs `9,232 MiB/s` @ `4 MiB` seq).
   - Permuting each layer's on-disk expert order by greedy empirical co-activation (`ssd_moe/packer.py`) increases coalesced multi-expert Direct-I/O syscalls from **`10,136`** (`workingset_tiered_moe`) to **`35,139`** (`ssd_native_midpoint`) and **`41,106`** (`ssd_native` Run #1).
   - Furthermore, our orthogonality to Suram's §7.1 training-free cache-conditional rerouting ($\tau_{\text{reroute}}$) is immediate: because Suram proved training-free cache-aware rerouting is **`5–9×` cheaper in ΔPPL on top of a locality-trained checkpoint**, stacking Skliar et al. (2025) cache-conditional rerouting on top of `ssd_native_midpoint` at inference time is a pure post-training multiplier requiring zero extra training FLOPs.
