# Flash-Resident by Design (`ssd_moe`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25641515.svg)](https://doi.org/10.5281/zenodo.25641515)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Co-Designing Mixture-of-Experts Architectures, Working-Set Objectives, and Zero-Copy Direct-I/O Streaming Across `139M`–`15.7B` Scales**

**Author:** Touraj Karimi (Independent Researcher · `karimitouraj@gmail.com` · ORCID: [`0009-0000-1745-7857`](https://orcid.org/0009-0000-1745-7857))  
**DOI:** [`10.5281/zenodo.25641515`](https://doi.org/10.5281/zenodo.25641515) (`https://zenodo.org/records/25641515`)  
**License:** Apache-2.0 (`LICENSE`)  
**Preprint Manuscript:** [`paper/arxiv_submission/main.pdf`](paper/arxiv_submission/main.pdf) · [`paper/paper_draft.html`](paper/paper_draft.html) · [`paper/arxiv_2608_18261_comparison.html`](paper/arxiv_2608_18261_comparison.html)

---

## Overview

Autoregressive single-stream decoding of sparse Mixture-of-Experts (MoE) transformers on consumer and edge hardware is governed by physical NVMe flash bandwidth when expert banks overflow fast VRAM. A recent pre-registered benchmark (*Cacheable by Design?*, Suram, `arXiv:2608.18261`, August 2026) evaluated adjacent-token router stickiness and domain-slice confinement on `137M` and `340M` MoEs and reported a uniform negative result (`0/5` runs cleared a joint `>= 30%` simulated LRU miss reduction at `<= +1.0%` validation perplexity cost), flagging `>= 1B` compute-optimal validation as an open problem.

`ssd_moe` resolves that negative result across a **`113x` (`139.3M` -> `6.9B` -> `15.7B`) model ladder** evaluated on a **real Zero-Copy CUDA-Pinned Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` Direct-I/O NVMe streaming engine** (`39 / 39` unit tests passing, charging every unused speculative prefetch byte to total physical traffic):

1. **Controlled `139,289,088`-Parameter Causal Ablation (Strict Iso-Param / Iso-FLOP / Iso-VRAM, 3-Seed Verified):**
   - Replaces adjacent-token penalties with **Tier-0 Pinned Shared Expert + Random-Phase Differentiable Soft-Union Working Set `L_WS(W=64)` + Bidirectional `Delta=2` Cross-Layer Lookahead `L_lookahead` + Greedy Co-Activation LBA Packing**.
   - Clears `arXiv:2608.18261`'s `>= 30% @ <= +1.0%` gate across all 4 domain splits (`Run #2`: **`-38.46%` NVMe bytes @ `-1.881%` DeltaPPL**) and clears our stricter **`>= 50%` physical NVMe byte cut @ `<= +1.0%` PPL gate** across 3 seeds (`Midpoint`: **`-51.43% +- 0.41%` NVMe cut @ `-0.969% +- 4.960%` paired DeltaPPL**, `1.45x` PCIe Gen 5 speedup).
   - **Budget PCIe Gen 4 Beats Flagship PCIe Gen 5:** `ssd_native_midpoint` on a budget DRAM-less PCIe Gen 4 drive (`WD Blue SN5000`, **`55.16 tok/s`**) outperforms un-regularized `baseline_moe` (`39.44 tok/s`, **`1.40x`**) and `tiered_baseline_moe` (`46.89 tok/s`, **`1.18x`**) running on flagship PCIe Gen 5 (`Samsung 9100 PRO`).
   - **`13x` Cheaper Runtime Cache-Conditional Rerouting:** Sweeping `tau_reroute in [0, 0.70]` incurs only **`+0.101%` marginal PPL** on `ssd_native_midpoint` vs. `+1.27%`–`+1.34%` on un-regularized controls, reaching **`-64.75%` to `-68.08%` physical NVMe traffic reduction** (`-79.2%` exposed stall reduction).
2. **Pretrained `6.9B` `OLMoE-1B-7B` (`5T` Tokens, `0` Shared Experts, `12.00 GiB` BF16 Expert Store):**
   - **Exact `tau=0` Routing:** Frozen-FFN Self-Teacher KL Router Distillation (`0.061%` params, `7.1 min`) holds `< +1.0%` DeltaPPL across all 4 domain splits (`+0.843%` pooled, `-12.01%` traffic cut, `2.45x` LBA coalescing, `1.14x` speedup).
   - **Zero-Surgery Sidecar Co-Design (`0%` Weight Change):** `31s` LBA co-activation packing + `Delta=2` sidecars + cooperative `tau`-rerouting clears `>= 30% @ <= +1.0%` at both **`2.39 GiB` total VRAM (`8/64` slots: `-31.68%` cut @ `+0.940%` DeltaPPL, `10.66 tok/s` [`1.38x`])** and **`3.89 GiB` VRAM (`16/64` slots: `-34.86%` cut @ `+0.501%` DeltaPPL, `14.00 tok/s` [`1.36x`]**; `15.62 tok/s` [`1.52x`] at `+1.15%` DeltaPPL).
3. **True Out-of-`16GB`-VRAM `15.7B` `DeepSeek-V2-Lite` (`31.41 GB` BF16, MLA + `2` Native Shared Experts, `26.81 GiB` Expert Store):**
   - Layer-streamed exact `102,400`-vocab KL autograd (`_StreamedExpertFunction`) distills all `26` MoE routers inside **`10.80 GiB` peak `RTX 5080` VRAM**.
   - Native Tier-0 Shared Experts **halve the frozen-router distillation PPL tax (`+0.433%`)** and amplify `Delta=2` lookahead recall **`26x` (`87.9%` precision @ `21.0%` recall)**, allowing **Frozen-FFN Distilled + `Delta=2` + `tau=0.35`** to stay **strictly under `<= +1.0%` DeltaPPL** at both **`4.95 GiB` total VRAM (`6/64` slots: `+0.558%` DeltaPPL, `-40.4%` flash stall, `3.44 -> 5.18 tok/s` [`1.50x`])** and **`9.14 GiB` total VRAM (`16/64` slots: `+0.793%` DeltaPPL, `-36.61%` NVMe cut, `-48.9%` flash stall [`64.52s -> 32.99s`])**.

---

## Summary Results

![Figure 1: Phase 1 Physical Direct-I/O NVMe Pareto Frontier](paper/figures/fig1_pareto_frontier.svg)

![Figure 5: Multi-Billion Pretrained MoE Scaling on Zero-Copy Pinned Direct-I/O NVMe](paper/figures/fig5_multiscale_pretrained.svg)

---

## Repository Structure

| Path | Description |
|---|---|
| `ssd_moe/direct_io.py` | Win32 `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED` & Linux `O_DIRECT` reader/writer + Zero-Copy CUDA-pinned `read_into_ptr` |
| `ssd_moe/nvme_engine.py` | Per-layer LRU GPU expert cache, async `Delta=2` prefetch worker pool, LBA span coalescing, and cooperative `tau`-rerouting |
| `ssd_moe/losses.py` | Collapse-proof Switch balance, random-phase differentiable soft-union `L_WS(W)`, scale-invariant Top-`k` z-margin mask, and bidirectional `L_lookahead` |
| `ssd_moe/model.py` | Strict iso-parameter (`139,289,088`), iso-FLOP, iso-VRAM Phase 1 GQA MoE transformer arms |
| `ssd_moe/olmoe.py` | Zero-Copy Direct-I/O streaming & self-teacher exact KL router distillation for `6.9B` `allenai/OLMoE-1B-7B-0924` |
| `ssd_moe/deepseek.py` | Out-of-VRAM layer-streamed KL autograd (`10.80 GiB` peak VRAM) & Direct-I/O streaming (`4.95 GiB` VRAM) for `15.7B` `deepseek-ai/DeepSeek-V2-Lite` |
| `ssd_moe/packer.py` | Empirical co-activation matrix tracking & greedy maximum-weight LBA disk permutation packer |
| `scripts/` | End-to-end data packing, Phase 1 ablation, 3-seed study, Gen 4 vs. Gen 5 cross-drive test, 20-point `tau`-reroute sweep, and Phase 2 `OLMoE` & `DeepSeek` pipelines |
| `tests/` | `39` unit and CUDA parity tests covering Direct-I/O alignment, losses, LBA packing, `OLMoE`, and `DeepSeek-V2-Lite` |
| `runs/` | Primary JSON & Markdown experimental telemetry reports across all phases |
| `paper/` | Vector `.svg` figure generator (`make_figures.py`), standalone HTML builder (`build_html.py`), and arXiv LaTeX package (`paper/arxiv_submission/`) |

---

## Quick Verification & Reproduction

All commands use the project virtual environment (`Python 3.13`, `PyTorch 2.12+cu130` CUDA BF16):

```powershell
# 1. Run full 39-test verification suite (~11s)
.\.venv\Scripts\python.exe -m pytest -q

# 2. Quick end-to-end CPU/CUDA smoke check
.\.venv\Scripts\python.exe scripts/prepare_data.py --smoke
.\.venv\Scripts\python.exe scripts/run_ablation.py --preset micro_smoke

# 3. Phase 1 full 139.3M controlled ablation, 3-seed verification, cross-drive & tau-reroute sweeps
.\.venv\Scripts\python.exe scripts/prepare_data.py --tokens-per-domain 10000000
.\.venv\Scripts\python.exe scripts/run_ablation.py --preset full_ablation --random-phase
.\.venv\Scripts\python.exe scripts/run_controls_and_midpoint.py
.\.venv\Scripts\python.exe scripts/run_multiseed.py
.\.venv\Scripts\python.exe scripts/run_cross_drive_bench.py
.\.venv\Scripts\python.exe scripts/run_reroute_sweep.py

# 4. Phase 2A: 6.9B OLMoE-1B-7B parity, frozen-FFN router distillation & zero-surgery sidecars
.\.venv\Scripts\python.exe scripts/download_olmoe.py
.\.venv\Scripts\python.exe scripts/verify_olmoe_parity.py
.\.venv\Scripts\python.exe scripts/run_phase2_olmoe.py
.\.venv\Scripts\python.exe scripts/complete_phase2_controls.py
.\.venv\Scripts\python.exe scripts/run_phase2_sidecar.py

# 5. Phase 2B: 15.7B DeepSeek-V2-Lite out-of-VRAM router distillation & Direct-I/O matrix
.\.venv\Scripts\python.exe scripts/download_deepseek.py
.\.venv\Scripts\python.exe scripts/run_phase2_deepseek.py

# 6. Regenerate all 5 vector SVG/PDF figures and standalone HTML preprints
.\.venv\Scripts\python.exe paper/make_figures.py
.\.venv\Scripts\python.exe paper/build_html.py
.\.venv\Scripts\python.exe paper/export_pdf_figures.py
```

---

## Citation

```bibtex
@misc{karimi2026flashresident,
  author    = {Karimi, Touraj},
  title     = {Flash-Resident by Design: Co-Designing Mixture-of-Experts Architectures, Working-Set Objectives, and Zero-Copy Direct-I/O Streaming Across 139M--15.7B Scales},
  publisher = {Zenodo},
  year      = {2026},
  month     = dec,
  doi       = {10.5281/zenodo.25641515},
  url       = {https://doi.org/10.5281/zenodo.25641515}
}
```
