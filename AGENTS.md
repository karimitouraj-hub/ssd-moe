# AGENTS.md — SSD-Native MoE Co-Design Lab (`C:\Users\karim\ssd_moe`)

## 1. Environment & Coexistence Rules (Non-Negotiable)
1. **Python Interpreter:** ALWAYS run Python and `pytest` via `C:\Users\karim\ssd_moe\.venv\Scripts\python.exe` (`Python 3.13.12`, `torch 2.12.1+cu130`, `RTX 5080` BF16 CUDA, `tokenizers`, `pyarrow`, `safetensors`, `pytest`). **NEVER** use global `python` (`Python 3.14` only has CPU PyTorch).
2. **Parallel Team Safety (`Loomgraph` Coexistence):**
   - A separate agent team works concurrently on another project on this machine.
   - **NEVER** run `taskkill /IM python.exe` or broad `Stop-Process` commands.
   - **NEVER** touch files outside `C:\Users\karim\ssd_moe\`.
   - **NEVER** bind persistent network ports during Phase 1.
   - During code verification and `pytest`, keep CUDA tests fast (`< 30s` total) and lightweight (`< 3 GiB` VRAM). Expose full multi-minute training/ablation runs via explicit CLI scripts (`scripts/run_ablation.py`) with clean checkpointing rather than running long GPU jobs unprompted.

## 2. Staged Local Data (`data/raw/` — Zero Network Required)
All raw data and the tokenizer are pre-staged locally on this PCIe Gen 5 NVMe drive (`Samsung SSD 9100 PRO 1TB`):
- `data/raw/tokenizer.json` — `allenai/OLMoE-1B-7B-0924` BPE tokenizer (`vocab_size = 50280`, pad tensor dim to `50304`; `eos_id = 50279`, `pad_id = 1`).
- `data/raw/prose.parquet` — `HuggingFaceFW/fineweb-edu` (`195,498` rows, text column: **`text`**, `domain_id = 0`).
- `data/raw/math.parquet` — `HuggingFaceTB/finemath` (`167,232` rows, text column: **`text`**, `domain_id = 1`).
- `data/raw/code.parquet` — `codeparrot/github-code-clean` (`126,925` rows, text column: **`code`**, `domain_id = 2`).

## 2b. Strict Iso-Parameter, Iso-FLOP, and Iso-VRAM Ablation Invariants
Every ablation arm MUST have **identical total parameters, identical active FLOPs/token, and identical fast-VRAM bytes/layer** ($L=8$, $d_{\text{model}}=512$, `8` query heads / `4` KV heads, `vocab=50304` tied embeddings):
- **Un-tiered arms (`baseline_moe`, `naive_sticky_moe`):** `0` shared experts + `34` SSD experts/layer ($d_{\text{ff}}=256$, `768 KiB` = `192 × 4 KiB` sectors each) $\implies$ total FFN width = `8,704`; `Top-6` active $\implies$ active FFN width = `1,536`; fast-VRAM LRU cache budget = **`6` slots/layer (`4.50 MiB`/layer)**.
- **Tiered arms (`workingset_tiered_moe`, `ssd_native_full`):** `1` Tier-0 VRAM-pinned shared expert ($d_{\text{shared}}=512$, `1.50 MiB`/layer) + `32` SSD experts/layer ($d_{\text{ff}}=256$, `768 KiB` each) $\implies$ total FFN width = `512 + 8,192 = 8,704`; `1 shared + Top-4` active $\implies$ active FFN width = `512 + 1,024 = 1,536`; fast-VRAM budget = `1.50 MiB` pinned + **`4` LRU slots/layer (`3.00 MiB`) = `4.50 MiB`/layer**.

## 3. Physical NVMe Integrity Rule (No OS Page-Cache Cheating)
This workstation has `63 GB` of DDR5 RAM. Standard `open()`, `numpy.memmap`, or `torch` file loads are silently cached in Windows standby RAM after the first pass, producing fake `40+ GB/s` RAM numbers instead of NAND flash I/O.
- The physical NVMe expert store (`.nvme_experts`) **MUST** align every expert record's byte offset and byte length to an exact multiple of **`4,096` bytes (`4 KiB`)** (prefer `256 KiB` or `512 KiB` stride on Gen 5 NVMe).
- On Windows, the NVMe streaming engine **MUST** open `.nvme_experts` via `ctypes.WinDLL('kernel32', use_last_error=True).CreateFileW` with **`FILE_FLAG_NO_BUFFERING` (`0x20000000`)** into page-aligned memory (`VirtualAlloc` or anonymous `mmap.mmap(-1, size)`), plus **`FILE_FLAG_OVERLAPPED` (`0x40000000`)** (or worker-pinned overlapped handles) for asynchronous $\Delta$-layer lookahead prefetching.
- Include a Linux `os.O_DIRECT` backend fallback for Phase 3 deployment on `SDLabs` (`Linux 6.8`) and `Jetson Orin Nano`.

## 4. Scientific Gate (`arXiv:2608.18261` Benchmark)
Every ablation config must be evaluated on held-out multi-domain validation splits (both per-domain `prose`, `math`, `code` and interleaved cross-domain sequences where domain switches occur mid-context) reporting:
1. **Validation Perplexity (`PPL` and `% ΔPPL` vs `Baseline-MoE`)** — strict target: **`ΔPPL <= +1.0%`**.
2. **Physical NVMe Traffic (`KiB read / token` and `Cache Miss Rate %`)** under a strict `12.5%` per-layer expert cache (`4` cached experts out of `32` Tier-3 SSD experts).
3. **Prefetch Hide Ratio (`%` of cold misses issued $\Delta$ layers early via lookahead gate)** and **Real Unbuffered Wall-Clock Decode Latency (`ms/token` and `tok/s`)** measured against `FILE_FLAG_NO_BUFFERING`.
