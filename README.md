# SSD-Native MoE Co-Design Lab

Phase 1 compares four decoder models on the same packed token sequences. The experiment measures validation perplexity (PPL) and unbuffered expert traffic.

The project gate requires at least **50% fewer KiB per token** and at most **+1.0% PPL** relative to `baseline_moe`. Only the full experiment evaluates the gate. A smoke result leaves the gate fields null.

## Run a local check

Use PowerShell in `C:\Users\karim\ssd_moe`. The commands use the project interpreter and local data.

1. Prepare the small splits.

   ```powershell
   & 'C:\Users\karim\ssd_moe\.venv\Scripts\python.exe' scripts/prepare_data.py --smoke
   ```

2. Run the tests.

   ```powershell
   & 'C:\Users\karim\ssd_moe\.venv\Scripts\python.exe' -m pytest -q
   ```

3. Run the four smoke arms.

   ```powershell
   & 'C:\Users\karim\ssd_moe\.venv\Scripts\python.exe' scripts/run_ablation.py --preset micro_smoke
   ```

The smoke preset uses the CPU by default. It trains each arm for 20 steps with three layers, model width 64 and expert width 32. Its expert records occupy 12 KiB each. Each split supplies one six-token physical decode sample. The mixed sample crosses a domain boundary.

The CUDA tests exercise BF16 training and streaming separately. The streaming test uses 768 KiB records and three layers. It compares resident and streamed logits with an absolute tolerance of `1e-2`.

## Run the full experiment

The full experiment uses the GPU and writes large checkpoints. It requires a separate manual start.

1. Prepare the full splits.

   ```powershell
   & 'C:\Users\karim\ssd_moe\.venv\Scripts\python.exe' scripts/prepare_data.py --tokens-per-domain 10000000
   ```

2. Start the experiment.

   ```powershell
   & 'C:\Users\karim\ssd_moe\.venv\Scripts\python.exe' scripts/run_ablation.py --preset full_ablation
   ```

To stop training after the current step, press `Ctrl+C` once. The trainer saves the model, optimizer, step and routing statistics. The default checkpoint interval is 250 steps.

To continue from the last complete checkpoint, use the same options with `--resume`.

```powershell
& 'C:\Users\karim\ssd_moe\.venv\Scripts\python.exe' scripts/run_ablation.py --preset full_ablation --resume
```

Each arm uses one shuffled pass over the same training batches. Step numbers determine the learning rate and optional window phase. Resume checks the configuration, shard digests and step log. It repeats evaluation for completed arms.

### Outputs

| Path | Contents |
|---|---|
| `data/packed/manifest.json` | Full split sizes, source row ranges and SHA-256 digests |
| `data/packed/smoke/` | Independent smoke shards and manifest |
| `runs/<preset>/<arm>/steps.jsonl` | Loss terms, learning rate, gradient norm and cumulative expert use |
| `runs/<preset>/<arm>/checkpoint.pt` | Latest complete training checkpoint |
| `runs/<preset>/<arm>/store/` | `backbone.pt`, `manifest.json` and `weights.nvme_experts` |
| `runs/ablation_report.json` | Per-split and pooled metrics, device, settings, sample offsets and expert counts |
| `runs/ablation_report.md` | Comparison tables for the latest run |

A new run replaces the reports in its output directory. To retain earlier reports, specify a separate `--run-dir`.

To repeat only the physical test for one exported arm, run the following command.

```powershell
& 'C:\Users\karim\ssd_moe\.venv\Scripts\python.exe' scripts/evaluate_nvme.py --store runs/micro_smoke/ssd_native_full/store --output runs/physical_smoke.json
```

## Experiment controls

Each full model has eight layers, width 512, eight query heads, four KV heads and a 512-token context. The input and output share one 50,304-row embedding matrix. The tokenizer uses 50,280 IDs.

| Arm | SSD experts | Active SSD experts | Shared width | LRU slots | Auxiliary terms beyond load balance |
|---|---:|---:|---:|---:|---|
| `baseline_moe` | 34 | 6 | 0 | 6 | None |
| `naive_sticky_moe` | 34 | 6 | 0 | 6 | Adjacent-token total variation |
| `workingset_tiered_moe` | 32 | 4 | 512 | 4 | Windowed soft union |
| `ssd_native_full` | 32 | 4 | 512 | 4 | Windowed soft union and lookahead |

Each layer has 13,369,344 FFN parameters and 2,359,296 active FFN multiply-adds per token. Each model has 139,289,088 parameters. All arms compute two 34-output routing projections per layer. Tiered arms use the first 32 outputs. Only the full arm trains the prediction heads and issues speculative reads.

Each layer has 4,718,592 bytes for active BF16 expert weights. Tiered arms reserve 1,572,864 bytes for the shared expert. Their four cache slots hold 12.5% of the SSD experts. The budget excludes the backbone, KV cache, activations and host I/O buffers.

The trainer uses AdamW, BF16 autocast on CUDA, gradient clipping at 1.0, warmup and cosine decay. The default peak learning rate is `3e-4`. Full batches contain 16 sequences of 512 tokens (8,192 tokens/step). Smaller final batches retain every target.

The default load balance weight is `0.05` across all four arms (preventing global expert collapse). Enabled terms use `0.15` for adjacent-token stickiness (`naive_sticky_moe`), `0.008` for the raw expected window count (`workingset_tiered_moe`, `ssd_native_full`), and `0.08` for lookahead (`lambda_surprise = 0.5`, `eta = 0.02` coactivation clustering in `ssd_native_full`). Windows contain 64 tokens with randomized phase offsets enabled by default on full runs.

## Measurement method

The packer reads training documents from the start of each Parquet file. Separate tail rows supply each domain split and the mixed split. The manifest records half-open row ranges. Mixed blocks contain 128 to 256 tokens in prose, code, math order. The packer appends EOS 50279 and reserves the last token for EOS when a budget truncates a document.

Each full validation split contains 500,000 tokens. The resident model scores all 499,999 next-token targets per split. Pooled PPL uses the exponent of total negative log likelihood divided by the target count. CUDA validation uses BF16 weights. CPU validation uses FP32 arithmetic on weights rounded to BF16.

Physical decode uses held-out tokens in sequence with a KV cache. Each arm uses the same sample offsets. The full default selects eight separate 512-token contexts per split. Each context starts with empty expert and KV caches. The options `--decode-contexts` and `--decode-tokens` control sample count and length. The physical result applies to these samples.

The Windows reader and writer use `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`. The Linux backend uses `O_DIRECT`. Unsupported direct I/O causes an error. The engine combines adjacent missing records into one read. Traffic counts bytes transferred through the direct I/O interface. These counters cannot measure internal SSD cache activity or NAND transactions.

The predictor for layer `l` uses the input to layer `l - 2`. The first two heads use the embedding. Only targets with two layers of lead time trigger prefetch. The engine stores speculative records in page-aligned host buffers. Only requested records enter the device cache.

The hide ratio counts cold misses with a read in progress or complete at demand time. Ready hits count only completed reads. The engine charges unused prefetches to total traffic. Stall time includes synchronous reads and exposed waits for workers. Wall time includes weight transfers and model execution. The timer synchronizes CUDA at both boundaries.

The report compares pooled traffic and PPL with the baseline. It also tests both limits separately on every split. The pooled test and the all-splits test have separate result fields.
