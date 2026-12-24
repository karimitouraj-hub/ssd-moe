# SSD-native MoE ablation

Preset `full_ablation` uses `FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED` for direct I/O.

PyTorch `2.12.1+cu130` ran on `NVIDIA GeForce RTX 5080`.
Validation used `bfloat16` arithmetic on weights rounded to BF16.
Physical decode used BF16 weights and a cold cache at each context start.
The sampler selected up to 8 contexts per split. The context limit was 512 tokens.

The gate requires at least 50% less NVMe traffic and a PPL increase of at most 1.0% from `baseline_moe`.
The pooled result uses all tokens. The separate split test requires both limits on each split.

## Model and cache budgets

The per-layer cache budget includes the shared expert when present.

| Arm | Parameters | FFN parameters per layer | Active FFN MACs per token per layer | SSD slots | Cache bytes per layer |
|---|---:|---:|---:|---:|---:|
| `baseline_moe` | 139,289,088 | 13,369,344 | 2,359,296 | 6 | 4,718,592 |
| `naive_sticky_moe` | 139,289,088 | 13,369,344 | 2,359,296 | 6 | 4,718,592 |
| `workingset_tiered_moe` | 139,289,088 | 13,369,344 | 2,359,296 | 4 | 4,718,592 |
| `ssd_native_full` | 139,289,088 | 13,369,344 | 2,359,296 | 4 | 4,718,592 |

## Validation and traffic

Pooled PPL uses total negative log likelihood divided by the validation token count before exponentiation.
Traffic includes all direct reads, including unused prefetches. Positive reduction means fewer KiB per token.

| Arm | Split | Validation tokens | PPL | ΔPPL (%) | Decode tokens | KiB/token | Reduction (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_moe` | Pooled | 1,999,996 | 184.5143 | +0.000 | 16,384 | 26,413.41 | +0.000 |
| `baseline_moe` | val_prose | 499,999 | 279.5122 | +0.000 | 4,096 | 27,032.62 | +0.000 |
| `baseline_moe` | val_math | 499,999 | 188.7137 | +0.000 | 4,096 | 25,057.12 | +0.000 |
| `baseline_moe` | val_code | 499,999 | 100.7073 | +0.000 | 4,096 | 26,820.38 | +0.000 |
| `baseline_moe` | val_mixed_switch | 499,999 | 218.1999 | +0.000 | 4,096 | 26,743.50 | +0.000 |
| `naive_sticky_moe` | Pooled | 1,999,996 | 198.3669 | +7.508 | 16,384 | 21,208.92 | +19.704 |
| `naive_sticky_moe` | val_prose | 499,999 | 301.1841 | +7.753 | 4,096 | 22,056.00 | +18.410 |
| `naive_sticky_moe` | val_math | 499,999 | 203.7305 | +7.957 | 4,096 | 20,296.88 | +18.998 |
| `naive_sticky_moe` | val_code | 499,999 | 108.7545 | +7.991 | 4,096 | 21,008.81 | +21.668 |
| `naive_sticky_moe` | val_mixed_switch | 499,999 | 232.0285 | +6.338 | 4,096 | 21,474.00 | +19.704 |
| `workingset_tiered_moe` | Pooled | 1,999,996 | 192.9455 | +4.569 | 16,384 | 11,600.16 | +56.082 |
| `workingset_tiered_moe` | val_prose | 499,999 | 284.3922 | +1.746 | 4,096 | 11,461.12 | +57.603 |
| `workingset_tiered_moe` | val_math | 499,999 | 201.1598 | +6.595 | 4,096 | 10,160.81 | +59.449 |
| `workingset_tiered_moe` | val_code | 499,999 | 106.8404 | +6.090 | 4,096 | 12,535.69 | +53.261 |
| `workingset_tiered_moe` | val_mixed_switch | 499,999 | 226.7484 | +3.918 | 4,096 | 12,243.00 | +54.221 |
| `ssd_native_full` | Pooled | 1,999,996 | 181.0436 | -1.881 | 16,384 | 16,253.86 | +38.464 |
| `ssd_native_full` | val_prose | 499,999 | 275.8390 | -1.314 | 4,096 | 15,339.38 | +43.256 |
| `ssd_native_full` | val_math | 499,999 | 186.7102 | -1.062 | 4,096 | 15,807.38 | +36.915 |
| `ssd_native_full` | val_code | 499,999 | 97.3816 | -3.302 | 4,096 | 17,291.81 | +35.527 |
| `ssd_native_full` | val_mixed_switch | 499,999 | 214.2061 | -1.830 | 4,096 | 16,576.88 | +38.015 |

## Physical decode

The hide ratio counts misses with a prefetch request in progress or complete at demand time.
The ready count includes only complete requests. A prefetch hit can still incur a stall.

| Arm | Split | Read calls | Coalesced calls | Miss (%) | Hide (%) | Ready hits | Stall (ms) | ms/token | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_moe` | Pooled | 504,182 | 53,801 | 71.65 | 0.00 | 0 | 167,840.40 | 25.135 | 39.78 |
| `baseline_moe` | val_prose | 129,541 | 13,404 | 73.33 | 0.00 | 0 | 43,221.56 | 25.599 | 39.06 |
| `baseline_moe` | val_math | 120,291 | 12,208 | 67.97 | 0.00 | 0 | 39,866.44 | 24.286 | 41.18 |
| `baseline_moe` | val_code | 127,318 | 14,204 | 72.75 | 0.00 | 0 | 42,411.17 | 25.361 | 39.43 |
| `baseline_moe` | val_mixed_switch | 127,032 | 13,985 | 72.55 | 0.00 | 0 | 42,341.23 | 25.296 | 39.53 |
| `naive_sticky_moe` | Pooled | 414,724 | 35,258 | 57.53 | 0.00 | 0 | 138,491.46 | 21.620 | 46.25 |
| `naive_sticky_moe` | val_prose | 107,888 | 9,048 | 59.83 | 0.00 | 0 | 36,040.52 | 24.452 | 40.90 |
| `naive_sticky_moe` | val_math | 99,110 | 8,592 | 55.06 | 0.00 | 0 | 32,696.56 | 21.291 | 46.97 |
| `naive_sticky_moe` | val_code | 102,727 | 8,680 | 56.99 | 0.00 | 0 | 34,599.30 | 20.288 | 49.29 |
| `naive_sticky_moe` | val_mixed_switch | 104,999 | 8,938 | 58.25 | 0.00 | 0 | 35,155.08 | 20.449 | 48.90 |
| `workingset_tiered_moe` | Pooled | 237,129 | 10,136 | 47.20 | 0.00 | 0 | 79,056.66 | 15.321 | 65.27 |
| `workingset_tiered_moe` | val_prose | 58,980 | 2,101 | 46.64 | 0.00 | 0 | 19,413.59 | 14.833 | 67.42 |
| `workingset_tiered_moe` | val_math | 52,238 | 1,933 | 41.34 | 0.00 | 0 | 17,522.53 | 14.632 | 68.34 |
| `workingset_tiered_moe` | val_code | 63,468 | 3,299 | 51.01 | 0.00 | 0 | 21,258.60 | 15.979 | 62.58 |
| `workingset_tiered_moe` | val_mixed_switch | 62,443 | 2,803 | 49.82 | 0.00 | 0 | 20,861.94 | 15.841 | 63.13 |
| `ssd_native_full` | Pooled | 300,673 | 37,318 | 62.50 | 29.14 | 95,494 | 68,302.00 | 19.314 | 51.78 |
| `ssd_native_full` | val_prose | 70,124 | 9,581 | 59.87 | 30.06 | 23,589 | 16,137.19 | 18.986 | 52.67 |
| `ssd_native_full` | val_math | 73,325 | 8,920 | 60.74 | 28.19 | 22,442 | 16,887.52 | 19.078 | 52.42 |
| `ssd_native_full` | val_code | 80,457 | 9,306 | 65.70 | 29.16 | 25,110 | 17,895.61 | 19.729 | 50.69 |
| `ssd_native_full` | val_mixed_switch | 76,767 | 9,511 | 63.69 | 29.17 | 24,353 | 17,381.68 | 19.463 | 51.38 |

## Prefetch traffic

Unused records consume bandwidth. They do not enter the device cache.

| Arm | Prefetched records | Unused records | Unused KiB |
|---|---:|---:|---:|
| `baseline_moe` | 0 | 0 | 0.00 |
| `naive_sticky_moe` | 0 | 0 | 0.00 |
| `workingset_tiered_moe` | 0 | 0 | 0.00 |
| `ssd_native_full` | 114,565 | 19,071 | 14,646,528.00 |

## Training and expert use

Entropy and active expert fraction use top-k assignments across training tokens. Each metric averages the layer values.

| Arm | Steps | Training tokens | Entropy (nats) | Active (%) | Pooled gate | All splits |
|---|---:|---:|---:|---:|---|---|
| `baseline_moe` | 3,664 | 29,999,999 | 3.5236 | 100.00 | Reference | Reference |
| `naive_sticky_moe` | 3,664 | 29,999,999 | 3.5183 | 100.00 | Fail | Fail |
| `workingset_tiered_moe` | 3,664 | 29,999,999 | 3.0201 | 100.00 | Fail | Fail |
| `ssd_native_full` | 3,664 | 29,999,999 | 3.4227 | 100.00 | Fail | Fail |
