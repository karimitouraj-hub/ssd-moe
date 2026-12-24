"""Pool validation and direct I/O measurements for the four ablation arms."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import VAL_SPLITS
from .model import ARMS


_COUNTERS = (
    "decode_tokens", "nvme_bytes_read",
    "nvme_read_syscalls", "coalesced_reads", "cache_hits", "cache_misses",
    "prefetch_hits", "prefetch_ready_hits", "prefetch_experts", "exposed_io_stall_ms",
    "wall_seconds", "unused_prefetch_experts", "unused_prefetch_bytes",
)


def decode_metrics(counters: dict) -> dict:
    """Compute rates from physical reads, including unused prefetches."""
    tokens, seconds = counters["decode_tokens"], counters["wall_seconds"]
    if tokens <= 0 or seconds <= 0:
        raise ValueError("Decode time and token count must be positive.")
    misses = counters["cache_misses"]
    requests = counters["cache_hits"] + misses
    return {
        **counters,
        "kib_per_token": counters["nvme_bytes_read"] / (1024 * tokens),
        "cache_miss_pct": 100 * misses / requests if requests else 0.0,
        "prefetch_hide_pct": 100 * counters["prefetch_hits"] / misses if misses else 0.0,
        "ms_per_token": 1000 * seconds / tokens,
        "wall_tok_per_sec": tokens / seconds,
    }


def pool_decode(rows) -> dict:
    """Compute rates after summing physical counts and times across cold contexts."""
    rows = list(rows)
    if len({row["backend"] for row in rows}) != 1:
        raise ValueError("Use one direct I/O backend for all contexts")
    totals = {key: sum(row[key] for row in rows) for key in _COUNTERS}
    return decode_metrics(dict(backend=rows[0]["backend"], **totals))


def _aggregate(splits: dict) -> dict:
    totals = pool_decode(splits.values())
    for key in ("nll_sum", "validation_tokens"):
        totals[key] = sum(row[key] for row in splits.values())
    totals["ppl"] = math.exp(totals["nll_sum"] / totals["validation_tokens"])
    return totals


def _compare(row: dict, baseline: dict, evaluate: bool) -> None:
    reference = baseline["kib_per_token"]
    if reference <= 0:
        raise ValueError("The baseline must include direct reads.")
    delta = 100 * (row["ppl"] - baseline["ppl"]) / baseline["ppl"]
    reduction = 100 * (reference - row["kib_per_token"]) / reference
    # Account for the round trip through log and exp at the inclusive limits.
    if math.isclose(delta, 1.0, rel_tol=0, abs_tol=1e-12):
        delta = 1.0
    if math.isclose(reduction, 50.0, rel_tol=0, abs_tol=1e-12):
        reduction = 50.0
    row.update(
        delta_ppl_pct=delta,
        traffic_reduction_pct=reduction,
        gate_passed=(delta <= 1.0 and reduction >= 50.0) if evaluate else None,
    )


def _markdown(report: dict) -> str:
    arms = report["arms"]
    backend = arms[ARMS[0]]["aggregate"]["backend"]
    full = report["preset"] == "full_ablation"
    lines = [
        "# SSD-native MoE ablation",
        "",
        f"Preset `{report['preset']}` uses `{backend}` for direct I/O.",
        "",
    ]
    metadata = report["metadata"]
    if "decode_contexts_per_split" in metadata:
        count = metadata["decode_contexts_per_split"]
        unit = "context" if count == 1 else "contexts"
        lines += [
            f"PyTorch `{metadata['torch']}` ran on `{metadata['device']}`.",
            f"Validation used `{metadata['validation_dtype']}` arithmetic on weights rounded to BF16.",
            "Physical decode used BF16 weights and a cold cache at each context start.",
            f"The sampler selected up to {count} {unit} per split. "
            f"The context limit was {metadata['decode_tokens_per_context']} tokens.",
            "",
        ]
    if full:
        lines += [
            "The gate requires at least 50% less NVMe traffic and a PPL increase of at most 1.0% from `baseline_moe`.",
            "The pooled result uses all tokens. The separate split test requires both limits on each split.",
        ]
    else:
        lines += [
            "**Smoke test only.** This run checks the pipeline with small models and short samples.",
            "It cannot establish model quality or a benchmark result. The gate remains untested.",
        ]
    if "total_params" in arms[ARMS[0]]:
        lines += [
            "",
            "## Model and cache budgets",
            "",
            "The per-layer cache budget includes the shared expert when present.",
            "",
            "| Arm | Parameters | FFN parameters per layer | Active FFN MACs per token per layer | SSD slots | Cache bytes per layer |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arm, result in arms.items():
            lines.append(
                f"| `{arm}` | {result['total_params']:,} | {result['ffn_params']:,} | "
                f"{result['active_ffn_macs']:,} | {result['slots']} | {result['fast_bytes']:,} |"
            )
    lines += [
        "",
        "## Validation and traffic",
        "",
        "Pooled PPL uses total negative log likelihood divided by the validation token count before exponentiation.",
        "Traffic includes all direct reads, including unused prefetches. Positive reduction means fewer KiB per token.",
        "",
        "| Arm | Split | Validation tokens | PPL | ΔPPL (%) | Decode tokens | KiB/token | Reduction (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [
        (arm, name, row) for arm, result in arms.items()
        for name, row in [("Pooled", result["aggregate"]), *result["splits"].items()]
    ]
    for arm, name, row in rows:
        lines.append(
            f"| `{arm}` | {name} | {row['validation_tokens']:,} | {row['ppl']:.4f} | "
            f"{row['delta_ppl_pct']:+.3f} | {row['decode_tokens']:,} | "
            f"{row['kib_per_token']:,.2f} | {row['traffic_reduction_pct']:+.3f} |"
        )
    lines += [
        "",
        "## Physical decode",
        "",
        "The hide ratio counts misses with a prefetch request in progress or complete at demand time.",
        "The ready count includes only complete requests. A prefetch hit can still incur a stall.",
        "",
        "| Arm | Split | Read calls | Coalesced calls | Miss (%) | Hide (%) | Ready hits | Stall (ms) | ms/token | tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, name, row in rows:
        lines.append(
            f"| `{arm}` | {name} | {row['nvme_read_syscalls']:,} | {row['coalesced_reads']:,} | "
            f"{row['cache_miss_pct']:.2f} | {row['prefetch_hide_pct']:.2f} | "
            f"{row['prefetch_ready_hits']:,} | {row['exposed_io_stall_ms']:,.2f} | "
            f"{row['ms_per_token']:.3f} | {row['wall_tok_per_sec']:.2f} |"
        )
    lines += [
        "",
        "## Prefetch traffic",
        "",
        "Unused records consume bandwidth. They do not enter the device cache.",
        "",
        "| Arm | Prefetched records | Unused records | Unused KiB |",
        "|---|---:|---:|---:|",
    ]
    for arm, result in arms.items():
        row = result["aggregate"]
        lines.append(
            f"| `{arm}` | {row['prefetch_experts']:,} | {row['unused_prefetch_experts']:,} | "
            f"{row['unused_prefetch_bytes'] / 1024:,.2f} |"
        )
    lines += [
        "",
        "## Training and expert use",
        "",
        "Entropy and active expert fraction use top-k assignments across training tokens. Each metric averages the layer values.",
        "",
        "| Arm | Steps | Training tokens | Entropy (nats) | Active (%) |" + (" Pooled gate | All splits |" if full else ""),
        "|---|---:|---:|---:|---:|" + ("---|---|" if full else ""),
    ]
    labels = {None: "Reference", True: "Pass", False: "Fail"}
    for arm, result in arms.items():
        train = result["training"]
        line = (
            f"| `{arm}` | {train['steps']:,} | {train['tokens']:,} | "
            f"{train['expert_utilization_entropy']:.4f} | {100 * train['active_expert_fraction']:.2f} |"
        )
        if full:
            line += f" {labels[result['gate_passed']]} | {labels[result['all_splits_passed']]} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def write_report(root: Path, preset: str, results: dict[str, dict], metadata: dict) -> dict:
    """Stage both reports, then replace each output atomically."""
    if preset not in {"micro_smoke", "full_ablation"}:
        raise ValueError(f"Unknown preset {preset!r}.")
    arms = {}
    for name in ARMS:
        result = results[name]
        splits = {key: decode_metrics(result["splits"][key]) for key in VAL_SPLITS}
        arms[name] = {**result, "splits": splits, "aggregate": _aggregate(splits)}
    if len({row["backend"] for arm in arms.values() for row in arm["splits"].values()}) != 1:
        raise ValueError("Use one direct I/O backend for all splits and arms.")
    for key in ("total_params", "ffn_params", "active_ffn_macs", "fast_bytes"):
        if len({arm.get(key) for arm in arms.values()}) != 1:
            raise ValueError(f"Arms have different {key}")
    for split in VAL_SPLITS:
        rows = [arm["splits"][split] for arm in arms.values()]
        for key in ("start_tokens", "decode_tokens", "validation_tokens"):
            if any(row.get(key) != rows[0].get(key) for row in rows[1:]):
                raise ValueError(f"Arms use different {key} for {split}")
    baseline = arms[ARMS[0]]
    for name, arm in arms.items():
        evaluate = preset == "full_ablation" and name != ARMS[0]
        _compare(arm["aggregate"], baseline["aggregate"], evaluate)
        for split, row in arm["splits"].items():
            _compare(row, baseline["splits"][split], evaluate)
        arm["gate_passed"] = arm["aggregate"]["gate_passed"]
        arm["all_splits_passed"] = (
            all(row["gate_passed"] for row in arm["splits"].values()) if evaluate else None
        )

    report = {"preset": preset, "metadata": metadata, "arms": arms}
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    markdown = _markdown(report)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as stage:
        data, table = Path(stage) / "ablation_report.json", Path(stage) / "ablation_report.md"
        data.write_text(payload, encoding="utf-8")
        table.write_text(markdown, encoding="utf-8")
        table.replace(root / table.name)
        data.replace(root / data.name)
    return report
