"""Check report arithmetic with synthetic counters. No training or I/O benchmark runs here."""

import json
import math

import pytest

from ssd_moe.data import VAL_SPLITS
from ssd_moe.model import ARMS
from ssd_moe.report import decode_metrics, write_report


def _results():
    results = {}
    for arm, multiplier, costs in zip(
        ARMS, [1.0, 1.01, 1.01001, 1.0], [[16] * 4, [8] * 4, [8] * 4, [12, 4, 4, 4]],
    ):
        splits = {}
        for i, split in enumerate(VAL_SPLITS):
            tokens = 3 if i == 3 else 1
            ppl = (8 if i == 3 else 2) * multiplier
            splits[split] = {
                "ppl": ppl,
                "validation_tokens": tokens,
                "nll_sum": tokens * math.log(ppl),
                "decode_tokens": tokens,
                "nvme_bytes_read": 1024 * tokens * costs[i],
                "nvme_read_syscalls": 1,
                "coalesced_reads": int(tokens > 1),
                "cache_hits": 1,
                "cache_misses": tokens,
                "prefetch_hits": int(i == 3),
                "prefetch_ready_hits": 0,
                "prefetch_experts": 1,
                "unused_prefetch_experts": 0,
                "unused_prefetch_bytes": 0,
                "exposed_io_stall_ms": 1.0,
                "wall_seconds": 0.1,
                "backend": "synthetic",
            }
        results[arm] = {
            "config": {"arm": arm},
            "training": {
                "steps": 10, "tokens": 200,
                "expert_utilization_entropy": 2.5, "active_expert_fraction": 0.75,
            },
            "splits": splits,
        }
    return results


def test_report_weights_and_inclusive_gate(tmp_path):
    results = _results()
    report = write_report(tmp_path, "full_ablation", results, {"seed": 42})
    assert report == json.loads((tmp_path / "ablation_report.json").read_text(encoding="utf-8"))
    assert "aggregate" not in results[ARMS[0]]
    base, edge, worse, uneven = report["arms"].values()
    row = base["aggregate"]
    assert row["ppl"] == pytest.approx(4.0)
    assert row["kib_per_token"] == 16
    assert row["wall_tok_per_sec"] == pytest.approx(15)
    assert row["ms_per_token"] == pytest.approx(400 / 6)
    assert row["cache_miss_pct"] == pytest.approx(60)
    assert row["prefetch_hide_pct"] == pytest.approx(100 / 6)
    assert row["nvme_read_syscalls"] == 4
    assert row["gate_passed"] is None
    assert edge["aggregate"]["delta_ppl_pct"] == 1.0
    assert edge["aggregate"]["traffic_reduction_pct"] == 50.0
    assert edge["gate_passed"] and edge["all_splits_passed"]
    assert not worse["gate_passed"]
    assert uneven["gate_passed"] and not uneven["all_splits_passed"]
    assert uneven["aggregate"]["kib_per_token"] == pytest.approx(32 / 6)
    assert uneven["splits"]["val_prose"]["traffic_reduction_pct"] == 25.0
    text = (tmp_path / "ablation_report.md").read_text(encoding="utf-8")
    assert "Pooled gate" in text and "Pass | Fail" in text and "unused prefetches" in text


def test_smoke_never_claims_gate_and_invalid_run_keeps_reports(tmp_path):
    results = _results()
    report = write_report(tmp_path, "micro_smoke", results, {})
    for arm in report["arms"].values():
        assert arm["gate_passed"] is None and arm["all_splits_passed"] is None
        assert all(measure["gate_passed"] is None for measure in arm["splits"].values())
    text = (tmp_path / "ablation_report.md").read_text(encoding="utf-8")
    assert "Smoke test" in text and "Pass" not in text
    with pytest.raises(ValueError):
        write_report(tmp_path, "full_ablation", results, {"invalid": math.nan})
    assert (tmp_path / "ablation_report.md").read_text(encoding="utf-8") == text
    assert json.loads((tmp_path / "ablation_report.json").read_text(encoding="utf-8")) == report


def test_cache_only_decode():
    counters = {
        "decode_tokens": 1, "wall_seconds": 0.001, "nvme_bytes_read": 0,
        "cache_hits": 4, "cache_misses": 0, "prefetch_hits": 0,
    }
    metrics = decode_metrics(counters)
    assert metrics["kib_per_token"] == metrics["cache_miss_pct"] == metrics["prefetch_hide_pct"] == 0
    with pytest.raises(ValueError):
        decode_metrics({**counters, "wall_seconds": 0})


def test_report_rejects_unmatched_runs(tmp_path):
    results = _results()
    results[ARMS[1]]["splits"]["val_code"]["decode_tokens"] = 5
    with pytest.raises(ValueError, match="decode_tokens"):
        write_report(tmp_path, "full_ablation", results, {})
    results = _results()
    results[ARMS[2]]["total_params"] = 5
    with pytest.raises(ValueError, match="total_params"):
        write_report(tmp_path, "full_ablation", results, {})
