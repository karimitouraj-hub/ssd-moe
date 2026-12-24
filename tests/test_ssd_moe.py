"""Phase 1 integration tests with real local data and direct I/O."""

import json
import os
from pathlib import Path
import shutil
import threading

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Tokenizer

from scripts.evaluate_nvme import main as evaluate
from scripts.run_ablation import main
from ssd_moe.data import COLUMNS, DOMAIN_IDS, EOS_ID, VAL_SPLITS, PackedSplit, prepare_data
from ssd_moe.losses import balance_loss, lookahead_loss, sticky_loss, working_set_loss
from ssd_moe.model import ARMS, ModelConfig, Transformer
from ssd_moe.nvme_engine import NVMeEngine, STORE, export_nvme_store
from ssd_moe.train import Schedule, _batches, train_arm


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed")
    prepare_data(out_dir=root, smoke=True)
    return root


def test_real_packed_rows(packed):
    manifest = json.loads((packed / "manifest.json").read_text())
    train = PackedSplit(packed, "train")
    assert np.bincount(train.domains).tolist() == [4096] * 3
    assert train.tokens.max() <= EOS_ID
    tokenizer = Tokenizer.from_file("data/raw/tokenizer.json")
    for name, domain in DOMAIN_IDS.items():
        split = f"val_{name}"
        val = PackedSplit(packed, split)
        rows = manifest["rows"][name]
        with pq.ParquetFile(Path("data/raw") / f"{name}.parquet") as source:
            assert rows["train"][0] == 0
            assert rows["train"][1] <= rows["val_mixed_switch"][0]
            assert rows["val_mixed_switch"][1] == rows[split][0]
            assert rows[split][1] == source.metadata.num_rows
            last = source.read_row_group(source.num_row_groups - 1, columns=[COLUMNS[name]])
            tail = tokenizer.encode(last.column(0)[-1].as_py(), add_special_tokens=False).ids
            prefix = tail[:min(32, len(tail))]
            assert val.tokens[:len(prefix)].tolist() == prefix
        assert len(val) == 1024 and np.all(val.domains == domain)
        assert val.tokens[-1] == EOS_ID
    mixed = PackedSplit(packed, "val_mixed_switch")
    edges = np.r_[0, np.flatnonzero(np.diff(mixed.domains)) + 1, len(mixed)]
    assert mixed.domains[edges[:-1]].tolist() == [0, 2, 1] * 2
    assert ((128 <= np.diff(edges)) & (np.diff(edges) <= 256)).all()


def test_iso_resources():
    totals = []
    for arm in ARMS:
        cfg = ModelConfig(arm)
        with torch.device("meta"):
            model = Transformer(cfg)
        assert model.embedding.weight is model.lm_head.weight
        assert len(model.layers) == 8
        totals.append(sum(p.numel() for p in model.parameters()))
        assert cfg.expert_bytes == 786432 == 192 * 4096
        assert cfg.d_shared + cfg.d_ff * cfg.n_experts == 8704
        assert cfg.d_shared + cfg.d_ff * cfg.top_k == 1536
        for block in model.layers:
            bank = block.moe.experts
            shared = block.moe.shared
            pinned = 0 if shared is None else shared.numel()
            assert pinned + bank.numel() == cfg.ffn_params == 13_369_344
            active = pinned + cfg.top_k * bank[0].numel()
            assert active == cfg.active_ffn_macs == 2_359_296
            assert active * 2 == cfg.fast_bytes == 4_718_592
            assert pinned * 2 == (1_572_864 if cfg.tiered else 0)
    assert set(totals) == {139_289_088}


def test_losses_and_anti_collapse():
    torch.manual_seed(7)
    logits = torch.randn(3, 2, 133, 32, requires_grad=True)
    forecast = torch.randn_like(logits, requires_grad=True)
    p, q = logits.softmax(-1), forecast.softmax(-1)
    terms = [sticky_loss(p), working_set_loss(p, window=64), balance_loss(p, p.topk(4).indices),
             lookahead_loss(p, q)]
    for term in terms:
        grad = torch.autograd.grad(term, logits, retain_graph=True)[0]
        assert term.isfinite() and grad.isfinite().all() and grad.abs().sum() > 0
    assert torch.autograd.grad(terms[-1], forecast)[0].abs().sum() > 0
    collapsed = torch.zeros_like(p)
    collapsed[..., :4] = 0.25
    assert balance_loss(collapsed, collapsed.topk(4).indices).item() == 8
    assert terms[2].item() < 1.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_grouped_bf16_training():
    torch.manual_seed(123)
    cfg = ModelConfig.micro(ARMS[-1])
    model = Transformer(cfg).cuda()
    tokens = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(tokens)
    result.logits.float().square().mean().backward()
    for layer in model.layers:
        grad = layer.moe.experts.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def _workers():
    return {t for t in threading.enumerate() if t.name.startswith("nvme-prefetch")}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@torch.inference_mode()
def test_cuda_unbuffered_coalescing_prefetch_and_logits(tmp_path, monkeypatch):
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(70)
    # Use full-size records and three layers to exercise a real two-layer prediction.
    cfg = ModelConfig(ARMS[-1], n_layers=3)
    resident = Transformer(cfg).eval().bfloat16().cuda()
    order = list(range(0, 32, 2)) + list(range(1, 32, 2))
    manifest = export_nvme_store(resident, tmp_path, [order] * cfg.n_layers)
    for i, record in enumerate(manifest["records"]):
        assert record["expert_id"] == order[i % 32]
        assert record["offset"] == i * 786432
        assert record["byte_length"] == 786432
    before = _workers()
    with NVMeEngine(tmp_path, "cuda") as engine:
        assert engine.reader.backend == (
            "FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED" if os.name == "nt" else "O_DIRECT"
        )
        assert all(b.moe.experts is None for b in engine.model.layers)
        assert engine.slots[0].nbytes + engine.model.layers[0].moe.shared.nbytes == 4_718_592
        engine.prefetch(2, order[:4])
        request, = engine.pending[2]
        request.result.result(timeout=3)
        assert _workers() - before
        bank, places = engine.acquire(2, order[:4][::-1])
        assert torch.equal(bank[places], resident.layers[2].moe.experts[order[:4][::-1]])
        counts = engine.counters
        assert counts.nvme_bytes_read == 3 * 1024**2
        assert counts.nvme_read_syscalls == counts.coalesced_reads == 1
        assert counts.prefetch_hits == counts.cache_misses == counts.prefetch_ready_hits == 4
        engine.acquire(2, [1, 6, 2, 0])
        assert counts.cache_hits == 3 and counts.cache_misses == 5
        assert set(engine.lru[2]) == {0, 1, 2, 6}
        events = []
        predict, acquire = engine.prefetch, engine.acquire

        def track_prefetch(layer, ids):
            events.append(("predict", layer))
            return predict(layer, ids)

        def track_acquire(layer, ids):
            events.append(("demand", layer))
            return acquire(layer, ids)

        monkeypatch.setattr(engine, "prefetch", track_prefetch)
        monkeypatch.setattr(engine, "acquire", track_acquire)
        actual_cache, ref_cache = engine.model.new_cache(), resident.new_cache()
        tokens = torch.tensor([3, 19, 50279, 101], device="cuda")
        for token in tokens:
            ref = resident(token.view(1, 1), cache=ref_cache).logits
            actual = engine.step(token, actual_cache)
            torch.testing.assert_close(actual, ref, rtol=0, atol=1e-2)
            assert not engine.pending
        assert events == [("predict", 2), ("demand", 0), ("demand", 1), ("demand", 2)] * 4
        assert torch.cuda.max_memory_reserved() < 3 * 1024**3
    assert engine.reader.closed and _workers() == before
    (tmp_path / STORE).unlink()


@pytest.mark.parametrize("arm", [ARMS[0], ARMS[-1]])
@torch.inference_mode()
def test_full_context_matches_incremental_decode(arm, tmp_path):
    torch.manual_seed(77)
    cfg = ModelConfig(arm, d_model=64, n_layers=3, d_ff=32, vocab_size=256)
    model = Transformer(cfg).bfloat16().eval()
    inputs = torch.tensor([[11, 20, 101, 5, 6]])
    full = model(inputs)
    export_nvme_store(model, tmp_path)
    with NVMeEngine(tmp_path, "cpu") as engine:
        kv = engine.model.new_cache()
        streamed = torch.cat([engine.step(token, kv) for token in inputs[0]], dim=1)
        torch.testing.assert_close(full.logits, streamed, rtol=0, atol=1e-2)
        assert engine.counters.cache_hits + engine.counters.cache_misses == 5 * 3 * cfg.top_k
        if cfg.prefetch:
            engine.prefetch(2, [0, 1, 2, 3])
    assert not engine.pending and engine.reader.closed


def test_four_arm_cli(packed, tmp_path):
    before = _workers()
    args = ["--preset", "micro_smoke", "--data-dir", str(packed),
            "--run-dir", str(tmp_path)]
    assert main(args) == 0
    report = json.loads((tmp_path / "ablation_report.json").read_text())
    assert report["preset"] == "micro_smoke"
    assert tuple(report["arms"]) == ARMS
    assert (tmp_path / "ablation_report.md").is_file()
    for arm, result in report["arms"].items():
        assert result["gate_passed"] is None
        assert result["training"]["steps"] == 20 and result["training"]["tokens"] > 0
        assert result["validation"]["tokens"] == 4 * 1023
        assert result["training"]["active_expert_fraction"] > 0.9
        root = tmp_path / "micro_smoke" / arm
        assert len((root / "steps.jsonl").read_text().splitlines()) == 20
        assert (root / "checkpoint.pt").is_file()
        assert tuple(result["splits"]) == VAL_SPLITS
        for name, metrics in result["splits"].items():
            assert metrics["ppl"] > 0 and metrics["validation_tokens"] == 1023
            unused = metrics["unused_prefetch_bytes"]
            assert unused == metrics["unused_prefetch_experts"] * result["expert_bytes"]
            assert metrics["nvme_bytes_read"] - unused == metrics["cache_misses"] * result["expert_bytes"] > 0
            assert metrics["prefetch_ready_hits"] <= metrics["prefetch_hits"] <= metrics["cache_misses"]
            assert metrics["wall_tok_per_sec"] > 0
            assert (metrics["prefetch_experts"] > 0) == (arm == ARMS[-1])
            if name == "val_mixed_switch":
                start, = metrics["start_tokens"]
                domains = PackedSplit(packed, name).domains[start:start + metrics["decode_tokens"]]
                assert len(np.unique(domains)) > 1
        (root / "store" / STORE).unlink()
    assert _workers() == before


def test_checkpoint_resume(packed, tmp_path):
    cfg = ModelConfig.micro(ARMS[-1])
    schedule = Schedule(2, 16, 2, random_phase=True)
    cpu = torch.device("cpu")
    root = tmp_path / "interrupt"
    with pytest.raises(KeyboardInterrupt):
        train_arm(cfg, schedule, packed, root, cpu, smoke=True, stop_requested=lambda: True)
    with (root / "steps.jsonl").open("a") as log:
        log.write("incomplete")
    resumed, stats, _ = train_arm(cfg, schedule, packed, root, cpu, smoke=True, resume=True)
    original, reference, _ = train_arm(cfg, schedule, packed, tmp_path / "complete", cpu, smoke=True)
    for param, ref in zip(resumed.parameters(), original.parameters(), strict=True):
        assert torch.equal(param, ref)
    assert torch.equal(stats.counts, reference.counts)
    assert len((root / "steps.jsonl").read_text().splitlines()) == 20
    (root / "steps.jsonl").write_text("incomplete")
    with pytest.raises(ValueError, match="incomplete"):
        train_arm(cfg, schedule, packed, root, cpu, smoke=True, resume=True)


def test_standalone_benchmark_and_manifest(packed, tmp_path):
    cfg = ModelConfig.micro(ARMS[-1])
    manifest = export_nvme_store(Transformer(cfg), tmp_path)
    dest = tmp_path / "physical.json"
    evaluate(["--store", str(tmp_path), "--data-dir", str(packed), "--device", "cpu",
              "--decode-contexts", "2", "--decode-tokens", "4", "--output", str(dest)])
    output = json.loads(dest.read_text())
    for name, row in output["splits"].items():
        assert row["decode_tokens"] == 8
        assert row["cache_hits"] + row["cache_misses"] == 8 * cfg.n_layers * cfg.top_k
        a, b = row["start_tokens"]
        assert a + 4 <= b
        if name == "val_mixed_switch":
            domains = PackedSplit(packed, name).domains
            assert all(domains[i] != domains[i + 3] for i in (a, b))
    manifest["records"][0]["offset"] += 4096
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid expert record"):
        NVMeEngine(tmp_path, "cpu")


def test_failing_prefetch_releases_resources(tmp_path, monkeypatch):
    cfg = ModelConfig.micro(ARMS[-1])
    export_nvme_store(Transformer(cfg), tmp_path)
    before = _workers()

    def fail(*args, **kwargs):
        raise OSError("injected fault")

    with pytest.raises(OSError, match="injected fault"), NVMeEngine(tmp_path, "cpu") as engine:
        monkeypatch.setattr(engine.reader, "read", fail)
        engine.prefetch(2, [0, 1, 2, 3])
        engine.acquire(2, [0, 1, 2, 3])
    assert engine.reader.closed and _workers() == before
    (tmp_path / STORE).unlink()


def test_same_size_token_change_rejected(packed, tmp_path):
    root = tmp_path / "changed"
    shutil.copytree(packed, root)
    with (root / "train.tokens.bin").open("r+b") as tokens:
        byte = tokens.read(1)[0]
        tokens.seek(0)
        tokens.write(bytes([byte ^ 1]))
    with pytest.raises(ValueError, match="manifest"):
        main(["--preset", "micro_smoke", "--data-dir", str(root), "--run-dir", str(tmp_path)])


@pytest.mark.parametrize("length", [513, 1024, 500_000, 30_000_000])
def test_every_target_once(length):
    end = 0
    for start, batch, seq in _batches(length, 4, 512):
        assert start == end and 0 < batch <= 4 and 0 < seq <= 512
        end += batch * seq
    assert end == length - 1


@torch.inference_mode()
def test_cache_conditional_rerouting(tmp_path):
    torch.manual_seed(91)
    cfg = ModelConfig(ARMS[-1], d_model=64, n_layers=3, d_ff=32, vocab_size=256)
    model = Transformer(cfg).bfloat16().eval()
    export_nvme_store(model, tmp_path)
    seq = torch.tensor([4, 9, 12, 4, 9, 12, 7, 15])
    with NVMeEngine(tmp_path, "cpu", reroute_tol=0.0) as eng0:
        out0 = eng0.benchmark(seq)
        kv0 = eng0.model.new_cache()
        logits0 = torch.cat([eng0.step(t, kv0) for t in seq], dim=1)
    with NVMeEngine(tmp_path, "cpu", reroute_tol=0.99) as eng_hi:
        out_hi = eng_hi.benchmark(seq)
    assert out_hi["cache_misses"] <= out0["cache_misses"]
    assert out_hi["nvme_bytes_read"] <= out0["nvme_bytes_read"]
    torch.testing.assert_close(logits0, model(seq.unsqueeze(0)).logits, rtol=0, atol=1e-2)
