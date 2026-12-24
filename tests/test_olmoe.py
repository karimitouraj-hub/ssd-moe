"""Unit tests for Phase 2 clean-room OLMoE model, exact chunked KL, and
zero-copy CUDA-pinned Direct-I/O NVMe streaming engine (including cache_slots > top_k).
"""

import torch

from ssd_moe.olmoe import (
    OLMoEConfig,
    OLMoENVMeEngine,
    OLMoETransformer,
    chunked_teacher_kl,
    export_olmoe_nvme_store,
)


def test_olmoe_micro_nvme_parity_and_lru_slots(tmp_path):
    torch.manual_seed(123)
    cfg = OLMoEConfig.micro(prefetch_enabled=True)
    model = OLMoETransformer(cfg, resident=True).bfloat16().eval()
    perm = [list(range(0, 8, 2)) + list(range(1, 8, 2))] * cfg.n_layers
    export_olmoe_nvme_store(model, tmp_path, perm)

    tokens = torch.tensor([[3, 14, 15, 92, 65, 35]])
    ref_logits = model(tokens).logits

    # Test both zero-slack cache_slots=top_k (2) and slack cache_slots=4 (50%)
    for slots in (2, 4):
        with OLMoENVMeEngine(tmp_path, device="cpu", cache_slots=slots) as eng:
            kv = eng.model.new_cache(tokens.size(1))
            streamed = torch.cat([eng.step(t, kv) for t in tokens[0]], dim=1)
            torch.testing.assert_close(ref_logits, streamed, rtol=0, atol=1e-2)
            assert eng.counters.cache_hits + eng.counters.cache_misses == tokens.size(1) * cfg.n_layers * cfg.top_k


def test_olmoe_router_distillation_freeze_and_chunked_kl():
    torch.manual_seed(456)
    cfg = OLMoEConfig.micro(prefetch_enabled=True)
    model = OLMoETransformer(cfg, resident=True)
    trainable, total = model.freeze_for_router_distillation()
    assert trainable == cfg.n_layers * 2 * (cfg.n_experts * cfg.d_model)
    assert trainable < total

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        t_out = model(x, use_teacher_gate=True, return_logits=False)
    # Perturb student gate non-uniformly (uniform shift leaves softmax invariant!)
    model.layers[0].mlp.gate.weight.data.add_(0.5 * torch.randn_like(model.layers[0].mlp.gate.weight))
    s_out = model(x, return_logits=False, grad_checkpoint=True)
    kl = chunked_teacher_kl(s_out.normed_hidden, t_out.normed_hidden, model.lm_head.weight, chunk_tokens=8)
    assert kl.item() > 0.0
    kl.backward()
    assert model.layers[0].mlp.gate.weight.grad is not None
    assert model.layers[0].mlp.experts.grad is None
