"""Unit tests for Phase 2B DeepSeek-V2-Lite MLA+MoE architecture, out-of-VRAM
layer-streamed backward autograd parity, and Direct-I/O NVMe streaming engine.
"""

import torch

from ssd_moe.deepseek import (
    DeepSeekConfig,
    DeepSeekNVMeEngine,
    DeepSeekTransformer,
    export_deepseek_nvme_store,
)
from ssd_moe.olmoe import chunked_teacher_kl


def test_deepseek_micro_nvme_and_kv_cache_parity(tmp_path):
    torch.manual_seed(2026)
    cfg = DeepSeekConfig.micro(prefetch_enabled=True)
    model = DeepSeekTransformer(cfg, resident=True).bfloat16().eval()
    perm = [list(range(0, 8, 2)) + list(range(1, 8, 2))] * cfg.n_moe_layers
    export_deepseek_nvme_store(model, tmp_path, perm)

    tokens = torch.tensor([[7, 19, 33, 102, 4, 88]])
    ref_logits = model(tokens).logits

    for slots in (2, 4):
        with DeepSeekNVMeEngine(tmp_path, device="cpu", cache_slots=slots) as eng:
            kv = eng.model.new_cache(tokens.size(1))
            streamed = torch.cat([eng.step(t, kv) for t in tokens[0]], dim=1)
            torch.testing.assert_close(ref_logits, streamed, rtol=0, atol=2e-2)
            assert eng.counters.cache_hits + eng.counters.cache_misses == tokens.size(1) * cfg.n_moe_layers * cfg.top_k


def test_deepseek_out_of_vram_streamed_autograd_parity():
    torch.manual_seed(777)
    cfg = DeepSeekConfig.micro(prefetch_enabled=True)
    res_model = DeepSeekTransformer(cfg, resident=True)
    res_model.freeze_for_router_distillation()

    # Perturb student gates so KL > 0 and check exact router gradients vs streamed CPU bank
    for blk in res_model.layers:
        if blk.is_moe:
            blk.mlp.gate.weight.data.add_(0.4 * torch.randn_like(blk.mlp.gate.weight))

    stream_model = DeepSeekTransformer(cfg, resident=False, init_weights=False)
    for k, v in res_model.state_dict().items():
        if not k.endswith(".mlp.experts"):
            dict(stream_model.named_parameters()).get(k, stream_model.state_dict()[k]).data.copy_(v)
    for i, blk in enumerate(res_model.layers):
        if blk.is_moe:
            s_blk = stream_model.layers[i]
            s_blk.mlp.teacher_gate_weight.copy_(blk.mlp.teacher_gate_weight)
            s_blk.mlp.cpu_experts = blk.mlp.experts.detach().clone()
    stream_model._gpu_expert_stage = torch.empty((cfg.n_routed_experts, cfg.expert_params))
    tr, tot = 0, 0
    for name, p in stream_model.named_parameters():
        is_r = ".mlp.gate." in name or ".mlp.predictor." in name
        p.requires_grad_(is_r)
        tr += int(is_r) * p.numel()
        tot += p.numel()

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        t_res = res_model(x, use_teacher_gate=True, return_logits=False)
        t_str = stream_model(x, use_teacher_gate=True, return_logits=False)
    torch.testing.assert_close(t_res.normed_hidden, t_str.normed_hidden, rtol=1e-5, atol=1e-5)

    s_res = res_model(x, return_logits=False)
    kl_res = chunked_teacher_kl(s_res.normed_hidden, t_res.normed_hidden, res_model.lm_head.weight, chunk_tokens=8)
    kl_res.backward()

    s_str = stream_model(x, return_logits=False)
    kl_str = chunked_teacher_kl(s_str.normed_hidden, t_str.normed_hidden, stream_model.lm_head.weight, chunk_tokens=8)
    kl_str.backward()

    torch.testing.assert_close(kl_res, kl_str, rtol=1e-5, atol=1e-5)
    for i in range(cfg.first_k_dense_replace, cfg.n_layers):
        g_ref = res_model.layers[i].mlp.gate.weight.grad
        g_str = stream_model.layers[i].mlp.gate.weight.grad
        torch.testing.assert_close(g_ref, g_str, rtol=1e-4, atol=1e-5)
