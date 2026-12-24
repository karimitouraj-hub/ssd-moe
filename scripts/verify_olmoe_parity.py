"""Verify exact logit parity between official HuggingFace OlmoeForCausalLM and
our clean-room OLMoETransformer + measure RTX 5080 peak VRAM and initial loss scales.
"""

from __future__ import annotations

import gc
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import OlmoeForCausalLM

from ssd_moe.data import PackedSplit
from ssd_moe.losses import balance_loss, lookahead_loss, working_set_loss
from ssd_moe.olmoe import chunked_teacher_kl, load_pretrained_olmoe


MODEL_DIR = Path(r"C:\Users\karim\ssd_moe\models\OLMoE-1B-7B-0924")
DATA_DIR = Path(r"C:\Users\karim\ssd_moe\data\packed")


def main() -> int:
    # 1. Exact HuggingFace reference logits on real validation tokens
    val_split = PackedSplit(DATA_DIR, "val_prose")
    real_tokens = torch.from_numpy(val_split.tokens[:64].astype("int64")).unsqueeze(0)

    print("Loading official HuggingFace OlmoeForCausalLM on CUDA (BF16)...", flush=True)
    t0 = perf_counter()
    hf = OlmoeForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        ref_logits = hf(real_tokens.cuda()).logits.float().cpu()
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    print(f"HF CUDA forward done in {perf_counter() - t0:.1f}s", flush=True)

    # 2. Load our clean-room OLMoETransformer onto CUDA
    print("Loading clean-room OLMoETransformer onto CUDA (BF16)...", flush=True)
    t1 = perf_counter()
    model = load_pretrained_olmoe(MODEL_DIR, device="cuda", dtype=torch.bfloat16, prefetch_enabled=True)
    model.eval()
    print(f"Clean-room CUDA load done in {perf_counter() - t1:.1f}s", flush=True)

    with torch.no_grad():
        our_logits = model(real_tokens.cuda()).logits.float().cpu()

    max_diff = float((ref_logits - our_logits).abs().max())
    mean_diff = float((ref_logits - our_logits).abs().mean())
    top1_agree = float((ref_logits.argmax(-1) == our_logits.argmax(-1)).float().mean()) * 100.0
    ref_ce = float(torch.nn.functional.cross_entropy(ref_logits[0, :-1], real_tokens[0, 1:]))
    our_ce = float(torch.nn.functional.cross_entropy(our_logits[0, :-1], real_tokens[0, 1:]))
    print(
        f"6.9B PARITY: max_abs_diff={max_diff:.5f}, mean_abs_diff={mean_diff:.5f}, "
        f"top1_agree={top1_agree:.2f}%, HF_CE={ref_ce:.5f} vs OUR_CE={our_ce:.5f}",
        flush=True,
    )
    if top1_agree < 98.0 or abs(ref_ce - our_ce) > 0.01:
        raise RuntimeError(f"Parity check failed: max_diff={max_diff}, top1={top1_agree}%, CE diff={abs(ref_ce-our_ce)}")

    # 3. Freeze for router distillation and measure 1 training step VRAM & speed on real data
    tr, tot = model.freeze_for_router_distillation()
    print(f"Trainable router+lookahead params: {tr:,} / {tot:,} ({100.0 * tr / tot:.4f}%)", flush=True)

    train_split = PackedSplit(DATA_DIR, "train")
    x, _, _ = (v.cuda() for v in train_split.batch(0, 4, 512))
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    step_t0 = perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t_out = model(x, use_teacher_gate=True, return_logits=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s_out = model(x, return_logits=False, grad_checkpoint=True)
        kl = chunked_teacher_kl(s_out.normed_hidden, t_out.normed_hidden, model.lm_head.weight)
        ws = working_set_loss(s_out.probs, 64, 0)
        la = lookahead_loss(s_out.probs, s_out.predictions, 0.35)
        bal = balance_loss(s_out.probs, s_out.indices)
        loss = kl + 0.01 * bal + 0.004 * ws + 0.05 * la
    loss.backward()
    torch.cuda.synchronize()
    step_ms = 1000.0 * (perf_counter() - step_t0)
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    print(
        f"4x512 (2,048 tok) microbatch: {step_ms:.1f} ms ({2048.0 / (step_ms / 1000.0):,.0f} tok/s) | "
        f"Peak alloc={peak_gib:.2f} GiB, reserved={res_gib:.2f} GiB",
        flush=True,
    )
    print(
        f"Initial real-data scales: KL={float(kl):.6f}, Balance={float(bal):.4f}, "
        f"WS(W=64)={float(ws):.2f} / 64, Lookahead(Δ=2)={float(la):.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
