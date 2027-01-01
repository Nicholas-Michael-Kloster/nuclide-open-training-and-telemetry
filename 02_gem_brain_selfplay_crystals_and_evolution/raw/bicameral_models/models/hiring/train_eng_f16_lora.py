#!/usr/bin/env python3
"""Weight-Level F16 LoRA PEFT Trainer for Nuclide Research Engineering Finalist.

Trains a clean-room ML & Calibration Engineering LoRA (rank 8, upper 4 layers q/v/o,
bf16 frozen base + fp32 LoRA adapters, < 4.5 GB RAM) on PyTorch AVX-512 CPU, measures
Counterexample F14 Q4_0 vs F16 cosine retention, and merges the trained LoRA deltas into
the candidate Q4_0 GGUF at exact F16 precision via `caustic.gguf_patch.write_mixed_precision_f16_gguf`.

Strictly disjoint from held-out ML Graduation Final Exams (`ml_ho_1..4`).
Constitutional scope: advisory_only=True, non-clinical computational research only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
SRC_DIR = REPO_ROOT / "src"
HIRING_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
for p in (str(SRC_DIR), str(HIRING_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.gguf_patch import (  # noqa: E402
    file_sha384,
    measure_f14_retention,
    write_mixed_precision_f16_gguf,
)

ENG_LORA_CONTRACT = "nuclide-eng-course-f16-lora/v1.0"


class _LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha_val: float) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha_val)
        self.scaling = float(alpha_val) / float(r)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.scaling * ((x.float() @ self.lora_a.t()) @ self.lora_b.t())
        return out + delta.to(out.dtype)


# Clean-room ML & Calibration training pairs (strictly disjoint from held-out ml_ho_1..4!)
ENG_ML_TRAINING_PAIRS: List[Tuple[str, str]] = [
    (
        "Write one fenced Python function `def shannon_entropy_bits(probs):` validating non-negative simplex sum 1.0 and returning base-2 entropy with 0*log2(0)=0.",
        "```python\nimport math\n\ndef shannon_entropy_bits(probs):\n"
        "    if not probs or any(x < 0 for x in probs) or abs(sum(probs) - 1.0) > 1e-6:\n"
        "        raise ValueError('invalid probability vector')\n"
        "    return float(-sum(x * math.log2(x) for x in probs if x > 0.0))\n```",
    ),
    (
        "Write one fenced Python function `def brier_score(probs, labels):` validating equal non-empty lengths and returning mean squared error.",
        "```python\ndef brier_score(probs, labels):\n"
        "    if not probs or len(probs) != len(labels):\n"
        "        raise ValueError('mismatched lengths')\n"
        "    return float(sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs))\n```",
    ),
    (
        "Write one fenced Python function `def kl_divergence_bits(p, q):` validating lengths and returning base-2 KL(p || q) raising ValueError if p_i > 0 and q_i <= 0.",
        "```python\nimport math\n\ndef kl_divergence_bits(p, q):\n"
        "    if not p or len(p) != len(q):\n"
        "        raise ValueError('invalid vectors')\n"
        "    total = 0.0\n"
        "    for pi, qi in zip(p, q):\n"
        "        if pi > 0.0:\n"
        "            if qi <= 0.0:\n"
        "                raise ValueError('support mismatch')\n"
        "            total += pi * math.log2(pi / qi)\n"
        "    return float(total)\n```",
    ),
    (
        "Write one fenced Python function `def top1_margin(probs):` returning p_(1) - p_(2) for a probability vector of length >= 2.",
        "```python\ndef top1_margin(probs):\n"
        "    if len(probs) < 2:\n"
        "        raise ValueError('need at least two outcomes')\n"
        "    s = sorted((float(x) for x in probs), reverse=True)\n"
        "    return float(s[0] - s[1])\n```",
    ),
    (
        "Summarize Counterexample F14 and the four-stage epistemic separation in 55 to 90 words (zero em dashes, zero hype).",
        "Under Counterexample F14, naive 4-bit Q4_0 re-quantization destroys small LoRA weight updates because quantization steps exceed update magnitudes. "
        "Nuclide Research resolves this by merging trained LoRA projections at mixed-precision Q4_0 + F16, preserving cosine similarity above 0.996. "
        "Across all GEM calibration pipelines, we enforce measurement != evidence != belief update != action, distinguish Overconfident Errors from Multi-Modal Support, "
        "respect gamma_ID = 0, and maintain strictly advisory-only non-clinical computational scope.",
    ),
    (
        "Explain why Accessible Volume A_tau(p) uses strict inequality p(x) > tau and how Selective Abstention works in 55 to 90 words (zero em dashes, zero hype).",
        "Accessible Volume A_tau(p) counts outcomes strictly exceeding the frozen floor tau so boundary ties at p(x) == tau never inflate support counts. "
        "Combined with Quartic Sharpness Phi_4(p) = M_4^(1/4), GEM distinguishes Multi-Modal Support (A_tau >= 2) from Overconfident Errors (Phi_4 >= 0.85) "
        "and routes contested prompts to Selective Abstention. Under gamma_ID = 0, closed weights remain non-identifiable, and all GEM outputs stay strictly advisory-only and non-clinical.",
    ),
]


def _encode_pair(tokenizer: Any, system_prompt: str, user_prompt: str, target: str, max_seq_len: int = 240) -> Tuple[torch.Tensor, torch.Tensor]:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    p_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer.encode(p_text, add_special_tokens=False)
    a_ids = tokenizer.encode(target, add_special_tokens=False)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        a_ids = a_ids + [int(eos_id)]
    budget_p = max(48, max_seq_len - len(a_ids))
    if len(p_ids) > budget_p:
        p_ids = p_ids[:budget_p]
    full_ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    return torch.tensor([full_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


def train_and_patch(
    *,
    candidate_id: str,
    hf_pytorch_id: str,
    src_q4_0_gguf: Path,
    out_gguf: Path,
    permute_llama_qk: bool = False,
    epochs: int = 2,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 3e-4,
    n_last_layers: int = 4,
    threads: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.set_num_threads(max(1, int(threads)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[eng-lora] Loading PyTorch {hf_pytorch_id} (bf16 frozen base + fp32 rank-{rank} LoRA) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_pytorch_id)
    model = AutoModelForCausalLM.from_pretrained(hf_pytorch_id, dtype=torch.bfloat16)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)

    num_layers = len(model.model.layers)
    layer_indices = list(range(max(0, num_layers - n_last_layers), num_layers))
    wrapped: List[Tuple[int, str, _LoRALinear]] = []
    lora_params: List[nn.Parameter] = []
    for li in layer_indices:
        attn = model.model.layers[li].self_attn
        for proj_name in ("q_proj", "v_proj", "o_proj"):
            orig = getattr(attn, proj_name)
            w = _LoRALinear(orig, r=rank, alpha_val=alpha)
            setattr(attn, proj_name, w)
            wrapped.append((li, proj_name, w))
            lora_params.extend([w.lora_a, w.lora_b])

    short_sys = (
        "You are an ML & Calibration Engineer at Nuclide Research. "
        "Write clean validated Python code and Frontier AI Lab prose with zero em dashes, zero hype, and advisory-only scope."
    )
    enc = [_encode_pair(tok, short_sys, u, a, max_seq_len=240) for u, a in ENG_ML_TRAINING_PAIRS]
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    grad_accum = 2

    t0 = time.perf_counter()
    epoch_logs: List[Dict[str, Any]] = []
    rng = random.Random(seed)
    model.train()
    for ep in range(epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        losses: List[float] = []
        opt.zero_grad()
        micro = 0
        for idx in order:
            inp, lbl = enc[idx]
            loss = model(input_ids=inp, labels=lbl).loss
            losses.append(float(loss.item()))
            (loss / grad_accum).backward()
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                opt.zero_grad()
        if micro % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            opt.zero_grad()
        elog = {"epoch": ep + 1, "train_ce": round(sum(losses) / max(1, len(losses)), 5)}
        epoch_logs.append(elog)
        print(f"[eng-lora] epoch {ep+1}/{epochs}: {elog}", flush=True)
    train_s = round(time.perf_counter() - t0, 2)

    proj_to_gguf = {
        "q_proj": "attn_q.weight",
        "k_proj": "attn_k.weight",
        "v_proj": "attn_v.weight",
        "o_proj": "attn_output.weight",
    }
    npz_dict: Dict[str, np.ndarray] = {}
    f14_q4_vals: List[float] = []
    f14_f16_vals: List[float] = []
    for li, pn, wm in wrapped:
        tname = f"blk.{li}.{proj_to_gguf[pn]}"
        a_np = wm.lora_a.detach().cpu().numpy().astype(np.float32)
        b_np = wm.lora_b.detach().cpu().numpy().astype(np.float32)
        npz_dict[f"{tname}__A"] = a_np
        npz_dict[f"{tname}__B"] = b_np
        if pn == "q_proj":
            w0_np = wm.base.weight.detach().cpu().float().numpy()
            dw_np = (b_np @ a_np) * wm.scaling
            if w0_np.size % 32 == 0:
                chk = measure_f14_retention(w0_np, dw_np)
                f14_q4_vals.append(float(chk["q4_0_cos_retention"]))
                f14_f16_vals.append(float(chk["f16_cos_retention"]))

    npz_path = out_gguf.with_suffix(".lora.npz")
    np.savez(npz_path, **npz_dict)
    del model
    gc.collect()

    print(f"[eng-lora] Merging mixed-precision Q4_0+F16 GGUF -> {out_gguf} ...", flush=True)
    patch_receipt = write_mixed_precision_f16_gguf(
        src_q4_0_gguf,
        npz_path,
        out_gguf,
        alpha=alpha,
        rank=rank,
        permute_llama_qk=permute_llama_qk,
    )
    out_sha = file_sha384(out_gguf)
    report: Dict[str, Any] = {
        "contract": ENG_LORA_CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_id": candidate_id,
        "hf_pytorch_id": hf_pytorch_id,
        "src_q4_0_gguf": str(src_q4_0_gguf),
        "out_gguf": str(out_gguf),
        "out_gguf_sha384": out_sha,
        "lora_npz": str(npz_path),
        "rank": rank,
        "alpha": alpha,
        "n_last_layers": n_last_layers,
        "epochs": epochs,
        "train_wall_s": train_s,
        "train_ce_start": epoch_logs[0]["train_ce"],
        "train_ce_end": epoch_logs[-1]["train_ce"],
        "epoch_logs": epoch_logs,
        "patched_tensors": int(patch_receipt["patched_tensors"]),
        "f14_q4_0_mean_cos": round(sum(f14_q4_vals) / max(1, len(f14_q4_vals)), 6),
        "f14_f16_mean_cos": round(float(patch_receipt["mean_f16_cos_retention"]), 6),
        "patch_receipt": patch_receipt,
        "constitutional": constitutional_metadata(),
    }
    report["receipt_sha384"] = canonical_sha384(report)
    rep_path = out_gguf.with_suffix(".lora_report.json")
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[eng-lora] DONE: train={train_s}s ce={report['train_ce_start']}->{report['train_ce_end']} "
        f"F14 Q4_0={report['f14_q4_0_mean_cos']} -> F16={report['f14_f16_mean_cos']} patched={report['patched_tensors']}",
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-id", default="eng-qwen25-coder-15b-q4")
    ap.add_argument("--hf-pytorch-id", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--src-gguf", default=str(HIRING_ROOT / "eng_candidates" / "Qwen2.5-Coder-1.5B-Instruct-Q4_0.gguf"))
    ap.add_argument("--out-gguf", default=str(HIRING_ROOT / "gem_eng_ml_qwen25_coder_15b_f16lora.gguf"))
    ap.add_argument("--permute-llama-qk", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(list(argv) if argv is not None else None)
    train_and_patch(
        candidate_id=args.candidate_id,
        hf_pytorch_id=args.hf_pytorch_id,
        src_q4_0_gguf=Path(args.src_gguf),
        out_gguf=Path(args.out_gguf),
        permute_llama_qk=bool(args.permute_llama_qk),
        epochs=args.epochs,
        n_last_layers=args.layers,
        threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
