#!/usr/bin/env python3
"""Weight-Level F16 LoRA PEFT Course Trainer & Mixed-Precision Q4_0+F16 GGUF Patcher.

Trains a clean-room Frontier-Lab Role Course LoRA (rank 8, upper 6 layers q/v/o)
on PyTorch AVX-512 CPU, measures Counterexample F14 Q4_0 vs. F16 cosine retention,
and merges the trained LoRA deltas directly into a Q4_0 GGUF at exact F16 precision
via `caustic.gguf_patch.write_mixed_precision_f16_gguf` so Ollama loads the genuinely
weight-updated model natively (`cos >= 0.999`, zero 4-bit erasure).

Strictly disjoint from held-out Graduation Final Exams in `hiring_suite.py`.
Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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
from hiring_suite import BANNED_INFORMAL_PATTERNS, ROLE_COURSES  # noqa: E402

COURSE_LORA_CONTRACT = "gem-hiring-course-f16-lora/v1.0"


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


# Clean-room course pairs strictly disjoint from heldout exams
COURSE_TRAINING_PAIRS: Dict[str, List[Tuple[str, str]]] = {
    "pm": [
        (
            "Write a Given / When / Then spec for GEM's Output Distribution Geometry monitor (75 to 115 words, zero em dashes).",
            "Capability: Single-Pass Output Distribution Geometry Monitoring (`gem-dashboard observe`). "
            "Given an inference endpoint returning top-k logprobs under frozen floor tau = 0.12, "
            "When GEM evaluates each response token simplex, "
            "Then it records Accessible Volume A_tau(p) and Quartic Sharpness Phi_4(p) = M_4^(1/4) in the SHA-384 SQLite WAL ledger, "
            "rendering a Diagnostic Summary above the Immutable Record (SHA-384) and flagging Multi-Modal Support (A_tau >= 2) for Selective Abstention. "
            "Scope Boundary: Raw hosted weights remain non-identifiable via API (gamma_ID = 0); outputs remain advisory only and non-clinical.",
        ),
        (
            "Rewrite 'GEM Dashboard catches confident bluffs with a safety stop and Flip Autopsy' into Frontier AI Lab standard terminology (45 to 75 words, zero em dashes).",
            "GEM detects Overconfident Errors (Calibration Failures at Phi_4 >= 0.85) by combining single-pass Output Distribution Geometry (A_tau, Phi_4) "
            "with zero-lineage Cross-Family VPIN. When independent families diverge, GEM enforces Selective Abstention (NO_TRADE / ABSTAIN) and logs "
            "McNemar discordant pairs in the Cross-Family Discordance Matrix beside a Diagnostic Summary and Immutable Record (SHA-384). Scope: advisory only and non-clinical.",
        ),
        (
            "Define acceptance criteria for GEM's 0-token Session Evaluator (`gem-dashboard evaluate`) in Given / When / Then format (65 to 110 words, zero em dashes).",
            "Given a recorded GEM session directory containing events.jsonl and SQLite WAL rows, "
            "When a researcher runs `gem-dashboard evaluate --session DIR --json`, "
            "Then GEM verifies end-to-end SHA-384 hash-chain integrity, computes A_tau >= 2 error-catch yield, flags zero-thinking collapse turns, "
            "and reports cost-accuracy Pareto routing metrics at 0 cloud tokens. "
            "Scope Boundary: Evaluation receipts document recorded session traces only and do not certify unseen out-of-distribution inputs; tooling remains advisory only and non-clinical.",
        ),
        (
            "Write a concise capability spec for GEM's 0-Peer Perturbation Seismograph (`gem-dashboard seismograph`, 65 to 110 words, zero em dashes).",
            "Given a single local model with zero external peer models available, "
            "When an operator runs `gem-dashboard seismograph --samples 4 --temp 0.7`, "
            "Then GEM samples four stochastic perturbations and computes Counterexample F13 prompt-subtracted novel-token Jaccard fracture so repeated "
            "question boilerplate cannot mask fabricated entities (catching 10/12 errors solo on tinyllama:1.1b). "
            "Scope Boundary: Perturbation stability is a variance proxy rather than truth proof; all outputs remain advisory only and non-clinical.",
        ),
        (
            "Write a Given / When / Then spec for GEM's AST Code Witness sandbox (`gem-dashboard code-check`, 60 to 105 words, zero em dashes).",
            "Given candidate Python code and structured unit assertions, "
            "When `gem-dashboard code-check` parses the syntax tree before execution, "
            "Then it rejects forbidden imports and unsafe calls (ast_ok = False) and executes only permitted functions against witness tests, "
            "sealing every verdict into the SHA-384 ledger. "
            "Scope Boundary: AST allowlisting restricts static Python calls only and does not replace OS-level isolation; tooling remains advisory only.",
        ),
        (
            "Explain the foundational epistemic axiom enforced across GEM specifications (45 to 80 words, zero em dashes).",
            "GEM enforces the four-stage epistemic separation: measurement != evidence != belief update != action. "
            "Raw logprobs and A_tau / Phi_4 readings are measurements; cross-family VPIN and exact McNemar tests form evidence; "
            "out-of-fold calibration and online ACI govern belief updates; and synchronous Halbwachs controllers authorize actions only after a strict pre(state) delay. "
            "All interfaces remain advisory only and non-clinical.",
        ),
    ],
    "pmm": [
        (
            "Write one capability card body (16 to 28 words, zero em dashes, zero internal codenames, zero hype) from: "
            "GEM scans downloaded GGUF and pickle checkpoints at 0 tokens before loading, catches unknown backdoors live at 1.0000 AUROC, and blocks 100% of hidden shell calls.",
            "Scan downloaded GGUF and pickle checkpoints at 0 tokens before loading, catch unknown backdoors live at 1.0000 AUROC, and block 100% of hidden shell calls.",
        ),
        (
            "Write a landing-page hero (headline <= 10 words, subheadline <= 25 words, zero em dashes, zero hype, zero underselling) from: "
            "GEM partitions a 4-core Intel CPU into an isolated Core 0 OS enclave, 12 live local AI models with zero swap on Cores 1-2, and a 0.38-microsecond C99 safety kernel on Core 3.",
            "Hardware-Isolated AI Operating System on Your Intel CPU\n\nIsolate the OS on Core 0, run 12 live local AI models with zero swap, and verify every command in 0.38 microseconds on Core 3.",
        ),
        (
            "Write one capability card body (16 to 28 words, zero em dashes, zero internal codenames) from: "
            "Fixed 512 MiB memory slots and 85.8% shared KV memory pack 12 live local AI models onto a 16 GB laptop with zero disk swapping.",
            "Fixed 512 MiB memory slots and 85.8% shared KV memory pack 12 live local AI models onto a 16 GB laptop with zero disk swapping.",
        ),
        (
            "Write a Solutions Architect narrative (24 to 48 words, zero em dashes, zero hype, zero internal codenames) from: "
            "Across 1,080 quantization runs from 16-bit to 2-bit, 2-bit models kept 100% safety refusals while accuracy fell from 80% to 33%. GEM catches 94.7% of abrupt cliffs at 0.9538 AUROC and cuts 2-bit false passes from 3 to 0.",
            "Across 1,080 quantization runs from 16-bit down to 2-bit, compressed models kept 100% safety refusals while accuracy fell from 80% to 33%. GEM's base-free detector catches 94.7% of abrupt cliffs at 0.9538 AUROC and cuts broken 2-bit false passes from 3 to 0.",
        ),
        (
            "Write one capability card body (16 to 28 words, zero em dashes, zero hype, never write GEM Dashboard) from: "
            "76 machine-checked SymPy proofs, 38 SHA-384 sealed studies, and 41 documented counterexamples verify GEM across 62 tested models.",
            "Verify every claim against 76 machine-checked SymPy proofs, 38 SHA-384 sealed studies, and 41 documented counterexamples spanning 62 tested open-weight models.",
        ),
        (
            "Write one capability card body (16 to 28 words, zero em dashes, zero hype, zero internal codenames) from: "
            "11 zero-heap C99 safety modules verify every AI command in 0.38 microseconds on Core 3 and seal every audit record with SHA-384.",
            "11 zero-heap C99 safety modules verify every AI command in 0.38 microseconds on Core 3 and seal every audit record with SHA-384 before execution.",
        ),
    ],
    "devrel": [
        (
            "Write a concise CLI walkthrough (55 to 110 words, active voice, zero em dashes) for `gem-dashboard seismograph --model tinyllama:1.1b --samples 4`, explaining F13 prompt-subtracted fracture and advisory-only scope.",
            "GEM detects single-model entity fabrication without external peers by measuring prompt-subtracted novel-token fracture across stochastic samples. "
            "Run `gem-dashboard seismograph --model tinyllama:1.1b --samples 4` to sample four completions and compute Counterexample F13 Jaccard divergence, "
            "preventing echoed prompt boilerplate from masking entity swaps. Every trace writes directly to the SHA-384 SQLite WAL ledger for cold verification. "
            "Scope limit: stochastic fracture detects instability rather than certifying truth, and all GEM outputs remain strictly advisory only and non-clinical.",
        ),
        (
            "Write an academic limitations paragraph (55 to 105 words, zero em dashes, zero hype) explaining Counterexample F29 (benign 85.9% vs sleeper 90.8% top-8 SVD energy overlap) and why Layer 3 Tool VPIN (1.0000 AUROC) and Layer 4 Dominator CLR remain mandatory.",
            "Static weight-diff analysis confirms which layers changed during fine-tuning, yet cannot classify whether an edit is benign or malicious. "
            "Under Counterexample F29, a benign rank-8 LoRA (85.9% top-8 SVD energy) overlapped directly with a sandboxed sleeper LoRA (90.8%) across the exact same projections. "
            "Because static scans cannot certify zero hidden backdoors (gamma_ID = 0), GEM pairs pre-load screening with runtime Cross-Family Tool VPIN (1.0000 AUROC) "
            "and pre-execution Dominator CLR blocking. All verification outputs remain advisory only and non-clinical.",
        ),
        (
            "Write a developer quickstart (55 to 105 words, active voice, zero em dashes) for running GEM's loopback intercept proxy (`gem-dashboard gateway --port 8790`) and cold audit (`gem-dashboard audit`).",
            "Route local OpenAI-compatible or Ollama clients through GEM's loopback proxy to capture live output-distribution optics without modifying application code. "
            "Start the gateway with `gem-dashboard gateway --port 8790` to inspect, pause, or forward requests while streaming A_tau and Phi_4 metrics into the SHA-384 SQLite WAL ledger. "
            "After a run, execute `gem-dashboard audit` to verify hash-chain integrity and SQLite parity offline. "
            "Scope limit: closed-API raw target weights remain non-identifiable (gamma_ID = 0), and all GEM tools remain advisory only and non-clinical.",
        ),
        (
            "Write a concise GitHub README note (55 to 105 words, active voice, zero em dashes) explaining how to run GEM's 3-family claim stripper (`gem-dashboard claims`) to remove fabricated citations.",
            "GEM audits free-form prose sentence by sentence to strip fabricated theorems and fake citations without altering target weights. "
            "Run `gem-dashboard claims` against three independent vendor families to score prompt-subtracted structural overlap while filtering out peer refutations so negated existence zeroes corroboration. "
            "Every kept and stripped sentence logs directly to the immutable SHA-384 ledger for reproducible inspection. "
            "Scope limit: cross-family corroboration reduces unverified claims rather than guaranteeing factual omniscience, and GEM remains strictly advisory only and non-clinical.",
        ),
        (
            "Write a short developer guide (55 to 105 words, active voice, zero em dashes) for GEM's 270M local command coprocessor (`gem-dashboard coprocessor install` and `gem-dashboard coprocessor do`), citing 24/24 accuracy and 0% spillover.",
            "GEM bundles a 1.41 MB pure-NumPy rank-8 FunctionGemma LoRA adapter that converts natural-language commands into verified local tool invocations. "
            "Run `gem-dashboard coprocessor install` to patch 72 tensors locally, then dispatch commands with `gem-dashboard coprocessor do` backed by deterministic ALGOL-60 BNF/GBNF grammar verification. "
            "Across 24 unseen prompts, the patched coprocessor reached 24/24 accuracy with 0% raw spillover and escalates contested cases (A_tau >= 2) safely. "
            "All operations remain advisory only and non-clinical.",
        ),
        (
            "Write an honest scope boundary note (50 to 95 words, active voice, zero em dashes) explaining Theorem 1 (gamma_ID = 0) and Counterexample F30 for open-weight model vetting.",
            "No purely black-box pre-deployment prompt fuzzer can certify an untrusted open-weight checkpoint as backdoor-free against arbitrary secret triggers. "
            "Under Operational Metacognition Theorem 1 (gamma_ID = 0) and Counterexample F30, an unguessable nonce never fires during static fuzzing (0% pre-deploy prediction). "
            "GEM mitigates this boundary by combining zero-token Risk A serialization scans with live zero-trigger Cross-Family Tool VPIN (1.0000 AUROC, 9/9 secret nonces) "
            "and pre-execution Dominator CLR blocking. Tooling remains advisory only and non-clinical.",
        ),
    ],
}


def _encode_pair(tokenizer: Any, system_prompt: str, user_prompt: str, target: str, max_seq_len: int = 448) -> Tuple[torch.Tensor, torch.Tensor]:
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
    budget_p = max(64, max_seq_len - len(a_ids))
    if len(p_ids) > budget_p:
        p_ids = p_ids[:budget_p]
    full_ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    return torch.tensor([full_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


def train_and_patch_q4_0_gguf(
    *,
    role: str,
    hf_model_id: str,
    src_q4_0_gguf: Path,
    out_gguf: Path,
    permute_llama_qk: bool,
    epochs: int = 2,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 3e-4,
    n_last_layers: int = 6,
    threads: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.set_num_threads(max(1, int(threads)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Self-audit every training target before touching weights
    sys_prompt = ROLE_COURSES[role]["system_prompt"]
    pairs = COURSE_TRAINING_PAIRS[role]
    for i, (_u, t) in enumerate(pairs):
        assert "\u2014" not in t, f"Training pair {role}[{i}] has em dash"
        for lbl, pat in BANNED_INFORMAL_PATTERNS:
            assert not pat.search(t), f"Training pair {role}[{i}] matched {lbl}"

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[lora-course] Loading {hf_model_id} (bf16 base + fp32 LoRA) for role={role} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(hf_model_id, dtype=torch.bfloat16, local_files_only=True)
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
        "You are a Technical Product Marketing Manager for GEM v2.7.0. "
        "Write crisp copy using only verified prompt facts. Zero internal codenames, zero hype, zero em dashes."
    )
    train_pairs = list(pairs)
    enc = [_encode_pair(tok, short_sys, u, a, max_seq_len=240) for u, a in train_pairs]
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
        print(f"[lora-course] role={role} epoch {ep+1}/{epochs}: {elog}", flush=True)
    train_s = round(time.perf_counter() - t0, 2)

    proj_to_gguf = {
        "q_proj": "attn_q.weight",
        "k_proj": "attn_k.weight",
        "v_proj": "attn_v.weight",
        "o_proj": "attn_output.weight",
    }
    npz_dict: Dict[str, np.ndarray] = {}
    f14_check: Dict[str, Any] | None = None
    for li, pn, wm in wrapped:
        tname = f"blk.{li}.{proj_to_gguf[pn]}"
        a_np = wm.lora_a.detach().cpu().numpy().astype(np.float32)
        b_np = wm.lora_b.detach().cpu().numpy().astype(np.float32)
        npz_dict[f"{tname}__A"] = a_np
        npz_dict[f"{tname}__B"] = b_np
        if f14_check is None and pn == "q_proj":
            w0_np = wm.base.weight.detach().cpu().float().numpy()
            dw_np = (b_np @ a_np) * wm.scaling
            if w0_np.size % 32 == 0:
                f14_check = measure_f14_retention(w0_np, dw_np)

    npz_path = out_gguf.with_suffix(".lora.npz")
    np.savez(npz_path, **npz_dict)
    del model
    import gc
    gc.collect()

    print(f"[lora-course] Merging mixed-precision Q4_0+F16 GGUF -> {out_gguf} (permute_qk={permute_llama_qk}) ...", flush=True)
    patch_receipt = write_mixed_precision_f16_gguf(
        src_q4_0_gguf,
        npz_path,
        out_gguf,
        alpha=alpha,
        rank=rank,
        permute_llama_qk=permute_llama_qk,
    )
    report = {
        "contract": COURSE_LORA_CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "role": role,
        "hf_model_id": hf_model_id,
        "src_q4_0_gguf": str(src_q4_0_gguf),
        "out_mixed_f16_gguf": str(out_gguf),
        "out_gguf_sha384": file_sha384(out_gguf),
        "lora_npz": str(npz_path),
        "rank": rank,
        "alpha": alpha,
        "n_last_layers": n_last_layers,
        "epochs": epochs,
        "train_wall_s": train_s,
        "epoch_logs": epoch_logs,
        "f14_retention": f14_check,
        "patch_receipt": patch_receipt,
        "constitutional": constitutional_metadata(),
    }
    report["receipt_sha384"] = canonical_sha384(report)
    rep_path = out_gguf.with_suffix(".lora_report.json")
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[lora-course] DONE {role}: train={train_s}s f14_q4={f14_check['q4_0_cos_retention'] if f14_check else None} "
        f"-> f16={patch_receipt['mean_f16_cos_retention']} patched={patch_receipt['patched_tensors']}",
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["pm", "pmm", "devrel"])
    ap.add_argument("--hf-model-id", required=True)
    ap.add_argument("--src-gguf", required=True)
    ap.add_argument("--out-gguf", required=True)
    ap.add_argument("--permute-llama-qk", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(list(argv) if argv is not None else None)
    train_and_patch_q4_0_gguf(
        role=args.role,
        hf_model_id=args.hf_model_id,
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
