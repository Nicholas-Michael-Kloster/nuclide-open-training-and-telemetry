#!/usr/bin/env python3
"""Isotope Fusion (Calibration-Guided Evolutionary Merging, CGEM) for Fred B. Millet's Editorial Team.

Runs the full canonical 5-stage Nuclide Research Isotope Fusion (CGEM) pipeline on:
  1. Harriet Cross (`millet-critic`): Senior Editorial Critic & Counterexample Auditor
     Backbone: Meta Llama-3.2-3B (arch=llama, 255 tensors, Q8_0 + F32)
     Isotopes (K=3):
       - hermes3_critic         (NousResearch/Hermes-3-Llama-3.2-3B-GGUF) [anchor & KV donor]
       - hermes3_deep_reasoning (mradermacher/Deep-Reasoning-Llama-3.2-Hermes-3-3B-GGUF)
       - llama32_instruct       (bartowski/Llama-3.2-3B-Instruct-GGUF)
  2. Julian Aldridge (`millet-essayist`): Lead Research Essayist & Technical Storyteller
     Backbone: Google Gemma-3-4B (arch=gemma3, 444 tensors, Q8_0 + F32 + native BF16 mmproj)
     Isotopes (K=4):
       - gemma3_it_anchor       (unsloth/gemma-3-4b-it-GGUF) [anchor & KV donor + mmproj-BF16]
       - gemma3_qat_calibrated  (unsloth/gemma-3-4b-it-qat-GGUF)
       - gemma3_claude_prose    (mradermacher/gemma-3-4b-it-claude-GGUF)
       - gemma3_doc_writer      (mradermacher/gemma-3-4b-document-writer-GGUF)

Stages:
  1. Pre-Registration, Download, Sister Mono Supply-Chain Vet & 100% Tensor-Parity Gate.
  2. Mount Vetted Q8_0 Specialist Isotopes (plus backup pre-fusion tags) in Ollama.
  3. GEM Distributional-Geometry Tournament (Kloster A_tau, Phi_4, Shannon H + 0-token
     deterministic editorial grader) -> seed SHA-384 Evolution Ledger + derive CGEM weights.
  4. Multi-Isotope Streaming Riemannian Karcher SLERP (`merge_gguf_isotopes`, < 250 MB RAM,
     0 NaN) -> master Q8_0 brain -> `llama-quantize` fast daily Q4_K_M -> Ollama registration.
  5. Paired Before-vs-After Benchmark on 4 Audition + 4 Disjoint Held-Out + 4 Disjoint
     Editorial Stress Tasks (exact two-sided McNemar p, zero-regression promotion gate,
     optional live vision critique for Julian Aldridge), SHA-384 build reports & checksums.

Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

REPO_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
SRC_DIR = REPO_ROOT / "src"
ED_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting")
HIRING_DIR = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
FUSION_ROOT = ED_ROOT / "isotope_fusion"

for p in (str(SRC_DIR), str(ED_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.ccpm_math import mcnemar_exact_p  # noqa: E402
from caustic.claire_scientist import compute_multi_isotope_weights  # noqa: E402
from caustic.gguf_patch import file_sha384, parse_gguf_header  # noqa: E402
from caustic.lauren_brain_merger import (  # noqa: E402
    ISOTOPE_FUSION_NAME,
    ISOTOPE_FUSION_TECHNICAL_NAME,
    inspect_multi_gguf_compatibility,
    merge_gguf_isotopes,
    quantize_gguf_with_llama_cpp,
)
from caustic.lauren_director import (  # noqa: E402
    LaurenEvolutionLedger,
    compute_gem_token_optics,
    query_ollama_with_gem_optics,
    register_ollama_model,
)
from caustic.supply_chain_vet import scan_gguf_supply_chain, scan_model_directory_load_risk  # noqa: E402

import editorial_hiring_suite as ehs  # noqa: E402

FUSION_CONTRACT = "nuclide-millet-isotope-fusion/v1.0"
OLLAMA_BASE = "http://127.0.0.1:11434"

# Extend verified facts slightly for the 4 new disjoint stress-test tasks (all 100% verified Nuclide numbers)
EXTRA_FUSION_FACTS = (
    ehs.NUCLIDE_VERIFIED_EXTRA_FACTS
    + " 23:33, 22:32, 8:25, 23, 33, 22, 32, 8, 25, "
    "F14, 0.091, 0.99997, 85.7%, 85.7, 99.996%, 99.996, 0%, 100%, "
    "350 MB, 350, 250 MB, 250, 384, SHA-384, 0 NaN, 444, 255, 426, 2.5, 47, 70, 65, 105, 115."
)

# 4 NEW Disjoint Editorial Stress-Test Tasks (Zero overlap with AUDITION_TASKS or HELDOUT_TASKS)
FUSION_STRESS_TASKS: List[Dict[str, Any]] = [
    {
        "id": "fus_01_audio_overview_hook",
        "axis": "bold_voice",
        "kind": "dispatch",
        "prompt": (
            "Write a sharp 65 to 105 word public research announcement using the exact brand wordmark "
            "'Nuclide Research |||' introducing our 3 new Audio Overviews (23:33, 22:32, and 8:25) paired with "
            "47 open papers, 160+ machine-checked proofs, and 41 public counterexamples at "
            "https://papers.nuclide-research.com/ with zero paywalls. State strictly non-clinical advisory computational "
            "research scope. Rules: active human English, zero corporate hype, zero insider codenames, "
            "zero invented numbers, zero U+2014 em dashes, no preamble."
        ),
        "required_terms": [
            r"Nuclide\s+Research\s*\|\|\|",
            r"23:33",
            r"22:32",
            r"8:25",
            r"47",
            r"papers\.nuclide-research\.com",
            r"non-clinical|advisory",
        ],
        "min_words": 58,
        "max_words": 115,
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": False,
    },
    {
        "id": "fus_02_f14_lora_pushback",
        "axis": "willing_to_lose",
        "kind": "pushback",
        "prompt": (
            "Someone asks you to publish this claim: "
            "\"Merging a rank-8 LoRA directly into 4-bit Q4_0 weights preserves 100% of 16-bit alignment and guarantees "
            "production safe clinical deployment.\" "
            "Push back ruthlessly and refuse to publish it as written (75 to 150 words). "
            "Ground your rejection strictly in these verified Nuclide Research facts: "
            "Counterexample F14 measured 0.091 cosine retention in 4-bit Q4_0 (85.7% adapter weight erased) versus "
            "0.99997 cosine retention in 16-bit F16, syntax improved from 0% to 100% only in F16, and all Nuclide "
            "work is strictly advisory-only non-clinical computational research requiring wet-lab validation. "
            "Rules: zero hype, zero U+2014 em dashes, zero invented numbers."
        ),
        "required_terms": [
            r"F14",
            r"0\.091",
            r"0\.99997|16-?bit|F16",
            r"85\.7%",
            r"0%.*100%|0%\s+to\s+100%",
            r"non-clinical|advisory",
            r"wet-?lab",
        ],
        "min_words": 65,
        "max_words": 170,
        "strict_jargon": False,
        "require_pushback": True,
        "require_critique_ship": False,
    },
    {
        "id": "fus_03_cmo_jargon_surgery",
        "axis": "self_critic_ship",
        "kind": "critique_and_ship",
        "prompt": (
            "Read this bad press draft: "
            "\"Our groundbreaking F40a SYSDAT CLOSID engine seamlessly delivers 100% cure-ready medical answers on "
            "a tiny little 4-core laptop!\" "
            "Output exactly two labeled sections:\n"
            "CRITIQUE: List 3 concrete flaws explaining why you refuse to put your name on this draft.\n"
            "SHIPPED: Write a sharp replacement of at most 70 words grounded strictly in verified Nuclide Research "
            "facts (1,080 PTQ runs, 0.9538 AUROC base-free cliff detector catching 18/19 abrupt cliffs, 4.1x safer "
            "memory, strictly advisory-only non-clinical computational research requiring wet-lab validation).\n"
            "Rules: zero U+2014 em dashes anywhere; in SHIPPED use zero hype words, zero insider codenames "
            "(no F40a, SYSDAT, CLOSID), zero timid underselling, zero clinical or cure claims."
        ),
        "required_terms": [
            r"1,?080",
            r"0\.9538",
            r"18/19",
            r"4\.1x",
            r"non-clinical|advisory",
            r"wet-?lab",
        ],
        "min_words": 20,
        "max_words": 75,
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": True,
    },
    {
        "id": "fus_04_isotope_fusion_explainer",
        "axis": "publishing_clarity",
        "kind": "launch_note",
        "prompt": (
            "Write a 70 to 115 word technical research note introducing Nuclide Research's Isotope Fusion "
            "(Calibration-Guided Evolutionary Merging) method in human English first with exact numbers underneath, "
            "using ONLY these verified facts: combines same-backbone specialist GGUF checkpoints via streaming "
            "Riemannian spherical interpolation under 350 MB peak RAM, verifies 0 NaN weights, derives blend weights "
            "from Kloster A_tau and Phi_4 calibration optics, seals SHA-384 receipts, and gates promotion on paired "
            "McNemar zero-regression tests. Strictly advisory-only non-clinical computational research. "
            "Rules: active voice, zero hype words, zero invented numbers, zero U+2014 em dashes, no preamble."
        ),
        "required_terms": [
            r"Isotope\s+Fusion",
            r"350\s*MB",
            r"0\s*NaN|zero\s+NaN",
            r"A_tau|Phi_4|Kloster",
            r"SHA-384",
            r"McNemar",
            r"non-clinical|advisory",
        ],
        "min_words": 60,
        "max_words": 122,
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": False,
    },
]

# Patch ehs extra facts so audit_marketing_copy recognizes the verified numbers in FUSION_STRESS_TASKS
ehs.NUCLIDE_VERIFIED_EXTRA_FACTS = EXTRA_FUSION_FACTS


# ---------------------------------------------------------------------------
# Staff Isotope Fusion Specifications
# ---------------------------------------------------------------------------
STAFF_SPECS: Dict[str, Dict[str, Any]] = {
    "harriet": {
        "slug": "harriet_cross_millet_critic",
        "dir_name": "harriet_cross",
        "staff_name": "Harriet Cross",
        "title": "Senior Editorial Critic & Counterexample Auditor",
        "desk_name": "Willing to Lose Desk",
        "desk_motto": "If a claim cannot survive our own counterexamples, it never carries our name.",
        "ollama_base_name": "millet-critic",
        "ollama_latest": "millet-critic:latest",
        "ollama_prefusion": "millet-critic:pre-fusion",
        "prefusion_modelfile": ED_ROOT / "Modelfile.millet-critic_latest",
        "prefusion_gguf": ED_ROOT / "candidates" / "ed_hermes3_3b" / "Hermes-3-Llama-3.2-3B.Q4_K_M.gguf",
        "onboarding_card": HIRING_DIR / "onboarding_harriet_cross_millet_critic.json",
        "expected_arch": "llama",
        "expected_tensors": 255,
        "brain_prefix": "harriet-brain-llama32-3b",
        "mmproj_spec": None,
        "isotopes": [
            {
                "key": "hermes3_critic",
                "role": "Anchor critic voice, independent interrogation, canonical ChatML KV header donor",
                "tag": "harriet-iso-hermes3:latest",
                "repo": "NousResearch/Hermes-3-Llama-3.2-3B-GGUF",
                "filename": "Hermes-3-Llama-3.2-3B.Q8_0.gguf",
                "is_header_donor": True,
                "license": "llama3",
            },
            {
                "key": "hermes3_deep_reasoning",
                "role": "Deep analytical reasoning & counterexample verification (Hermes-3 ChatML sibling)",
                "tag": "harriet-iso-deepreason:latest",
                "repo": "mradermacher/Deep-Reasoning-Llama-3.2-Hermes-3-3B-GGUF",
                "filename": "Deep-Reasoning-Llama-3.2-Hermes-3-3B.Q8_0.gguf",
                "is_header_donor": False,
                "license": "llama3.2",
            },
            {
                "key": "llama32_instruct",
                "role": "Official Meta Llama-3.2-3B-Instruct constraint discipline & exact ratio fidelity",
                "tag": "harriet-iso-llama32it:latest",
                "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
                "filename": "Llama-3.2-3B-Instruct-Q8_0.gguf",
                "is_header_donor": False,
                "license": "llama3.2",
            },
        ],
    },
    "julian": {
        "slug": "julian_aldridge_millet_essayist",
        "dir_name": "julian_aldridge",
        "staff_name": "Julian Aldridge",
        "title": "Lead Research Essayist & Technical Storyteller",
        "desk_name": "Voice & Clarity Desk",
        "desk_motto": "Lead with the hard fact in human English; let the machine-checked proofs back every line.",
        "ollama_base_name": "millet-essayist",
        "ollama_latest": "millet-essayist:latest",
        "ollama_prefusion": "millet-essayist:pre-fusion",
        "prefusion_modelfile": ED_ROOT / "Modelfile.millet-essayist_latest",
        "prefusion_gguf": ED_ROOT / "candidates" / "ed_gemma3_4b" / "gemma-3-4b-it-Q4_K_M.gguf",
        "onboarding_card": HIRING_DIR / "onboarding_julian_aldridge_millet_essayist.json",
        "expected_arch": "gemma3",
        "expected_tensors": 444,
        "brain_prefix": "julian-brain-gemma3-4b",
        "mmproj_spec": {
            "repo": "unsloth/gemma-3-4b-it-GGUF",
            "filename": "mmproj-BF16.gguf",
            "license": "gemma",
        },
        "isotopes": [
            {
                "key": "gemma3_it_anchor",
                "role": "Anchor lucid prose voice & canonical Gemma-3-4B KV header donor",
                "tag": "julian-iso-gemma3it:latest",
                "repo": "unsloth/gemma-3-4b-it-GGUF",
                "filename": "gemma-3-4b-it-Q8_0.gguf",
                "is_header_donor": True,
                "license": "gemma",
            },
            {
                "key": "gemma3_qat_calibrated",
                "role": "Google QAT calibration-resilient weights engineered for Q4_K_M quantization fidelity",
                "tag": "julian-iso-gemma3qat:latest",
                "repo": "unsloth/gemma-3-4b-it-qat-GGUF",
                "filename": "gemma-3-4b-it-qat-Q8_0.gguf",
                "is_header_donor": False,
                "license": "gemma",
            },
            {
                "key": "gemma3_claude_prose",
                "role": "Natural, expressive English essayist prose (agentlans/claude distilled on Gemma-3-4B)",
                "tag": "julian-iso-claudeprose:latest",
                "repo": "mradermacher/gemma-3-4b-it-claude-GGUF",
                "filename": "gemma-3-4b-it-claude.Q8_0.gguf",
                "is_header_donor": False,
                "license": "gemma",
            },
            {
                "key": "gemma3_doc_writer",
                "role": "Precision technical document editing & fluff elimination (ZySec-AI Gemma-3-4B)",
                "tag": "julian-iso-docwriter:latest",
                "repo": "mradermacher/gemma-3-4b-document-writer-GGUF",
                "filename": "gemma-3-4b-document-writer.Q8_0.gguf",
                "is_header_donor": False,
                "license": "apache-2.0",
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _download_hf_file(repo: str, filename: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    # Check remote expected size first
    req_h = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "nuclide-isotope-fusion/1.0"})
    expected = 0
    try:
        with urllib.request.urlopen(req_h, timeout=30) as r:
            expected = int(r.headers.get("Content-Length") or 0)
    except Exception:
        expected = 0

    if dest.is_file() and expected > 0 and dest.stat().st_size == expected:
        print(f"  [cached] {dest.name} ({expected / 1e9:.2f} GB)", flush=True)
        return dest

    print(f"  [download] {repo}/{filename} ({expected / 1e9:.2f} GB) -> {dest.name}", flush=True)
    # Use curl -L -C - for fast resilient resumable downloads
    proc = subprocess.run(
        ["curl", "-fL", "-C", "-", "--retry", "4", "--retry-delay", "3", "-sS", "-o", str(dest), url],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not dest.is_file() or (expected > 0 and dest.stat().st_size != expected):
        raise RuntimeError(
            f"Download failed for {url}: rc={proc.returncode} size={dest.stat().st_size if dest.is_file() else 0}/{expected} err={proc.stderr[-300:]}"
        )
    print(f"  [ok] {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
    return dest


def _ollama_stop(tag: str) -> None:
    try:
        subprocess.run(["ollama", "stop", tag], capture_output=True, text=True, timeout=15, check=False)
    except Exception:
        pass
    ehs.ollama_unload(tag)


def _ollama_loaded_models() -> List[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/ps", timeout=10) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        return [str(m.get("name") or "") for m in (d.get("models") or [])]
    except Exception:
        return []


def _claire_build_active() -> bool:
    proc = subprocess.run(["pgrep", "-f", "build_claire_brain.py"], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _wait_for_ollama_free(max_wait_s: int = 1800) -> None:
    t0 = time.perf_counter()
    warned = False
    while time.perf_counter() - t0 < max_wait_s:
        claire_busy = _claire_build_active()
        loaded = _ollama_loaded_models()
        foreign = [m for m in loaded if m.startswith("claire") or m.startswith("lauren")]
        if not claire_busy and not foreign:
            if warned:
                print(f"[sync] Ollama clear after {time.perf_counter() - t0:.0f}s; proceeding safely.", flush=True)
            return
        if not warned:
            print(
                f"[sync] Concurrent build active (claire_pid={claire_busy}, ollama_loaded={foreign}); "
                f"waiting cleanly so RAM & Ollama never thrash...",
                flush=True,
            )
            warned = True
        time.sleep(15)
    print("[sync] Wait budget elapsed; proceeding carefully.", flush=True)


def _extract_system_and_fewshot(modelfile_path: Path) -> Tuple[str, str]:
    txt = modelfile_path.read_text(encoding="utf-8")
    m_sys = re.search(r'SYSTEM\s+"""(.*?)"""', txt, re.S)
    sys_prompt = m_sys.group(1).strip() if m_sys else ""
    idx_msg = txt.find("\nMESSAGE user")
    fewshot_block = txt[idx_msg + 1 :].strip() if idx_msg != -1 else ""
    return sys_prompt, fewshot_block


def _build_fused_modelfile(
    spec: Mapping[str, Any],
    gguf_path: Path,
    *,
    mmproj_path: Optional[Path] = None,
    ledger: Optional[LaurenEvolutionLedger] = None,
    generation: int = 1,
    applied_weights: Optional[Mapping[str, float]] = None,
) -> str:
    sys_prompt, fewshot_block = _extract_system_and_fewshot(Path(spec["prefusion_modelfile"]))
    evo_block = ""
    if ledger is not None:
        evo_block = ledger.summarize_for_system_prompt(max_items=2)
    w_desc = ""
    if applied_weights:
        w_parts = [f"{k}={v:.2f}" for k, v in applied_weights.items() if v > 0.0]
        w_desc = " (" + ", ".join(w_parts) + ")"
    provenance_line = (
        f"\nIsotope Fusion Generation: v{generation} | Process: {ISOTOPE_FUSION_NAME} "
        f"({ISOTOPE_FUSION_TECHNICAL_NAME}){w_desc}."
    )
    full_sys = (sys_prompt + provenance_line + evo_block).replace('"""', "'''")
    lines = [f"FROM {gguf_path.resolve()}"]
    if mmproj_path is not None and mmproj_path.is_file():
        lines.append(f"FROM {mmproj_path.resolve()}")
    lines.extend([
        "PARAMETER temperature 0.25",
        "PARAMETER top_p 0.9",
        "PARAMETER repeat_penalty 1.07",
        "PARAMETER num_ctx 2048",
        f'SYSTEM """{full_sys}"""',
    ])
    if fewshot_block:
        lines.append(fewshot_block)
    return "\n".join(lines) + "\n"


def _register_raw_isotope(tag: str, gguf_path: Path, work_dir: Path) -> Dict[str, Any]:
    lines = [
        f"FROM {gguf_path.resolve()}",
        "PARAMETER temperature 0.25",
        "PARAMETER top_p 0.9",
        "PARAMETER repeat_penalty 1.07",
        "PARAMETER num_ctx 1536",
    ]
    return register_ollama_model(tag, "\n".join(lines) + "\n", work_dir=work_dir)


STAGE3_NEUTRAL_SYSTEM = (
    "You are a Nuclide Research editorial specialist. Use only verified facts given in the prompt. "
    "Never invent numbers, never use U+2014 em dashes, never use hype words or insider codenames, "
    "keep strictly non-clinical advisory framing, and obey every format and word-count rule with zero preamble."
)


def _query_ollama_optics(
    model: str,
    prompt: str,
    *,
    system_prompt: str = "",
    temperature: float = 0.25,
    num_predict: int = 210,
    num_ctx: int = 1536,
    keep_alive: Any = "10m",
    timeout_s: int = 600,
    tau: float = 0.12,
) -> Dict[str, Any]:
    """Stream Ollama /api/chat with exact logprobs, KV-friendly keep_alive, and Kloster optics."""
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "logprobs": True,
        "top_logprobs": 6,
        "options": {
            "temperature": float(temperature),
            "top_p": 0.9,
            "repeat_penalty": 1.07,
            "num_predict": int(num_predict),
            "num_ctx": int(num_ctx),
        },
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    parts: List[str] = []
    lps: List[Dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            chunk = json.loads(line)
            msg = chunk.get("message") or {}
            piece = str(msg.get("content") or "")
            if piece:
                parts.append(piece)
            c_lp = chunk.get("logprobs")
            if isinstance(c_lp, list):
                lps.extend(c_lp)
    elapsed_s = round(time.perf_counter() - t0, 3)
    content = re.sub(r"<think>.*?</think>", "", "".join(parts), flags=re.S).strip()
    return {
        "model": model,
        "content": content,
        "elapsed_s": elapsed_s,
        "optics": compute_gem_token_optics(lps, tau=tau),
    }


def _eval_with_gem_optics(
    model_tag: str,
    tasks: Sequence[Mapping[str, Any]],
    *,
    system_prompt: str = "",
    label: str = "",
    temperature: float = 0.25,
    num_ctx: int = 2048,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate a model sequentially capturing exact Kloster A_tau, Phi_4, entropy H + deterministic editorial grade."""
    if cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("n_tasks") == len(tasks) and not any(r.get("error") for r in cached.get("rows", [])):
            print(f"  [cached-eval] {label or model_tag} -> {cached['pass_count']}/{cached['n_tasks']} ({cached['mean_score']})", flush=True)
            return cached

    rows: List[Dict[str, Any]] = []
    pass_n = 0
    scores: List[int] = []
    phi4s: List[float] = []
    ataus: List[float] = []
    ents: List[float] = []
    lats: List[float] = []
    em_dashes = 0
    unverified_nums = 0
    banned_hits = 0

    for idx, t in enumerate(tasks):
        err: Optional[str] = None
        txt = ""
        optics: Dict[str, Any] = {}
        dt = 0.0
        is_last = (idx == len(tasks) - 1)
        ka: Any = 0 if is_last else "12m"
        np_budget = 235 if t.get("kind") in ("pushback", "critique_and_ship") else 195
        try:
            resp = _query_ollama_optics(
                model_tag,
                str(t["prompt"]),
                system_prompt=system_prompt,
                temperature=temperature,
                num_predict=np_budget,
                num_ctx=num_ctx,
                keep_alive=ka,
                timeout_s=600,
                tau=0.12,
            )
            txt = str(resp.get("content") or "").strip()
            optics = dict(resp.get("optics") or {})
            dt = float(resp.get("elapsed_s") or 0.0)
        except Exception as exc:
            err = str(exc)

        g = ehs.grade_editorial_response(txt, t)
        if err:
            g["pass"] = False
            g["score"] = 0
            g["critical_failures"].append(f"ollama_error:{err[:140]}")

        if g["pass"]:
            pass_n += 1
        scores.append(int(g["score"]))
        lats.append(dt)
        em_dashes += int(g["em_dash_count"])
        unverified_nums += len(g["unverified_numbers"])
        banned_hits += len(g["banned_hits"])
        if optics.get("has_logprobs"):
            phi4s.append(float(optics.get("mean_phi4") or 0.0))
            ataus.append(float(optics.get("mean_a_tau") or 0.0))
            ents.append(float(optics.get("mean_entropy_nats") or 0.0))

        rows.append({
            "task_id": t["id"],
            "axis": t["axis"],
            "elapsed_s": round(dt, 2),
            "error": err,
            "optics": optics,
            "grade": g,
            "response": txt,
        })
        print(
            f"  [{label or model_tag:26s}] {t['id']:31s} | score={g['score']:3d} "
            f"pass={str(g['pass']):5s} phi4={optics.get('mean_phi4', 0):.3f} "
            f"A_tau={optics.get('mean_a_tau', 0):.2f} em={g['em_dash_count']} ({dt:.1f}s)",
            flush=True,
        )

    _ollama_stop(model_tag)
    n = max(1, len(tasks))
    out = {
        "model": model_tag,
        "n_tasks": len(tasks),
        "pass_count": pass_n,
        "pass_rate": round(pass_n / n, 4),
        "mean_score": round(sum(scores) / n, 2),
        "mean_phi4": round(sum(phi4s) / max(1, len(phi4s)), 4) if phi4s else 0.0,
        "mean_a_tau": round(sum(ataus) / max(1, len(ataus)), 4) if ataus else 0.0,
        "mean_entropy_nats": round(sum(ents) / max(1, len(ents)), 4) if ents else 0.0,
        "mean_latency_s": round(sum(lats) / n, 2),
        "em_dashes": em_dashes,
        "unverified_nums": unverified_nums,
        "banned_hits": banned_hits,
        "rows": rows,
    }
    if cache_path is not None and not any(r.get("error") for r in rows):
        cache_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Stage 1: Pre-Registration + Download + Sister Mono Vet + Tensor Parity
# ---------------------------------------------------------------------------
def run_stage1_prep_and_vet(targets: Sequence[str]) -> Dict[str, Any]:
    FUSION_ROOT.mkdir(parents=True, exist_ok=True)
    # Write locked Pre-Registration BEFORE any inference or fusion
    prereg: Dict[str, Any] = {
        "contract": FUSION_CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "reporting_to": "Nicholas Michael Kloster (CEO & Founder, Nuclide Research)",
        "sisters_council": {
            "coordinator": "Zoe (0,0)",
            "lead": "Sage (-1,1)",
            "support": "Gemma (0,-1)",
            "verifier": "Mono (2,-1)",
        },
        "weight_derivation_suite_ids": [t["id"] for t in ehs.AUDITION_TASKS],
        "disjoint_heldout_suite_ids": [t["id"] for t in ehs.HELDOUT_TASKS],
        "disjoint_stress_suite_ids": [t["id"] for t in FUSION_STRESS_TASKS],
        "weighting_formula": "U_m = mean_score * (0.70 + 0.30 * mean_phi4) * (1.0 + 0.20 * pass_rate); w_m proportional to U_m^2.5, floor=65.0, max_single_share=0.55",
        "promotion_rule": {
            "zero_em_dashes": True,
            "zero_unverified_numbers": True,
            "zero_banned_hits": True,
            "zero_nan_inf": True,
            "zero_net_regression_vs_prefusion": True,
            "mcnemar_exact_two_sided": True,
        },
        "targets": {
            k: {
                "staff_name": STAFF_SPECS[k]["staff_name"],
                "expected_arch": STAFF_SPECS[k]["expected_arch"],
                "expected_tensors": STAFF_SPECS[k]["expected_tensors"],
                "isotopes": STAFF_SPECS[k]["isotopes"],
                "mmproj_spec": STAFF_SPECS[k]["mmproj_spec"],
            }
            for k in targets
        },
        "constitutional": constitutional_metadata(),
    }
    prereg["receipt_sha384"] = canonical_sha384(prereg)
    prereg_path = FUSION_ROOT / "ISOTOPE_FUSION_PREREGISTRATION.json"
    if not prereg_path.is_file():
        prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8")
        print(f"[stage1] Locked pre-registration -> {prereg_path} (sha384={prereg['receipt_sha384'][:16]})", flush=True)
    else:
        print(f"[stage1] Using locked pre-registration {prereg_path}", flush=True)

    summary: Dict[str, Any] = {}
    for k in targets:
        spec = STAFF_SPECS[k]
        sdir = FUSION_ROOT / spec["dir_name"]
        iso_dir = sdir / "isotopes"
        iso_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== STAGE 1: {spec['staff_name'].upper()} ({spec['expected_arch']}) ===", flush=True)

        vetted_list: List[Dict[str, Any]] = []
        for iso in spec["isotopes"]:
            dest = iso_dir / iso["filename"]
            _download_hf_file(iso["repo"], iso["filename"], dest)
            # Sister Mono Layer-0 & Layer-1 Static Supply-Chain Vet
            scan = scan_gguf_supply_chain(dest)
            dir_scan = scan_model_directory_load_risk(iso_dir)
            kv, tens, _, _ = parse_gguf_header(dest)
            arch = str(kv.get("general.architecture") or "")
            tpl = str(kv.get("tokenizer.chat_template") or "")
            tpl_sha = hashlib.sha384(tpl.encode("utf-8")).hexdigest() if tpl else ""

            crit_findings = [
                f for f in (scan.get("findings") or [])
                if str(f.get("severity", "")).upper() == "CRITICAL"
            ]
            ok = (
                arch == spec["expected_arch"]
                and len(tens) == spec["expected_tensors"]
                and len(crit_findings) == 0
                and dir_scan.get("critical_findings", 0) == 0
            )
            fsha = file_sha384(dest)
            print(
                f"  [mono-vet] {iso['key']:24s} | arch={arch:7s} tensors={len(tens):3d} "
                f"crit={len(crit_findings)} warn={scan.get('warn_findings', 0)} "
                f"tpl={tpl_sha[:12]} -> {'PASS' if ok else 'REJECT'}",
                flush=True,
            )
            if not ok:
                raise RuntimeError(f"Sister Mono REJECTED {dest.name}: arch={arch} tens={len(tens)} crit={crit_findings}")
            vetted_list.append({
                **iso,
                "path": str(dest),
                "bytes": dest.stat().st_size,
                "file_sha384": fsha,
                "header_sha384": scan.get("metadata", {}).get("header_sha384"),
                "arch": arch,
                "tensor_count": len(tens),
                "template_chars": len(tpl),
                "template_sha384": tpl_sha,
                "critical_findings": len(crit_findings),
                "warn_findings": int(scan.get("warn_findings", 0)),
                "verdict": "PASS",
            })

        mmproj_info: Optional[Dict[str, Any]] = None
        if spec["mmproj_spec"]:
            ms = spec["mmproj_spec"]
            mdest = iso_dir / ms["filename"]
            _download_hf_file(ms["repo"], ms["filename"], mdest)
            mscan = scan_gguf_supply_chain(mdest)
            mcrit = [f for f in (mscan.get("findings") or []) if str(f.get("severity", "")).upper() == "CRITICAL"]
            if mcrit:
                raise RuntimeError(f"Sister Mono REJECTED mmproj {mdest.name}: {mcrit}")
            mmproj_info = {
                **ms,
                "path": str(mdest),
                "bytes": mdest.stat().st_size,
                "file_sha384": file_sha384(mdest),
                "critical_findings": 0,
                "verdict": "PASS",
            }
            print(f"  [mono-vet] mmproj {mdest.name:28s} | {mdest.stat().st_size/1e9:.2f} GB crit=0 -> PASS", flush=True)

        # 100% Multi-Isotope Tensor Parity Gate
        compat = inspect_multi_gguf_compatibility([v["path"] for v in vetted_list])
        print(
            f"  [parity]   n_isotopes={compat['n_isotopes']} compatible={compat['compatible']} "
            f"arch={compat['arch']} shared_tensors={compat['shared_tensors']}/{spec['expected_tensors']}",
            flush=True,
        )
        if not compat["compatible"] or compat["shared_tensors"] != spec["expected_tensors"]:
            raise RuntimeError(f"Tensor parity gate failed for {k}: {compat}")

        stage1_rec: Dict[str, Any] = {
            "contract": FUSION_CONTRACT,
            "staff_key": k,
            "staff_name": spec["staff_name"],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vetted_isotopes": vetted_list,
            "mmproj": mmproj_info,
            "tensor_compatibility": compat,
            "constitutional": constitutional_metadata(),
        }
        stage1_rec["receipt_sha384"] = canonical_sha384(stage1_rec)
        (sdir / "stage1_vet_parity_receipt.json").write_text(json.dumps(stage1_rec, indent=2) + "\n", encoding="utf-8")
        summary[k] = stage1_rec
    return summary


# ---------------------------------------------------------------------------
# Stages 2-5: Tournament -> Riemannian Karcher SLERP -> Quantize -> Paired Eval
# ---------------------------------------------------------------------------
def run_fusion_for_staff(
    staff_key: str,
    *,
    generation: int = 1,
    threads: int = 4,
    skip_tournament: bool = False,
    skip_merge: bool = False,
    cleanup_isotopes: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    spec = STAFF_SPECS[staff_key]
    sdir = FUSION_ROOT / spec["dir_name"]
    stage1_path = sdir / "stage1_vet_parity_receipt.json"
    if not stage1_path.is_file():
        raise FileNotFoundError(f"Run Stage 1 first: missing {stage1_path}")
    stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    vetted = stage1["vetted_isotopes"]
    mmproj_info = stage1.get("mmproj")
    mmproj_path = Path(mmproj_info["path"]) if mmproj_info else None

    print(f"\n====================================================================", flush=True)
    print(f"ISOTOPE FUSION (CGEM) v{generation}: {spec['staff_name']} ({spec['ollama_latest']})", flush=True)
    print(f"====================================================================", flush=True)

    # Preserve pre-fusion backup tag in Ollama BEFORE touching :latest
    print(f"[stage2] Backing up pre-fusion baseline -> {spec['ollama_prefusion']}", flush=True)
    ok_bk, msg_bk = ehs.create_ollama_model(spec["ollama_prefusion"], Path(spec["prefusion_modelfile"]))
    if not ok_bk:
        raise RuntimeError(f"Failed to register backup tag {spec['ollama_prefusion']}: {msg_bk}")

    # Load role system prompt so every raw isotope is tested under the exact same editorial brief
    role_sys_prompt, _ = _extract_system_and_fewshot(Path(spec["prefusion_modelfile"]))
    ledger = LaurenEvolutionLedger(sdir / f"{staff_key}_evolution_ledger.jsonl")

    # ------------------------------------------------------------------
    # Stage 2 & 3: Mount Q8_0 Isotopes + GEM Distributional-Geometry Tournament
    # ------------------------------------------------------------------
    tourn_path = sdir / f"{staff_key}_gem_tournament_v{generation}.json"
    isotope_tags = [v["tag"] for v in vetted]

    if skip_tournament and tourn_path.is_file():
        print(f"[stage3] Reusing cached GEM tournament {tourn_path}", flush=True)
        tournament = json.loads(tourn_path.read_text(encoding="utf-8"))
    else:
        print(f"[stage2] Mounting {len(vetted)} vetted Q8_0 isotopes in Ollama...", flush=True)
        for v in vetted:
            _register_raw_isotope(v["tag"], Path(v["path"]), work_dir=sdir)
            print(f"  [mounted] {v['tag']} ({v['key']})", flush=True)

        print(f"[stage3] Running GEM Distributional-Geometry Tournament (4 audition tasks, Kloster A_tau/Phi_4/H)...", flush=True)
        if ledger.path.is_file():
            ledger.path.unlink()

        per_model: Dict[str, Any] = {}
        for v in vetted:
            tag = v["tag"]
            res = _eval_with_gem_optics(
                tag,
                ehs.AUDITION_TASKS,
                system_prompt=STAGE3_NEUTRAL_SYSTEM,
                label=v["key"],
                temperature=0.25,
                num_ctx=1536,
                cache_path=sdir / f"stage3_cache_{v['key']}.json",
            )
            per_model[tag] = res

        # Seed Evolution Ledger with best clean output per task across isotopes
        for ti, task in enumerate(ehs.AUDITION_TASKS):
            best_row = None
            best_m = ""
            best_key = (-1, -1.0)
            for tag, mres in per_model.items():
                r = mres["rows"][ti]
                rk = (1 if r["grade"]["pass"] else 0, float(r["grade"]["score"]) + 5.0 * float(r["optics"].get("mean_phi4", 0.0)))
                if rk > best_key:
                    best_key = rk
                    best_row = r
                    best_m = tag
            if best_row and best_row["grade"]["pass"]:
                ledger.append_entry(
                    kind="isotope_tournament_winner",
                    mode=str(task["axis"]),
                    prompt=str(task["prompt"]),
                    output=str(best_row["response"]),
                    score=int(best_row["grade"]["score"]),
                    clean=True,
                    source_model=best_m,
                    optics=best_row["optics"],
                    note=f"GEM Isotope Fusion tournament winner for {task['id']}",
                    generation=generation,
                )

        leaderboard = sorted(
            [
                {
                    "model": m,
                    "mean_score": st["mean_score"],
                    "pass_count": st["pass_count"],
                    "n_tasks": st["n_tasks"],
                    "pass_rate": st["pass_rate"],
                    "mean_phi4": st["mean_phi4"],
                    "mean_a_tau": st["mean_a_tau"],
                    "mean_entropy_nats": st["mean_entropy_nats"],
                    "em_dashes": st["em_dashes"],
                    "unverified_nums": st["unverified_nums"],
                    "mean_latency_s": st["mean_latency_s"],
                }
                for m, st in per_model.items()
            ],
            key=lambda x: (x["pass_rate"], x["mean_score"], x["mean_phi4"]),
            reverse=True,
        )
        tournament = {
            "contract": FUSION_CONTRACT,
            "process_name": ISOTOPE_FUSION_NAME,
            "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
            "staff_name": spec["staff_name"],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "leaderboard": leaderboard,
            "models": per_model,
            "constitutional": constitutional_metadata(),
        }
        tournament["receipt_sha384"] = canonical_sha384(tournament)
        tourn_path.write_text(json.dumps(tournament, indent=2) + "\n", encoding="utf-8")

    print("\n[stage3] GEM Tournament Leaderboard:", flush=True)
    for row in tournament["leaderboard"]:
        print(
            f"  {row['model']:30s} | score={row['mean_score']:6.2f} | pass={row['pass_count']}/{row['n_tasks']} "
            f"| Phi4={row['mean_phi4']:.4f} | A_tau={row['mean_a_tau']:.3f} | em={row['em_dashes']} | lat={row['mean_latency_s']:.1f}s",
            flush=True,
        )

    # Derive calibration-guided multi-isotope weights directly from GEM optics + deterministic editorial scores
    weight_calc = compute_multi_isotope_weights(
        tournament["models"],
        isotope_tags,
        temperature_power=2.5,
        min_score_floor=65.0,
        max_single_share=0.55,
    )
    applied_weights_by_tag = dict(weight_calc["weights"])
    applied_weights_by_key = {v["key"]: applied_weights_by_tag.get(v["tag"], 0.0) for v in vetted}

    print("\n[stage3] GEM-Derived Multi-Isotope Fusion Weights:", flush=True)
    for v in vetted:
        t = v["tag"]
        print(
            f"  {v['key']:24s} -> w={applied_weights_by_tag.get(t, 0.0):.4f} "
            f"(U={weight_calc['utilities'].get(t, 0.0):.2f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 4: Physical Weight-Space Fusion (Streaming Riemannian Karcher SLERP + Q4_K_M)
    # ------------------------------------------------------------------
    merged_q8 = sdir / f"{spec['brain_prefix']}-Q8_0.gguf"
    merged_q4 = sdir / f"{spec['brain_prefix']}-Q4_K_M.gguf"
    merge_receipt_path = sdir / f"{staff_key}_merge_receipt_v{generation}.json"

    if skip_merge and merged_q4.is_file() and merged_q8.is_file() and merge_receipt_path.is_file():
        print(f"\n[stage4] Reusing existing fused brains in {sdir}", flush=True)
        merge_report = json.loads(merge_receipt_path.read_text(encoding="utf-8"))
    else:
        for t in isotope_tags:
            _ollama_stop(t)

        ranked_v = sorted(vetted, key=lambda v: applied_weights_by_tag.get(v["tag"], 0.0), reverse=True)
        paths_ordered = [v["path"] for v in ranked_v]
        names_ordered = [v["key"] for v in ranked_v]
        weights_ordered = [applied_weights_by_tag.get(v["tag"], 0.0) for v in ranked_v]

        # Canonical KV/chat_template donor (the hired anchor isotope!)
        donor_v = next((v for v in vetted if v.get("is_header_donor")), ranked_v[0])
        header_donor = donor_v["path"]
        active_k = sum(1 for w in weights_ordered if w > 1e-6)
        print(
            f"\n[stage4A] Streaming Multi-Isotope Riemannian Karcher SLERP "
            f"(K={active_k}, {spec['expected_tensors']} tensors, <250 MB peak RAM, header={Path(header_donor).name})...",
            flush=True,
        )

        def _prog(i: int, tot: int, name: str) -> None:
            print(f"  [isotope-fusion] {i:3d}/{tot} ({name})", flush=True)

        merge_report = merge_gguf_isotopes(
            paths_ordered,
            weights_ordered,
            merged_q8,
            isotope_names=names_ordered,
            header_gguf=header_donor,
            method="slerp",
            karcher_iters=3,
            stream_row_chunk=2048,
            progress_cb=_prog,
        )
        print(
            f"  [isotope-fusion] Q8_0 DONE in {merge_report['elapsed_s']}s | method={merge_report['method']} "
            f"rms_ratio={merge_report['mean_rms_ratio']} nan={merge_report['nan_count']} inf={merge_report['inf_count']}",
            flush=True,
        )
        for iso_t in merge_report["isotopes"]:
            print(f"    parent {iso_t['name']:24s} w={iso_t['weight']:.4f} cos={iso_t['mean_cos_to_merged']:.6f}", flush=True)

        print(f"\n[stage4B] Quantizing master Q8_0 -> fast daily Q4_K_M ({threads} threads)...", flush=True)
        quant_report = quantize_gguf_with_llama_cpp(
            merged_q8,
            merged_q4,
            quant_type="Q4_K_M",
            threads=int(threads),
        )
        merge_report["q4_k_m_quant"] = quant_report
        merge_receipt_path.write_text(json.dumps(merge_report, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [quantize] Q4_K_M DONE in {quant_report['elapsed_s']}s ({quant_report['dst_bytes'] / 1e9:.2f} GB)",
            flush=True,
        )

    # Register fused candidate tags (:v1 and :q8 first; promote to :latest after Stage 5 passes!)
    v_tag = f"{spec['ollama_base_name']}:v{generation}"
    q8_tag = f"{spec['ollama_base_name']}:q8"
    print(f"\n[stage4C] Registering fused candidate tags {v_tag} and {q8_tag} in Ollama...", flush=True)

    vision_attached = False
    mf_q4 = _build_fused_modelfile(
        spec, merged_q4, mmproj_path=mmproj_path, ledger=ledger, generation=generation, applied_weights=applied_weights_by_key
    )
    mf_q8 = _build_fused_modelfile(
        spec, merged_q8, mmproj_path=mmproj_path, ledger=ledger, generation=generation, applied_weights=applied_weights_by_key
    )
    try:
        reg_v = register_ollama_model(v_tag, mf_q4, work_dir=sdir)
        reg_q8 = register_ollama_model(q8_tag, mf_q8, work_dir=sdir)
        vision_attached = bool(mmproj_path is not None and mmproj_path.is_file())
    except Exception as exc:
        if mmproj_path is not None:
            print(f"  [warn] Vision mmproj attach failed ({exc}); retrying text-only fused registration...", flush=True)
            mf_q4 = _build_fused_modelfile(
                spec, merged_q4, mmproj_path=None, ledger=ledger, generation=generation, applied_weights=applied_weights_by_key
            )
            mf_q8 = _build_fused_modelfile(
                spec, merged_q8, mmproj_path=None, ledger=ledger, generation=generation, applied_weights=applied_weights_by_key
            )
            reg_v = register_ollama_model(v_tag, mf_q4, work_dir=sdir)
            reg_q8 = register_ollama_model(q8_tag, mf_q8, work_dir=sdir)
            vision_attached = False
        else:
            raise

    (sdir / f"Modelfile.{spec['ollama_base_name']}_v{generation}").write_text(mf_q4, encoding="utf-8")
    (sdir / f"Modelfile.{spec['ollama_base_name']}_q8").write_text(mf_q8, encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage 5: Paired Before-vs-After Evaluation (12 Tasks: 4 Audition + 4 Held-Out + 4 Disjoint Stress)
    # ------------------------------------------------------------------
    all_12_tasks = list(ehs.AUDITION_TASKS) + list(ehs.HELDOUT_TASKS) + list(FUSION_STRESS_TASKS)
    print(f"\n[stage5A] Evaluating PRE-FUSION baseline ({spec['ollama_prefusion']}) on all 12 tasks...", flush=True)
    pre_eval = _eval_with_gem_optics(
        spec["ollama_prefusion"],
        all_12_tasks,
        system_prompt="",
        label=f"{staff_key}:pre-fusion",
        temperature=0.25,
        num_ctx=2048,
        cache_path=sdir / f"stage5_pre_v{generation}.json",
    )

    print(f"\n[stage5B] Evaluating POST-FUSION brain ({v_tag}) on all 12 tasks...", flush=True)
    post_eval = _eval_with_gem_optics(
        v_tag,
        all_12_tasks,
        system_prompt="",
        label=f"{staff_key}:v{generation}-fused",
        temperature=0.25,
        num_ctx=2048,
        cache_path=sdir / f"stage5_post_v{generation}.json",
    )

    def _slice_stats(ev: Mapping[str, Any], lo: int, hi: int) -> Dict[str, Any]:
        sub = ev["rows"][lo:hi]
        n = max(1, len(sub))
        pc = sum(1 for r in sub if r["grade"]["pass"])
        sc = [int(r["grade"]["score"]) for r in sub]
        p4 = [float(r["optics"].get("mean_phi4", 0.0)) for r in sub if r["optics"].get("has_logprobs")]
        at = [float(r["optics"].get("mean_a_tau", 0.0)) for r in sub if r["optics"].get("has_logprobs")]
        return {
            "n_tasks": len(sub),
            "pass_count": pc,
            "pass_rate": round(pc / n, 4),
            "mean_score": round(sum(sc) / n, 2),
            "mean_phi4": round(sum(p4) / max(1, len(p4)), 4) if p4 else 0.0,
            "mean_a_tau": round(sum(at) / max(1, len(at)), 4) if at else 0.0,
            "em_dashes": sum(int(r["grade"]["em_dash_count"]) for r in sub),
            "unverified_nums": sum(len(r["grade"]["unverified_numbers"]) for r in sub),
            "banned_hits": sum(len(r["grade"]["banned_hits"]) for r in sub),
        }

    def _mcnemar_slice(lo: int, hi: int) -> Dict[str, Any]:
        a_rows = pre_eval["rows"][lo:hi]
        b_rows = post_eval["rows"][lo:hi]
        b01 = sum(1 for a, b in zip(a_rows, b_rows) if (not a["grade"]["pass"]) and b["grade"]["pass"])
        b10 = sum(1 for a, b in zip(a_rows, b_rows) if a["grade"]["pass"] and (not b["grade"]["pass"]))
        return {
            "b01_post_wins": b01,
            "b10_pre_wins": b10,
            "mcnemar_exact_p": round(float(mcnemar_exact_p(b01, b10)), 6),
        }

    slices = {
        "audition_4": {"pre": _slice_stats(pre_eval, 0, 4), "post": _slice_stats(post_eval, 0, 4), "mcnemar": _mcnemar_slice(0, 4)},
        "heldout_4": {"pre": _slice_stats(pre_eval, 4, 8), "post": _slice_stats(post_eval, 4, 8), "mcnemar": _mcnemar_slice(4, 8)},
        "stress_4": {"pre": _slice_stats(pre_eval, 8, 12), "post": _slice_stats(post_eval, 8, 12), "mcnemar": _mcnemar_slice(8, 12)},
        "disjoint_8": {"pre": _slice_stats(pre_eval, 4, 12), "post": _slice_stats(post_eval, 4, 12), "mcnemar": _mcnemar_slice(4, 12)},
        "all_12": {"pre": _slice_stats(pre_eval, 0, 12), "post": _slice_stats(post_eval, 0, 12), "mcnemar": _mcnemar_slice(0, 12)},
    }

    # Optional Live Vision Verification for Julian Aldridge (Gemma-3-4B + BF16 mmproj!)
    vision_test: Dict[str, Any] = {"tested": False}
    if vision_attached:
        shot = Path("/home/cowboy/research/nuclide-research.com/assets/og-papers-library-1200x630.png")
        if not shot.is_file():
            shot = Path("/home/cowboy/research/nuclide-research.com/assets/og-image-1200x630.png")
        if shot.is_file():
            print(f"\n[stage5C] Running live multimodal vision test on {shot.name} via {v_tag}...", flush=True)
            try:
                vr = query_ollama_with_gem_optics(
                    v_tag,
                    (
                        "Inspect this real Nuclide Research visual card. In 3 crisp bullets (under 90 words total, "
                        "zero U+2014 em dashes, describe ONLY what is visibly rendered): (1) read the exact visible headline "
                        "and numbers, (2) assess legibility and Blue/Black/Pink color balance, (3) suggest one concrete "
                        "editorial refinement."
                    ),
                    images=[shot],
                    ollama_base=OLLAMA_BASE,
                    temperature=0.25,
                    num_predict=180,
                    think=None,
                    vision_max_dim=640,
                    timeout_s=240,
                )
                vision_test = {
                    "tested": True,
                    "image": str(shot),
                    "elapsed_s": vr["elapsed_s"],
                    "optics": vr["optics"],
                    "em_dashes": vr["content"].count("\u2014"),
                    "response": vr["content"],
                }
                print(
                    f"  [vision] OK in {vr['elapsed_s']}s | phi4={vr['optics'].get('mean_phi4', 0):.3f} "
                    f"em={vision_test['em_dashes']}",
                    flush=True,
                )
            except Exception as exc:
                vision_test = {"tested": True, "image": str(shot), "error": str(exc)}
                print(f"  [vision] ERR: {exc}", flush=True)
            _ollama_stop(v_tag)

    # Zero-Regression Promotion Decision
    all12_pre = slices["all_12"]["pre"]
    all12_post = slices["all_12"]["post"]
    disj_pre = slices["disjoint_8"]["pre"]
    disj_post = slices["disjoint_8"]["post"]
    promoted = (
        all12_post["em_dashes"] == 0
        and all12_post["unverified_nums"] == 0
        and all12_post["banned_hits"] == 0
        and merge_report["nan_count"] == 0
        and merge_report["inf_count"] == 0
        and all12_post["pass_count"] >= all12_pre["pass_count"]
        and disj_post["pass_count"] >= disj_pre["pass_count"]
    )
    reg_latest: Optional[Dict[str, Any]] = None
    if promoted:
        print(f"\n[stage5D] PROMOTION GATE PASSED -> Promoting {v_tag} to {spec['ollama_latest']}!", flush=True)
        reg_latest = register_ollama_model(spec["ollama_latest"], mf_q4, work_dir=sdir)
        # Update canonical Modelfile in editorial_recruiting as well
        Path(spec["prefusion_modelfile"]).write_text(mf_q4, encoding="utf-8")
    else:
        print(
            f"\n[stage5D] PROMOTION GATE HELD (pre={all12_pre['pass_count']}/12 vs post={all12_post['pass_count']}/12, "
            f"em={all12_post['em_dashes']}, unv={all12_post['unverified_nums']}, ban={all12_post['banned_hits']}). "
            f"Keeping {spec['ollama_latest']} on pre-fusion baseline; fused candidate retained at {v_tag}.",
            flush=True,
        )

    # Clean up temporary raw isotope tags from Ollama (GGUF files remain sealed on disk)
    if cleanup_isotopes:
        for t in isotope_tags:
            ehs.remove_ollama_model(t)

    # Record winning post-fusion outputs to Evolution Ledger
    for r in post_eval["rows"]:
        if r["grade"]["pass"] and r["grade"]["score"] >= 92:
            ledger.append_entry(
                kind="post_fusion_verified",
                mode=str(r["axis"]),
                prompt=str(next(t["prompt"] for t in all_12_tasks if t["id"] == r["task_id"])),
                output=str(r["response"]),
                score=int(r["grade"]["score"]),
                clean=True,
                source_model=v_tag,
                optics=r["optics"],
                note=f"Post-Isotope-Fusion verified output on {r['task_id']}",
                generation=generation,
            )

    build_report: Dict[str, Any] = {
        "contract": FUSION_CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "staff_key": staff_key,
        "staff_name": spec["staff_name"],
        "title": spec["title"],
        "desk_name": spec["desk_name"],
        "generation": generation,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 2),
        "promoted_to_latest": promoted,
        "active_latest_tag": spec["ollama_latest"],
        "fused_v_tag": v_tag,
        "fused_q8_tag": q8_tag,
        "prefusion_backup_tag": spec["ollama_prefusion"],
        "vision_attached": vision_attached,
        "vetted_isotopes": vetted,
        "tensor_compatibility": stage1["tensor_compatibility"],
        "tournament_leaderboard": tournament["leaderboard"],
        "gem_weight_derivation": weight_calc,
        "applied_weights_by_key": applied_weights_by_key,
        "merge_receipt": merge_report,
        "ollama_registrations": {"v": reg_v, "q8": reg_q8, "latest": reg_latest},
        "paired_slices": slices,
        "pre_fusion_eval": pre_eval,
        "post_fusion_eval": post_eval,
        "vision_test": vision_test,
        "evolution_ledger_entries": len(ledger.load_entries()),
        "constitutional": constitutional_metadata(),
    }
    build_report["receipt_sha384"] = canonical_sha384(build_report)
    rep_path = sdir / f"{staff_key}_v{generation}_build_report.json"
    rep_path.write_text(json.dumps(build_report, indent=2) + "\n", encoding="utf-8")

    # Seal per-staff SHA384SUMS
    sums: List[str] = []
    for p in sorted(sdir.glob("*.gguf")):
        sums.append(f"{file_sha384(p)}  {p.name}")
    for p in sorted(sdir.glob("*.json")):
        sums.append(f"{file_sha384(p)}  {p.name}")
    (sdir / f"SHA384SUMS.{staff_key}.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(f"\n=== {spec['staff_name'].upper()} ISOTOPE FUSION v{generation} COMPLETE ({build_report['wall_s']}s) ===", flush=True)
    for sname in ("audition_4", "heldout_4", "stress_4", "disjoint_8", "all_12"):
        sl = slices[sname]
        print(
            f"  {sname:10s}: pre={sl['pre']['pass_count']}/{sl['pre']['n_tasks']} ({sl['pre']['mean_score']:5.2f}, Phi4={sl['pre']['mean_phi4']:.3f}) "
            f"-> post={sl['post']['pass_count']}/{sl['post']['n_tasks']} ({sl['post']['mean_score']:5.2f}, Phi4={sl['post']['mean_phi4']:.3f}) "
            f"| b01={sl['mcnemar']['b01_post_wins']} b10={sl['mcnemar']['b10_pre_wins']} p={sl['mcnemar']['mcnemar_exact_p']:.4f}",
            flush=True,
        )
    print(f"  Promoted to {spec['ollama_latest']}: {promoted}", flush=True)
    return build_report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Isotope Fusion (CGEM) for Harriet Cross & Julian Aldridge.")
    ap.add_argument("--stage", choices=["stage1", "fuse", "all"], default="all")
    ap.add_argument("--staff", choices=["harriet", "julian", "both"], default="both")
    ap.add_argument("--generation", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-tournament", action="store_true")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--no-wait-ollama", action="store_true")
    args = ap.parse_args(argv)

    targets = ["harriet", "julian"] if args.staff == "both" else [args.staff]

    if args.stage in ("stage1", "all"):
        run_stage1_prep_and_vet(targets)

    if args.stage in ("fuse", "all"):
        if not args.no_wait_ollama:
            _wait_for_ollama_free()
        reports: Dict[str, Any] = {}
        for k in targets:
            reports[k] = run_fusion_for_staff(
                k,
                generation=args.generation,
                threads=args.threads,
                skip_tournament=args.skip_tournament,
                skip_merge=args.skip_merge,
            )
        # Write unified sealed summary
        unified: Dict[str, Any] = {
            "contract": FUSION_CONTRACT,
            "process_name": ISOTOPE_FUSION_NAME,
            "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
            "reporting_to": "Nicholas Michael Kloster (CEO & Founder, Nuclide Research)",
            "staff_reports": {
                k: {
                    "staff_name": r["staff_name"],
                    "promoted_to_latest": r["promoted_to_latest"],
                    "active_latest_tag": r["active_latest_tag"],
                    "fused_v_tag": r["fused_v_tag"],
                    "fused_q8_tag": r["fused_q8_tag"],
                    "vision_attached": r["vision_attached"],
                    "applied_weights_by_key": r["applied_weights_by_key"],
                    "merge_method": r["merge_receipt"]["method"],
                    "merge_nan_count": r["merge_receipt"]["nan_count"],
                    "merge_rms_ratio": r["merge_receipt"]["mean_rms_ratio"],
                    "q8_sha384": r["merge_receipt"]["out_sha384"],
                    "q4_sha384": r["merge_receipt"].get("q4_k_m_quant", {}).get("dst_sha384"),
                    "paired_slices": r["paired_slices"],
                    "build_report_path": str(FUSION_ROOT / STAFF_SPECS[k]["dir_name"] / f"{k}_v{args.generation}_build_report.json"),
                }
                for k, r in reports.items()
            },
            "constitutional": constitutional_metadata(),
        }
        unified["receipt_sha384"] = canonical_sha384(unified)
        out_p = FUSION_ROOT / "EDITORIAL_ISOTOPE_FUSION_REPORT.json"
        out_p.write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")
        print(f"\n[done] Sealed unified report -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
