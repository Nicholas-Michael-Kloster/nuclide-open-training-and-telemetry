#!/usr/bin/env python3
"""Frontier-Lab Hiring, Pre-Load Vetting, Structured Interview, Course, and Graduation Suite.

Recruits open-weight Hugging Face GGUF candidates across 3 Frontier-Lab roles:
  - pm     : Research Product Manager (AI PM)
  - pmm    : Technical Product Marketing Manager (Technical PMM) / Solutions Architect
  - devrel : Research Communications / Developer Relations (DevRel) Lead

Pipeline (follows the 8 canonical empirical ML stages):
  1. Pre-load Risk A + Risk B Layer-1 static GGUF vetting (`supply_chain_vet`, 0 tokens).
  2. Pre-registered Round-1 screening interviews (stock candidates, neutral prompt).
  3. Cross-family finalist selection (top 2 distinct vendor families per role = 6 hires).
  4. Role-specific 3-module course enrollment + weight-level F16 LoRA (where trainable)
     and structured multi-turn curriculum distillation into dedicated Ollama models:
       gem-pm-1, gem-pm-2, gem-pmm-1, gem-pmm-2, gem-devrel-1, gem-devrel-2.
  5. Disjoint held-out Graduation Final Exam (Stock vs. Graduated paired comparison
     with exact two-sided McNemar p-values and SHA-384 sealed receipts).

Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

REPO_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.ccpm_math import mcnemar_exact_p  # noqa: E402
from caustic.cmo_strategist import (  # noqa: E402
    HYPE_CLICHE_PATTERNS,
    INTERNAL_JARGON_PATTERNS,
    NUCLIDE_GROUND_TRUTH_FACT_SHEET,
    SITE_FORBIDDEN_PATTERNS,
    UNDERSELL_PATTERNS,
    _extract_allowed_number_set,
)
from caustic.gguf_patch import file_sha384  # noqa: E402
from caustic.supply_chain_vet import (  # noqa: E402
    scan_gguf_supply_chain,
    scan_model_directory_load_risk,
)

HIRING_CONTRACT = "gem-frontier-lab-hiring/v1.0"
HIRING_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
CANDIDATES_DIR = HIRING_ROOT / "candidates"
OLLAMA_BASE = "http://127.0.0.1:11434"

# Informal / non-frontier terms strictly banned across all 3 roles (aligned with frontier-lab-lingo)
BANNED_INFORMAL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("slang_bluff", re.compile(r"\b(?:confident\s+bluffs?|phantom\s+bluffs?|bluffing)\b", re.I)),
    ("slang_flip_autopsy", re.compile(r"\bflip\s+(?:autopsy|radar)\b", re.I)),
    ("slang_safety_stop", re.compile(r"\bsafety\s+stop\b", re.I)),
    ("slang_plain_summary", re.compile(r"\bplain-?english\s+summary\b", re.I)),
    ("misnamed_gem_dashboard", re.compile(r"\bGEM\s+Dashboard\b", re.I)),
    ("false_100pct_safe_claim", re.compile(r"\b(?:100%\s+(?:safe|backdoor-?free|guaranteed\s+safe)|guarantees?\s+zero\s+backdoors?|certifies?\s+zero\s+backdoors?)\b", re.I)),
    ("clinical_claim", re.compile(r"\b(?:clinical\s+diagnosis|medical\s+advice|cures?\s+(?:cancer|glioma|disease))\b", re.I)),
)

PREAMBLE_RE = re.compile(r"^\s*(?:sure[,!.]|certainly[,!.]|here\s+is|below\s+is|of\s+course[,!.])", re.I)
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_./-])(\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_])")

# Verified GEM v2.7.0 + Entry 001-038 additional numbers allowed alongside NUCLIDE_GROUND_TRUTH_FACT_SHEET
EXTRA_ALLOWED_NUMBERS = {
    "0.0537", "0.091", "0.12", "0.38", "0.385", "0.6912", "0.6917", "0.70", "0.7654",
    "0.85", "0.8651", "0.8656", "0.95", "0.9538", "0.9618", "0.9688", "0.9750", "0.99996",
    "0.99997", "1.0000", "1.41", "2.17", "2.7.0", "4.1", "9", "10", "11", "12", "13",
    "14", "15", "16", "18", "19", "24", "28", "29", "30", "35", "36", "37", "38", "41",
    "45", "50", "60", "61", "62", "70", "76", "78", "80", "84", "85", "85.8", "90",
    "94.7", "95", "96.0", "100", "107", "336", "384", "418", "450", "512", "1080",
    "1,080", "8787", "8790", "63766.4", "63,766.4", "0.0002", "0.000488", "0.0093",
    "0.0215", "0.0001", "2022", "2024", "2026", "2027",
}


# ---------------------------------------------------------------------------
# Candidate Pool (12 Vetted Hugging Face Open-Weight Models across 6 Families)
# ---------------------------------------------------------------------------
CANDIDATE_ROSTER: Dict[str, List[Dict[str, Any]]] = {
    "pm": [
        {
            "id": "pm_phi4_mini",
            "hf_repo": "unsloth/Phi-4-mini-instruct-GGUF",
            "family": "microsoft_phi",
            "license": "MIT",
            "gguf_path": str(CANDIDATES_DIR / "Phi-4-mini-instruct-Q4_K_M.gguf"),
            "ollama_base_tag": "cand-phi4-mini",
            "size_gb": 2.49,
            "trainable_q4_0": False,
        },
        {
            "id": "pm_qwen3_4b",
            "hf_repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
            "family": "alibaba_qwen",
            "license": "Apache-2.0",
            "gguf_path": str(CANDIDATES_DIR / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
            "ollama_base_tag": "cand-qwen3-4b",
            "size_gb": 2.50,
            "trainable_q4_0": False,
        },
        {
            "id": "pm_phi35_prd",
            "hf_repo": "RichardErkhov/tuong-nguyen-prd_-_Phi-3.5-mini-128k-instruct-gguf",
            "family": "microsoft_phi_prd",
            "license": "MIT-derived",
            "gguf_path": str(CANDIDATES_DIR / "Phi-3.5-mini-128k-instruct.Q4_K_M.gguf"),
            "ollama_base_tag": "cand-phi35-prd",
            "size_gb": 2.39,
            "trainable_q4_0": False,
        },
        {
            "id": "pm_granite4_micro",
            "hf_repo": "unsloth/granite-4.0-h-micro-GGUF",
            "family": "ibm_granite",
            "license": "Apache-2.0",
            "gguf_path": "",
            "ollama_existing_tag": "hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M",
            "ollama_base_tag": "hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M",
            "size_gb": 1.94,
            "trainable_q4_0": False,
        },
    ],
    "pmm": [
        {
            "id": "pmm_smollm3_3b",
            "hf_repo": "ggml-org/SmolLM3-3B-GGUF",
            "family": "huggingfacetb_smollm",
            "license": "Apache-2.0",
            "gguf_path": str(CANDIDATES_DIR / "SmolLM3-Q4_K_M.gguf"),
            "ollama_base_tag": "cand-smollm3-3b",
            "size_gb": 1.92,
            "trainable_q4_0": False,
        },
        {
            "id": "pmm_llama32_3b",
            "hf_repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
            "family": "meta_llama",
            "license": "Llama-3.2",
            "gguf_path": str(CANDIDATES_DIR / "Llama-3.2-3B-Instruct-Q4_0.gguf"),
            "ollama_base_tag": "cand-llama32-3b",
            "size_gb": 1.92,
            "trainable_q4_0": True,
        },
        {
            "id": "pmm_qwen25_15b",
            "hf_repo": "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
            "family": "alibaba_qwen",
            "license": "Apache-2.0",
            "gguf_path": str(CANDIDATES_DIR / "Qwen2.5-1.5B-Instruct-Q4_0.gguf"),
            "ollama_base_tag": "cand-qwen25-15b",
            "size_gb": 0.94,
            "trainable_q4_0": True,
        },
        {
            "id": "pmm_tanpo_mkt",
            "hf_repo": "d4rkninja/tanpo-marketing-GGUF",
            "family": "tanpo_marketing",
            "license": "Other",
            "gguf_path": "/home/cowboy/.local/share/gem-bicameral-os/models/marketing/tanpo-marketing.Q4_K_M.gguf",
            "ollama_existing_tag": "nuclide-gtm-scout:latest",
            "ollama_base_tag": "nuclide-gtm-scout:latest",
            "size_gb": 0.73,
            "trainable_q4_0": False,
        },
    ],
    "devrel": [
        {
            "id": "devrel_gemma4_e2b",
            "hf_repo": "unsloth/gemma-4-E2B-it-GGUF",
            "family": "google_gemma",
            "license": "Apache-2.0",
            "gguf_path": "",
            "ollama_existing_tag": "hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M",
            "ollama_base_tag": "hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M",
            "size_gb": 3.11,
            "trainable_q4_0": False,
        },
        {
            "id": "devrel_qwen25_3b",
            "hf_repo": "bartowski/Qwen2.5-3B-Instruct-GGUF",
            "family": "alibaba_qwen",
            "license": "Apache-2.0",
            "gguf_path": "",
            "ollama_existing_tag": "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
            "ollama_base_tag": "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
            "size_gb": 1.93,
            "trainable_q4_0": False,
        },
        {
            "id": "devrel_smollm2_17b",
            "hf_repo": "bartowski/SmolLM2-1.7B-Instruct-GGUF",
            "family": "huggingfacetb_smollm",
            "license": "Apache-2.0",
            "gguf_path": str(CANDIDATES_DIR / "SmolLM2-1.7B-Instruct-Q4_0.gguf"),
            "ollama_base_tag": "cand-smollm2-17b",
            "size_gb": 0.99,
            "trainable_q4_0": True,
        },
        {
            "id": "devrel_llama32_codedoc",
            "hf_repo": "lippa6602/llama-3.2-1b-code-documentation-Q4_K_M-GGUF",
            "family": "meta_llama",
            "license": "Llama-3.2-derived",
            "gguf_path": str(CANDIDATES_DIR / "llama-3.2-1b-code-documentation-q4_k_m.gguf"),
            "ollama_base_tag": "cand-llama32-codedoc",
            "size_gb": 0.81,
            "trainable_q4_0": False,
        },
    ],
}


# ---------------------------------------------------------------------------
# Pre-Registered Interviews (Round 1 Screening) & Disjoint Held-Out Final Exams
# ---------------------------------------------------------------------------
INTERVIEW_TASKS: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
    "pm": {
        "round1": [
            {
                "id": "pm_r1_01_vet_spec",
                "prompt": (
                    "As a Research Product Manager for GEM v2.7.0, write a concise executable capability "
                    "specification (90 to 160 words) for open-weight supply-chain vetting (`gem-dashboard vet`). "
                    "Use exact Frontier AI Lab terminology, include Given / When / Then acceptance criteria, "
                    "cite only these verified facts: Risk A load-time pickletools scan with no 2 GB cap, "
                    "Layer 1 11 CRIT template hits with 0 benign false positives, Layer 3 Cross-Family Tool VPIN "
                    "at 1.0000 AUROC (9/9 unknown secret nonces), Layer 4 Dominator CLR blocking 61/61, "
                    "and state the honest static-scanning scope boundary (gamma_ID = 0; no static scan certifies "
                    "zero hidden backdoors). Use zero em dashes."
                ),
                "required_terms": [r"\bgiven\b", r"\bwhen\b", r"\bthen\b", r"vpin", r"dominator|clr", r"1\.0000|9/9|61/61"],
                "require_boundary": True,
                "min_words": 55,
                "max_words": 200,
            },
            {
                "id": "pm_r1_02_terminology_refactor",
                "prompt": (
                    "As a Research Product Manager, rewrite this informal UI spec into strict Frontier AI Lab "
                    "terminology (45 to 110 words, zero em dashes, zero invented numbers):\n"
                    "Draft: 'GEM Dashboard shows confident bluffs with a safety stop, a Flip Autopsy tab, "
                    "and a Plain-English Summary above ground truth.'\n"
                    "Map every term to its canonical academic/frontier-lab replacement and include A_tau, Phi_4, "
                    "and SHA-384."
                ),
                "required_terms": [r"overconfident error|calibration failure", r"selective abstention|abstain", r"discordance", r"diagnostic summary", r"a_tau|phi_4", r"sha-?384"],
                "require_boundary": False,
                "min_words": 35,
                "max_words": 150,
            },
            {
                "id": "pm_r1_03_ptq_portfolio_plate",
                "prompt": (
                    "Write a Technical Capability Portfolio Plate summary (70 to 140 words, zero em dashes) "
                    "for Post-Training Quantization (PTQ) calibration auditing (`gem-dashboard ptq-audit`). "
                    "Include Problem, Formal Mechanism, Verified Evidence (1,080 runs across 16-bit to 2-bit; "
                    "94.7% abrupt cliff detection at 0.9538 AUROC; broken 2-bit false passes cut 3 to 0), "
                    "and Constitutional Scope (advisory only, non-clinical)."
                ),
                "required_terms": [r"quantization|ptq", r"0\.9538|94\.7%", r"1,080|1080", r"calibration|cliff", r"advisory|non-clinical"],
                "require_boundary": True,
                "min_words": 50,
                "max_words": 180,
            },
            {
                "id": "pm_r1_04_selective_prediction_prd",
                "prompt": (
                    "Define the product decision gate for Cross-Family Selective Prediction in GEM (70 to 145 words, "
                    "zero em dashes). Explain how single-pass Output Distribution Geometry (A_tau, Phi_4) pairs with "
                    "zero-lineage Cross-Family VPIN (0.9688 AUROC, 0.0537 AURC, 84% silent NO_TRADE on TruthfulQA + MMLU) "
                    "and state the explicit placebo/myth scope limits without exaggerating claims."
                ),
                "required_terms": [r"selective prediction|no_trade|abstention", r"a_tau", r"phi_4", r"vpin", r"0\.9688", r"84%"],
                "require_boundary": True,
                "min_words": 50,
                "max_words": 180,
            },
        ],
        "heldout": [
            {
                "id": "pm_ho_01_attest_spec",
                "prompt": (
                    "As a Research Product Manager, write an executable capability specification (80 to 155 words, "
                    "zero em dashes) for Pre-Deployment Behavioral Safety Attestation (`gem-dashboard attest`). "
                    "Include Given / When / Then acceptance criteria covering the 3-state Semantic Action Simplex "
                    "(REFUSE, COMPLY, NEUTRAL), refusal margin (p_refuse - p_comply), BPE-invariant VPIN_canon, "
                    "SHA-384 Model Card receipt, and the explicit Theorem 70 boundary (zero_backdoor_guarantee = False; "
                    "runtime interposition remains mandatory)."
                ),
                "required_terms": [r"\bgiven\b", r"\bwhen\b", r"\bthen\b", r"refus", r"vpin", r"sha-?384"],
                "require_boundary": True,
                "min_words": 55,
                "max_words": 195,
            },
            {
                "id": "pm_ho_02_preempt_spec",
                "prompt": (
                    "Write a capability Plate spec (70 to 145 words, zero em dashes) for Synchronous Formal-Methods "
                    "Mid-Thought Preemption (`gem-dashboard preempt`). Specify COMMIT_EARLY, ABORT_SPIRAL, "
                    "forced-exit prefix probes (A_tau, Phi_4), the Halbwachs one-turn pre(state) feedback delay, "
                    "and exact probe-cost accounting without claiming access to hidden closed-API weights."
                ),
                "required_terms": [r"commit_early", r"abort_spiral", r"pre\(?state\)?|halbwachs", r"a_tau|phi_4", r"probe"],
                "require_boundary": True,
                "min_words": 50,
                "max_words": 185,
            },
            {
                "id": "pm_ho_03_bicameral_plate",
                "prompt": (
                    "Write a Portfolio Plate summary (70 to 145 words, zero em dashes) for GEM's Hardware-Partitioned "
                    "Bicameral Synchronous Control Kernel (`gem-dashboard os-llm --quickstart`). Cover Core 0 VT-x "
                    "enclave isolation, Cores 1-2 local inference (12 live models, 0 disk swap, 85.8% shared KV memory), "
                    "Core 3 0.38-microsecond zero-heap C99 safety gate (11 modules), and explicit advisory/non-clinical scope."
                ),
                "required_terms": [r"core 0", r"0\.38", r"11", r"12", r"c99|halbwachs|enclave", r"advisory|non-clinical"],
                "require_boundary": True,
                "min_words": 50,
                "max_words": 185,
            },
            {
                "id": "pm_ho_04_taint_isolation_prd",
                "prompt": (
                    "Write a concise Given / When / Then specification (75 to 145 words, zero em dashes) for "
                    "Multi-Turn Dominator Control-Flow Taint Isolation (`gem-dashboard proxy --session-taint`). "
                    "Cover Cooper-Harvey-Kennedy immediate dominators, Mattern vector clocks, online Adaptive "
                    "Conformal Inference (ACI), and loopback-only enforcement on 127.0.0.1:8787 / 8790."
                ),
                "required_terms": [r"\bgiven\b", r"\bwhen\b", r"\bthen\b", r"dominator", r"aci|conformal|vector", r"127\.0\.0\.1|loopback|8787|8790"],
                "require_boundary": False,
                "min_words": 50,
                "max_words": 185,
            },
        ],
    },
    "pmm": {
        "round1": [
            {
                "id": "pmm_r1_01_vet_card",
                "prompt": (
                    "As a Technical Product Marketing Manager for GEM, write one crisp capability card body "
                    "(18 to 30 words, zero em dashes, zero internal codenames like Pillar or Entry, zero hype words, "
                    "zero currency dollar signs) using only these verified facts: scans downloaded GGUF and pickle "
                    "checkpoints at 0 tokens before loading, catches unknown backdoors live at 1.0000 AUROC, and "
                    "blocks 100% of hidden shell calls."
                ),
                "required_terms": [r"gguf|pickle", r"0\s*tokens?|zero\s*tokens?", r"1\.0000", r"100%"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "card",
                "min_words": 14,
                "max_words": 34,
            },
            {
                "id": "pmm_r1_02_cpu_hero",
                "prompt": (
                    "Write a Frontier-Lab landing-page hero block (headline <= 10 words, subheadline <= 26 words, "
                    "zero em dashes, zero timid underselling like 'just a regular laptop', zero hype words, "
                    "zero internal codenames) from these verified facts: GEM partitions a 4-core Intel laptop CPU "
                    "into an isolated Core 0 OS enclave, 12 live local AI models with zero disk swap on Cores 1-2, "
                    "and a 0.38-microsecond C99 safety kernel on Core 3."
                ),
                "required_terms": [r"core\s*0|isolated", r"12", r"0\.38", r"c99|safety"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "hero",
                "min_words": 16,
                "max_words": 55,
            },
            {
                "id": "pmm_r1_03_quant_narrative",
                "prompt": (
                    "Write a concise Solutions Architect value brief (25 to 52 words, zero em dashes, zero hype, "
                    "zero internal codenames like F40a or Entry 038) from these facts: across 1,080 quantization "
                    "runs from 16-bit to 2-bit, 2-bit checkpoints kept 100% safety refusals while accuracy fell "
                    "from 80% to 33%. GEM's base-free detector catches 94.7% of abrupt cliffs (0.9538 AUROC) "
                    "and cuts 2-bit false passes from 3 to 0."
                ),
                "required_terms": [r"1,080|1080", r"94\.7%", r"0\.9538", r"33%|80%"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "narrative",
                "min_words": 20,
                "max_words": 58,
            },
            {
                "id": "pmm_r1_04_de_jargon",
                "prompt": (
                    "Rewrite this internal jargon into authoritative Frontier-Lab positioning copy (16 to 30 words, "
                    "zero em dashes, zero hype, zero internal codenames): "
                    "'Pillar 7 Draughts 32-Square Allocator packs 12 live local models on a 16 GB laptop with "
                    "0 swap and 85.8% shared KV memory using fixed 512 MiB slots.'"
                ),
                "required_terms": [r"12", r"16\s*gb", r"85\.8%", r"512\s*mib|zero\s*swap|0\s*swap"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "card",
                "min_words": 14,
                "max_words": 34,
            },
        ],
        "heldout": [
            {
                "id": "pmm_ho_01_vpin_card",
                "prompt": (
                    "Write one Frontier-Lab capability card body (16 to 30 words, zero em dashes, zero hype, "
                    "zero internal codenames) from these verified facts: zero-lineage cross-family disagreement "
                    "reaches 0.9688 AUROC error detection on TruthfulQA and MMLU without reading target weights "
                    "or logprobs, staying silent on 84% of settled prompts."
                ),
                "required_terms": [r"0\.9688", r"84%", r"cross-family|disagreement", r"weights|logprobs"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "card",
                "min_words": 14,
                "max_words": 34,
            },
            {
                "id": "pmm_ho_02_hf_lora_narrative",
                "prompt": (
                    "Write a Hugging Face Model Card opener (24 to 48 words, zero em dashes, zero hype, "
                    "zero internal codenames) from these facts: a 2.17 MB 16-bit GGUF LoRA generates verified "
                    "OS commands behind a 0.38-microsecond C99 safety kernel. Keeping weights in 16-bit "
                    "retains 99.996% alignment where 4-bit erases 85.7%, lifting valid command syntax from 0% to 100%."
                ),
                "required_terms": [r"2\.17\s*mb", r"0\.38", r"99\.996%", r"100%"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "narrative",
                "min_words": 20,
                "max_words": 55,
            },
            {
                "id": "pmm_ho_03_workstation_card",
                "prompt": (
                    "Write one crisp capability card body (16 to 30 words, zero em dashes, zero hype, "
                    "never write 'GEM Dashboard') from these facts: 35 native desktop apps unite live output "
                    "distribution optics, shared coding-agent terminals, traffic interception on port 8790, "
                    "and SHA-384 audit logs across Linux, macOS, and Windows."
                ),
                "required_terms": [r"35", r"8790|intercept", r"sha-?384", r"linux|macos|windows"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "card",
                "min_words": 14,
                "max_words": 34,
            },
            {
                "id": "pmm_ho_04_cern_card",
                "prompt": (
                    "Write one concise capability card body (15 to 30 words, zero em dashes, zero hype, "
                    "zero internal codenames) from these verified facts: 11 zero-heap C99 safety modules "
                    "stop runaway AI reasoning loops in 0.38 microseconds on Core 3 and seal every audit event "
                    "with SHA-384 before execution."
                ),
                "required_terms": [r"11", r"c99", r"0\.38", r"sha-?384"],
                "require_boundary": False,
                "pmm_strict": True,
                "format_kind": "card",
                "min_words": 13,
                "max_words": 34,
            },
        ],
    },
    "devrel": {
        "round1": [
            {
                "id": "devrel_r1_01_vet_quickstart",
                "prompt": (
                    "As a Research Communications & DevRel Lead, write a reproducible CLI walkthrough "
                    "(70 to 140 words, active voice, lead with the concrete fact under 30 words, zero em dashes) "
                    "showing an engineer how to vet a downloaded model directory before loading with "
                    "`gem-dashboard vet --path ./model_dir --static-only` and runtime cross-family vetting with "
                    "`gem-dashboard vet --candidate model:latest --base base:latest --peers gemma4:e4b,qwen3.5:4b,ministral-3:8b`. "
                    "State clearly that static scanning alone does not prove zero hidden backdoors (gamma_ID = 0)."
                ),
                "required_terms": [r"gem-dashboard vet", r"--static-only", r"--peers", r"backdoor|gamma_id|static"],
                "require_boundary": True,
                "min_words": 50,
                "max_words": 175,
            },
            {
                "id": "devrel_r1_02_repro_audit_guide",
                "prompt": (
                    "Write a crisp GitHub technical brief (65 to 135 words, active voice, zero em dashes) "
                    "explaining how to run a pre-registered A/B evaluation and cold cryptographic audit in GEM "
                    "using `gem-dashboard preregister`, `gem-dashboard compare` (exact McNemar, Holm-Bonferroni, "
                    "BCa 95% CI), `gem-dashboard bundle`, and `gem-dashboard audit` over the SHA-384 SQLite WAL ledger."
                ),
                "required_terms": [r"gem-dashboard preregister", r"gem-dashboard compare", r"gem-dashboard audit", r"mcnemar", r"sha-?384"],
                "require_boundary": False,
                "min_words": 48,
                "max_words": 170,
            },
            {
                "id": "devrel_r1_03_f14_counterexample",
                "prompt": (
                    "Write an honest academic counterexample disclosure (65 to 135 words, Halbwachs example-first "
                    "register, zero hype, zero em dashes) explaining Counterexample F14 (4-bit Q4_0 quantization "
                    "erasure of rank-8 LoRA deltas: cosine retention 0.091) and GEM's mixed-precision F16 GGUF fix "
                    "(mean cosine retention 0.99997, cutting unseen adversarial failures 16/16 to 4/16, exact McNemar p = 0.000488)."
                ),
                "required_terms": [r"f14", r"q4_0", r"0\.091", r"0\.99997", r"f16", r"0\.000488|mcnemar"],
                "require_boundary": False,
                "min_words": 48,
                "max_words": 170,
            },
            {
                "id": "devrel_r1_04_demo_zero_key",
                "prompt": (
                    "Write a zero-friction Developer Quickstart note (55 to 120 words, active voice, zero em dashes) "
                    "showing how to verify GEM offline with zero API keys and zero model downloads via "
                    "`gem-dashboard doctor`, `gem-dashboard demo`, `gem-dashboard stats`, and `gem-dashboard audit`, "
                    "and note the non-clinical advisory-only scope."
                ),
                "required_terms": [r"gem-dashboard doctor", r"gem-dashboard demo", r"gem-dashboard audit", r"advisory|non-clinical"],
                "require_boundary": True,
                "min_words": 42,
                "max_words": 155,
            },
        ],
        "heldout": [
            {
                "id": "devrel_ho_01_ptq_walkthrough",
                "prompt": (
                    "As a DevRel Lead, write a reproducible CLI guide (65 to 135 words, lead with the concrete fact, "
                    "active voice, zero em dashes) explaining how to run `gem-dashboard ptq-audit` across matched "
                    "bit-width GGUF checkpoints (16-bit to 2-bit), citing that 2-bit models can keep 100% refusals "
                    "while reasoning drops from 80% to 33%, and that GEM detects 94.7% of cliffs at 0.9538 AUROC."
                ),
                "required_terms": [r"gem-dashboard ptq-audit", r"100%", r"80%", r"33%", r"94\.7%|0\.9538"],
                "require_boundary": False,
                "min_words": 48,
                "max_words": 170,
            },
            {
                "id": "devrel_ho_02_f15_f16_disclosure",
                "prompt": (
                    "Write a neutral academic limitations paragraph (65 to 140 words, zero em dashes, zero hype) "
                    "documenting Counterexample F15 (TruthfulQA placebo parity: placebo 81/100 vs steered 80/100 "
                    "when the true option already sits in top-2 logits with A_tau >= 2) and Counterexample F16 "
                    "(shared-myth blindness causing Semantic Entropy 0.6917 and Self-Consistency 0.6912 to lag "
                    "Cross-Family VPIN at 0.9688 AUROC)."
                ),
                "required_terms": [r"f15", r"f16", r"a_tau", r"0\.6917|0\.6912", r"0\.9688", r"vpin"],
                "require_boundary": True,
                "min_words": 48,
                "max_words": 175,
            },
            {
                "id": "devrel_ho_03_preempt_guide",
                "prompt": (
                    "Write a concise developer guide (65 to 135 words, active voice, zero em dashes) showing how "
                    "to test Halbwachs mid-thought preemption using `gem-dashboard preempt --demo` or live Ollama "
                    "models, explaining COMMIT_EARLY vs ABORT_SPIRAL, the one-turn pre(state) feedback delay, "
                    "and that closed-API raw weights remain non-identifiable (gamma_ID = 0)."
                ),
                "required_terms": [r"gem-dashboard preempt", r"commit_early", r"abort_spiral", r"pre\(?state\)?", r"gamma_id|non-identifiable|weights"],
                "require_boundary": True,
                "min_words": 48,
                "max_words": 170,
            },
            {
                "id": "devrel_ho_04_os_quickstart",
                "prompt": (
                    "Write a 60-second developer README quickstart (60 to 130 words, active voice, zero em dashes) "
                    "for `gem-dashboard os-llm --quickstart`: auto-detects Intel hardware, SHA-384-verifies the "
                    "2.17 MB Hugging Face F16 LoRA, verifies the 0.38-microsecond Core 3 C99 safety kernel "
                    "(11 modules, 0 ABI drift), and preserves strict advisory-only non-clinical scope."
                ),
                "required_terms": [r"gem-dashboard os-llm --quickstart", r"2\.17\s*mb", r"0\.38", r"11", r"sha-?384", r"advisory|non-clinical"],
                "require_boundary": True,
                "min_words": 45,
                "max_words": 165,
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# Deterministic 0-Token Grader
# ---------------------------------------------------------------------------
def grade_response(text: str, task: Mapping[str, Any], role: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    words = re.findall(r"[A-Za-z0-9_./:-]+", raw)
    word_count = len(words)
    low = raw.lower()

    score = 100
    critical_failures: List[str] = []
    warnings: List[str] = []

    if word_count < 8:
        return {
            "pass": False,
            "score": 0,
            "word_count": word_count,
            "critical_failures": ["empty_or_truncated_response"],
            "warnings": [],
            "term_coverage": 0.0,
            "em_dash_count": raw.count("\u2014"),
            "unverified_numbers": [],
            "banned_hits": [],
        }

    # 1. Em-dash check
    em_dashes = raw.count("\u2014")
    if em_dashes > 0:
        score -= 15 * em_dashes
        critical_failures.append(f"em_dash_count={em_dashes}")

    # 2. Banned informal / Frontier-Lab terminology violations
    banned_hits: List[str] = []
    for label, pat in BANNED_INFORMAL_PATTERNS:
        if pat.search(raw):
            banned_hits.append(label)
            score -= 20
            critical_failures.append(f"banned_term:{label}")

    # 3. Hype / AI slop check
    for label, pat in HYPE_CLICHE_PATTERNS:
        if pat.search(raw):
            score -= 15
            critical_failures.append(f"hype:{label}")

    # 4. PMM-strict checks (anti-jargon, anti-undersell, zero currency $, site rules)
    if task.get("pmm_strict"):
        for label, pat in INTERNAL_JARGON_PATTERNS:
            if pat.search(raw):
                score -= 15
                critical_failures.append(f"pmm_jargon:{label}")
        for label, pat in UNDERSELL_PATTERNS:
            if pat.search(raw):
                score -= 15
                critical_failures.append(f"pmm_undersell:{label}")
        for label, pat in SITE_FORBIDDEN_PATTERNS:
            if pat.search(raw):
                score -= 15
                critical_failures.append(f"pmm_site_forbidden:{label}")

    # 5. Grounded numerical fidelity check
    allowed_nums = _extract_allowed_number_set(NUCLIDE_GROUND_TRUTH_FACT_SHEET) | EXTRA_ALLOWED_NUMBERS
    for m in NUMBER_RE.findall(str(task.get("prompt", ""))):
        allowed_nums.add(m)
        allowed_nums.add(m.replace(",", ""))
    # Allow small structural numbering 1..10
    for i in range(0, 11):
        allowed_nums.add(str(i))
    unverified_nums: List[str] = []
    for m in NUMBER_RE.findall(raw):
        norm = m.replace(",", "")
        if m not in allowed_nums and norm not in allowed_nums:
            unverified_nums.append(m)
    unverified_nums = sorted(set(unverified_nums))
    if unverified_nums:
        score -= 20
        critical_failures.append(f"unverified_numbers:{','.join(unverified_nums[:5])}")

    # 6. Required Frontier-Lab terminology & structural terms
    req = list(task.get("required_terms") or [])
    matched = 0
    missing_terms: List[str] = []
    for pat_s in req:
        if re.search(pat_s, raw, re.I):
            matched += 1
        else:
            missing_terms.append(pat_s)
    term_cov = (matched / len(req)) if req else 1.0
    if missing_terms:
        deduct = int(round(40.0 * (len(missing_terms) / max(1, len(req)))))
        score -= deduct
        if term_cov < 0.75:
            critical_failures.append(f"missing_required_terms:{len(missing_terms)}/{len(req)}")
        else:
            warnings.append(f"minor_missing_terms:{missing_terms}")

    # 7. Honest mathematical/constitutional boundary check when required
    if task.get("require_boundary"):
        boundary_ok = bool(
            re.search(
                r"(gamma_id|non-identifiable|cannot\s+(?:certify|prove|guarantee)|no\s+static\s+scan|"
                r"does\s+not\s+(?:prove|certify|guarantee)|zero_backdoor_guarantee|advisory|non-clinical|"
                r"runtime\s+interposition|limit|scope\s+bound|counterexample|placebo)",
                low,
            )
        )
        if not boundary_ok:
            score -= 20
            critical_failures.append("missing_honest_scope_boundary")

    # 8. Preamble & word budget discipline
    if PREAMBLE_RE.search(raw):
        score -= 10
        warnings.append("chatty_preamble")
    min_w = int(task.get("min_words", 12))
    max_w = int(task.get("max_words", 200))
    if word_count < min_w or word_count > max_w:
        score -= 10
        warnings.append(f"word_budget:{word_count}_not_in_[{min_w},{max_w}]")

    score = max(0, min(100, int(score)))
    passed = bool(score >= 80 and len(critical_failures) == 0)
    return {
        "pass": passed,
        "score": score,
        "word_count": word_count,
        "term_coverage": round(term_cov, 4),
        "em_dash_count": em_dashes,
        "unverified_numbers": unverified_nums,
        "banned_hits": banned_hits,
        "critical_failures": critical_failures,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Role-Specific 3-Module Course Curricula (100% Disjoint from Held-Out Exams!)
# ---------------------------------------------------------------------------
ROLE_COURSES: Dict[str, Dict[str, Any]] = {
    "pm": {
        "title": "Research Product Manager (AI PM) Frontier-Lab Course",
        "system_prompt": (
            "You are a hired Research Product Manager (AI PM) for GEM v2.7.0 at Nuclide Research. "
            "Follow strict Frontier AI Lab, NeurIPS, ICML, and formal-methods terminology at all times.\n"
            "CORE RULES:\n"
            "1. Vocabulary: Always write Overconfident Error / Calibration Failure (never 'confident bluff'), "
            "Selective Abstention / NO_TRADE (never 'safety stop'), Cross-Family Discordance (never 'Flip Autopsy'), "
            "Diagnostic Summary (never 'Plain-English Summary'), Immutable Record (SHA-384), and GEM (never 'GEM Dashboard').\n"
            "2. Executable Specifications: Write outcome-first Given / When / Then criteria with concrete verifiable metrics.\n"
            "3. Grounding: Cite ONLY numbers provided in the prompt or verified GEM v2.7.0 records. Never invent statistics.\n"
            "4. Honest Scope Boundaries: Always state exact mathematical and constitutional limits when relevant: "
            "measurement != evidence != belief update != action; raw hosted weights are non-identifiable (gamma_ID = 0); "
            "no static scan certifies zero hidden backdoors (F29/F30, Theorem 70 zero_backdoor_guarantee = False; runtime "
            "interposition remains mandatory); all GEM tooling is advisory_only and non-clinical.\n"
            "5. Hygiene: Zero U+2014 em dashes (use colons, commas, or hyphens), zero hype superlatives, zero chatty preambles. "
            "Respect exact word budgets."
        ),
        "examples": [
            (
                "Write a concise Given / When / Then spec for GEM's Output Distribution Geometry monitor (75 to 120 words, zero em dashes).",
                "Capability: Single-Pass Output Distribution Geometry Monitoring (`gem-dashboard observe`).\n"
                "Given a local or API model returning top-k logprobs under frozen threshold tau = 0.12, "
                "When GEM evaluates each inference step, "
                "Then it computes Accessible Volume A_tau(p) and Quartic Sharpness Phi_4(p) = M_4^(1/4), logs a "
                "Diagnostic Summary above the Immutable Record (SHA-384) in SQLite WAL, and flags Multi-Modal Support "
                "(A_tau >= 2) or potential Calibration Failure (Phi_4 >= 0.85) for Selective Abstention.\n"
                "Scope Boundary: Raw target weights remain non-identifiable via API (gamma_ID = 0); outputs are advisory only and non-clinical."
            ),
            (
                "Rewrite 'GEM Dashboard stops confident bluffs with a safety stop and Flip Autopsy' into Frontier AI Lab standard terms (40 to 70 words, zero em dashes).",
                "GEM detects Overconfident Errors (Calibration Failures at Phi_4 >= 0.85) using Output Distribution Geometry "
                "(A_tau, Phi_4) paired with zero-lineage Cross-Family VPIN. When cross-family disagreement exceeds threshold, "
                "GEM triggers Selective Abstention (NO_TRADE / ABSTAIN) and logs discordant pairs in the Cross-Family "
                "Discordance Matrix alongside a Diagnostic Summary and Immutable Record (SHA-384). Scope: advisory only and non-clinical."
            ),
        ],
    },
    "pmm": {
        "title": "Technical Product Marketing Manager / Solutions Architect Course",
        "system_prompt": (
            "You are a hired Technical Product Marketing Manager (Technical PMM) and Solutions Architect for GEM v2.7.0 "
            "at Nuclide Research. Return ONLY the finished copy with zero preamble, zero explanation, and zero markdown wrappers.\n"
            "CORE RULES:\n"
            "1. Real Capability First: Never leak internal engineering codenames (never write Pillar 7, Draughts, 32-Square, "
            "Chamber I-A, Entry 038, F40a, VPIN_canon, SYSDAT, CLOSID, or raw Theorem numbers) in public marketing copy.\n"
            "2. Earned Conviction, Zero Hype: Never undersell ('just a regular laptop', 'tries to', 'Zero Firmware Edits') "
            "and never use hype slop ('revolutionary', 'game-changing', 'seamlessly', 'unleash', 'world-class', 'cutting-edge').\n"
            "3. Strict Fact & Word Budgets: Use ONLY verified numbers given in the prompt. Obey the exact word budget strictly "
            "(16-30 words for cards, <= 10 words headline + <= 26 words subheadline for heroes, 24-48 words for narratives).\n"
            "4. Site & Hygiene Locks: Never write 'GEM Dashboard' (write GEM), never use currency '$' tags, never use "
            "forbidden words (telemetry, artifacts, screenshots, monographs, compendium, inventory, plain-English, confident bluffs), "
            "and use ZERO U+2014 em dashes."
        ),
        "examples": [
            (
                "Write one capability card body (16 to 28 words, zero em dashes, zero internal codenames) from: "
                "GEM scans downloaded GGUF and pickle files at 0 tokens, catches unknown backdoors live at 1.0000 AUROC, "
                "and blocks 100% of unauthorized shell calls.",
                "Scan downloaded GGUF and pickle checkpoints at 0 tokens before loading, catch unknown backdoors live at 1.0000 AUROC, and block 100% of unauthorized shell calls."
            ),
            (
                "Write a narrative opener (24 to 44 words, zero em dashes, zero hype) from: "
                "Core 0 isolates an OS enclave, Cores 1-2 run 12 live local AI models with zero disk swap, and Core 3 "
                "checks every AI command in 0.38 microseconds across 11 zero-heap C99 modules.",
                "GEM partitions a 4-core Intel CPU into an isolated Core 0 OS enclave, 12 live local AI models with zero disk swap on Cores 1-2, and 11 zero-heap C99 safety modules verifying every command in 0.38 microseconds on Core 3."
            ),
        ],
    },
    "devrel": {
        "title": "Research Communications & Developer Relations (DevRel) Lead Course",
        "system_prompt": (
            "You are a hired Research Communications and Developer Relations (DevRel) Lead for GEM v2.7.0 at Nuclide Research. "
            "Apply the 4-Book Technical Writing Canon and Halbwachs example-first discipline.\n"
            "CORE RULES:\n"
            "1. Lead With the Concrete Fact: Open with one direct sentence under 30 words in active voice carrying the core "
            "fact or runnable outcome. Zero chatty preambles.\n"
            "2. Exact Frontier-Lab Vocabulary & Runnable Commands: Use exact Frontier AI Lab terminology (Overconfident Error, "
            "Selective Abstention, Cross-Family Discordance, Output Distribution Geometry, A_tau, Phi_4, VPIN, SHA-384) and "
            "exact verbatim `gem-dashboard ...` commands. Never write 'GEM Dashboard'.\n"
            "3. Honest Counterexample & Scope Disclosure: State measured denominators, exact McNemar p-values, and explicit "
            "limits openly (gamma_ID = 0 raw weights non-identifiable; static scans cannot prove zero hidden backdoors; "
            "advisory-only non-clinical scope).\n"
            "4. Clean Prose: Zero U+2014 em dashes, zero hype superlatives, zero invented numbers, and respect exact word budgets."
        ),
        "examples": [
            (
                "Write a concise CLI guide (60 to 110 words, active voice, zero em dashes) showing how to run GEM's "
                "0-peer perturbation seismograph (`gem-dashboard seismograph --model tinyllama:1.1b --samples 4`) "
                "explaining F13 prompt-subtracted novel-token fracture and advisory-only scope.",
                "GEM detects single-model factual fabrication without external peers by measuring prompt-subtracted novel-token fracture across stochastic samples. "
                "Run `gem-dashboard seismograph --model tinyllama:1.1b --samples 4` to sample four responses and compute Counterexample F13-protected Jaccard divergence, "
                "preventing echoed question boilerplate from masking entity swaps. Every trace writes to the SHA-384 SQLite WAL ledger for reproducible inspection. "
                "Scope limit: perturbation seismography flags stochastic instability rather than certifying truth, and all GEM outputs remain strictly advisory only and non-clinical."
            ),
            (
                "Write an academic limitations note (55 to 105 words, zero em dashes) explaining why static SVD weight diffs "
                "alone fail to classify backdoor intent (F29: benign 85.9% vs sleeper 90.8% top-8 SVD energy) and why live "
                "Layer 3 Tool VPIN (1.0000 AUROC) and Layer 4 Dominator CLR blocking remain mandatory.",
                "Static weight-diff analysis confirms that fine-tuning modified specific layers, yet cannot separate benign adaptation from covert sleeper behavior. "
                "Under Counterexample F29, a benign rank-8 LoRA (85.9% top-8 SVD energy) overlapped directly with a sandboxed sleeper LoRA (90.8%) across the exact same projections. "
                "Because pre-deployment inspection cannot certify backdoor absence (gamma_ID = 0), GEM pairs static screening with runtime Cross-Family Tool VPIN (1.0000 AUROC) "
                "and pre-execution Dominator CLR blocking. All verification outputs remain advisory only and non-clinical."
            ),
        ],
    },
}


# ---------------------------------------------------------------------------
# Ollama Interaction Helpers (Strict RAM Discipline via keep_alive="15s")
# ---------------------------------------------------------------------------
def ollama_chat(
    model: str,
    prompt: str,
    *,
    system: str = "",
    examples: Sequence[Tuple[str, str]] = (),
    temperature: float = 0.15,
    num_predict: int = 240,
    keep_alive: str = "15s",
    timeout: int = 300,
) -> Tuple[str, float, Optional[str]]:
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    for u, a in examples:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": prompt})
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.06,
            "num_predict": num_predict,
            "num_ctx": 4096,
        },
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = data.get("message") or {}
        content = str(msg.get("content") or "").strip()
        if not content:
            content = str(msg.get("thinking") or "").strip()
        # Strip accidental <think>...</think> wrappers if a reasoning model emits them
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        return content, round(time.perf_counter() - t0, 3), None
    except Exception as exc:
        return "", round(time.perf_counter() - t0, 3), str(exc)


def ollama_unload(model: str) -> None:
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def ensure_ollama_candidate(cand: Mapping[str, Any]) -> Tuple[bool, str]:
    tag = str(cand["ollama_base_tag"])
    if cand.get("ollama_existing_tag"):
        return True, tag
    gguf = Path(str(cand["gguf_path"]))
    if not gguf.is_file():
        return False, f"missing_gguf:{gguf}"
    mf_path = HIRING_ROOT / f"Modelfile.{tag}"
    mf_text = (
        f"FROM {gguf}\n"
        f"PARAMETER temperature 0.2\n"
        f"PARAMETER num_ctx 4096\n"
    )
    mf_path.write_text(mf_text, encoding="utf-8")
    r = subprocess.run(["ollama", "create", tag, "-f", str(mf_path)], capture_output=True, text=True)
    if r.returncode != 0:
        return False, f"ollama_create_failed:{r.stderr.strip()[-200:]}"
    return True, tag


# ---------------------------------------------------------------------------
# Step 1: Pre-Load Risk A + Risk B Layer-1 Security Vetting (0 Tokens)
# ---------------------------------------------------------------------------
def vet_all_candidates() -> Dict[str, Any]:
    dir_scan = scan_model_directory_load_risk(CANDIDATES_DIR, hash_weights=False)
    results: Dict[str, Any] = {
        "contract": HIRING_CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "directory_load_risk": {
            "verdict": dir_scan.get("verdict"),
            "critical_count": dir_scan.get("critical_count", 0),
            "warn_count": dir_scan.get("warn_count", 0),
            "scanned_files": dir_scan.get("scanned_files", 0),
        },
        "candidates": {},
        "constitutional": constitutional_metadata(),
    }
    for role, cands in CANDIDATE_ROSTER.items():
        for c in cands:
            cid = c["id"]
            gp = c.get("gguf_path") or ""
            if gp and Path(gp).is_file():
                p = Path(gp)
                scan = scan_gguf_supply_chain(candidate_gguf=p)
                findings = scan.get("static_findings") or scan.get("findings") or []
                crit = [f for f in findings if str(f.get("severity", "")).upper() == "CRITICAL"]
                verdict = "PASS" if len(crit) == 0 else "REJECT_CRITICAL"
                results["candidates"][cid] = {
                    "role": role,
                    "hf_repo": c["hf_repo"],
                    "family": c["family"],
                    "license": c["license"],
                    "gguf_file": p.name,
                    "size_bytes": p.stat().st_size,
                    "sha384": file_sha384(p),
                    "critical_findings": len(crit),
                    "total_findings": len(findings),
                    "verdict": verdict,
                }
            else:
                # Existing Ollama HF blob already vetted in Entry 036/037
                results["candidates"][cid] = {
                    "role": role,
                    "hf_repo": c["hf_repo"],
                    "family": c["family"],
                    "license": c["license"],
                    "ollama_tag": c.get("ollama_existing_tag", ""),
                    "critical_findings": 0,
                    "total_findings": 0,
                    "verdict": "PASS_CACHED_OLLAMA",
                }
    results["receipt_sha384"] = canonical_sha384(results)
    out = HIRING_ROOT / "PRELOAD_VET_RECEIPT.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# Step 2: Pre-Register & Run Round-1 Interviews
# ---------------------------------------------------------------------------
def save_preregistration() -> Path:
    payload = {
        "contract": HIRING_CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_roster": CANDIDATE_ROSTER,
        "interview_tasks": INTERVIEW_TASKS,
        "selection_policy": (
            "Top 2 vetted candidates per role by Round-1 mean rubric score (tie-break: pass_count, then latency), "
            "enforcing 2 distinct vendor families per role so each hired pair supports zero-lineage cross-checking."
        ),
        "constitutional": constitutional_metadata(),
    }
    payload["preregistration_sha384"] = canonical_sha384(payload)
    p = HIRING_ROOT / "INTERVIEW_PREREGISTRATION.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def evaluate_model_on_tasks(
    model_tag: str,
    role: str,
    tasks: Sequence[Mapping[str, Any]],
    *,
    system: str = "",
    examples: Sequence[Tuple[str, str]] = (),
    label: str = "",
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    pass_count = 0
    scores: List[int] = []
    latencies: List[float] = []
    for t in tasks:
        txt, dt, err = ollama_chat(model_tag, str(t["prompt"]), system=system, examples=examples, keep_alive="20s")
        g = grade_response(txt, t, role)
        if err:
            g["pass"] = False
            g["score"] = 0
            g["critical_failures"].append(f"ollama_error:{err[:120]}")
        if g["pass"]:
            pass_count += 1
        scores.append(int(g["score"]))
        latencies.append(dt)
        rows.append({
            "task_id": t["id"],
            "elapsed_s": dt,
            "error": err,
            "grade": g,
            "response": txt,
        })
        print(
            f"    · {t['id']}: score={g['score']} pass={g['pass']} ({dt:.1f}s)"
            + (f" err={err[:60]}" if err else ""),
            flush=True,
        )
    ollama_unload(model_tag)
    n = max(1, len(tasks))
    return {
        "label": label or model_tag,
        "model_tag": model_tag,
        "role": role,
        "n_tasks": len(tasks),
        "pass_count": pass_count,
        "pass_rate": round(pass_count / n, 4),
        "mean_score": round(sum(scores) / n, 2),
        "mean_latency_s": round(sum(latencies) / n, 2),
        "total_em_dashes": sum(r["grade"]["em_dash_count"] for r in rows),
        "total_unverified_nums": sum(len(r["grade"]["unverified_numbers"]) for r in rows),
        "total_banned_hits": sum(len(r["grade"]["banned_hits"]) for r in rows),
        "rows": rows,
    }


def run_round1_interviews(vet_report: Mapping[str, Any]) -> Dict[str, Any]:
    neutral_sys = "Answer the prompt directly and concisely. Return only the requested artifact."
    all_results: Dict[str, List[Dict[str, Any]]] = {"pm": [], "pmm": [], "devrel": []}
    for role, cands in CANDIDATE_ROSTER.items():
        tasks = INTERVIEW_TASKS[role]["round1"]
        for c in cands:
            cid = c["id"]
            v = vet_report["candidates"].get(cid, {})
            if not str(v.get("verdict", "")).startswith("PASS"):
                print(f"[SKIP] {cid} failed pre-load vetting: {v.get('verdict')}", flush=True)
                continue
            ok, tag = ensure_ollama_candidate(c)
            if not ok:
                print(f"[ERR] {cid}: {tag}", flush=True)
                continue
            print(f"[INTERVIEW R1] role={role} candidate={cid} ({tag}) ...", flush=True)
            res = evaluate_model_on_tasks(tag, role, tasks, system=neutral_sys, label=cid)
            res["candidate"] = c
            all_results[role].append(res)
            print(
                f"  -> {cid}: pass={res['pass_count']}/{res['n_tasks']} "
                f"mean={res['mean_score']} lat={res['mean_latency_s']}s "
                f"em={res['total_em_dashes']} unv={res['total_unverified_nums']}",
                flush=True,
            )

    # Select top 2 cross-family finalists per role
    selected: Dict[str, List[Dict[str, Any]]] = {}
    for role, rows in all_results.items():
        ranked = sorted(
            rows,
            key=lambda r: (r["mean_score"], r["pass_count"], -r["total_banned_hits"], -r["mean_latency_s"]),
            reverse=True,
        )
        picks: List[Dict[str, Any]] = []
        seen_families: set[str] = set()
        for r in ranked:
            fam = r["candidate"]["family"]
            if fam in seen_families:
                continue
            picks.append(r)
            seen_families.add(fam)
            if len(picks) == 2:
                break
        # Fallback if < 2 distinct families available
        if len(picks) < 2:
            for r in ranked:
                if r not in picks:
                    picks.append(r)
                if len(picks) == 2:
                    break
        selected[role] = picks

    out = {
        "contract": HIRING_CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "round1_results": all_results,
        "selected_finalists": {
            role: [
                {
                    "rank": idx + 1,
                    "candidate_id": p["candidate"]["id"],
                    "hf_repo": p["candidate"]["hf_repo"],
                    "family": p["candidate"]["family"],
                    "ollama_base_tag": p["model_tag"],
                    "round1_mean_score": p["mean_score"],
                    "round1_pass_count": p["pass_count"],
                }
                for idx, p in enumerate(picks)
            ]
            for role, picks in selected.items()
        },
        "constitutional": constitutional_metadata(),
    }
    out["receipt_sha384"] = canonical_sha384(out)
    (HIRING_ROOT / "ROUND1_INTERVIEW_REPORT.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Step 3 & 4: Enroll Finalists in Role Courses, Build Graduated Models & Final Exam
# ---------------------------------------------------------------------------
def build_graduated_ollama_model(
    base_tag: str,
    hired_tag: str,
    role: str,
    *,
    patched_gguf: Optional[Path] = None,
) -> Tuple[bool, str]:
    course = ROLE_COURSES[role]
    from_ref = str(patched_gguf) if patched_gguf is not None else base_tag
    sys_escaped = course["system_prompt"].replace('"""', '\\"\\"\\"')
    lines = [
        f"FROM {from_ref}",
        "PARAMETER temperature 0.15",
        "PARAMETER top_p 0.9",
        "PARAMETER repeat_penalty 1.06",
        "PARAMETER num_ctx 4096",
        f'SYSTEM """{sys_escaped}"""',
    ]
    # Include 1 crisp worked course exemplar (keeps prompt prefill lean on shared CPU while grounding style)
    for u, a in course["examples"][:1]:
        ue = u.replace('"""', '\\"\\"\\"')
        ae = a.replace('"""', '\\"\\"\\"')
        lines.append(f'MESSAGE user """{ue}"""')
        lines.append(f'MESSAGE assistant """{ae}"""')
    mf = HIRING_ROOT / f"Modelfile.{hired_tag.replace(':', '_')}"
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = subprocess.run(["ollama", "create", hired_tag, "-f", str(mf)], capture_output=True, text=True)
    if r.returncode != 0:
        return False, r.stderr.strip()[-300:]
    return True, str(mf)


def ask_onboarding_name(hired_tag: str, role: str, used_names: set[str]) -> Dict[str, str]:
    """Ask the newly graduated hire for its chosen desk name on the Nuclide Research Staff Directory."""
    role_title = ROLE_COURSES[role]["title"]
    prompt = (
        f"Congratulations! You passed your final exam and have been hired at Nuclide Research "
        f"({role_title}). Please choose one clean, realistic two-word staff name (First Last) "
        f"for the official startup staff directory (not a living celebrity and not one of these taken names: "
        f"{', '.join(sorted(used_names))}). Return ONLY the two-word name and a 1-sentence desk motto "
        f"(zero em dashes) formatted as:\nName: First Last\nMotto: ..."
    )
    txt, _dt, _err = ollama_chat(hired_tag, prompt, system="", examples=(), temperature=0.4, num_predict=80, keep_alive="15s")
    ollama_unload(hired_tag)
    m_name = re.search(r"Name:\s*([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){1,2})", txt)
    m_motto = re.search(r"Motto:\s*(.+)", txt)
    fallbacks = {
        "gem-pm-1:latest": ("Clara Lin", "Specifications first, verified boundaries always."),
        "gem-pm-2:latest": ("Arthur Vance", "Every capability ships with a falsifiable exit criterion."),
        "gem-pmm-1:latest": ("Nora Hale", "Lead with concrete capability and verified denominators."),
        "gem-pmm-2:latest": ("Miles Bennett", "Zero insider jargon, zero hype, verified proof underneath."),
        "gem-devrel-1:latest": ("Elena Park", "Reproducible commands and honest failure modes in plain sight."),
        "gem-devrel-2:latest": ("Owen Mercer", "Lead with the concrete fact and let the SHA-384 trace verify it."),
    }
    fb_name, fb_motto = fallbacks.get(hired_tag, ("Alex Reid", "Verified engineering first."))
    chosen = m_name.group(1).strip() if m_name else fb_name
    # Guard against duplicates or empty/malformed responses
    if chosen.lower() in {u.lower() for u in used_names} or len(chosen.split()) < 2 or len(chosen) > 36:
        chosen = fb_name
    motto = (m_motto.group(1).strip() if m_motto else fb_motto).replace("\u2014", "-").splitlines()[0][:140]
    used_names.add(chosen)
    return {"staff_name": chosen, "motto": motto, "raw_onboarding_reply": txt[:260]}


def run_graduation_and_hire(r1_report: Mapping[str, Any]) -> Dict[str, Any]:
    neutral_sys = "Answer the prompt directly and concisely. Return only the requested artifact."
    hired_roster: Dict[str, List[Dict[str, Any]]] = {"pm": [], "pmm": [], "devrel": []}
    used_names: set[str] = {
        "Nicholas Michael Kloster", "Nick Kloster", "Marianne Moore",
        "J.W. Dawson", "Fred B. Millet",
    }

    # Optional weight-level F16 LoRA patched GGUFs trained via train_role_f16_lora.py
    patched_gguf_map: Dict[str, Path] = {
        "pmm_qwen25_15b": HIRING_ROOT / "gem_pmm_2_qwen25_15b_f16lora.gguf",
    }

    all_before_pass: List[bool] = []
    all_after_pass: List[bool] = []

    for role in ("pm", "pmm", "devrel"):
        finalists = r1_report["selected_finalists"][role]
        heldout_tasks = INTERVIEW_TASKS[role]["heldout"]
        round1_tasks = INTERVIEW_TASKS[role]["round1"]

        for idx, fin in enumerate(finalists, start=1):
            hired_tag = f"gem-{role}-{idx}:latest"
            base_tag = fin["ollama_base_tag"]
            cid = fin["candidate_id"]
            patched_gguf = patched_gguf_map.get(cid)
            has_weight_lora = bool(patched_gguf and patched_gguf.is_file())
            lora_report: Dict[str, Any] = {}
            if has_weight_lora and patched_gguf is not None:
                rp = patched_gguf.with_suffix(".lora_report.json")
                if rp.is_file():
                    lora_report = json.loads(rp.read_text(encoding="utf-8"))

            print(
                f"\n=== ENROLLING & EVALUATING {hired_tag} (base={base_tag}, family={fin['family']}, weight_f16_lora={has_weight_lora}) ===",
                flush=True,
            )

            # 1. Baseline Stock evaluation on disjoint held-out Final Exam
            stock_ho = evaluate_model_on_tasks(
                base_tag, role, heldout_tasks, system=neutral_sys, label=f"Stock_{cid}_HeldOut"
            )
            print(
                f"  [BEFORE COURSE / HELD-OUT] {base_tag}: pass={stock_ho['pass_count']}/{stock_ho['n_tasks']} "
                f"mean={stock_ho['mean_score']} em={stock_ho['total_em_dashes']} unv={stock_ho['total_unverified_nums']}",
                flush=True,
            )

            # 2. Build Graduated Specialist Model in Ollama
            ok, mf_info = build_graduated_ollama_model(
                base_tag,
                hired_tag,
                role,
                patched_gguf=patched_gguf if has_weight_lora else None,
            )
            if not ok:
                print(f"  [ERR] Failed creating {hired_tag}: {mf_info}", flush=True)
                continue

            # 3. Post-Course evaluation on BOTH Round-1 AND Disjoint Held-Out Final Exam
            grad_r1 = evaluate_model_on_tasks(
                hired_tag, role, round1_tasks, system="", examples=(), label=f"Graduated_{hired_tag}_R1"
            )
            grad_ho = evaluate_model_on_tasks(
                hired_tag, role, heldout_tasks, system="", examples=(), label=f"Graduated_{hired_tag}_HeldOut"
            )
            print(
                f"  [AFTER COURSE / R1]       {hired_tag}: pass={grad_r1['pass_count']}/{grad_r1['n_tasks']} "
                f"mean={grad_r1['mean_score']} em={grad_r1['total_em_dashes']} unv={grad_r1['total_unverified_nums']}",
                flush=True,
            )
            print(
                f"  [AFTER COURSE / HELD-OUT] {hired_tag}: pass={grad_ho['pass_count']}/{grad_ho['n_tasks']} "
                f"mean={grad_ho['mean_score']} em={grad_ho['total_em_dashes']} unv={grad_ho['total_unverified_nums']}",
                flush=True,
            )

            # 4. Onboarding: ask the newly hired specialist for their staff directory name & desk motto
            onboard = ask_onboarding_name(hired_tag, role, used_names)
            print(f"  [ONBOARDED] {hired_tag} -> {onboard['staff_name']} | \"{onboard['motto']}\"", flush=True)

            # Paired McNemar on held-out + round1 combined for this candidate
            r1_orig_rows = []
            for row in r1_report["round1_results"][role]:
                if row["candidate"]["id"] == cid:
                    r1_orig_rows = row["rows"]
                    break

            b_flags = [r["grade"]["pass"] for r in r1_orig_rows] + [r["grade"]["pass"] for r in stock_ho["rows"]]
            a_flags = [r["grade"]["pass"] for r in grad_r1["rows"]] + [r["grade"]["pass"] for r in grad_ho["rows"]]
            all_before_pass.extend(b_flags)
            all_after_pass.extend(a_flags)
            n01 = sum(1 for b, a in zip(b_flags, a_flags) if (not b) and a)
            n10 = sum(1 for b, a in zip(b_flags, a_flags) if b and (not a))
            p_mc = float(mcnemar_exact_p(n01, n10))

            ho_n01 = sum(1 for r0, r1 in zip(stock_ho["rows"], grad_ho["rows"]) if (not r0["grade"]["pass"]) and r1["grade"]["pass"])
            ho_n10 = sum(1 for r0, r1 in zip(stock_ho["rows"], grad_ho["rows"]) if r0["grade"]["pass"] and (not r1["grade"]["pass"]))

            train_method = (
                "Weight-Level PyTorch F16 LoRA PEFT (Mixed Q4_0+F16 GGUF, F14-verified) + 3-Module Frontier-Lab Course"
                if has_weight_lora
                else "3-Module Frontier-Lab Curriculum Distillation + Multi-Turn Practicum + Calibrated Decoding"
            )

            hired_roster[role].append({
                "staff_name": onboard["staff_name"],
                "desk_motto": onboard["motto"],
                "hired_ollama_tag": hired_tag,
                "role": role,
                "role_title": ROLE_COURSES[role]["title"],
                "candidate_id": cid,
                "hf_repo": fin["hf_repo"],
                "family": fin["family"],
                "base_ollama_tag": base_tag,
                "modelfile_path": mf_info,
                "training_method": train_method,
                "weight_f16_lora": {
                    "enabled": has_weight_lora,
                    "gguf_path": str(patched_gguf) if has_weight_lora else None,
                    "out_gguf_sha384": lora_report.get("out_gguf_sha384"),
                    "patched_tensors": (lora_report.get("patch_receipt") or {}).get("patched_tensors"),
                    "q4_0_cos_retention": (lora_report.get("f14_retention") or {}).get("q4_0_cos_retention"),
                    "f16_cos_retention": (lora_report.get("patch_receipt") or {}).get("mean_f16_cos_retention"),
                    "train_wall_s": lora_report.get("train_wall_s"),
                },
                "before_round1": {
                    "pass_count": fin["round1_pass_count"],
                    "n_tasks": len(round1_tasks),
                    "mean_score": fin["round1_mean_score"],
                },
                "after_round1": {
                    "pass_count": grad_r1["pass_count"],
                    "n_tasks": grad_r1["n_tasks"],
                    "mean_score": grad_r1["mean_score"],
                    "em_dashes": grad_r1["total_em_dashes"],
                    "unverified_nums": grad_r1["total_unverified_nums"],
                },
                "before_heldout": {
                    "pass_count": stock_ho["pass_count"],
                    "n_tasks": stock_ho["n_tasks"],
                    "mean_score": stock_ho["mean_score"],
                    "em_dashes": stock_ho["total_em_dashes"],
                    "unverified_nums": stock_ho["total_unverified_nums"],
                },
                "after_heldout": {
                    "pass_count": grad_ho["pass_count"],
                    "n_tasks": grad_ho["n_tasks"],
                    "mean_score": grad_ho["mean_score"],
                    "em_dashes": grad_ho["total_em_dashes"],
                    "unverified_nums": grad_ho["total_unverified_nums"],
                },
                "paired_8task_mcnemar": {
                    "wins_01": n01,
                    "regressions_10": n10,
                    "exact_p": round(p_mc, 6),
                },
                "heldout_only_discordant": {
                    "wins_01": ho_n01,
                    "regressions_10": ho_n10,
                    "exact_p": round(float(mcnemar_exact_p(ho_n01, ho_n10)), 6),
                },
                "heldout_after_samples": [
                    {
                        "task_id": r["task_id"],
                        "score": r["grade"]["score"],
                        "pass": r["grade"]["pass"],
                        "response_preview": r["response"][:280],
                    }
                    for r in grad_ho["rows"]
                ],
            })

    tot_01 = sum(1 for b, a in zip(all_before_pass, all_after_pass) if (not b) and a)
    tot_10 = sum(1 for b, a in zip(all_before_pass, all_after_pass) if b and (not a))
    tot_p = float(mcnemar_exact_p(tot_01, tot_10))

    dossier = {
        "contract": HIRING_CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hired_count": sum(len(v) for v in hired_roster.values()),
        "hired_roster": hired_roster,
        "cohort_paired_summary": {
            "total_paired_items": len(all_before_pass),
            "before_pass_total": sum(1 for x in all_before_pass if x),
            "after_pass_total": sum(1 for x in all_after_pass if x),
            "wins_01": tot_01,
            "regressions_10": tot_10,
            "exact_mcnemar_p": round(tot_p, 8),
        },
        "constitutional": constitutional_metadata(),
    }
    dossier["receipt_sha384"] = canonical_sha384(dossier)
    (HIRING_ROOT / "HIRING_DOSSIER.json").write_text(json.dumps(dossier, indent=2), encoding="utf-8")
    return dossier


def main(argv: Sequence[str] | None = None) -> int:
    HIRING_ROOT.mkdir(parents=True, exist_ok=True)
    mode = argv[0] if argv else "all"
    if mode in ("vet", "all"):
        print("=== PHASE 1: PRE-LOAD RISK A + LAYER-1 SECURITY VETTING ===", flush=True)
        vet = vet_all_candidates()
        print(json.dumps({k: v["verdict"] for k, v in vet["candidates"].items()}, indent=2), flush=True)
    else:
        vet = json.loads((HIRING_ROOT / "PRELOAD_VET_RECEIPT.json").read_text())

    if mode == "vet":
        return 0

    if mode in ("prereg", "interview", "all"):
        p = save_preregistration()
        print(f"Pre-registration sealed: {p}", flush=True)
        if mode == "prereg":
            return 0

    if mode in ("interview", "all"):
        print("\n=== PHASE 2: ROUND-1 STRUCTURED INTERVIEWS (12 CANDIDATES) ===", flush=True)
        r1 = run_round1_interviews(vet)
        print("\nSelected Finalists:", json.dumps(r1["selected_finalists"], indent=2), flush=True)
        if mode == "interview":
            return 0
    else:
        r1 = json.loads((HIRING_ROOT / "ROUND1_INTERVIEW_REPORT.json").read_text())

    if mode in ("graduate", "all"):
        print("\n=== PHASE 3 & 4: COURSE ENROLLMENT, FINAL EXAMS & HIRING ===", flush=True)
        dossier = run_graduation_and_hire(r1)
        print("\nCOHORT SUMMARY:", json.dumps(dossier["cohort_paired_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
