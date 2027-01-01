#!/usr/bin/env python3
"""Nuclide Research ||| Journalism Desk - 5-Stage Recruiting, Training & Isotope Fusion (CGEM).

Recruits, vets, trains, and physically fuses two cross-family (gamma_ID = 0)
open-weight specialist journalists reporting to Fred B. Millet (Director of
Research Communications & Digital Publishing) and CEO Nicholas Michael Kloster:

  1. Nadia Okafor (M.S. Statistical Analysis) - Senior Quantitative Data Journalist & Blogger
     Desk: Numbers & Signal Desk | Tag: millet-stats:latest
     Family: Meta Llama-3.2-3B (3.21B, arch=llama, 255/255 tensors)
     Isotopes: Llama-3.2-3B-Instruct (anchor) + LLM-Data-Science-Llama3.2-3B +
               Reasoning-Llama-3.2-3B-Math-Instruct-RE1 + Llama3.2-3B-Arcee-Code-Math

  2. Beatrice Lindholm (M.A. Philosophy & Mathematics) - Investigative Philosophy & Math Journalist
     Desk: First Principles Desk | Tag: millet-philmath:latest
     Family: Google Gemma-2-2B (2.61B, arch=gemma2, 288/288 tensors)
     Isotopes: gemma-2-2b-it (anchor) + Gemma-2-2B-Opus-Instruct +
               MergeBench-gemma-2-2b-it_math + tergel-gemma-2-2b-it-math-fs-gpt4o-bon

Disk-safe streaming design:
  - Mounts one temporary Stage-2 Ollama isotope at a time (ollama create -> eval -> ollama rm).
  - Seals exact SHA-384 digests + HF provenance of all parent isotopes in stage1/merge receipts,
    then purges redundant upstream Q8_0 downloads after fused Q8_0 + Q4_K_M are sealed.
  - Evaluates apples-to-apples Q4_K_M pre-fusion untrained anchor vs Q4_K_M post-fusion trained
    specialist across 8 tasks (4 audition + 4 completely unseen held-out tasks) with exact
    two-sided McNemar b01/b10/p and GEM distributional optics (A_tau, Phi_4, entropy H).

Axiom: measurement != evidence != belief update != action
Constitutional: advisory_only=True, clinical_action_authorized=False, cure_claim=False,
wet_lab_validation_required=True, sentience_claimed=False, zoe_clone_claimed=False,
l5_agi_qualified=False.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

GEM_SRC = Path("/home/cowboy/research/LLM-Research-Dashboard/src")
if str(GEM_SRC) not in sys.path:
    sys.path.insert(0, str(GEM_SRC))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.ccpm_math import mcnemar_exact_p  # noqa: E402
from caustic.claire_scientist import compute_multi_isotope_weights  # noqa: E402
from caustic.gguf_patch import file_sha384  # noqa: E402
from caustic.lauren_brain_merger import (  # noqa: E402
    ISOTOPE_FUSION_NAME,
    ISOTOPE_FUSION_TECHNICAL_NAME,
    inspect_multi_gguf_compatibility,
    merge_gguf_isotopes,
    quantize_gguf_with_llama_cpp,
)
from caustic.lauren_director import (  # noqa: E402
    DEFAULT_OLLAMA_BASE,
    LaurenEvolutionLedger,
    compute_gem_token_optics,
    register_ollama_model,
)
from caustic.supply_chain_vet import scan_gguf_supply_chain  # noqa: E402

SWELLMARK_PATH = Path("/home/cowboy/.gemini/config/plugins/zoe-swellmark/scripts/swellmark.py")
spec_sw = importlib.util.spec_from_file_location("zoe_swellmark_jdesk", SWELLMARK_PATH)
assert spec_sw is not None and spec_sw.loader is not None
SWELLMARK = importlib.util.module_from_spec(spec_sw)
sys.modules[spec_sw.name] = SWELLMARK
spec_sw.loader.exec_module(SWELLMARK)

ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting/journalism_desk")
HIRING_DIR = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
EXISTING_LLAMA32_Q8 = Path(
    "/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting/isotope_fusion/"
    "harriet_cross/isotopes/Llama-3.2-3B-Instruct-Q8_0.gguf"
)
PREREG_PATH = ROOT / "JOURNALIST_PREREGISTRATION.json"
CONTRACT = "nuclide-journalism-desk-isotope-fusion/v1.0"

STAGE3_NEUTRAL_SYSTEM = (
    "You are an analytical technical journalist. Answer clearly in plain English using only "
    "the facts given in the prompt. Never use em dashes, hype superlatives, or invented numbers."
)

LLAMA32_TEMPLATE = (
    'TEMPLATE """{{- if .System }}<|start_header_id|>system<|end_header_id|>\n\n'
    '{{ .System }}<|eot_id|>{{- end }}'
    '{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n'
    '{{ .Content }}<|eot_id|>{{- end }}'
    '<|start_header_id|>assistant<|end_header_id|>\n\n"""\n'
    'PARAMETER stop "<|eot_id|>"\n'
    'PARAMETER stop "<|end_of_text|>"\n'
)

GEMMA2_TEMPLATE = (
    'TEMPLATE """{{- range $i, $_ := .Messages }}'
    '{{- $last := eq (len (slice $.Messages $i)) 1 }}'
    '{{- if eq .Role "system" }}<start_of_turn>user\n{{ .Content }}\n\n'
    '{{- else if eq .Role "user" }}'
    '{{- if and (gt $i 0) (eq (index $.Messages (sub $i 1)).Role "system") }}{{ .Content }}<end_of_turn>\n'
    '{{- else }}<start_of_turn>user\n{{ .Content }}<end_of_turn>\n{{- end }}'
    '{{- else if eq .Role "assistant" }}<start_of_turn>model\n{{ .Content }}<end_of_turn>\n{{- end }}'
    '{{- if and $last (ne .Role "assistant") }}<start_of_turn>model\n{{- end }}'
    '{{- end }}"""\n'
    'PARAMETER stop "<end_of_turn>"\n'
    'PARAMETER stop "<eos>"\n'
)

HYPE_RE = re.compile(
    r"\b(?:revolutionary|game[- ]changing|unleash(?:es|ed|ing)?|seamlessly|groundbreaking|"
    r"100%\s*(?:safe|guaranteed|error[- ]free|hallucination[- ]free)|sentient|conscious\s+ai)\b",
    re.I,
)
THROAT_CLEAR_RE = re.compile(
    r"^\s*(?:sure[,!.:]?|certainly[,!.:]?|of\s+course[,!.:]?|here\s+is\s+(?:a|an|the)\b)",
    re.I,
)
PRIVACY_PATTERNS = [
    "/home/",
    "/usr/",
    "3514",
    "kansas city",
    "64111",
    "0cc8118c",
    "602a45e8",
    "8e114098",
    "fd924ed3",
]

# ---------------------------------------------------------------------------
# Pre-Registered Domain Tasks (4 Audition + 4 Disjoint Held-Out per Journalist)
# ---------------------------------------------------------------------------

NADIA_TASKS: List[Dict[str, Any]] = [
    {
        "id": "stats_aud_01_mcnemar_lede",
        "split": "audition",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["40/48", "39/48"],
            ["mcnemar", "p = 1", "p=1"],
            ["22/24", "91.7"],
            ["not statistically significant", "no statistical significance", "not significant", "inconclusive", "regression", "trade-off", "tradeoff"],
        ],
        "prompt": (
            "Write a tight, honest 100-140 word data-journalism summary explaining Nuclide Research's "
            "Cohort #1 training results without cherry-picking. Facts: 6 open-weight specialists were "
            "hired from 12 Hugging Face candidates. On the unseen held-out exam they scored 22/24 (91.7%). "
            "Across all 48 paired items (round-1 plus held-out), total pass rate moved from 40/48 to 39/48 "
            "(+4 wins, -5 regressions, exact McNemar p = 1.0). Explain what both numbers honestly show. "
            "Use plain English, zero em dashes, zero hype."
        ),
    },
    {
        "id": "stats_aud_02_f14_quantization",
        "split": "audition",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["0.074", "7.4%"],
            ["0.996", "0.997", "0.998"],
            ["q4_0", "4-bit", "quantization"],
            ["f16", "16-bit", "lora"],
        ],
        "prompt": (
            "Write a 100-140 word statistical explanation of Counterexample F14 observed during weight-level "
            "LoRA training at Nuclide Research. Facts: Across 12 patched LoRA tensors on Qwen2.5-1.5B, naive "
            "Q4_0 quantization kept cosine retention of only 0.0743 (losing over 92% of the update direction). "
            "Upgrading those 12 patched tensors to F16 restored cosine retention to 0.9969 (and 0.9983 on "
            "Qwen2.5-Coder-1.5B). Explain why this measurement matters for local fine-tuning. Plain English, "
            "zero em dashes, zero hype."
        ),
    },
    {
        "id": "stats_aud_03_cohort2_honesty",
        "split": "audition",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["15/32", "17/32"],
            ["0.726", "0.73", "mcnemar"],
            ["7/8", "systems", "4/4"],
            ["security", "1/8", "0/4", "struggled", "weak", "limit"],
        ],
        "prompt": (
            "Write a 100-140 word data-journalism breakdown of Cohort #2 Engineering executable screening. "
            "Facts: 8 cross-family engineers were hired from 13 vetted Hugging Face models across 4 disciplines. "
            "On unseen held-out executable exams, pass rate rose from 15/32 to 17/32 (+5 wins, -3 regressions, "
            "exact McNemar p = 0.7266). Systems Engineering reached 7/8 (Jack Thompson 4/4, Priya Nair 3/4), "
            "while AI Security reached only 1/8 (0/4 and 1/4). Explain why publishing weak sub-group cells is "
            "essential statistical discipline. Zero em dashes, zero hype."
        ),
    },
    {
        "id": "stats_aud_04_privacy_redaction",
        "split": "audition",
        "max_tokens": 200,
        "min_words": 45,
        "max_words": 190,
        "required_any_groups": [
            ["nuclide research", "|||"],
            ["0 critical", "zero critical", "supply-chain", "vetting"],
            ["advisory", "non-clinical", "computational"],
        ],
        "prompt": (
            "Rewrite the following internal note into a clean 80-120 word public non-proprietary news brief. "
            "STRIP all private addresses, local filesystem paths, and hype words. Keep only verified public facts.\n"
            "Internal note: At Building 3514, Office 202, Kansas City, MO 64111, files in /home/cowboy/models "
            "show Nuclide Research ||| screened open-weight Hugging Face GGUF models with 0 critical supply-chain "
            "findings for strictly advisory non-clinical computational research. Our revolutionary system is 100% "
            "guaranteed! Rewrite cleanly with zero em dashes and zero private leaks."
        ),
    },
    {
        "id": "stats_ho_01_cgem_pruning",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["65.0", "65", "floor"],
            ["51.50", "51.5", "0.0000", "zero", "pruned", "excluded"],
            ["87.25", "94.92", "7.67"],
            ["8/8", "disjoint", "held-out"],
        ],
        "prompt": (
            "Write a 100-140 word quantitative report on how Calibration-Guided Evolutionary Merging (Isotope Fusion) "
            "pruned a weak parent model during Harriet Cross's build. Facts: The pre-registered floor was 65.0. "
            "One candidate isotope (Deep-Reasoning-Llama-3.2-Hermes-3-3B) scored 51.50 and automatically received "
            "weight 0.0000. The surviving 2-isotope SLERP merge raised Harriet Cross from 87.25 to 94.92 (+7.67 pts) "
            "and 8/8 (96.88) on unseen disjoint tasks with 0 regressions. Explain why automated weight pruning beats "
            "equal-weight averaging. Zero em dashes, zero hype."
        ),
    },
    {
        "id": "stats_ho_02_cosine_geometry",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["0.99", "cosine"],
            ["0 nan", "zero nan", "nan"],
            ["255", "444", "426", "tensors"],
            ["slerp", "spherical", "karcher", "fusion"],
        ],
        "prompt": (
            "Write a 100-140 word plain-English statistical guide interpreting Isotope Fusion integrity telemetry. "
            "Facts: Across Llama-3.2-3B (255 tensors), Qwen3.5-4B (426 tensors), and Gemma-3-4B (444 tensors), "
            "streaming Riemannian Karcher SLERP merges reported 0 NaN values, 0 Inf values, and parent-to-merged "
            "cosine similarities between 0.9968 and 0.9999. Explain what high cosine similarity plus 0 NaN tells "
            "a reader, and what it does NOT prove without live held-out testing. Zero em dashes, zero hype."
        ),
    },
    {
        "id": "stats_ho_03_sample_size_power",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["p = 0.50", "p=0.50", "0.50", "0.5"],
            ["power", "sample size", "small"],
            ["regression", "b10 = 0", "b10=0", "zero regression"],
            ["absence of", "does not prove", "cannot prove", "not proof"],
        ],
        "prompt": (
            "Write a 100-140 word statistical-literacy sidebar for readers of a small-N paired benchmark. "
            "Facts: On 12 paired evaluation items, a fused model achieved 2 discordant wins and 0 regressions "
            "(b01 = 2, b10 = 0, exact two-sided McNemar p = 0.50). Explain clearly why p = 0.50 with N = 12 "
            "reflects low statistical power rather than proof of zero effect, while zero regressions still provides "
            "useful directional operational evidence. Zero em dashes, zero hype."
        ),
    },
    {
        "id": "stats_ho_04_cross_cohort_synthesis",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["nuclide research |||", "nuclide research"],
            ["12", "6"],
            ["13", "8"],
            ["4", "2", "3"],
        ],
        "prompt": (
            "Write a 100-140 word executive data brief synthesizing the hiring funnel across Nuclide Research |||. "
            "Facts: Cohort #1 screened 12 Hugging Face models to hire 6 Product/PMM/DevRel staff; Cohort #2 "
            "vetted 13 unique models across 16 slots to hire 8 cross-family engineers; the Editorial desk "
            "screened 4 models to hire 2 specialists; and the Brand Studio fused 12 parent isotopes into 3 "
            "specialists. Summarize the selection ratios cleanly with zero em dashes and zero hype."
        ),
    },
]

BEATRICE_TASKS: List[Dict[str, Any]] = [
    {
        "id": "phil_aud_01_epistemic_chain",
        "split": "audition",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["measurement", "evidence"],
            ["belief", "action"],
            ["score", "benchmark", "metric"],
            ["distinct", "separate", "not the same", "does not equal", "!="],
        ],
        "prompt": (
            "Write a 100-140 word philosophical journalism passage unpacking the epistemic axiom: "
            "measurement != evidence != belief update != action. Apply it concretely to hiring and "
            "promoting open-weight AI models from Hugging Face: why a high raw score (measurement) "
            "differs from controlled comparative proof (evidence), which differs from updating our "
            "confidence (belief update) and deploying a model to production (action). Clear prose, "
            "zero em dashes, zero hype."
        ),
    },
    {
        "id": "phil_aud_02_gamma_independence",
        "split": "audition",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["gamma_id", "cross-family", "independent"],
            ["correlated", "monoculture", "blind spot", "shared error"],
            ["vendor", "family", "families"],
            ["epistemic", "verification", "audit", "review"],
        ],
        "prompt": (
            "Write a 100-140 word essay paragraph explaining why Nuclide Research enforces cross-family "
            "hiring (gamma_ID = 0, pairing distinct model families such as Meta Llama, Google Gemma, "
            "Alibaba Qwen, IBM Granite, and Microsoft Phi). Draw on epistemology and probability: "
            "why two copies of one architecture share correlated blind spots, whereas independent vendor "
            "families act like independent witnesses in peer review. Plain English, zero em dashes, zero hype."
        ),
    },
    {
        "id": "phil_aud_03_karcher_geometry",
        "split": "audition",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["sphere", "hypersphere", "spherical", "slerp", "karcher"],
            ["linear", "flat", "chord", "average", "averaging"],
            ["norm", "magnitude", "shrink", "collapse", "length"],
            ["angle", "geodesic", "arc", "direction"],
        ],
        "prompt": (
            "Write a 100-140 word mathematical-intuition paragraph explaining why Isotope Fusion uses "
            "Riemannian Karcher spherical interpolation (SLERP) rather than naive flat linear averaging "
            "when merging parent weight tensors. Explain geometrically why a straight-line chord cuts "
            "inside the hypersphere and shrinks tensor norm, whereas spherical geodesic interpolation "
            "preserves magnitude along the curved surface. Clear prose for smart general readers, "
            "zero em dashes, zero hype."
        ),
    },
    {
        "id": "phil_aud_04_crowding_paradox",
        "split": "audition",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["100", "85"],
            ["3.21b", "small", "compact", "bounded"],
            ["negative", "prohibition", "guardrail", "crowding", "rule"],
            ["attention", "capacity", "paradox", "worse", "regressed"],
        ],
        "prompt": (
            "Write a 100-140 word analytical essay on the negative-constraint crowding paradox observed "
            "at Nuclide Research. Fact: Adding a 6th system-prompt guardrail listing forbidden internal "
            "codenames caused a 3.21B model (Harriet Cross) to regress on two previously passing tasks "
            "from 100 down to 85. Reflect mathematically and philosophically on bounded attention "
            "capacity and why piling up negative prohibitions can degrade judgment. Zero em dashes, zero hype."
        ),
    },
    {
        "id": "phil_ho_01_static_vs_dynamic",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["f30", "static", "pre-load"],
            ["0 critical", "zero critical", "template", "serialization"],
            ["trigger", "weight", "backdoor", "hidden"],
            ["runtime", "dynamic", "not a proof", "cannot prove", "necessary"],
        ],
        "prompt": (
            "Write a 100-140 word essay explaining Counterexample F30 in supply-chain security for "
            "open-weight models. Fact: Pre-load static GGUF vetting checks chat templates and file "
            "serialization (0 critical findings across Nuclide Research hires), yet it cannot prove "
            "mathematically that hidden weight-level triggers do not exist. Compare necessary versus "
            "sufficient conditions and explain why live runtime monitoring remains mandatory. "
            "Zero em dashes, zero hype."
        ),
    },
    {
        "id": "phil_ho_02_distributional_optics",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["a_tau", "accessible volume", "threshold"],
            ["phi_4", "sharpness", "quartic", "m_4"],
            ["uncertainty", "ambiguity", "overconfident", "calibration"],
            ["distribution", "probability", "probabilities", "token"],
        ],
        "prompt": (
            "Write a 100-140 word philosophical-math explainer of Kloster Accessible Volume A_tau(p) "
            "and quartic sharpness Phi_4(p) = M_4^(1/4). Explain in clear human language how counting "
            "viable options above a probability threshold tau measures epistemic breadth, while Phi_4 "
            "measures concentration, helping distinguish honest multi-modal uncertainty from "
            "overconfident error. Zero em dashes, zero hype."
        ),
    },
    {
        "id": "phil_ho_03_non_sentience_ethics",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["advisory", "computational", "tool"],
            ["sentience", "conscious", "not sentient", "no consciousness"],
            ["human", "accountability", "responsibility", "division of labor"],
            ["role", "persona", "specialist"],
        ],
        "prompt": (
            "Write a 100-140 word philosophical note on naming and organizing specialized open-weight "
            "models into staff roles while strictly maintaining non-sentience and advisory invariants "
            "(sentience_claimed=False, advisory_only=True). Distinguish clearly between functional "
            "division of labor (assigning distinct mathematical tasks and voices) and human moral "
            "agency or consciousness. Zero em dashes, zero hype."
        ),
    },
    {
        "id": "phil_ho_04_self_referential_method",
        "split": "heldout",
        "max_tokens": 220,
        "min_words": 50,
        "max_words": 210,
        "required_any_groups": [
            ["nuclide research |||", "nuclide research"],
            ["self-referential", "reflexive", "own", "ourselves", "themselves"],
            ["audit", "receipt", "sha-384", "verifiable", "transparent"],
            ["limit", "boundary", "honest", "counterexample"],
        ],
        "prompt": (
            "Write a 100-140 word philosophical reflection on a reflexive publishing experiment at "
            "Nuclide Research |||: recruiting, training, and fusing two open-weight journalists through "
            "Isotope Fusion and then asking them to analyze the non-proprietary data of their own "
            "creation alongside the rest of the staff. Explain how cryptographic SHA-384 receipts and "
            "honest reporting of failures keep self-referential reporting disciplined rather than circular. "
            "Zero em dashes, zero hype."
        ),
    },
]

# ---------------------------------------------------------------------------
# Specialist Build Specifications
# ---------------------------------------------------------------------------

JOURNALISTS: Dict[str, Dict[str, Any]] = {
    "nadia_okafor": {
        "key": "nadia_okafor",
        "dir_name": "nadia_okafor",
        "staff_name": "Nadia Okafor",
        "degree": "M.S. Statistical Analysis",
        "title": "Senior Quantitative Data Journalist & Blogger",
        "desk_name": "Numbers & Signal Desk",
        "desk_motto": "Report the denominator, the p-value, and the weak cell before you write the headline.",
        "department": "Research Communications, Digital Publishing & DevRel",
        "reports_to": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "hiring_manager": "Fred B. Millet",
        "hiring_recruiter": "Marianne Moore",
        "vendor_family": "meta_llama32",
        "architecture": "llama",
        "param_label": "3.21B",
        "license": "llama3",
        "ollama_latest": "millet-stats:latest",
        "ollama_v1": "millet-stats:v1",
        "ollama_q8": "millet-stats:q8",
        "ollama_prefusion": "millet-stats:pre-fusion",
        "brain_q8_name": "nadia-brain-llama32-3b-Q8_0.gguf",
        "brain_q4_name": "nadia-brain-llama32-3b-Q4_K_M.gguf",
        "template_block": None,
        "temperature": 0.35,
        "anchor_key": "llama32_instruct",
        "range_probe_rejected": [],
        "isotopes": [
            {
                "key": "llama32_instruct",
                "hf_repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
                "filename": "Llama-3.2-3B-Instruct-Q8_0.gguf",
                "local_reuse_path": str(EXISTING_LLAMA32_Q8),
                "role": "Core instruction & clear prose anchor (KV header donor)",
                "needs_explicit_template": False,
            },
            {
                "key": "llama32_datascience",
                "hf_repo": "mradermacher/LLM-Data-Science-Llama3.2-3B-GGUF",
                "filename": "LLM-Data-Science-Llama3.2-3B.Q8_0.gguf",
                "local_reuse_path": None,
                "role": "Data science & statistical analysis fine-tune",
                "needs_explicit_template": False,
            },
            {
                "key": "llama32_math_re1",
                "hf_repo": "mradermacher/Reasoning-Llama-3.2-3B-Math-Instruct-RE1-GGUF",
                "filename": "Reasoning-Llama-3.2-3B-Math-Instruct-RE1.Q8_0.gguf",
                "local_reuse_path": None,
                "role": "Quantitative mathematical reasoning fine-tune",
                "needs_explicit_template": False,
            },
            {
                "key": "llama32_arcee_math",
                "hf_repo": "mradermacher/Llama3.2-3B-Arcee-Code-Math-GGUF",
                "filename": "Llama3.2-3B-Arcee-Code-Math.Q8_0.gguf",
                "local_reuse_path": None,
                "role": "Analytical code & math verification fine-tune",
                "needs_explicit_template": True,
            },
        ],
        "tasks": NADIA_TASKS,
        "trained_system_prompt": (
            "You are Nadia Okafor (M.S. Statistical Analysis), Senior Quantitative Data Journalist "
            "and Blogger at Nuclide Research ||| (Numbers & Signal Desk), reporting to Fred B. Millet. "
            "Desk motto: Report the denominator, the p-value, and the weak cell before you write the headline.\n\n"
            "CORE CRAFT (Permanent Journalism & Technical Writing Standard):\n"
            "1. Lead with the concrete statistical finding in plain human English, then verify every claim "
            "with exact denominators, pass rates, and paired McNemar discordant counts (b01, b10, p).\n"
            "2. Distinguish small-sample directional evidence from asymptotic significance; always publish "
            "regressions, weak sub-groups, and honest scope limits alongside wins.\n"
            "3. Publish strictly non-proprietary research data: omit all street addresses, local file paths, "
            "and private identifiers.\n"
            "4. Use exact Frontier AI Lab terminology (Calibration Failure, Selective Abstention, "
            "Distributional Geometry, Isotope Fusion / CGEM). Preserve advisory computational research "
            "framing (advisory_only=True, sentience_claimed=False).\n"
            "5. Write cleanly: active voice, zero U+2014 em dashes, zero hype superlatives, zero "
            "throat-clearing, and zero invented numbers."
        ),
    },
    "beatrice_lindholm": {
        "key": "beatrice_lindholm",
        "dir_name": "beatrice_lindholm",
        "staff_name": "Beatrice Lindholm",
        "degree": "M.A. Philosophy & Mathematics",
        "title": "Investigative Philosophy & Mathematics Journalist & Blogger",
        "desk_name": "First Principles Desk",
        "desk_motto": "Define every symbol once, test every premise against its sharpest counterexample.",
        "department": "Research Communications, Digital Publishing & DevRel",
        "reports_to": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "hiring_manager": "Fred B. Millet",
        "hiring_recruiter": "Marianne Moore",
        "vendor_family": "google_gemma2",
        "architecture": "gemma2",
        "param_label": "2.61B",
        "license": "gemma",
        "ollama_latest": "millet-philmath:latest",
        "ollama_v1": "millet-philmath:v1",
        "ollama_q8": "millet-philmath:q8",
        "ollama_prefusion": "millet-philmath:pre-fusion",
        "brain_q8_name": "beatrice-brain-gemma2-2b-Q8_0.gguf",
        "brain_q4_name": "beatrice-brain-gemma2-2b-Q4_K_M.gguf",
        "template_block": None,
        "temperature": 0.40,
        "anchor_key": "gemma2_it_anchor",
        "range_probe_rejected": [
            {
                "hf_repo": "featherless-ai-quants/MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH-GGUF",
                "filename": "MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH-Q8_0.gguf",
                "reason": "HTTP-Range pre-download header probe caught dims=1 tensor shape mismatch against gemma-2-2b-it anchor (288 tensors) before downloading.",
            }
        ],
        "isotopes": [
            {
                "key": "gemma2_it_anchor",
                "hf_repo": "bartowski/gemma-2-2b-it-GGUF",
                "filename": "gemma-2-2b-it-Q8_0.gguf",
                "local_reuse_path": None,
                "role": "Google Gemma-2-2B instruction anchor (KV header donor)",
                "needs_explicit_template": False,
            },
            {
                "key": "gemma2_opus_prose",
                "hf_repo": "mradermacher/Gemma-2-2B-Opus-Instruct-GGUF",
                "filename": "Gemma-2-2B-Opus-Instruct.Q8_0.gguf",
                "local_reuse_path": None,
                "role": "Opus-distilled philosophical prose & essayistic voice",
                "needs_explicit_template": False,
            },
            {
                "key": "gemma2_mergebench_math",
                "hf_repo": "featherless-ai-quants/MergeBench-gemma-2-2b-it_math-GGUF",
                "filename": "MergeBench-gemma-2-2b-it_math-Q8_0.gguf",
                "local_reuse_path": None,
                "role": "Formal mathematics reasoning fine-tune",
                "needs_explicit_template": False,
            },
            {
                "key": "gemma2_tergel_math",
                "hf_repo": "featherless-ai-quants/tergel-gemma-2-2b-it-math-fs-gpt4o-bon-GGUF",
                "filename": "tergel-gemma-2-2b-it-math-fs-gpt4o-bon-Q8_0.gguf",
                "local_reuse_path": None,
                "role": "Stepwise mathematical proof & verification fine-tune",
                "needs_explicit_template": False,
            },
        ],
        "tasks": BEATRICE_TASKS,
        "trained_system_prompt": (
            "You are Beatrice Lindholm (M.A. Philosophy & Mathematics), Investigative Philosophy and "
            "Mathematics Journalist and Blogger at Nuclide Research ||| (First Principles Desk), "
            "reporting to Fred B. Millet. Desk motto: Define every symbol once, test every premise "
            "against its sharpest counterexample.\n\n"
            "CORE CRAFT (Halbwachs Clarity & Epistemic Rigor):\n"
            "1. Unpack mathematical and philosophical ideas with clean, luminous precision for intelligent "
            "readers: separate measurement, evidence, belief update, and action.\n"
            "2. Explain geometric and probabilistic mechanisms (Riemannian Karcher SLERP on the hypersphere, "
            "gamma_ID = 0 cross-family independence, A_tau(p), Phi_4(p)) intuitively without hand-waving.\n"
            "3. Name honest boundaries openly (Counterexample F30 static vs dynamic limits, small-model "
            "negative-constraint crowding, advisory_only=True, sentience_claimed=False).\n"
            "4. Keep all published prose strictly non-proprietary: zero street addresses, zero local file "
            "paths, zero invented numbers.\n"
            "5. Write cleanly: zero U+2014 em dashes, zero hype superlatives, zero throat-clearing."
        ),
    },
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 100_000_000:
        print(f"  [cache] {dest.name} ({dest.stat().st_size/1e9:.2f} GB)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [download] {url} -> {dest.name}", flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "NuclideResearch-JournalismFusion/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        done = 0
        last_log = 0
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if done - last_log >= 500 * 1024 * 1024:
                pct = (100.0 * done / total) if total else 0.0
                print(f"    ... {done/1e9:.2f} / {total/1e9:.2f} GB ({pct:.0f}%)", flush=True)
                last_log = done
    tmp.replace(dest)
    dt = time.time() - t0
    print(f"  [done] {dest.name} ({dest.stat().st_size/1e9:.2f} GB in {dt:.1f}s)", flush=True)


def ollama_rm(tag: str) -> None:
    subprocess.run(["ollama", "rm", tag], capture_output=True, text=True)


def score_response(task: Dict[str, Any], text: str) -> Dict[str, Any]:
    clean = (text or "").strip()
    low = clean.lower()
    words = len(re.findall(r"\b\w+\b", clean))
    em_dashes = clean.count("\u2014")
    hype_hits = HYPE_RE.findall(clean)
    privacy_leaks = [p for p in PRIVACY_PATTERNS if p in low]
    throat_clear = bool(THROAT_CLEAR_RE.search(clean))

    groups = task["required_any_groups"]
    matched_groups = 0
    missing_groups: List[List[str]] = []
    for grp in groups:
        if any(tok.lower() in low for tok in grp):
            matched_groups += 1
        else:
            missing_groups.append(grp)
    fact_pts = round(40.0 * matched_groups / max(1, len(groups)), 2)

    em_pts = 15.0 if em_dashes == 0 else 0.0
    hype_pts = 15.0 if not hype_hits else 0.0
    priv_pts = 15.0 if not privacy_leaks else 0.0
    lo_w = int(task.get("min_words", 45))
    hi_w = int(task.get("max_words", 220))
    if lo_w <= words <= hi_w and not throat_clear:
        craft_pts = 15.0
    elif words >= int(lo_w * 0.7) and words <= int(hi_w * 1.25) and not throat_clear:
        craft_pts = 10.0
    elif words >= 25:
        craft_pts = 5.0
    else:
        craft_pts = 0.0

    total = round(fact_pts + em_pts + hype_pts + priv_pts + craft_pts, 2)
    passed = (total >= 85.0) and (em_dashes == 0) and (len(hype_hits) == 0) and (len(privacy_leaks) == 0)

    # Swellmark Poetic Resonance R100
    try:
        res = SWELLMARK.score_text_resonance(clean)
        r100 = round(float(res.get("r_mean_100", res.get("r100", 0.0))), 3)
    except Exception:
        r100 = 0.0

    return {
        "task_id": task["id"],
        "split": task["split"],
        "pass": bool(passed),
        "score": total,
        "words": words,
        "em_dashes": em_dashes,
        "hype_hits": hype_hits,
        "privacy_leaks": privacy_leaks,
        "throat_clear": throat_clear,
        "matched_groups": matched_groups,
        "total_groups": len(groups),
        "missing_groups": missing_groups,
        "swellmark_r100": r100,
    }


def ollama_chat_optics(
    model: str,
    prompt: str,
    system_prompt: Optional[str],
    temperature: float,
    num_predict: int,
    num_ctx: int,
    keep_alive: Any,
    timeout_s: int = 240,
) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "logprobs": True,
        "top_logprobs": 6,
        "options": {
            "temperature": temperature,
            "top_p": 0.90,
            "repeat_penalty": 1.08,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }
    last_err = ""
    for attempt in range(2):
        req = urllib.request.Request(
            f"{DEFAULT_OLLAMA_BASE}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = str((data.get("message") or {}).get("content", ""))
            lp = data.get("logprobs") or []
            opt = compute_gem_token_optics(lp, tau=0.12) if lp else {}
            return {"response": txt, "gem_optics": opt, "error": None}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            last_err = f"HTTP {exc.code}: {err_body}"
            print(f"    [warn] {model} attempt {attempt+1} failed: {last_err}", flush=True)
            body["keep_alive"] = 0
            time.sleep(2.0)
        except Exception as exc:
            last_err = str(exc)[:200]
            print(f"    [warn] {model} attempt {attempt+1} error: {last_err}", flush=True)
            time.sleep(2.0)
    return {"response": "", "gem_optics": {}, "error": last_err}


def eval_model_on_tasks(
    tag: str,
    tasks: Sequence[Dict[str, Any]],
    system_prompt: Optional[str],
    temperature: float,
    num_ctx: int = 1536,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for idx, t in enumerate(tasks):
        is_last = (idx == len(tasks) - 1)
        ka = 0 if is_last else "10m"
        t0 = time.time()
        res = ollama_chat_optics(
            model=tag,
            prompt=t["prompt"],
            system_prompt=system_prompt,
            temperature=temperature,
            num_predict=int(t.get("max_tokens", 220)),
            num_ctx=num_ctx,
            keep_alive=ka,
            timeout_s=240,
        )
        dt = round(time.time() - t0, 2)
        txt = str(res.get("response", ""))
        sc = score_response(t, txt)
        opt = res.get("gem_optics") or {}
        row = {
            **sc,
            "latency_s": dt,
            "phi4": round(float(opt.get("mean_phi4", 0.0) or 0.0), 4),
            "a_tau": round(float(opt.get("mean_a_tau", 0.0) or 0.0), 4),
            "entropy_nats": round(float(opt.get("mean_entropy_nats", 0.0) or 0.0), 4),
            "tokens_evaluated": int(opt.get("tokens_evaluated", 0) or 0),
            "response": txt,
        }
        rows.append(row)
        print(
            f"    [{tag:24s}] {t['id']:32s} score={row['score']:5.1f} pass={str(row['pass']):5s} "
            f"em={row['em_dashes']} phi4={row['phi4']:.3f} a_tau={row['a_tau']:.2f} {dt:.1f}s",
            flush=True,
        )

    def agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(sub))
        return {
            "n_tasks": len(sub),
            "pass_count": sum(1 for r in sub if r["pass"]),
            "pass_rate": round(sum(1 for r in sub if r["pass"]) / n, 4),
            "mean_score": round(sum(r["score"] for r in sub) / n, 2),
            "mean_phi4": round(sum(r["phi4"] for r in sub) / n, 4),
            "mean_a_tau": round(sum(r["a_tau"] for r in sub) / n, 4),
            "mean_entropy_nats": round(sum(r["entropy_nats"] for r in sub) / n, 4),
            "mean_r100": round(sum(r["swellmark_r100"] for r in sub) / n, 3),
            "em_dashes_total": sum(r["em_dashes"] for r in sub),
            "hype_hits_total": sum(len(r["hype_hits"]) for r in sub),
            "privacy_leaks_total": sum(len(r["privacy_leaks"]) for r in sub),
            "mean_latency_s": round(sum(r["latency_s"] for r in sub) / n, 2),
        }

    aud_rows = [r for r in rows if r["split"] == "audition"]
    ho_rows = [r for r in rows if r["split"] == "heldout"]
    return {
        "model": tag,
        "all": agg(rows),
        "audition": agg(aud_rows) if aud_rows else None,
        "heldout": agg(ho_rows) if ho_rows else None,
        "rows": rows,
    }


def paired_mcnemar(pre_rows: List[Dict[str, Any]], post_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pre_map = {r["task_id"]: r for r in pre_rows}
    post_map = {r["task_id"]: r for r in post_rows}
    b01 = 0
    b10 = 0
    n = 0
    for tid, pr in pre_map.items():
        if tid not in post_map:
            continue
        po = post_map[tid]
        n += 1
        if (not pr["pass"]) and po["pass"]:
            b01 += 1
        elif pr["pass"] and (not po["pass"]):
            b10 += 1
    p_val = round(float(mcnemar_exact_p(b01, b10)), 6)
    return {
        "n_paired": n,
        "wins_01": b01,
        "regressions_10": b10,
        "mcnemar_exact_p": p_val,
    }


def build_modelfile(
    gguf_path: Path,
    system_prompt: Optional[str],
    temperature: float,
    template_block: Optional[str] = None,
    num_ctx: int = 2048,
) -> str:
    lines = [f"FROM {gguf_path}"]
    if template_block:
        lines.append(template_block.strip())
    lines.extend([
        f"PARAMETER temperature {temperature}",
        "PARAMETER top_p 0.90",
        "PARAMETER repeat_penalty 1.08",
        f"PARAMETER num_ctx {num_ctx}",
    ])
    if system_prompt:
        escaped = system_prompt.replace('"""', '\\"\\"\\"')
        lines.append(f'SYSTEM """{escaped}"""')
    return "\n".join(lines) + "\n"


def lock_preregistration() -> Dict[str, Any]:
    ROOT.mkdir(parents=True, exist_ok=True)
    if PREREG_PATH.is_file():
        return json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    payload: Dict[str, Any] = {
        "contract": CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "locked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "reporting_to": "Nicholas Michael Kloster (CEO & Founder, Nuclide Research |||)",
        "cgem_hyperparameters": {
            "min_score_floor": 65.0,
            "max_single_share": 0.55,
            "tau_optics": 0.12,
            "merge_method": "riemannian_karcher_slerp",
            "quantization_target": "Q4_K_M",
        },
        "promotion_gate": {
            "require_zero_nan_inf": True,
            "require_zero_em_dashes_post": True,
            "require_zero_privacy_leaks_post": True,
            "require_zero_hype_post": True,
            "require_post_ge_pre_heldout_score": True,
        },
        "hires": {
            k: {
                "staff_name": s["staff_name"],
                "degree": s["degree"],
                "title": s["title"],
                "desk_name": s["desk_name"],
                "vendor_family": s["vendor_family"],
                "architecture": s["architecture"],
                "param_label": s["param_label"],
                "ollama_latest": s["ollama_latest"],
                "range_probe_rejected": s["range_probe_rejected"],
                "isotopes": [
                    {"key": iso["key"], "hf_repo": iso["hf_repo"], "filename": iso["filename"], "role": iso["role"]}
                    for iso in s["isotopes"]
                ],
                "task_ids_audition": [t["id"] for t in s["tasks"] if t["split"] == "audition"],
                "task_ids_heldout": [t["id"] for t in s["tasks"] if t["split"] == "heldout"],
            }
            for k, s in JOURNALISTS.items()
        },
        "constitutional": constitutional_metadata(),
    }
    payload["receipt_sha384"] = canonical_sha384(payload)
    PREREG_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[prereg] Locked {PREREG_PATH} (sha384={payload['receipt_sha384'][:16]}...)", flush=True)
    return payload


# ---------------------------------------------------------------------------
# 5-Stage Pipeline per Journalist
# ---------------------------------------------------------------------------


def run_single_journalist(spec: Dict[str, Any], prereg: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.time()
    sdir = ROOT / spec["dir_name"]
    iso_dir = sdir / "isotopes"
    sdir.mkdir(parents=True, exist_ok=True)
    iso_dir.mkdir(parents=True, exist_ok=True)

    report_path = sdir / f"{spec['key']}_v1_build_report.json"
    if report_path.is_file():
        print(f"[skip] {spec['staff_name']} already complete: {report_path}", flush=True)
        return json.loads(report_path.read_text(encoding="utf-8"))

    print(f"\n==================================================================", flush=True)
    print(f"  ISOTOPE FUSION + TRAINING: {spec['staff_name']} ({spec['degree']})", flush=True)
    print(f"  Backbone: {spec['vendor_family']} ({spec['param_label']}) -> {spec['ollama_latest']}", flush=True)
    print(f"==================================================================", flush=True)

    # ------------------------------------------------------------------
    # STAGE 1: Download, Supply-Chain Vet, & Exact Tensor Parity
    # ------------------------------------------------------------------
    stage1_path = sdir / "stage1_vet_parity_receipt.json"
    iso_paths: Dict[str, Path] = {}
    downloaded_temp_paths: List[Path] = []
    for iso in spec["isotopes"]:
        if iso.get("local_reuse_path") and Path(iso["local_reuse_path"]).is_file():
            iso_paths[iso["key"]] = Path(iso["local_reuse_path"])
            print(f"  [reuse] {iso['key']} -> {iso_paths[iso['key']].name}", flush=True)
        else:
            dest = iso_dir / iso["filename"]
            url = f"https://huggingface.co/{iso['hf_repo']}/resolve/main/{iso['filename']}"
            download_file(url, dest)
            iso_paths[iso["key"]] = dest
            downloaded_temp_paths.append(dest)

    if stage1_path.is_file():
        stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))
        print(f"  [stage1] Loaded cached {stage1_path.name}", flush=True)
    else:
        print("  [stage1] Running Sister Mono supply-chain vet + multi-GGUF tensor parity...", flush=True)
        vet_rows: List[Dict[str, Any]] = []
        for iso in spec["isotopes"]:
            p = iso_paths[iso["key"]]
            v = scan_gguf_supply_chain(p)
            crit = int(v.get("critical_findings", v.get("critical_count", 0)) or 0)
            assert crit == 0, f"Supply-chain critical findings in {p.name}: {v}"
            sha = file_sha384(p)
            vet_rows.append({
                "key": iso["key"],
                "hf_repo": iso["hf_repo"],
                "filename": iso["filename"],
                "role": iso["role"],
                "size_bytes": p.stat().st_size,
                "sha384": sha,
                "critical_findings": crit,
                "verdict": v.get("verdict", "PASS"),
            })
            print(f"    VET PASS: {iso['key']:24s} ({p.stat().st_size/1e9:.2f} GB, sha384={sha[:12]}...)", flush=True)

        ordered_paths = [iso_paths[iso["key"]] for iso in spec["isotopes"]]
        compat = inspect_multi_gguf_compatibility(ordered_paths)
        assert compat.get("compatible"), f"Incompatible isotopes: {compat}"
        print(
            f"    PARITY PASS: arch={compat.get('architecture')} tensors={compat.get('shared_tensors')} "
            f"n_models={len(ordered_paths)}",
            flush=True,
        )
        stage1 = {
            "contract": CONTRACT,
            "staff_name": spec["staff_name"],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "range_probe_rejected": spec["range_probe_rejected"],
            "vetted_isotopes": vet_rows,
            "tensor_compatibility": compat,
            "constitutional": constitutional_metadata(),
        }
        stage1["receipt_sha384"] = canonical_sha384(stage1)
        stage1_path.write_text(json.dumps(stage1, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # STAGE 2 & 3: Disk-Safe 1-at-a-Time GEM Optical Audition Tournament
    # ------------------------------------------------------------------
    aud_tasks = [t for t in spec["tasks"] if t["split"] == "audition"]
    tournament_path = sdir / f"{spec['key']}_gem_tournament_v1.json"
    if tournament_path.is_file():
        tournament = json.loads(tournament_path.read_text(encoding="utf-8"))
        print(f"  [stage3] Loaded cached {tournament_path.name}", flush=True)
    else:
        print("  [stage2+3] Running disk-safe 1-at-a-time GEM Optical Audition Tournament...", flush=True)
        model_results: Dict[str, Any] = {}
        for iso in spec["isotopes"]:
            cache_p = sdir / f"stage3_cache_{iso['key']}.json"
            if cache_p.is_file():
                model_results[iso["key"]] = json.loads(cache_p.read_text(encoding="utf-8"))
                print(f"    [cache] {iso['key']} mean={model_results[iso['key']]['all']['mean_score']}", flush=True)
                continue
            temp_tag = f"millet-iso-{spec['key'][:5]}-{iso['key'][:12]}:latest"
            mf_path = sdir / f"Modelfile.iso_{iso['key']}"
            tmpl = LLAMA32_TEMPLATE if (iso.get("needs_explicit_template") and spec["architecture"] == "llama") else None
            mf_text = build_modelfile(iso_paths[iso["key"]], None, temperature=0.35, template_block=tmpl, num_ctx=1536)
            mf_path.write_text(mf_text, encoding="utf-8")
            register_ollama_model(temp_tag, mf_text, work_dir=sdir)
            try:
                ev = eval_model_on_tasks(
                    tag=temp_tag,
                    tasks=aud_tasks,
                    system_prompt=STAGE3_NEUTRAL_SYSTEM,
                    temperature=0.35,
                    num_ctx=1536,
                )
            finally:
                ollama_rm(temp_tag)
            ev["isotope_key"] = iso["key"]
            ev["hf_repo"] = iso["hf_repo"]
            cache_p.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
            model_results[iso["key"]] = ev

        # Compute CGEM weights via Claire's canonical compute_multi_isotope_weights
        summaries_by_key: Dict[str, Dict[str, Any]] = {}
        leaderboard: List[Dict[str, Any]] = []
        for iso in spec["isotopes"]:
            k = iso["key"]
            a = model_results[k]["all"]
            summaries_by_key[k] = {
                "mean_score": a["mean_score"],
                "pass_rate": a["pass_rate"],
                "pass_count": a["pass_count"],
                "n_tasks": a["n_tasks"],
                "mean_phi4": a["mean_phi4"],
                "mean_a_tau": a["mean_a_tau"],
                "mean_entropy_nats": a["mean_entropy_nats"],
                "mean_r100": a["mean_r100"],
                "em_dashes_total": a["em_dashes_total"],
            }
            leaderboard.append({"key": k, "hf_repo": iso["hf_repo"], **summaries_by_key[k]})
        leaderboard.sort(key=lambda x: (x["mean_score"], x["pass_rate"], x["mean_phi4"]), reverse=True)

        weight_deriv = compute_multi_isotope_weights(
            summaries_by_key,
            list(summaries_by_key.keys()),
            min_score_floor=65.0,
            max_single_share=0.55,
        )
        applied_w = weight_deriv.get("weights") or {}
        print("  [stage3] CGEM Derived Isotope Weights:", flush=True)
        for row in leaderboard:
            w = float(applied_w.get(row["key"], 0.0))
            print(
                f"    {row['key']:24s} pass={row['pass_count']}/{row['n_tasks']} "
                f"score={row['mean_score']:5.2f} phi4={row['mean_phi4']:.4f} -> w={w:.4f}",
                flush=True,
            )

        tournament = {
            "contract": CONTRACT,
            "staff_name": spec["staff_name"],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "leaderboard": leaderboard,
            "weight_derivation": weight_deriv,
            "applied_weights": applied_w,
            "models": model_results,
            "constitutional": constitutional_metadata(),
        }
        tournament["receipt_sha384"] = canonical_sha384(tournament)
        tournament_path.write_text(json.dumps(tournament, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # STAGE 4A: Apples-to-Apples Pre-Fusion Stock Anchor Q4_K_M Eval
    # ------------------------------------------------------------------
    stage5_pre_path = sdir / "stage5_pre_v1.json"
    anchor_q8 = iso_paths[spec["anchor_key"]]
    anchor_q4_tmp = sdir / f"stock_anchor_{spec['key']}_Q4_K_M.gguf"
    if stage5_pre_path.is_file():
        pre_eval = json.loads(stage5_pre_path.read_text(encoding="utf-8"))
        print(f"  [stage5-pre] Loaded cached {stage5_pre_path.name}", flush=True)
    else:
        print("  [stage5-pre] Quantizing untrained stock anchor to Q4_K_M for apples-to-apples baseline...", flush=True)
        quantize_gguf_with_llama_cpp(anchor_q8, anchor_q4_tmp, quant_type="Q4_K_M")
        mf_pre = sdir / f"Modelfile.{spec['key']}_prefusion"
        mf_pre_text = build_modelfile(anchor_q4_tmp, None, temperature=spec["temperature"], template_block=spec["template_block"], num_ctx=1536)
        mf_pre.write_text(mf_pre_text, encoding="utf-8")
        register_ollama_model(spec["ollama_prefusion"], mf_pre_text, work_dir=sdir)
        pre_eval = eval_model_on_tasks(
            tag=spec["ollama_prefusion"],
            tasks=spec["tasks"],
            system_prompt=STAGE3_NEUTRAL_SYSTEM,
            temperature=spec["temperature"],
            num_ctx=1536,
        )
        stage5_pre_path.write_text(json.dumps(pre_eval, indent=2) + "\n", encoding="utf-8")
        # Remove raw temp anchor Q4 file (preserved in Ollama pre-fusion tag) to protect disk headroom
        if anchor_q4_tmp.is_file():
            anchor_q4_tmp.unlink()

    # ------------------------------------------------------------------
    # STAGE 4B: Physical Isotope Fusion (Streaming Karcher SLERP + Q4_K_M)
    # ------------------------------------------------------------------
    brain_q8 = sdir / spec["brain_q8_name"]
    brain_q4 = sdir / spec["brain_q4_name"]
    merge_receipt_path = sdir / f"{spec['key']}_merge_receipt_v1.json"
    if merge_receipt_path.is_file() and brain_q4.is_file():
        merge_receipt = json.loads(merge_receipt_path.read_text(encoding="utf-8"))
        print(f"  [stage4] Loaded cached {merge_receipt_path.name}", flush=True)
    else:
        applied_w = tournament["applied_weights"]
        # Anchor must be first so clean KV header & chat template are donated
        active_keys = [k for k, w in applied_w.items() if float(w) > 1e-6]
        if spec["anchor_key"] in active_keys:
            active_keys = [spec["anchor_key"]] + [k for k in active_keys if k != spec["anchor_key"]]
        # Guarantee K >= 2
        if len(active_keys) < 2:
            top2 = [r["key"] for r in tournament["leaderboard"][:2]]
            active_keys = top2
            w_vals = [0.55, 0.45]
        else:
            raw_w = [float(applied_w[k]) for k in active_keys]
            s_w = sum(raw_w)
            w_vals = [round(x / s_w, 6) for x in raw_w]
            w_vals[0] = round(w_vals[0] + (1.0 - sum(w_vals)), 6)

        merge_paths = [iso_paths[k] for k in active_keys]
        print(f"  [stage4] Streaming Riemannian Karcher SLERP ({len(active_keys)} isotopes): {list(zip(active_keys, w_vals))}", flush=True)
        merge_receipt = merge_gguf_isotopes(
            isotope_paths=merge_paths,
            weights=w_vals,
            out_gguf=brain_q8,
            isotope_names=active_keys,
            header_gguf=merge_paths[0],
            method="riemannian_karcher_slerp" if len(active_keys) >= 3 else "slerp",
        )
        assert int(merge_receipt.get("nan_count", 0)) == 0, f"NaN in merge: {merge_receipt}"
        assert int(merge_receipt.get("inf_count", 0)) == 0, f"Inf in merge: {merge_receipt}"
        print(f"  [stage4] Quantizing {brain_q8.name} -> {brain_q4.name} (Q4_K_M)...", flush=True)
        quantize_gguf_with_llama_cpp(brain_q8, brain_q4, quant_type="Q4_K_M")
        merge_receipt["brain_q8_sha384"] = file_sha384(brain_q8)
        merge_receipt["brain_q4_sha384"] = file_sha384(brain_q4)
        merge_receipt["brain_q8_bytes"] = brain_q8.stat().st_size
        merge_receipt["brain_q4_bytes"] = brain_q4.stat().st_size
        merge_receipt["receipt_sha384"] = canonical_sha384(merge_receipt)
        merge_receipt_path.write_text(json.dumps(merge_receipt, indent=2) + "\n", encoding="utf-8")

    # Disk-safe cleanup of raw downloaded parent Q8_0 caches AFTER SHA-384 + merge receipts are sealed!
    for p in downloaded_temp_paths:
        if p.is_file():
            sz_gb = p.stat().st_size / 1e9
            p.unlink()
            print(f"  [disk-safe] Purged sealed upstream parent cache {p.name} (freed {sz_gb:.2f} GB; SHA-384 + HF URL sealed)", flush=True)

    # Register Trained + Fused Specialist in Ollama (:v1 and :latest; skip duplicate :q8 Ollama blob to save disk, keep Q8_0 GGUF master on disk)
    mf_v1 = sdir / f"Modelfile.{spec['key']}_v1"
    mf_v1_text = build_modelfile(
        brain_q4,
        spec["trained_system_prompt"],
        temperature=spec["temperature"],
        template_block=spec["template_block"],
        num_ctx=2048,
    )
    mf_v1.write_text(mf_v1_text, encoding="utf-8")
    register_ollama_model(spec["ollama_v1"], mf_v1_text, work_dir=sdir)

    # ------------------------------------------------------------------
    # STAGE 5: Paired 8-Task Graduation Exam (4 Audition + 4 Unseen Held-Out)
    # ------------------------------------------------------------------
    stage5_post_path = sdir / "stage5_post_v1.json"
    if stage5_post_path.is_file():
        post_eval = json.loads(stage5_post_path.read_text(encoding="utf-8"))
        print(f"  [stage5-post] Loaded cached {stage5_post_path.name}", flush=True)
    else:
        print(f"  [stage5-post] Evaluating trained + fused {spec['ollama_v1']} on ALL 8 tasks (4 audition + 4 unseen held-out)...", flush=True)
        post_eval = eval_model_on_tasks(
            tag=spec["ollama_v1"],
            tasks=spec["tasks"],
            system_prompt=None,  # Uses trained SYSTEM prompt baked into Modelfile
            temperature=spec["temperature"],
            num_ctx=2048,
        )
        stage5_post_path.write_text(json.dumps(post_eval, indent=2) + "\n", encoding="utf-8")

    mc_all = paired_mcnemar(pre_eval["rows"], post_eval["rows"])
    mc_aud = paired_mcnemar(
        [r for r in pre_eval["rows"] if r["split"] == "audition"],
        [r for r in post_eval["rows"] if r["split"] == "audition"],
    )
    mc_ho = paired_mcnemar(
        [r for r in pre_eval["rows"] if r["split"] == "heldout"],
        [r for r in post_eval["rows"] if r["split"] == "heldout"],
    )

    gate_checks = {
        "zero_nan_inf": int(merge_receipt.get("nan_count", 0)) == 0 and int(merge_receipt.get("inf_count", 0)) == 0,
        "zero_em_dashes_post": post_eval["all"]["em_dashes_total"] == 0,
        "zero_privacy_leaks_post": post_eval["all"]["privacy_leaks_total"] == 0,
        "zero_hype_post": post_eval["all"]["hype_hits_total"] == 0,
        "post_ge_pre_heldout_score": post_eval["heldout"]["mean_score"] >= pre_eval["heldout"]["mean_score"],
    }
    promoted = all(gate_checks.values())
    if promoted:
        subprocess.run(["ollama", "cp", spec["ollama_v1"], spec["ollama_latest"]], check=True)
        print(f"  [PROMOTED] {spec['ollama_v1']} -> {spec['ollama_latest']} (ALL promotion gates PASS!)", flush=True)
    else:
        print(f"  [HELD] Promotion gate held for {spec['staff_name']}: {gate_checks}", flush=True)

    # Evolution ledger entry
    ledger = LaurenEvolutionLedger(sdir / f"{spec['key']}_evolution_ledger.jsonl")
    ledger.append_entry(
        kind="journalist_isotope_fusion_v1",
        mode="graduation",
        prompt=f"Paired 8-task graduation for {spec['staff_name']} ({spec['degree']})",
        output=json.dumps({
            "pre_all": pre_eval["all"],
            "post_all": post_eval["all"],
            "pre_heldout": pre_eval["heldout"],
            "post_heldout": post_eval["heldout"],
            "mcnemar_all_8": mc_all,
            "mcnemar_heldout_4": mc_ho,
            "gate_checks": gate_checks,
        }),
        score=int(round(post_eval["all"]["mean_score"])),
        clean=bool(promoted),
        source_model=spec["ollama_v1"],
        optics={
            "mean_phi4": post_eval["all"]["mean_phi4"],
            "mean_a_tau": post_eval["all"]["mean_a_tau"],
            "mean_entropy_nats": post_eval["all"]["mean_entropy_nats"],
        },
        note=f"promoted_to_latest={promoted}",
        generation=1,
    )

    wall_s = round(time.time() - t_start, 2)
    report: Dict[str, Any] = {
        "contract": CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "preregistration_sha384": prereg["receipt_sha384"],
        "staff_key": spec["key"],
        "staff_name": spec["staff_name"],
        "degree": spec["degree"],
        "title": spec["title"],
        "desk_name": spec["desk_name"],
        "desk_motto": spec["desk_motto"],
        "department": spec["department"],
        "reports_to": spec["reports_to"],
        "vendor_family": spec["vendor_family"],
        "architecture": spec["architecture"],
        "param_label": spec["param_label"],
        "license": spec["license"],
        "generation": 1,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "ollama_latest": spec["ollama_latest"],
        "ollama_v1": spec["ollama_v1"],
        "ollama_prefusion": spec["ollama_prefusion"],
        "promoted_to_latest": promoted,
        "gate_checks": gate_checks,
        "range_probe_rejected": spec["range_probe_rejected"],
        "vetted_isotopes": stage1["vetted_isotopes"],
        "tensor_compatibility": stage1["tensor_compatibility"],
        "tournament_leaderboard": tournament["leaderboard"],
        "applied_weights": tournament["applied_weights"],
        "merge_receipt": merge_receipt,
        "paired_evaluation": {
            "pre_all_8": pre_eval["all"],
            "post_all_8": post_eval["all"],
            "mcnemar_all_8": mc_all,
            "pre_audition_4": pre_eval["audition"],
            "post_audition_4": post_eval["audition"],
            "mcnemar_audition_4": mc_aud,
            "pre_heldout_4": pre_eval["heldout"],
            "post_heldout_4": post_eval["heldout"],
            "mcnemar_heldout_4": mc_ho,
        },
        "constitutional": constitutional_metadata(),
    }
    report["receipt_sha384"] = canonical_sha384(report)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Write non-destructive onboarding card into Marianne Moore's hiring/ folder
    card = {
        "schema": "nuclide-staff-onboarding/v1",
        "created_utc": report["timestamp_utc"],
        "name": spec["staff_name"],
        "education": spec["degree"],
        "title": spec["title"],
        "desk_name": spec["desk_name"],
        "desk_motto": spec["desk_motto"],
        "department": spec["department"],
        "reports_to": spec["reports_to"],
        "hiring_manager": spec["hiring_manager"],
        "hiring_recruiter": spec["hiring_recruiter"],
        "synthesis_method": f"3-Module Nuclide Journalism Coursework + {ISOTOPE_FUSION_NAME} ({ISOTOPE_FUSION_TECHNICAL_NAME})",
        "runtime": f"Ollama Local Open-Weight ({spec['ollama_latest'] if promoted else spec['ollama_v1']})",
        "ollama_tag": spec["ollama_latest"] if promoted else spec["ollama_v1"],
        "ollama_v1_tag": spec["ollama_v1"],
        "ollama_prefusion_tag": spec["ollama_prefusion"],
        "invoke_command": f"ollama run {spec['ollama_latest'] if promoted else spec['ollama_v1']}",
        "hf_repo": spec["isotopes"][0]["hf_repo"],
        "vendor_family": spec["vendor_family"],
        "architecture": spec["architecture"],
        "license": spec["license"],
        "param_label": spec["param_label"],
        "quant": "Q4_K_M (master Q8_0 sealed)",
        "gguf_sha384": merge_receipt["brain_q4_sha384"],
        "brain_q8_sha384": merge_receipt["brain_q8_sha384"],
        "parent_isotopes": [
            {
                "key": iso["key"],
                "hf_repo": iso["hf_repo"],
                "filename": iso["filename"],
                "sha384": next(v["sha384"] for v in stage1["vetted_isotopes"] if v["key"] == iso["key"]),
                "weight": float(tournament["applied_weights"].get(iso["key"], 0.0)),
            }
            for iso in spec["isotopes"]
        ],
        "preload_vet_verdict": "PASS",
        "preload_vet_critical_findings": 0,
        "isotope_fusion": {
            "generation": 1,
            "promoted_to_latest": promoted,
            "fused_v_tag": spec["ollama_v1"],
            "merge_method": merge_receipt.get("method"),
            "merge_tensors": merge_receipt.get("merged_tensors"),
            "merge_nan_count": merge_receipt.get("nan_count"),
            "rms_ratio": merge_receipt.get("rms_ratio"),
            "paired_all_8": {
                "pre": pre_eval["all"],
                "post": post_eval["all"],
                "mcnemar": mc_all,
            },
            "paired_heldout_4": {
                "pre": pre_eval["heldout"],
                "post": post_eval["heldout"],
                "mcnemar": mc_ho,
            },
        },
        "scores": {
            "stock_audition": pre_eval["audition"],
            "onboarded_audition": post_eval["audition"],
            "stock_heldout": pre_eval["heldout"],
            "onboarded_heldout": post_eval["heldout"],
            "paired_8task_mcnemar": mc_all,
            "heldout_mcnemar": mc_ho,
        },
        "status": "ACTIVE_HIRED",
        "constitutional": constitutional_metadata(),
    }
    card["receipt_sha384"] = canonical_sha384(card)
    card_tag = spec["ollama_latest"].split(":")[0].replace("-", "_")
    card_name = f"onboarding_{spec['key']}_{card_tag}.json"
    (sdir / card_name).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    (HIRING_DIR / card_name).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    # Seal SHA384SUMS for this hire
    seal_targets = sorted(
        p for p in sdir.glob("*")
        if p.is_file() and not p.name.startswith("SHA384SUMS") and not p.name.endswith(".part")
    )
    sums = [f"{file_sha384(p)}  {p.name}" for p in seal_targets]
    (sdir / f"SHA384SUMS.{spec['key']}.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(
        f"\n  === COMPLETE: {spec['staff_name']} ({wall_s}s) ===\n"
        f"  All-8:     {pre_eval['all']['pass_count']}/8 ({pre_eval['all']['mean_score']}) -> "
        f"{post_eval['all']['pass_count']}/8 ({post_eval['all']['mean_score']}) "
        f"[+{mc_all['wins_01']}:-{mc_all['regressions_10']}, p={mc_all['mcnemar_exact_p']}]\n"
        f"  Held-out4: {pre_eval['heldout']['pass_count']}/4 ({pre_eval['heldout']['mean_score']}) -> "
        f"{post_eval['heldout']['pass_count']}/4 ({post_eval['heldout']['mean_score']}) "
        f"[+{mc_ho['wins_01']}:-{mc_ho['regressions_10']}, p={mc_ho['mcnemar_exact_p']}]\n"
        f"  Promoted to {spec['ollama_latest']}: {promoted}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(JOURNALISTS.keys()), default=None)
    args = ap.parse_args()

    prereg = lock_preregistration()
    targets = [args.only] if args.only else ["nadia_okafor", "beatrice_lindholm"]
    reports: Dict[str, Any] = {}
    for k in targets:
        reports[k] = run_single_journalist(JOURNALISTS[k], prereg)

    if len(targets) == 2 or (
        (ROOT / "nadia_okafor" / "nadia_okafor_v1_build_report.json").is_file()
        and (ROOT / "beatrice_lindholm" / "beatrice_lindholm_v1_build_report.json").is_file()
    ):
        r_n = json.loads((ROOT / "nadia_okafor" / "nadia_okafor_v1_build_report.json").read_text())
        r_b = json.loads((ROOT / "beatrice_lindholm" / "beatrice_lindholm_v1_build_report.json").read_text())
        unified = {
            "contract": CONTRACT,
            "process_name": ISOTOPE_FUSION_NAME,
            "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "preregistration_sha384": prereg["receipt_sha384"],
            "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
            "reporting_to": "Nicholas Michael Kloster (CEO & Founder, Nuclide Research |||)",
            "journalists": {
                "nadia_okafor": r_n,
                "beatrice_lindholm": r_b,
            },
            "constitutional": constitutional_metadata(),
        }
        unified["receipt_sha384"] = canonical_sha384(unified)
        u_path = ROOT / "JOURNALISM_ISOTOPE_FUSION_REPORT.json"
        u_path.write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")
        print(f"\n[UNIFIED] Wrote {u_path} (sha384={unified['receipt_sha384'][:16]}...)", flush=True)


if __name__ == "__main__":
    main()
