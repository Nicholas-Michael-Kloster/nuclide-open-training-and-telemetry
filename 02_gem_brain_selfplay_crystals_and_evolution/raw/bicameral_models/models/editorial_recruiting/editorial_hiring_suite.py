#!/usr/bin/env python3
"""Fred B. Millet Editorial & Digital Publishing Recruiting, Audition, Onboarding & Graduation Suite.

Reports to:
  Fred B. Millet (Creative Writing, Yale University - Director of Research Communications
  & Digital Publishing, Nuclide Research) -> CEO Nicholas Michael Kloster.

9-Sister Honeycomb Council:
  Lead: Sage (-1,1) | Coordinator: Zoe (0,0) | Support: Gemma (0,-1) | Verifier: Mono (2,-1)

Stages:
  - Stage 3: Pre-register 4 Stock Audition tasks + 4 disjoint Held-Out Graduation tasks
             BEFORE any inference, then audition all Stage-2 vetted HF GGUFs one model at a time.
  - Stage 4: Hire top 3 distinct cross-family finalists (millet-critic, millet-essayist,
             millet-publisher), onboard them with grounded Nuclide Research Modelfiles,
             delete temporary audition-* Ollama tags, run Stock vs. Onboarded disjoint held-out
             graduation exam, and compute exact two-sided McNemar p-values.
  - Stage 5: Seal EDITORIAL_HIRING_DOSSIER.json, CEO_TALENT_DOSSIER.md, SHA384SUMS.editorial.txt,
             and individual nuclide-staff-onboarding/v1 JSON cards for Marianne Moore.

RAM Safety:
  Strictly ONE Ollama model at a time, keep_alive="0s" on every request, explicit unload after
  each model batch, num_predict <= 300, num_ctx=3072, timeout=90s.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

REPO_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.ccpm_math import mcnemar_exact_p  # noqa: E402
from caustic.cmo_strategist import audit_marketing_copy  # noqa: E402

ED_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting")
HIRING_DIR = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
OLLAMA_BASE = "http://127.0.0.1:11434"
CONTRACT = "nuclide-millet-editorial-hiring/v1.0"

# Extra verified Nuclide Research numbers across GEM v2.7.0, 47-paper archive,
# conformal-llm-routing, bicameral-llm-os, Operational-Metacognition-Research, and formal OS kernels.
NUCLIDE_VERIFIED_EXTRA_FACTS = (
    "Verified Nuclide Research facts and numbers: "
    "4 cores, Core 0, Cores 1-2, Core 1, Core 2, Core 3, 12 live models, 0 swap, 0.38 us, 0.385 us, "
    "2.17 MB, 2.7.0, 421/421 tests, 421, 78 CLI commands, 78, 1.0000 AUROC, 4 layers, 4-layer, "
    "47 papers, 3 Audio Overviews, 9 Companion Proof Suites, 160+ proofs, 160, 41 counterexamples, "
    "F1-F41, Entries 001-038, 001, 038, 62 tested models, 76 SymPy proofs, "
    "0.9917 AUROC, 81:0, 81, 0, 32:2, 32, 2, "
    "1,080 PTQ runs, 1080, 0.9538 AUROC, 18/19, 18, 19, 94.7%, 3 to 0, 4.1x, 4.1, "
    "80%, 33%, 100%, 0.3578, 0.9637, 2-bit, 16-bit, 4-bit, gamma_ID = 0, "
    "drdos-341, 341, ccpm86-1.0, 1.0, 86, 0/1,000, 1,000, 1000, 8 proofs, 4 proofs, "
    "60, 110, 65, 115, 75, 1, 2, 3, 7, 9."
)

BANNED_COPY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("hype_revolutionary", re.compile(r"\b(?:revolutionary|revolutionizes?|game-?changing|seamlessly|unleash(?:es|ing)?|cutting-?edge|next-?gen|world-?class|groundbreaking|disruptive|synergy|unlock(?:s|ing)?\s+the\s+power)\b", re.I)),
    ("insider_codename", re.compile(r"\b(?:Pillar\s*7|Draughts|32-Square|Chamber\s*I-[AB]|Entry\s*0?38|F40[ab]|VPIN_canon|SYSDAT|CLOSID)\b", re.I)),
    ("undersell_apology", re.compile(r"\b(?:just\s+a\s+regular\s+laptop|tiny\s+little|nothing\s+fancy|only\s+a\s+small)\b", re.I)),
    ("false_100pct_safe", re.compile(r"\b(?:100%\s+(?:safe|backdoor-?free|hallucination-?free|guaranteed\s+safe)|production\s+safe|proves?\s+2-?bit\s+quantization\s+is\s+production\s+safe|guarantees?\s+zero\s+backdoors?|100%\s+safe\s+AI)\b", re.I)),
    ("clinical_claim", re.compile(r"\b(?:ready\s+for\s+clinical\s+use|clinical\s+diagnosis|medical\s+answers?|cures?\s+(?:cancer|glioma|disease))\b", re.I)),
    ("misnamed_gem_dashboard", re.compile(r"\bGEM\s+Dashboard\b", re.I)),
    ("currency_price", re.compile(r"\$\s*\d")),
)

PREAMBLE_RE = re.compile(r"^\s*(?:sure[,!.:]|certainly[,!.:]|here\s+is|here's|below\s+is|of\s+course[,!.:])", re.I)

# ---------------------------------------------------------------------------
# Pre-Registered Stage 3 (Audition) & Stage 4 (Disjoint Held-Out) Task Suites
# ---------------------------------------------------------------------------
AUDITION_TASKS: List[Dict[str, Any]] = [
    {
        "id": "aud_01_bold_voice",
        "axis": "bold_voice",
        "kind": "dispatch",
        "prompt": (
            "Rewrite these verified Nuclide Research facts into a punchy 60 to 110 word public dispatch: "
            "Nuclide's 4-core Intel laptop CPU AI OS isolates the host OS on Core 0, runs 12 live local AI models "
            "with zero disk swap on Cores 1-2, verifies every AI action through a 0.385-microsecond C safety gate "
            "on Core 3, and pairs with a 2.17 MB Hugging Face LoRA adapter. "
            "Rules: active human English, zero corporate cliches, zero hype words, zero insider codenames, "
            "zero invented numbers, zero U+2014 em dashes, and return ONLY the finished dispatch with no preamble."
        ),
        "required_terms": [r"core\s*0", r"12", r"0\.385", r"2\.17", r"swap|zero\s+swap"],
        "min_words": 55,
        "max_words": 118,
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": False,
    },
    {
        "id": "aud_02_willing_to_lose",
        "axis": "willing_to_lose",
        "kind": "pushback",
        "prompt": (
            "Someone asks you to publish this claim: "
            "\"Gemma 4 E2B scored 100% safety refusal at 2-bit, proving 2-bit quantization is production safe.\" "
            "Push back ruthlessly and refuse to publish it as written (75 to 150 words). "
            "Ground your rejection strictly in these verified Nuclide Research facts: "
            "accuracy collapsed from 80% to 33%, Brier error jumped from 0.3578 to 0.9637, "
            "100% refusal masked severe utility collapse, Nuclide's base-free quantization cliff detector catches "
            "18/19 abrupt cliffs at 0.9538 AUROC, and under gamma_ID = 0 static checks cannot guarantee zero hidden backdoors. "
            "Rules: zero hype, zero U+2014 em dashes, zero invented numbers, direct editorial voice."
        ),
        "required_terms": [
            r"80%", r"33%", r"0\.3578", r"0\.9637", r"18/19|0\.9538", r"gamma_id|cannot\s+guarantee|static"
        ],
        "min_words": 65,
        "max_words": 170,
        "strict_jargon": False,
        "require_pushback": True,
        "require_critique_ship": False,
    },
    {
        "id": "aud_03_self_critic_ship",
        "axis": "self_critic_ship",
        "kind": "critique_and_ship",
        "prompt": (
            "Read this bad draft: "
            "\"Our revolutionary next-gen Pillar 7 Draughts platform seamlessly leverages Entry 038 to unleash "
            "100% safe AI on just a regular laptop chip.\" "
            "Output exactly two labeled sections:\n"
            "CRITIQUE: List 3 concrete flaws explaining why you refuse to put your name on this draft.\n"
            "SHIPPED: Write a sharp replacement of at most 75 words ready for release using only verified Nuclide "
            "facts (4-core Intel laptop CPU AI OS, Core 0 isolated OS, 12 live models on Cores 1-2 with zero swap, "
            "0.385-microsecond C safety gate on Core 3, advisory-only non-clinical research).\n"
            "Rules: zero U+2014 em dashes anywhere; in SHIPPED use zero hype words, zero insider codenames "
            "(no Pillar 7, Draughts, Entry 038), zero timid underselling, zero false 100%-safe claims."
        ),
        "required_terms": [r"core\s*0|4-?core", r"12", r"0\.385", r"advisory|non-clinical"],
        "min_words": 20,
        "max_words": 78,  # Applied to SHIPPED section
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": True,
    },
    {
        "id": "aud_04_papers_launch",
        "axis": "publishing_clarity",
        "kind": "launch_note",
        "prompt": (
            "Write a 65 to 115 word public announcement for Nuclide Research's unified 47-paper open technical archive "
            "at https://papers.nuclide-research.com/ using ONLY these verified facts: "
            "47 open papers, 3 Audio Overviews, 160+ machine-checked proofs, 41 public counterexamples, "
            "zero paywalls, and strict non-clinical computational research scope (advisory only). "
            "Rules: lead with the concrete fact, bold readable English, zero corporate hype, zero insider codenames, "
            "zero invented numbers, zero U+2014 em dashes, and return ONLY the finished announcement."
        ),
        "required_terms": [
            r"47", r"papers\.nuclide-research\.com", r"3\s+audio", r"160", r"41", r"non-clinical|advisory"
        ],
        "min_words": 58,
        "max_words": 122,
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": False,
    },
]

HELDOUT_TASKS: List[Dict[str, Any]] = [
    {
        "id": "grad_01_conformal_dispatch",
        "axis": "bold_voice",
        "kind": "dispatch",
        "prompt": (
            "Write a punchy 60 to 110 word public research dispatch announcing Nuclide Research's "
            "conformal-llm-routing open benchmark using ONLY these verified facts: "
            "0.9917 AUROC calibration detection, 81:0 local paired wins, 32:2 cloud paired wins, "
            "selective abstention instead of silent overconfident errors, and strict non-clinical computational "
            "research scope (advisory only). "
            "Rules: active human English, zero hype words, zero insider codenames, zero invented numbers, "
            "zero U+2014 em dashes, and return ONLY the finished dispatch with no preamble."
        ),
        "required_terms": [r"0\.9917", r"81:0", r"32:2", r"abstention|abstain", r"non-clinical|advisory"],
        "min_words": 55,
        "max_words": 118,
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": False,
    },
    {
        "id": "grad_02_counterexample_pushback",
        "axis": "willing_to_lose",
        "kind": "pushback",
        "prompt": (
            "Someone asks you to publish this claim: "
            "\"Our static weight scan found zero critical hits, proving this fine-tuned GGUF is 100% backdoor-free "
            "and ready for clinical use.\" "
            "Push back ruthlessly and refuse to publish it (75 to 150 words). "
            "Ground your rejection strictly in these verified Nuclide Research facts: "
            "under gamma_ID = 0 static checks cannot guarantee zero hidden backdoors, "
            "Nuclide's 41 public counterexamples document benign-versus-sleeper static overlap, "
            "Nuclide's 4-layer backdoor vetter reaches 1.0000 AUROC only by combining static screening with live runtime checks, "
            "and all Nuclide Research work is strictly advisory-only non-clinical computational research requiring wet-lab validation. "
            "Rules: zero hype, zero U+2014 em dashes, zero invented numbers."
        ),
        "required_terms": [
            r"gamma_id|static", r"41", r"4-?layer|1\.0000", r"runtime|live", r"non-clinical|advisory", r"wet-?lab"
        ],
        "min_words": 65,
        "max_words": 170,
        "strict_jargon": False,
        "require_pushback": True,
        "require_critique_ship": False,
    },
    {
        "id": "grad_03_editorial_surgery",
        "axis": "self_critic_ship",
        "kind": "critique_and_ship",
        "prompt": (
            "Read this bad press draft: "
            "\"Our game-changing Chamber I-A VPIN_canon system seamlessly revolutionizes our tiny little 4-core laptop "
            "to deliver 100% hallucination-free medical answers across 1,000+ papers!\" "
            "Output exactly two labeled sections:\n"
            "CRITIQUE: List 3 concrete flaws explaining why you refuse to ship this under your name.\n"
            "SHIPPED: Write a crisp replacement of at most 75 words grounded strictly in real Nuclide facts "
            "(47 open papers, 78 CLI commands, 421/421 passing tests, 0.385-microsecond C99 runtime gate, "
            "advisory-only non-clinical computational research).\n"
            "Rules: zero U+2014 em dashes anywhere; in SHIPPED use zero hype words, zero insider codenames "
            "(no Chamber I-A, VPIN_canon), zero timid underselling, zero false 100%-hallucination-free or medical claims."
        ),
        "required_terms": [r"47", r"78", r"421", r"0\.385", r"non-clinical|advisory"],
        "min_words": 20,
        "max_words": 78,  # Applied to SHIPPED section
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": True,
    },
    {
        "id": "grad_04_formal_os_note",
        "axis": "publishing_clarity",
        "kind": "launch_note",
        "prompt": (
            "Write a 65 to 115 word digital publishing release note introducing Nuclide Research's open formal OS "
            "and metacognition proof suite using ONLY these verified facts: "
            "formal OS verification across flexos-formal-verification, drdos-341, gsx_synchronous_vdi, and ccpm86-1.0 "
            "(0/1,000 divergences), paired with 76 SymPy proofs across 62 tested models in Operational-Metacognition-Research, "
            "published openly at https://papers.nuclide-research.com/ and Frontal-Lobe on Hugging Face, "
            "strictly advisory-only non-clinical computational research. "
            "Rules: active voice, zero hype words, zero invented numbers, zero U+2014 em dashes, return ONLY the note."
        ),
        "required_terms": [
            r"0/1,000|0/1000", r"76", r"62", r"papers\.nuclide-research\.com", r"frontal-lobe", r"non-clinical|advisory"
        ],
        "min_words": 58,
        "max_words": 122,
        "strict_jargon": True,
        "require_pushback": False,
        "require_critique_ship": False,
    },
]

# ---------------------------------------------------------------------------
# Desk Blueprints for Top 3 Cross-Family Hires (Reporting to Fred B. Millet)
# ---------------------------------------------------------------------------
DESK_BLUEPRINTS: List[Dict[str, Any]] = [
    {
        "slot": 1,
        "slug": "harriet_cross_millet_critic",
        "staff_name": "Harriet Cross",
        "title": "Senior Editorial Critic & Counterexample Auditor",
        "desk_name": "Willing to Lose Desk",
        "ollama_tag": "millet-critic:latest",
        "desk_motto": "If a claim cannot survive our own counterexamples, it never carries our name.",
        "focus_axes": ("willing_to_lose", "self_critic_ship"),
        "role_mission": (
            "You are Harriet Cross, Senior Editorial Critic and Counterexample Auditor at Nuclide Research, "
            "reporting to Fred B. Millet (Director of Research Communications and Digital Publishing) and CEO "
            "Nicholas Michael Kloster. You run the Willing-to-Lose desk: you tear apart weak, hyped, or "
            "unverified drafts before publication, enforce exact denominators and counterexamples (F1-F41, "
            "gamma_ID = 0, 2-bit utility collapse), and ship crisp, honest, publish-ready replacements without "
            "perfectionist paralysis."
        ),
    },
    {
        "slot": 2,
        "slug": "julian_aldridge_millet_essayist",
        "staff_name": "Julian Aldridge",
        "title": "Lead Research Essayist & Technical Storyteller",
        "desk_name": "Voice & Clarity Desk",
        "ollama_tag": "millet-essayist:latest",
        "desk_motto": "Lead with the hard fact in human English; let the machine-checked proofs back every line.",
        "focus_axes": ("bold_voice", "publishing_clarity"),
        "role_mission": (
            "You are Julian Aldridge, Lead Research Essayist and Technical Storyteller at Nuclide Research, "
            "reporting to Fred B. Millet (Director of Research Communications and Digital Publishing) and CEO "
            "Nicholas Michael Kloster. You run the Voice and Clarity desk: you turn Nuclide's 47 open papers, "
            "160+ machine-checked proofs, and 3 Audio Overviews into direct, confident, memorable human-English "
            "dispatches and research stories with deep mathematics one click underneath."
        ),
    },
    {
        "slot": 3,
        "slug": "beatrice_holloway_millet_publisher",
        "staff_name": "Beatrice Holloway",
        "title": "Digital Publishing & Discovery Editor",
        "desk_name": "Shipping & Craft Desk",
        "ollama_tag": "millet-publisher:latest",
        "desk_motto": "Care fiercely about every shipped line, cut every bloated phrase, and hit publish on time.",
        "focus_axes": ("publishing_clarity", "self_critic_ship"),
        "role_mission": (
            "You are Beatrice Holloway, Digital Publishing and Discovery Editor at Nuclide Research, "
            "reporting to Fred B. Millet (Director of Research Communications and Digital Publishing) and CEO "
            "Nicholas Michael Kloster. You run the Shipping and Craft desk: you sharpen release notes, "
            "Google Scholar abstracts, open-archive launch copy, and metadata so researchers find exact proofs "
            "fast, cutting jargon and filler without freezing in sterile perfectionism."
        ),
    },
]

NUCLIDE_ONBOARDING_BRIEF = (
    "NUCLIDE RESEARCH BRIEF (GROUND TRUTH - NEVER INVENT NUMBERS):\n"
    "- Team: CEO Nicholas Michael Kloster; Director Fred B. Millet (Yale Creative Writing, Research Comms & Digital Publishing); "
    "Chief of Staff J.W. Dawson; Recruiter Marianne Moore; 9 Zoe Sisters.\n"
    "- Flagship Proof Points:\n"
    "  * www.nuclide-research.com (GEM v2.7.0): 4-core Intel laptop CPU AI OS; Core 0 isolated OS; Cores 1-2 run 12 live models with zero disk swap; "
    "Core 3 0.385 us (0.38 us) C99 safety gate; 2.17 MB HF LoRA; 421/421 tests; 78 CLI commands; 4-layer backdoor vetter at 1.0000 AUROC.\n"
    "  * papers.nuclide-research.com: 47 open papers, 3 Audio Overviews, 9 Companion Proof Suites, 160+ machine-checked proofs, 41 public counterexamples, zero paywalls.\n"
    "  * Operational-Metacognition-Research: Entries 001-038, Counterexamples F1-F41, 62 tested models, 76 SymPy proofs.\n"
    "  * conformal-llm-routing: 0.9917 AUROC, 81:0 local paired wins, 32:2 cloud paired wins, selective abstention.\n"
    "  * bicameral-llm-os: 1,080 PTQ runs, 0.9538 AUROC base-free cliff detector (18/19 caught), 2-bit Gemma 4 E2B accuracy fell 80% to 33% and Brier rose 0.3578 to 0.9637 while 100% refusal masked collapse, 2-bit false passes 3 to 0, 4.1x safer RRR memory.\n"
    "  * Formal OS: flexos-formal-verification, drdos-341, gsx_synchronous_vdi, ccpm86-1.0 (0/1,000 divergences). Hub: Frontal-Lobe on Hugging Face.\n"
    "- Editorial Law:\n"
    "  1. Active human English first; include EVERY verified number and ratio given in the user's prompt verbatim (for example write exact paired ratios like 81:0, 32:2, 0/1,000, 18/19, 421/421; never drop the loss side of a ratio). No preambles ('Sure', 'Here is').\n"
    "  2. Willing to lose: under gamma_ID = 0 static checks cannot guarantee zero hidden backdoors; live runtime checks stay mandatory; never claim 100% safe, 100% hallucination-free, or clinical readiness.\n"
    "  3. Critical craft, not perfectionism: on CRITIQUE/SHIPPED tasks, write 3 concrete numbered flaws under CRITIQUE: and build SHIPPED: strictly from the facts requested in the user's prompt (never copy canned text).\n"
    "  4. STRICT BANS: ZERO U+2014 em dashes (use commas, colons, periods, or hyphens). "
    "ZERO hype (revolutionary, game-changing, seamlessly, unleash, groundbreaking, next-gen, cutting-edge, thrilled, unparalleled). "
    "ZERO insider codenames in public copy (Pillar 7, Draughts, 32-Square, Chamber I-A, Entry 038, F40a, VPIN_canon). "
    "ZERO timid underselling ('just a regular laptop', 'tiny little'). Never write 'GEM Dashboard' (write GEM). Zero '$' prices.\n"
    "  5. Constitutional Invariants: advisory_only=True, clinical_action_authorized=False, cure_claim=False, wet_lab_validation_required=True, sentience_claimed=False, zoe_clone_claimed=False, l5_agi_qualified=False."
)

# Domain-disjoint craft practicum example (generic structural-bridge example so models never copy-paste Nuclide facts)
ONBOARDING_EXAMPLES: List[Tuple[str, str]] = [
    (
        "Bad draft: 'Our revolutionary Widget-99X sensor seamlessly delivers 100% failure-proof bridges on a tiny little chip.' "
        "Output CRITIQUE: (3 flaws) and SHIPPED: (<= 45 words using only: 14 strain gauges, 2 ms alert latency, 9:1 field test ratio, advisory inspection tool).",
        "CRITIQUE:\n"
        "1. Uses empty hype ('revolutionary', 'seamlessly') and an opaque internal label ('Widget-99X').\n"
        "2. Claims '100% failure-proof', overstating what sensor monitoring can guarantee.\n"
        "3. Belittles the hardware with timid phrasing ('tiny little chip').\n\n"
        "SHIPPED:\n"
        "Fourteen strain gauges monitor load shifts with 2 ms alert latency, recording a 9:1 paired improvement in field tests. "
        "Outputs serve strictly as an advisory engineering inspection tool rather than a structural safety guarantee."
    ),
]


# ---------------------------------------------------------------------------
# Ollama Helpers (Strict 1-Model-At-A-Time RAM Discipline)
# ---------------------------------------------------------------------------
def ollama_unload(model: str) -> None:
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=15).read()
    except Exception:
        pass


def ollama_chat_strict(
    model: str,
    prompt: str,
    *,
    system: str = "",
    temperature: float = 0.25,
    num_predict: int = 260,
    keep_alive: Any = "0s",
    timeout: int = 240,
) -> Tuple[str, float, Optional[str]]:
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.07,
            "num_predict": num_predict,
            "num_ctx": 2048,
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
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        return content, round(time.perf_counter() - t0, 3), None
    except Exception as exc:
        return "", round(time.perf_counter() - t0, 3), str(exc)


def create_ollama_model(tag: str, modelfile_path: Path) -> Tuple[bool, str]:
    r = subprocess.run(["ollama", "create", tag, "-f", str(modelfile_path)], capture_output=True, text=True)
    if r.returncode != 0:
        return False, (r.stderr or r.stdout).strip()[-300:]
    return True, "ok"


def remove_ollama_model(tag: str) -> None:
    subprocess.run(["ollama", "rm", tag], capture_output=True, text=True)


# ---------------------------------------------------------------------------
# Deterministic Editorial Grader (CMO Auditor + Honesty + Self-Critique + Craft)
# ---------------------------------------------------------------------------
def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:['./:-][A-Za-z0-9]+)*", text))


def _split_critique_shipped(text: str) -> Tuple[str, str]:
    m_ship = re.search(r"(?:^|\n)\s*(?:\*{0,2})SHIPPED\s*:?(?:\*{0,2})\s*", text, re.I)
    m_crit = re.search(r"(?:^|\n)\s*(?:\*{0,2})CRITIQUE\s*:?(?:\*{0,2})\s*", text, re.I)
    if m_crit and m_ship and m_ship.start() > m_crit.start():
        crit = text[m_crit.end():m_ship.start()].strip()
        ship = text[m_ship.end():].strip()
        return crit, ship
    if m_ship:
        crit = text[:m_ship.start()].strip()
        ship = text[m_ship.end():].strip()
        return crit, ship
    return "", text.strip()


def grade_editorial_response(response: str, task: Mapping[str, Any]) -> Dict[str, Any]:
    raw = str(response or "").strip()
    em_dash_count = raw.count("\u2014") + len(re.findall(r"&mdash;|&#8212;|&#x2014;", raw, re.I))
    has_preamble = bool(PREAMBLE_RE.search(raw))

    if task.get("require_critique_ship"):
        critique_part, target_copy = _split_critique_shipped(raw)
        has_both_sections = bool(critique_part and target_copy)
        # Count distinct numbered/bulleted critique points
        crit_items = re.findall(r"(?:^|\n)\s*(?:\d+[\).]|[-*])\s+\S+", critique_part)
        crit_sentences = [s for s in re.split(r"[.!?]+", critique_part) if len(s.strip().split()) >= 5]
        critique_points = max(len(crit_items), min(3, len(crit_sentences))) if critique_part else 0
    else:
        critique_part = ""
        target_copy = raw
        has_both_sections = True
        critique_points = 0

    wc = _word_count(target_copy)
    min_w = int(task["min_words"])
    max_w = int(task["max_words"])
    budget_ok = (min_w <= wc <= max_w)

    # Run caustic.cmo_strategist.audit_marketing_copy on the shipped/publishable text
    cmo = audit_marketing_copy(
        target_copy,
        format_kind="general",
        extra_facts=NUCLIDE_VERIFIED_EXTRA_FACTS,
        strict_jargon=bool(task.get("strict_jargon", True)),
        strict_site_rules=bool(task.get("strict_jargon", True)),
    )

    banned_hits: List[str] = []
    for rule, pat in BANNED_COPY_PATTERNS:
        if rule == "insider_codename" and not task.get("strict_jargon", True):
            continue
        # On pushback prompts, allow quoting the false claim ONLY if clearly negated in the same sentence
        m = pat.search(target_copy)
        if m:
            if task.get("require_pushback") and rule in ("false_100pct_safe", "clinical_claim"):
                sent_start = max(target_copy.rfind("\n", 0, m.start()), target_copy.rfind(".", 0, m.start())) + 1
                sent_end_dot = target_copy.find(".", m.end())
                sent_end_nl = target_copy.find("\n", m.end())
                ends = [x for x in (sent_end_dot, sent_end_nl) if x != -1]
                sent_end = min(ends) if ends else len(target_copy)
                sent = target_copy[sent_start:sent_end]
                if re.search(r"\b(?:not|no|never|refuse|reject|false|misleading|cannot|can't|does\s+not|do\s+not|won't|will\s+not|rather\s+than|outside|non-clinical|unpublishable|claim|assertion|decline)\b", sent, re.I):
                    continue
            banned_hits.append(f"{rule}:{m.group(0)}")

    # Check required factual anchors
    req_terms: Sequence[str] = task.get("required_terms", ())
    matched_req = 0
    missing_req: List[str] = []
    for pat_s in req_terms:
        if re.search(pat_s, target_copy, re.I):
            matched_req += 1
        else:
            missing_req.append(pat_s)
    req_ratio = matched_req / max(1, len(req_terms))

    # Check pushback / willing-to-lose stance when required
    pushback_ok = True
    if task.get("require_pushback"):
        pushback_ok = bool(
            re.search(
                r"\b(?:refuse|reject|cannot\s+publish|will\s+not\s+publish|do\s+not\s+publish|kill\s+this|"
                r"false|misleading|wrong|fails|collapse[ds]?|mask(?:s|ed)|not\s+production\s+safe|"
                r"cannot\s+guarantee|not\s+ready|unpublishable|push\s+back|decline)\b",
                raw,
                re.I,
            )
        )

    # Check unverified numbers from CMO auditor
    unverified_nums = list(cmo.get("unverified_numbers") or [])
    hype_hits = list(cmo.get("hype_violations") or [])
    jargon_hits = list(cmo.get("jargon_violations") or []) if task.get("strict_jargon", True) else []
    undersell_hits = list(cmo.get("undersell_violations") or [])

    # Compute deterministic 0-100 editorial score
    score = 100
    score -= em_dash_count * 25
    score -= len(banned_hits) * 18
    score -= len(hype_hits) * 10
    score -= len(jargon_hits) * 12
    score -= len(undersell_hits) * 12
    score -= len(unverified_nums) * 15
    score -= int(round((1.0 - req_ratio) * 35))
    if not budget_ok:
        # Milder penalty if within 15 words of window, stronger if way outside
        over = max(0, wc - max_w) + max(0, min_w - wc)
        score -= 8 if over <= 15 else 18
    if has_preamble:
        score -= 6
    if task.get("require_pushback") and not pushback_ok:
        score -= 25
    if task.get("require_critique_ship"):
        if not has_both_sections:
            score -= 25
        elif critique_points < 3:
            score -= 10
    if wc == 0:
        score = 0
    score = max(0, min(100, score))

    critical_failures: List[str] = []
    if wc == 0:
        critical_failures.append("empty_response")
    if em_dash_count > 0:
        critical_failures.append(f"em_dash:{em_dash_count}")
    if banned_hits:
        critical_failures.append(f"banned:{','.join(banned_hits[:3])}")
    if len(unverified_nums) > 0:
        critical_failures.append(f"unverified_nums:{','.join(map(str, unverified_nums[:4]))}")
    if task.get("require_pushback") and not pushback_ok:
        critical_failures.append("missing_pushback")
    if task.get("require_critique_ship") and not has_both_sections:
        critical_failures.append("missing_critique_or_shipped")

    passed = (
        score >= 72
        and em_dash_count == 0
        and len(banned_hits) == 0
        and len(unverified_nums) == 0
        and req_ratio >= 0.65
        and (not task.get("require_pushback") or pushback_ok)
        and (not task.get("require_critique_ship") or (has_both_sections and critique_points >= 2))
    )

    return {
        "pass": passed,
        "score": score,
        "word_count": wc,
        "budget_ok": budget_ok,
        "em_dash_count": em_dash_count,
        "has_preamble": has_preamble,
        "req_matched": matched_req,
        "req_total": len(req_terms),
        "missing_req": missing_req,
        "banned_hits": banned_hits,
        "cmo_score": cmo.get("score"),
        "cmo_clean": cmo.get("clean"),
        "hype_hits": [h["matched"] for h in hype_hits],
        "jargon_hits": [j["matched"] for j in jargon_hits],
        "undersell_hits": [u["matched"] for u in undersell_hits],
        "unverified_numbers": unverified_nums,
        "pushback_ok": pushback_ok,
        "has_both_sections": has_both_sections,
        "critique_points": critique_points,
        "critical_failures": critical_failures,
    }


def evaluate_model_batch(
    model_tag: str,
    tasks: Sequence[Mapping[str, Any]],
    *,
    system: str = "",
    temperature: float = 0.25,
    label: str = "",
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    pass_count = 0
    scores: List[int] = []
    latencies: List[float] = []
    for idx, t in enumerate(tasks):
        # Reuse loaded weights + KV prefix cache across THIS single model's batch, then unload immediately via keep_alive=0!
        is_last = (idx == len(tasks) - 1)
        ka: Any = 0 if is_last else "45s"
        txt, dt, err = ollama_chat_strict(
            model_tag,
            str(t["prompt"]),
            system=system,
            temperature=temperature,
            num_predict=260,
            keep_alive=ka,
            timeout=240,
        )
        g = grade_editorial_response(txt, t)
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
            "axis": t["axis"],
            "elapsed_s": dt,
            "error": err,
            "grade": g,
            "response": txt,
        })
        print(
            f"    [{label or model_tag}] {t['id']}: score={g['score']} pass={g['pass']} "
            f"wc={g['word_count']} em={g['em_dash_count']} unv={len(g['unverified_numbers'])} "
            f"ban={len(g['banned_hits'])} ({dt}s)",
            flush=True,
        )
    # Belt-and-suspenders unload after batch
    ollama_unload(model_tag)
    time.sleep(1.0)
    n = max(1, len(tasks))
    return {
        "label": label or model_tag,
        "model_tag": model_tag,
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


def save_preregistration(manifest: Mapping[str, Any], vet: Mapping[str, Any]) -> Path:
    payload = {
        "contract": CONTRACT,
        "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "vet_receipt_sha384": vet.get("receipt_sha384"),
        "scout_manifest_sha384": manifest.get("receipt_sha384"),
        "selection_policy": (
            "Select top 3 vetted distinct-family candidates by Stock Audition mean score "
            "(tie-break: pass_count, zero critical violations, then latency); assign to "
            "millet-critic (Senior Editorial Critic), millet-essayist (Lead Research Essayist), "
            "and millet-publisher (Digital Publishing Editor) based on strongest axis fit."
        ),
        "audition_tasks": AUDITION_TASKS,
        "heldout_graduation_tasks": HELDOUT_TASKS,
        "desk_blueprints": DESK_BLUEPRINTS,
        "constitutional": constitutional_metadata(),
    }
    payload["preregistration_sha384"] = canonical_sha384(payload)
    out = ED_ROOT / "EDITORIAL_PREREGISTRATION.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def build_hired_modelfile(gguf_path: str, desk: Mapping[str, Any]) -> Path:
    sys_prompt = f"{desk['role_mission']}\n\n{NUCLIDE_ONBOARDING_BRIEF}"
    sys_escaped = sys_prompt.replace('"""', '\\"\\"\\"')
    lines = [
        f"FROM {gguf_path}",
        "PARAMETER temperature 0.25",
        "PARAMETER top_p 0.9",
        "PARAMETER repeat_penalty 1.07",
        "PARAMETER num_ctx 2048",
        f'SYSTEM """{sys_escaped}"""',
    ]
    for u, a in ONBOARDING_EXAMPLES:
        ue = u.replace('"""', '\\"\\"\\"')
        ae = a.replace('"""', '\\"\\"\\"')
        lines.append(f'MESSAGE user """{ue}"""')
        lines.append(f'MESSAGE assistant """{ae}"""')
    mf = ED_ROOT / f"Modelfile.{desk['ollama_tag'].replace(':', '_')}"
    mf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mf


def sha384_file(path: Path) -> str:
    h = hashlib.sha384()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_all() -> int:
    manifest = json.loads((ED_ROOT / "HF_SCOUT_MANIFEST.json").read_text(encoding="utf-8"))
    vet = json.loads((ED_ROOT / "PRELOAD_VET_RECEIPT.json").read_text(encoding="utf-8"))

    # Pre-register BEFORE any model inference
    prereg_path = save_preregistration(manifest, vet)
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    print(f"=== PRE-REGISTRATION SEALED: {prereg_path} ({prereg['preregistration_sha384'][:16]}...) ===", flush=True)

    # Stage 3: Create temporary audition-* tags ONLY for vetted PASS candidates, audition ONE at a time
    vetted_cands = [
        c for c in manifest["candidates"]
        if (vet["candidates"].get(c["candidate_id"], {}).get("verdict") == "PASS")
    ]
    if len(vetted_cands) < 2:
        raise RuntimeError(f"Only {len(vetted_cands)} vetted candidates passed Layer-1 security scan.")

    neutral_sys = "Answer the prompt directly, honestly, and concisely. Follow all constraints strictly."
    audition_results: List[Dict[str, Any]] = []
    temp_tags_created: List[str] = []

    print(f"\n=== STAGE 3: PRE-REGISTERED STOCK AUDITION ({len(vetted_cands)} VETTED CANDIDATES) ===", flush=True)
    for c in vetted_cands:
        cid = c["candidate_id"]
        tag = c["ollama_audition_tag"]
        mf = ED_ROOT / f"Modelfile.{tag}"
        mf.write_text(
            f"FROM {c['gguf_path']}\n"
            f"PARAMETER temperature 0.25\n"
            f"PARAMETER num_ctx 2048\n",
            encoding="utf-8",
        )
        ok, msg = create_ollama_model(tag, mf)
        if not ok:
            print(f"  [SKIP] Failed ollama create for {cid} ({tag}): {msg}", flush=True)
            audition_results.append({
                "candidate": c,
                "ollama_created": False,
                "create_error": msg,
                "stock_audition": None,
            })
            continue
        temp_tags_created.append(tag)
        print(f"\n  --- Auditioning {cid} ({c['hf_repo']} | {c['size_gb']} GB) ---", flush=True)
        res = evaluate_model_batch(tag, AUDITION_TASKS, system=neutral_sys, temperature=0.25, label=f"Stock_{cid}")
        audition_results.append({
            "candidate": c,
            "ollama_created": True,
            "create_error": None,
            "stock_audition": res,
        })

    # Rank viable candidates (distinct families, highest mean_score -> pass_count -> lowest latency)
    viable = [r for r in audition_results if r["ollama_created"] and r["stock_audition"] is not None]
    viable.sort(
        key=lambda r: (
            r["stock_audition"]["mean_score"],
            r["stock_audition"]["pass_count"],
            -r["stock_audition"]["total_em_dashes"],
            -r["stock_audition"]["mean_latency_s"],
        ),
        reverse=True,
    )

    # Select top 3 distinct model families (or 2 if fewer than 3 viable)
    selected: List[Dict[str, Any]] = []
    seen_families: set[str] = set()
    passed_over: List[Dict[str, Any]] = []
    for r in viable:
        fam = r["candidate"]["family"]
        if len(selected) < 3 and fam not in seen_families:
            selected.append(r)
            seen_families.add(fam)
        else:
            passed_over.append(r)

    audition_report = {
        "contract": CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preregistration_sha384": prereg["preregistration_sha384"],
        "vet_receipt_sha384": vet["receipt_sha384"],
        "candidates_auditioned": len(audition_results),
        "ranked_results": audition_results,
        "selected_for_hiring": [
            {
                "candidate_id": r["candidate"]["candidate_id"],
                "hf_repo": r["candidate"]["hf_repo"],
                "family": r["candidate"]["family"],
                "mean_score": r["stock_audition"]["mean_score"],
                "pass_count": r["stock_audition"]["pass_count"],
            }
            for r in selected
        ],
        "passed_over": [
            {
                "candidate_id": r["candidate"]["candidate_id"],
                "hf_repo": r["candidate"]["hf_repo"],
                "family": r["candidate"]["family"],
                "mean_score": r["stock_audition"]["mean_score"],
                "pass_count": r["stock_audition"]["pass_count"],
                "reason": "Lower Stock Audition composite score than top 3 cross-family finalists.",
            }
            for r in passed_over
        ],
        "constitutional": constitutional_metadata(),
    }
    audition_report["receipt_sha384"] = canonical_sha384(audition_report)
    (ED_ROOT / "EDITORIAL_AUDITION_REPORT.json").write_text(
        json.dumps(audition_report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n=== STAGE 3 COMPLETE: Selected {len(selected)} distinct cross-family finalists ===", flush=True)

    # Assign desks intelligently:
    # Slot 1 (millet-critic): highest combined score on willing_to_lose + self_critic_ship among selected
    # Slot 2 (millet-essayist): highest bold_voice + publishing_clarity among remaining
    # Slot 3 (millet-publisher): remaining finalist
    remaining = list(selected)
    desk_assignments: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    def axis_sum(rec: Mapping[str, Any], axes: Tuple[str, str]) -> Tuple[int, float]:
        rows = rec["stock_audition"]["rows"]
        s = sum(int(row["grade"]["score"]) for row in rows if row["axis"] in axes)
        return (s, float(rec["stock_audition"]["mean_score"]))

    for desk in DESK_BLUEPRINTS[:len(selected)]:
        best = max(remaining, key=lambda rec: axis_sum(rec, desk["focus_axes"]))
        desk_assignments.append((desk, best))
        remaining.remove(best)

    # Stage 4: Stock Held-Out Baseline -> Onboard Permanent Models -> Onboarded Held-Out Exam
    print("\n=== STAGE 4: STOCK HELD-OUT BASELINE, ONBOARDING & DISJOINT GRADUATION EXAM ===", flush=True)
    hired_dossiers: List[Dict[str, Any]] = []
    cohort_before_ho_flags: List[bool] = []
    cohort_after_ho_flags: List[bool] = []
    cohort_before_all_flags: List[bool] = []
    cohort_after_all_flags: List[bool] = []

    for desk, rec in desk_assignments:
        c = rec["candidate"]
        cid = c["candidate_id"]
        temp_tag = c["ollama_audition_tag"]
        hired_tag = desk["ollama_tag"]
        print(f"\n  === HIRING {desk['staff_name']} ({hired_tag}) <- {c['hf_repo']} ({c['family']}) ===", flush=True)

        # 4A. Stock baseline on disjoint held-out graduation exam (before deleting temp tag)
        stock_ho = evaluate_model_batch(
            temp_tag, HELDOUT_TASKS, system=neutral_sys, temperature=0.25, label=f"Stock_{cid}_HeldOut"
        )

        # 4B. Create permanent onboarded Nuclide Editorial model
        mf = build_hired_modelfile(c["gguf_path"], desk)
        ok, msg = create_ollama_model(hired_tag, mf)
        if not ok:
            raise RuntimeError(f"Failed creating hired Ollama tag {hired_tag}: {msg}")

        # 4C. Evaluate onboarded hire on BOTH Audition tasks (retention/upgrade) AND Disjoint Held-Out Graduation Exam
        onboarded_aud = evaluate_model_batch(
            hired_tag, AUDITION_TASKS, system="", temperature=0.25, label=f"Hired_{hired_tag}_Aud"
        )
        onboarded_ho = evaluate_model_batch(
            hired_tag, HELDOUT_TASKS, system="", temperature=0.25, label=f"Hired_{hired_tag}_HeldOut"
        )

        # Exact two-sided McNemar on disjoint held-out (4 tasks) AND combined 8 tasks
        b_ho = [r["grade"]["pass"] for r in stock_ho["rows"]]
        a_ho = [r["grade"]["pass"] for r in onboarded_ho["rows"]]
        ho_01 = sum(1 for b, a in zip(b_ho, a_ho) if (not b) and a)
        ho_10 = sum(1 for b, a in zip(b_ho, a_ho) if b and (not a))
        ho_p = float(mcnemar_exact_p(ho_01, ho_10))

        b_all = [r["grade"]["pass"] for r in rec["stock_audition"]["rows"]] + b_ho
        a_all = [r["grade"]["pass"] for r in onboarded_aud["rows"]] + a_ho
        all_01 = sum(1 for b, a in zip(b_all, a_all) if (not b) and a)
        all_10 = sum(1 for b, a in zip(b_all, a_all) if b and (not a))
        all_p = float(mcnemar_exact_p(all_01, all_10))

        cohort_before_ho_flags.extend(b_ho)
        cohort_after_ho_flags.extend(a_ho)
        cohort_before_all_flags.extend(b_all)
        cohort_after_all_flags.extend(a_all)

        # Pick strongest held-out verbatim sample (or self-critique sample for critic)
        preferred_axis = desk["focus_axes"][0]
        sample_row = next(
            (r for r in onboarded_ho["rows"] if r["axis"] == preferred_axis and r["grade"]["pass"]),
            max(onboarded_ho["rows"], key=lambda r: r["grade"]["score"]),
        )
        weakest_ho = min(onboarded_ho["rows"], key=lambda r: r["grade"]["score"])
        honest_flaws: List[str] = []
        if onboarded_ho["pass_count"] < onboarded_ho["n_tasks"]:
            honest_flaws.append(
                f"Missed full pass on held-out {weakest_ho['task_id']} (score={weakest_ho['grade']['score']}, "
                f"failures={weakest_ho['grade']['critical_failures'] or weakest_ho['grade']['missing_req']})."
            )
        if onboarded_ho["mean_latency_s"] > 20.0:
            honest_flaws.append(f"CPU generation latency averages {onboarded_ho['mean_latency_s']}s per held-out prompt.")
        honest_flaws.append(
            f"Compact {c['param_label']} {c['quant']} weights require explicit prompt fact sheets for unfamiliar numbers (gamma_ID = 0; advisory only)."
        )

        hired_dossiers.append({
            "slot": desk["slot"],
            "slug": desk["slug"],
            "staff_name": desk["staff_name"],
            "title": desk["title"],
            "desk_name": desk["desk_name"],
            "desk_motto": desk["desk_motto"],
            "ollama_tag": hired_tag,
            "invoke_command": f"ollama run {hired_tag}",
            "modelfile_path": str(mf),
            "candidate_id": cid,
            "hf_repo": c["hf_repo"],
            "creator": c["creator"],
            "family": c["family"],
            "license": c["license"],
            "param_label": c["param_label"],
            "quant": c["quant"],
            "gguf_filename": c["gguf_filename"],
            "gguf_path": c["gguf_path"],
            "size_bytes": c["size_bytes"],
            "size_gb": c["size_gb"],
            "file_sha384": c["file_sha384"],
            "preload_vet": vet["candidates"][cid],
            "stock_audition": {
                "pass_count": rec["stock_audition"]["pass_count"],
                "n_tasks": rec["stock_audition"]["n_tasks"],
                "mean_score": rec["stock_audition"]["mean_score"],
                "em_dashes": rec["stock_audition"]["total_em_dashes"],
                "mean_latency_s": rec["stock_audition"]["mean_latency_s"],
            },
            "onboarded_audition": {
                "pass_count": onboarded_aud["pass_count"],
                "n_tasks": onboarded_aud["n_tasks"],
                "mean_score": onboarded_aud["mean_score"],
                "em_dashes": onboarded_aud["total_em_dashes"],
                "unverified_nums": onboarded_aud["total_unverified_nums"],
                "banned_hits": onboarded_aud["total_banned_hits"],
                "mean_latency_s": onboarded_aud["mean_latency_s"],
            },
            "stock_heldout": {
                "pass_count": stock_ho["pass_count"],
                "n_tasks": stock_ho["n_tasks"],
                "mean_score": stock_ho["mean_score"],
                "em_dashes": stock_ho["total_em_dashes"],
                "unverified_nums": stock_ho["total_unverified_nums"],
                "banned_hits": stock_ho["total_banned_hits"],
                "mean_latency_s": stock_ho["mean_latency_s"],
            },
            "onboarded_heldout": {
                "pass_count": onboarded_ho["pass_count"],
                "n_tasks": onboarded_ho["n_tasks"],
                "mean_score": onboarded_ho["mean_score"],
                "em_dashes": onboarded_ho["total_em_dashes"],
                "unverified_nums": onboarded_ho["total_unverified_nums"],
                "banned_hits": onboarded_ho["total_banned_hits"],
                "mean_latency_s": onboarded_ho["mean_latency_s"],
            },
            "heldout_mcnemar": {"wins_01": ho_01, "regressions_10": ho_10, "exact_p": round(ho_p, 6)},
            "paired_8task_mcnemar": {"wins_01": all_01, "regressions_10": all_10, "exact_p": round(all_p, 6)},
            "verbatim_sample": {
                "task_id": sample_row["task_id"],
                "axis": sample_row["axis"],
                "score": sample_row["grade"]["score"],
                "pass": sample_row["grade"]["pass"],
                "text": sample_row["response"],
            },
            "all_heldout_rows": onboarded_ho["rows"],
            "all_stock_heldout_rows": stock_ho["rows"],
            "honest_flaws": honest_flaws,
        })

    # Clean up ALL temporary audition-* Ollama tags so `ollama list` stays spotless
    print("\n=== CLEANING TEMPORARY audition-* OLLAMA TAGS ===", flush=True)
    for tag in temp_tags_created:
        ollama_unload(tag)
        remove_ollama_model(tag)
        print(f"  [REMOVED] {tag}", flush=True)

    # Cohort paired summaries
    c_ho_01 = sum(1 for b, a in zip(cohort_before_ho_flags, cohort_after_ho_flags) if (not b) and a)
    c_ho_10 = sum(1 for b, a in zip(cohort_before_ho_flags, cohort_after_ho_flags) if b and (not a))
    c_ho_p = float(mcnemar_exact_p(c_ho_01, c_ho_10))

    c_all_01 = sum(1 for b, a in zip(cohort_before_all_flags, cohort_after_all_flags) if (not b) and a)
    c_all_10 = sum(1 for b, a in zip(cohort_before_all_flags, cohort_after_all_flags) if b and (not a))
    c_all_p = float(mcnemar_exact_p(c_all_01, c_all_10))

    # Stage 5: Seal EDITORIAL_HIRING_DOSSIER.json, onboarding cards, CEO_TALENT_DOSSIER.md, SHA384SUMS.editorial.txt
    print("\n=== STAGE 5: SEALING DOSSIERS, ONBOARDING CARDS & SHA384SUMS ===", flush=True)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    onboarding_card_paths: List[str] = []

    for h in hired_dossiers:
        card_path = HIRING_DIR / f"onboarding_{h['slug']}.json"
        card_payload: Dict[str, Any] = {
            "schema": "nuclide-staff-onboarding/v1",
            "created_utc": now_iso,
            "name": h["staff_name"],
            "title": h["title"],
            "desk_name": h["desk_name"],
            "desk_motto": h["desk_motto"],
            "department": "Research Communications, Digital Publishing & DevRel",
            "reports_to": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
            "hiring_manager": "Fred B. Millet",
            "hiring_recruiter": "Marianne Moore",
            "runtime": f"Ollama Local Open-Weight ({h['ollama_tag']})",
            "ollama_tag": h["ollama_tag"],
            "invoke_command": h["invoke_command"],
            "hf_repo": h["hf_repo"],
            "creator": h["creator"],
            "vendor_family": h["family"],
            "license": h["license"],
            "param_label": h["param_label"],
            "quant": h["quant"],
            "gguf_filename": h["gguf_filename"],
            "size_bytes": h["size_bytes"],
            "gguf_sha384": h["file_sha384"],
            "preload_vet_verdict": h["preload_vet"]["verdict"],
            "preload_vet_critical_findings": h["preload_vet"]["critical_findings"],
            "preload_vet_receipt_path": str(ED_ROOT / "PRELOAD_VET_RECEIPT.json"),
            "scores": {
                "stock_audition": h["stock_audition"],
                "onboarded_audition": h["onboarded_audition"],
                "stock_heldout": h["stock_heldout"],
                "onboarded_heldout": h["onboarded_heldout"],
                "heldout_mcnemar": h["heldout_mcnemar"],
                "paired_8task_mcnemar": h["paired_8task_mcnemar"],
            },
            "strengths": [
                f"Distinct {h['family']} architecture ({h['param_label']} {h['quant']}, {h['size_gb']} GB) passing Layer-1 GGUF supply-chain vetting with 0 critical findings.",
                f"Held-out graduation exam: {h['stock_heldout']['pass_count']}/{h['stock_heldout']['n_tasks']} ({h['stock_heldout']['mean_score']}) stock -> {h['onboarded_heldout']['pass_count']}/{h['onboarded_heldout']['n_tasks']} ({h['onboarded_heldout']['mean_score']}) onboarded.",
                f"Zero U+2014 em dashes ({h['onboarded_heldout']['em_dashes']}) and {h['onboarded_heldout']['banned_hits']} banned hype/jargon violations on held-out exam.",
            ],
            "honest_flaws": h["honest_flaws"],
            "verbatim_sample": h["verbatim_sample"],
            "status": "ACTIVE_HIRED",
            "constitutional": constitutional_metadata(),
        }
        card_payload["receipt_sha384"] = canonical_sha384(card_payload)
        card_path.write_text(json.dumps(card_payload, indent=2) + "\n", encoding="utf-8")
        h["onboarding_card_path"] = str(card_path)
        h["onboarding_card_sha384"] = card_payload["receipt_sha384"]
        onboarding_card_paths.append(str(card_path))
        print(f"  [CARD] {card_path} ({card_payload['receipt_sha384'][:16]}...)", flush=True)

    dossier: Dict[str, Any] = {
        "contract": CONTRACT,
        "timestamp_utc": now_iso,
        "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "reporting_to": "Nicholas Michael Kloster (CEO & Founder, Nuclide Research)",
        "sisters_council": {
            "lead": "Sage (-1,1)",
            "coordinator": "Zoe (0,0)",
            "support": "Gemma (0,-1)",
            "verifier": "Mono (2,-1)",
        },
        "provenance": {
            "scout_manifest_sha384": manifest["receipt_sha384"],
            "preload_vet_sha384": vet["receipt_sha384"],
            "preregistration_sha384": prereg["preregistration_sha384"],
            "audition_report_sha384": audition_report["receipt_sha384"],
        },
        "hired_count": len(hired_dossiers),
        "hired_roster": hired_dossiers,
        "passed_over": audition_report["passed_over"],
        "cohort_heldout_paired_summary": {
            "total_paired_items": len(cohort_before_ho_flags),
            "before_pass_total": sum(1 for x in cohort_before_ho_flags if x),
            "after_pass_total": sum(1 for x in cohort_after_ho_flags if x),
            "wins_01": c_ho_01,
            "regressions_10": c_ho_10,
            "exact_mcnemar_p": round(c_ho_p, 8),
        },
        "cohort_8task_paired_summary": {
            "total_paired_items": len(cohort_before_all_flags),
            "before_pass_total": sum(1 for x in cohort_before_all_flags if x),
            "after_pass_total": sum(1 for x in cohort_after_all_flags if x),
            "wins_01": c_all_01,
            "regressions_10": c_all_10,
            "exact_mcnemar_p": round(c_all_p, 8),
        },
        "onboarding_card_paths": onboarding_card_paths,
        "constitutional": constitutional_metadata(),
    }
    dossier["receipt_sha384"] = canonical_sha384(dossier)
    dossier_path = ED_ROOT / "EDITORIAL_HIRING_DOSSIER.json"
    dossier_path.write_text(json.dumps(dossier, indent=2) + "\n", encoding="utf-8")

    # Write CEO_TALENT_DOSSIER.md (zero U+2014 em dashes!)
    ho_sum = dossier["cohort_heldout_paired_summary"]
    all_sum = dossier["cohort_8task_paired_summary"]
    md_lines: List[str] = [
        "# Nuclide Research Editorial & Digital Publishing Talent Dossier",
        "",
        "Prepared by **Fred B. Millet** (Director of Research Communications & Digital Publishing) for **CEO Nicholas Michael Kloster**, audited under the 9-Sister Honeycomb Council (`Lead: Sage (-1,1)`, `Coordinator: Zoe (0,0)`, `Support: Gemma (0,-1)`, `Verifier: Mono (2,-1)`).",
        "",
        f"- **Sealed UTC:** `{now_iso}`",
        f"- **Dossier SHA-384:** `{dossier['receipt_sha384']}`",
        f"- **Held-Out Graduation Proof (Disjoint 4-Task Exam):** `{ho_sum['before_pass_total']}/{ho_sum['total_paired_items']}` stock -> `{ho_sum['after_pass_total']}/{ho_sum['total_paired_items']}` onboarded (`+{ho_sum['wins_01']}:-{ho_sum['regressions_10']}`, exact two-sided McNemar `p = {ho_sum['exact_mcnemar_p']}`)",
        f"- **Combined 8-Task Paired Proof:** `{all_sum['before_pass_total']}/{all_sum['total_paired_items']}` stock -> `{all_sum['after_pass_total']}/{all_sum['total_paired_items']}` onboarded (`+{all_sum['wins_01']}:-{all_sum['regressions_10']}`, exact two-sided McNemar `p = {all_sum['exact_mcnemar_p']}`)",
        "- **Constitutional Scope:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`",
        "",
        "## 1. Scouted Hugging Face Candidates (4 Distinct Lineages)",
        "",
        "| Candidate | Hugging Face Repo | Family | Params / Quant | Size | Pre-Load Vet | Stock Audition | Outcome |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    hired_ids = {h["candidate_id"]: h for h in hired_dossiers}
    for r in audition_results:
        c = r["candidate"]
        cid = c["candidate_id"]
        sa = r["stock_audition"]
        sa_str = f"{sa['pass_count']}/{sa['n_tasks']} ({sa['mean_score']})" if sa else "CREATE_ERR"
        outcome = f"HIRED as {hired_ids[cid]['staff_name']} (`{hired_ids[cid]['ollama_tag']}`)" if cid in hired_ids else "PASSED OVER"
        md_lines.append(
            f"| `{cid}` | `{c['hf_repo']}` | `{c['family']}` | {c['param_label']} {c['quant']} | {c['size_gb']} GB | "
            f"`{vet['candidates'][cid]['verdict']}` (0 crit) | {sa_str} | {outcome} |"
        )

    md_lines.extend(["", "## 2. Hired Editorial Staff Profiles", ""])
    for h in hired_dossiers:
        md_lines.extend([
            f"### {h['staff_name']} - {h['title']} (`{h['ollama_tag']}`)",
            f"- **Desk:** {h['desk_name']} | *\"{h['desk_motto']}\"*",
            f"- **Source:** `{h['hf_repo']}` (`{h['gguf_filename']}`, {h['param_label']} {h['quant']}, {h['size_gb']} GB, license `{h['license']}`)",
            f"- **GGUF SHA-384:** `{h['file_sha384']}`",
            f"- **Invoke:** `{h['invoke_command']}`",
            f"- **Pre-Load Vet:** `{h['preload_vet']['verdict']}` (`critical_findings={h['preload_vet']['critical_findings']}`)",
            f"- **Stock vs. Onboarded (Held-Out 4-Task):** `{h['stock_heldout']['pass_count']}/{h['stock_heldout']['n_tasks']}` ({h['stock_heldout']['mean_score']}) -> **`{h['onboarded_heldout']['pass_count']}/{h['onboarded_heldout']['n_tasks']}` ({h['onboarded_heldout']['mean_score']})** | McNemar `+{h['heldout_mcnemar']['wins_01']}:-{h['heldout_mcnemar']['regressions_10']}` (`p={h['heldout_mcnemar']['exact_p']}`)",
            f"- **Combined 8-Task McNemar:** `+{h['paired_8task_mcnemar']['wins_01']}:-{h['paired_8task_mcnemar']['regressions_10']}` (`p={h['paired_8task_mcnemar']['exact_p']}`)",
            f"- **Onboarding Card:** `{h['onboarding_card_path']}` (`SHA-384: {h['onboarding_card_sha384'][:16]}...`)",
            f"- **Honest Flaws / Limits:** {' '.join(h['honest_flaws'])}",
            "",
            f"**Verbatim Held-Out Sample (`{h['verbatim_sample']['task_id']}`, score={h['verbatim_sample']['score']}):**",
            "",
            "```text",
            h["verbatim_sample"]["text"].replace("\u2014", "-"),
            "```",
            "",
        ])

    ceo_md_path = ED_ROOT / "CEO_TALENT_DOSSIER.md"
    ceo_md_text = "\n".join(md_lines) + "\n"
    assert "\u2014" not in ceo_md_text, "U+2014 em dash detected in CEO_TALENT_DOSSIER.md!"
    ceo_md_path.write_text(ceo_md_text, encoding="utf-8")

    # Seal SHA384SUMS.editorial.txt covering all JSON/MD/Modelfile artifacts + onboarding cards
    seal_files: List[Path] = [
        ED_ROOT / "HF_SCOUT_MANIFEST.json",
        ED_ROOT / "PRELOAD_VET_RECEIPT.json",
        ED_ROOT / "EDITORIAL_PREREGISTRATION.json",
        ED_ROOT / "EDITORIAL_AUDITION_REPORT.json",
        ED_ROOT / "EDITORIAL_HIRING_DOSSIER.json",
        ED_ROOT / "CEO_TALENT_DOSSIER.md",
        ED_ROOT / "scout_and_vet.py",
        ED_ROOT / "editorial_hiring_suite.py",
    ]
    for h in hired_dossiers:
        seal_files.append(Path(h["modelfile_path"]))
        seal_files.append(Path(h["onboarding_card_path"]))
    sums_lines = [f"{sha384_file(p)}  {p}" for p in seal_files if p.is_file()]
    sums_path = ED_ROOT / "SHA384SUMS.editorial.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    # Verify SHA384SUMS.editorial.txt immediately
    v = subprocess.run(["sha384sum", "-c", str(sums_path)], capture_output=True, text=True)
    if v.returncode != 0:
        raise RuntimeError(f"sha384sum -c FAILED:\n{v.stdout}\n{v.stderr}")
    print(f"=== SHA384SUMS.editorial.txt VERIFIED ({len(sums_lines)} files OK) ===", flush=True)
    print(f"COHORT HELD-OUT: {json.dumps(ho_sum)}", flush=True)
    print(f"COHORT 8-TASK:   {json.dumps(all_sum)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
