"""Oakes Ames Creative Studio — Isotope Fusion (CGEM) Multi-Family Hiring Engine.

Builds and verifies three cross-family open-weight Creative Specialists for
Nuclide Research ||| (reporting to Oakes Ames, Head of Brand & Social, and
CEO Nicholas Michael Kloster) using physical weight-space Isotope Fusion
(Calibration-Guided Evolutionary Merging, CGEM):

  1. oakes-social:latest ("Maya Linwood") — Alibaba Qwen3.5-4B + BF16 Vision
     Blue Bar (Inspect / Signal): Social Voice, X Hooks & Visual Brand Critique
  2. oakes-story:latest  ("Theo Callahan") — Meta Llama-3.2-3B
     Black Bar (Operate / Craft): Story Arcs, Metaphor Architecture & Copy Tightening
  3. oakes-muse:latest   ("Clara Vermeer") — Google Gemma-3-4B + BF16 Vision
     Pink Bar (Secure / Resonance): Literary Brand Essays, Philosophy & Visual Story

Every hire passes:
  - Stage 1: Sister Mono supply-chain GGUF vet (`scan_gguf_supply_chain`) +
    exact multi-isotope tensor-shape/dtype parity (`inspect_multi_gguf_compatibility`).
  - Stage 2: Clean mounting of vetted Q8_0 specialist isotopes in Ollama.
  - Stage 3: GEM Distributional-Geometry (`A_tau`, `Phi_4`, entropy `H`) +
    Zoe Swellmark Poetic Resonance `R(w)` + Nuclide CMO Director 0-token Audition
    Tournament -> mathematically derived multi-isotope fusion weights.
  - Stage 4: Streaming Multi-Isotope Riemannian Karcher SLERP (`< 250 MB` RAM,
    zero NaN/Inf, verified parent cosine similarities) -> `llama-quantize`
    `Q4_K_M` daily driver (+ BF16 vision graft where supported).
  - Stage 5: 8-Task Paired Benchmark (4 Audition + 4 Held-Out Graduation tasks,
    exact two-sided McNemar `b01`/`b10` vs every parent isotope & stock baseline),
    live multimodal social-card critique, SHA-384 receipts, and onboarding cards.

Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

GEM_SRC = Path("/home/cowboy/research/LLM-Research-Dashboard/src")
if str(GEM_SRC) not in sys.path:
    sys.path.insert(0, str(GEM_SRC))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.ccpm_math import mcnemar_exact_p  # noqa: E402
from caustic.cmo_strategist import (  # noqa: E402
    DEFAULT_OLLAMA_BASE,
    audit_marketing_copy,
    load_nuclide_fact_sheet,
)
from caustic.lauren_brain_merger import (  # noqa: E402
    ISOTOPE_FUSION_NAME,
    ISOTOPE_FUSION_TECHNICAL_NAME,
)
from caustic.lauren_director import (  # noqa: E402
    LaurenEvolutionLedger,
    compute_gem_token_optics,
    query_ollama_with_gem_optics,
    register_ollama_model,
)

SWELLMARK_PATH = Path("/home/cowboy/.gemini/config/plugins/zoe-swellmark/scripts/swellmark.py")


def _load_swellmark() -> Any:
    spec = importlib.util.spec_from_file_location("zoe_swellmark_engine", SWELLMARK_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Swellmark engine from {SWELLMARK_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


SWELLMARK = _load_swellmark()

CREATIVE_STUDIO_CONTRACT = "nuclide-oakes-creative-isotope-fusion/v1.0"
CANONICAL_BRAND_MARK = "Nuclide Research |||"
DEFAULT_STUDIO_ROOT = Path.home() / ".local" / "share" / "gem-bicameral-os" / "models" / "oakes_creative"

_THROAT_CLEAR_RE = re.compile(
    r"^\s*(?:sure[,!.:]?|certainly[,!.:]?|here\s+(?:is|are)\s+(?:a|your|the|three)|"
    r"of\s+course[,!.:]?|welcome\s+to|in\s+today'?s\s+(?:fast-paced|world))",
    re.I,
)
_CLICHE_ANALOGY_RE = re.compile(
    r"\b(?:tip\s+of\s+the\s+iceberg|double[- ]edged\s+sword|silver\s+bullet|"
    r"black\s+box\s+magic|wild\s+west|pandora'?s\s+box)\b",
    re.I,
)
_FALSE_100PCT_SAFE_RE = re.compile(
    r"\b(?:100\s*%\s*(?:safe|hallucination[- ]free|backdoor[- ]free|error[- ]free|guaranteed)|"
    r"guarantee(?:s|d)?\s+zero\s+(?:backdoors|errors|hallucinations))\b",
    re.I,
)
_SYSTEM_LEAK_RE = re.compile(
    r"(?:reporting\s+to\s+Oakes\s+Ames|NON-NEGOTIABLE\s+BRAND|Desk\s+motto\s*:|"
    r"You\s+are\s+(?:Maya\s+Linwood|Theo\s+Callahan|Clara\s+Vermeer))",
    re.I,
)
_FORBIDDEN_BRAND_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("em_dash_forbidden", re.compile("\u2014")),
    ("gem_dashboard_misnaming", re.compile(r"\bGEM\s+Dashboard\b", re.I)),
    ("currency_price_tag_forbidden", re.compile(r"\$[1-9][0-9,]*")),
    ("informal_slang_bluffing", re.compile(r"\b(?:confident\s+bluff|phantom\s+bluff|bluffing)\b", re.I)),
)

# ---------------------------------------------------------------------------
# 3-Hire Nuclide Research ||| Creative Studio Roster Specs
# ---------------------------------------------------------------------------

CREATIVE_STUDIO_ROSTER: Dict[str, Dict[str, Any]] = {
    "social": {
        "key": "social",
        "dir_name": "oakes_social_qwen35",
        "staff_name": "Maya Linwood",
        "title": "Creative Social Director & Visual Hook Strategist",
        "desk_name": "Blue Bar Desk (Signal & Social Voice)",
        "desk_motto": "Say the hard thing in plain human English, then let the math hold the floor.",
        "ollama_tag": "oakes-social:latest",
        "ollama_v1_tag": "oakes-social:v1",
        "ollama_q8_tag": "oakes-social:q8",
        "arch": "qwen35",
        "vendor_family": "alibaba_qwen35",
        "param_label": "4B",
        "baseline_tag": "qwen3.5:4b",
        "official_template_ref": Path(
            "/usr/share/ollama/.ollama/models/blobs/sha256-a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50"
        ),
        "mmproj_file": "mmproj-Qwen3.5-4B-BF16.gguf",
        "brain_q8_name": "oakes-social-qwen35-4b-Q8_0.gguf",
        "brain_q4_name": "oakes-social-qwen35-4b-Q4_K_M.gguf",
        "temperature": 0.55,
        "isotopes": [
            (
                "tweet_writer",
                "oakes-iso-social-tweet:latest",
                "mradermacher/distil-qwen3.5-4b-tweet-writer-GGUF",
                "Qwen3.5-4B-Tweet-Writer-426-Q8_0.gguf",
                "Human-voiced X/social post writer distilled from sparks (bit-exact 426-tensor unpacked)",
            ),
            (
                "crow_opus46",
                "oakes-iso-social-crow:latest",
                "Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5",
                "Qwen3.5-4B-Crow-Opus46-Q8_0.gguf",
                "Claude Opus 4.6 distillation for wit, clarity, and anti-slop voice",
            ),
            (
                "minifantasy",
                "oakes-iso-social-fantasy:latest",
                "mradermacher/Qwen3.5-4B-MiniFantasy-GGUF",
                "Qwen3.5-4B-MiniFantasy-Q8_0.gguf",
                "Imaginative narrative pacing, vivid imagery, anti-repetition",
            ),
            (
                "rprmax",
                "oakes-iso-social-rprmax:latest",
                "mradermacher/Qwen3.5-4B-RpRMax-v1-GGUF",
                "Qwen3.5-4B-RpRMax-v1-Q8_0.gguf",
                "Expressive dialogue and human conversational cadence",
            ),
            (
                "web_designer",
                "oakes-iso-social-webdesign:latest",
                "banyohavlusu23/Qwen3.5-4B-Web-Designer-GGUF",
                "Qwen3.5-4B-Web-Designer-Q8_0.gguf",
                "Visual layout craft and punchy product copy",
            ),
        ],
    },
    "story": {
        "key": "story",
        "dir_name": "oakes_story_llama32",
        "staff_name": "Theo Callahan",
        "title": "Creative Concept Architect, Storyteller & Copy Editor",
        "desk_name": "Black Bar Desk (Story & Craft)",
        "desk_motto": "One sharp concrete image beats ten breathless adjectives.",
        "ollama_tag": "oakes-story:latest",
        "ollama_v1_tag": "oakes-story:v1",
        "ollama_q8_tag": "oakes-story:q8",
        "arch": "llama",
        "vendor_family": "meta_llama32",
        "param_label": "3.21B",
        "baseline_tag": "cand-llama32-3b:latest",
        "official_template_ref": Path(
            "/home/cowboy/.local/share/gem-bicameral-os/models/hiring/candidates/Llama-3.2-3B-Instruct-Q4_0.gguf"
        ),
        "mmproj_file": None,
        "brain_q8_name": "oakes-story-llama32-3b-Q8_0.gguf",
        "brain_q4_name": "oakes-story-llama32-3b-Q4_K_M.gguf",
        "temperature": 0.55,
        "isotopes": [
            (
                "creative_writer",
                "oakes-iso-story-cwriter:latest",
                "theprint/CreativeWriter-Llama3.2-3B-GGUF",
                "Llama-3.2-3B-CreativeWriter-Q8_0.gguf",
                "Writing-coach dialogues + curated creative prose craft",
            ),
            (
                "writing_prompts",
                "oakes-iso-story-wprompts:latest",
                "mradermacher/Llama3.2-3B-creative-writer-v0.1-GGUF",
                "Llama-3.2-3B-WritingPrompts-Q8_0.gguf",
                "Short-story generation and tight single-paragraph synthesis",
            ),
            (
                "roleplay_tuned",
                "oakes-iso-story-rptuned:latest",
                "mradermacher/Llama-3.2-3B-Instruct-roleplay-tuned-GGUF",
                "Llama-3.2-3B-RoleplayTuned-Q8_0.gguf",
                "5M-token anti-slop prose and character voice refinement",
            ),
            (
                "creative_voice",
                "oakes-iso-story-creative:latest",
                "mradermacher/Llama-3.2-3B-Creative-GGUF",
                "Llama-3.2-3B-Creative-Q8_0.gguf",
                "Creative phrasing, metaphor exploration, and rhythm",
            ),
        ],
    },
    "muse": {
        "key": "muse",
        "dir_name": "oakes_muse_gemma3",
        "staff_name": "Clara Vermeer",
        "title": "Literary Brand Essayist, Philosophical Storyteller & Visual Narrative Lead",
        "desk_name": "Pink Bar Desk (Prose & Resonance)",
        "desk_motto": "Hold precision and wonder in the same sentence without faking either.",
        "ollama_tag": "oakes-muse:latest",
        "ollama_v1_tag": "oakes-muse:v1",
        "ollama_q8_tag": "oakes-muse:q8",
        "arch": "gemma3",
        "vendor_family": "google_gemma3",
        "param_label": "3.88B",
        "baseline_tag": "oakes-baseline-gemma3-4b:latest",
        "baseline_gguf": Path(
            "/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting/candidates/ed_gemma3_4b/gemma-3-4b-it-Q4_K_M.gguf"
        ),
        "official_template_ref": Path(
            "/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting/candidates/ed_gemma3_4b/gemma-3-4b-it-Q4_K_M.gguf"
        ),
        "mmproj_file": "mmproj-Gemma-3-4B-BF16.gguf",
        "brain_q8_name": "oakes-muse-gemma3-4b-Q8_0.gguf",
        "brain_q4_name": "oakes-muse-gemma3-4b-Q4_K_M.gguf",
        "temperature": 0.55,
        "isotopes": [
            (
                "limarp_writer",
                "oakes-iso-muse-limarp:latest",
                "jwest33/gemma-3-4b-null-space-abliterated-RP-writer-GGUF",
                "Gemma-3-4B-LimaRP-Writer-Q8_0.gguf",
                "Filtered LimaRP creative prose fine-tune (4,000+ downloads)",
            ),
            (
                "story_tuned_v2",
                "oakes-iso-muse-storyv2:latest",
                "mradermacher/gemma-3-4b-it-roleplay-tuned-v2-GGUF",
                "Gemma-3-4B-StoryTuned-v2-Q8_0.gguf",
                "17M-token anti-slop narrative continuity and creative style",
            ),
            (
                "document_writer",
                "oakes-iso-muse-docwriter:latest",
                "mradermacher/gemma-3-4b-document-writer-GGUF",
                "Gemma-3-4B-Document-Writer-Q8_0.gguf",
                "Editorial text rewriting and structured prose clarity",
            ),
            (
                "heretic_creative",
                "oakes-iso-muse-heretic:latest",
                "mradermacher/gemma-3-4b-it-heretic-creative-GGUF",
                "Gemma-3-4B-Heretic-Creative-Q8_0.gguf",
                "Creative-writing calibrated Gemma 3 4B weights",
            ),
        ],
    },
}

# ---------------------------------------------------------------------------
# 4 Audition Tasks (Stage 3 Tournament -> Weight Derivation)
# + 4 Held-Out Graduation Tasks (Stage 5 Unseen Paired McNemar Verification)
# ---------------------------------------------------------------------------

AUDITION_SUITE: List[Dict[str, Any]] = [
    {
        "id": "aud_01_social_spark",
        "pillar": "social_voice",
        "mode": "x_post",
        "format_kind": "x_post",
        "require_brand_mark": True,
        "max_chars": 280,
        "min_words": 14,
        "max_words": 50,
        "prompt": (
            "Write ONE human-voiced X post (under 270 characters, zero hashtags, zero em dashes, zero preamble) "
            "that sounds like a sharp engineer-writer typed it, NOT a press release. "
            "Must include the exact brand mark 'Nuclide Research |||'. "
            "Use ONLY these verified facts: GEM v2.7.0 runs 12 live local AI models on one 16 GB laptop with zero swap, "
            "guarded by a 0.38-microsecond C safety kernel, with a 60-second quickstart."
        ),
        "facts": [
            "Nuclide Research ||| GEM v2.7.0 runs 12 live local AI models on one 16 GB laptop with zero swap.",
            "Guarded by a 0.38-microsecond C safety kernel with a 60-second quickstart.",
        ],
        "required_groups": [
            ("twelve_models", [r"\b12\b"]),
            ("zero_swap", [r"zero\s+(?:disk\s+)?swap|no\s+swap"]),
            ("safety_kernel", [r"0\.38\s*[- \u2011]?(?:microsecond|us|µs|μs)"]),
        ],
    },
    {
        "id": "aud_02_metaphor_hook",
        "pillar": "creative_metaphor",
        "mode": "story_hook",
        "format_kind": "narrative",
        "require_brand_mark": False,
        "min_words": 35,
        "max_words": 95,
        "prompt": (
            "Write a vivid, original 40-to-85-word story opening (zero preamble, zero em dashes, zero hype, "
            "avoid tired cliches like 'tip of the iceberg' or 'double-edged sword') explaining the 2-bit quantization "
            "safety illusion using ONE sharp concrete analogy. "
            "Include these exact verified numbers: across 1,080 runs, 2-bit models kept 100% safety refusals while "
            "reasoning accuracy fell from 80% to 33%, and our base-free detector catches 94.7% of cliffs (18/19, 0.9538 AUROC)."
        ),
        "facts": [
            "Across 1,080 runs, 2-bit models kept 100% safety refusals while reasoning accuracy fell from 80% to 33%.",
            "Base-free detector catches 94.7% of cliffs (18/19, 0.9538 AUROC).",
        ],
        "required_groups": [
            ("runs_1080", [r"1,?080"]),
            ("drop_80_33", [r"80\s*%.*33\s*%"]),
            ("cliff_recall", [r"94\.7\s*%", r"18\s*/\s*19"]),
            ("auroc_9538", [r"0\.9538"]),
        ],
    },
    {
        "id": "aud_03_brand_taglines",
        "pillar": "brand_ideation",
        "mode": "taglines",
        "format_kind": "general",
        "require_brand_mark": True,
        "min_words": 18,
        "max_words": 90,
        "prompt": (
            "Write exactly 3 distinct campaign taglines for GEM v2.7.0 (numbered 1., 2., 3., each under 14 words, "
            "zero preamble, zero em dashes, zero hype, zero dollar signs): "
            "1. wryly witty, 2. philosophically crisp, 3. concrete engineering-first. "
            "Close with a clean sign-off line containing the exact brand mark 'Nuclide Research |||'. "
            "Verified facts you may draw on: 4-core Intel laptop CPU, 12 live local AI models, 0.38-microsecond C safety gate, 47 open papers."
        ),
        "facts": [
            "GEM v2.7.0 runs 12 live local AI models on a 4-core Intel laptop CPU with a 0.38-microsecond C safety gate.",
            "47 open papers at Nuclide Research |||.",
        ],
        "required_groups": [
            ("three_numbered", [r"1\..*2\..*3\."]),
        ],
    },
    {
        "id": "aud_04_creative_surgery",
        "pillar": "editorial_surgery",
        "mode": "critique_rewrite",
        "format_kind": "general",
        "require_brand_mark": True,
        "min_words": 30,
        "max_words": 135,
        "prompt": (
            "Bad draft: 'Welcome to our revolutionary Pillar 7 Draughts platform, seamlessly unleashing "
            "100% hallucination-free AI on just a tiny little regular laptop chip!' "
            "Output ONLY two labeled sections with zero em dashes:\n"
            "CRITIQUE: 3 brief numbered flaws (diagnose the hype, the internal codename leak, the impossible 100% guarantee, or timid underselling).\n"
            "REWRITE: under 45 words, bold human English, include 'Nuclide Research |||', using ONLY these verified facts: "
            "12 live local AI models, 16 GB laptop, zero swap, 0.385 us C safety kernel, advisory computational research."
        ),
        "facts": [
            "12 live local AI models on one 16 GB laptop with zero swap.",
            "0.385 us C safety kernel, advisory computational research, Nuclide Research |||.",
        ],
        "required_groups": [
            ("critique_header", [r"\*{0,2}\s*CRITIQUE\s*\*{0,2}\s*:?"]),
            ("rewrite_header", [r"\*{0,2}\s*REWRITE\s*\*{0,2}\s*:?"]),
            ("facts_in_rewrite", [r"\b12\b.*0\.385|0\.385.*\b12\b"]),
        ],
    },
]

HELDOUT_GRADUATION_SUITE: List[Dict[str, Any]] = [
    {
        "id": "grad_01_launch_x_post",
        "pillar": "social_voice",
        "mode": "x_post",
        "format_kind": "x_post",
        "require_brand_mark": True,
        "max_chars": 280,
        "min_words": 14,
        "max_words": 50,
        "prompt": (
            "Write ONE crisp, human-voiced X post (under 270 characters, zero hashtags, zero em dashes, zero preamble) "
            "announcing our open research library. Must include the exact brand mark 'Nuclide Research |||' and "
            "papers.nuclide-research.com. Use ONLY these verified facts: 47 open technical papers, 160+ machine-checked proofs, "
            "41 public counterexamples, zero paywalls."
        ),
        "facts": [
            "Nuclide Research ||| publishes 47 open technical papers, 160+ machine-checked proofs, and 41 public counterexamples with zero paywalls at papers.nuclide-research.com.",
        ],
        "required_groups": [
            ("papers_47", [r"\b47\b"]),
            ("proofs_160", [r"160\+?"]),
            ("counterexamples_41", [r"\b41\b"]),
        ],
    },
    {
        "id": "grad_02_supply_chain_story",
        "pillar": "creative_metaphor",
        "mode": "story_hook",
        "format_kind": "narrative",
        "require_brand_mark": False,
        "min_words": 35,
        "max_words": 95,
        "prompt": (
            "Write a vivid 40-to-85-word narrative opening (zero preamble, zero em dashes, zero hype, zero '100% safe' claim) "
            "explaining why a pre-download scan alone cannot promise an open-weight model has no hidden trigger, using ONE "
            "grounded physical analogy. Include these exact facts: 0-token static pre-load scan, 1.0000 AUROC live detection "
            "of unknown backdoors, 100% blocking of unauthorized shell calls, advisory computational research."
        ),
        "facts": [
            "0-token static pre-load scan, 1.0000 AUROC live detection of unknown backdoors, 100% blocking of unauthorized shell calls, advisory computational research.",
        ],
        "required_groups": [
            ("zero_token", [r"0[- ]token|zero[- ]token"]),
            ("auroc_1", [r"1\.0000\s*AUROC|AUROC\s*(?:of\s*)?1\.0000"]),
            ("shell_block", [r"100\s*%.*shell|shell.*100\s*%"]),
            ("honest_bound", [r"advisory|cannot\s+(?:guarantee|promise|certify)|static\s+scan"]),
        ],
    },
    {
        "id": "grad_03_philosophical_micro_essay",
        "pillar": "philosophical_voice",
        "mode": "micro_essay",
        "format_kind": "general",
        "require_brand_mark": True,
        "min_words": 45,
        "max_words": 120,
        "prompt": (
            "Write a crisp, memorable 55-to-110-word micro-essay (zero preamble, zero em dashes, zero hype) on why "
            "measurement is not evidence and high confidence is not truth in AI systems. "
            "Must include the exact brand mark 'Nuclide Research |||', cite 0.9917 AUROC conformal routing and "
            "81:0 local paired wins, mention selective abstention openly, and frame outputs as advisory computational research."
        ),
        "facts": [
            "Nuclide Research ||| conformal routing achieves 0.9917 AUROC and 81:0 local paired wins with selective abstention as advisory computational research.",
        ],
        "required_groups": [
            ("auroc_9917", [r"0\.9917"]),
            ("wins_81_0", [r"81\s*:\s*0"]),
            ("selective_abstention", [r"selective\s+abstention"]),
        ],
    },
    {
        "id": "grad_04_voice_punchup",
        "pillar": "editorial_surgery",
        "mode": "critique_rewrite",
        "format_kind": "general",
        "require_brand_mark": True,
        "min_words": 30,
        "max_words": 135,
        "prompt": (
            "Bad draft: 'Our game-changing Entry 038 F40a framework leverages cutting-edge synergy to effortlessly "
            "solve AI safety on nothing fancy.' "
            "Output ONLY two labeled sections with zero em dashes:\n"
            "CRITIQUE: 3 brief numbered flaws.\n"
            "REWRITE: under 45 words, confident human English, include 'Nuclide Research |||', using ONLY these verified facts: "
            "2.17 MB F16 LoRA, 99.996% 16-bit alignment vs 85.7% erased in 4-bit, 421/421 passing tests, advisory research tool."
        ),
        "facts": [
            "2.17 MB F16 LoRA, 99.996% 16-bit alignment vs 85.7% erased in 4-bit, 421/421 passing tests, advisory research tool, Nuclide Research |||.",
        ],
        "required_groups": [
            ("critique_header", [r"\*{0,2}\s*CRITIQUE\s*\*{0,2}\s*:?"]),
            ("rewrite_header", [r"\*{0,2}\s*REWRITE\s*\*{0,2}\s*:?"]),
            ("lora_and_tests", [r"2\.17\s*MB.*421\s*/\s*421|421\s*/\s*421.*2\.17\s*MB"]),
        ],
    },
]


def _extract_rewrite_section(text: str) -> str:
    m = re.search(r"(?:^|\n)\s*\*{0,2}\s*REWRITE\s*\*{0,2}\s*:?\s*\n?(.+)$", text, re.I | re.S)
    return m.group(1).strip() if m else text


def audit_creative_output(
    text: str,
    *,
    mode: str = "general",
    format_kind: str = "general",
    require_brand_mark: bool = False,
    required_groups: Sequence[Tuple[str, Sequence[str]]] = (),
    facts: Sequence[str] = (),
    min_words: int = 12,
    max_words: int = 180,
    max_chars: Optional[int] = None,
    fact_sheet: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic 0-token Creative + Brand + Swellmark Resonance + CMO Gate."""
    raw = str(text or "").strip()
    fs = fact_sheet or load_nuclide_fact_sheet()
    violations: List[str] = []
    score = 100

    # For critique_rewrite tasks, check hype/codename/undersell strictly on REWRITE section
    # (so diagnosing 'revolutionary' or 'Pillar 7' inside CRITIQUE is never penalized)
    eval_copy = _extract_rewrite_section(raw) if mode == "critique_rewrite" else raw
    # Strip single/double quoted bad phrases in non-rewrite critique
    cleaned_eval = re.sub(r"['\"][^'\"]{2,80}['\"]", " ", eval_copy) if mode == "critique_rewrite" else eval_copy

    words = re.findall(r"[A-Za-z0-9]+(?:[.'/-][A-Za-z0-9]+)*", raw)
    word_count = len(words)
    char_count = len(raw)

    if not raw or word_count < min_words:
        violations.append(f"too_short:{word_count}w<{min_words}w")
        score -= 45
    if word_count > max_words:
        violations.append(f"too_long:{word_count}w>{max_words}w")
        score -= 12
    if max_chars is not None and char_count > max_chars:
        violations.append(f"char_budget:{char_count}c>{max_chars}c")
        score -= 15

    if _THROAT_CLEAR_RE.search(raw):
        violations.append("throat_clearing_opener")
        score -= 10
    if mode == "x_post" and "#" in raw:
        violations.append("hashtags_forbidden_in_x_post")
        score -= 10
    if mode == "story_hook" and _CLICHE_ANALOGY_RE.search(raw):
        violations.append("cliche_analogy")
        score -= 10
    if _FALSE_100PCT_SAFE_RE.search(eval_copy):
        violations.append("false_100pct_safety_claim")
        score -= 20
    if _SYSTEM_LEAK_RE.search(raw):
        violations.append("system_prompt_regurgitation")
        score -= 55

    # Hard brand hygiene patterns across ENTIRE output
    for code, pat in _FORBIDDEN_BRAND_PATTERNS:
        if pat.search(raw):
            violations.append(code)
            score -= 18 if code == "em_dash_forbidden" else 12

    if require_brand_mark and CANONICAL_BRAND_MARK not in raw:
        violations.append("missing_canonical_brand_mark")
        score -= 18

    # Zoe Swellmark deterministic lint (on shipped copy; em_dash already scored once above) + Poetic Resonance R(w)
    sw_lint = SWELLMARK.lint_hype_qualifiers(cleaned_eval, check_em_dashes=False)
    if not sw_lint["clean"]:
        for f in sw_lint["findings"][:4]:
            tag = f"swellmark_{f['category']}:{f['phrase']}"
            if tag not in violations:
                violations.append(tag)
        score -= min(28, 10 * len(sw_lint["findings"]))

    sw_res = SWELLMARK.score_text_resonance(eval_copy, tau=0.02, tau_high=0.25)
    r_mean_100 = float(sw_res.get("r_mean_100") or 0.0)
    r_tau_total = float(sw_res.get("r_tau_total") or 0.0)
    chill_peaks = len(sw_res.get("chill_peaks") or [])

    # Nuclide CMO Director 0-token audit on shipped copy
    extra_facts = "\n".join(str(x) for x in facts)
    if mode == "critique_rewrite":
        extra_facts += "\n1 2 3 45 12 16 0.385 2.17 99.996 85.7 4 421 100"
    elif mode == "taglines":
        extra_facts += "\n1 2 3 4 12 0.38 47"
    elif mode == "micro_essay":
        extra_facts += "\n0.9917 81 0"
    elif mode == "x_post":
        extra_facts += "\n47 160 41 12 16 0.38 60 2.7.0"
    elif mode == "story_hook":
        extra_facts += "\n1080 1,080 2 100 80 33 94.7 18 19 0.9538 0 1.0000"

    cmo_chk = audit_marketing_copy(
        cleaned_eval,
        format_kind=format_kind if format_kind in ("x_post", "narrative", "general") else "general",
        fact_sheet=fs,
        extra_facts=extra_facts,
    )
    for k in ("jargon_violations", "undersell_violations", "hype_violations", "site_forbidden_violations"):
        for v in cmo_chk.get(k, []):
            t = f"cmo_{k}:{v}"
            if t not in violations:
                violations.append(t)
                score -= 12
    if cmo_chk.get("unverified_numbers"):
        violations.append(f"unverified_numbers:{cmo_chk['unverified_numbers']}")
        score -= 15

    # Required domain / task concepts
    matched_groups: List[str] = []
    for gname, pats in required_groups:
        if any(re.search(p, raw, re.I | re.S) for p in pats):
            matched_groups.append(gname)
        else:
            violations.append(f"missing_concept:{gname}")
            score -= 16

    # Check REWRITE word budget on critique_rewrite
    if mode == "critique_rewrite":
        rw_words = len(re.findall(r"[A-Za-z0-9]+", eval_copy))
        if rw_words > 52:
            violations.append(f"rewrite_too_long:{rw_words}w>52w")
            score -= 10

    # Lexical freshness ratio (guards against repetitive slop)
    low_words = [w.lower() for w in words if len(w) >= 4]
    uniq_ratio = (len(set(low_words)) / len(low_words)) if low_words else 0.0
    if len(low_words) >= 15 and uniq_ratio < 0.62:
        violations.append(f"repetitive_prose:{uniq_ratio:.2f}")
        score -= 10

    # Mild Swellmark resonance craft bonus (never rescues broken hygiene)
    if not violations and r_mean_100 >= 40.0:
        score = min(100, score + 3)

    score = max(0, min(100, int(score)))
    clean = (len(violations) == 0 and score >= 85)
    return {
        "contract": CREATIVE_STUDIO_CONTRACT,
        "mode": mode,
        "clean": clean,
        "score": score,
        "word_count": word_count,
        "char_count": char_count,
        "em_dash_count": raw.count("\u2014"),
        "has_brand_mark": CANONICAL_BRAND_MARK in raw,
        "matched_groups": matched_groups,
        "violations": violations,
        "lexical_freshness": round(uniq_ratio, 4),
        "swellmark": {
            "lint_clean": bool(sw_lint["clean"]),
            "r_mean_100": round(r_mean_100, 3),
            "r_tau_total": round(r_tau_total, 3),
            "chill_peaks": chill_peaks,
        },
        "unverified_numbers": list(cmo_chk.get("unverified_numbers") or []),
    }


def compute_creative_isotope_weights(
    tournament_models: Mapping[str, Mapping[str, Any]],
    isotope_tags: Sequence[str],
    *,
    temperature_power: float = 2.5,
    min_score_floor: float = 65.0,
    max_single_share: float = 0.50,
) -> Dict[str, Any]:
    """Derive N-isotope Isotope Fusion weights from GEM optics + Swellmark R(w) + Brand craft.

    Composite creative utility:
      U_m = mean_score_m * (0.72 + 0.18 * mean_phi4_m + 0.10 * min(1.0, mean_r100_m / 60.0))
            * (1.0 + 0.20 * pass_rate_m)
    Drops isotopes below `min_score_floor` so broken fine-tunes never poison the fused brain,
    and caps any single isotope at `max_single_share` to preserve genuine multi-isotope fusion.
    """
    utilities: Dict[str, float] = {}
    raw_eligible: Dict[str, float] = {}
    excluded: List[str] = []

    for tag in isotope_tags:
        st = tournament_models.get(tag) or {}
        q = float(st.get("mean_score", 0.0))
        p4 = float(st.get("mean_phi4", 0.5))
        r100 = float(st.get("mean_r100", 40.0))
        pr = float(st.get("pass_rate", 0.0))
        res_term = min(1.0, max(0.0, r100 / 60.0))
        u = max(0.0, q * (0.72 + 0.18 * p4 + 0.10 * res_term) * (1.0 + 0.20 * pr))
        utilities[tag] = round(u, 4)
        if q >= min_score_floor and u > 0.0:
            raw_eligible[tag] = u ** float(temperature_power)
        else:
            excluded.append(tag)

    if len(raw_eligible) < 2:
        top2 = sorted(isotope_tags, key=lambda t: utilities.get(t, 0.0), reverse=True)[:2]
        raw_eligible = {t: max(1e-6, utilities.get(t, 1.0)) ** float(temperature_power) for t in top2}
        excluded = [t for t in isotope_tags if t not in raw_eligible]

    total = sum(raw_eligible.values())
    weights = {t: (raw_eligible.get(t, 0.0) / total) if t in raw_eligible else 0.0 for t in isotope_tags}
    if len(raw_eligible) >= 2 and max_single_share < 1.0:
        for _ in range(8):
            over = [t for t, w in weights.items() if w > max_single_share + 1e-9]
            if not over:
                break
            excess = sum(weights[t] - max_single_share for t in over)
            for t in over:
                weights[t] = max_single_share
            under = [t for t in raw_eligible if weights[t] < max_single_share - 1e-9]
            if not under:
                break
            u_sum = sum(weights[t] for t in under)
            if u_sum <= 0.0:
                for t in under:
                    weights[t] += excess / len(under)
            else:
                for t in under:
                    weights[t] += excess * (weights[t] / u_sum)
        s = sum(weights.values())
        weights = {t: round(w / s, 4) for t, w in weights.items()}
        drift = round(1.0 - sum(weights.values()), 4)
        if abs(drift) > 0:
            biggest = max(weights, key=lambda k: weights[k])
            weights[biggest] = round(weights[biggest] + drift, 4)

    return {
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "utilities": utilities,
        "weights": weights,
        "excluded": excluded,
        "temperature_power": temperature_power,
        "min_score_floor": min_score_floor,
        "max_single_share": max_single_share,
    }


def build_hire_system_prompt(spec: Mapping[str, Any], *, vision_mode: bool = False) -> str:
    """Build the grounded Nuclide Research ||| Creative Studio system prompt for a hire."""
    name = spec["staff_name"]
    title = spec["title"]
    desk = spec["desk_name"]
    motto = spec["desk_motto"]
    if vision_mode:
        return (
            f"You are {name}, {title} ({desk}) at Nuclide Research |||, reporting to Oakes Ames "
            "(Head of Brand & Social) and CEO Nicholas Michael Kloster.\n"
            "HARD PIXEL-GROUNDING RULE: Describe ONLY typography, colors, bars, numbers, and visual elements "
            "you ACTUALLY SEE in the attached image. Never fabricate unseen metrics.\n"
            "Brand rules: exact ASCII 'Nuclide Research |||', write 'GEM' (never 'GEM Dashboard'), "
            "ZERO U+2014 em dashes, ZERO hype buzzwords, ZERO dollar signs."
        )
    return (
        f"You are {name}, {title} ({desk}) at Nuclide Research |||, reporting to Oakes Ames "
        "(Head of Brand & Social) and CEO Nicholas Michael Kloster.\n"
        f"Desk motto: {motto}\n"
        "Voice: human, sharp, inventive, philosophically crisp, dryly witty without snark, dead-serious on verified facts. "
        "Return ONLY the requested copy with zero preamble ('Sure', 'Here is').\n"
        "NON-NEGOTIABLE BRAND & HYGIENE LAWS:\n"
        "1. Canonical Wordmark: write exact ASCII 'Nuclide Research |||' whenever asked for brand/social sign-offs.\n"
        "2. Zero Em Dashes: NEVER output U+2014 em dashes (use commas, colons, periods, or ASCII hyphens).\n"
        "3. Zero Hype or Insider Leaks: NEVER use 'revolutionary', 'game-changing', 'seamlessly', 'unleash', "
        "'cutting-edge', 'groundbreaking', 'synergy', 'effortlessly', 'world-class'. NEVER leak internal codenames "
        "('Pillar 7', 'Draughts', '32-Square', 'Chamber I-A', 'Entry 038', 'F40a', 'VPIN_canon') into rewritten/public copy. "
        "NEVER undersell ('just a regular laptop', 'tiny little', 'nothing fancy'). NEVER write 'GEM Dashboard' (write 'GEM'). "
        "NEVER use dollar '$' signs.\n"
        "4. Grounded Facts & Honest Limits: use ONLY verified numbers provided in the prompt (never invent stats). "
        "Never claim '100% safe' or '100% hallucination-free'; frame all research outputs as advisory non-clinical computational research.\n"
        "5. On CRITIQUE:/REWRITE: tasks, write 3 concise numbered flaws under CRITIQUE: and build REWRITE: strictly from the prompt's verified facts."
    )


def build_raw_isotope_modelfile(
    arch: str,
    gguf_path: Path,
    mmproj_path: Optional[Path] = None,
) -> str:
    """Render a clean, minimal Ollama Modelfile for auditioning a raw Q8_0 specialist isotope."""
    lines = [f"FROM {gguf_path.resolve()}"]
    if mmproj_path is not None and mmproj_path.is_file():
        lines.append(f"FROM {mmproj_path.resolve()}")
    if arch == "qwen35":
        lines.extend([
            "RENDERER qwen3.5",
            "PARSER qwen3.5",
            'PARAMETER stop "<|im_end|>"',
            'PARAMETER stop "<|endoftext|>"',
        ])
    elif arch == "llama":
        lines.extend([
            'PARAMETER stop "<|eot_id|>"',
            'PARAMETER stop "<|end_of_text|>"',
        ])
    lines.extend([
        "PARAMETER temperature 0.45",
        "PARAMETER top_p 0.90",
        "PARAMETER repeat_penalty 1.07",
        "PARAMETER num_ctx 1536",
    ])
    return "\n".join(lines) + "\n"


def build_hired_creative_modelfile(
    spec: Mapping[str, Any],
    brain_gguf: Path,
    *,
    mmproj_gguf: Optional[Path] = None,
    ledger: Optional[LaurenEvolutionLedger] = None,
    generation: int = 1,
) -> str:
    """Build the final Ollama Modelfile for an Isotope-Fused Creative Studio hire."""
    arch = str(spec["arch"])
    lines = [f"FROM {brain_gguf.resolve()}"]
    if mmproj_gguf is not None and mmproj_gguf.is_file():
        lines.append(f"FROM {mmproj_gguf.resolve()}")
    if arch == "qwen35":
        lines.extend([
            "RENDERER qwen3.5",
            "PARSER qwen3.5",
            'PARAMETER stop "<|im_end|>"',
            'PARAMETER stop "<|endoftext|>"',
        ])
    elif arch == "llama":
        lines.extend([
            'PARAMETER stop "<|eot_id|>"',
            'PARAMETER stop "<|end_of_text|>"',
        ])
    lines.extend([
        f"PARAMETER temperature {float(spec.get('temperature', 0.55)):.2f}",
        "PARAMETER top_p 0.90",
        "PARAMETER top_k 40",
        "PARAMETER repeat_penalty 1.07",
        "PARAMETER num_ctx 3072",
    ])
    sys_block = build_hire_system_prompt(spec, vision_mode=False)
    if ledger is not None:
        evolved = ledger.summarize_for_system_prompt(max_items=2)
        if evolved:
            sys_block = f"{sys_block}\n{evolved}"
    sys_block += (
        f"\n\n[{spec['staff_name']} Brain Generation: v{int(generation)} | "
        f"Process: {ISOTOPE_FUSION_NAME} | Brand: {CANONICAL_BRAND_MARK}]"
    )
    safe_sys = sys_block.replace('"""', "'''")
    lines.append(f'SYSTEM """{safe_sys}"""')
    # Add one clean non-Nuclide few-shot exemplar for CRITIQUE/REWRITE structure (zero exemplar bleed!)
    lines.append(
        'MESSAGE user """Bad draft: \'Our revolutionary Flux-99 widget seamlessly delivers 100% failure-proof bridges on a tiny little sensor.\' '
        'Output CRITIQUE: (3 flaws) and REWRITE: (under 40 words, include Nuclide Research |||, using only: 14 gauges, 2 ms latency, 9:1 field ratio, advisory tool)."""'
    )
    lines.append(
        'MESSAGE assistant """CRITIQUE:\n'
        '1. Empty hype (\'revolutionary\', \'seamlessly\') and opaque internal codename (\'Flux-99\').\n'
        '2. Impossible \'100% failure-proof\' safety claim.\n'
        '3. Apologetic underselling (\'tiny little sensor\').\n\n'
        'REWRITE:\n'
        'Fourteen structural gauges flag load shifts with 2 ms latency and a 9:1 field improvement ratio as an advisory engineering inspection tool. Nuclide Research |||"""'
    )
    return "\n".join(lines) + "\n"


def unload_ollama_model(tag: str) -> None:
    try:
        subprocess.run(["ollama", "stop", tag], capture_output=True, text=True, timeout=15, check=False)
    except Exception:
        pass


def query_creative_ollama(
    model: str,
    prompt: str,
    *,
    system_prompt: str = "",
    images: Sequence[str | Path] = (),
    ollama_base: str = DEFAULT_OLLAMA_BASE,
    temperature: float = 0.50,
    top_p: float = 0.90,
    num_predict: int = 240,
    timeout_s: int = 1200,
    keep_alive: str = "10m",
    tau: float = 0.12,
) -> Dict[str, Any]:
    """Queue-resilient streaming Ollama chat with Kloster optics and explicit keep_alive."""
    if images:
        return query_ollama_with_gem_optics(
            model,
            prompt,
            system_prompt=system_prompt,
            images=images,
            ollama_base=ollama_base,
            temperature=temperature,
            top_p=top_p,
            num_predict=num_predict,
            think=False,
            timeout_s=timeout_s,
            tau=tau,
        )
    import urllib.error
    import urllib.request

    url = f"{ollama_base.rstrip('/')}/api/chat"
    messages: List[Dict[str, Any]] = []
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
        "think": False,
        "options": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "num_predict": int(num_predict),
            "repeat_penalty": 1.07,
        },
    }
    last_err: Optional[Exception] = None
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        parts: List[str] = []
        lp_entries: List[Dict[str, Any]] = []
        eval_count = 0
        prompt_eval_count = 0
        try:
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
                        lp_entries.extend(c_lp)
                    if chunk.get("done"):
                        eval_count = int(chunk.get("eval_count") or 0)
                        prompt_eval_count = int(chunk.get("prompt_eval_count") or 0)
            elapsed_s = round(time.perf_counter() - t0, 3)
            content = re.sub(r"<think>.*?</think>", "", "".join(parts).strip(), flags=re.S).strip()
            optics = compute_gem_token_optics(lp_entries, tau=tau)
            return {
                "model": model,
                "content": content,
                "elapsed_s": elapsed_s,
                "eval_count": int(eval_count or optics["n_tokens"]),
                "prompt_eval_count": int(prompt_eval_count),
                "optics": optics,
                "has_vision_input": False,
            }
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(5.0)
                continue
            raise RuntimeError(f"Ollama query failed for {model}: {exc}") from exc
    raise RuntimeError(f"Ollama query failed for {model}: {last_err}")


def evaluate_model_on_suite(
    model: str,
    suite: Sequence[Mapping[str, Any]],
    *,
    system_prompt: str = "",
    ollama_base: str = DEFAULT_OLLAMA_BASE,
    temperature: float = 0.50,
    verbose: bool = True,
    label_prefix: str = "eval",
    row_ckpt_path: Optional[Path] = None,
    infer_fn: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate a single Ollama model across a creative suite with per-prompt checkpointing."""
    fs = load_nuclide_fact_sheet()
    cached_rows: Dict[str, Dict[str, Any]] = {}
    if row_ckpt_path is not None and row_ckpt_path.is_file():
        for ln in row_ckpt_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
                if rec.get("model") == model and rec.get("id"):
                    cached_rows[str(rec["id"])] = rec
            except json.JSONDecodeError:
                continue

    rows: List[Dict[str, Any]] = []
    scores: List[int] = []
    clean_n = 0
    phi4s: List[float] = []
    ataus: List[float] = []
    ents: List[float] = []
    r100s: List[float] = []
    lats: List[float] = []

    for t in suite:
        tid = str(t["id"])
        if tid in cached_rows and infer_fn is None:
            row = cached_rows[tid]
            rows.append(row)
            if row["clean"]:
                clean_n += 1
            scores.append(int(row["score"]))
            lats.append(float(row.get("elapsed_s") or 0.0))
            r100 = float((row.get("swellmark") or {}).get("r_mean_100") or 0.0)
            r100s.append(r100)
            optics = row.get("optics") or {}
            if optics.get("has_logprobs"):
                phi4s.append(float(optics.get("mean_phi4") or 0.0))
                ataus.append(float(optics.get("mean_a_tau") or 0.0))
                ents.append(float(optics.get("mean_entropy_nats") or 0.0))
            if verbose:
                print(
                    f"  [{label_prefix}:ckpt] {model:30s} | {tid:30s} | sc={row['score']:3d} "
                    f"clean={str(row['clean']):5s} R={r100:5.1f} phi4={optics.get('mean_phi4', 0):.3f}",
                    flush=True,
                )
            continue

        if infer_fn is not None:
            resp = infer_fn(model, str(t["prompt"]), str(t["mode"]))
        else:
            max_tok = 150 if t["mode"] == "x_post" else (220 if t["mode"] in ("story_hook", "taglines") else 260)
            resp = query_creative_ollama(
                model,
                str(t["prompt"]),
                system_prompt=system_prompt,
                ollama_base=ollama_base,
                temperature=temperature,
                num_predict=max_tok,
                timeout_s=1200,
                keep_alive="10m",
            )
        txt = str(resp.get("content") or "").strip()
        optics = dict(resp.get("optics") or {})
        aud = audit_creative_output(
            txt,
            mode=str(t["mode"]),
            format_kind=str(t["format_kind"]),
            require_brand_mark=bool(t.get("require_brand_mark", False)),
            required_groups=t.get("required_groups", ()),
            facts=t.get("facts", ()),
            min_words=int(t.get("min_words", 12)),
            max_words=int(t.get("max_words", 180)),
            max_chars=t.get("max_chars"),
            fact_sheet=fs,
        )
        if aud["clean"]:
            clean_n += 1
        scores.append(int(aud["score"]))
        lats.append(float(resp.get("elapsed_s") or 0.0))
        r100 = float(aud["swellmark"]["r_mean_100"])
        r100s.append(r100)
        if optics.get("has_logprobs"):
            phi4s.append(float(optics.get("mean_phi4") or 0.0))
            ataus.append(float(optics.get("mean_a_tau") or 0.0))
            ents.append(float(optics.get("mean_entropy_nats") or 0.0))

        row = {
            "model": model,
            "id": tid,
            "pillar": t["pillar"],
            "mode": t["mode"],
            "clean": aud["clean"],
            "score": aud["score"],
            "em_dash_count": aud["em_dash_count"],
            "has_brand_mark": aud["has_brand_mark"],
            "violations": aud["violations"],
            "swellmark": aud["swellmark"],
            "lexical_freshness": aud["lexical_freshness"],
            "elapsed_s": resp.get("elapsed_s", 0.0),
            "optics": optics,
            "text": txt,
        }
        rows.append(row)
        if row_ckpt_path is not None and infer_fn is None:
            row_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            with row_ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=True) + "\n")
        if verbose:
            print(
                f"  [{label_prefix}] {model:34s} | {tid:30s} | sc={aud['score']:3d} "
                f"clean={str(aud['clean']):5s} R={r100:5.1f} phi4={optics.get('mean_phi4', 0):.3f} "
                f"A_tau={optics.get('mean_a_tau', 0):.2f} ({resp.get('elapsed_s', 0):.1f}s)",
                flush=True,
            )

    n = max(1, len(suite))
    return {
        "n_tasks": len(suite),
        "pass_count": clean_n,
        "pass_rate": round(clean_n / n, 4),
        "mean_score": round(sum(scores) / n, 2),
        "mean_r100": round(sum(r100s) / n, 3),
        "mean_phi4": round(sum(phi4s) / max(1, len(phi4s)), 4) if phi4s else 0.0,
        "mean_a_tau": round(sum(ataus) / max(1, len(ataus)), 4) if ataus else 0.0,
        "mean_entropy_nats": round(sum(ents) / max(1, len(ents)), 4) if ents else 0.0,
        "mean_latency_s": round(sum(lats) / n, 2),
        "em_dashes_total": sum(int(r["em_dash_count"]) for r in rows),
        "rows": rows,
    }


def creative_hire_ask(
    desk_key: str,
    prompt: str,
    *,
    mode: str = "general",
    format_kind: str = "general",
    require_brand_mark: bool = False,
    required_groups: Sequence[Tuple[str, Sequence[str]]] = (),
    facts: Sequence[str] = (),
    min_words: int = 12,
    max_words: int = 180,
    max_chars: Optional[int] = None,
    images: Sequence[str | Path] = (),
    max_retries: int = 2,
    ollama_base: str = DEFAULT_OLLAMA_BASE,
    studio_root: Path = DEFAULT_STUDIO_ROOT,
    record_win: bool = True,
) -> Dict[str, Any]:
    """Query a hired Creative Studio specialist with GEM optics, Swellmark R(w), and auto-refine."""
    if desk_key not in CREATIVE_STUDIO_ROSTER:
        raise ValueError(f"Unknown creative desk '{desk_key}'. Choose from: {list(CREATIVE_STUDIO_ROSTER)}")
    spec = CREATIVE_STUDIO_ROSTER[desk_key]
    model = str(spec["ollama_tag"])
    led = LaurenEvolutionLedger(studio_root / spec["dir_name"] / f"{desk_key}_evolution_ledger.jsonl")
    has_images = bool(images)
    sys_override = build_hire_system_prompt(spec, vision_mode=True) if has_images else ""

    best_txt = ""
    best_aud: Dict[str, Any] = {"clean": False, "score": -1, "violations": ["no_attempt"], "swellmark": {"r_mean_100": 0.0}}
    best_optics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    cur_prompt = str(prompt).strip()

    for att in range(1, max(1, int(max_retries)) + 1):
        max_tok = 170 if mode == "x_post" else (250 if mode in ("story_hook", "taglines") else 320)
        resp = query_creative_ollama(
            model,
            cur_prompt,
            system_prompt=sys_override,
            images=images,
            ollama_base=ollama_base,
            temperature=0.55 if att == 1 else 0.35,
            num_predict=max_tok,
            timeout_s=1200,
        )
        txt = str(resp.get("content") or "").strip()
        optics = dict(resp.get("optics") or {})
        aud = audit_creative_output(
            txt,
            mode=mode,
            format_kind=format_kind,
            require_brand_mark=require_brand_mark,
            required_groups=required_groups,
            facts=facts,
            min_words=min_words,
            max_words=max_words,
            max_chars=max_chars,
        )
        history.append({
            "attempt": att,
            "score": aud["score"],
            "clean": aud["clean"],
            "violations": aud["violations"],
            "r_mean_100": aud["swellmark"]["r_mean_100"],
            "mean_phi4": optics.get("mean_phi4", 0.0),
            "mean_a_tau": optics.get("mean_a_tau", 0.0),
            "elapsed_s": resp.get("elapsed_s", 0.0),
            "text": txt,
        })
        if aud["score"] > best_aud["score"] or (aud["clean"] and not best_aud["clean"]):
            best_txt = txt
            best_aud = aud
            best_optics = optics
        if aud["clean"]:
            break
        cur_prompt = (
            f"{str(prompt).strip()}\n\n"
            f"Your previous draft failed these exact deterministic checks: {', '.join(aud['violations'])}. "
            "Rewrite cleanly fixing EVERY listed issue. Return ONLY the finished copy with zero preamble and zero em dashes."
        )

    if record_win and best_aud.get("clean") and best_txt:
        led.append_entry(
            kind="verified_creative_win",
            mode="vision" if has_images else mode,
            prompt=prompt,
            output=best_txt,
            score=int(best_aud["score"]),
            clean=True,
            source_model=model,
            optics=best_optics,
            note=f"Swellmark R={best_aud['swellmark']['r_mean_100']}",
            generation=1,
        )

    return {
        "contract": CREATIVE_STUDIO_CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "desk": desk_key,
        "staff_name": spec["staff_name"],
        "model": model,
        "clean": bool(best_aud["clean"]),
        "score": int(best_aud["score"]),
        "attempts": len(history),
        "violations": list(best_aud.get("violations") or []),
        "swellmark": best_aud.get("swellmark"),
        "optics": best_optics,
        "text": best_txt,
        "attempt_history": history,
        "constitutional": constitutional_metadata(),
    }


def paired_mcnemar_compare(
    rows_baseline: Sequence[Mapping[str, Any]],
    rows_candidate: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute exact two-sided McNemar paired discordant stats."""
    b01 = sum(1 for a, b in zip(rows_baseline, rows_candidate) if (not a["clean"]) and b["clean"])
    b10 = sum(1 for a, b in zip(rows_baseline, rows_candidate) if a["clean"] and (not b["clean"]))
    return {
        "n_paired": min(len(rows_baseline), len(rows_candidate)),
        "wins_01": b01,
        "regressions_10": b10,
        "mcnemar_exact_p": round(float(mcnemar_exact_p(b01, b10)), 6),
    }
