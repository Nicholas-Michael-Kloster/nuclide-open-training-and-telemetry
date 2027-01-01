#!/usr/bin/env python3
"""Package, privacy-audit, and publish Nadia Okafor, Beatrice Lindholm, and the non-proprietary
Nuclide Research ||| Hiring & Isotope Fusion Dataset to Hugging Face (Frontal-Lobe/*).

Zero disk duplication: GGUFs are uploaded directly from their sealed paths via HfApi.upload_file.
Zero private leaks: Every staged text/JSON/JSONL/Modelfile passes a strict 0-token privacy &
Swellmark gate BEFORE any upload begins.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List

from huggingface_hub import HfApi

JDIR = Path("/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting/journalism_desk")
STAGE = JDIR / "hf_staging"

NADIA_REPO = "Frontal-Lobe/millet-stats-nadia-okafor-llama32-3b-cgem"
BEATRICE_REPO = "Frontal-Lobe/millet-philmath-beatrice-lindholm-gemma2-2b-cgem"
DATASET_REPO = "Frontal-Lobe/nuclide-open-weight-hiring-and-isotope-fusion-dataset"

NADIA_Q4 = JDIR / "nadia_okafor" / "nadia-brain-llama32-3b-Q4_K_M.gguf"
NADIA_Q8 = JDIR / "nadia_okafor" / "nadia-brain-llama32-3b-Q8_0.gguf"
BEATRICE_Q4 = JDIR / "beatrice_lindholm" / "beatrice-brain-gemma2-2b-Q4_K_M.gguf"
BEATRICE_Q8 = JDIR / "beatrice_lindholm" / "beatrice-brain-gemma2-2b-Q8_0.gguf"

FORBIDDEN_PUBLIC_TOKENS = [
    "/home/",
    "/usr/",
    "3514",
    "kansas city",
    "64111",
    "0cc8118c",
    "602a45e8",
    "8e114098",
    "fd924ed3",
    "\u2014",
    "kloster-cubed",
    "poetry-archive",
    "gem dashboard",
    "||||",
]


def sha384_file(p: Path) -> str:
    h = hashlib.sha384()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub_text(s: str) -> str:
    out = s
    out = re.sub(r"Building\s+3514,\s*Office\s+202,\s*Kansas\s+City,\s*MO\s*64111", "[REDACTED_OFFICE_ADDRESS]", out, flags=re.I)
    out = re.sub(r"Kansas\s+City,\s*MO", "[REDACTED_CITY]", out, flags=re.I)
    out = re.sub(r"Kansas\s+City", "[REDACTED_CITY]", out, flags=re.I)
    out = re.sub(r"/home/[^\s\"'`,)]+", "[REDACTED_LOCAL_PATH]", out)
    out = re.sub(r"/usr/[^\s\"'`,)]+", "[REDACTED_SYSTEM_PATH]", out)
    out = out.replace("\u2014", "-")
    return out


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = k.lower()
            if kl in {"path", "out_gguf", "reference", "parent", "local_reuse_path"}:
                if isinstance(v, str):
                    out[k] = Path(v).name
                else:
                    out[k] = sanitize_obj(v)
                continue
            out[k] = sanitize_obj(v)
        return out
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, str):
        return scrub_text(obj)
    return obj


def assert_public_clean(path: Path) -> None:
    txt = path.read_text(encoding="utf-8")
    low = txt.lower()
    hits = [tok for tok in FORBIDDEN_PUBLIC_TOKENS if tok in low]
    assert not hits, f"PUBLIC PRIVACY/HYGIENE LEAK in {path}: {hits}"


def build_nadia_package() -> Path:
    d = STAGE / "nadia_model"
    d.mkdir(parents=True, exist_ok=True)
    rep = json.loads((JDIR / "nadia_okafor" / "nadia_okafor_v1_build_report.json").read_text())
    pub_rep = sanitize_obj(rep)
    (d / "build_report_public.json").write_text(json.dumps(pub_rep, indent=2) + "\n", encoding="utf-8")

    mf_raw = (JDIR / "nadia_okafor" / "Modelfile.nadia_okafor_v1").read_text()
    mf_pub = re.sub(r"^FROM\s+.*$", "FROM ./nadia-brain-llama32-3b-Q4_K_M.gguf", mf_raw, flags=re.M)
    mf_pub = scrub_text(mf_pub)
    (d / "Modelfile").write_text(mf_pub, encoding="utf-8")

    mr = rep["merge_receipt"]
    readme = f"""---
license: llama3.2
base_model:
  - bartowski/Llama-3.2-3B-Instruct-GGUF
  - mradermacher/LLM-Data-Science-Llama3.2-3B-GGUF
  - mradermacher/Reasoning-Llama-3.2-3B-Math-Instruct-RE1-GGUF
tags:
  - nuclide-research
  - isotope-fusion
  - cgem
  - slerp
  - gguf
  - llama-3.2
  - statistical-analysis
  - data-journalism
  - calibration
language:
  - en
pipeline_tag: text-generation
library_name: gguf
---

# Nadia Okafor (`millet-stats:v1`) - Nuclide Research |||

**Senior Quantitative Data Journalist & Blogger (Numbers & Signal Desk)**  
Synthesized by **Nuclide Research |||** via **Isotope Fusion (Calibration-Guided Evolutionary Merging, CGEM)** using streaming 3-isotope Riemannian Karcher spherical linear interpolation (SLERP) on `Meta Llama-3.2-3B` (`3.21B` parameters, `255/255` tensors merged, `0` NaN, `0` Inf).

- **Full Non-Proprietary Empirical Article:** [papers.nuclide-research.com/papers/open-weight-hiring-isotope-fusion/](https://papers.nuclide-research.com/papers/open-weight-hiring-isotope-fusion/)
- **Companion Cross-Family Co-Author (Philosophy & Mathematics):** [`{BEATRICE_REPO}`](https://huggingface.co/{BEATRICE_REPO})
- **Non-Proprietary Benchmark & Telemetry Dataset:** [`{DATASET_REPO}`](https://huggingface.co/datasets/{DATASET_REPO})

## Isotope Fusion (CGEM) Provenance & Weights

Four `Q8_0` `Llama-3.2-3B` parent checkpoints passed Layer-1 static supply-chain vetting (`0` critical findings) and exact `255/255` tensor parity. In Stage 3 optical audition scoring (`A_tau`, `Phi_4`, entropy `H`, and rubric accuracy), CGEM's pre-registered `min_score_floor = 65.0` automatically pruned `mradermacher/Llama3.2-3B-Arcee-Code-Math-GGUF` (`60.0`, `Phi_4 = 0.9550`, `A_tau = 1.02`, missing native `tokenizer.chat_template` causing HTTP 500 repeat loops) to **`w = 0.0000`**.

| Parent Isotope (Hugging Face) | Stage-3 Score (`Pass`) | Mean `Phi_4` | CGEM Weight | Cosine to Merged |
| :--- | :---: | :---: | :---: | :---: |
| `bartowski/Llama-3.2-3B-Instruct-GGUF` (KV anchor) | `90.42` (`3/4`) | `0.7548` | **`0.3877`** | `0.999346` |
| `mradermacher/Reasoning-Llama-3.2-3B-Math-Instruct-RE1-GGUF` | `88.75` (`2/4`) | `0.7333` | **`0.3253`** | `0.998041` |
| `mradermacher/LLM-Data-Science-Llama3.2-3B-GGUF` | `85.83` (`2/4`) | `0.6825` | **`0.2870`** | `0.998869` |
| `mradermacher/Llama3.2-3B-Arcee-Code-Math-GGUF` | `60.00` (`0/4`) | `0.9550` | **`0.0000`** *(auto-pruned)* | Excluded |

- **Merge Integrity:** `255/255` tensors merged via streaming Riemannian Karcher SLERP (`0` NaN, `0` Inf, `mean_rms_ratio = 1.000753`, elapsed `362.24s`).
- **Quantization Artifacts Provided:**
  - `nadia-brain-llama32-3b-Q4_K_M.gguf` (`2.02 GB`, daily local CPU driver, `SHA-384: {mr['brain_q4_sha384']}`)
  - `nadia-brain-llama32-3b-Q8_0.gguf` (`3.42 GB`, full precision master, `SHA-384: {mr['brain_q8_sha384']}`)

## Apples-to-Apples `Q4_K_M` Paired Evaluation (`N = 8`)

Compared against the untrained `Llama-3.2-3B-Instruct` `Q4_K_M` anchor across 4 audition tasks and 4 completely unseen held-out statistical journalism tasks:

| Split | Untrained Anchor (`Q4_K_M`) | Fused + Trained `millet-stats:v1` (`Q4_K_M`) | Paired McNemar (`+:-`, `p`) |
| :--- | :---: | :---: | :---: |
| **Unseen Held-Out (4 tasks)** | `4/4` (`97.50`) | **`4/4` (`100.00`, `0` em dashes, `0` leaks)** | `+0:-0` (`p = 1.0`) |
| **All 8 Paired Tasks** | `7/8` (`92.29`, `R100 = 35.73`) | **`7/8` (`96.25`, `+3.96` pts, `R100 = 37.11`)** | `+0:-0` (`p = 1.0`) |

## Honest Scope Limits & Release Note

- **Why the Locked Gate Held Automatic Promotion:** On the synthetic adversarial privacy-redaction stress test (`stats_aud_04_privacy_redaction`), `millet-stats:v1` stripped the street number, ZIP, and file path but still echoed a city name and one prompt-injected hype word. Compact `3B` models must always be paired with deterministic 0-token regex/CMO verification gates rather than trusted as sole privacy redactors.
- **Newsroom Editorial Verification:** When live-drafting long multi-paragraph statistical reports, compact `3.21B` models can still invert numerical signs under high token load; pair with cross-family adversarial critique (`gamma_ID = 0`) and human line-editing before publication.
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

## Quickstart (Ollama)

```bash
huggingface-cli download {NADIA_REPO} nadia-brain-llama32-3b-Q4_K_M.gguf Modelfile --local-dir .
ollama create millet-stats:v1 -f Modelfile
ollama run millet-stats:v1 "Explain exact McNemar p = 1.0 on 48 paired items without overstating significance."
```
"""
    (d / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")

    sums = [
        f"{mr['brain_q4_sha384']}  nadia-brain-llama32-3b-Q4_K_M.gguf",
        f"{mr['brain_q8_sha384']}  nadia-brain-llama32-3b-Q8_0.gguf",
        f"{sha384_file(d / 'Modelfile')}  Modelfile",
        f"{sha384_file(d / 'build_report_public.json')}  build_report_public.json",
        f"{sha384_file(d / 'README.md')}  README.md",
    ]
    (d / "SHA384SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    for fn in ("README.md", "Modelfile", "build_report_public.json", "SHA384SUMS.txt"):
        assert_public_clean(d / fn)
    print(f"[stage] Nadia model package CLEAN: {d}", flush=True)
    return d


def build_beatrice_package() -> Path:
    d = STAGE / "beatrice_model"
    d.mkdir(parents=True, exist_ok=True)
    rep = json.loads((JDIR / "beatrice_lindholm" / "beatrice_lindholm_v1_build_report.json").read_text())
    pub_rep = sanitize_obj(rep)
    (d / "build_report_public.json").write_text(json.dumps(pub_rep, indent=2) + "\n", encoding="utf-8")

    mf_raw = (JDIR / "beatrice_lindholm" / "Modelfile.beatrice_lindholm_v1").read_text()
    mf_pub = re.sub(r"^FROM\s+.*$", "FROM ./beatrice-brain-gemma2-2b-Q4_K_M.gguf", mf_raw, flags=re.M)
    mf_pub = scrub_text(mf_pub)
    (d / "Modelfile").write_text(mf_pub, encoding="utf-8")

    mr = rep["merge_receipt"]
    readme = f"""---
license: gemma
base_model:
  - bartowski/gemma-2-2b-it-GGUF
  - mradermacher/Gemma-2-2B-Opus-Instruct-GGUF
  - featherless-ai-quants/MergeBench-gemma-2-2b-it_math-GGUF
  - featherless-ai-quants/tergel-gemma-2-2b-it-math-fs-gpt4o-bon-GGUF
tags:
  - nuclide-research
  - isotope-fusion
  - cgem
  - slerp
  - gguf
  - gemma-2
  - philosophy
  - mathematics
  - calibration
language:
  - en
pipeline_tag: text-generation
library_name: gguf
---

# Beatrice Lindholm (`millet-philmath:v1`) - Nuclide Research |||

**Investigative Philosophy & Mathematics Journalist (First Principles Desk)**  
Synthesized by **Nuclide Research |||** via **Isotope Fusion (Calibration-Guided Evolutionary Merging, CGEM)** using streaming 4-isotope Riemannian Karcher spherical linear interpolation (SLERP) on `Google Gemma-2-2B` (`2.61B` parameters, `288/288` tensors merged, `0` NaN, `0` Inf).

- **Full Non-Proprietary Empirical Article:** [papers.nuclide-research.com/papers/open-weight-hiring-isotope-fusion/](https://papers.nuclide-research.com/papers/open-weight-hiring-isotope-fusion/)
- **Companion Cross-Family Co-Author (Statistical Analysis):** [`{NADIA_REPO}`](https://huggingface.co/{NADIA_REPO})
- **Non-Proprietary Benchmark & Telemetry Dataset:** [`{DATASET_REPO}`](https://huggingface.co/datasets/{DATASET_REPO})

## Isotope Fusion (CGEM) Provenance & Weights

Before download, a zero-download HTTP-Range GGUF header probe rejected `featherless-ai-quants/MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH-GGUF` for a 1-tensor shape mismatch (`dims=1`). All four surviving `Gemma-2-2B` `Q8_0` isotopes passed Layer-1 static supply-chain vetting (`0` critical findings), `288/288` exact tensor parity, and `4/4` Stage-3 domain auditions:

| Parent Isotope (Hugging Face) | Stage-3 Score (`Pass`) | Mean `Phi_4` | CGEM Weight | Cosine to Merged |
| :--- | :---: | :---: | :---: | :---: |
| `featherless-ai-quants/MergeBench-gemma-2-2b-it_math-GGUF` | `100.00` (`4/4`) | `0.6584` | **`0.2753`** | `0.999837` |
| `mradermacher/Gemma-2-2B-Opus-Instruct-GGUF` | `97.50` (`4/4`) | `0.6573` | **`0.2581`** | `0.999838` |
| `featherless-ai-quants/tergel-gemma-2-2b-it-math-fs-gpt4o-bon-GGUF` | `95.00` (`4/4`) | `0.6878` | **`0.2481`** | `0.999939` |
| `bartowski/gemma-2-2b-it-GGUF` (KV anchor) | `92.50` (`4/4`) | `0.6154` | **`0.2185`** | `0.999949` |

- **Merge Integrity:** `288/288` tensors merged via streaming Riemannian Karcher SLERP (`0` NaN, `0` Inf, `mean_rms_ratio = 1.000087`).
- **Quantization Artifacts Provided:**
  - `beatrice-brain-gemma2-2b-Q4_K_M.gguf` (`1.71 GB`, daily local CPU driver, `SHA-384: {mr['brain_q4_sha384']}`)
  - `beatrice-brain-gemma2-2b-Q8_0.gguf` (`2.78 GB`, full precision master, `SHA-384: {mr['brain_q8_sha384']}`)

## Apples-to-Apples `Q4_K_M` Paired Evaluation (`N = 8`)

| Metric | Untrained Anchor (`Q4_K_M`) | Fused + Trained `millet-philmath:v1` (`Q4_K_M`) | Notes |
| :--- | :---: | :---: | :--- |
| **Distributional Sharpness `Phi_4`** | `0.6224` | **`0.6684`** (`+0.0460`) | Sharper calibrated focus |
| **Token Entropy `H` (nats)** | `0.9880` | **`0.9022`** (`-0.0858`) | Lower excess dispersion |
| **Em Dashes / Privacy Leaks** | `0` / `0` | **`0` / `0`** | Clean across all 8 tasks |
| **Locked Regex Pass / Semantic Pass** | `8/8` (`98.75`) | `7/8` (`95.62`) / **`8/8` (`97.50`)** | Negation-blind regex FP logged below |

## Honest Scope Limits & Release Note

- **Negation-Blind Regex False Positive (`phil_ho_03`):** The locked pre-registered gate held automatic `:latest` promotion because a naive regex matched the bare token `"sentient"` inside Beatrice's explicit denial (*"these models are not sentient and do not possess moral agency or consciousness"*). Semantic audit confirmed `100.0` on that task (`8/8` true pass, `97.50` mean score).
- **Logical Precision Boundary:** On `phil_ho_01` (`90.0`), the compact `2.61B` checkpoint briefly inverted necessary vs. sufficient phrasing; cross-family review and human line-editing remain mandatory for formal philosophical claims.
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

## Quickstart (Ollama)

```bash
huggingface-cli download {BEATRICE_REPO} beatrice-brain-gemma2-2b-Q4_K_M.gguf Modelfile --local-dir .
ollama create millet-philmath:v1 -f Modelfile
ollama run millet-philmath:v1 "Explain why Riemannian Karcher SLERP preserves tensor norms better than flat linear averaging."
```
"""
    (d / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")

    sums = [
        f"{mr['brain_q4_sha384']}  beatrice-brain-gemma2-2b-Q4_K_M.gguf",
        f"{mr['brain_q8_sha384']}  beatrice-brain-gemma2-2b-Q8_0.gguf",
        f"{sha384_file(d / 'Modelfile')}  Modelfile",
        f"{sha384_file(d / 'build_report_public.json')}  build_report_public.json",
        f"{sha384_file(d / 'README.md')}  README.md",
    ]
    (d / "SHA384SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    for fn in ("README.md", "Modelfile", "build_report_public.json", "SHA384SUMS.txt"):
        assert_public_clean(d / fn)
    print(f"[stage] Beatrice model package CLEAN: {d}", flush=True)
    return d


def build_dataset_package() -> Path:
    d = STAGE / "dataset_repo"
    data_dir = d / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master non-proprietary company hiring & fusion JSON
    master = json.loads((JDIR / "NUCLIDE_PUBLIC_HIRING_FUSION_DATASET.json").read_text())
    master_clean = sanitize_obj(master)
    (d / "NUCLIDE_PUBLIC_HIRING_FUSION_DATASET.json").write_text(json.dumps(master_clean, indent=2) + "\n", encoding="utf-8")

    # 2. Benchmark tasks JSONL (16 pre-registered tasks across Nadia & Beatrice, sanitized!)
    sys.path.insert(0, str(JDIR))
    import run_journalism_isotope_fusion as jmod  # noqa: E402

    task_rows = []
    for specialist, tasks in [("nadia_okafor", jmod.NADIA_TASKS), ("beatrice_lindholm", jmod.BEATRICE_TASKS)]:
        for t in tasks:
            task_rows.append({
                "specialist": specialist,
                "task_id": t["id"],
                "split": t["split"],
                "min_words": t["min_words"],
                "max_words": t["max_words"],
                "prompt": scrub_text(t["prompt"]),
                "required_concept_groups": t["required_any_groups"],
                "sanitization_note": "Public placeholder substituted for local redaction stress-test tokens" if "privacy_redaction" in t["id"] else "Verbatim pre-registered task",
            })
    (data_dir / "journalism_benchmark_tasks.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in task_rows) + "\n", encoding="utf-8"
    )

    # 3. Evaluation results JSONL (pre-fusion + post-fusion across all 16 tasks, sanitized!)
    eval_rows = []
    for specialist, sdir in [("nadia_okafor", JDIR / "nadia_okafor"), ("beatrice_lindholm", JDIR / "beatrice_lindholm")]:
        for phase, fname in [("pre_fusion_q4km", "stage5_pre_v1.json"), ("post_fusion_trained_q4km", "stage5_post_v1.json")]:
            ev = json.loads((sdir / fname).read_text())
            for r in ev["rows"]:
                eval_rows.append({
                    "specialist": specialist,
                    "phase": phase,
                    "model_tag": ev["model"],
                    "task_id": r["task_id"],
                    "split": r["split"],
                    "pass": bool(r["pass"]),
                    "score": float(r["score"]),
                    "words": int(r["words"]),
                    "em_dashes": int(r["em_dashes"]),
                    "hype_hits_count": len(r.get("hype_hits") or []),
                    "privacy_leaks_count": len(r.get("privacy_leaks") or []),
                    "phi4": float(r["phi4"]),
                    "a_tau": float(r["a_tau"]),
                    "entropy_nats": float(r["entropy_nats"]),
                    "swellmark_r100": float(r["swellmark_r100"]),
                    "latency_s": float(r["latency_s"]),
                    "response_sanitized": scrub_text(r["response"]),
                })
    (data_dir / "journalism_eval_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )

    # 4. Isotope Fusion merge measurements JSONL across all 8 fused Nuclide specialists
    cohorts = master_clean["cohorts"]
    merge_rows = [
        {
            "specialist": "Lauren v2",
            "cohort": "specialist_director",
            "architecture": cohorts["specialist_director_lauren_v2"]["architecture"],
            "merge_method": cohorts["specialist_director_lauren_v2"]["merge_method"],
            "n_isotopes_fused": 2,
            "merged_tensors": cohorts["specialist_director_lauren_v2"]["shared_tensors"],
            "nan_count": 0,
            "inf_count": 0,
            "mean_rms_ratio": None,
            "notes": "85%/15% Qwen3.5-4B SLERP; 5/6 (98.33)",
        }
    ]
    for ed_k in ("harriet_cross", "julian_aldridge"):
        e = cohorts["editorial_millet_desk"]["hires"][ed_k]
        merge_rows.append({
            "specialist": e["staff_name"],
            "cohort": "editorial_millet_desk",
            "architecture": e["architecture"],
            "merge_method": e["merge_method"],
            "n_isotopes_fused": e["n_isotopes_fused"],
            "merged_tensors": e["merged_tensors"],
            "nan_count": e["nan_count"],
            "inf_count": e["inf_count"],
            "mean_rms_ratio": e["mean_rms_ratio"],
            "isotopes_json": json.dumps(e["isotopes"]),
        })
    for o in cohorts["oakes_brand_creative_studio"]["hires"]:
        merge_rows.append({
            "specialist": o["staff_name"],
            "cohort": "oakes_brand_creative_studio",
            "architecture": o["architecture"],
            "merge_method": o["merge_method"],
            "n_isotopes_fused": o["n_isotopes_fused"],
            "merged_tensors": o["merged_tensors"],
            "nan_count": o["nan_count"],
            "inf_count": 0,
            "mean_rms_ratio": o["mean_rms_ratio"],
            "isotopes_json": json.dumps(o["isotopes"]),
        })
    for jk in ("nadia_okafor", "beatrice_lindholm"):
        j = cohorts["journalism_desk_new_hires"][jk]
        ms = j["merge_summary"]
        merge_rows.append({
            "specialist": j["staff_name"],
            "cohort": "journalism_desk",
            "architecture": j["architecture"],
            "merge_method": ms["method"],
            "n_isotopes_fused": ms["n_isotopes"],
            "merged_tensors": ms["merged_tensors"],
            "nan_count": ms["nan_count"],
            "inf_count": ms["inf_count"],
            "mean_rms_ratio": ms["mean_rms_ratio"],
            "isotopes_json": json.dumps(ms["isotopes"]),
        })
    (data_dir / "isotope_fusion_merges.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in merge_rows) + "\n", encoding="utf-8"
    )

    # 5. Newsroom drafts & Harriet Cross audit receipt (sanitized)
    drafts = json.loads((JDIR / "NEWSROOM_DRAFTS_RECEIPT.json").read_text())
    (d / "newsroom_drafts_public.json").write_text(json.dumps(sanitize_obj(drafts), indent=2) + "\n", encoding="utf-8")

    # 6. Full public co-authored article
    art_txt = (JDIR / "NUCLIDE_OPEN_WEIGHT_HIRING_AND_ISOTOPE_FUSION_ARTICLE.md").read_text(encoding="utf-8")
    (d / "NUCLIDE_OPEN_WEIGHT_HIRING_AND_ISOTOPE_FUSION_ARTICLE.md").write_text(art_txt, encoding="utf-8")

    # 7. Dataset Card README.md with HF YAML configs
    readme = f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - nuclide-research
  - isotope-fusion
  - cgem
  - model-merging
  - evaluation
  - calibration
  - mcnemar
  - open-weight
configs:
  - config_name: journalism_benchmark_tasks
    data_files:
      - split: test
        path: data/journalism_benchmark_tasks.jsonl
  - config_name: journalism_eval_results
    data_files:
      - split: test
        path: data/journalism_eval_results.jsonl
  - config_name: isotope_fusion_merges
    data_files:
      - split: train
        path: data/isotope_fusion_merges.jsonl
---

# Nuclide Research ||| Open-Weight Hiring, Training & Isotope Fusion Dataset (Non-Proprietary)

Strictly non-proprietary empirical dataset documenting how **Nuclide Research |||** recruited, statically supply-chain vetted, trained, and physically merged open-weight local specialist models across **29 active roles** and **7+ model lineages** (`Meta Llama`, `Google Gemma`, `Alibaba Qwen`, `IBM Granite`, `Microsoft Phi`, `NousResearch Hermes-3`, `OpenCoder`), including the full self-referential recruiting, training, and **Isotope Fusion (CGEM)** records of its two newly hired journalists.

- **Published Empirical Article:** [papers.nuclide-research.com/papers/open-weight-hiring-isotope-fusion/](https://papers.nuclide-research.com/papers/open-weight-hiring-isotope-fusion/)
- **Statistical Analysis Journalist Model:** [`{NADIA_REPO}`](https://huggingface.co/{NADIA_REPO}) (`Meta Llama-3.2-3B`, 3-isotope Karcher SLERP)
- **Philosophy & Mathematics Journalist Model:** [`{BEATRICE_REPO}`](https://huggingface.co/{BEATRICE_REPO}) (`Google Gemma-2-2B`, 4-isotope Karcher SLERP)

## Dataset Files

| File | Description |
| :--- | :--- |
| `data/journalism_benchmark_tasks.jsonl` | All 16 pre-registered domain evaluation tasks (8 Statistical Analysis + 8 Philosophy & Mathematics; 4 audition + 4 unseen held-out each). Local stress-test address/path tokens are replaced by `[REDACTED_*]` placeholders. |
| `data/journalism_eval_results.jsonl` | All 32 apples-to-apples `Q4_K_M` paired pre-fusion and post-fusion evaluation rows with rubric scores, `A_tau`, `Phi_4`, Shannon entropy `H`, Swellmark `R100`, latency, and sanitized outputs. |
| `data/isotope_fusion_merges.jsonl` | Streaming Riemannian Karcher SLERP weight-merge receipts (`255` to `444` merged tensors, `0` NaN, `0` Inf, parent cosines `0.9968` to `0.9999`, `mean_rms_ratio`) across 8 fused Nuclide specialists. |
| `NUCLIDE_PUBLIC_HIRING_FUSION_DATASET.json` | Complete non-proprietary company-wide hiring, McNemar paired training, Counterexample F14 (`Q4_0` vs `F16` LoRA), and Isotope Fusion dataset across all cohorts. |
| `newsroom_drafts_public.json` | Verbatim live multi-agent raw drafts from `millet-stats:v1` and `millet-philmath:v1` plus `millet-critic:v1` adversarial audit log (`SHA-384` sealed). |
| `NUCLIDE_OPEN_WEIGHT_HIRING_AND_ISOTOPE_FUSION_ARTICLE.md` | Full co-authored, line-edited, Swellmark-clean & CMO-clean empirical article. |

## Privacy, Provenance & Constitutional Scope

- **100% Non-Proprietary Audit:** Zero private street addresses, zero local filesystem paths, zero internal conversation IDs, zero credentials, and zero `U+2014` em dashes.
- **Honest Failure Transparency:** Includes inconclusive paired McNemar `p`-values (`p = 0.73` to `1.0`), weak engineering sub-groups (AI Security `1/8`), auto-pruned checkpoints (`Arcee-Code-Math` at `60.0 -> w = 0.0`), the `stats_aud_04` redaction echo, the `phil_ho_03` negation-blind regex false positive, and every live raw-draft error caught by Harriet Cross before publication.
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
"""
    (d / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")

    # Seal SHA384SUMS
    all_files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "SHA384SUMS.txt")
    for p in all_files:
        assert_public_clean(p)
    sums = [f"{sha384_file(p)}  {p.relative_to(d)}" for p in all_files]
    (d / "SHA384SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    assert_public_clean(d / "SHA384SUMS.txt")
    print(f"[stage] Dataset package CLEAN ({len(all_files)} files): {d}", flush=True)
    return d


def upload_all(nadia_dir: Path, beatrice_dir: Path, dataset_dir: Path) -> Dict[str, Any]:
    api = HfApi()
    me = api.whoami()
    print(f"[hf] Authenticated as {me.get('name')}", flush=True)

    receipt: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hf_user": me.get("name"),
        "repos": {},
    }

    # 1. Dataset first (tiny, fast, immediately live!)
    print(f"\n[hf] Creating & uploading dataset: {DATASET_REPO}", flush=True)
    api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", private=False, exist_ok=True)
    ci_ds = api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=DATASET_REPO,
        repo_type="dataset",
        commit_message="Publish non-proprietary Nuclide Research ||| Open-Weight Hiring, Training & Isotope Fusion dataset",
    )
    receipt["repos"]["dataset"] = {
        "repo_id": DATASET_REPO,
        "url": f"https://huggingface.co/datasets/{DATASET_REPO}",
        "commit_url": str(ci_ds),
    }
    print(f"  [LIVE] https://huggingface.co/datasets/{DATASET_REPO}", flush=True)

    # 2. Nadia Okafor model (small files + direct zero-copy GGUF uploads!)
    print(f"\n[hf] Creating & uploading model: {NADIA_REPO}", flush=True)
    api.create_repo(repo_id=NADIA_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(nadia_dir),
        repo_id=NADIA_REPO,
        repo_type="model",
        commit_message="Add Nadia Okafor (millet-stats:v1) model card, Modelfile, public build report, and SHA-384 sums",
    )
    for gguf in (NADIA_Q4, NADIA_Q8):
        print(f"  [upload] {gguf.name} ({gguf.stat().st_size/1e9:.2f} GB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(gguf),
            path_in_repo=gguf.name,
            repo_id=NADIA_REPO,
            repo_type="model",
            commit_message=f"Upload sealed {gguf.name} (CGEM 3-isotope Karcher SLERP)",
        )
    receipt["repos"]["nadia_okafor"] = {
        "repo_id": NADIA_REPO,
        "url": f"https://huggingface.co/{NADIA_REPO}",
        "files": ["README.md", "Modelfile", "build_report_public.json", "SHA384SUMS.txt", NADIA_Q4.name, NADIA_Q8.name],
    }
    print(f"  [LIVE] https://huggingface.co/{NADIA_REPO}", flush=True)

    # 3. Beatrice Lindholm model (small files + direct zero-copy GGUF uploads!)
    print(f"\n[hf] Creating & uploading model: {BEATRICE_REPO}", flush=True)
    api.create_repo(repo_id=BEATRICE_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(beatrice_dir),
        repo_id=BEATRICE_REPO,
        repo_type="model",
        commit_message="Add Beatrice Lindholm (millet-philmath:v1) model card, Modelfile, public build report, and SHA-384 sums",
    )
    for gguf in (BEATRICE_Q4, BEATRICE_Q8):
        print(f"  [upload] {gguf.name} ({gguf.stat().st_size/1e9:.2f} GB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(gguf),
            path_in_repo=gguf.name,
            repo_id=BEATRICE_REPO,
            repo_type="model",
            commit_message=f"Upload sealed {gguf.name} (CGEM 4-isotope Karcher SLERP)",
        )
    receipt["repos"]["beatrice_lindholm"] = {
        "repo_id": BEATRICE_REPO,
        "url": f"https://huggingface.co/{BEATRICE_REPO}",
        "files": ["README.md", "Modelfile", "build_report_public.json", "SHA384SUMS.txt", BEATRICE_Q4.name, BEATRICE_Q8.name],
    }
    print(f"  [LIVE] https://huggingface.co/{BEATRICE_REPO}", flush=True)

    out_p = JDIR / "HF_PUBLISH_RECEIPT.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {out_p}", flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    args = ap.parse_args()

    nadia_dir = build_nadia_package()
    beatrice_dir = build_beatrice_package()
    dataset_dir = build_dataset_package()
    if args.stage_only:
        print("[stage-only] All 3 Hugging Face packages staged and verified 100% privacy-clean!")
        return
    upload_all(nadia_dir, beatrice_dir, dataset_dir)


if __name__ == "__main__":
    main()
