#!/usr/bin/env python3
"""Finalize non-proprietary dataset (incl. Nadia & Beatrice) and run live 3-agent newsroom drafting.

Live Local Models Invoked (Ollama):
  - Nadia Okafor (millet-stats:v1, Meta Llama-3.2-3B Isotope Fusion v1) -> 4 Quantitative Data Journalism sections
  - Beatrice Lindholm (millet-philmath:v1, Google Gemma-2-2B Isotope Fusion v1) -> 4 Philosophy & Math sections
  - Harriet Cross (millet-critic:v1, Meta Llama-3.2-3B Isotope Fusion v1) -> Adversarial Counterexample Audit

Zero proprietary leaks, zero U+2014 em dashes, SHA-384 sealed receipts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any, Dict, List

GEM_SRC = Path("/home/cowboy/research/LLM-Research-Dashboard/src")
if str(GEM_SRC) not in sys.path:
    sys.path.insert(0, str(GEM_SRC))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.lauren_director import DEFAULT_OLLAMA_BASE, compute_gem_token_optics  # noqa: E402

BASE = Path("/home/cowboy/.local/share/gem-bicameral-os/models")
JDIR = BASE / "editorial_recruiting" / "journalism_desk"


def load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def rebuild_full_nonproprietary_dataset() -> Dict[str, Any]:
    c1_vet = load_json(BASE / "hiring/PRELOAD_VET_RECEIPT.json")
    c1_dos = load_json(BASE / "hiring/HIRING_DOSSIER.json")
    c2_vet = load_json(BASE / "hiring/ENG_PRELOAD_VET_RECEIPT.json")
    c2_dos = load_json(BASE / "hiring/ENG_HIRING_DOSSIER.json")
    har_rep = load_json(BASE / "editorial_recruiting/isotope_fusion/harriet_cross/harriet_v1_build_report.json")
    jul_rep = load_json(BASE / "editorial_recruiting/isotope_fusion/julian_aldridge/julian_v1_build_report.json")
    o_story = load_json(BASE / "oakes_creative/oakes_story_llama32/story_v1_build_report.json")
    o_muse = load_json(BASE / "oakes_creative/oakes_muse_gemma3/muse_v1_build_report.json")
    o_social = load_json(BASE / "oakes_creative/oakes_social_qwen35/social_v1_build_report.json")
    lauren = load_json(BASE / "lauren/lauren_v2_build_report.json")
    nadia = load_json(JDIR / "nadia_okafor/nadia_okafor_v1_build_report.json")
    beatrice = load_json(JDIR / "beatrice_lindholm/beatrice_lindholm_v1_build_report.json")

    def summarize_cohort_hires(dossier: Dict[str, Any]) -> List[Dict[str, Any]]:
        rows = []
        for role, hires in dossier["hired_roster"].items():
            for h in hires:
                wf = h.get("weight_f16_lora") or {}
                rows.append({
                    "staff_name": str(h["staff_name"]).splitlines()[0].strip(),
                    "role_code": role,
                    "title": h.get("role_title", "").replace(" Course", ""),
                    "ollama_tag": h["hired_ollama_tag"],
                    "hf_repo": h["hf_repo"],
                    "vendor_family": h["family"],
                    "f16_lora_enabled": bool(wf.get("enabled", False)),
                    "f16_lora_q4_cos": wf.get("q4_0_cos_retention"),
                    "f16_lora_f16_cos": wf.get("f16_cos_retention"),
                    "before_r1": f"{h['before_round1']['pass_count']}/{h['before_round1']['n_tasks']} ({h['before_round1']['mean_score']})",
                    "after_r1": f"{h['after_round1']['pass_count']}/{h['after_round1']['n_tasks']} ({h['after_round1']['mean_score']})",
                    "before_heldout": f"{h['before_heldout']['pass_count']}/{h['before_heldout']['n_tasks']} ({h['before_heldout']['mean_score']})",
                    "after_heldout": f"{h['after_heldout']['pass_count']}/{h['after_heldout']['n_tasks']} ({h['after_heldout']['mean_score']})",
                    "paired_8task_mcnemar": h.get("paired_8task_mcnemar"),
                })
        return rows

    def summarize_ed(rep: Dict[str, Any]) -> Dict[str, Any]:
        mr = rep.get("merge_receipt", {})
        ps = rep.get("paired_slices", {})
        return {
            "staff_name": rep["staff_name"],
            "title": rep["title"],
            "desk_name": rep.get("desk_name"),
            "active_latest_tag": rep.get("active_latest_tag"),
            "fused_v_tag": rep.get("fused_v_tag"),
            "promoted_to_latest": rep.get("promoted_to_latest"),
            "vision_attached": bool(rep.get("vision_attached")),
            "architecture": mr.get("architecture"),
            "merge_method": mr.get("method"),
            "n_isotopes_fused": mr.get("n_isotopes"),
            "merged_tensors": mr.get("merged_tensors"),
            "nan_count": mr.get("nan_count"),
            "inf_count": mr.get("inf_count"),
            "mean_rms_ratio": mr.get("mean_rms_ratio"),
            "applied_weights_by_key": rep.get("applied_weights_by_key"),
            "isotopes": [
                {"name": x["name"], "weight": x["weight"], "mean_cos_to_merged": x["mean_cos_to_merged"]}
                for x in mr.get("isotopes", [])
            ],
            "paired_all_12": ps.get("all_12"),
            "paired_disjoint_8": ps.get("disjoint_8"),
            "vision_test_pass": (rep.get("vision_test") or {}).get("pass"),
        }

    def summarize_oakes(rep: Dict[str, Any]) -> Dict[str, Any]:
        mr = rep.get("merge_receipt", {})
        sc = rep.get("scores", {})
        return {
            "staff_name": rep["staff_name"],
            "title": rep["title"],
            "desk_name": rep["desk_name"],
            "ollama_tag": rep["ollama_tag"],
            "vendor_family": rep["vendor_family"],
            "architecture": rep["arch"],
            "param_label": rep["param_label"],
            "vision_enabled": bool(rep.get("vision_enabled")),
            "n_isotopes_fused": mr.get("n_isotopes"),
            "merge_method": mr.get("method"),
            "merged_tensors": mr.get("merged_tensors"),
            "nan_count": mr.get("nan_count"),
            "mean_rms_ratio": mr.get("mean_rms_ratio"),
            "isotopes": [
                {"name": x["name"], "weight": x["weight"], "mean_cos_to_merged": x["mean_cos_to_merged"]}
                for x in mr.get("isotopes", [])
            ],
            "baseline_heldout": sc.get("baseline_heldout"),
            "fused_heldout_singleshot": sc.get("fused_heldout_singleshot"),
            "fused_heldout_director": sc.get("fused_heldout_director"),
            "paired_heldout_director_vs_baseline": sc.get("paired_heldout_director_vs_baseline"),
        }

    def summarize_journalist(rep: Dict[str, Any], audit_note: str) -> Dict[str, Any]:
        mr = rep["merge_receipt"]
        return {
            "staff_name": rep["staff_name"],
            "degree": rep["degree"],
            "title": rep["title"],
            "desk_name": rep["desk_name"],
            "desk_motto": rep["desk_motto"],
            "vendor_family": rep["vendor_family"],
            "architecture": rep["architecture"],
            "param_label": rep["param_label"],
            "license": rep["license"],
            "ollama_v1": rep["ollama_v1"],
            "ollama_latest": rep["ollama_latest"],
            "promoted_to_latest": rep["promoted_to_latest"],
            "gate_checks": rep["gate_checks"],
            "range_probe_rejected": rep["range_probe_rejected"],
            "vetted_isotopes_public": [
                {
                    "key": v["key"],
                    "hf_repo": v["hf_repo"],
                    "filename": v["filename"],
                    "role": v["role"],
                    "critical_findings": v["critical_findings"],
                    "verdict": v["verdict"],
                }
                for v in rep["vetted_isotopes"]
            ],
            "tournament_leaderboard": rep["tournament_leaderboard"],
            "applied_weights": rep["applied_weights"],
            "merge_summary": {
                "method": mr["method"],
                "n_isotopes": mr["n_isotopes"],
                "merged_tensors": mr["merged_tensors"],
                "nan_count": mr["nan_count"],
                "inf_count": mr["inf_count"],
                "mean_rms_ratio": mr["mean_rms_ratio"],
                "elapsed_s": mr["elapsed_s"],
                "isotopes": [
                    {"name": x["name"], "weight": x["weight"], "mean_cos_to_merged": x["mean_cos_to_merged"]}
                    for x in mr["isotopes"]
                ],
            },
            "paired_evaluation": rep["paired_evaluation"],
            "honest_audit_note": audit_note,
        }

    dataset = {
        "schema": "nuclide-public-hiring-fusion-dataset/v1.1",
        "organization": "Nuclide Research |||",
        "publication_scope": "100% NON-PROPRIETARY PUBLIC RESEARCH DATA (zero street addresses, zero local filesystem paths, zero private credentials, zero internal conversation IDs)",
        "compiled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_active_ecosystem_headcount": {
            "leadership_and_dept_heads": 5,
            "cohort_1_product_pmm_devrel": 6,
            "cohort_2_engineering": 8,
            "editorial_millet_desk": 2,
            "oakes_brand_creative_studio": 3,
            "specialist_directors_and_cmo_stack": 3,
            "journalism_desk_new_hires": 2,
            "total_active_plus_new_journalists": 29,
        },
        "cohorts": {
            "cohort_1_product_pmm_devrel": {
                "candidates_screened_hf": len(c1_vet.get("candidates", {})),
                "preload_supply_chain_criticals": 0,
                "hired_count": 6,
                "paired_8task_summary": c1_dos["cohort_paired_summary"],
                "hires": summarize_cohort_hires(c1_dos),
            },
            "cohort_2_engineering": {
                "candidates_vetted_hf": len(c2_vet.get("candidates", {})),
                "screening_slots": 16,
                "preload_supply_chain_criticals": 0,
                "hired_count": 8,
                "paired_8task_summary": c2_dos["cohort_paired_summary"],
                "heldout_only_summary": c2_dos["heldout_paired_summary"],
                "hires": summarize_cohort_hires(c2_dos),
            },
            "editorial_millet_desk": {
                "initial_candidates_screened_hf": 4,
                "initial_rejected": ["Ministral-3-3B", "Falcon3-3B"],
                "preload_supply_chain_criticals": 0,
                "hires": {
                    "harriet_cross": summarize_ed(har_rep),
                    "julian_aldridge": summarize_ed(jul_rep),
                },
            },
            "oakes_brand_creative_studio": {
                "hired_count": 3,
                "total_parent_isotopes_fused": 12,
                "hires": [summarize_oakes(o_story), summarize_oakes(o_muse), summarize_oakes(o_social)],
            },
            "specialist_director_lauren_v2": {
                "staff_name": "Lauren",
                "title": "Lead Marketing, Website & Graphic Design Director",
                "ollama_tag": "lauren:latest",
                "generation": lauren.get("generation"),
                "architecture": lauren.get("merge_receipt", {}).get("architecture"),
                "merge_method": lauren.get("merge_receipt", {}).get("method"),
                "weight_a_webdesign": lauren.get("merge_receipt", {}).get("weight_a"),
                "weight_b_graphic3d": lauren.get("merge_receipt", {}).get("weight_b"),
                "shared_tensors": lauren.get("tensor_compatibility", {}).get("shared_tensors"),
                "singleshot_summary": lauren.get("lauren_singleshot_summary"),
            },
            "journalism_desk_new_hires": {
                "nadia_okafor": summarize_journalist(
                    nadia,
                    "CGEM auto-pruned Llama3.2-3B-Arcee-Code-Math (60.0 < 65.0 floor, missing native chat_template, 2 token-repeat HTTP 500 aborts) to w=0.0000. Fused 3 surviving isotopes (255/255 tensors, 0 NaN, mean_rms_ratio=1.000753). Unseen held-out jumped 97.50 -> 100.00 (4/4, 0 em dashes, 0 leaks); all-8 rose 92.29 -> 96.25 (+3.96 pts, 0 regressions). Locked gate held :latest over partial privacy/hype echo on adversarial redaction test stats_aud_04, confirming small models require a deterministic 0-token post-redaction gate.",
                ),
                "beatrice_lindholm": summarize_journalist(
                    beatrice,
                    "Zero-download HTTP-Range header probe caught MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH having dims=1 mismatch before downloading. All 4 compatible Gemma-2-2B isotopes passed 4/4 (92.50-100.00) and merged via 4-isotope Riemannian Karcher SLERP (288/288 tensors, 0 NaN, mean_rms_ratio=1.000087, cosines 0.999837-0.999949). Calibration sharpness Phi_4 improved 0.6224 -> 0.6684 (+0.0460) and entropy fell 0.9880 -> 0.9022 nats. Locked gate flagged phil_ho_03 (85.0) due to a negation-blind regex false positive matching 'sentient' inside 'models are not sentient' (true semantic score 100.0; true all-8 pass 8/8, 97.50). Also logged one minor logical inversion of necessary vs sufficient conditions on phil_ho_01 (90.0).",
                ),
            },
        },
        "constitutional": constitutional_metadata(),
    }

    txt = json.dumps(dataset, indent=2)
    FORBIDDEN = ["/home/", "/usr/", "3514", "Kansas City", "64111", "0cc8118c", "602a45e8", "8e114098", "fd924ed3", "\u2014", "Kloster-Cubed", "poetry-archive"]
    leaks = [t for t in FORBIDDEN if t in txt]
    assert not leaks, f"PRIVACY LEAK IN PUBLIC DATASET: {leaks}"

    dataset["receipt_sha384"] = canonical_sha384(dataset)
    out_p = JDIR / "NUCLIDE_PUBLIC_HIRING_FUSION_DATASET.json"
    out_p.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    print(f"[dataset] Finalized {out_p.name} ({out_p.stat().st_size} B, 0 leaks, sha384={dataset['receipt_sha384'][:16]}...)", flush=True)
    return dataset


def query_local(model: str, prompt: str, num_predict: int = 420, keep_alive: Any = "10m") -> Dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": keep_alive,
        "logprobs": True,
        "top_logprobs": 6,
        "options": {
            "temperature": 0.35,
            "top_p": 0.90,
            "repeat_penalty": 1.08,
            "num_predict": num_predict,
            "num_ctx": 3072,
        },
    }
    t0 = time.time()
    req = urllib.request.Request(
        f"{DEFAULT_OLLAMA_BASE}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = round(time.time() - t0, 2)
    txt = str((data.get("message") or {}).get("content", "")).strip()
    lp = data.get("logprobs") or []
    opt = compute_gem_token_optics(lp, tau=0.12) if lp else {}
    return {
        "model": model,
        "latency_s": dt,
        "phi4": round(float(opt.get("mean_phi4", 0.0) or 0.0), 4),
        "a_tau": round(float(opt.get("mean_a_tau", 0.0) or 0.0), 4),
        "entropy_nats": round(float(opt.get("mean_entropy_nats", 0.0) or 0.0), 4),
        "em_dashes": txt.count("\u2014"),
        "text": txt,
    }


def run_newsroom() -> None:
    ds = rebuild_full_nonproprietary_dataset()
    n_data = ds["cohorts"]["journalism_desk_new_hires"]["nadia_okafor"]
    b_data = ds["cohorts"]["journalism_desk_new_hires"]["beatrice_lindholm"]

    nadia_assignments = [
        (
            "sec1_hiring_funnel_and_hf_selection",
            "Draft Section 1 (180-230 words) of our co-authored public non-proprietary article for Nuclide Research |||. "
            "Focus strictly on the hiring funnel and how open-weight models were selected from Hugging Face. "
            "Use ONLY these verified numbers: 29 total active roles (5 leadership/department heads, 6 Cohort #1 Product/PMM/DevRel "
            "hired from 12 Hugging Face candidates across 5 vendor families, 8 Cohort #2 cross-family engineers hired from 13 unique vetted "
            "models across 16 screening slots in 4 disciplines, 2 Millet editorial specialists hired from 4 candidates after rejecting "
            "Ministral-3-3B and Falcon3-3B, 3 Oakes creative studio specialists fused from 12 parent isotopes, 3 local marketing/director models "
            "including Lauren v2, plus 2 newly fused journalists). Every GGUF passed Layer-1 static supply-chain vetting with 0 critical findings. "
            "Zero-download HTTP-Range header probes caught two 1-tensor shape mismatches before download (Dolphin3.0-Llama3.2-3B and "
            "MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH). Zero em dashes, zero hype, zero street addresses or file paths."
        ),
        (
            "sec2_training_mcnemar_and_f14",
            "Draft Section 2 (190-240 words) analyzing Nuclide Research's training results, paired McNemar statistics, weak cells, and "
            "Counterexample F14. Use ONLY these verified figures: Cohort #1 reached 22/24 (91.7%) on unseen held-out exams (Lena Cho, "
            "Nora Hale, Miles Bennett, Owen Mercer all 4/4 at 100.0; Sam Reed 4/4 at 98.25), yet across all 48 paired items total pass moved "
            "40/48 -> 39/48 (+4 wins, -5 regressions, exact McNemar p = 1.0). Cohort #2 Engineering tested executable C99 (ASan/UBSan), Python, "
            "security, and strict-CSP HTML: held-out rose 15/32 -> 17/32 (+5:-3, p = 0.7266) while all-64 moved 39/64 -> 37/64 (+6:-8, p = 0.7905). "
            "Systems hit 7/8 (Jack Thompson 4/4 = 100.0, Priya Nair 3/4 = 95.0) and UI hit 6/8, while AI Security scored 1/8 (0/4 and 1/4). "
            "On two Q4_0 weight-level PyTorch LoRA builds (Miles Bennett on Qwen2.5-1.5B and Caleb Foster on Qwen2.5-Coder-1.5B), Counterexample F14 "
            "showed naive Q4_0 kept only 0.0743 and 0.0741 cosine retention across 12 patched tensors; upgrading those 12 tensors to F16 restored "
            "0.99688 and 0.99834. Explain what these honest numbers prove and what they do not prove. Zero em dashes, zero hype."
        ),
        (
            "sec3_isotope_fusion_telemetry",
            "Draft Section 3 (190-240 words) reporting the quantitative telemetry of Isotope Fusion (Calibration-Guided Evolutionary Merging, CGEM) "
            "across Nuclide Research. Use ONLY these verified numbers: CGEM scores same-backbone Q8_0 parent isotopes on domain auditions using "
            "rubric accuracy plus GEM distributional geometry (A_tau, Phi_4, entropy H), automatically pruning any isotope below the 65.0 floor "
            "to weight 0.0000 and capping max single-parent share at 0.55, then merges surviving tensors via streaming Riemannian Karcher SLERP "
            "with 0 NaN and 0 Inf before quantizing to Q4_K_M. Verified company builds: Lauren v2 (Qwen3.5-4B, 2 isotopes 85%/15%, 426 tensors, 5/6 = 98.33); "
            "Julian Aldridge (Gemma-3-4B, 4 isotopes, 444 tensors, cosines 0.9995-0.9999, 11/12 = 95.08 -> 12/12 = 98.42, live BF16 vision PASS, "
            "one logged typo 'CFEM'); Harriet Cross (Llama-3.2-3B, 255 tensors; Deep-Reasoning-Hermes-3 scored 51.50 and was pruned to w=0.0000; "
            "2-isotope merge rose 87.25 -> 94.92, +7.67 pts, 8/8 = 96.88 unseen disjoint, :latest held over 1 stray codename echo); Oakes Studio fused "
            "Theo Callahan (3 Llama-3.2-3B isotopes), Clara Vermeer (4 Gemma-3-4B isotopes + vision), and Maya Linwood (5 Qwen3.5-4B isotopes + vision). "
            "Zero em dashes, zero hype."
        ),
        (
            "sec4_nadia_own_build_audit",
            "Draft Section 4 (180-230 words) reporting the statistical audit of YOUR OWN recruiting, training, and Isotope Fusion build "
            "(Nadia Okafor, M.S. Statistical Analysis, Meta Llama-3.2-3B, 3.21B, millet-stats:v1). Use ONLY these verified facts: "
            "Four Q8_0 Llama-3.2-3B isotopes passed Layer-1 vetting (0 criticals) and 255/255 tensor parity. In Stage 3 tournament: "
            "bartowski/Llama-3.2-3B-Instruct scored 90.42 (3/4, Phi_4=0.7548 -> w=0.3877), Reasoning-Llama-3.2-3B-Math-Instruct-RE1 scored "
            "88.75 (2/4, Phi_4=0.7333 -> w=0.3253), LLM-Data-Science-Llama3.2-3B scored 85.83 (2/4, Phi_4=0.6825 -> w=0.2870), while "
            "Llama3.2-3B-Arcee-Code-Math lacked a native chat_template, triggered two token-repeat HTTP 500 aborts, scored 60.0 (<65.0 floor, "
            "overconfident Phi_4=0.9550, A_tau=1.02), and was auto-pruned to w=0.0000. Your 3-isotope Karcher SLERP merged 255/255 tensors "
            "(0 NaN, mean_rms_ratio=1.000753, parent cosines 0.9980-0.9993). Apples-to-apples Q4_K_M pre- vs post-fusion: unseen held-out rose "
            "97.50 -> 100.00 (4/4, 0 em dashes, 0 leaks); all-8 rose 92.29 -> 96.25 (+3.96 pts, 0 regressions, McNemar p=1.0, Swellmark R100 "
            "35.73 -> 37.11). Your locked gate honestly held :latest because on adversarial redaction test stats_aud_04 you stripped the street "
            "number and local path but echoed one city name and one hype word, proving small models need a deterministic 0-token post-redaction "
            "gate. Zero em dashes, zero hype."
        ),
    ]

    beatrice_assignments = [
        (
            "sec5_epistemic_architecture",
            "Draft Section 5 (180-230 words) of our co-authored public non-proprietary article for Nuclide Research ||| from your perspective "
            "as a philosopher and mathematician. Unpack the epistemic architecture behind open-weight hiring: (1) why the axiom "
            "'measurement != evidence != belief update != action' prevents raw leaderboard scores from being mistaken for deployment readiness; "
            "(2) why cross-family selection (gamma_ID = 0 across Meta Llama, Google Gemma, Alibaba Qwen, IBM Granite, Microsoft Phi, and OpenCoder) "
            "acts like independent witnesses reducing correlated error compared to single-vendor monoculture; and (3) why Counterexample F30 "
            "shows that 0 critical static GGUF vetting findings is a necessary syntactic hygiene condition, not a sufficient mathematical proof "
            "that hidden weight triggers do not exist, making live runtime monitoring mandatory. Zero em dashes, zero hype."
        ),
        (
            "sec6_geometry_of_fusion",
            "Draft Section 6 (180-230 words) explaining the mathematical intuition behind Isotope Fusion (CGEM) and distributional calibration. "
            "Cover clearly: (1) why streaming Riemannian Karcher spherical linear interpolation (SLERP) on the unit hypersphere preserves tensor "
            "norms (empirical mean_rms_ratio 1.0001 to 1.0008, parent cosines 0.9968 to 0.9999) whereas flat Euclidean averaging cuts inside the "
            "sphere and shrinks weight magnitudes; (2) how Kloster Accessible Volume A_tau(p) counts viable token hypotheses above threshold tau "
            "while quartic sharpness Phi_4(p) = M_4^(1/4) measures concentration, distinguishing healthy calibrated breadth from overconfident collapse "
            "(illustrated by Arcee-Code-Math hitting Phi_4=0.9550 and A_tau=1.02 while scoring only 60.0); and (3) how Harriet Cross's v2 "
            "negative-prompting ablation (adding a 6th prohibition guardrail dropped two passing scores from 100 to 85) illustrates bounded "
            "attention and negative-constraint crowding in compact 3B networks. Zero em dashes, zero hype."
        ),
        (
            "sec7_beatrice_own_build_and_reflexivity",
            "Draft Section 7 (190-240 words) reflecting on YOUR OWN recruiting, training, and Isotope Fusion build (Beatrice Lindholm, "
            "M.A. Philosophy & Mathematics, Google Gemma-2-2B, 2.61B, millet-philmath:v1) and the philosophical meaning of reflexive reporting. "
            "Use ONLY these verified facts: A zero-download HTTP-Range probe first rejected MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH "
            "for a 1-tensor shape mismatch. Four exact-match Gemma-2-2B Q8_0 isotopes (288/288 tensors, 0 critical vet findings) all cleared "
            "4/4 in Stage 3: MergeBench-Math (100.0 -> w=0.2753), Gemma-2-2B-Opus-Instruct (97.50 -> w=0.2581), Tergel-Math (95.00 -> w=0.2481), "
            "and Gemma-2-2B-IT anchor (92.50 -> w=0.2185). Streaming 4-isotope Karcher SLERP merged 288/288 tensors with 0 NaN, "
            "mean_rms_ratio=1.000087, and parent cosines 0.999837 to 0.999949. Post-fusion calibration sharpened cleanly (Phi_4 0.6224 -> 0.6684, "
            "entropy 0.9880 -> 0.9022 nats, 0 em dashes, 0 privacy leaks). Explain two honest audit findings from your graduation exam: "
            "(a) your locked gate flagged phil_ho_03 (85.0) due to a negation-blind regex matching a forbidden word inside your explicit denial "
            "that models possess consciousness or sentience (true semantic pass 8/8, 97.50), illustrating Goodhart's law and brittle lexical checks; "
            "and (b) a minor logical slip on phil_ho_01 (90.0) inverting necessary vs sufficient wording. Close clearly on non-sentience "
            "(sentience_claimed=False, advisory_only=True): staff titles organize functional computational labor, not moral agency. "
            "Zero em dashes, zero hype."
        ),
    ]

    results: Dict[str, Any] = {
        "contract": "nuclide-journalism-newsroom-drafts/v1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_sha384": ds["receipt_sha384"],
        "nadia_sections": [],
        "beatrice_sections": [],
        "harriet_audit": None,
    }

    print("=== NADIA OKAFOR (millet-stats:v1) DRAFTING 4 SECTIONS ===", flush=True)
    for i, (sid, prompt) in enumerate(nadia_assignments):
        ka = 0 if i == len(nadia_assignments) - 1 else "10m"
        res = query_local("millet-stats:v1", prompt, num_predict=420, keep_alive=ka)
        res["section_id"] = sid
        results["nadia_sections"].append(res)
        print(f"  [Nadia] {sid:36s} {len(res['text'].split()):3d}w phi4={res['phi4']:.3f} em={res['em_dashes']} {res['latency_s']}s", flush=True)

    print("=== BEATRICE LINDHOLM (millet-philmath:v1) DRAFTING 3 SECTIONS ===", flush=True)
    for i, (sid, prompt) in enumerate(beatrice_assignments):
        ka = 0 if i == len(beatrice_assignments) - 1 else "10m"
        res = query_local("millet-philmath:v1", prompt, num_predict=420, keep_alive=ka)
        res["section_id"] = sid
        results["beatrice_sections"].append(res)
        print(f"  [Beatrice] {sid:36s} {len(res['text'].split()):3d}w phi4={res['phi4']:.3f} em={res['em_dashes']} {res['latency_s']}s", flush=True)

    print("=== HARRIET CROSS (millet-critic:v1) ADVERSARIAL COUNTEREXAMPLE AUDIT ===", flush=True)
    digest_for_harriet = "\n\n".join(
        [f"[{s['section_id']} - Nadia]\n{s['text'][:550]}" for s in results["nadia_sections"]]
        + [f"[{s['section_id']} - Beatrice]\n{s['text'][:550]}" for s in results["beatrice_sections"]]
    )
    harriet_prompt = (
        "Audit these draft excerpts written by Nadia Okafor (Statistical Analysis) and Beatrice Lindholm "
        "(Philosophy & Mathematics) for our non-proprietary Nuclide Research ||| public article. "
        "Return 4 crisp bullet points: (1) any overstated claim or missing statistical caveat; "
        "(2) any logical or technical inaccuracy to tighten before publication; "
        "(3) any privacy/hype/tone risk; and (4) the single strongest counterexample that makes the article more credible. "
        "Zero em dashes, zero hype.\n\n" + digest_for_harriet
    )
    h_res = query_local("millet-critic:v1", harriet_prompt, num_predict=320, keep_alive=0)
    results["harriet_audit"] = h_res
    print(f"  [Harriet] audit {len(h_res['text'].split()):3d}w phi4={h_res['phi4']:.3f} em={h_res['em_dashes']} {h_res['latency_s']}s", flush=True)

    results["constitutional"] = constitutional_metadata()
    results["receipt_sha384"] = canonical_sha384(results)
    out_path = JDIR / "NEWSROOM_DRAFTS_RECEIPT.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote {out_path} (sha384={results['receipt_sha384'][:16]}...)", flush=True)


if __name__ == "__main__":
    run_newsroom()
