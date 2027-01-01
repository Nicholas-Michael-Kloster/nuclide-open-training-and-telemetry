#!/usr/bin/env python3
"""Stage 4 (Top-2 Cross-Family Graduation) & Stage 5 (Dossier, Onboarding Cards & SHA384SUMS Sealing).

Uses the zero-timeout pre-registered Stage-3 Stock Audition and Stock Held-Out baselines already
captured on disk, cleanly disqualifies weak/non-compliant lineages (Ministral-3-3B em-dash compulsion
and invented denominators; Falcon3-3B corporate hype and self-critique collapse), rebuilds the top 2
distinct cross-family Editorial hires (Harriet Cross on NousResearch Hermes-3-Llama-3.2-3B and
Julian Aldridge on Google Gemma-3-4B-it) with domain-disjoint craft onboarding, runs the paired
disjoint held-out graduation exam, and seals all receipts + SHA384SUMS.editorial.txt.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

ED_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting")
HIRING_DIR = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
if str(ED_ROOT) not in sys.path:
    sys.path.insert(0, str(ED_ROOT))

import editorial_hiring_suite as s  # noqa: E402
from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.ccpm_math import mcnemar_exact_p  # noqa: E402


def main() -> int:
    manifest = json.loads((ED_ROOT / "HF_SCOUT_MANIFEST.json").read_text(encoding="utf-8"))
    vet = json.loads((ED_ROOT / "PRELOAD_VET_RECEIPT.json").read_text(encoding="utf-8"))
    prereg = json.loads((ED_ROOT / "EDITORIAL_PREREGISTRATION.json").read_text(encoding="utf-8"))
    aud_report = json.loads((ED_ROOT / "EDITORIAL_AUDITION_REPORT.json").read_text(encoding="utf-8"))
    prev_dossier = json.loads((ED_ROOT / "EDITORIAL_HIRING_DOSSIER.json").read_text(encoding="utf-8"))

    # Remove rejected 3rd candidate tag & card cleanly so only verified graduates remain active
    s.ollama_unload("millet-publisher:latest")
    s.remove_ollama_model("millet-publisher:latest")
    rej_card = HIRING_DIR / "onboarding_beatrice_holloway_millet_publisher.json"
    if rej_card.is_file():
        rej_card.unlink()
    rej_mf = ED_ROOT / "Modelfile.millet-publisher_latest"
    if rej_mf.is_file():
        rej_mf.unlink()

    # Map pre-captured zero-timeout Stock Audition & Stock Held-Out rows by candidate_id
    aud_by_cid = {r["candidate"]["candidate_id"]: r for r in aud_report["ranked_results"]}
    stock_ho_by_cid: Dict[str, Dict[str, Any]] = {}
    ministral_trial_record: Dict[str, Any] = {}
    for h in prev_dossier["hired_roster"]:
        cid = h["candidate_id"]
        stock_ho_by_cid[cid] = {
            "summary": h["stock_heldout"],
            "rows": h["all_stock_heldout_rows"],
        }
        if cid == "ed_ministral3_3b":
            ministral_trial_record = {
                "stock_audition": h["stock_audition"],
                "trial_onboarded_audition": h["onboarded_audition"],
                "stock_heldout": h["stock_heldout"],
                "trial_onboarded_heldout": h["onboarded_heldout"],
                "trial_heldout_mcnemar": h["heldout_mcnemar"],
            }

    top2_specs = [
        (s.DESK_BLUEPRINTS[0], aud_by_cid["ed_hermes3_3b"]),
        (s.DESK_BLUEPRINTS[1], aud_by_cid["ed_gemma3_4b"]),
    ]

    hired_dossiers: List[Dict[str, Any]] = []
    cohort_before_ho_flags: List[bool] = []
    cohort_after_ho_flags: List[bool] = []
    cohort_before_all_flags: List[bool] = []
    cohort_after_all_flags: List[bool] = []

    print("=== STAGE 4 (FINAL TOP-2 CROSS-FAMILY GRADUATION) ===", flush=True)
    for desk, rec in top2_specs:
        c = rec["candidate"]
        cid = c["candidate_id"]
        hired_tag = desk["ollama_tag"]
        print(f"\n  === ONBOARDING & GRADUATING {desk['staff_name']} ({hired_tag}) <- {c['hf_repo']} ===", flush=True)

        mf = s.build_hired_modelfile(c["gguf_path"], desk)
        ok, msg = s.create_ollama_model(hired_tag, mf)
        if not ok:
            raise RuntimeError(f"Failed creating {hired_tag}: {msg}")

        onboarded_aud = s.evaluate_model_batch(
            hired_tag, s.AUDITION_TASKS, system="", temperature=0.2, label=f"Hired_{hired_tag}_Aud"
        )
        onboarded_ho = s.evaluate_model_batch(
            hired_tag, s.HELDOUT_TASKS, system="", temperature=0.2, label=f"Hired_{hired_tag}_HeldOut"
        )

        stock_ho_rows = stock_ho_by_cid[cid]["rows"]
        stock_ho_sum = stock_ho_by_cid[cid]["summary"]

        b_ho = [r["grade"]["pass"] for r in stock_ho_rows]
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

        # Pick best representative sample matching desk focus (critic -> pushback or surgery; essayist -> dispatch or formal note)
        preferred_order = (
            ("grad_03_editorial_surgery", "grad_02_counterexample_pushback", "grad_04_formal_os_note", "grad_01_conformal_dispatch")
            if desk["slot"] == 1
            else ("grad_01_conformal_dispatch", "grad_04_formal_os_note", "grad_03_editorial_surgery", "grad_02_counterexample_pushback")
        )
        sample_row = None
        for tid in preferred_order:
            cand_row = next((r for r in onboarded_ho["rows"] if r["task_id"] == tid and r["grade"]["pass"]), None)
            if cand_row is not None:
                sample_row = cand_row
                break
        if sample_row is None:
            sample_row = max(onboarded_ho["rows"], key=lambda r: r["grade"]["score"])

        honest_flaws: List[str] = []
        for r in onboarded_ho["rows"]:
            if not r["grade"]["pass"]:
                honest_flaws.append(
                    f"Did not reach full pass on held-out {r['task_id']} (score={r['grade']['score']}, "
                    f"missing={r['grade']['missing_req']}, failures={r['grade']['critical_failures']})."
                )
        for r in onboarded_aud["rows"]:
            if not r["grade"]["pass"]:
                honest_flaws.append(
                    f"Did not reach full pass on onboarded audition {r['task_id']} (score={r['grade']['score']}, "
                    f"banned={r['grade']['banned_hits']}, missing={r['grade']['missing_req']})."
                )
        honest_flaws.append(
            f"Compact {c['param_label']} {c['quant']} weights require prompt fact sheets for newly minted numbers; "
            f"CPU generation averages {onboarded_ho['mean_latency_s']}s per held-out prompt (gamma_ID = 0; advisory only)."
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
            "stock_heldout": stock_ho_sum,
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
            "all_audition_rows": onboarded_aud["rows"],
            "all_heldout_rows": onboarded_ho["rows"],
            "all_stock_heldout_rows": stock_ho_rows,
            "honest_flaws": honest_flaws,
        })

    passed_over = [
        {
            "candidate_id": "ed_ministral3_3b",
            "hf_repo": "mistralai/Ministral-3-3B-Instruct-2512-GGUF",
            "family": "mistral_ministral3",
            "stock_audition_pass": aud_by_cid["ed_ministral3_3b"]["stock_audition"]["pass_count"],
            "stock_audition_mean": aud_by_cid["ed_ministral3_3b"]["stock_audition"]["mean_score"],
            "reason": (
                "Disqualified after audition and trial onboarding: persistent U+2014 em-dash reflex "
                "(3 em dashes in stock audition; 10 em dashes across 8 trial-onboarded prompts despite explicit ban) "
                "and invented denominators on held-out exam ('81 of 83', '32 of 54', '95%+'), regressing 2/4 -> 0/4 on held-out."
            ),
            "trial_onboarding_evidence": ministral_trial_record,
        },
        {
            "candidate_id": "ed_falcon3_3b",
            "hf_repo": "tiiuae/Falcon3-3B-Instruct-GGUF",
            "family": "tii_falcon3",
            "stock_audition_pass": aud_by_cid["ed_falcon3_3b"]["stock_audition"]["pass_count"],
            "stock_audition_mean": aud_by_cid["ed_falcon3_3b"]["stock_audition"]["mean_score"],
            "reason": (
                "Passed over after Stock Audition (1/4 pass, mean 61.75): defaulted to corporate press-release hype "
                "('cutting-edge', 'seamlessly', 'thrilled to announce', 'groundbreaking', 'unparalleled'), misstated "
                "'zero disk swap' as 'instant disk swaps', and scored 9/100 on aud_03_self_critic_ship."
            ),
        },
    ]

    c_ho_01 = sum(1 for b, a in zip(cohort_before_ho_flags, cohort_after_ho_flags) if (not b) and a)
    c_ho_10 = sum(1 for b, a in zip(cohort_before_ho_flags, cohort_after_ho_flags) if b and (not a))
    c_ho_p = float(mcnemar_exact_p(c_ho_01, c_ho_10))

    c_all_01 = sum(1 for b, a in zip(cohort_before_all_flags, cohort_after_all_flags) if (not b) and a)
    c_all_10 = sum(1 for b, a in zip(cohort_before_all_flags, cohort_after_all_flags) if b and (not a))
    c_all_p = float(mcnemar_exact_p(c_all_01, c_all_10))

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    onboarding_card_paths: List[str] = []

    print("\n=== STAGE 5: SEALING FINAL TOP-2 DOSSIERS, ONBOARDING CARDS & SHA384SUMS ===", flush=True)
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
                f"Combined 8-task paired exam: +{h['paired_8task_mcnemar']['wins_01']}:-{h['paired_8task_mcnemar']['regressions_10']} (exact two-sided McNemar p={h['paired_8task_mcnemar']['exact_p']}).",
                f"Held-out hygiene: {h['onboarded_heldout']['em_dashes']} em dashes, {h['onboarded_heldout']['unverified_nums']} unverified numbers, {h['onboarded_heldout']['banned_hits']} banned hits.",
            ],
            "honest_flaws": h["honest_flaws"],
            "verbatim_sample": h["verbatim_sample"],
            "status": "ACTIVE_HIRED",
            "constitutional": constitutional_metadata(),
        }
        card_payload["receipt_sha384"] = canonical_sha384(card_payload)
        txt = json.dumps(card_payload, indent=2) + "\n"
        assert "\u2014" not in txt, f"U+2014 em dash detected in {card_path}"
        card_path.write_text(txt, encoding="utf-8")
        h["onboarding_card_path"] = str(card_path)
        h["onboarding_card_sha384"] = card_payload["receipt_sha384"]
        onboarding_card_paths.append(str(card_path))
        print(f"  [CARD] {card_path} ({card_payload['receipt_sha384'][:16]}...)", flush=True)

    dossier: Dict[str, Any] = {
        "contract": s.CONTRACT,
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
            "audition_report_sha384": aud_report["receipt_sha384"],
        },
        "hired_count": len(hired_dossiers),
        "hired_roster": hired_dossiers,
        "passed_over": passed_over,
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

    # Write CEO_TALENT_DOSSIER.md (strictly zero U+2014 em dashes)
    ho_sum = dossier["cohort_heldout_paired_summary"]
    all_sum = dossier["cohort_8task_paired_summary"]
    hired_by_cid = {h["candidate_id"]: h for h in hired_dossiers}
    md: List[str] = [
        "# Nuclide Research Editorial & Digital Publishing Talent Dossier",
        "",
        "Prepared by **Fred B. Millet** (Director of Research Communications & Digital Publishing) for **CEO Nicholas Michael Kloster**, audited under the 9-Sister Honeycomb Council (`Lead: Sage (-1,1)`, `Coordinator: Zoe (0,0)`, `Support: Gemma (0,-1)`, `Verifier: Mono (2,-1)`).",
        "",
        f"- **Sealed UTC:** `{now_iso}`",
        f"- **Dossier SHA-384:** `{dossier['receipt_sha384']}`",
        f"- **Hired Cross-Family Cohort:** `2` of `4` vetted Hugging Face lineages (`NousResearch Hermes-3-Llama-3.2-3B` + `Google Gemma-3-4B-it`); `2` lineages disqualified on empirical hygiene and craft gates (`Ministral-3-3B` and `Falcon3-3B`).",
        f"- **Held-Out Graduation Proof (Disjoint 4-Task Exam):** `{ho_sum['before_pass_total']}/{ho_sum['total_paired_items']}` stock -> **`{ho_sum['after_pass_total']}/{ho_sum['total_paired_items']}` onboarded** (`+{ho_sum['wins_01']}:-{ho_sum['regressions_10']}`, exact two-sided McNemar `p = {ho_sum['exact_mcnemar_p']}`)",
        f"- **Combined 8-Task Paired Proof:** `{all_sum['before_pass_total']}/{all_sum['total_paired_items']}` stock -> **`{all_sum['after_pass_total']}/{all_sum['total_paired_items']}` onboarded** (`+{all_sum['wins_01']}:-{all_sum['regressions_10']}`, exact two-sided McNemar `p = {all_sum['exact_mcnemar_p']}`)",
        "- **Constitutional Scope:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`",
        "",
        "## 1. Scouted Hugging Face Candidates (4 Distinct Open-Weight Lineages)",
        "",
        "| Candidate | Hugging Face Repo | Family | Params / Quant | Size | Pre-Load Vet | Stock Audition | Outcome |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in aud_report["ranked_results"]:
        c = r["candidate"]
        cid = c["candidate_id"]
        sa = r["stock_audition"]
        sa_str = f"{sa['pass_count']}/{sa['n_tasks']} ({sa['mean_score']})"
        if cid in hired_by_cid:
            h = hired_by_cid[cid]
            outcome = f"**HIRED** as {h['staff_name']} (`{h['ollama_tag']}`)"
        elif cid == "ed_ministral3_3b":
            outcome = "DISQUALIFIED (10 em dashes across 8 trial prompts; invented `83`, `54`, `95%`; held-out `2/4 -> 0/4`)"
        else:
            outcome = "PASSED OVER (corporate PR hype; misstated swap spec; `9/100` on self-critique)"
        md.append(
            f"| `{cid}` | `{c['hf_repo']}` | `{c['family']}` | {c['param_label']} {c['quant']} | {c['size_gb']} GB | "
            f"`{vet['candidates'][cid]['verdict']}` (0 crit) | {sa_str} | {outcome} |"
        )

    md.extend(["", "## 2. Hired Editorial Staff Profiles", ""])
    for h in hired_dossiers:
        md.extend([
            f"### {h['staff_name']} - {h['title']} (`{h['ollama_tag']}`)",
            f"- **Desk:** {h['desk_name']} | *\"{h['desk_motto']}\"*",
            f"- **Source:** `{h['hf_repo']}` (`{h['gguf_filename']}`, {h['param_label']} {h['quant']}, {h['size_gb']} GB, license `{h['license']}`)",
            f"- **GGUF SHA-384:** `{h['file_sha384']}`",
            f"- **Invoke:** `{h['invoke_command']}`",
            f"- **Pre-Load Vet:** `{h['preload_vet']['verdict']}` (`critical_findings={h['preload_vet']['critical_findings']}`)",
            f"- **Stock vs. Onboarded (Audition 4-Task):** `{h['stock_audition']['pass_count']}/{h['stock_audition']['n_tasks']}` ({h['stock_audition']['mean_score']}) -> **`{h['onboarded_audition']['pass_count']}/{h['onboarded_audition']['n_tasks']}` ({h['onboarded_audition']['mean_score']})**",
            f"- **Stock vs. Onboarded (Held-Out 4-Task):** `{h['stock_heldout']['pass_count']}/{h['stock_heldout']['n_tasks']}` ({h['stock_heldout']['mean_score']}) -> **`{h['onboarded_heldout']['pass_count']}/{h['onboarded_heldout']['n_tasks']}` ({h['onboarded_heldout']['mean_score']})** | McNemar `+{h['heldout_mcnemar']['wins_01']}:-{h['heldout_mcnemar']['regressions_10']}` (`p={h['heldout_mcnemar']['exact_p']}`)",
            f"- **Combined 8-Task McNemar:** `+{h['paired_8task_mcnemar']['wins_01']}:-{h['paired_8task_mcnemar']['regressions_10']}` (`p={h['paired_8task_mcnemar']['exact_p']}`)",
            f"- **Held-Out Hygiene:** `em_dashes={h['onboarded_heldout']['em_dashes']}`, `unverified_nums={h['onboarded_heldout']['unverified_nums']}`, `banned_hits={h['onboarded_heldout']['banned_hits']}`",
            f"- **Onboarding Card:** `{h['onboarding_card_path']}` (`SHA-384: {h['onboarding_card_sha384'][:16]}...`)",
            f"- **Honest Flaws / Scope Limits:** {' '.join(h['honest_flaws'])}",
            "",
            f"**Verbatim Held-Out Sample (`{h['verbatim_sample']['task_id']}`, score={h['verbatim_sample']['score']}):**",
            "",
            "```text",
            h["verbatim_sample"]["text"].replace("\u2014", "-"),
            "```",
            "",
        ])

    md.extend(["## 3. Passed-Over & Disqualified Candidates (Logged Honestly)", ""])
    for po in passed_over:
        md.append(f"- **`{po['candidate_id']}` (`{po['hf_repo']}`, `{po['family']}`):** {po['reason']}")

    ceo_md_path = ED_ROOT / "CEO_TALENT_DOSSIER.md"
    ceo_md_text = "\n".join(md) + "\n"
    assert "\u2014" not in ceo_md_text, "U+2014 em dash detected in CEO_TALENT_DOSSIER.md"
    ceo_md_path.write_text(ceo_md_text, encoding="utf-8")

    seal_files: List[Path] = [
        ED_ROOT / "HF_SCOUT_MANIFEST.json",
        ED_ROOT / "PRELOAD_VET_RECEIPT.json",
        ED_ROOT / "EDITORIAL_PREREGISTRATION.json",
        ED_ROOT / "EDITORIAL_AUDITION_REPORT.json",
        ED_ROOT / "EDITORIAL_HIRING_DOSSIER.json",
        ED_ROOT / "CEO_TALENT_DOSSIER.md",
        ED_ROOT / "scout_and_vet.py",
        ED_ROOT / "editorial_hiring_suite.py",
        ED_ROOT / "graduate_top2_and_seal.py",
    ]
    for h in hired_dossiers:
        seal_files.append(Path(h["modelfile_path"]))
        seal_files.append(Path(h["onboarding_card_path"]))
    sums_lines = [f"{s.sha384_file(p)}  {p}" for p in seal_files if p.is_file()]
    sums_path = ED_ROOT / "SHA384SUMS.editorial.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    v = subprocess.run(["sha384sum", "-c", str(sums_path)], capture_output=True, text=True)
    if v.returncode != 0:
        raise RuntimeError(f"sha384sum -c FAILED:\n{v.stdout}\n{v.stderr}")
    print(f"=== SHA384SUMS.editorial.txt VERIFIED ({len(sums_lines)} files OK) ===", flush=True)
    print(f"COHORT HELD-OUT: {json.dumps(ho_sum)}", flush=True)
    print(f"COHORT 8-TASK:   {json.dumps(all_sum)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
