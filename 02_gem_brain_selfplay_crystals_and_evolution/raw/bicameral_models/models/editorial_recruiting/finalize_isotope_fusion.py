#!/usr/bin/env python3
"""Finalize Isotope Fusion (CGEM):
  1. Run Julian Aldridge (`millet-essayist:latest`) live BF16 multimodal vision test on
     `/home/cowboy/research/nuclide-research.com/og-papers-library-1200x630.png`.
  2. Run Harriet Cross Generation 2 (`millet-critic:v2`) Evolution Ledger refinement on her
     SLERP-fused `Llama-3.2-3B` weights (`harriet-brain-llama32-3b-Q4_K_M.gguf`) and
     evaluate all 12 pre-registered tasks paired against `millet-critic:pre-fusion`
     (exact two-sided McNemar p, strict zero-em-dash / zero-banned-hit / zero-regression gate).
  3. Seal all reports, onboarding cards, and SHA384SUMS manifests cleanly.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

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
from caustic.gguf_patch import file_sha384  # noqa: E402
from caustic.lauren_brain_merger import ISOTOPE_FUSION_NAME, ISOTOPE_FUSION_TECHNICAL_NAME  # noqa: E402
from caustic.lauren_director import (  # noqa: E402
    LaurenEvolutionLedger,
    query_ollama_with_gem_optics,
    register_ollama_model,
)

import editorial_hiring_suite as ehs  # noqa: E402
import run_editorial_isotope_fusion as reif  # noqa: E402


def run_julian_vision_check() -> Dict[str, Any]:
    jdir = FUSION_ROOT / "julian_aldridge"
    rep_path = jdir / "julian_v1_build_report.json"
    jrep = json.loads(rep_path.read_text(encoding="utf-8"))

    shot_candidates = [
        Path("/home/cowboy/research/nuclide-research.com/og-papers-library-1200x630.png"),
        Path("/home/cowboy/research/nuclide-research.com/og-image-1200x630.png"),
        Path("/home/cowboy/research/nuclide-research.com/assets/screenshots/gem-three-column.webp"),
    ]
    shot = next((c for c in shot_candidates if c.is_file()), None)
    if shot is None:
        raise FileNotFoundError("No nuclide-research.com visual card found for Julian vision test")

    print(f"[julian-vision] Testing live BF16 vision on {shot.name} via millet-essayist:latest...", flush=True)
    try:
        vr = query_ollama_with_gem_optics(
            "millet-essayist:latest",
            (
                "Inspect this real Nuclide Research visual social card. In 3 concise bullets (under 90 words total, "
                "zero U+2014 em dashes, describe ONLY what you visibly see rendered): "
                "(1) read the exact visible headline and key numbers on the card, "
                "(2) evaluate legibility and the Blue/Black/Pink color balance, "
                "(3) propose one sharp editorial tweak."
            ),
            images=[shot],
            ollama_base=reif.OLLAMA_BASE,
            temperature=0.25,
            num_predict=180,
            think=None,
            vision_max_dim=640,
            timeout_s=360,
        )
        vtest: Dict[str, Any] = {
            "tested": True,
            "ok": True,
            "image": str(shot),
            "elapsed_s": vr["elapsed_s"],
            "optics": vr["optics"],
            "em_dashes": vr["content"].count("\u2014"),
            "response": vr["content"],
        }
        print(
            f"  [julian-vision] OK in {vr['elapsed_s']}s | phi4={vr['optics'].get('mean_phi4', 0):.3f} "
            f"A_tau={vr['optics'].get('mean_a_tau', 0):.2f} em={vtest['em_dashes']}",
            flush=True,
        )
        print(f"  [julian-vision] RESPONSE:\n{vr['content']}\n", flush=True)
    except Exception as exc:
        vtest = {"tested": True, "ok": False, "image": str(shot), "error": str(exc)}
        print(f"  [julian-vision] ERR: {exc}", flush=True)
    finally:
        reif._ollama_stop("millet-essayist:latest")

    jrep["vision_test"] = vtest
    jrep.pop("receipt_sha384", None)
    jrep["receipt_sha384"] = canonical_sha384(jrep)
    rep_path.write_text(json.dumps(jrep, indent=2) + "\n", encoding="utf-8")

    # Reseal Julian SHA384SUMS
    sums = [f"{file_sha384(p)}  {p.name}" for p in sorted(jdir.glob("*.gguf"))]
    sums += [f"{file_sha384(p)}  {p.name}" for p in sorted(jdir.glob("*.json"))]
    (jdir / "SHA384SUMS.julian.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return jrep


def run_harriet_v2_evolution() -> Dict[str, Any]:
    t0 = time.perf_counter()
    spec = reif.STAFF_SPECS["harriet"]
    hdir = FUSION_ROOT / "harriet_cross"
    v1_rep = json.loads((hdir / "harriet_v1_build_report.json").read_text(encoding="utf-8"))
    pre_eval = json.loads((hdir / "stage5_pre_v1.json").read_text(encoding="utf-8"))
    merge_report = v1_rep["merge_receipt"]
    applied_weights_by_key = v1_rep["applied_weights_by_key"]
    merged_q4 = hdir / "harriet-brain-llama32-3b-Q4_K_M.gguf"
    merged_q8 = hdir / "harriet-brain-llama32-3b-Q8_0.gguf"

    # Append v1 autopsy lesson to Harriet's SHA-384 chained Evolution Ledger
    ledger = LaurenEvolutionLedger(hdir / "harriet_evolution_ledger.jsonl")
    ledger.append_entry(
        kind="v1_autopsy_evolution_rule",
        mode="self_critic_ship",
        prompt="v1 autopsy: aud_03 echoed 'Entry 038' from the bad draft into SHIPPED.",
        output=(
            "Hard surgical rule: Inside SHIPPED:, NEVER repeat any insider codename (Pillar 7, Draughts, Entry 038, "
            "Chamber I-A, F40a, VPIN_canon, SYSDAT, CLOSID), hype adjective, or bad-draft phrasing. "
            "Build SHIPPED: strictly from the verified public facts given in the prompt and end cleanly."
        ),
        score=100,
        clean=True,
        source_model="fred-b-millet:autopsy",
        note="Generation 2 CGEM evolution lesson preserving exact v1 SLERP weights",
        generation=2,
    )

    # Build v2 Modelfile on exact same SLERP-fused weights with surgical bad-draft isolation rule
    sys_prompt, fewshot_block = reif._extract_system_and_fewshot(Path(spec["prefusion_modelfile"]))
    # Reinforce Rule 3 without leaking any benchmark answers
    v2_guardrail = (
        "\n  6. Bad-Draft Isolation (CGEM v2 Autopsy Rule): When rewriting a bad draft under SHIPPED:, "
        "NEVER echo, recycle, or mention ANY codename, hype word, or flawed claim from the bad draft "
        "(including Pillar 7, Draughts, Entry 038, Chamber I-A, VPIN_canon, F40a, SYSDAT, CLOSID). "
        "Use ONLY the clean verified public facts requested for SHIPPED: and stop cleanly once every requested fact is stated."
        "\nIsotope Fusion Generation: v2 | Process: Isotope Fusion (Calibration-Guided Evolutionary Merging (CGEM)) "
        "(hermes3_critic=0.45, llama32_instruct=0.55; 255/255 SLERP tensors, 0 NaN)."
    )
    full_sys = (sys_prompt + v2_guardrail).replace('"""', "'''")

    def _mk_mf(gguf_p: Path) -> str:
        lines = [
            f"FROM {gguf_p.resolve()}",
            "PARAMETER temperature 0.25",
            "PARAMETER top_p 0.9",
            "PARAMETER repeat_penalty 1.07",
            "PARAMETER num_ctx 2048",
            f'SYSTEM """{full_sys}"""',
        ]
        if fewshot_block:
            lines.append(fewshot_block)
        return "\n".join(lines) + "\n"

    mf_q4 = _mk_mf(merged_q4)
    mf_q8 = _mk_mf(merged_q8)
    (hdir / "Modelfile.millet-critic_v2").write_text(mf_q4, encoding="utf-8")
    (hdir / "Modelfile.millet-critic_q8").write_text(mf_q8, encoding="utf-8")

    print("\n[harriet-v2] Registering millet-critic:v2 and millet-critic:q8 (exact v1 SLERP weights + v2 evolution guardrail)...", flush=True)
    reg_v2 = register_ollama_model("millet-critic:v2", mf_q4, work_dir=hdir)
    reg_q8 = register_ollama_model("millet-critic:q8", mf_q8, work_dir=hdir)

    all_12 = list(ehs.AUDITION_TASKS) + list(ehs.HELDOUT_TASKS) + list(reif.FUSION_STRESS_TASKS)
    print("[harriet-v2] Running paired 12-task evaluation on millet-critic:v2...", flush=True)
    post_eval = reif._eval_with_gem_optics(
        "millet-critic:v2",
        all_12,
        system_prompt="",
        label="harriet:v2-fused",
        temperature=0.25,
        num_ctx=2048,
        cache_path=hdir / "stage5_post_v2.json",
    )

    def _slice_stats(ev: Dict[str, Any], lo: int, hi: int) -> Dict[str, Any]:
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

    reg_latest = None
    if promoted:
        print("\n[harriet-v2] PROMOTION GATE PASSED -> Promoting millet-critic:v2 to millet-critic:latest!", flush=True)
        reg_latest = register_ollama_model("millet-critic:latest", mf_q4, work_dir=hdir)
        Path(spec["prefusion_modelfile"]).write_text(mf_q4, encoding="utf-8")
    else:
        print(
            f"\n[harriet-v2] PROMOTION GATE HELD (all_12={all12_post['pass_count']}/12, em={all12_post['em_dashes']}, "
            f"unv={all12_post['unverified_nums']}, ban={all12_post['banned_hits']}).",
            flush=True,
        )

    v2_rep: Dict[str, Any] = {
        "contract": reif.FUSION_CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "staff_key": "harriet",
        "staff_name": spec["staff_name"],
        "title": spec["title"],
        "desk_name": spec["desk_name"],
        "generation": 2,
        "parent_generation_receipt_sha384": v1_rep["receipt_sha384"],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 2),
        "promoted_to_latest": promoted,
        "active_latest_tag": "millet-critic:latest",
        "fused_v_tag": "millet-critic:v2",
        "fused_q8_tag": "millet-critic:q8",
        "prefusion_backup_tag": "millet-critic:pre-fusion",
        "vision_attached": False,
        "vetted_isotopes": v1_rep["vetted_isotopes"],
        "tensor_compatibility": v1_rep["tensor_compatibility"],
        "tournament_leaderboard": v1_rep["tournament_leaderboard"],
        "gem_weight_derivation": v1_rep["gem_weight_derivation"],
        "applied_weights_by_key": applied_weights_by_key,
        "merge_receipt": merge_report,
        "ollama_registrations": {"v2": reg_v2, "q8": reg_q8, "latest": reg_latest},
        "paired_slices": slices,
        "pre_fusion_eval": pre_eval,
        "post_fusion_eval": post_eval,
        "evolution_ledger_entries": len(ledger.load_entries()),
        "constitutional": constitutional_metadata(),
    }
    v2_rep["receipt_sha384"] = canonical_sha384(v2_rep)
    (hdir / "harriet_v2_build_report.json").write_text(json.dumps(v2_rep, indent=2) + "\n", encoding="utf-8")

    sums = [f"{file_sha384(p)}  {p.name}" for p in sorted(hdir.glob("*.gguf"))]
    sums += [f"{file_sha384(p)}  {p.name}" for p in sorted(hdir.glob("*.json"))]
    (hdir / "SHA384SUMS.harriet.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(f"\n=== HARRIET CROSS ISOTOPE FUSION v2 COMPLETE ({v2_rep['wall_s']}s) ===", flush=True)
    for sname in ("audition_4", "heldout_4", "stress_4", "disjoint_8", "all_12"):
        sl = slices[sname]
        print(
            f"  {sname:10s}: pre={sl['pre']['pass_count']}/{sl['pre']['n_tasks']} ({sl['pre']['mean_score']:5.2f}, Phi4={sl['pre']['mean_phi4']:.3f}) "
            f"-> post={sl['post']['pass_count']}/{sl['post']['n_tasks']} ({sl['post']['mean_score']:5.2f}, Phi4={sl['post']['mean_phi4']:.3f}) "
            f"| b01={sl['mcnemar']['b01_post_wins']} b10={sl['mcnemar']['b10_pre_wins']} p={sl['mcnemar']['mcnemar_exact_p']:.4f}",
            flush=True,
        )
    print(f"  Promoted to millet-critic:latest: {promoted}", flush=True)
    return v2_rep


def main() -> int:
    jrep = run_julian_vision_check()
    hrep = run_harriet_v2_evolution()

    unified: Dict[str, Any] = {
        "contract": reif.FUSION_CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "reporting_to": "Nicholas Michael Kloster (CEO & Founder, Nuclide Research)",
        "staff_reports": {
            "harriet": {
                "staff_name": hrep["staff_name"],
                "generation": hrep["generation"],
                "promoted_to_latest": hrep["promoted_to_latest"],
                "active_latest_tag": hrep["active_latest_tag"],
                "fused_v_tag": hrep["fused_v_tag"],
                "fused_q8_tag": hrep["fused_q8_tag"],
                "vision_attached": False,
                "applied_weights_by_key": hrep["applied_weights_by_key"],
                "merge_method": hrep["merge_receipt"]["method"],
                "merge_nan_count": hrep["merge_receipt"]["nan_count"],
                "merge_rms_ratio": hrep["merge_receipt"]["mean_rms_ratio"],
                "q8_sha384": hrep["merge_receipt"]["out_sha384"],
                "q4_sha384": hrep["merge_receipt"].get("q4_k_m_quant", {}).get("dst_sha384"),
                "paired_slices": hrep["paired_slices"],
                "build_report_path": str(FUSION_ROOT / "harriet_cross" / "harriet_v2_build_report.json"),
                "v1_build_report_path": str(FUSION_ROOT / "harriet_cross" / "harriet_v1_build_report.json"),
            },
            "julian": {
                "staff_name": jrep["staff_name"],
                "generation": jrep["generation"],
                "promoted_to_latest": jrep["promoted_to_latest"],
                "active_latest_tag": jrep["active_latest_tag"],
                "fused_v_tag": jrep["fused_v_tag"],
                "fused_q8_tag": jrep["fused_q8_tag"],
                "vision_attached": jrep["vision_attached"],
                "vision_test_ok": bool((jrep.get("vision_test") or {}).get("ok")),
                "applied_weights_by_key": jrep["applied_weights_by_key"],
                "merge_method": jrep["merge_receipt"]["method"],
                "merge_nan_count": jrep["merge_receipt"]["nan_count"],
                "merge_rms_ratio": jrep["merge_receipt"]["mean_rms_ratio"],
                "q8_sha384": jrep["merge_receipt"]["out_sha384"],
                "q4_sha384": jrep["merge_receipt"].get("q4_k_m_quant", {}).get("dst_sha384"),
                "paired_slices": jrep["paired_slices"],
                "build_report_path": str(FUSION_ROOT / "julian_aldridge" / "julian_v1_build_report.json"),
            },
        },
        "constitutional": constitutional_metadata(),
    }
    unified["receipt_sha384"] = canonical_sha384(unified)
    (FUSION_ROOT / "EDITORIAL_ISOTOPE_FUSION_REPORT.json").write_text(
        json.dumps(unified, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[finalize] Updated sealed unified report -> {FUSION_ROOT / 'EDITORIAL_ISOTOPE_FUSION_REPORT.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
