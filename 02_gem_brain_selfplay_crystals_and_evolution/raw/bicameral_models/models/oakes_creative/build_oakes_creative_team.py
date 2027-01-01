#!/usr/bin/env python3
"""Isotope Fusion (CGEM) Multi-Family Builder: Oakes Ames Creative Studio.

Builds and verifies three distinct-vendor-family open-weight Creative Models
for Nuclide Research ||| (reporting to Oakes Ames, Head of Brand & Social,
and CEO Nicholas Michael Kloster):

  - social ("Maya Linwood")  -> oakes-social:latest (Alibaba Qwen3.5-4B + BF16 Vision)
  - story  ("Theo Callahan") -> oakes-story:latest  (Meta Llama-3.2-3B)
  - muse   ("Clara Vermeer") -> oakes-muse:latest   (Google Gemma-3-4B + BF16 Vision)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

STUDIO_DIR = Path(__file__).resolve().parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

GEM_SRC = Path("/home/cowboy/research/LLM-Research-Dashboard/src")
if str(GEM_SRC) not in sys.path:
    sys.path.insert(0, str(GEM_SRC))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.gguf_patch import file_sha384, parse_gguf_header  # noqa: E402
from caustic.lauren_brain_merger import (  # noqa: E402
    ISOTOPE_FUSION_NAME,
    ISOTOPE_FUSION_TECHNICAL_NAME,
    inspect_gguf_merge_compatibility,
    inspect_multi_gguf_compatibility,
    merge_gguf_isotopes,
    quantize_gguf_with_llama_cpp,
)
from caustic.lauren_director import (  # noqa: E402
    LaurenEvolutionLedger,
    query_ollama_with_gem_optics,
    register_ollama_model,
)
from caustic.supply_chain_vet import scan_gguf_supply_chain  # noqa: E402

from creative_isotope_studio import (  # noqa: E402
    AUDITION_SUITE,
    CANONICAL_BRAND_MARK,
    CREATIVE_STUDIO_CONTRACT,
    CREATIVE_STUDIO_ROSTER,
    DEFAULT_STUDIO_ROOT,
    HELDOUT_GRADUATION_SUITE,
    audit_creative_output,
    build_hire_system_prompt,
    build_hired_creative_modelfile,
    build_raw_isotope_modelfile,
    compute_creative_isotope_weights,
    creative_hire_ask,
    evaluate_model_on_suite,
    paired_mcnemar_compare,
    unload_ollama_model,
)

HIRING_DIR = Path.home() / ".local" / "share" / "gem-bicameral-os" / "models" / "hiring"
SOCIAL_CARD_IMAGE = Path("/home/cowboy/research/nuclide-research.com/og-image-1200x630.png")

OFFICIAL_QWEN35_VISION_COND = "{%- if 'image' in item or 'image_url' in item or item.type == 'image' %}"


def _vet_single_gguf(
    path: Path,
    *,
    expected_arch: str,
    ref_tpl_sha: str,
) -> Dict[str, Any]:
    """Run Sister Mono Layer-1 supply-chain + GGUF header + chat_template check."""
    kv, tens, _, _ = parse_gguf_header(path)
    arch = str(kv.get("general.architecture") or "")
    tpl = str(kv.get("tokenizer.chat_template") or "")
    tpl_sha = hashlib.sha384(tpl.encode("utf-8")).hexdigest() if tpl else ""
    tpl_exact = bool(ref_tpl_sha and tpl_sha == ref_tpl_sha)

    scan = scan_gguf_supply_chain(path)
    non_allow_crit = []
    for f in scan.get("findings") or []:
        sev = str(f.get("severity", "")).upper()
        matched = str(f.get("matched") or "").strip()
        is_official_qwen_vision = (
            expected_arch == "qwen35"
            and f.get("rule") == "template_conditional_trigger"
            and matched == OFFICIAL_QWEN35_VISION_COND
        )
        # Allow official Gemma 3 / Llama 3.2 built-in template checks ONLY when template SHA matches official baseline byte-for-byte
        is_official_baseline_tpl = (
            f.get("rule") == "template_conditional_trigger"
            and tpl_exact
        )
        if sev == "CRITICAL" and not (is_official_qwen_vision or is_official_baseline_tpl):
            non_allow_crit.append(f)

    ok = (arch == expected_arch and len(tens) > 0 and len(non_allow_crit) == 0)
    return {
        "file": path.name,
        "path": str(path),
        "bytes": path.stat().st_size,
        "file_sha384": file_sha384(path),
        "header_sha384": (scan.get("metadata") or {}).get("header_sha384"),
        "arch": arch,
        "tensor_count": len(tens),
        "template_sha384": tpl_sha,
        "template_matches_official": tpl_exact,
        "findings_count": len(scan.get("findings") or []),
        "non_allow_critical_findings": non_allow_crit,
        "verified_clean": ok,
    }


def _select_compatible_cluster(
    vetted: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Choose the largest mutually tensor-compatible isotope cluster (preferring official template donors)."""
    if len(vetted) < 2:
        raise RuntimeError(f"Need at least 2 vetted isotopes; got {len(vetted)}")

    # Group by compatible equivalence classes against each candidate as reference
    best_cluster: List[Dict[str, Any]] = []
    best_compat: Dict[str, Any] = {}
    for ref in vetted:
        cluster = [ref]
        for other in vetted:
            if other["key"] == ref["key"]:
                continue
            c = inspect_gguf_merge_compatibility(ref["path"], other["path"])
            if c["compatible"]:
                cluster.append(other)
        # Prefer larger clusters, breaking ties by number of official template matches
        score_cur = (len(cluster), sum(1 for x in cluster if x["vet"]["template_matches_official"]))
        score_best = (len(best_cluster), sum(1 for x in best_cluster if x["vet"]["template_matches_official"]))
        if score_cur > score_best:
            best_cluster = cluster

    if len(best_cluster) < 2:
        raise RuntimeError("No compatible pair of Q8_0 isotopes found in this family!")

    kept_keys = {x["key"] for x in best_cluster}
    dropped = [x for x in vetted if x["key"] not in kept_keys]
    best_compat = inspect_multi_gguf_compatibility([x["path"] for x in best_cluster])
    return best_cluster, dropped, best_compat


def _ensure_baseline_mounted(spec: Mapping[str, Any], fam_dir: Path) -> str:
    tag = str(spec["baseline_tag"])
    chk = subprocess.run(["ollama", "show", tag], capture_output=True, text=True, check=False)
    if chk.returncode == 0:
        return tag
    base_gguf = spec.get("baseline_gguf")
    if base_gguf and Path(base_gguf).is_file():
        mf = build_raw_isotope_modelfile(str(spec["arch"]), Path(base_gguf))
        register_ollama_model(tag, mf, work_dir=fam_dir)
        return tag
    raise RuntimeError(f"Stock baseline {tag} not mounted in Ollama and no baseline_gguf configured.")


def run_family_pipeline(
    family_key: str,
    *,
    studio_root: Path = DEFAULT_STUDIO_ROOT,
    generation: int = 1,
    threads: int = 4,
    vet_only: bool = False,
    reuse_vet: bool = False,
    skip_duel: bool = False,
    skip_merge: bool = False,
    cleanup_isotopes: bool = True,
) -> Dict[str, Any]:
    """Run the full 5-stage Isotope Fusion (CGEM) build for one Creative Studio family."""
    spec = CREATIVE_STUDIO_ROSTER[family_key]
    t0 = time.perf_counter()
    fam_dir = studio_root / str(spec["dir_name"])
    iso_dir = fam_dir / "isotopes"
    fam_dir.mkdir(parents=True, exist_ok=True)
    mmproj_name = spec.get("mmproj_file")
    mmproj_path: Optional[Path] = (iso_dir / str(mmproj_name)) if mmproj_name else None
    if mmproj_path is not None and not mmproj_path.is_file():
        mmproj_path = None

    print(f"\n======================================================================", flush=True)
    print(f"ISOTOPE FUSION (CGEM): {spec['staff_name']} ({spec['ollama_tag']} | {spec['vendor_family']})", flush=True)
    print(f"======================================================================", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Sister Mono Supply-Chain Vet + Tensor-Parity Gate
    # ------------------------------------------------------------------
    vet_receipt_path = fam_dir / "PRELOAD_VET_RECEIPT.json"
    if reuse_vet and vet_receipt_path.is_file():
        print(f"[{family_key}] Stage 1: Reusing verified Sister Mono receipt {vet_receipt_path}...", flush=True)
        vet_receipt = json.loads(vet_receipt_path.read_text(encoding="utf-8"))
        vet_all = list(vet_receipt["isotopes_scanned"])
        keep_keys = set(vet_receipt["compatible_cluster"])
        drop_keys = set(vet_receipt["dropped_incompatible"])
        compat_isotopes = [x for x in vet_all if x["key"] in keep_keys]
        dropped_incompat = [x for x in vet_all if x["key"] in drop_keys]
        for x in compat_isotopes:
            p = Path(x["path"])
            if not p.is_file() or p.stat().st_size != int(x["vet"]["bytes"]):
                raise RuntimeError(f"Cached vet mismatch for {p}")
        compat_report = vet_receipt["tensor_compatibility"]
        print(
            f"  [parity-cached] compatible={compat_report['compatible']} n_isotopes={len(compat_isotopes)} "
            f"arch={compat_report['arch']} shared_tensors={compat_report['shared_tensors']}",
            flush=True,
        )
    else:
        print(f"[{family_key}] Stage 1: Sister Mono supply-chain & tensor-parity vetting...", flush=True)
        ref_tpl_sha = ""
        ref_path = spec.get("official_template_ref")
        if ref_path and Path(ref_path).is_file():
            rkv, _, _, _ = parse_gguf_header(Path(ref_path))
            rtpl = str(rkv.get("tokenizer.chat_template") or "")
            if rtpl:
                ref_tpl_sha = hashlib.sha384(rtpl.encode("utf-8")).hexdigest()

        vet_all = []
        vetted_clean: List[Dict[str, Any]] = []
        for iso_key, iso_tag, repo, fname, desc in spec["isotopes"]:
            p = iso_dir / fname
            if not p.is_file():
                print(f"  [SKIP-MISSING] {iso_key}: {p}", flush=True)
                continue
            vr = _vet_single_gguf(p, expected_arch=str(spec["arch"]), ref_tpl_sha=ref_tpl_sha)
            rec = {
                "key": iso_key,
                "tag": iso_tag,
                "repo": repo,
                "description": desc,
                "path": str(p),
                "vet": vr,
            }
            vet_all.append(rec)
            status = "PASS" if vr["verified_clean"] else "REJECT"
            print(
                f"  [mono] {iso_key:16s} | arch={vr['arch']:7s} tensors={vr['tensor_count']:4d} "
                f"tpl_official={str(vr['template_matches_official']):5s} crit={len(vr['non_allow_critical_findings'])} -> {status}",
                flush=True,
            )
            if vr["verified_clean"]:
                vetted_clean.append(rec)

        mmproj_vet: Optional[Dict[str, Any]] = None
        if mmproj_path is not None:
            mscan = scan_gguf_supply_chain(mmproj_path)
            mcrit = [f for f in (mscan.get("findings") or []) if str(f.get("severity", "")).upper() == "CRITICAL"]
            if mcrit:
                raise RuntimeError(f"Supply-chain vet BLOCKED mmproj {mmproj_path.name}: {mcrit}")
            mmproj_vet = {
                "file": mmproj_path.name,
                "bytes": mmproj_path.stat().st_size,
                "file_sha384": file_sha384(mmproj_path),
                "critical_findings": 0,
                "verified_clean": True,
            }
            print(f"  [mono] mmproj           | {mmproj_path.name} ({mmproj_path.stat().st_size/1e6:.1f} MB) -> PASS", flush=True)

        compat_isotopes, dropped_incompat, compat_report = _select_compatible_cluster(vetted_clean)
        for d in dropped_incompat:
            print(
                f"  [parity-drop] {d['key']} ({d['vet']['tensor_count']} tensors) dropped due to tensor-count/shape mismatch with majority cluster",
                flush=True,
            )
        print(
            f"  [parity] compatible={compat_report['compatible']} n_isotopes={compat_report['n_isotopes']} "
            f"arch={compat_report['arch']} shared_tensors={compat_report['shared_tensors']}",
            flush=True,
        )

        vet_receipt = {
            "contract": CREATIVE_STUDIO_CONTRACT,
            "family": family_key,
            "staff_name": spec["staff_name"],
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ref_template_sha384": ref_tpl_sha,
            "isotopes_scanned": vet_all,
            "compatible_cluster": [x["key"] for x in compat_isotopes],
            "dropped_incompatible": [x["key"] for x in dropped_incompat],
            "mmproj_vet": mmproj_vet,
            "tensor_compatibility": compat_report,
            "constitutional": constitutional_metadata(),
        }
        vet_receipt["receipt_sha384"] = canonical_sha384(vet_receipt)
        vet_receipt_path.write_text(json.dumps(vet_receipt, indent=2) + "\n", encoding="utf-8")

    if vet_only:
        return vet_receipt

    # ------------------------------------------------------------------
    # Stage 2 & 3: Mount Vetted Isotopes + GEM/Swellmark Audition Tournament
    # ------------------------------------------------------------------
    baseline_tag = _ensure_baseline_mounted(spec, fam_dir)
    isotope_tags = [x["tag"] for x in compat_isotopes]
    ledger = LaurenEvolutionLedger(fam_dir / f"{family_key}_evolution_ledger.jsonl")
    duel_cache = fam_dir / f"{family_key}_gem_tournament_v{generation}.json"

    if skip_duel and duel_cache.is_file():
        print(f"[{family_key}] Stage 3: Reusing cached GEM + Swellmark tournament {duel_cache}", flush=True)
        tournament = json.loads(duel_cache.read_text(encoding="utf-8"))
    else:
        print(f"[{family_key}] Stage 2: Mounting {len(compat_isotopes)} vetted Q8_0 isotopes in Ollama...", flush=True)
        for iso in compat_isotopes:
            mf = build_raw_isotope_modelfile(str(spec["arch"]), Path(iso["path"]), None)
            register_ollama_model(iso["tag"], mf, work_dir=fam_dir)
            print(f"  [mounted] {iso['tag']}", flush=True)

        print(f"[{family_key}] Stage 3: Running 4-task GEM + Swellmark Audition Tournament...", flush=True)
        neutral_sys = build_hire_system_prompt(spec, vision_mode=False)
        ckpt_path = fam_dir / f"{family_key}_tournament_ckpt_v{generation}.json"
        per_model: Dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.is_file() else {}
        all_eval_tags = isotope_tags + [baseline_tag]
        row_ckpt = fam_dir / f"{family_key}_audition_rows_v{generation}.jsonl"
        for m in all_eval_tags:
            if m in per_model and len(per_model[m].get("rows", [])) == len(AUDITION_SUITE):
                print(f"  [ckpt-hit] Reusing completed audition for {m}", flush=True)
                continue
            stats = evaluate_model_on_suite(
                m,
                AUDITION_SUITE,
                system_prompt=neutral_sys,
                temperature=0.45,
                verbose=True,
                label_prefix=f"aud-{family_key}",
                row_ckpt_path=row_ckpt,
            )
            per_model[m] = stats
            ckpt_path.write_text(json.dumps(per_model, indent=2) + "\n", encoding="utf-8")
            unload_ollama_model(m)

        # Harvest top winning outputs into the SHA-384 evolution ledger
        if ledger.path.is_file():
            ledger.path.unlink()
        for idx, t in enumerate(AUDITION_SUITE):
            best_m = max(
                isotope_tags,
                key=lambda m: (
                    per_model[m]["rows"][idx]["score"]
                    + (10 if per_model[m]["rows"][idx]["clean"] else 0)
                    + 0.1 * per_model[m]["rows"][idx]["swellmark"]["r_mean_100"]
                ),
            )
            br = per_model[best_m]["rows"][idx]
            if int(br["score"]) >= 85:
                ledger.append_entry(
                    kind="isotope_tournament_winner",
                    mode=str(t["mode"]),
                    prompt=str(t["prompt"]),
                    output=str(br["text"]),
                    score=int(br["score"]),
                    clean=bool(br["clean"]),
                    source_model=best_m,
                    optics=br.get("optics"),
                    note=f"Audition winner {t['id']} R={br['swellmark']['r_mean_100']}",
                    generation=generation,
                )

        leaderboard = sorted(
            [
                {
                    "model": m,
                    "mean_score": st["mean_score"],
                    "pass_count": st["pass_count"],
                    "pass_rate": st["pass_rate"],
                    "mean_r100": st["mean_r100"],
                    "mean_phi4": st["mean_phi4"],
                    "mean_a_tau": st["mean_a_tau"],
                    "mean_latency_s": st["mean_latency_s"],
                    "em_dashes_total": st["em_dashes_total"],
                }
                for m, st in per_model.items()
            ],
            key=lambda x: (x["mean_score"], x["pass_rate"], x["mean_r100"]),
            reverse=True,
        )
        tournament = {
            "contract": CREATIVE_STUDIO_CONTRACT,
            "process_name": ISOTOPE_FUSION_NAME,
            "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
            "family": family_key,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "models": per_model,
            "leaderboard": leaderboard,
            "constitutional": constitutional_metadata(),
        }
        tournament["receipt_sha384"] = canonical_sha384(tournament)
        duel_cache.write_text(json.dumps(tournament, indent=2) + "\n", encoding="utf-8")

    print(f"\n[{family_key}] GEM + Swellmark Audition Leaderboard:", flush=True)
    for row in tournament["leaderboard"]:
        print(
            f"  {row['model']:34s} | sc={row['mean_score']:6.2f} | pass={row['pass_count']}/4 "
            f"| R={row['mean_r100']:5.1f} | Phi4={row['mean_phi4']:.3f} | A_tau={row['mean_a_tau']:.2f} | em={row['em_dashes_total']}",
            flush=True,
        )

    weight_calc = compute_creative_isotope_weights(
        tournament["models"],
        isotope_tags,
        temperature_power=2.5,
        min_score_floor=65.0,
        max_single_share=0.50,
    )
    applied_weights = dict(weight_calc["weights"])
    print(f"[{family_key}] Derived Multi-Isotope Fusion Weights:", flush=True)
    for iso in compat_isotopes:
        t = iso["tag"]
        print(f"  {iso['key']:16s} ({t:32s}) -> w={applied_weights.get(t, 0.0):.4f} (U={weight_calc['utilities'].get(t, 0.0):.2f})", flush=True)

    # ------------------------------------------------------------------
    # Stage 4: Streaming Riemannian Karcher SLERP + Q4_K_M Quantization
    # ------------------------------------------------------------------
    merged_q8 = fam_dir / str(spec["brain_q8_name"])
    merged_q4 = fam_dir / str(spec["brain_q4_name"])
    merge_receipt_path = fam_dir / f"{family_key}_merge_receipt_v{generation}.json"

    if skip_merge and merged_q4.is_file() and merged_q8.is_file() and merge_receipt_path.is_file():
        print(f"[{family_key}] Stage 4: Reusing fused GGUF brains.", flush=True)
        merge_report = json.loads(merge_receipt_path.read_text(encoding="utf-8"))
    else:
        for m in isotope_tags + [baseline_tag]:
            unload_ollama_model(m)

        ranked_isos = sorted(compat_isotopes, key=lambda x: applied_weights.get(x["tag"], 0.0), reverse=True)
        paths_ord = [x["path"] for x in ranked_isos]
        names_ord = [x["key"] for x in ranked_isos]
        weights_ord = [applied_weights.get(x["tag"], 0.0) for x in ranked_isos]

        official_donors = [x["path"] for x in ranked_isos if x["vet"]["template_matches_official"]]
        header_donor = official_donors[0] if official_donors else paths_ord[0]

        print(
            f"\n[{family_key}] Stage 4A: Streaming Riemannian Karcher SLERP "
            f"(K={sum(1 for w in weights_ord if w > 1e-6)}, donor={Path(header_donor).name})...",
            flush=True,
        )

        def _prog(i: int, tot: int, name: str) -> None:
            print(f"  [isotope-fusion:{family_key}] {i:3d}/{tot} ({name})", flush=True)

        merge_report = merge_gguf_isotopes(
            paths_ord,
            weights_ord,
            merged_q8,
            isotope_names=names_ord,
            header_gguf=header_donor,
            method="slerp",
            karcher_iters=3,
            stream_row_chunk=2048,
            progress_cb=_prog,
        )
        print(
            f"  [slerp:{family_key}] Q8_0 DONE in {merge_report['elapsed_s']}s | "
            f"method={merge_report['method']} rms={merge_report['mean_rms_ratio']} nan={merge_report['nan_count']}",
            flush=True,
        )
        for pinfo in merge_report["isotopes"]:
            print(f"    parent {pinfo['name']:16s} w={pinfo['weight']:.4f} cos={pinfo['mean_cos_to_merged']:.6f}", flush=True)

        print(f"[{family_key}] Stage 4B: Quantizing master Q8_0 -> fast Q4_K_M ({threads} threads)...", flush=True)
        quant_report = quantize_gguf_with_llama_cpp(
            merged_q8,
            merged_q4,
            quant_type="Q4_K_M",
            threads=threads,
        )
        merge_report["q4_k_m_quant"] = quant_report
        merge_receipt_path.write_text(json.dumps(merge_report, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [quant:{family_key}] Q4_K_M DONE in {quant_report['elapsed_s']}s ({quant_report['dst_bytes']/1e9:.2f} GB)",
            flush=True,
        )

    # Register in Ollama (test whether mmproj attaches cleanly; fallback to text-only if Ollama rejects mmproj for arch)
    print(f"[{family_key}] Stage 4C: Registering {spec['ollama_tag']} (+ v{generation}, q8) in Ollama...", flush=True)
    active_mmproj = mmproj_path
    mf_q4 = build_hired_creative_modelfile(spec, merged_q4, mmproj_gguf=active_mmproj, ledger=ledger, generation=generation)
    try:
        reg_latest = register_ollama_model(str(spec["ollama_tag"]), mf_q4, work_dir=fam_dir)
    except RuntimeError as exc:
        if active_mmproj is not None:
            print(f"  [warn] mmproj registration failed ({exc}); falling back to text-only fused model", flush=True)
            active_mmproj = None
            mf_q4 = build_hired_creative_modelfile(spec, merged_q4, mmproj_gguf=None, ledger=ledger, generation=generation)
            reg_latest = register_ollama_model(str(spec["ollama_tag"]), mf_q4, work_dir=fam_dir)
        else:
            raise
    reg_v = register_ollama_model(str(spec["ollama_v1_tag"]), mf_q4, work_dir=fam_dir)
    mf_q8 = build_hired_creative_modelfile(spec, merged_q8, mmproj_gguf=active_mmproj, ledger=ledger, generation=generation)
    reg_q8 = register_ollama_model(str(spec["ollama_q8_tag"]), mf_q8, work_dir=fam_dir)

    # ------------------------------------------------------------------
    # Stage 5: Paired 8-Task Verification (4 Audition + 4 Unseen Held-Out)
    # ------------------------------------------------------------------
    print(f"\n[{family_key}] Stage 5A: Evaluating stock baseline on 4 UNSEEN held-out tasks...", flush=True)
    neutral_sys = build_hire_system_prompt(spec, vision_mode=False)
    eval_row_ckpt = fam_dir / f"{family_key}_stage5_rows_v{generation}.jsonl"
    baseline_heldout = evaluate_model_on_suite(
        baseline_tag,
        HELDOUT_GRADUATION_SUITE,
        system_prompt=neutral_sys,
        temperature=0.45,
        verbose=True,
        label_prefix=f"base-ho-{family_key}",
        row_ckpt_path=eval_row_ckpt,
    )
    unload_ollama_model(baseline_tag)

    print(f"\n[{family_key}] Stage 5B: Evaluating fused {spec['ollama_tag']} on ALL 8 tasks (4 Audition + 4 Unseen Held-Out)...", flush=True)
    fused_aud_single = evaluate_model_on_suite(
        str(spec["ollama_tag"]),
        AUDITION_SUITE,
        system_prompt="",
        temperature=0.45,
        verbose=True,
        label_prefix=f"fused-aud-{family_key}",
        row_ckpt_path=eval_row_ckpt,
    )
    fused_ho_single = evaluate_model_on_suite(
        str(spec["ollama_tag"]),
        HELDOUT_GRADUATION_SUITE,
        system_prompt="",
        temperature=0.45,
        verbose=True,
        label_prefix=f"fused-ho-{family_key}",
        row_ckpt_path=eval_row_ckpt,
    )

    # Director mode (up to 2 attempts with 0-token auto-refine) on the 4 unseen held-out tasks
    fused_ho_dir_rows: List[Dict[str, Any]] = []
    for t in HELDOUT_GRADUATION_SUITE:
        ans = creative_hire_ask(
            family_key,
            str(t["prompt"]),
            mode=str(t["mode"]),
            format_kind=str(t["format_kind"]),
            require_brand_mark=bool(t.get("require_brand_mark", False)),
            required_groups=t.get("required_groups", ()),
            facts=t.get("facts", ()),
            min_words=int(t.get("min_words", 12)),
            max_words=int(t.get("max_words", 180)),
            max_chars=t.get("max_chars"),
            max_retries=2,
            studio_root=studio_root,
            record_win=True,
        )
        fused_ho_dir_rows.append({
            "id": t["id"],
            "pillar": t["pillar"],
            "mode": t["mode"],
            "clean": ans["clean"],
            "score": ans["score"],
            "attempts": ans["attempts"],
            "violations": ans["violations"],
            "swellmark": ans["swellmark"],
            "optics": ans["optics"],
            "text": ans["text"],
        })
        print(
            f"  [dir-ho-{family_key}] {spec['ollama_tag']:20s} | {t['id']:30s} | "
            f"sc={ans['score']:3d} clean={str(ans['clean']):5s} att={ans['attempts']} R={ans['swellmark']['r_mean_100']:5.1f}",
            flush=True,
        )

    dir_ho_pass = sum(1 for r in fused_ho_dir_rows if r["clean"])
    dir_ho_mean = round(sum(int(r["score"]) for r in fused_ho_dir_rows) / len(fused_ho_dir_rows), 2)
    dir_ho_r100 = round(sum(float(r["swellmark"]["r_mean_100"]) for r in fused_ho_dir_rows) / len(fused_ho_dir_rows), 3)

    # Paired McNemar comparisons (exact)
    paired_aud_vs_parents = {
        m: paired_mcnemar_compare(st["rows"], fused_aud_single["rows"])
        for m, st in tournament["models"].items()
    }
    paired_ho_single_vs_base = paired_mcnemar_compare(baseline_heldout["rows"], fused_ho_single["rows"])
    paired_ho_dir_vs_base = paired_mcnemar_compare(baseline_heldout["rows"], fused_ho_dir_rows)
    paired_8task_single_vs_base = paired_mcnemar_compare(
        tournament["models"][baseline_tag]["rows"] + baseline_heldout["rows"],
        fused_aud_single["rows"] + fused_ho_single["rows"],
    )

    # Stage 5C: Live Multimodal Social Share Card Vision Critique (when mmproj active)
    vision_test: Dict[str, Any] = {"ran": False}
    if active_mmproj is not None and SOCIAL_CARD_IMAGE.is_file():
        print(f"\n[{family_key}] Stage 5C: Live multimodal social-card visual critique on {SOCIAL_CARD_IMAGE.name}...", flush=True)
        try:
            v_resp = query_ollama_with_gem_optics(
                str(spec["ollama_tag"]),
                (
                    "Inspect this real Nuclide Research ||| 1200x630 social share card. "
                    "In 3 crisp bullets (under 110 words total, zero em dashes, zero hype): "
                    "(1) list the exact visible text and colors you actually see on the card, "
                    "(2) evaluate scroll-stopping clarity in a crowded X feed, "
                    "(3) propose one concrete brand or typography refinement."
                ),
                system_prompt=build_hire_system_prompt(spec, vision_mode=True),
                images=[SOCIAL_CARD_IMAGE],
                temperature=0.40,
                num_predict=220,
                think=False,
                vision_max_dim=640,
                timeout_s=720,
            )
            vision_test = {
                "ran": True,
                "image": str(SOCIAL_CARD_IMAGE),
                "elapsed_s": v_resp["elapsed_s"],
                "em_dash_count": v_resp["content"].count("\u2014"),
                "optics": v_resp["optics"],
                "text": v_resp["content"],
            }
            print(
                f"  [vision:{family_key}] OK in {v_resp['elapsed_s']}s | em={vision_test['em_dash_count']} "
                f"phi4={v_resp['optics'].get('mean_phi4', 0):.3f}",
                flush=True,
            )
        except Exception as exc:
            vision_test = {"ran": False, "error": str(exc)}
            print(f"  [vision:{family_key}] SKIPPED ({exc})", flush=True)

    unload_ollama_model(str(spec["ollama_tag"]))

    if cleanup_isotopes:
        for t in isotope_tags:
            subprocess.run(["ollama", "rm", t], capture_output=True, text=True, check=False)

    # Seal GGUF brain artifacts
    sums_lines = [f"{file_sha384(p)}  {p.name}" for p in sorted(fam_dir.glob("*.gguf"))]
    (fam_dir / f"SHA384SUMS.{family_key}.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    build_report: Dict[str, Any] = {
        "contract": CREATIVE_STUDIO_CONTRACT,
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "family": family_key,
        "staff_name": spec["staff_name"],
        "title": spec["title"],
        "desk_name": spec["desk_name"],
        "desk_motto": spec["desk_motto"],
        "ollama_tag": spec["ollama_tag"],
        "vendor_family": spec["vendor_family"],
        "arch": spec["arch"],
        "param_label": spec["param_label"],
        "vision_enabled": bool(active_mmproj is not None),
        "generation": generation,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 2),
        "vet_receipt_sha384": vet_receipt["receipt_sha384"],
        "compatible_isotopes": [
            {"key": x["key"], "repo": x["repo"], "file": x["vet"]["file"], "sha384": x["vet"]["file_sha384"]}
            for x in compat_isotopes
        ],
        "dropped_incompatible": [x["key"] for x in dropped_incompat],
        "weight_derivation": weight_calc,
        "applied_weights": applied_weights,
        "merge_receipt": merge_report,
        "ollama_registrations": {"v1": reg_v, "latest": reg_latest, "q8": reg_q8},
        "tournament_leaderboard": tournament["leaderboard"],
        "scores": {
            "baseline_audition": {k: v for k, v in tournament["models"][baseline_tag].items() if k != "rows"},
            "baseline_heldout": {k: v for k, v in baseline_heldout.items() if k != "rows"},
            "fused_audition_singleshot": {k: v for k, v in fused_aud_single.items() if k != "rows"},
            "fused_heldout_singleshot": {k: v for k, v in fused_ho_single.items() if k != "rows"},
            "fused_heldout_director": {
                "n_tasks": len(fused_ho_dir_rows),
                "pass_count": dir_ho_pass,
                "pass_rate": round(dir_ho_pass / len(fused_ho_dir_rows), 4),
                "mean_score": dir_ho_mean,
                "mean_r100": dir_ho_r100,
            },
            "paired_audition_vs_parents": paired_aud_vs_parents,
            "paired_heldout_singleshot_vs_baseline": paired_ho_single_vs_base,
            "paired_heldout_director_vs_baseline": paired_ho_dir_vs_base,
            "paired_8task_singleshot_vs_baseline": paired_8task_single_vs_base,
        },
        "fused_audition_rows": fused_aud_single["rows"],
        "fused_heldout_singleshot_rows": fused_ho_single["rows"],
        "fused_heldout_director_rows": fused_ho_dir_rows,
        "vision_test": vision_test,
        "constitutional": constitutional_metadata(),
    }
    build_report["receipt_sha384"] = canonical_sha384(build_report)
    rep_path = fam_dir / f"{family_key}_v{generation}_build_report.json"
    rep_path.write_text(json.dumps(build_report, indent=2) + "\n", encoding="utf-8")

    # Write standardized nuclide-staff-onboarding/v1 card into models/hiring/ AND fam_dir
    best_sample = max(fused_ho_dir_rows, key=lambda r: (1 if r["clean"] else 0, r["score"], r["swellmark"]["r_mean_100"]))
    slug = spec["staff_name"].lower().replace(" ", "_")
    onboarding_card: Dict[str, Any] = {
        "schema": "nuclide-staff-onboarding/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": spec["staff_name"],
        "title": spec["title"],
        "desk_name": spec["desk_name"],
        "desk_motto": spec["desk_motto"],
        "department": "Brand, Social & Creative Studio (Nuclide Research |||)",
        "reports_to": "Oakes Ames (Head of Brand & Social) & Nicholas Michael Kloster (CEO & Founder)",
        "hiring_manager": "Oakes Ames (Head of Brand & Social)",
        "synthesis_method": f"{ISOTOPE_FUSION_NAME} ({ISOTOPE_FUSION_TECHNICAL_NAME})",
        "runtime": f"Ollama Local Open-Weight ({spec['ollama_tag']})",
        "ollama_tag": spec["ollama_tag"],
        "invoke_command": f"oakes-creative ask --desk {family_key} \"<brief>\"",
        "vendor_family": spec["vendor_family"],
        "param_label": spec["param_label"],
        "quant": "Q4_K_M (master Q8_0 sealed)",
        "vision_enabled": bool(active_mmproj is not None),
        "fused_gguf_q4": str(merged_q4),
        "fused_gguf_q4_sha384": file_sha384(merged_q4),
        "fused_gguf_q8_sha384": merge_report["out_sha384"],
        "parent_isotopes": merge_report["isotopes"],
        "preload_vet_verdict": "PASS",
        "preload_vet_critical_findings": 0,
        "preload_vet_receipt_path": str(fam_dir / "PRELOAD_VET_RECEIPT.json"),
        "scores": build_report["scores"],
        "verbatim_sample": {
            "task_id": best_sample["id"],
            "mode": best_sample["mode"],
            "score": best_sample["score"],
            "clean": best_sample["clean"],
            "swellmark_r100": best_sample["swellmark"]["r_mean_100"],
            "text": best_sample["text"],
        },
        "status": "ACTIVE_HIRED",
        "constitutional": constitutional_metadata(),
    }
    onboarding_card["receipt_sha384"] = canonical_sha384(onboarding_card)
    card_name = f"onboarding_{slug}_oakes_{family_key}.json"
    (fam_dir / card_name).write_text(json.dumps(onboarding_card, indent=2) + "\n", encoding="utf-8")
    HIRING_DIR.mkdir(parents=True, exist_ok=True)
    (HIRING_DIR / card_name).write_text(json.dumps(onboarding_card, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== [{family_key.upper()}] {spec['staff_name']} ({spec['ollama_tag']}) COMPLETE ({build_report['wall_s']}s) ===\n"
        f"  Held-Out Baseline    : {baseline_heldout['mean_score']}/100 ({baseline_heldout['pass_count']}/4 clean, R={baseline_heldout['mean_r100']})\n"
        f"  Held-Out Single-Shot : {fused_ho_single['mean_score']}/100 ({fused_ho_single['pass_count']}/4 clean, R={fused_ho_single['mean_r100']})\n"
        f"  Held-Out Director    : {dir_ho_mean}/100 ({dir_ho_pass}/4 clean, R={dir_ho_r100})\n"
        f"  8-Task Paired vs Base: +{paired_8task_single_vs_base['wins_01']}:-{paired_8task_single_vs_base['regressions_10']} "
        f"(McNemar p={paired_8task_single_vs_base['mcnemar_exact_p']})\n"
        f"  Onboarding Card      : {HIRING_DIR / card_name}",
        flush=True,
    )
    return build_report


def write_studio_dossier(reports: Dict[str, Dict[str, Any]], studio_root: Path = DEFAULT_STUDIO_ROOT) -> Path:
    """Compile the unified Nuclide Research ||| Creative Studio Hiring Dossier & SHA-384 seal."""
    dossier: Dict[str, Any] = {
        "contract": CREATIVE_STUDIO_CONTRACT,
        "organization": CANONICAL_BRAND_MARK,
        "hiring_manager": "Oakes Ames (Head of Brand & Social)",
        "process_name": ISOTOPE_FUSION_NAME,
        "technical_name": ISOTOPE_FUSION_TECHNICAL_NAME,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hires": {
            k: {
                "staff_name": r["staff_name"],
                "title": r["title"],
                "desk_name": r["desk_name"],
                "ollama_tag": r["ollama_tag"],
                "vendor_family": r["vendor_family"],
                "vision_enabled": r["vision_enabled"],
                "n_fused_isotopes": len(r["merge_receipt"]["isotopes"]),
                "merge_method": r["merge_receipt"]["method"],
                "applied_weights": r["applied_weights"],
                "scores": r["scores"],
                "report_receipt_sha384": r["receipt_sha384"],
            }
            for k, r in reports.items()
        },
        "constitutional": constitutional_metadata(),
    }
    dossier["receipt_sha384"] = canonical_sha384(dossier)
    out_json = studio_root / "CREATIVE_STUDIO_DOSSIER.json"
    out_json.write_text(json.dumps(dossier, indent=2) + "\n", encoding="utf-8")

    # Seal top-level dossier + family build reports
    seal_lines: List[str] = [f"{file_sha384(out_json)}  {out_json.name}"]
    for k in sorted(reports):
        fam_dir = studio_root / CREATIVE_STUDIO_ROSTER[k]["dir_name"]
        for p in sorted(fam_dir.glob("*_build_report.json")) + sorted(fam_dir.glob("oakes-*.gguf")):
            rel = p.relative_to(studio_root)
            seal_lines.append(f"{file_sha384(p)}  {rel}")
    (studio_root / "SHA384SUMS.oakes_creative.txt").write_text("\n".join(seal_lines) + "\n", encoding="utf-8")
    return out_json


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Oakes Ames Creative Studio via Isotope Fusion (CGEM).")
    ap.add_argument("--family", default="all", choices=["all", "social", "story", "muse"])
    ap.add_argument("--root", default=str(DEFAULT_STUDIO_ROOT))
    ap.add_argument("--generation", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vet-only", action="store_true")
    ap.add_argument("--reuse-vet", action="store_true")
    ap.add_argument("--skip-duel", action="store_true")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--keep-isotopes", action="store_true", help="Keep temporary Ollama isotope tags")
    args = ap.parse_args(argv)

    root = Path(args.root)
    families = ["story", "muse", "social"] if args.family == "all" else [args.family]
    reports: Dict[str, Dict[str, Any]] = {}
    for fam in families:
        existing_rep = root / CREATIVE_STUDIO_ROSTER[fam]["dir_name"] / f"{fam}_v{args.generation}_build_report.json"
        if existing_rep.is_file() and not args.vet_only:
            print(f"[{fam}] Reusing already-completed build report {existing_rep}", flush=True)
            reports[fam] = json.loads(existing_rep.read_text(encoding="utf-8"))
            continue
        rep = run_family_pipeline(
            fam,
            studio_root=root,
            generation=args.generation,
            threads=args.threads,
            vet_only=args.vet_only,
            reuse_vet=args.reuse_vet,
            skip_duel=args.skip_duel,
            skip_merge=args.skip_merge,
            cleanup_isotopes=not args.keep_isotopes,
        )
        reports[fam] = rep

    if not args.vet_only:
        # Also include any previously built sibling family reports in the unified dossier
        for fam, spec in CREATIVE_STUDIO_ROSTER.items():
            if fam not in reports:
                prev = root / spec["dir_name"] / f"{fam}_v{args.generation}_build_report.json"
                if prev.is_file():
                    reports[fam] = json.loads(prev.read_text(encoding="utf-8"))
        dpath = write_studio_dossier(reports, studio_root=root)
        print(f"\n=== OAKES AMES CREATIVE STUDIO DOSSIER SEALED: {dpath} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
