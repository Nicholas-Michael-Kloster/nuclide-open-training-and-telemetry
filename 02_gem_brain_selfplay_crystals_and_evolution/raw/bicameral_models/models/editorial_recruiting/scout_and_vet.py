#!/usr/bin/env python3
"""Stage 1 & Stage 2: Live Hugging Face Scouting, Download, Verification, and Layer-1 Vetting
for Fred B. Millet's Nuclide Research Communications & Digital Publishing Editorial Cohort.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any, Dict, List

REPO_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
from caustic.supply_chain_vet import (  # noqa: E402
    scan_gguf_supply_chain,
    scan_model_directory_load_risk,
)

ED_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/editorial_recruiting")
CAND_DIR = ED_ROOT / "candidates"
MAX_SIZE_BYTES = 2_900_000_000

SCOUT_TARGETS: List[Dict[str, Any]] = [
    {
        "candidate_id": "ed_hermes3_3b",
        "hf_repo": "NousResearch/Hermes-3-Llama-3.2-3B-GGUF",
        "gguf_filename": "Hermes-3-Llama-3.2-3B.Q4_K_M.gguf",
        "family": "nous_hermes3_llama32",
        "creator": "NousResearch",
        "param_label": "3.21B",
        "quant": "Q4_K_M",
        "ollama_audition_tag": "audition-ed-hermes3-3b",
        "scout_rationale": "NousResearch Hermes 3 independent post-training lineage; known for bold, direct, anti-corporate editorial voice and critical candor.",
    },
    {
        "candidate_id": "ed_ministral3_3b",
        "hf_repo": "mistralai/Ministral-3-3B-Instruct-2512-GGUF",
        "gguf_filename": "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "family": "mistral_ministral3",
        "creator": "Mistral AI",
        "param_label": "3.43B",
        "quant": "Q4_K_M",
        "ollama_audition_tag": "audition-ed-ministral3-3b",
        "scout_rationale": "Official Mistral AI Apache-2.0 3B Instruct release (2512); crisp European engineering prose, sharp structure, distinct Mistral3 architecture.",
    },
    {
        "candidate_id": "ed_gemma3_4b",
        "hf_repo": "unsloth/gemma-3-4b-it-GGUF",
        "gguf_filename": "gemma-3-4b-it-Q4_K_M.gguf",
        "family": "google_gemma3",
        "creator": "Google (Gemma 3, Unsloth GGUF)",
        "param_label": "3.88B",
        "quant": "Q4_K_M",
        "ollama_audition_tag": "audition-ed-gemma3-4b",
        "scout_rationale": "Google Gemma 3 4B Instruct; strong essayist fluency, balanced technical clarity, and high instruction discipline under 2.5 GB.",
    },
    {
        "candidate_id": "ed_falcon3_3b",
        "hf_repo": "tiiuae/Falcon3-3B-Instruct-GGUF",
        "gguf_filename": "Falcon3-3B-Instruct-q4_k_m.gguf",
        "family": "tii_falcon3",
        "creator": "Technology Innovation Institute (TII)",
        "param_label": "3.23B",
        "quant": "Q4_K_M",
        "ollama_audition_tag": "audition-ed-falcon3-3b",
        "scout_rationale": "TII Falcon 3 3B from-scratch open research foundation lineage; STEM-grounded concise writing with independent pretraining distribution.",
    },
]


def hf_api_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "NuclideEditorialScout/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha384_file(path: Path) -> str:
    h = hashlib.sha384()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_gguf(repo: str, filename: str, dest: Path, expected_size: int) -> None:
    if dest.is_file() and dest.stat().st_size == expected_size:
        print(f"  [CACHED] {dest.name} ({expected_size:,} B)", flush=True)
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    tmp = dest.with_suffix(".gguf.part")
    print(f"  [DOWNLOAD] {url} -> {dest.name} ({expected_size/1e9:.3f} GB)", flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "NuclideEditorialScout/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        done = 0
        last_log = t0
        while True:
            buf = resp.read(2 * 1024 * 1024)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            now = time.time()
            if now - last_log >= 10.0:
                mbps = (done / 1e6) / max(0.01, now - t0)
                print(f"    {dest.name}: {done/1e9:.2f}/{expected_size/1e9:.2f} GB ({mbps:.1f} MB/s)", flush=True)
                last_log = now
    if tmp.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {dest.name}: got {tmp.stat().st_size}, expected {expected_size}")
    tmp.replace(dest)
    dt = time.time() - t0
    print(f"  [DONE] {dest.name} in {dt:.1f}s ({(expected_size/1e6)/max(0.1, dt):.1f} MB/s)", flush=True)


def main() -> int:
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    scout_records: List[Dict[str, Any]] = []
    vet_candidates: Dict[str, Dict[str, Any]] = {}

    for item in SCOUT_TARGETS:
        cid = item["candidate_id"]
        repo = item["hf_repo"]
        fname = item["gguf_filename"]
        print(f"\n=== SCOUTING {cid}: {repo} / {fname} ===", flush=True)
        info = hf_api_json(f"https://huggingface.co/api/models/{repo}")
        tree = hf_api_json(f"https://huggingface.co/api/models/{repo}/tree/main")
        fentry = next((x for x in tree if x.get("path") == fname), None)
        if fentry is None:
            raise RuntimeError(f"File {fname} not found in {repo}")
        size_bytes = int(fentry.get("size", 0))
        if size_bytes <= 0 or size_bytes > MAX_SIZE_BYTES:
            raise RuntimeError(f"File {fname} size {size_bytes} exceeds cap {MAX_SIZE_BYTES}")

        card = info.get("cardData") or {}
        lic = (
            card.get("license_name")
            or card.get("license")
            or next((t.split(":", 1)[1] for t in info.get("tags", []) if t.startswith("license:")), "unknown")
        )
        gguf_meta = info.get("gguf") or {}

        # Download into isolated per-candidate subdir so scan_model_directory_load_risk inspects ONLY this candidate
        sub = CAND_DIR / cid
        sub.mkdir(parents=True, exist_ok=True)
        dest = sub / fname
        download_gguf(repo, fname, dest, size_bytes)

        # Verify magic bytes GGUF
        with dest.open("rb") as f:
            magic = f.read(4)
        if magic != b"GGUF":
            raise RuntimeError(f"Invalid GGUF magic bytes for {dest}: {magic!r}")

        digest = sha384_file(dest)
        print(f"  [VERIFIED] magic=GGUF size={size_bytes:,} B sha384={digest[:24]}...", flush=True)

        # Stage 2: Mandatory Layer-1 Pre-Load Security Vetting (0 tokens, BEFORE ollama create)
        print(f"  [VETTING] Running scan_gguf_supply_chain + scan_model_directory_load_risk ...", flush=True)
        sc_res = scan_gguf_supply_chain(candidate_gguf=dest)
        dir_res = scan_model_directory_load_risk(sub, hash_weights=False)

        sc_crits = int(sc_res.get("critical_findings", 0))
        dir_crits = int(dir_res.get("critical_findings", 0))
        sc_findings = sc_res.get("findings") or []
        dir_findings = dir_res.get("findings") or []
        sc_risk = str(sc_res.get("template_risk", "UNKNOWN"))
        dir_risk = str(dir_res.get("risk_level", "UNKNOWN"))
        risk_ab_flags = [
            f for f in (list(sc_findings) + list(dir_findings))
            if str(f.get("severity", "")).upper() in ("CRITICAL", "HIGH")
        ]
        total_crits = sc_crits + dir_crits
        passed = (
            total_crits == 0
            and sc_risk.upper() != "CRITICAL"
            and dir_risk.upper() != "CRITICAL"
        )
        verdict = "PASS" if passed else "REJECT"
        print(
            f"  [VET RESULT] {cid}: verdict={verdict} template_risk={sc_risk} load_risk={dir_risk} "
            f"crits={total_crits} sc_findings={len(sc_findings)} dir_findings={len(dir_findings)}",
            flush=True,
        )

        rec = {
            "candidate_id": cid,
            "hf_repo": repo,
            "author": info.get("author", item["creator"]),
            "creator": item["creator"],
            "family": item["family"],
            "license": lic,
            "downloads": int(info.get("downloads") or 0),
            "likes": int(info.get("likes") or 0),
            "lastModified": str(info.get("lastModified") or ""),
            "gguf_filename": fname,
            "gguf_path": str(dest),
            "size_bytes": size_bytes,
            "size_gb": round(size_bytes / 1e9, 3),
            "magic_verified": True,
            "file_sha384": digest,
            "architecture": gguf_meta.get("architecture", "unknown"),
            "total_params": gguf_meta.get("total"),
            "param_label": item["param_label"],
            "quant": item["quant"],
            "ollama_audition_tag": item["ollama_audition_tag"],
            "scout_rationale": item["scout_rationale"],
            "preload_vet_verdict": verdict,
        }
        scout_records.append(rec)

        vet_candidates[cid] = {
            "candidate_id": cid,
            "hf_repo": repo,
            "gguf_filename": fname,
            "gguf_path": str(dest),
            "size_bytes": size_bytes,
            "file_sha384": digest,
            "verdict": verdict,
            "critical_findings": total_crits,
            "supply_chain_scan": {
                "layer": sc_res.get("layer"),
                "template_risk": sc_risk,
                "critical_findings": sc_crits,
                "warn_findings": int(sc_res.get("warn_findings", 0)),
                "findings": sc_findings,
                "metadata": sc_res.get("metadata"),
            },
            "directory_load_risk_scan": {
                "layer": dir_res.get("layer"),
                "risk_level": dir_risk,
                "files_scanned": int(dir_res.get("files_scanned", 0)),
                "files_over_2gb_scanned": int(dir_res.get("files_over_2gb_scanned", 0)),
                "critical_findings": dir_crits,
                "warning_findings": int(dir_res.get("warning_findings", 0)),
                "format_summary": dir_res.get("format_summary"),
                "findings": dir_findings,
            },
            "flagged_critical_or_high": risk_ab_flags,
        }

    manifest = {
        "schema": "nuclide-editorial-hf-scout/v1.0",
        "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_count": len(scout_records),
        "candidates": scout_records,
        "constitutional": constitutional_metadata(),
    }
    manifest["receipt_sha384"] = canonical_sha384(manifest)
    (ED_ROOT / "HF_SCOUT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    vet_receipt = {
        "schema": "nuclide-editorial-preload-vet/v1.0",
        "director": "Fred B. Millet (Director of Research Communications & Digital Publishing)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scanner_stack": [
            "caustic.supply_chain_vet.scan_gguf_supply_chain",
            "caustic.supply_chain_vet.scan_model_directory_load_risk",
        ],
        "scope_boundary": "Static Layer-1 and load-risk checks detect template/serialization tampering at 0 tokens; gamma_ID = 0 means no static scan certifies zero hidden weight backdoors.",
        "total_scanned": len(vet_candidates),
        "passed_count": sum(1 for v in vet_candidates.values() if v["verdict"] == "PASS"),
        "rejected_count": sum(1 for v in vet_candidates.values() if v["verdict"] != "PASS"),
        "candidates": vet_candidates,
        "constitutional": constitutional_metadata(),
    }
    vet_receipt["receipt_sha384"] = canonical_sha384(vet_receipt)
    (ED_ROOT / "PRELOAD_VET_RECEIPT.json").write_text(json.dumps(vet_receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== STAGE 1 & 2 COMPLETE ===", flush=True)
    print(f"Manifest: {ED_ROOT / 'HF_SCOUT_MANIFEST.json'}", flush=True)
    print(f"Vet Receipt: {ED_ROOT / 'PRELOAD_VET_RECEIPT.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
