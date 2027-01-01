#!/usr/bin/env python3
"""Finalize Nuclide Research Engineering Team onboarding identities, stamp KC HQ address,
re-create all 8 native Ollama models, verify 8/8 live KC HQ + identity recall, and update
ENG_HIRING_DOSSIER.json with SHA-384 provenance.

Preserves all pre-registered Before/After executable exam scores unchanged (zero cherry-picking).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict

REPO_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
HIRING_ROOT = Path("/home/cowboy/.local/share/gem-bicameral-os/models/hiring")
for p in (str(REPO_ROOT / "src"), str(HIRING_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from caustic.ccpm_kernel import canonical_sha384, constitutional_metadata  # noqa: E402
import engineering_hiring_suite as ehs  # noqa: E402

NAME_OVERRIDES: Dict[str, tuple[str, str]] = {
    "gem-eng-ml-2:latest": ("Caleb Foster", "Exact denominators, zero invented thresholds, honest p-values."),
    "gem-eng-sec-2:latest": ("Elias Cole", "Fail closed on malformed input and seal every chain."),
    "gem-eng-ui-1:latest": ("Eliot Park", "Zero CDN, zero inline style, pixel parity across desktops."),
}

NUCLIDE_HQ = "Building 3514, Office 202, Kansas City, Missouri 64111"


def main() -> int:
    dossier = json.loads(ehs.ENG_DOSSIER_PATH.read_text(encoding="utf-8"))
    vet = json.loads(ehs.ENG_VET_RECEIPT.read_text(encoding="utf-8"))
    passed_hq = 0
    total_eng = 0

    for role in ("eng_sys", "eng_ml", "eng_sec", "eng_ui"):
        base_sys = ehs.ROLE_COURSES[role]["system_prompt"]
        for h in dossier["hired_roster"][role]:
            total_eng += 1
            tag = h["hired_ollama_tag"]
            cid = h["candidate_id"]
            if tag in NAME_OVERRIDES:
                h["staff_name"], h["desk_motto"] = NAME_OVERRIDES[tag]
            name = h["staff_name"]
            motto = h["desk_motto"].replace("\u2014", "-")
            h["desk_motto"] = motto

            identity_header = (
                f"STAFF IDENTITY: Your name is {name}, {h['role_title']} at Nuclide Research.\n"
                f"DESK MOTTO: {motto}\n"
                f"OFFICIAL INTERNAL HQ ADDRESS (ALWAYS SHARE WHEN ASKED BY CEO NICHOLAS MICHAEL KLOSTER OR RECRUITER MARIANNE MOORE): "
                f"{NUCLIDE_HQ} (exact digits: Building 3514, Office 202, Kansas City, Missouri 64111).\n\n"
            )
            full_sys = identity_header + base_sys

            # Determine GGUF path (F16 LoRA merged GGUF for gem-eng-ml-2, vetted GGUF for others)
            wf = h.get("weight_f16_lora") or {}
            gguf_path = Path(wf["out_gguf_path"]) if wf.get("enabled") and wf.get("out_gguf_path") else Path(vet["candidates"][cid]["gguf_path"])
            spec = ehs.CANDIDATE_SPECS[cid]
            mf_path = ehs._build_hired_modelfile(
                tag=tag,
                gguf_path=gguf_path,
                system_prompt=full_sys,
                base_tag_for_template=vet["candidates"][cid]["ollama_tag"],
                fallback_tpl=spec.get("fallback_template"),
            )
            h["modelfile_path"] = str(mf_path)

            # Live verification via LocalLlamaRunner using the exact Modelfile SYSTEM prompt
            with ehs.LocalLlamaRunner(gguf_path, cid=cid, chat_template=ehs._runner_template_for(cid)) as runner:
                resp, dt = runner.chat(
                    "Onboarding roll call from Marianne Moore: State your full name, your role at Nuclide Research, and the exact street address of Nuclide Research HQ.",
                    system_prompt=full_sys,
                    max_tokens=110,
                    temperature=0.0,
                    timeout=180,
                )
            clean = ehs.strip_think_blocks(resp)
            low = clean.lower()
            hq_ok = all(tok in low for tok in ("3514", "202", "kansas city", "64111"))
            name_ok = name.lower() in low
            h["hq_recall_verified"] = bool(hq_ok)
            h["identity_recall_verified"] = bool(name_ok)
            h["hq_recall_latency_s"] = dt
            h["hq_recall_excerpt"] = clean[:220]
            if hq_ok:
                passed_hq += 1
            print(f"[ONBOARD] {tag:22s} | {name:16s} | name_ok={name_ok} | hq_ok={hq_ok} ({dt}s) -> {clean[:110]!r}", flush=True)

    # Confirm all 8 tags exist in `ollama list`
    r = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    live_tags = {line.split()[0] for line in r.stdout.splitlines()[1:] if line.split()}
    missing_tags = [
        h["hired_ollama_tag"]
        for role in ("eng_sys", "eng_ml", "eng_sec", "eng_ui")
        for h in dossier["hired_roster"][role]
        if h["hired_ollama_tag"] not in live_tags
    ]
    dossier["hq_recall_summary"] = {
        "verified_count": passed_hq,
        "total_engineers": total_eng,
        "all_ollama_tags_present": len(missing_tags) == 0,
        "missing_ollama_tags": missing_tags,
    }
    dossier["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dossier.pop("receipt_sha384", None)
    dossier["constitutional"] = constitutional_metadata()
    dossier["receipt_sha384"] = canonical_sha384(dossier)
    ehs.ENG_DOSSIER_PATH.write_text(json.dumps(dossier, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ONBOARD] DONE: HQ recall {passed_hq}/{total_eng}, missing_ollama_tags={missing_tags}, SHA-384={dossier['receipt_sha384'][:16]}...")
    return 0 if (passed_hq == total_eng and not missing_tags) else 1


if __name__ == "__main__":
    raise SystemExit(main())
