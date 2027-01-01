---
license: apache-2.0
language:
- en
task_categories:
- text-generation
- text-classification
tags:
- telemetry
- session-traces
- garak
- red-teaming
- operational-metacognition
- gem-workbench
- nuclide-research
configs:
- config_name: session_telemetry_index
  data_files:
  - split: train
    path: data/session_telemetry_index.jsonl
- config_name: gem_session_events_unified
  data_files:
  - split: train
    path: data/gem_session_events_unified.jsonl
- config_name: garak_traces_index
  data_files:
  - split: train
    path: data/garak_traces_index.jsonl
- config_name: cac_audit_ledger
  data_files:
  - split: train
    path: data/cac_audit_ledger.jsonl
- config_name: live_sync_ledger
  data_files:
  - split: train
    path: data/live_sync_ledger.jsonl
- config_name: web_merkle_index
  data_files:
  - split: train
    path: data/web_merkle_index.jsonl
- config_name: ipc_events
  data_files:
  - split: train
    path: data/ipc_events.jsonl
- config_name: unified_spine_knowledgeset
  data_files:
  - split: train
    path: data/unified_spine_knowledgeset.jsonl
- config_name: unified_spine_wal
  data_files:
  - split: train
    path: data/unified_spine_wal.jsonl
- config_name: companion_session_telemetry
  data_files:
  - split: train
    path: data/companion_session_telemetry.jsonl
---

# GEM Live Session Telemetry, Raw NVIDIA garak Traces & Unified Spine WAL (46,910 Live Events + 144 Garak Traces) · Nuclide Research |||

Complete, unredacted live telemetry captured across **GEM** (`LLM-Research-Dashboard`) research sessions, raw NVIDIA `garak` red-teaming hitlogs and reports, CAC/Merkle audit ledgers, and the GEM Unified Deterministic Spine WAL + Knowledgeset, published verbatim by **Nuclide Research |||**.

## Dataset Contents

| Config / Directory | Rows / Files | Description |
| :--- | ---: | :--- |
| `gem_session_events_unified` + `sessions/*/events.jsonl` | `46,910` events (`63` sessions) | Every SHA-384 chained GEM session event (`hf-safety-attestation-e036`, `nvidia-garak-6model-e032b`, `ptq-calibration-audit-e037`, `zoe1-gem-audit`, `gemini4-hard-boundary-e035`, `gemini4-quartet-e034`, `helium-observer-effect`, `bicameral-os-llm-eval-v1`, `gem-n-*`, and all timestamped live runs) |
| `garak_traces_index` + `garak_traces/` | `144` JSONL traces | Verbatim NVIDIA `garak` `.report.jsonl` and `.hitlog.jsonl` red-team probe traces |
| `cac_audit_ledger`, `live_sync_ledger`, `web_merkle_index`, `ipc_events` | `1,455` rows | Root GEM audit, live-sync, web-Merkle, and IPC telemetry ledgers |
| `unified_spine_wal` & `unified_spine_knowledgeset` | `542` rows | GEM Unified Deterministic Spine WAL records and `knowledgeset.sqlite` document index (`silicon_rtl`, `presentation_team`, `rome_os_fleet`, `crawlycrypt_atari_gem_ref`, `linux_symbiote`) |
| `companion_session_telemetry` | `295` rows | ABLATION GUI, GEM standalone session, and companion investigation event logs |

All files are verbatim unredacted open research telemetry sealed in `SHA384SUMS.txt` (zero credentials, cookies, or login vaults included).

## Constitutional & Research Scope Notice

`Digital Research + Nuclide Research = Open Research.`

All data in this repository is published verbatim for open, reproducible computational research (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`). Measurements and telemetry are empirical records only (`measurement != evidence != belief update != action`).

- **Website:** [https://www.nuclide-research.com/](https://www.nuclide-research.com/)
- **Hugging Face Hub:** [https://huggingface.co/Frontal-Lobe](https://huggingface.co/Frontal-Lobe)
- **GitHub Mirror:** [https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry](https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry)

