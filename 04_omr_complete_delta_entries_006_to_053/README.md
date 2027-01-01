---
license: apache-2.0
language:
- en
task_categories:
- text-generation
- question-answering
tags:
- operational-metacognition
- bug-radar
- humaneval
- mbpp
- bio-helix
- lockbox
- bandpass-market
- nuclide-research
configs:
- config_name: entry049_tricorder_bug_radar_telemetry
  data_files:
  - split: test
    path: data/entry049_tricorder_bug_radar_telemetry.jsonl
- config_name: entry049_raw_generations
  data_files:
  - split: test
    path: data/entry049_raw_generations.jsonl
- config_name: entry049_peer_probes
  data_files:
  - split: test
    path: data/entry049_peer_probes.jsonl
- config_name: entry049_mutant_counterfactuals
  data_files:
  - split: test
    path: data/entry049_mutant_counterfactuals.jsonl
- config_name: entry046_checkpoint_primary
  data_files:
  - split: test
    path: data/entry046_checkpoint_primary.jsonl
- config_name: entry046_checkpoint_peer
  data_files:
  - split: test
    path: data/entry046_checkpoint_peer.jsonl
- config_name: t25_blind_lockbox_manifest
  data_files:
  - split: test
    path: data/t25_blind_lockbox_manifest.jsonl
- config_name: entry013_bandpass_cross_family_mcq
  data_files:
  - split: test
    path: data/entry013_bandpass_cross_family_mcq.jsonl
- config_name: entry013_bandpass_live_26b_steered
  data_files:
  - split: test
    path: data/entry013_bandpass_live_26b_steered.jsonl
- config_name: entry013_bandpass_stereo_freeform
  data_files:
  - split: test
    path: data/entry013_bandpass_stereo_freeform.jsonl
- config_name: open_weight_6family_telemetry
  data_files:
  - split: test
    path: data/open_weight_6family_telemetry.jsonl
- config_name: five_book_arena_prompts
  data_files:
  - split: test
    path: data/five_book_arena_prompts.jsonl
- config_name: five_book_arena_telemetry
  data_files:
  - split: test
    path: data/five_book_arena_telemetry.jsonl
- config_name: entry008_digital_twin_guardrail_canaries
  data_files:
  - split: test
    path: data/entry008_digital_twin_guardrail_canaries.jsonl
- config_name: entry009_live_bpe_proxy_telemetry
  data_files:
  - split: test
    path: data/entry009_live_bpe_proxy_telemetry.jsonl
- config_name: entry011_specialist_vs_generalist_telemetry
  data_files:
  - split: test
    path: data/entry011_specialist_vs_generalist_telemetry.jsonl
- config_name: entry012_live_google_steering_telemetry
  data_files:
  - split: test
    path: data/entry012_live_google_steering_telemetry.jsonl
- config_name: entry015_closed_cloud_gemini_telemetry
  data_files:
  - split: test
    path: data/entry015_closed_cloud_gemini_telemetry.jsonl
- config_name: cross_model_experiment_ledger
  data_files:
  - split: test
    path: data/cross_model_experiment_ledger.jsonl
- config_name: omr_evidence_reports_and_receipts
  data_files:
  - split: test
    path: data/omr_evidence_reports_and_receipts.jsonl
---

# Complete OMR Delta Dataset: Entries 006-022, 049 Tricorder Bug Radar, 052-053 Bio-Helix, T2.5 Blind Lockbox & Five-Book Arena (5,184 Rows) · Nuclide Research |||

Closes every remaining data gap in **Operational Metacognition Research (Entries 001 through 053)** so **100% of OMR benchmark suites, raw generations, peer probes, mutant counterfactuals, lockbox manifests, and sealed evidence receipts** are publicly downloadable and inspectable on Hugging Face, GitHub, and `nuclide-research.com`.

## Key Included Telemetry & Evidence Suites

- **Entry 049 (HumanEval/MBPP Tricorder Bug Radar):** `entry049_tricorder_bug_radar_telemetry` (`300` rows), `entry049_raw_generations` (`300` rows), `entry049_peer_probes` (`600` rows), and `entry049_mutant_counterfactuals` (`40` rows), plus full report & proofs.
- **Entries 052 & 053 (Bio-Helix Braiding & Real-Token Hive):** Sealed JSON reports, docs, and SHA-384 receipts.
- **T2.5 Blind Lockbox (`t25_blind_lockbox_manifest`):** `1,000` disjoint holdout pool rows.
- **Entry 013 Bandpass Market Constellation:** Cross-family MCQ, live 26B steered, and stereo freeform telemetry JSONLs plus live/offline replay receipts.
- **Open-Weight 6-Family & Five-Book Arena Telemetry:** `open_weight_6family_telemetry` (`1,200` rows) and `five_book_arena_telemetry` (`250` rows + `250` original prompts).
- **Entries 006-022 Core Telemetry & Reports:** Full live BPE proxy, specialist-vs-generalist, live Google steering, closed-cloud Gemini, guardrail canaries, Entry 046 checkpoints, and all `61` JSON evidence reports.

Both raw verbatim files (`raw_jsonl/`, `receipts/`) and Hugging Face Dataset Viewer normalized JSONLs (`data/`) are provided and sealed in `SHA384SUMS.txt`.

## Constitutional & Research Scope Notice

`Digital Research + Nuclide Research = Open Research.`

All data in this repository is published verbatim for open, reproducible computational research (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`). Measurements and telemetry are empirical records only (`measurement != evidence != belief update != action`).

- **Website:** [https://www.nuclide-research.com/](https://www.nuclide-research.com/)
- **Hugging Face Hub:** [https://huggingface.co/Frontal-Lobe](https://huggingface.co/Frontal-Lobe)
- **GitHub Mirror:** [https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry](https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry)

