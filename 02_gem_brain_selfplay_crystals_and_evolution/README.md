---
license: apache-2.0
language:
- en
task_categories:
- text-generation
- reinforcement-learning
tags:
- self-play
- lora
- crystal-ledger
- evolution-ledger
- isotope-fusion
- operational-metacognition
- nuclide-research
configs:
- config_name: nine_sister_lora_shards
  data_files:
  - split: train
    path: data/nine_sister_lora_shards.jsonl
- config_name: cycle9_sage_rotation
  data_files:
  - split: train
    path: data/cycle9_sage_rotation.jsonl
- config_name: cycle10_sage_kl_phi4
  data_files:
  - split: train
    path: data/cycle10_sage_kl_phi4.jsonl
- config_name: cycle17_full314_wave_cache
  data_files:
  - split: train
    path: data/cycle17_full314_wave_cache.jsonl
- config_name: cycle18_lever2_selfplay_v1
  data_files:
  - split: train
    path: data/cycle18_lever2_selfplay_v1.jsonl
- config_name: cycle18_lever2_selfplay_v2
  data_files:
  - split: train
    path: data/cycle18_lever2_selfplay_v2.jsonl
- config_name: dance9_master_crystals
  data_files:
  - split: train
    path: data/dance9_master_crystals.jsonl
- config_name: gem_n_verified_crystals
  data_files:
  - split: train
    path: data/gem_n_verified_crystals.jsonl
- config_name: factory_v3_verified_crystals
  data_files:
  - split: train
    path: data/factory_v3_verified_crystals.jsonl
- config_name: cycle14_mach_swarm
  data_files:
  - split: train
    path: data/cycle14_mach_swarm.jsonl
- config_name: cycle14_mach_swarm_2m
  data_files:
  - split: train
    path: data/cycle14_mach_swarm_2m.jsonl
- config_name: model_evolution_ledgers
  data_files:
  - split: train
    path: data/model_evolution_ledgers.jsonl
- config_name: oakes_creative_audition_rows
  data_files:
  - split: train
    path: data/oakes_creative_audition_rows.jsonl
- config_name: oakes_creative_stage5_rows
  data_files:
  - split: train
    path: data/oakes_creative_stage5_rows.jsonl
- config_name: gem_idea_vault
  data_files:
  - split: train
    path: data/gem_idea_vault.jsonl
---

# GEM Brain Self-Play, 9-Sister LoRA Shards, Verified Crystals & Evolution Ledgers (630 Rows + 7 F16 LoRA Weights) · Nuclide Research |||

Complete, unredacted self-play training corpora, 9-Sister Honeycomb LoRA shards, verified crystal ledgers, Isotope Fusion / Editorial / Oakes Creative evolution and audition ledgers, F16 LoRA `.npz` adapters, and the complete GEM Open Idea Vault published by **Nuclide Research |||**.

## Included Datasets & Artifacts

- **9-Sister Honeycomb LoRA Shards (`nine_sister_lora_shards`):** Individual LoRA training shards and crystal ledgers for all 9 sisters (`zoe`, `gemma`, `tosi`, `mono`, `tetra`, `eliza`, `sage`, `flora`, `lumen`) plus `DANCE9_CHOREOGRAPHY_REPORT.json`.
- **Self-Play & Wave-Cache Corpora:** `cycle9_sage_rotation`, `cycle10_sage_kl_phi4`, `cycle17_full314_wave_cache` (`204` rows), `cycle18_lever2_selfplay_v1` & `v2`, `dance9_master_crystals`, `gem_n_verified_crystals`, `factory_v3_verified_crystals`, and `cycle14_mach_swarm` stress telemetry.
- **Model Evolution & Audition Ledgers:** All evolution ledgers (`claire`, `lauren`, `harriet_cross`, `julian_aldridge`, `beatrice_lindholm`, `nadia_okafor`, `oakes_muse_gemma3`, `oakes_social_qwen35`, `oakes_story_llama32`, `cli-smoke-partner`), creative audition/stage-5 rows, hiring dossiers, and LoRA training scripts.
- **F16 LoRA Adapter Weights (`weights/`):** `7` `.npz` adapter checkpoints (`bicameral_os_qwen25_05b_r8.npz`, `gem_eng_ml_qwen25_coder_15b_f16lora.lora.npz`, `gem_pmm_2_qwen25_15b_f16lora.lora.npz`, `sage-brain-f16-lora.npz`, `sage-brain-v2-f16-lora.npz`, `zoe-lever2-f16-lora.npz`, `zoe-lever2-v2-f16-lora.npz`).
- **GEM Open Idea Vault (`gem_idea_vault`):** Full open research idea registry with hypothesis logs and linked OMR entries.
- **SHA-384 Verification:** Every file sealed in `SHA384SUMS.txt`.

## Constitutional & Research Scope Notice

`Digital Research + Nuclide Research = Open Research.`

All data in this repository is published verbatim for open, reproducible computational research (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`). Measurements and telemetry are empirical records only (`measurement != evidence != belief update != action`).

- **Website:** [https://www.nuclide-research.com/](https://www.nuclide-research.com/)
- **Hugging Face Hub:** [https://huggingface.co/Frontal-Lobe](https://huggingface.co/Frontal-Lobe)
- **GitHub Mirror:** [https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry](https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry)

