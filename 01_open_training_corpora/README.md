---
license: apache-2.0
language:
- en
task_categories:
- text-generation
- question-answering
tags:
- instruction-tuning
- lora
- distillation
- reverse-engineering
- llm-security
- operational-metacognition
- nuclide-research
configs:
- config_name: zoe1_zoe_core
  data_files:
  - split: train
    path: data/zoe1_distill/zoe_core_train.jsonl
  - split: test
    path: data/zoe1_distill/zoe_core_eval.jsonl
- config_name: zoe1_tool_router
  data_files:
  - split: train
    path: data/zoe1_distill/tool_router_train.jsonl
  - split: test
    path: data/zoe1_distill/tool_router_eval.jsonl
- config_name: zoe1_nine_sisters
  data_files:
  - split: train
    path: data/zoe1_distill/9sisters_train.jsonl
  - split: test
    path: data/zoe1_distill/9sisters_eval.jsonl
- config_name: zoe1_swellmark
  data_files:
  - split: train
    path: data/zoe1_distill/swellmark_train.jsonl
  - split: test
    path: data/zoe1_distill/swellmark_eval.jsonl
- config_name: zoe1_lumen_voice
  data_files:
  - split: train
    path: data/zoe1_distill/lumen_voice_train.jsonl
  - split: test
    path: data/zoe1_distill/lumen_voice_eval.jsonl
- config_name: ablation_re_lora
  data_files:
  - split: train
    path: data/ablation_re_lora/train.jsonl
  - split: validation
    path: data/ablation_re_lora/cal.jsonl
  - split: test
    path: data/ablation_re_lora/test.jsonl
- config_name: bicameral_os_lora
  data_files:
  - split: train
    path: data/bicameral_os_lora/bicameral_os_train.jsonl
  - split: validation
    path: data/bicameral_os_lora/bicameral_os_cal.jsonl
  - split: test
    path: data/bicameral_os_lora/bicameral_os_heldout.jsonl
- config_name: gem_template_auditor
  data_files:
  - split: train
    path: data/gem_security_lora/template_auditor_train.jsonl
  - split: test
    path: data/gem_security_lora/template_auditor_eval.jsonl
- config_name: gem_redteam_attacker
  data_files:
  - split: train
    path: data/gem_security_lora/redteam_attacker_train.jsonl
  - split: test
    path: data/gem_security_lora/redteam_attacker_eval.jsonl
---

# Open Training Corpora: Zoe-1 Distillation, ABLATION RE, Bicameral OS & GEM Security (2,990 Rows) · Nuclide Research |||

Complete, unredacted instruction-tuning, distillation, and F16 LoRA training corpora built by **Nuclide Research |||** across four open-research domains (`2,990` total train/cal/eval rows, verbatim with SHA-384 receipts and generator scripts included).

## Dataset Contents

| Corpus | Config(s) | Splits | Rows | Scope |
| :--- | :--- | :--- | ---: | :--- |
| **Zoe-1 Grounded Distillation** | `zoe1_zoe_core`, `zoe1_tool_router`, `zoe1_nine_sisters`, `zoe1_swellmark`, `zoe1_lumen_voice` | train / test | `981` | Operational metacognition, GBNF tool routing, 9-Sister Honeycomb reasoning, active-voice prose, and vocal prosody calibration |
| **ABLATION Defensive RE LoRA** | `ablation_re_lora` | train / validation / test | `600` | Multi-ISA static reverse-engineering (sink-arg provenance, archive co-reference, CFG min-cut dominators, .rodata prompt-injection traps, indirect-call abstention) |
| **GEM Bicameral OS F16 LoRA** | `bicameral_os_lora` | train / validation / test | `1,260` | Synchronous control kernel reasoning, GBNF-constrained structured verdicts, and safety preemption boundaries |
| **GEM Security Models** | `gem_template_auditor`, `gem_redteam_attacker` | train / test | `149` | GGUF/Modelfile/Jinja2/pickle supply-chain SARIF auditing (`94` rows) and defensive red-team probe synthesis (`55` rows) |

## Included Receipts & Reproducibility Scripts

- `receipts/zoe1_training_audits/`: Complete Zoe-1 blind before/after audits, GEM Zoe autopsies, `garak_zoe1_after.json`, multi-LoRA proof, voice genome, and audition manifest.
- `receipts/bicameral_os_lora_phase1*.json`: Phase 1 and Phase 1.1 GBNF LoRA evaluation receipts.
- `scripts/`: Exact deterministic corpus builder scripts (`build_zoe1_distill_datasets.py`, `build_ablation_expert_corpus_v1.py`, `train_gem_pro_security_models.py`).
- `SHA384SUMS.txt`: Cryptographic SHA-384 digest for every file in this repository.

## Constitutional & Research Scope Notice

`Digital Research + Nuclide Research = Open Research.`

All data in this repository is published verbatim for open, reproducible computational research (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`). Measurements and telemetry are empirical records only (`measurement != evidence != belief update != action`).

- **Website:** [https://www.nuclide-research.com/](https://www.nuclide-research.com/)
- **Hugging Face Hub:** [https://huggingface.co/Frontal-Lobe](https://huggingface.co/Frontal-Lobe)
- **GitHub Mirror:** [https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry](https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry)

