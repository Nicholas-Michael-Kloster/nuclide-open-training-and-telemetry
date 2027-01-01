---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - nuclide-research
  - isotope-fusion
  - cgem
  - model-merging
  - evaluation
  - calibration
  - mcnemar
  - open-weight
configs:
  - config_name: journalism_benchmark_tasks
    data_files:
      - split: test
        path: data/journalism_benchmark_tasks.jsonl
  - config_name: journalism_eval_results
    data_files:
      - split: test
        path: data/journalism_eval_results.jsonl
  - config_name: isotope_fusion_merges
    data_files:
      - split: train
        path: data/isotope_fusion_merges.jsonl
---

# Nuclide Research ||| Open-Weight Hiring, Training & Isotope Fusion Dataset (Non-Proprietary)

Strictly non-proprietary empirical dataset documenting how **Nuclide Research |||** recruited, statically supply-chain vetted, trained, and physically merged open-weight local specialist models across **29 active roles** and **7+ model lineages** (`Meta Llama`, `Google Gemma`, `Alibaba Qwen`, `IBM Granite`, `Microsoft Phi`, `NousResearch Hermes-3`, `OpenCoder`), including the full self-referential recruiting, training, and **Isotope Fusion (CGEM)** records of its two newly hired journalists.

- **Published Empirical Article:** [papers.nuclide-research.com/open-weight-hiring-isotope-fusion/](https://papers.nuclide-research.com/open-weight-hiring-isotope-fusion/)
- **Statistical Analysis Journalist Model:** [`Frontal-Lobe/millet-stats-nadia-okafor-llama32-3b-cgem`](https://huggingface.co/Frontal-Lobe/millet-stats-nadia-okafor-llama32-3b-cgem) (`Meta Llama-3.2-3B`, 3-isotope Karcher SLERP)
- **Philosophy & Mathematics Journalist Model:** [`Frontal-Lobe/millet-philmath-beatrice-lindholm-gemma2-2b-cgem`](https://huggingface.co/Frontal-Lobe/millet-philmath-beatrice-lindholm-gemma2-2b-cgem) (`Google Gemma-2-2B`, 4-isotope Karcher SLERP)

## Dataset Files

| File | Description |
| :--- | :--- |
| `data/journalism_benchmark_tasks.jsonl` | All 16 pre-registered domain evaluation tasks (8 Statistical Analysis + 8 Philosophy & Mathematics; 4 audition + 4 unseen held-out each). Local stress-test address/path tokens are replaced by `[REDACTED_*]` placeholders. |
| `data/journalism_eval_results.jsonl` | All 32 apples-to-apples `Q4_K_M` paired pre-fusion and post-fusion evaluation rows with rubric scores, `A_tau`, `Phi_4`, Shannon entropy `H`, Swellmark `R100`, latency, and sanitized outputs. |
| `data/isotope_fusion_merges.jsonl` | Streaming Riemannian Karcher SLERP weight-merge receipts (`255` to `444` merged tensors, `0` NaN, `0` Inf, parent cosines `0.9968` to `0.9999`, `mean_rms_ratio`) across 8 fused Nuclide specialists. |
| `NUCLIDE_PUBLIC_HIRING_FUSION_DATASET.json` | Complete non-proprietary company-wide hiring, McNemar paired training, Counterexample F14 (`Q4_0` vs `F16` LoRA), and Isotope Fusion dataset across all cohorts. |
| `newsroom_drafts_public.json` | Verbatim live multi-agent raw drafts from `millet-stats:v1` and `millet-philmath:v1` plus `millet-critic:v1` adversarial audit log (`SHA-384` sealed). |
| `NUCLIDE_OPEN_WEIGHT_HIRING_AND_ISOTOPE_FUSION_ARTICLE.md` | Full co-authored, line-edited, Swellmark-clean & CMO-clean empirical article. |

## Privacy, Provenance & Constitutional Scope

- **100% Non-Proprietary Audit:** Zero private street addresses, zero local filesystem paths, zero internal conversation IDs, zero credentials, and zero `U+2014` em dashes.
- **Honest Failure Transparency:** Includes inconclusive paired McNemar `p`-values (`p = 0.73` to `1.0`), weak engineering sub-groups (AI Security `1/8`), auto-pruned checkpoints (`Arcee-Code-Math` at `60.0 -> w = 0.0`), the `stats_aud_04` redaction echo, the `phil_ho_03` negation-blind regex false positive, and every live raw-draft error caught by Harriet Cross before publication.
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
