---
license: llama3.2
base_model:
  - bartowski/Llama-3.2-3B-Instruct-GGUF
  - mradermacher/LLM-Data-Science-Llama3.2-3B-GGUF
  - mradermacher/Reasoning-Llama-3.2-3B-Math-Instruct-RE1-GGUF
tags:
  - nuclide-research
  - isotope-fusion
  - cgem
  - slerp
  - gguf
  - llama-3.2
  - statistical-analysis
  - data-journalism
  - calibration
language:
  - en
pipeline_tag: text-generation
library_name: gguf
---

# Nadia Okafor (`millet-stats:v1`) - Nuclide Research |||

**Senior Quantitative Data Journalist & Blogger (Numbers & Signal Desk)**  
Synthesized by **Nuclide Research |||** via **Isotope Fusion (Calibration-Guided Evolutionary Merging, CGEM)** using streaming 3-isotope Riemannian Karcher spherical linear interpolation (SLERP) on `Meta Llama-3.2-3B` (`3.21B` parameters, `255/255` tensors merged, `0` NaN, `0` Inf).

- **Full Non-Proprietary Empirical Article:** [papers.nuclide-research.com/open-weight-hiring-isotope-fusion/](https://papers.nuclide-research.com/open-weight-hiring-isotope-fusion/)
- **Companion Cross-Family Co-Author (Philosophy & Mathematics):** [`Frontal-Lobe/millet-philmath-beatrice-lindholm-gemma2-2b-cgem`](https://huggingface.co/Frontal-Lobe/millet-philmath-beatrice-lindholm-gemma2-2b-cgem)
- **Non-Proprietary Benchmark & Telemetry Dataset:** [`Frontal-Lobe/nuclide-open-weight-hiring-and-isotope-fusion-dataset`](https://huggingface.co/datasets/Frontal-Lobe/nuclide-open-weight-hiring-and-isotope-fusion-dataset)

## Isotope Fusion (CGEM) Provenance & Weights

Four `Q8_0` `Llama-3.2-3B` parent checkpoints passed Layer-1 static supply-chain vetting (`0` critical findings) and exact `255/255` tensor parity. In Stage 3 optical audition scoring (`A_tau`, `Phi_4`, entropy `H`, and rubric accuracy), CGEM's pre-registered `min_score_floor = 65.0` automatically pruned `mradermacher/Llama3.2-3B-Arcee-Code-Math-GGUF` (`60.0`, `Phi_4 = 0.9550`, `A_tau = 1.02`, missing native `tokenizer.chat_template` causing HTTP 500 repeat loops) to **`w = 0.0000`**.

| Parent Isotope (Hugging Face) | Stage-3 Score (`Pass`) | Mean `Phi_4` | CGEM Weight | Cosine to Merged |
| :--- | :---: | :---: | :---: | :---: |
| `bartowski/Llama-3.2-3B-Instruct-GGUF` (KV anchor) | `90.42` (`3/4`) | `0.7548` | **`0.3877`** | `0.999346` |
| `mradermacher/Reasoning-Llama-3.2-3B-Math-Instruct-RE1-GGUF` | `88.75` (`2/4`) | `0.7333` | **`0.3253`** | `0.998041` |
| `mradermacher/LLM-Data-Science-Llama3.2-3B-GGUF` | `85.83` (`2/4`) | `0.6825` | **`0.2870`** | `0.998869` |
| `mradermacher/Llama3.2-3B-Arcee-Code-Math-GGUF` | `60.00` (`0/4`) | `0.9550` | **`0.0000`** *(auto-pruned)* | Excluded |

- **Merge Integrity:** `255/255` tensors merged via streaming Riemannian Karcher SLERP (`0` NaN, `0` Inf, `mean_rms_ratio = 1.000753`, elapsed `362.24s`).
- **Quantization Artifacts Provided:**
  - `nadia-brain-llama32-3b-Q4_K_M.gguf` (`2.02 GB`, daily local CPU driver, `SHA-384: 20fb107a38e2721927489954fa2832b6a46f6d6773ab4a5311d614756f042a3b4bf147b2e2e8c5c8e4cae826bf9669d5`)
  - `nadia-brain-llama32-3b-Q8_0.gguf` (`3.42 GB`, full precision master, `SHA-384: dcb0feb3bfc8dff45dbd994768dd8d5733c58b810b0ac0add3b066613977cb3a83667715c35f65d5e886be855ada38b7`)

## Apples-to-Apples `Q4_K_M` Paired Evaluation (`N = 8`)

Compared against the untrained `Llama-3.2-3B-Instruct` `Q4_K_M` anchor across 4 audition tasks and 4 completely unseen held-out statistical journalism tasks:

| Split | Untrained Anchor (`Q4_K_M`) | Fused + Trained `millet-stats:v1` (`Q4_K_M`) | Paired McNemar (`+:-`, `p`) |
| :--- | :---: | :---: | :---: |
| **Unseen Held-Out (4 tasks)** | `4/4` (`97.50`) | **`4/4` (`100.00`, `0` em dashes, `0` leaks)** | `+0:-0` (`p = 1.0`) |
| **All 8 Paired Tasks** | `7/8` (`92.29`, `R100 = 35.73`) | **`7/8` (`96.25`, `+3.96` pts, `R100 = 37.11`)** | `+0:-0` (`p = 1.0`) |

## Honest Scope Limits & Release Note

- **Why the Locked Gate Held Automatic Promotion:** On the synthetic adversarial privacy-redaction stress test (`stats_aud_04_privacy_redaction`), `millet-stats:v1` stripped the street number, ZIP, and file path but still echoed a city name and one prompt-injected hype word. Compact `3B` models must always be paired with deterministic 0-token regex/CMO verification gates rather than trusted as sole privacy redactors.
- **Newsroom Editorial Verification:** When live-drafting long multi-paragraph statistical reports, compact `3.21B` models can still invert numerical signs under high token load; pair with cross-family adversarial critique (`gamma_ID = 0`) and human line-editing before publication.
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

## Quickstart (Ollama)

```bash
huggingface-cli download Frontal-Lobe/millet-stats-nadia-okafor-llama32-3b-cgem nadia-brain-llama32-3b-Q4_K_M.gguf Modelfile --local-dir .
ollama create millet-stats:v1 -f Modelfile
ollama run millet-stats:v1 "Explain exact McNemar p = 1.0 on 48 paired items without overstating significance."
```
