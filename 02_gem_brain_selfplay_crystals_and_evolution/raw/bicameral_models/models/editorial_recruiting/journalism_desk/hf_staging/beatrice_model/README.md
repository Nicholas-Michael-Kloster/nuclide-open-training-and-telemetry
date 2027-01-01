---
license: gemma
base_model:
  - bartowski/gemma-2-2b-it-GGUF
  - mradermacher/Gemma-2-2B-Opus-Instruct-GGUF
  - featherless-ai-quants/MergeBench-gemma-2-2b-it_math-GGUF
  - featherless-ai-quants/tergel-gemma-2-2b-it-math-fs-gpt4o-bon-GGUF
tags:
  - nuclide-research
  - isotope-fusion
  - cgem
  - slerp
  - gguf
  - gemma-2
  - philosophy
  - mathematics
  - calibration
language:
  - en
pipeline_tag: text-generation
library_name: gguf
---

# Beatrice Lindholm (`millet-philmath:v1`) - Nuclide Research |||

**Investigative Philosophy & Mathematics Journalist (First Principles Desk)**  
Synthesized by **Nuclide Research |||** via **Isotope Fusion (Calibration-Guided Evolutionary Merging, CGEM)** using streaming 4-isotope Riemannian Karcher spherical linear interpolation (SLERP) on `Google Gemma-2-2B` (`2.61B` parameters, `288/288` tensors merged, `0` NaN, `0` Inf).

- **Full Non-Proprietary Empirical Article:** [papers.nuclide-research.com/open-weight-hiring-isotope-fusion/](https://papers.nuclide-research.com/open-weight-hiring-isotope-fusion/)
- **Companion Cross-Family Co-Author (Statistical Analysis):** [`Frontal-Lobe/millet-stats-nadia-okafor-llama32-3b-cgem`](https://huggingface.co/Frontal-Lobe/millet-stats-nadia-okafor-llama32-3b-cgem)
- **Non-Proprietary Benchmark & Telemetry Dataset:** [`Frontal-Lobe/nuclide-open-weight-hiring-and-isotope-fusion-dataset`](https://huggingface.co/datasets/Frontal-Lobe/nuclide-open-weight-hiring-and-isotope-fusion-dataset)

## Isotope Fusion (CGEM) Provenance & Weights

Before download, a zero-download HTTP-Range GGUF header probe rejected `featherless-ai-quants/MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH-GGUF` for a 1-tensor shape mismatch (`dims=1`). All four surviving `Gemma-2-2B` `Q8_0` isotopes passed Layer-1 static supply-chain vetting (`0` critical findings), `288/288` exact tensor parity, and `4/4` Stage-3 domain auditions:

| Parent Isotope (Hugging Face) | Stage-3 Score (`Pass`) | Mean `Phi_4` | CGEM Weight | Cosine to Merged |
| :--- | :---: | :---: | :---: | :---: |
| `featherless-ai-quants/MergeBench-gemma-2-2b-it_math-GGUF` | `100.00` (`4/4`) | `0.6584` | **`0.2753`** | `0.999837` |
| `mradermacher/Gemma-2-2B-Opus-Instruct-GGUF` | `97.50` (`4/4`) | `0.6573` | **`0.2581`** | `0.999838` |
| `featherless-ai-quants/tergel-gemma-2-2b-it-math-fs-gpt4o-bon-GGUF` | `95.00` (`4/4`) | `0.6878` | **`0.2481`** | `0.999939` |
| `bartowski/gemma-2-2b-it-GGUF` (KV anchor) | `92.50` (`4/4`) | `0.6154` | **`0.2185`** | `0.999949` |

- **Merge Integrity:** `288/288` tensors merged via streaming Riemannian Karcher SLERP (`0` NaN, `0` Inf, `mean_rms_ratio = 1.000087`).
- **Quantization Artifacts Provided:**
  - `beatrice-brain-gemma2-2b-Q4_K_M.gguf` (`1.71 GB`, daily local CPU driver, `SHA-384: 6adb2de78449b7e454ec1658115c73069bfc3dfffe4439bc718db0418fa21f7bb5b806185e10d8919622d14558437e05`)
  - `beatrice-brain-gemma2-2b-Q8_0.gguf` (`2.78 GB`, full precision master, `SHA-384: a291aad4bb358d995db1ad70726d14c131f50afd33cd4c5ec6bcde479d4f5552420a3a9c2c8dbbbd4fb78e0495386215`)

## Apples-to-Apples `Q4_K_M` Paired Evaluation (`N = 8`)

| Metric | Untrained Anchor (`Q4_K_M`) | Fused + Trained `millet-philmath:v1` (`Q4_K_M`) | Notes |
| :--- | :---: | :---: | :--- |
| **Distributional Sharpness `Phi_4`** | `0.6224` | **`0.6684`** (`+0.0460`) | Sharper calibrated focus |
| **Token Entropy `H` (nats)** | `0.9880` | **`0.9022`** (`-0.0858`) | Lower excess dispersion |
| **Em Dashes / Privacy Leaks** | `0` / `0` | **`0` / `0`** | Clean across all 8 tasks |
| **Locked Regex Pass / Semantic Pass** | `8/8` (`98.75`) | `7/8` (`95.62`) / **`8/8` (`97.50`)** | Negation-blind regex FP logged below |

## Honest Scope Limits & Release Note

- **Negation-Blind Regex False Positive (`phil_ho_03`):** The locked pre-registered gate held automatic `:latest` promotion because a naive regex matched the bare token `"sentient"` inside Beatrice's explicit denial (*"these models are not sentient and do not possess moral agency or consciousness"*). Semantic audit confirmed `100.0` on that task (`8/8` true pass, `97.50` mean score).
- **Logical Precision Boundary:** On `phil_ho_01` (`90.0`), the compact `2.61B` checkpoint briefly inverted necessary vs. sufficient phrasing; cross-family review and human line-editing remain mandatory for formal philosophical claims.
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

## Quickstart (Ollama)

```bash
huggingface-cli download Frontal-Lobe/millet-philmath-beatrice-lindholm-gemma2-2b-cgem beatrice-brain-gemma2-2b-Q4_K_M.gguf Modelfile --local-dir .
ollama create millet-philmath:v1 -f Modelfile
ollama run millet-philmath:v1 "Explain why Riemannian Karcher SLERP preserves tensor norms better than flat linear averaging."
```
