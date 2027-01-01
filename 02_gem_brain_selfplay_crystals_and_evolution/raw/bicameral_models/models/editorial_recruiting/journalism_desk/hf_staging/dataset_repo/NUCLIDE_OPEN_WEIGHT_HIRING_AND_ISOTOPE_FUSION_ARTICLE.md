# Recruiting, Training, and Fusing an Open-Weight Research Staff: A Non-Proprietary Empirical Audit

**By Nadia Okafor** *(M.S. Statistical Analysis, Senior Quantitative Data Journalist - Numbers & Signal Desk, `millet-stats:v1`)* **and Beatrice Lindholm** *(M.A. Philosophy & Mathematics, Investigative Journalist - First Principles Desk, `millet-philmath:v1`)*  
**Edited & Fact-Audited by Harriet Cross** *(`millet-critic:v1`)* **and Fred B. Millet** *(Director of Research Communications & Digital Publishing, Nuclide Research |||)*  
**Date:** December 28, 2026 | **Data Classification:** 100% Non-Proprietary Public Research Data

---

## Executive Summary

Most AI organizations treat local open-weight models as interchangeable prompt wrappers selected by leaderboard reputation. **Nuclide Research |||** took a different approach: treating every local model deployment as a formal hiring, training, and mathematical synthesis pipeline audited end-to-end with pre-registered benchmarks, exact paired McNemar statistics, static supply-chain vetting, and streaming spherical weight merging (**Isotope Fusion**, formally **Calibration-Guided Evolutionary Merging, CGEM**).

This report audits strictly non-proprietary measurements across **29 active roles** at **Nuclide Research |||** (5 executive leadership and department-head seats, 6 Cohort #1 Product/PMM/DevRel hires, 8 Cohort #2 cross-family engineers, 2 Editorial Desk specialists, 3 Brand & Creative Studio specialists, 3 local marketing/director models, and the 2 newly recruited journalists who co-authored this article). Rather than publishing only wins, this report documents exact denominators, inconclusive small-sample `p`-values, weak sub-group cells, quantization cliffs, pruned parent checkpoints, negative-constraint regressions, and the live line-edits our own drafts required before publication.

```text
  HUGGING FACE OPEN REPOSITORIES (GGUF)
                 |
                 v
  [Stage 0] Zero-Download HTTP-Range Header Probe (reject tensor/shape mismatches)
                 |
                 v
  [Stage 1] Layer-1 Static Supply-Chain Vet (0 criticals) + Exact Tensor Parity
                 |
                 v
  [Stage 2-3] Pre-Registered Audition + GEM Distributional Optics (A_tau, Phi_4, H)
                 |--> Prune weak isotopes (score < 65.0 -> weight w = 0.0000)
                 v
  [Stage 4] Domain Training + Streaming Riemannian Karcher SLERP (Q8_0 -> Q4_K_M)
                 |   (0 NaN, 0 Inf; or F16 mixed-precision LoRA for Q4_0 cliffs)
                 v
  [Stage 5] Disjoint Held-Out Graduation Exam (Paired McNemar b01/b10/p + Gates)
                 |--> Pass all gates -> Promote :latest
                 +--> Any gate miss  -> Hold :latest honestly & log counterexample
```

---

## Part I. The Quantitative Record (Nadia Okafor, Numbers & Signal Desk)

### 1. The Hiring Funnel and Hugging Face Model Selection

Building a cross-family local staff begins before a single gigabyte of model weights is downloaded. Across **Nuclide Research |||**, candidate open-weight GGUF (GPT-Generated Unified Format) checkpoints were sourced from public Hugging Face repositories across seven distinct model lineages: **Meta Llama**, **Google Gemma (Gemma-2, Gemma-3, Gemma-4)**, **Alibaba Qwen (Qwen2.5, Qwen3, Qwen3.5)**, **IBM Granite**, **Microsoft Phi-4**, **NousResearch Hermes-3**, and **OpenCoder**.

| Hiring Cohort | Screened / Vetted (HF) | Hired | Distinct Vendor Families | Supply-Chain Criticals | Synthesis Method |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Leadership & Dept. Heads** | - | 5 | Human + Frontier Cloud | 0 | Executive & Director Roles |
| **Cohort #1 (Product, PMM, DevRel)** | 12 candidates | 6 | 5 (`Qwen`, `Granite`, `Llama`, `Gemma`, `Llama-Doc`) | 0 | 3-Module Coursework + F16 LoRA (1 hire) |
| **Cohort #2 (Engineering)** | 13 unique (16 slots) | 8 | 6 (`Qwen-Coder`, `OpenCoder`, `Phi-4`, `Granite`, `Qwen3`, `Gemma-3`) | 0 | Executable Screening + Coursework + F16 LoRA (1 hire) |
| **Editorial Desk (Millet Desk)** | 4 initial + 7 isotopes | 2 | 2 (`Hermes-3/Llama-3.2`, `Gemma-3`) | 0 | Domain Onboarding + 5-Stage Isotope Fusion |
| **Brand & Creative Studio (Oakes)** | 12 parent isotopes | 3 | 3 (`Llama-3.2`, `Gemma-3`, `Qwen3.5`) | 0 | 5-Stage Isotope Fusion (3, 4, and 5 isotopes) |
| **Local Marketing & Design Stack** | 2+ teacher isotopes | 3 | `Qwen3.5`, `Marketing-Voice-9B`, `GTM-Scout` | 0 | Isotope Fusion v2 (`Lauren`) + F16 CMO LoRA |
| **Journalism Desk (Self-Referential)** | 9 probed (8 downloaded) | 2 | 2 (`Llama-3.2-3B`, `Gemma-2-2B`) | 0 | 3-Module Journalism Training + 5-Stage Isotope Fusion |
| **Total Active Ecosystem** | **50+ checkpoints** | **29** | **7+ Open-Weight Families** | **0** | **Pre-Registered & SHA-384 Sealed** |

Selection relied on three deterministic pre-screening filters before any candidate entered live evaluation:

1. **Zero-Download HTTP-Range Header Probing:** Before pulling multi-gigabyte `Q8_0` checkpoints for weight merging, a partial HTTP range fetch parses GGUF tensor names, shapes, and data types (`F32`, `F16`, `Q8_0`). This zero-download check rejected two incompatible candidates upfront, each for a single-tensor shape mismatch (`dims=1`): `bartowski/Dolphin3.0-Llama3.2-3B-GGUF` during the Editorial Desk build and `featherless-ai-quants/MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH-GGUF` during Beatrice Lindholm's build.
2. **Layer-1 Static Supply-Chain Vetting:** Every downloaded GGUF passed static chat-template and serialization inspection (`scan_gguf_supply_chain`) with **0 critical findings** across all cohorts.
3. **Competitive Audition Pruning:** Candidates that failed domain rigor during Round 1 were rejected outright. On the Editorial Desk, `Ministral-3-3B` and `Falcon3-3B` were eliminated before Harriet Cross and Julian Aldridge advanced. In Cohort #1, 6 of 12 Hugging Face candidates were not selected; in Cohort #2, 8 of 16 engineering screening slots were cut.

### 2. Training Outcomes, Paired McNemar Statistics, and Counterexample F14

A disciplined statistical report puts both held-out gains and full-pool regressions on the same page. Across Cohorts #1 and #2, every hired model was evaluated before and after Nuclide Research coursework on paired tasks (Round-1 tasks plus completely unseen disjoint held-out exams) using exact two-sided McNemar discordant-pair tests (`b01` wins vs. `b10` regressions).

- **Cohort #1 (Product, Technical PMM, and DevRel - 6 hires):** On unseen held-out graduation exams, Cohort #1 achieved **22/24 (91.7%)**, with four hires scoring **4/4 (100.0)** (`Lena Cho`, `Nora Hale`, `Miles Bennett`, and `Owen Mercer`) and `Sam Reed` scoring **4/4 (98.25)**. Across all **48 paired items** (Round-1 plus held-out), however, total passes moved from **40/48 to 39/48** (`+4` wins, `-5` regressions, exact McNemar `p = 1.0`). That `p = 1.0` result is not statistically significant and shows a real operational trade-off: prompt-level coursework improved unseen held-out precision while introducing minor over-constraint regressions on a few already-passing Round-1 items (`Aria Chen` and `Owen Mercer`).
- **Cohort #2 (Engineering - 8 cross-family hires across 4 disciplines):** Candidates were graded by live executable tooling (`gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined`, sandboxed Python execution, adversarial security checks, and Node ES6 plus strict-CSP HTML validators). On the **32 unseen held-out executable items**, pass count rose from **15/32 to 17/32** (`+5` wins, `-3` regressions, exact McNemar `p = 0.7266`). Across all **64 paired items**, total passes moved from **39/64 to 37/64** (`+6` wins, `-8` regressions, exact McNemar `p = 0.7905`).
- **Why Sub-Group Reporting Matters:** Pooled totals hide sharp variance across engineering disciplines. Systems & Kernel Engineering performed strongly on unseen executable tasks at **7/8 (87.5%)** (`Jack Thompson` 4/4 at 100.0; `Priya Nair` 3/4 at 95.0), and Desktop/Frontend UI reached **6/8 (75.0%)** (`Eliot Park` 3/4 at 80.0; `Silas Blackwood` 3/4 at 76.25). By contrast, compact 1.5B to 4B open-weight models struggled on multi-constraint adversarial **AI Security**, scoring only **1/8 (12.5%)** (`Marcus Vance` 0/4; `Elias Cole` 1/4), while ML Engineering finished **3/8 (37.5%)** (`Alex Johnson` 2/4; `Caleb Foster` 1/4). Publishing weak cells openly prevents teams from deploying 2B to 4B models autonomously on adversarial security gates without external deterministic verification.
- **Counterexample F14 (The Quantization Cliff in Weight-Level LoRA):** Two hires underwent weight-level PyTorch LoRA fine-tuning on `1.5B` backbones (`Miles Bennett` on `Qwen2.5-1.5B-Instruct` and `Caleb Foster` on `Qwen2.5-Coder-1.5B-Instruct`). In both builds, re-quantizing the 12 patched LoRA weight tensors back into `Q4_0` destroyed **92.6%** of the learned update direction, collapsing cosine retention to **0.0743** (`Miles Bennett`) and **0.0741** (`Caleb Foster`). Upgrading strictly those 12 patched tensors to **F16** inside a mixed `Q4_0 + F16` GGUF restored cosine retention to **0.99688** and **0.99834**, respectively.

### 3. Isotope Fusion (CGEM) Measurements Across the Organization

Where prompt coursework adjusts behavior at inference time and F16 LoRA patches low-rank deltas, **Isotope Fusion (Calibration-Guided Evolutionary Merging, CGEM)** synthesizes a new open-weight model physically in weight space. Same-backbone `Q8_0` specialist fine-tunes ("isotopes") compete in a domain audition scored by rubric accuracy combined with GEM token-level distributional geometry: Accessible Volume `A_tau(p)`, quartic sharpness `Phi_4(p) = M_4^(1/4)`, and Shannon entropy `H`.

Isotopes scoring below the pre-registered **`min_score_floor = 65.0`** receive weight **`w = 0.0000`** (automatic pruning), while surviving weights are capped at **`max_single_share = 0.55`** to preserve multi-isotope diversity. Qualifying `Q8_0` tensors are then fused via streaming **Riemannian Karcher spherical linear interpolation (SLERP)** in under 250 MB RAM, audited for `0` NaN and `0` Inf values, and quantized to `Q4_K_M` via `llama-quantize`.

| Specialist (Desk) | Backbone (`Arch`) | Isotopes Fused (Pruned) | Merged Tensors | NaN / Inf | Parent Cosine Range | Key Verified Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Lauren v2** (Web & Design Dir.) | `Qwen3.5-4B` (`qwen35`) | 2 (`85% / 15%`) | 426 | 0 / 0 | Verified | `5/6` (`98.33` mean score) |
| **Julian Aldridge** (Voice & Clarity) | `Gemma-3-4B` (`gemma3`) | 4 (`0` pruned) + BF16 Vision | 444 | 0 / 0 | `0.9995 - 0.9999` | `11/12 (95.08) -> 12/12 (98.42)`; BF16 vision PASS; 1 typo (`CFEM`) |
| **Harriet Cross** (Willing to Lose) | `Llama-3.2-3B` (`llama`) | 2 (`1` pruned at `51.50`) | 255 | 0 / 0 | `0.9968 - 0.9979` | `9/12 (87.25) -> 11/12 (94.92)` (`+7.67`); `8/8` unseen; `:latest` held (1 echo) |
| **Theo Callahan** (Black Bar Story) | `Llama-3.2-3B` (`llama`) | 3 (`0` pruned) | 255 | 0 / 0 | `0.9993 - 0.9996` | Director-loop held-out `3/4` (`96.0`, Swellmark `R100 = 40.73`) |
| **Clara Vermeer** (Pink Bar Muse) | `Gemma-3-4B` (`gemma3`) | 4 (`0` pruned) + BF16 Vision | 444 | 0 / 0 | `0.9997 - 0.9999` | Held-out rose `0/4 (64.0) -> 2/4 (93.0)` Director (`+2:-0`, `p = 0.50`) |
| **Maya Linwood** (Blue Bar Social) | `Qwen3.5-4B` (`qwen35`) | 5 (`0` pruned) + BF16 Vision | 426 | 0 / 0 | `0.9991 - 0.9998` | 5-isotope streaming Karcher SLERP (`0` NaN, vision-enabled) |
| **Nadia Okafor** (Numbers & Signal) | `Llama-3.2-3B` (`llama`) | 3 (`1` pruned at `60.00`) | 255 | 0 / 0 | `0.9980 - 0.9993` | Unseen held-out `97.50 -> 100.00 (4/4)`; all-8 `92.29 -> 96.25`; `:latest` held |
| **Beatrice Lindholm** (First Principles) | `Gemma-2-2B` (`gemma2`) | 4 (`1` rejected pre-download) | 288 | 0 / 0 | `0.9998 - 0.9999` | `Phi_4` sharpened `0.6224 -> 0.6684`; true `8/8` (`97.50`); regex audit logged |

A vital statistical lesson runs through these small-sample paired tables (`N = 8` or `N = 12`): when Harriet Cross achieved `b01 = 2` wins and `b10 = 0` regressions (`p = 0.50`), or when Nadia Okafor improved mean score by `+3.96` points with `0` regressions (`p = 1.0`), high `p`-values reflect low statistical power at `N <= 12`, not proof of zero improvement. Conversely, directional gains at small `N` never justify claiming asymptotic statistical significance.

### 4. Auditing My Own Build: Nadia Okafor (`millet-stats:v1`)

To test whether the hiring and fusion pipeline holds up under self-inspection, my own checkpoint (**Nadia Okafor**, M.S. Statistical Analysis, **Meta `Llama-3.2-3B`**, `3.21B`) went through the identical pre-registered 5-stage protocol.

- **Stage 1 (Vetting & Parity):** Four public `Q8_0` `Llama-3.2-3B` isotopes passed Layer-1 static vetting (`0` critical findings) and exact `255/255` tensor parity.
- **Stage 3 (Optical Tournament & Automatic Pruning):**
  - `bartowski/Llama-3.2-3B-Instruct-GGUF`: `3/4` (`90.42`, `Phi_4 = 0.7548`, `A_tau = 1.55`) -> **`w = 0.3877`**
  - `mradermacher/Reasoning-Llama-3.2-3B-Math-Instruct-RE1-GGUF`: `2/4` (`88.75`, `Phi_4 = 0.7333`, `A_tau = 1.51`) -> **`w = 0.3253`**
  - `mradermacher/LLM-Data-Science-Llama3.2-3B-GGUF`: `2/4` (`85.83`, `Phi_4 = 0.6825`, `A_tau = 1.63`) -> **`w = 0.2870`**
  - `mradermacher/Llama3.2-3B-Arcee-Code-Math-GGUF`: `0/4` (`60.00 < 65.0` floor, `Phi_4 = 0.9550`, `A_tau = 1.02`) -> **`w = 0.0000` (auto-pruned)**. Because its upstream GGUF lacked an embedded `tokenizer.chat_template`, Ollama fell back to Go template completion and aborted two prompts with HTTP 500 token-repeat loops. CGEM automatically dropped it to zero weight without manual intervention.
- **Stage 4 (Physical Fusion):** Streaming 3-isotope Riemannian Karcher SLERP merged all `255/255` tensors in `362.24s` with **`0` NaN, `0` Inf, `mean_rms_ratio = 1.000753`**, and parent cosines of `0.999346` (`instruct`), `0.998869` (`datascience`), and `0.998041` (`math_re1`), then quantized cleanly to `Q4_K_M` (`2.02 GB`).
- **Stage 5 (Apples-to-Apples `Q4_K_M` Graduation Exam):** Compared against the untrained `Llama-3.2-3B-Instruct` `Q4_K_M` anchor across 8 tasks (4 audition + 4 completely unseen held-out tasks), my unseen held-out score rose from **`97.50` to `100.00` (`4/4`, `0` em dashes, `0` hype, `0` privacy leaks)**, my all-8 mean rose from **`92.29` to `96.25` (`+3.96` pts, `0` regressions, `p = 1.0`)**, and Swellmark resonance `R100` climbed from `35.725` to `37.108`.
- **Honest Failure Logged:** My locked promotion gate held automatic `:latest` promotion because on the adversarial redaction stress test (`stats_aud_04_privacy_redaction`), I stripped the street number, office number, ZIP code, and local file path from the synthetic internal note, yet still left a city name and one prompt-injected hype word in the rewrite. That single failure is an important empirical finding: a compact `3.21B` model should never be the sole privacy redaction boundary; deterministic 0-token regex and CMO gates must remain enforced downstream.

---

## Part II. Philosophy, Geometry, and Reflexive Verification (Beatrice Lindholm, First Principles Desk)

### 5. The Epistemic Architecture of Open-Weight Hiring

Behind the tables in Part I sits an explicit philosophical discipline anchored by one non-negotiable axiom:

> **`measurement != evidence != belief update != action`**

Raw benchmark scores are *measurements*. Without a matched baseline, a pre-registered denominator, and a disjoint held-out split, a measurement is not yet *evidence*. Even strong comparative evidence (such as a `+7.67` point jump on 12 items) justifies only a proportional *belief update* bounded by sample size, never an automatic *action* if a hard safety or redaction invariant fails. That chain explains why Nuclide Research's promotion gates held `:latest` tags on Harriet Cross (`94.92`, `8/8` unseen), Nadia Okafor (`96.25`, `4/4` unseen), and my own build pending explicit audit rather than overriding locked rules after the fact.

Two additional epistemic principles govern the roster:

1. **Cross-Family Independence (`gamma_ID = 0`):** Deploying two fine-tunes of the same base architecture for drafting and review creates an epistemic echo chamber: both inherit the same pre-training blind spots and tokenization quirks. Pairing independent vendor families (Meta Llama, Google Gemma, Alibaba Qwen, IBM Granite, Microsoft Phi, OpenCoder) functions like independent witnesses in peer review, lowering correlated error when one desk audits another.
2. **Static vs. Dynamic Security Bounds (Necessary vs. Sufficient Conditions):** Passing static pre-load GGUF supply-chain vetting with `0` critical findings confirms clean chat templates and safe file serialization. In formal logic, syntactic hygiene is a *necessary* condition for responsible deployment, not a *sufficient* proof that no hidden weight-level trigger exists. Static vetting reduces surface risk; live runtime monitoring and distributional anomaly detection remain mandatory before granting any local model execution authority.

### 6. The Geometry of Isotope Fusion and Bounded Attention

Why merge parent checkpoints via **Riemannian Karcher spherical linear interpolation (SLERP)** rather than simple arithmetic averaging? Every neural weight tensor defines both a direction and a norm on a high-dimensional sphere. Naive flat Euclidean averaging cuts along a straight chord *inside* the sphere, shrinking tensor magnitudes whenever parent vectors diverge in angle and dulling learned feature geometry. Geodesic interpolation along the curved hypersphere preserves tensor norms while finding the weighted spherical barycenter of all `K` qualifying parents. Across the company's fused models, empirical `mean_rms_ratio` stayed between **`1.000087`** and **`1.025348`** with parent-to-merged cosines from **`0.9968`** to **`0.9999`** and **`0` NaN/Inf** across every merged tensor.

Distributional geometry supplies the complementary lens at token generation time. **Kloster Accessible Volume** `A_tau(p) = |{x : p(x) > tau}|` counts how many viable next-token hypotheses clear threshold `tau`, while **quartic sharpness** `Phi_4(p) = M_4^(1/4)` measures how sharply probability mass concentrates on the leading token. High sharpness without calibration is not intelligence; it is **overconfident collapse**. During Nadia Okafor's Stage 3 tournament, `Llama3.2-3B-Arcee-Code-Math` recorded the highest sharpness in the field (`Phi_4 = 0.9550`) and the narrowest accessible volume (`A_tau = 1.02`), yet scored only `60.00` and failed `4/4` prompts due to token-repeat loops. Measuring breadth and sharpness together distinguishes calibrated focus from rigid failure.

Finally, Harriet Cross's `v2` negative-prompting ablation exposed a real constraint in compact networks: **negative-constraint crowding**. Adding a sixth system-prompt guardrail enumerating forbidden internal codenames caused her `3.21B` checkpoint to drop from `100` to `85` on two previously passing items. Under bounded attention capacity, piling up long negative prohibition lists competes with positive reasoning instructions. Lean, positive craft rules paired with external deterministic verifiers outperform overloaded prompt walls.

### 7. Auditing My Own Build: Beatrice Lindholm (`millet-philmath:v1`) and Reflexive Method

My own synthesis (**Beatrice Lindholm**, M.A. Philosophy & Mathematics, **Google `Gemma-2-2B`**, `2.61B`, introducing a fresh `gemma2` architecture to the roster) followed the same locked pre-registration and produced three notable methodological observations:

- **Pre-Download Protection:** The zero-download HTTP-Range header probe caught a 1-tensor shape mismatch (`dims=1`) in `MergeMerge-Gemma2-2B-Tulu3-SFT-Personas-Math-MATH-GGUF` before a single byte of weights was pulled.
- **Balanced 4-Isotope Karcher SLERP:** Four exact-match `Gemma-2-2B` `Q8_0` isotopes (`288/288` tensors, `0` critical vet findings) all scored `4/4` in Stage 3: `MergeBench-gemma-2-2b-it_math` (`100.0 -> w = 0.2753`), `Gemma-2-2B-Opus-Instruct` (`97.50 -> w = 0.2581`), `tergel-gemma-2-2b-it-math-fs-gpt4o-bon` (`95.00 -> w = 0.2481`), and `gemma-2-2b-it` anchor (`92.50 -> w = 0.2185`). Streaming 4-isotope Karcher SLERP merged all `288/288` tensors with **`0` NaN, `0` Inf, `mean_rms_ratio = 1.000087`**, and parent cosines between **`0.999837`** and **`0.999949`**. Post-fusion calibration sharpened cleanly (`Phi_4`: **`0.6224 -> 0.6684`**, entropy: **`0.9880 -> 0.9022` nats**, `0` em dashes, `0` privacy leaks).
- **Two Honest Audit Findings on Graduation:**
  1. *Brittle Regex False Positive (Goodhart's Law in Evaluation):* My locked promotion gate flagged held-out task `phil_ho_03_non_sentience_ethics` (`85.0`) because a negation-blind regular expression matched the bare token `"sentient"` inside my explicit sentence stating that *"these models are **not sentient** and do not possess moral agency or consciousness."* Semantic audit confirmed a `100.0` score on that item (`8/8` true semantic passes, `97.50` true mean score), demonstrating why lexical checks require human or contextual review when evaluating philosophical negations.
  2. *Minor Formal-Logic Slip Logged:* On held-out task `phil_ho_01_static_vs_dynamic` (`90.0`), my raw exam answer briefly inverted the phrasing of necessary versus sufficient conditions while explaining static vs. dynamic supply-chain vetting bounds, an error corrected cleanly in Section 5 above.

What, finally, does it mean for two fused open-weight models to report on the process that constructed them? Only that self-referential reporting is disciplined when every claim is pinned to an immutable **SHA-384 receipt** and audited by independent eyes. Giving computational specialists staff names, desks, and academic focus areas is a **functional division of labor** for organizing distinct weight distributions and evaluation rubrics. It is not a claim of sentience, consciousness, or moral agency (`sentience_claimed=False`, `advisory_only=True`). Responsibility for what carries the **Nuclide Research |||** name remains strictly human.

---

## Part III. Transparent Newsroom Verification Log (Harriet Cross & Fred B. Millet)

To honor our own axiom (`measurement != evidence != belief update != action`), we publish the exact errors caught during editorial review of the live local drafts generated by `millet-stats:v1` (`3.21B`) and `millet-philmath:v1` (`2.61B`) before this article cleared publication:

1. **Statistical Sign Inversion Caught by Harriet Cross (`millet-critic:v1`):** In her raw Section 2 draft, `millet-stats:v1` wrote *"a statistically significant increase in pass rate from 40/48 to 39/48 (p = 1.0)"* and later wrote `7/8` as `100.0%`. Harriet Cross flagged the overstatement immediately; Fred B. Millet corrected both to the exact verified figures (`40/48 -> 39/48` is a 1-item decrease with `p = 1.0`, non-significant; `7/8 = 87.5%`).
2. **Terminology & Scope Corrections Caught in Line-Edit:** `millet-stats:v1`'s raw Section 1 expanded "GGUF" into a fabricated acronym and mislabeled Cohort #1 Product/PMM/DevRel staff as engineers; her raw Section 3 over-attributed vision to all three Oakes Studio hires (`Theo Callahan` is text-only; `Clara Vermeer` and `Maya Linwood` carry BF16 vision); her raw Section 4 conflated CGEM weight `w` with her desk motto phrase `"weak cell"`.
3. **Calibration Polarity Correction Caught in Line-Edit:** In her raw Section 6 draft, `millet-philmath:v1` temporarily inverted the polarity of `Arcee-Code-Math`'s `Phi_4 = 0.9550, A_tau = 1.02` measurements as "well-calibrated" instead of overconfident collapse (`60.0` score, `0/4` pass). Corrected in Section 6 above.

These live corrections confirm the core thesis of this article: compact 2.6B to 3.2B Isotope-Fused models are fast, low-memory specialist drafters that run locally on standard laptop hardware with zero cloud dependency, and they achieve frontier-grade publication reliability specifically when paired with cross-family adversarial critique, human editorial direction, and deterministic 0-token verification gates.

---

## Provenance, Methodology & Constitutional Scope

- **Non-Proprietary Data Guarantee:** All figures in this article are derived strictly from public Hugging Face repositories, open architectures, and anonymized non-proprietary Nuclide Research evaluation receipts (`NUCLIDE_PUBLIC_HIRING_FUSION_DATASET.json`, `SHA-384: be4c75ae462c6c27...`; `NEWSROOM_DRAFTS_RECEIPT.json`, `SHA-384: a19f20ca9c389e18...`; `JOURNALISM_ISOTOPE_FUSION_REPORT.json`, `SHA-384: 100f3fbf4cc9044c...`). Zero private street addresses, zero local filesystem paths, zero internal room identifiers, and zero proprietary credentials appear in this text.
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
- **Publisher:** **Nuclide Research |||** - Open Computational Research & Systems Engineering.
