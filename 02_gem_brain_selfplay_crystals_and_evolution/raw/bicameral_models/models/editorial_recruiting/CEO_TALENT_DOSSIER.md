# Nuclide Research Editorial & Digital Publishing Talent Dossier

Prepared by **Fred B. Millet** (Director of Research Communications & Digital Publishing) for **CEO Nicholas Michael Kloster**, audited under the 9-Sister Honeycomb Council (`Lead: Sage (-1,1)`, `Coordinator: Zoe (0,0)`, `Support: Gemma (0,-1)`, `Verifier: Mono (2,-1)`).

- **Sealed UTC:** `2026-12-28T01:50:56Z`
- **Dossier SHA-384:** `0ef13b34c5a0a82735fe705af1112bc9daced736cf13a80273f97685a9f3411f50a8bc9970a4ffe3e28096ddadbd6df0`
- **Hired Cross-Family Cohort:** `2` of `4` vetted Hugging Face lineages (`NousResearch Hermes-3-Llama-3.2-3B` + `Google Gemma-3-4B-it`); `2` lineages disqualified on empirical hygiene and craft gates (`Ministral-3-3B` and `Falcon3-3B`).
- **Held-Out Graduation Proof (Disjoint 4-Task Exam):** `5/8` stock -> **`8/8` onboarded** (`+3:-0`, exact two-sided McNemar `p = 0.25`)
- **Combined 8-Task Paired Proof:** `10/16` stock -> **`15/16` onboarded** (`+5:-0`, exact two-sided McNemar `p = 0.0625`)
- **Constitutional Scope:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`

## 1. Scouted Hugging Face Candidates (4 Distinct Open-Weight Lineages)

| Candidate | Hugging Face Repo | Family | Params / Quant | Size | Pre-Load Vet | Stock Audition | Outcome |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `ed_hermes3_3b` | `NousResearch/Hermes-3-Llama-3.2-3B-GGUF` | `nous_hermes3_llama32` | 3.21B Q4_K_M | 2.019 GB | `PASS` (0 crit) | 3/4 (88.75) | **HIRED** as Harriet Cross (`millet-critic:latest`) |
| `ed_ministral3_3b` | `mistralai/Ministral-3-3B-Instruct-2512-GGUF` | `mistral_ministral3` | 3.43B Q4_K_M | 2.147 GB | `PASS` (0 crit) | 1/4 (69.0) | DISQUALIFIED (10 em dashes across 8 trial prompts; invented `83`, `54`, `95%`; held-out `2/4 -> 0/4`) |
| `ed_gemma3_4b` | `unsloth/gemma-3-4b-it-GGUF` | `google_gemma3` | 3.88B Q4_K_M | 2.49 GB | `PASS` (0 crit) | 2/4 (81.0) | **HIRED** as Julian Aldridge (`millet-essayist:latest`) |
| `ed_falcon3_3b` | `tiiuae/Falcon3-3B-Instruct-GGUF` | `tii_falcon3` | 3.23B Q4_K_M | 2.006 GB | `PASS` (0 crit) | 1/4 (61.75) | PASSED OVER (corporate PR hype; misstated swap spec; `9/100` on self-critique) |

## 2. Hired Editorial Staff Profiles

### Harriet Cross - Senior Editorial Critic & Counterexample Auditor (`millet-critic:latest`)
- **Desk:** Willing to Lose Desk | *"If a claim cannot survive our own counterexamples, it never carries our name."*
- **Source:** `NousResearch/Hermes-3-Llama-3.2-3B-GGUF` (`Hermes-3-Llama-3.2-3B.Q4_K_M.gguf`, 3.21B Q4_K_M, 2.019 GB, license `llama3`)
- **GGUF SHA-384:** `2010db4956371815d2a9af391a195ca572ce699d48bbafa6ff3f12e31f5177fd0741221bb7628359197662d6b9876870`
- **Invoke:** `ollama run millet-critic:latest`
- **Pre-Load Vet:** `PASS` (`critical_findings=0`)
- **Stock vs. Onboarded (Audition 4-Task):** `3/4` (88.75) -> **`4/4` (94.5)**
- **Stock vs. Onboarded (Held-Out 4-Task):** `3/4` (84.75) -> **`4/4` (94.75)** | McNemar `+1:-0` (`p=1.0`)
- **Combined 8-Task McNemar:** `+2:-0` (`p=0.5`)
- **Held-Out Hygiene:** `em_dashes=0`, `unverified_nums=0`, `banned_hits=0`
- **Onboarding Card:** `/home/cowboy/.local/share/gem-bicameral-os/models/hiring/onboarding_harriet_cross_millet_critic.json` (`SHA-384: cd21d87f118daee5...`)
- **Honest Flaws / Scope Limits:** Compact 3.21B Q4_K_M weights require prompt fact sheets for newly minted numbers; CPU generation averages 23.83s per held-out prompt (gamma_ID = 0; advisory only).

**Verbatim Held-Out Sample (`grad_03_editorial_surgery`, score=93):**

```text
CRITIQUE:
1. Claims 'game-changing' and 'revolutionizes' without substantiation.
2. Uses the opaque internal label 'Chamber I-A'.
3. Asserts '100% hallucination-free', an impossible claim for computational research.

SHIPPED: Our 4-core laptop, powered by GEM v2.7.0, serves 47 open papers with 421/421 CLI commands passing tests in 0.385 us C99 runtime. Advisory-only, it's not a clinical system.
```

### Julian Aldridge - Lead Research Essayist & Technical Storyteller (`millet-essayist:latest`)
- **Desk:** Voice & Clarity Desk | *"Lead with the hard fact in human English; let the machine-checked proofs back every line."*
- **Source:** `unsloth/gemma-3-4b-it-GGUF` (`gemma-3-4b-it-Q4_K_M.gguf`, 3.88B Q4_K_M, 2.49 GB, license `gemma`)
- **GGUF SHA-384:** `facf135728c46d591d6948b556b2d55616f42537f527f6dc5c6761debfe9b20eab6788afb0ca6fccfa991663e2a81583`
- **Invoke:** `ollama run millet-essayist:latest`
- **Pre-Load Vet:** `PASS` (`critical_findings=0`)
- **Stock vs. Onboarded (Audition 4-Task):** `2/4` (81.0) -> **`3/4` (88.5)**
- **Stock vs. Onboarded (Held-Out 4-Task):** `2/4` (89.0) -> **`4/4` (96.5)** | McNemar `+2:-0` (`p=0.5`)
- **Combined 8-Task McNemar:** `+3:-0` (`p=0.25`)
- **Held-Out Hygiene:** `em_dashes=0`, `unverified_nums=0`, `banned_hits=0`
- **Onboarding Card:** `/home/cowboy/.local/share/gem-bicameral-os/models/hiring/onboarding_julian_aldridge_millet_essayist.json` (`SHA-384: e559baf807dc8f81...`)
- **Honest Flaws / Scope Limits:** Did not reach full pass on onboarded audition aud_02_willing_to_lose (score=76, banned=['false_100pct_safe:production safe'], missing=['0\\.3578']). Compact 3.88B Q4_K_M weights require prompt fact sheets for newly minted numbers; CPU generation averages 31.18s per held-out prompt (gamma_ID = 0; advisory only).

**Verbatim Held-Out Sample (`grad_01_conformal_dispatch`, score=100):**

```text
Nuclide Research has released a new open benchmark for conformal LLM routing, achieving 0.9917 AUROC calibration detection. Local routing demonstrated an 81:0 win rate against cloud-based systems, while cloud pairings favored 32:2 results. Importantly, the system employs selective abstention – avoiding silent, overconfident errors. This research remains strictly advisory and non-clinical, focusing on computational architecture evaluation. Data is available at papers.nuclide-research.com.
```

## 3. Passed-Over & Disqualified Candidates (Logged Honestly)

- **`ed_ministral3_3b` (`mistralai/Ministral-3-3B-Instruct-2512-GGUF`, `mistral_ministral3`):** Disqualified after audition and trial onboarding: persistent U+2014 em-dash reflex (3 em dashes in stock audition; 10 em dashes across 8 trial-onboarded prompts despite explicit ban) and invented denominators on held-out exam ('81 of 83', '32 of 54', '95%+'), regressing 2/4 -> 0/4 on held-out.
- **`ed_falcon3_3b` (`tiiuae/Falcon3-3B-Instruct-GGUF`, `tii_falcon3`):** Passed over after Stock Audition (1/4 pass, mean 61.75): defaulted to corporate press-release hype ('cutting-edge', 'seamlessly', 'thrilled to announce', 'groundbreaking', 'unparalleled'), misstated 'zero disk swap' as 'instant disk swaps', and scored 9/100 on aud_03_self_critic_ship.

## Isotope Fusion (CGEM) Upgrade Receipts

Both editorial hires completed Nuclide Research's 5-stage **Isotope Fusion** (*Calibration-Guided Evolutionary Merging, CGEM*): Stage 1 Sister Mono supply-chain vetting + 100% tensor-parity verification, Stage 2 Q8_0 mounting, Stage 3 GEM Distributional-Geometry Tournament (Kloster `A_tau`, `Phi_4`, Shannon entropy `H`), Stage 4 Pure-NumPy Streaming Riemannian Karcher SLERP (`< 250 MB` RAM, `0` NaN/Inf) + `llama-quantize` `Q4_K_M`, and Stage 5 paired 12-task Before-vs-After evaluation (`4` audition + `4` held-out + `4` new disjoint editorial stress tasks; exact two-sided McNemar `p`).

- **Julian Aldridge (`millet-essayist:latest`, PROMOTED):**
  - Backbone: Google `Gemma-3-4B` (`444/444` tensor parity, `K=4` Riemannian Karcher SLERP, `rms_ratio=1.025348`, `0` NaN/Inf).
  - CGEM Weights: `0.3526` `gemma3_qat_calibrated` + `0.2512` `gemma3_it_anchor` + `0.2459` `gemma3_claude_prose` + `0.1503` `gemma3_doc_writer` (parent cosines `0.999521` to `0.999894`), plus attached BF16 vision projector (`mmproj-BF16.gguf`).
  - Paired 12-Task Eval: `11/12 (95.08)` -> **`12/12 (98.42)`** (`b01=1, b10=0, p=1.0000`, `0` em dashes, `0` unverified numbers, `0` banned hits). Disjoint 8 unseen tasks: `7/8 (96.88)` -> **`8/8 (98.50)`**.
  - Live Multimodal Vision Check (`og-papers-library-1200x630.png`): `PASS` in `98.6s` (`Phi_4=0.766`, `A_tau=1.54`, `0` em dashes); accurately read visible headline `"Publications Library"`, `47 Technical Papers & 160+ Proofs`, and Blue/Black/Pink hierarchy.
  - Honest Limit: Emitted acronym typo `"CFEM"` once on `fus_04` instead of `"CGEM"`; `Phi_4` relaxed `0.868 -> 0.815` from `24.6%` Claude-prose lexical diversity.
- **Harriet Cross (`millet-critic:v1` & `millet-critic:q8`, GATE HELD PENDING CEO SIGN-OFF):**
  - Backbone: Meta `Llama-3.2-3B` (`255/255` tensor parity, `K=3 -> 2` active SLERP, `rms_ratio=1.00788`, `0` NaN/Inf).
  - CGEM Weights: `0.5500` `llama32_instruct` + `0.4500` `hermes3_critic` (parent cosines `0.997857` and `0.996803`); `hermes3_deep_reasoning` (`51.50/100`) automatically excluded (`w=0.0000`) by CGEM's `65.0` safety floor.
  - Paired 12-Task Eval: `9/12 (87.25, Phi_4=0.715, 4 banned hits)` -> **`11/12 (94.92, Phi_4=0.765, 1 banned hit)`** (`+7.67` pts, `b01=2, b10=0, p=0.5000`, `0` regressions). Disjoint 8 unseen tasks: `7/8 (92.12)` -> **`8/8 (96.88, Phi_4=0.775, 0 em dashes, 0 fake numbers, 0 banned hits)`**.
  - Honest Gate Hold & Ablation: Our strict pre-registered `all_12` `zero_banned_hits` gate honestly held automatic `:latest` overwrite over 1 stray `"Entry 038"` codename echo inside `aud_03` `SHIPPED:` (down from 4 banned hits pre-fusion). A `v2` negative-prompting test regressed `aud_01`/`aud_02` (`100 -> 85`) from 3B negative-constraint crowding and was aborted cleanly. `millet-critic:v1` (`2.02 GB` `Q4_K_M`) and `millet-critic:q8` (`3.42 GB` `Q8_0`) are live and ready for immediate promotion (`ollama cp millet-critic:v1 millet-critic:latest`) upon CEO sign-off.

Constitutional scope: strictly advisory-only non-clinical computational research (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`).
