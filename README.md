# Nuclide Research ||| Open Training Data & Telemetry Archive

**Digital Research + Nuclide Research = Open Research.**

This repository mirrors all unredacted open training corpora, LoRA training shards, self-play corpora, verified crystal and evolution ledgers, live GEM session telemetry (`46,882+` SHA-384 chained events), raw NVIDIA `garak` red-team traces, Operational Metacognition Research Entries `006-053` delta datasets, and Digital Research GEM + CERN + Universe Map open catalogs (`856` files, `108.91 MB`, zero redactions).

Every dataset in this mirror is synchronized with our public Hugging Face Hub (`24` public datasets, `0` private, `4` GGUF models, `1` live Space) and indexed on [https://www.nuclide-research.com/](https://www.nuclide-research.com/).

## Repository Structure

| Directory | Files | Size (MB) | Contents |
| :--- | ---: | ---: | :--- |
| `01_open_training_corpora/` | `44` | `6.84` | Zoe-1 grounded distillation (`981` rows), ABLATION defensive RE LoRA (`600` rows), GEM Bicameral OS F16 LoRA (`1,260` rows), GEM security models (`149` rows), audits & builder scripts |
| `02_gem_brain_selfplay_crystals_and_evolution/` | `328` | `10.56` | 9-Sister Honeycomb LoRA shards, Cycles `9-24` self-play & wave caches, verified crystal ledgers, Isotope Fusion / Editorial / Oakes Creative evolution & audition rows, `7` F16 LoRA `.npz` adapters, GEM Open Idea Vault |
| `03_gem_live_session_telemetry_and_garak/` | `350` | `51.10` | All `60+` live GEM session `events.jsonl` logs (`46,882` events), `144` raw NVIDIA `garak` `.report.jsonl` and `.hitlog.jsonl` traces, CAC/sync/Merkle ledgers, Unified Spine WAL & Knowledgeset, companion session logs |
| `04_omr_complete_delta_entries_006_to_053/` | `103` | `18.58` | Entry `049` Tricorder Bug Radar (`raw_generations`, `peer_probes`, `mutant_counterfactuals`, telemetry), Entries `052-053` Bio-Helix reports, `T2.5` Blind Lockbox manifest, Entry `013` Bandpass Market telemetry, Open-Weight 6-Family telemetry, Five-Book Arena telemetry, and Entries `006-022` delta evidence |
| `05_gem_cern_and_universe_open_catalogs/` | `28` | `21.35` | Digital Research GEM + CERN merged archive (`19,610` inventory rows, `595` open technical docs, `8` bridges), Universe Map kinematics/landmarks/proofs, Zoe Neurogarden v62 corpus index, AlphaFold target metadata |
| `06_hf_chat_traces/` | `3` | `0.48` | Public session traces mirrored from `Frontal-Lobe/hf-chat-traces` |

## Complete Public Hugging Face Hub Catalog (24 / 24 Public)

| Dataset | Visibility | Files | Link |
| :--- | :--- | ---: | :--- |
| `Frontal-Lobe/hf-chat-traces` | `PUBLIC` | `3` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/hf-chat-traces) |
| `Frontal-Lobe/nuclide-ablation-re-and-partition-benchmarks` | `PUBLIC` | `17` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-ablation-re-and-partition-benchmarks) |
| `Frontal-Lobe/nuclide-cern-hardware-silicon-and-gpu-metacog` | `PUBLIC` | `23` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-cern-hardware-silicon-and-gpu-metacog) |
| `Frontal-Lobe/nuclide-chimera-splicing-and-hybrid-ssm-evals` | `PUBLIC` | `8` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-chimera-splicing-and-hybrid-ssm-evals) |
| `Frontal-Lobe/nuclide-edge-ai-and-scientific-tomography` | `PUBLIC` | `12` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-edge-ai-and-scientific-tomography) |
| `Frontal-Lobe/nuclide-frontier-quartet-and-hard-boundary-tomography` | `PUBLIC` | `15` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-frontier-quartet-and-hard-boundary-tomography) |
| `Frontal-Lobe/nuclide-gem-brain-selfplay-lora-and-crystal-training` | `PUBLIC` | `329` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-gem-brain-selfplay-lora-and-crystal-training) |
| `Frontal-Lobe/nuclide-gem-cern-and-universe-open-catalogs` | `PUBLIC` | `29` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-gem-cern-and-universe-open-catalogs) |
| `Frontal-Lobe/nuclide-gem-live-session-telemetry-and-garak-traces` | `PUBLIC` | `352` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-gem-live-session-telemetry-and-garak-traces) |
| `Frontal-Lobe/nuclide-gem-os-core47-and-dri-archive-catalog` | `PUBLIC` | `33` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-gem-os-core47-and-dri-archive-catalog) |
| `Frontal-Lobe/nuclide-metacognition-benchmarks-and-steering` | `PUBLIC` | `40` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-metacognition-benchmarks-and-steering) |
| `Frontal-Lobe/nuclide-mid-thought-preemption-and-lora-evals` | `PUBLIC` | `9` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-mid-thought-preemption-and-lora-evals) |
| `Frontal-Lobe/nuclide-next-token-predictability-and-biobert-benchmarks` | `PUBLIC` | `22` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-next-token-predictability-and-biobert-benchmarks) |
| `Frontal-Lobe/nuclide-omr-complete-delta-entries-006-to-053` | `PUBLIC` | `104` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-omr-complete-delta-entries-006-to-053) |
| `Frontal-Lobe/nuclide-open-training-corpora-zoe-ablation-bicameral-security` | `PUBLIC` | `45` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-open-training-corpora-zoe-ablation-bicameral-security) |
| `Frontal-Lobe/nuclide-open-weight-hiring-and-isotope-fusion-dataset` | `PUBLIC` | `8` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-open-weight-hiring-and-isotope-fusion-dataset) |
| `Frontal-Lobe/nuclide-open-weight-safety-and-garak-evals` | `PUBLIC` | `10` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-open-weight-safety-and-garak-evals) |
| `Frontal-Lobe/nuclide-overrefusal-cure-188` | `PUBLIC` | `6` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-overrefusal-cure-188) |
| `Frontal-Lobe/nuclide-ptq-quantization-safety-cliff` | `PUBLIC` | `8` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-ptq-quantization-safety-cliff) |
| `Frontal-Lobe/nuclide-research-papers-and-sympy-proofs` | `PUBLIC` | `97` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-research-papers-and-sympy-proofs) |
| `Frontal-Lobe/nuclide-research-staff` | `PUBLIC` | `22` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-research-staff) |
| `Frontal-Lobe/nuclide-sycophancy-bug-radar-vlm-and-weight-forensics` | `PUBLIC` | `72` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-sycophancy-bug-radar-vlm-and-weight-forensics) |
| `Frontal-Lobe/nuclide-zoe-autonomy-event-causal-and-kloster-theory` | `PUBLIC` | `53` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/nuclide-zoe-autonomy-event-causal-and-kloster-theory) |
| `Frontal-Lobe/operational-metacognition-evals` | `PUBLIC` | `42` | [Hugging Face](https://huggingface.co/datasets/Frontal-Lobe/operational-metacognition-evals) |

## Verification

Verify the cryptographic integrity of every file in this repository offline:

```bash
sha384sum -c SHA384SUMS.txt
```

## Constitutional & Open-Research Notice

All datasets, weights, telemetry traces, and catalogs are released for open computational research only (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`).
