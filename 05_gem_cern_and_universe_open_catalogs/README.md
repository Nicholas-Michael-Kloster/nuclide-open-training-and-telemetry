---
license: apache-2.0
language:
- en
task_categories:
- text-retrieval
- tabular-classification
tags:
- digital-research
- gem
- cern
- universe-map
- astrophysics
- open-catalog
- nuclide-research
configs:
- config_name: gem_cern_inventory
  data_files:
  - split: train
    path: data/gem_cern_inventory_19610.jsonl
- config_name: gem_cern_documents
  data_files:
  - split: train
    path: data/gem_cern_documents_595.jsonl
- config_name: gem_cern_bridges
  data_files:
  - split: train
    path: data/gem_cern_bridges_8.jsonl
- config_name: universe_map_artifacts
  data_files:
  - split: train
    path: data/universe_map_artifacts.jsonl
- config_name: zoe_neurogarden_corpus_v62
  data_files:
  - split: train
    path: data/zoe_neurogarden_corpus_v62.jsonl
- config_name: zoe_alphafold_targets
  data_files:
  - split: train
    path: data/zoe_alphafold_targets.jsonl
---

# Digital Research GEM + CERN Merged Open Archive & Universe Map Catalogs (20,234 Rows) · Nuclide Research |||

Complete open-research catalog uniting the **Digital Research GEM + CERN ATLAS/FELIX Merged Archive** (`19,610` inventory rows, `595` open technical documents & HDL/Seasip specs, `8` architectural bridges), the **Multi-Scale 3D Universe Map** (`361,119` NASA/ESA/LIGO/MPC cosmic objects, kinematics, landmarks, exoplanet & Kirkwood audits, and SymPy proofs), and Zoe's Neurogarden v62 corpus index + AlphaFold target metadata.

## Included Configs

| Config | Rows | Description |
| :--- | ---: | :--- |
| `gem_cern_inventory` | `19,610` | Complete SHA-256 inventory of Digital Research GEM and CERN open technical archives |
| `gem_cern_documents` | `595` | Full text of open CERN C1-C4 docs, CERN PDF text, GEM Seasip specifications, CERN HDL, and DRI OEM audits |
| `gem_cern_bridges` | `8` | 8 verified architectural bridges connecting Digital Research GEM and CERN ATLAS/FELIX instrumentation |
| `universe_map_artifacts` | `12` | Universe Map kinematics, landmarks, geometry, exoplanet physics audit, Kirkwood audit, Planck CMB meta, and SymPy math receipt |
| `zoe_neurogarden_corpus_v62` | `1` | Latest Neurogarden v62 corpus index from `Zoe` |
| `zoe_alphafold_targets` | `8` | Preclinical open AlphaFold structural target metadata (`advisory_only=True`) |

All files are verbatim and cryptographically sealed in `SHA384SUMS.txt`.

## Constitutional & Research Scope Notice

`Digital Research + Nuclide Research = Open Research.`

All data in this repository is published verbatim for open, reproducible computational research (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`). Measurements and telemetry are empirical records only (`measurement != evidence != belief update != action`).

- **Website:** [https://www.nuclide-research.com/](https://www.nuclide-research.com/)
- **Hugging Face Hub:** [https://huggingface.co/Frontal-Lobe](https://huggingface.co/Frontal-Lobe)
- **GitHub Mirror:** [https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry](https://github.com/Nicholas-Michael-Kloster/nuclide-open-training-and-telemetry)

