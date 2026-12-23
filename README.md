# Enveda CASMI 2026 — Molecule ID From Mass Spectra

[![Rank](https://img.shields.io/badge/Private%20LB-482%20%2F%207%2C275%20(Top%207%25)-blue)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![Public LB](https://img.shields.io/badge/Peak%20Public%20LB-0.541%20MRR%4025-brightgreen)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Multi-paradigm MS/MS structure elucidation pipeline combining **forward-physics fragmentation models** (ICEBERG, GLACIER, V10-FwdFrag, GenFwdDAG-V12, NeuralRRKM-V1, TimsNP-EdgeAttnDAG-V14), **graph/spectral embedding models** (DreaMS v1/v2 2D-GINE, Neon17 8-arch), **domain-adapted Enveda timsTOF fine-tuning**, and **strict Rank-1 consensus gating**.

- **Final Private LB:** **Rank 482 / 7,275 (Top 7%)**
- **Peak Public LB:** **0.541 MRR@25** (`V24-B`)
- **Full Solution Writeup:** [KAGGLE_WRITEUP.md](KAGGLE_WRITEUP.md)

---

## Architecture Overview

```mermaid
flowchart LR
    A["MS/MS Spectra<br/>(timsTOF / POS & NEG)"] --> B["Stage 1: Candidate Pool<br/>(V66AG Base + PubChemLite +<br/>NP Knowledge + GNPS/MassBank)"]
    B --> C1["Forward-Physics Scorers<br/>4H-ICEBERG · GLACIER · V10-timsNP 4-Seed<br/>V9 · V7-CP · V11"]
    B --> C2["Embedding & Graph Scorers<br/>DreaMS v1/v2 (2D-GINE BalNP)<br/>Neon17 (8-Arch)"]
    B --> C3["Shared-DAG Stack (V38)<br/>GenFwdDAG-V12 4-Seed<br/>NeuralRRKM 2-Seed · V14-56ch NEG"]
    C1 & C2 --> D["Stage 2: Rank-1 Consensus Engine<br/>Arm 'a': 5-Voter NEG/ICE-Blind<br/>Arm 'b': 8-Voter (vf≥0.80, rk≤5)<br/>lib_max ≥ 0.825 Shield"]
    D --> E["Stage 3: KEEP1 Ranks 2–25 Polish<br/>(L[0] Locked, Zero R1 Risk)"]
    C3 -.-> E
    E --> F["Top-25 Ranked<br/>InChIKey14 Submission"]
```

---

## Key Results Summary

### Zero-Leak Standalone Model Strength (`timsNP-246`, strictly unseen Enveda/NP molecules)

| Model | Mode / Notes | `timsNP` (n=246) | `timsPOS` (n=230) | `timsNEG` (n=16) | `NEG_ALL` (n=76) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `DreaMS v2 BalNP` | Self-trained 2D-GINE (zero-leak CV) | 0.3132 | 0.3135 | 0.3075 | 0.2082 |
| `Neon17 8-Arch` | 8 orthogonal neural scorers | 0.3216 | 0.3216 | 0.3210 | 0.2290 |
| `V14-56ch CV` | NEG-mode specialist (56-ch adducts) | 0.3834 | 0.3772 | 0.4716 | **0.2560** |
| `NeuralRRKM-V1` (vanilla) | Neural unimolecular kinetics | 0.4554 | 0.4609 | 0.3763 | 0.2210 |
| `NeuralRRKM-V1` (timsNP FT) | 1-ep Enveda/BalNP FT (45/55 blend) | 0.4753 | 0.4819 | 0.3811 | 0.1904 |
| `4H-ICEBERG` | POS 4-head timsTOF-adapted | 0.4767 | 0.5098 | — | 0.1299 |
| `V10-FwdFrag` (2-way) | Vanilla + timsNP FT (`0.541` upgrade) | 0.4814 | 0.4810 | 0.4861 | 0.2547 |
| `GenFwdDAG V12` (vanilla 2-seed) | 40-ch bidirectional combinatorial DAG | 0.4830 | 0.4851 | 0.4532 | 0.2057 |
| `GenFwdDAG V12a-timsNP` (FT) | 2-ep timsTOF/BalNP FT (solo) | 0.4926 | 0.4966 | 0.4358 | 0.2337 |
| `GenFwdDAG V12` (3-way `a+b+aFT`) | Balanced 30/30/40 blend | 0.5021 | — | 0.4883 | 0.2509 |
| **`V12_POL4S + RRKM_2S (70/30)`** | **Polarity-aware shared-DAG ensemble** | **0.5122** | **0.5161** | 0.4569 | 0.2011 |

### Selected Public Leaderboard Progression

| Version | Key Change | Public LB (MRR@25) |
| :--- | :--- | :---: |
| `V19-B` | `4H-timsTOF-ICEBERG` + guarded Arm `a`/`b` | 0.531 |
| `V20-A` / `V21-B` | Cross-FM + Same-FM soft-80% Arm `b` + DreaMS v1/v2 | 0.537 |
| **`V24-B` (Selected #1)** | **`V20-A` Union + 4-Seed `V10-timsNP` + `Neon17` KEEP1** | **0.541** |
| `V33` | `V24-B` + Weak-only COCONUT 477k 3-stage rescue | 0.537 |
| `V34` | `V24-B` + `All-16 KEEP1` Ranks 2–25 (`alpha_jn=0.55`) | 0.537 |
| `V35` (Selected #2) | `V24-B` + Weak-group Arm `bw` (`tau_wk=1.35`, `cap=12`) | 0.538 |
| `V36` | `V24-B` + Soft-recall 8-voter Arm `b` (`tau=0.75/0.90`) | 0.538 |
| `V37` | `V24-B` + `Neon17` 9th voter in Arm `b` (8/9) | 0.536 |
| `V38` | `V24-B` R1 + 7-model shared-DAG forward stack (`KEEP1`) | 0.534 |

> **Private LB Context:** Across the entire leaderboard, Private LB scores dropped ~0.08–0.12 MRR relative to Public LB (`#1`: `0.591` → `0.509`; `#10`: `0.563` → `0.449`; `#20`: `0.557` → `0.435`), reflecting substantial domain shift between the ~400-molecule Public split and the larger Private split.

---

## Published Kaggle Datasets (CC0-1.0)

Our self-trained checkpoints and offline validation tools are published separately on Kaggle (kept out of git to stay lightweight):

- `rohanalexbimal/casmi26-v10-tims-v1` — `V10-FwdFrag` timsTOF/NP fine-tuned weights (`cv_zeroleak` + `full_refit`)
- `rohanalexbimal/casmi26-v12-timsnp-v1` — `GenFwdDAG-V12` 4-seed & `NeuralRRKM-V1` 2-seed timsTOF/NP fine-tuned weights (`cv_zeroleak` + `full_refit`)
- `rohanalexbimal/casmi26-timstof-iceberg-inten-v1` — `4H-timsTOF-ICEBERG` intensity heads
- `rohanalexbimal/casmi26-dreams-v2` — `DreaMS v2` 2D-GINE Balanced NP weights
- `rohanalexbimal/casmi26-dreams-dualhead-v1` — `DreaMS v1` dual-head 2-fold weights
- `rohanalexbimal/casmi26-offline-val396-cache-v1` — Zero-leak `val396` evaluation scripts & cache

---

## Recommended Repository Structure

```text
enveda-casmi-2026-kaggle/
├── README.md
├── KAGGLE_WRITEUP.md
├── .gitignore
├── notebooks/                          # All 93 Kaggle submission & Colab notebooks
│   ├── 67_casmi26_v24b_v20a_union_v10_4seed_neon17.ipynb   # Best Public LB (0.541)
│   ├── 79_casmi26_v35_v24b_weak_armbw_8voter.ipynb         # Selected #2 (0.538)
│   └── 82_casmi26_v38_v24b_v12_timsnp_rrkm_v14n_keep1.ipynb
├── COLAB_COMPLETED_NOTEBOOK/           # Executed Colab notebooks w/ saved outputs
├── src/
│   ├── training/                       # Colab GPU training scripts
│   │   ├── colab_09_timstof_iceberg_inten.py
│   │   ├── colab_10_dreams_v2.py
│   │   ├── colab_11_dreams_v2_balanced_np_ft.py
│   │   ├── colab_12_v10_fwdfrag_timstof_ft.py
│   │   ├── colab_24_v10_isomerrank_timstof_ft.py
│   │   ├── colab_25_v10_balnp_gentle_ft.py
│   │   ├── colab_27_v12_timsnp_ft.py
│   │   └── colab_29_rrkm_timsnp_ft.py
│   ├── eval/                           # Zero-leak offline CV & ablation scripts
│   │   ├── colab_21_large1200_coconut_v33_eval.py
│   │   ├── colab_22_apples_to_apples_1013_eval.py
│   │   ├── colab_23_v24b_final5_ablation.py
│   │   ├── colab_26_new_paradigms_bench.py
│   │   ├── colab_28_v24b_v12_super_and_pairwise_lab.py
│   │   └── colab_30_v38_final_design_ablation.py
│   ├── builders/                       # Notebook builders & verification utilities
│   │   └── build_v38_notebook.py
│   └── utils/                          # Shared inference & export helpers
│       ├── eval_and_export_timstof_iceberg.py
│       ├── ice_runner_multi.py
│       ├── v7_crossphys_kit.py
│       └── v11_isomer_crossphys_kit.py
└── docs/
    ├── notes/                          # Research reports, audits & knowledge base
    └── logs/                           # Raw benchmark & training logs (*.txt)
```

---

## Reproducing the Solution

1. **Kaggle Inference:** Upload any notebook in `notebooks/` to Kaggle with GPU (`Tesla T4`), internet disabled, and attach the competition data plus the CC0 datasets listed in `KAGGLE_WRITEUP.md` (exact `dataset_sources` match the notebook metadata).
2. **Colab Fine-Tuning (`V12-timsNP` & `NeuralRRKM-timsNP`):**
   - `colab_27_v12_timsnp_ft.py` fine-tunes `GenFwdDAG-V12` (`v12_ep18_best.pt`, `v12b_ep14_best.pt`) with 4-bucket stratified sampling (`25% ENV_POS`, `35% NP_POS`, `10% ENV_NEG`, `30% NP_NEG`), metric-aligned `coalesced_spectral_loss_v12 + 0.25*(1 - c75_full)`, L2-SP (`2e-4`), and EMA (`0.995`).
   - `colab_29_rrkm_timsnp_ft.py` reuses the cached combinatorial DAGs to fine-tune `NeuralRRKMV1` (`1 epoch` optimal stop).

---

## Credits & Acknowledgements

This solution builds heavily on the open CC0/public work shared by the CASMI 2026 Kaggle community — full attributions are listed in [KAGGLE_WRITEUP.md](KAGGLE_WRITEUP.md).
