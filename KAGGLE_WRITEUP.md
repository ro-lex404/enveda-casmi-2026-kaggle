# Enveda CASMI 2026 — Rank 482 / 7,275 (Top 7%): Multi-Paradigm Forward-Physics Ensembling, Domain-Adapted timsTOF Fine-Tuning & Shakeup Postmortem

**Competition:** Enveda CASMI 2026 — Molecule ID From Mass Spectra  
**Metric:** MRR@25 on tautomer-canonical, stereo-stripped `InChIKey14` (`RDKit 2026.03.3`)  
**Final Private LB:** **Rank 482 / 7,275 (Top 7%)**  
**Peak Public LB:** **0.541 MRR@25** (`V24-B`)  
**Final Selected Submissions:** `V24-B` (Public `0.541`, safety anchor) & `V35` (Public `0.538`, weak-group consensus hedge)

---

## 1. TL;DR

We built a three-stage MS/MS structure elucidation and reranking pipeline combining **20+ models across distinct paradigms** — forward-physics fragmentation simulators, combinatorial fragmentation DAGs, neural unimolecular RRKM kinetics, 2D-GINE molecular embeddings, and spectral library matching — wrapped in a strict **Rank-1 consensus engine** with a `lib_max ≥ 0.825` shield.

Our two biggest verified Public LB gains came from **domain-adapting orthogonal neural architectures to Enveda timsTOF / natural-product spectra**:
1. **`4H-timsTOF-ICEBERG` (POS):** `0.531 → 0.537`
2. **`V10-FwdFrag` timsNP 4-Seed:** `0.537 → 0.541`

Late in the competition, we also fine-tuned **two newer CC0 combinatorial DAG architectures** (`GenFwdDAG-V12` + `NeuralRRKM-V1`) on our Enveda timsTOF / Balanced NP corpus, pushing our **standalone zero-leak `timsNP-246` CV MRR@25 from `0.4830` to `0.5122`** (`+0.0308` over `V10-timsNP` and `+0.0355` over `4H-ICEBERG`).

Finally, the Private LB experienced a **massive domain-shift shakeup** (`#1` dropped from `0.591` → `0.509`; `#10` `0.563` → `0.449`; `#20` `0.557` → `0.435`). We include an honest postmortem on what generalized, what didn't, and why our CV was well-calibrated for *standalone model strength* but noisy for *threshold/meta-weight tuning*.

---

## 2. Problem & Pipeline Architecture

Each query molecule provides one or more MS/MS spectra (varying adducts, collision energies, and positive/negative polarity). Models must output up to 25 ranked SMILES evaluated by MRR@25 on tautomer-canonical stereo-stripped `InChIKey14`.

### Stage 1: Candidate Pool (`V66AG` Base)
We preserved the strong public `V66AG` retrieval pool (exact commit hash `dc1e29eca0bdd85639eef36cc61a42732592d96a7aa9cb27a148931656a65068` verified across runs), integrating `PubChemLite`, `casmi26-natural-product-knowledge-table`, `GNPS`, and harmonized `MassBank` reference spectra.

### Stage 2: Multi-Paradigm Scoring & Rank-1 Consensus Engine (`V24-B`)
Instead of unconditional score blending (which regularly damaged strong library hits), we used **per-spectrum z-score voting** with strict library protection (`lib_max ≥ 0.825` shielded):

- **Arm `a` (ICEBERG/GLACIER-blind & NEG-only molecules):** 5-voter unanimous same-formula Rank-1 override (`V10` `0.34`, `V9` `0.15`, `V7-CP` `0.13`, `V11` `0.10`, `DreaMS v1+v2` `0.28`, `cap = 15`).
- **Arm `b` (ICEBERG/GLACIER-covered molecules):** 8-voter consensus (`4H-ICE` `0.24`, `GLACIER` `0.20`, `V10-4Seed` `0.17`, `V9` `0.08`, `V7-CP` `0.08`, `V11` `0.07`, `DreaMS v1` `0.07`, `DreaMS v2` `0.09`), requiring **`≥ 80%` agreement (`7/8`)**, challenger rank **`≤ 5`**, same-formula margin `τ = 0.85`, cross-formula margin `τ = 1.00`, `cap = 25`.
- **Arm `bw` (`V35` hedge submission):** Same 8-voter consensus unlocked for weak-group molecules at a stricter margin (`τ_wk = 1.35`, `cap = 12`).

### Stage 3: `KEEP1=True` Ranks 2–25 Polish
To improve recall/MRR when Rank-1 misses without risking a high-penalty Rank-1 overwrite (`L[0]` locked):
- **`V24-B` (`0.541`):** `Neon17` 8-architecture ensemble fused with `JN4` (`alpha_jn = 0.45`, `rrf_alpha = 0.25`, `w_log = 0.31`, `lib_shield_tau = 0.825`).
- **`V38` (`0.534`):** Extended with **7 shared-DAG forward-physics models** sharing **one single combinatorial DAG cache** per molecule on T4 GPU:
  - `GenFwdDAG-V12` 4-Seed (`v12_ep18_best`, `v12b_ep14_best`, `v12a_tims_full_refit`, `v12b_tims_full_refit`, polarity-aware weights)
  - `NeuralRRKM-V1` 2-Seed (`rrkm_v1_ep20_best`, `rrkm_tims_full_refit`, POS/dual-polarity gated)
  - `TimsNP-EdgeAttnDAG-V14` 56-ch (`final_v14_timsnp_dag.pt`, NEG-only gated)

---

## 3. Validation Strategy (Zero-Leak Discipline)

We evaluated every new model and ablation on **`val396`** — specifically tracking **`timsNP` (n=246: 230 POS, 16 NEG)** strictly zero-leak (identity/scaffold-disjoint from our training splits), alongside `Fold0` (n=150) and `NEG_ALL` (n=76).

**Critical CV Safeguard:** Because `GLACIER` had in-sample leakage on `Fold0` (`0.7944` MRR vs `0.16` for other zero-leak scorers), we **never** used `Fold0` or pooled `ALL396` to select learned meta-weights — every model selection decision was gated on strictly zero-leak **`timsNP-246`**.

We also ran a larger `n = 1,250` unseen `InChIKey14` calibration (`colab_21`) and `n = 1,013` apples-to-apples check (`colab_22`) to measure pool-coverage and overwrite risk before launching external-data ablations.

---

## 4. What Worked (Verified Results)

### 4.1 Domain-Adapted Enveda timsTOF / Balanced NP Fine-Tuning
Standard public checkpoints under-represented Enveda timsTOF collision profiles and negative-mode natural products. Fine-tuning with:
- **4-bucket stratified sampling:** `25% ENV_POS + 35% NP_POS (60% POS)` and `10% ENV_NEG + 30% NP_NEG (40% NEG)`
- **Metric-aligned loss:** `coalesced_spectral_loss + 0.25 * (1 - c75_full)` (directly matching full-spectrum normalized cosine inference)
- **Regularization:** L2-SP anchor (`2e-4`) to pretrained weights, cosine LR (`2e-5`–`2.5e-5`), EMA (`0.995`), and early half-epoch checkpointing

yielded our strongest standalone models:

| Architecture | Vanilla `timsNP` | After timsNP FT | Key Slice Highlight |
| :--- | :---: | :---: | :--- |
| `V10-FwdFrag` | 0.4675 | **0.4814** (`+0.0139`) | Drove live Public LB **`0.537 → 0.541`** |
| `GenFwdDAG-V12a` (ep18) | 0.4780 | **0.4926** (`+0.0146`) | `timsPOS = 0.4966`; 3-way `a+b+aFT` = **`0.5021`** |
| `GenFwdDAG-V12b` (ep14) | 0.4611 | **0.4708** (`+0.0097`) | **NEG surge:** `timsNEG` `0.4351 → 0.4967` (`+0.0616`); 3-way `NEG = 0.5033` |
| `NeuralRRKM-V1` (kinetics) | 0.4554 | **0.4685** / **0.4753** blend | `timsPOS = 0.4819` (optimal stop at Epoch 1, 750 steps) |
| **`V12_POL4S + RRKM_2S (70/30)`** | — | **`0.5122`** | **`+0.0143` pure synergy; `timsPOS = 0.5161`** |

### 4.2 Polarity-Aware Model Gating
Zero-leak ablations revealed strong polarity specialization:
- **`TimsNP-EdgeAttnDAG-V14` (56-ch):** Weak on POS (`0.3879`) but **#1 zero-leak model on `NEG_ALL(76)` (`0.2560`)** thanks to `[M+FA-H]-`, `[M+Ac-H]-`, and `[M+Cl]-` adduct channels → gated **NEG-only**.
- **`NeuralRRKM-V1`:** Strong on POS (`0.4819` blended) but weak on NEG (`0.3811`) → gated **POS/dual-polarity**.

### 4.3 Shared Combinatorial DAG Inference on T4
Because `GenFwdDAG-V12`, `NeuralRRKM-V1`, and `TimsNP-EdgeAttnDAG-V14` share the exact same combinatorial DAG representation (`comb_frag_gnn_kit.prepare_comb_dag_mol`), we built the DAG cache **once per molecule** on Kaggle T4, scoring all 7 checkpoints in **~49 seconds per 12 molecules** (well within the 9-hour competition runtime limit, with an `8.45h` hard time guard).

---

## 5. What Didn't Work (Honest Negative Results)

Sharing rejected ideas saves others time:

1. **COCONUT 477k External Candidate Injection (`V18-D`, `V33 = 0.537` vs `0.541`):**
   - On truly pool-absent natural products (`val_timsNP`), our 3-stage COCONUT rescue (`Head1 → DM1+DM2 Top-15 → 4-Seed V10-timsNP`) achieved **`0.6610–0.7018` blind MRR**.
   - However, on the real pipeline, `V66AG` already covered most known COCONUT NPs, so injecting COCONUT into weak in-pool lists caused a net **overwrite tax** (`36.2%` of correct `L[1]` leads overwritten in `colab_21`, `-0.004` on live Public LB).
2. **Learned Meta-Reranking on Small OOFs (`Pairwise LogReg` / `Antisym MLP`):**
   - Initial 5-fold CV across all 396 mols looked great (`+0.0099 ALL396, P=0.99`), but that was an artifact of `GLACIER`'s `Fold0` leakage. When re-evaluated strictly on `timsNP-246`, Pairwise LogReg **dropped `-0.00669` (`P=0.05`)** and Antisymmetric MLP dropped `-0.00462`.
3. **Hard-Isomer Random-Decoy Loss (`V10-IsomerRank`):**
   - Random same-formula decoys had a `93–95%` baseline win rate, failing to provide hard gradients; `timsNP` dropped `0.4817 → 0.4759` (`-0.0058`).
4. **Over-Aggressively Relaxing Consensus Thresholds (`V23-B`, `V36`, `V37`):**
   - Widening Arm `b` to `rk ≤ 12` crashed Public LB to `0.530`. Even smaller threshold/voter tweaks (`V36 = 0.538`, `V37 = 0.536`) all regressed slightly vs `V24-B = 0.541`.
5. **IDF Diagnostic-Peak Exclusivity (`E_excl`):**
   - Added orthogonal signal (`Corr(ICE) = 0.570`), but standalone MRR was too weak (`0.3219` on `V14`, `0.3810` on `V12`) and linearly blending it dropped `timsNP` by `-0.01455` (`P=0.011`).
6. **`V12+RRKM+V14` Rank 2–25 Polish on Public LB (`V38 = 0.534`):**
   - Despite `+0.00773 timsNP (P=0.98, 25W/10L, R1: 0/0)` offline, `V38` dropped `-0.007` on Public LB (`0.541 → 0.534`), reinforcing that aggressive `w_new=0.45` rank-2–25 rescoring with a flatter prior (`1/(idx+5)`) can over-displace calibrated `V66AG`/`Neon17` top-5 hits on real test spectra.

---

## 6. Post-Competition Shakeup Analysis

The Private LB revealed a severe distribution shift relative to the Public split:
- **Leaderboard shift:** `#1` dropped from `0.591` (Public) to `0.509` (Private); `#2 = 0.486`, `#3 = 0.473`, `#10 = 0.449`, `#20 = 0.435`.
- **Our finish:** **Rank 482 / 7,275 (Top 7%)** — solidly ahead of >93% of teams.
- **Key lesson on CV calibration:**
  - `val396` / `timsNP-246` had **higher Top-25 candidate coverage (~95%)** than the real test set, inflating absolute MRR (`0.84` vs `0.54` Public / `~0.4x` Private).
  - With only 246 zero-leak molecules (and only **16** `timsNEG`), **rule/threshold tuning was dominated by noise**, whereas **standalone architecture upgrades** transferred far more reliably.
  - Most importantly, when Private LB shifts heavily toward unseen/OOD scaffolds, **candidate retrieval coverage and true OOD generalization** dominate post-hoc ensemble margin tuning.

---

## 7. Credits & Open Datasets

This work was made possible by the generous open CC0/public contributions of the CASMI 2026 Kaggle community:

| Component | Kaggle Dataset / Kernel |
| :--- | :--- |
| Base pipeline & candidate pools | `popwenman/casmi26-scorer-train-v80`, `dmitriigluzdov/*`, `taeyangg4/*`, `samartalwar/*`, `sanpier/*`, `ishankarnick/*`, `bgunshui/*` |
| `ICEBERG` & `GLACIER` | `ahmedberatozer/casmi26-iceberg`, `ahmedberatozer/casmi26-glacier` |
| `V7` / `V9` / `V10` / `V11` forward scorers | `jnliang/casmi26-scorer-v7-crossphys`, `v7-xinst`, `v9-fwdfrag`, `v10-fwdfrag`, `v11-isomercross` |
| `Neon17` 8-architecture neural suite | `cosmorin/casmi26-neon-3neural-scorers` |
| `GenFwdDAG-V12` & `NeuralRRKM-V1` | `raykkretzschmar/casmi26-gen-v12-rrkm` (CC0-1.0) |
| `TimsNP-EdgeAttnDAG-V14` (56-ch) | `zjzdgrzh/casmi26-physbreak-isomer-v1` (CC0-1.0) |
| RDKit evaluation wheel | `metric/rdkit-2026-3-3-wheel` |
| **Our timsTOF/NP fine-tuned weights** | `rohanalexbimal/casmi26-v10-tims-v1`, `casmi26-v12-timsnp-v1`, `casmi26-timstof-iceberg-inten-v1`, `casmi26-dreams-v2`, `casmi26-dreams-dualhead-v1`, `casmi26-offline-val396-cache-v1` |
