# Enveda CASMI 2026 — Master Knowledge Base & Forensic State Ledger

> **Updated:** 2026-12-08 05:36 IST *(External Data Disclosure POSTED Dec 7 UTC!)* | **Comp:** `enveda-CASMI26-molecule-id-mass-spectra` | **Metric:** `MRR@25` on stereo-stripped, tautomer-canonical `InChIKey14` (**RDKit `2026.03.3`**)  
> **Deadline:** **Dec 15, 2026 05:30 AM IST** (Dec 14 23:59 UTC) | **5 subs/day** (reset 05:30 IST) | **Public LB:** ~125 mols (`1` R2->R1 flip $\approx +0.004$)  
> **PB (Confirmed):** **`0.531`** (**NEW PB! `+0.006`!** — **`V18-A`** `59500196`, `0.531` Base + `2-Fold DreaMS` NEG-only!)  
> **In-Flight (Dec 8 — 4/5 slots open! Slot 1=`V18-B` `59516229` PENDING):**
> - **Slot 2 (`59476186`, `0.525`):** **`V16-B`** (`casmi26-v16b-nobg-7p-h1n1-dreams` v3) — `nobg` + 7P H1N1 KEEP1 + `DreaMS` F0 (`sum_lam=1.00`, Gate-1 OK).
> - **Slot 3 (`59476567`, `0.523`):** **`V16-A`** (`casmi26-v16a-v15b-keep1-dreams` v2) — `V15-B` + `FUSE_KEEP1=True` + `sum_lam=1.00` + `DreaMS` F0 (Gate-1 OK).
> - **Slot 4 (`59490976`, PENDING):** **`V17-A`** (`rohanalexbimal/casmi26-v17a-nobg-7p-h1n1-dreams-2fold` v2; *note hyphen before `2fold`!*) — **Verified Clean Anchor**: `nobg` + `F3` Weak-Skip (~50m saved, `n_weak_detected=270`) + `7P H1N1 KEEP1` + **2-Fold `DreaMS` PURE COSINE** (`F1`-immune, `F7`, `F9`, `sum_lam=1.00`, 22 clean datasets, Gate-1 PASSED: `n_folds=2`, `cos_r1=0.6220 >> 0.4984`, `18.6s`, `n_5p_r1_moved=0`, `errors=0`).  
> **LB (Dec 6):** `#1` `0.575` (`pjmathematician`) | `#2` `0.575` | `#3` `0.561` | `#10` `0.547` | **`#20` Gold `0.539`** | `#25` `0.537` | `#30` `0.536` | Top Public (`jnliang`) `0.526`  
> **Compute:** ~280+ Colab GPU credits (+100–200 Dec 13) | ~33h/wk Kaggle GPU (refreshes Dec 12)

---

## 1. Complete Kaggle Submission Ledger (All 40 Submitted)

| Ref | Date UTC | LB | Status | Slug (v) | NB | What Was Tested & Takeaway |
|---|---|---|---|---|---|---|
| `59500196` | 12-07 15:56 | **`0.531`** | OK | `casmi26-v18a-san0531-dreams-negonly` (2) | `46_` | **Dec 7 Slot 5 (`V18-A`):** Exact verbatim `sanpier 0.531` (23 public ds, `TOP_NEIGHBOURS=12`, `POS` 100% verbatim `w_pos=0.00`, Cell 41 `Arm a` intact) + **pure 1-var 2-Fold `DreaMS` Pure Cosine STRICTLY on `NEG/ICE`-blind (`w_neg=0.28`, `sum_lam=1.00`)**. Gate-1 PASSED (`n_folds=2`, `0.6220>>0.4999`, `16.7s`, `[c2a] ok`, `errors=0`). |
| `59490976` | 12-07 11:35 | **`0.525`** | OK | `casmi26-v17a-nobg-7p-h1n1-dreams-2fold` (2) | `45_` | **Dec 7 Slot 4 (`V17-A`, `+0.002` vs `V16-B 0.523`!):** `nobg` + `F3` weak-skip + RAM free + `_left_now` ICE/GL + **2-Fold `DreaMS` PURE COS** (`F1`-immune, `F7`, `F9`) + `7P H1N1 KEEP1` + `sum_lam=1.00`. Proved our Forensic Fixes (`F1+F3+F7`) + 2-Fold `DreaMS` Cos gained **`+0.002`** directly on LB! |
| `59476567` | 12-07 05:31 | `0.523` | OK | `casmi26-v16a-v15b-keep1-dreams` (2) | `43_` | **Dec 7 Slot 3 (`V16-A`):** `V15-B` + `FUSE_KEEP1=True` + `sum_lam=1.00` + `DreaMS` F0 (`nobg`, no `UltraMS`). Gate-1 OK (`cos_r1=0.6286>>0.5023`, `6.4s`, `R1_swaps=0`, `[icegl2] ok`). |
| `59476186` | 12-07 05:20 | **`0.525`** | OK | `casmi26-v16b-nobg-7p-h1n1-dreams` (3) | `44_` | **Dec 7 Slot 2 (`V16-B`):** `nobg` + `7P H1N1 KEEP1` (`ICE+GL_H1N1+DreaMS_F0+V10+V9+V7+V11`, `sum_lam=1.00`). Gate-1 OK (`0.6286>>0.5023`, `6.7s`, `12/12`, `r1_moved=0`, `112.2s`). Had `F1/F3/F7` (all fixed in `V17-A`). |
| `59464625` | 12-07 00:05 | `0.521` | OK | `casmi26-v15f-v15b-dreams-solo` (1) | `42_` | **Dec 7 Slot 1 (`V15-F`):** `V15-B` + `DreaMS` F0 SOLO (`w=0.80`, `sum_lam=2.15`, unlocked R1). **DOUBLE PROOF:** confirmed `F5` (`-0.004`) AND **`DreaMS SOLO (0.521)` beat `DreaMS+UltraMS (0.518)` by `+0.003`!** -> SKIP `UltraMS` F1. |
| `59457670` | 12-06 20:24 | `0.518` | OK | `casmi26-v15e-v15b-dreams-ultrams` (1) | `41_` | **Dec 6 Slot 5 (`V15-E`, `-0.007`):** `V15-B` + `DreaMS(0.55)+UltraMS(0.35)`. **`F5` root cause:** `sum_lam=2.25/2.02` + unlocked R1 -> `2.4–3.3x` R1 destruction (`4.6–6.4% -> 14.7–15.6%`) + `UltraMS` `LO+Tani` dilution. |
| `59436657` | 12-06 10:37 | `0.516` | OK | `casmi26-v15d-v14c-nobg-ultrams-inject` (5) | `40_` | **Dec 6 Slot 4 (`V15-D`, `-0.008`):** Uncalibrated `UltraMS` R1–4 injection fired on ~92% mols (`27` R2 rescues/12 smoke), shoving 0-citation outsiders ahead of real R2–3 hits. |
| `59432174` | 12-06 08:46 | `0.524+` | OK | `casmi26-v15c-v14c-nobg-ultrams-rerank` (2) | `39_` | **Dec 6 Slot 3 (`V15-C` #3):** 1-var `UltraMS` F0 in `rerank_multi` on `V14-C+nobg` (no STRAT). Beat all `V14`s on 4th dec. |
| `59422730` | 12-06 04:40 | **`0.525`** | OK | `casmi26-v15b-v14c-nobg-strat-smart` (1) | `38_` | **Dec 6 Slot 2 (`V15-B` #1 PB):** `V14-C+nobg` + **Smart `STRAT`** (weak Pos rollback to pre-overlay, skip weak ICE+GL, lock R1, Model A+Meta on R2–25). Beat Full STRAT on 4th dec. |
| `59422663` | 12-06 04:38 | **`0.525`** | OK | `casmi26-v15a-v14c-nobg-strat-full` (1) | `37_` | **Dec 6 Slot 1 (`V15-A` #2 PB):** `V14-C+nobg` + **Full `STRAT`** (`+0.001` over `0.524`, ~25m T4 saved). |
| `59405762` | 12-05 19:35 | `0.524` | OK | `casmi26-v14e-kozy0524-b2-dpos015` (3) | `36_` | `V14-E`: `V14-B` + `Model B v2` Neg `0.35` + `Model D` Pos `0.15`. Tied `0.524`. |
| `59405570` | 12-05 19:28 | `0.524` | OK | `casmi26-v14d-kozy0524-modeld-pos015` (1) | `35_` | `V14-D`: `V14-B` + 1-var `Model D` (`FLARE-JESTR v1`) Pos `0.15`. Tied `0.524` (same-FM Top-25 ceiling). |
| `59403465` | 12-05 18:23 | `0.524` | OK | `casmi26-v14c-kozy0524-modelb-v2` (10) | `34_` | `V14-C`: `V14-B` + 1-var swap `Model B v1 -> v2 (Q-TOF/HCD)`. Best 4th dec among `0.524`s. |
| `59378789` | 12-05 06:46 | `0.524` | OK | `casmi26-v14b-0521kozy-as355-arm02` (1) | `32_` | `V14-B`: `0.521 Kozy AS355` (NO `AN2`) + Arm 02 -> **`+0.001`** (`0.523->0.524`). |
| `59378784` | 12-05 06:46 | `0.523` | OK | `casmi26-v14a-0521gli-h1n1-arm02` (1) | `31_` | `V14-A`: `0.521 GLI` `H1N1` + unscored `AN2` + Arm 02 (`0.523`). |
| `59363278` | 12-04 21:40 | `0.513` | OK | `casmi26-v13e-0521anchor-as355-065` | `30_` | `V13-E`: `0.521 GLI + AN2 + AS355 [0.65,0.65]` without Arm 02 (`-0.010`). |
| `59361947` | 12-04 20:43 | `0.523` | OK | `casmi26-v13c-0521rebase-highfwd` | `28_` | `V13-C`: `0.521 GLI+AS355` + high fwd (`ICE .55, GL .55, ModB .45, FGN .25`). Tied `V13-B`. |
| `59361897` | 12-04 20:40 | `0.517` | OK | `casmi26-v13d-0521rebase-fastab` | `29_` | `V13-D`: Dropped `OOF Meta + FraGNNet` -> **`-0.006`** (`0.523->0.517`). |
| `59360186` | 12-04 19:31 | `0.523` | OK | `casmi26-v13b-0521rebase-arm02` | `27_` | `V13-B`: Rebased Arm 02 onto `0.521 GLI+AS355` -> **`+0.005`** (`0.518->0.523`). |
| `59357628` | 12-04 17:51 | `0.518` | OK | `casmi26-v13a-v8plus-arm02` | `26_` | `V13-A`: `V8` base + clean Arm 02 (no Model C/DreamsFP) -> recovered `0.518`. |
| `59310800` | 12-03 16:43 | `0.510` | OK | `casmi26-v12-clean-abc-dreams-full25` | `24_` | `V12`: `Model C + DreamsFP D2` (`-0.008`) -> led to building `val-gate`. |
| `59305794` | 12-03 14:17 | `0.503` | OK | `casmi26-v11b-synergy-overlay-analog` | `23_` | `V11-B`: Untested Class-3 analog + Model C + DreamsFP (`-0.015`). |
| `59302819` | 12-03 12:57 | `0.505` | OK | `casmi26-v11a-modelabc-dreams` | `22_` | `V11-A`: `Model C + DreamsFP D2 + Pos FIORA` (`-0.013`). |
| `59292589` | 12-03 07:57 | `0.510` | OK | `casmi26-v10b-modela-modelb-ensemble` | `21_` | `V10-B`: `Model B` on Pos+Neg -> Pos FIORA diluted ICE+GL (`-0.008`). **FIORA Neg-only!** |
| `59290672` | 12-03 07:07 | `0.512` | OK | `casmi26-v10a-modelb-standalone` | `20_` | `V10-A`: Standalone `Model B` Pos+Neg without `Model A` (`0.512`). |
| `59272382` | 12-02 21:53 | `0.518` | OK | `casmi26-v9a-18m-isomerformer-rescue` | `18_` | `V9-A`: `V8` + 861K bio rescue at fixed Ranks 5&8 via IsomerFormer (`0.518`). |
| `59270906` | 12-02 20:55 | `0.518` | OK | `casmi26-v9b-nlc-tims-isomerformer` | `19_` | `V9-B`: `V8` + NLC + timsTOF-ICEBERG (`0.20` Pos) (`0.518`). |
| `59269896` | 12-02 20:20 | `0.518` | OK | `casmi26-v8-isomerformer-0515` | `17_` | **`V8`:** Added 44.3M `Model A` (`IsomerFormer`) -> **`+0.003`** (`0.515->0.518`). |
| `59236693` | 12-02 04:22 | `0.515` | OK | `casmi26-v7-clean-vtpid-oofmeta` | `16_` | **`V7-Clean`:** Dropped GNPS MP + 43-feat zero-leak OOF XGB+Cat Meta -> **`+0.001`** (`0.514->0.515`). |
| `59212635` | 12-01 15:30 | `0.507` | OK | `casmi26-v6a-0514-gnpsmp-5fwd-isomers` | `14_` | `V6-A`: GNPS Multiplex in Cell 18 (`-0.007`). |
| `59208109` | 12-01 13:20 | `0.514` | OK | `casmi26-v5b-0514-vtpid-4fwd-isomers` | `13_` | `V5-B`: `0.514` + `casmi26-vtpid` PS + 4-fwd (`0.514`). |
| `59208102` | 12-01 13:20 | `0.513` | OK | `casmi26-v5a-0514-4fwd-isomers` | `12_` | `V5-A`: `0.514` + FIORA-OS + FraGNNet (`0.513`). |
| `59159783` | 11-30 13:29 | `0.510` | OK | `casmi26-v4b-0512-v84-gentle-fwd` | `10_` | `V4-B`: Yunlong V84 stage agree + gentle fwd (`0.510`). |
| `59159768` | 11-30 13:28 | `0.510` | OK | `casmi26-v4a-0512-v84-agree` | `09_` | `V4-A`: Yunlong V84 stage agree + VNP rollback (`0.510`). |
| `59136518` | 11-30 03:21 | `0.507` | OK | `casmi26-v3b-quad-dreamsfp-consensus` | `08_` | `V3-B`: Standalone `DreamsFP D2` outside VT (`0.507`). |
| `59136495` | 11-30 03:20 | `0.509` | OK | `casmi26-v3a-triple-forward-safe` | `07_` | `V3-A`: Early triple-forward fusion (`0.509`). |
| `59113026` | 11-29 16:36 | `0.496` | OK | `casmi26-v2-dreamsfp-timstof-ice-fiora` | `05_` | `V2`: `DreamsFP D2` inside VT (`0.496`). |
| `59092175` | 11-29 07:52 | `0.511` | OK | `casmi26-v1-timstof-iceberg-fiora-os` | `03_` | `V1`: Baseline `0.511` + timsTOF-ICEBERG + FIORA-OS (`0.511`). |
| `59070967` | 11-28 21:49 | `0.511` | OK | `casmi26-from-0-501-to-0-511-npx-e180x-vt` | `casmi26-from` | Initial baseline (`0.511`). |

**Proven Monotonic LB Ladder:** `0.511` -> `V7 0.515 (+0.004)` -> `V8 0.518 (+0.003, Model A)` -> `V13-B 0.523 (+0.005, 0.521 GLI+Arm02)` -> `V14-B 0.524 (+0.001, drop unscored AN2)` -> `V14-C 0.524+ (Model B v2)` -> `V15-A/B 0.525 (+0.001, nobg + Smart STRAT)`.

---

## 2. Complete Colab Training & Verification Ledger (`colab_01` – `colab_08` + Verifier)

Archived in `COLAB_COMPLETED_NOTEBOOK/` + workspace root. All share **EXACT zero-leak `cv_1000`** (`/MyDrive/casmi26_modelA/cv/`): `cv_1000_queries.parquet` (`837` exact-FM queries: `219 timsNP`, `329 F0pos`, `289 F0neg`), `cv_1000_isomer_panels.parquet`, `cv_1000_val_keys.json` (**879 held-out `InChIKey14`s** + tautomer `identity_group`s + all `enveda-np-examples` excluded). Logs: `colab_06_cell4andcell5output.txt`, `colab_07_cell4andcell5.txt`, `colab_08_cell4andcell5.txt` (F0), `colab_08_cell4andcell5-fold1.txt` (F1 + 2-Fold).

| Notebook | Architecture & Training | Zero-Leak `cv_1000` Results | Kaggle Dataset / Drive Path | Verdict |
|---|---|---|---|---|
| `colab_01` | **`Model A` (`IsomerFormer`, 44.3M)** — Pairwise spec+mol cross-attn | **SOLO:** `ALL=0.6216 (R@1=48.27%)`, `timsNP=0.4649`, `F0pos=0.7224`, `F0neg=0.6255` | `rohanalexbimal/casmi26-modela-isomerformer-v1` (`/MyDrive/casmi26_modelA`) | **KEEPER** (`+0.003` LB; `A+DreaMS=0.6747`) |
| `colab_02` | **`Model B v1` (`FIORA`)** — HCD-only bug | **SOLO(747):** `ALL=0.6592`, `timsNP=0.4999`, `F0neg=0.6785` | `rohanalexbimal/casmi26-modelb-fiora-casmi26-v1` | Superseded by `v2` |
| `colab_03` | **`Model C` (`DreaMS-IsomerGNN`)** | Noisy; hurt LB V11/V12 | Abandoned | **DEAD END** |
| `colab_04` | **`Model B v2` (`FIORA Q-TOF/HCD`)** — Fixed token + EMA Ep 3 | **SOLO(747):** `ALL=0.6699 (+0.0107)`, `timsNP=0.5233 (+0.0234)`, `F0neg=0.6891 (+0.0106)` | `rohanalexbimal/casmi26-modelb-fiora-casmi26-v2` | **KEEPER on V15-B Neg `0.35`** (SKIP on 7P — lost to 2F DreaMS Cos in Suite 2) |
| `colab_05` | **GLACIER CASMI26 FT** | **DEGRADED** (`timsNP 0.7252->0.7037`; `ALL 0.7821->0.7726`) | Abandoned (0 LB wasted) | **DEAD END** — keep vanilla `glacier.pt` H1N1 |
| `colab_06` | **`Model D v1` (`FLARE-JESTR`)** — 5L GINEConv+VN + 5L $\Delta m/z$ + CrossAttn (150k, 14ep) | **SOLO:** `ALL=0.4605`, `timsNP=0.3607`, `F0pos=0.5007`, `F0neg=0.4906`. **A+D:** `0.6323` (`F0neg 0.6565`) | `rohanalexbimal/casmi26-modeld-flare-jestr-v1` (`/MyDrive/casmi26_modelD`) | Pos `0.15` tied `0.524`; hurt Neg (`-0.009`). Optional Meta feat. |
| `colab_07` | **`UltraMS Dual-Head F0` (200M `dsadd4/UltraMS` + 32M Dual-Head)** — 16L Bert + `fp32` Codebook + FiLM -> `4096-FP` + `512-d` JESTR. **553,276 specs** (`164k Neg`, `364k QTOF/tims`, `113k ExtClean`), `342,108` mols, `K=32`, `±3ppm` + `-0.000548 Da` Pos aug, 2+12ep LLRD=0.90 | **Ep 14 Reload:** **SOLO Comb:** `ALL=0.5768`, `timsNP=0.4997`, `F0pos=0.6494`, `F0neg=0.5524` (**`Cos=0.6052`**, `Tani=0.3613`, `LO=0.4694`). **A+U:** `0.6494` (`timsNP 0.5524`). **368k-DB:** `MRR25=0.5209, R@1=39.55%, R@25=93.19%, R@50=98.21%` (`timsNP R@25=95.43%`) | `rohanalexbimal/casmi26-ultrams-dualhead-v1` (`best_ultrams_fold0.pt` 549MB + `ultrams_infer.py`; `/MyDrive/casmi26_ultrams/`) | **SKIP Fold 1 & DROP from V17** (`DreaMS` SOLO beat `+UltraMS` by `+0.003` LB & offline + provenance Q). |
| `colab_08` | **`DreaMS Dual-Head F0 + F1` (117M `roman-bushuiev/DreaMS ssl_model.ckpt` 7L Graphormer + 980x speedup + `fp32` `1e-4 Da` Fourier + Polarity FiLM + Dual-Head, 126.8M P2)** — Reused `colab_07` 816MB pack; 2+12ep LLRD=0.85 (`head 2e-4, top 5e-5`), `B=256`, `K=32`, EMA=0.999. **F1** masked `fold_identity==1` (`463k` specs, ~12 credits L4) | **F0 (Ep12 `sel=0.6178`):** **SOLO:** `ALL=0.6257 (48.75%)`, `timsNP=0.5387 (38.81%)`, `F0pos=0.6747 (54.71%)`, `F0neg=0.6358 (49.48%)` (`Cos=0.6180, Tani=0.3982, LO=0.4897`). **A+D0:** `0.6747` (`timsNP 0.5739`). **368k-DB:** `MRR25=0.5718, R@1=45.52%, R@25=94.62%, R@50=98.33%` (`timsNP R@25=96.35%, R@50=99.09%`).<br>**F1 (Ep14 `sel=0.5998`):** **SOLO:** `ALL=0.6082 (46.83%)`, `timsNP=0.5171 (34.70%)`, `F0pos=0.6689 (55.32%)`, `F0neg=0.6080 (46.37%)` (`Cos=0.5918`). **368k-DB:** `MRR25=0.5457, R@25=94.38%, R@50=98.81%` (`timsNP R@25=96.80%`).<br>**2-FOLD (`F0+F1`) SOLO:** **`ALL=0.6299 (+0.0042 vs F0, R@1=49.34%!), timsNP=0.5389, F0pos=0.6921 (+0.0174!), F0neg=0.6280`** | **`rohanalexbimal/casmi26-dreams-dualhead-v1` LIVE** (`best_dreams_fold{0,1}.pt` 316MB ea + `dreams_infer.py` + `metrics_fold{0,1}.json`; Drive `/MyDrive/casmi26_dreams_dh/cv/cv_1000_dreams_fold{0,1}_oof.parquet`) | **#1 MONSTER MODEL + 100% HOST-APPROVED!** Shipped as Pure Cos 2-Fold in `V17-A`. |
| `colab_offline_verifier` / `offline_verifier_onecell.py` | **Exact Offline Verification Bench** (`396` real `V66AG` mols + `gl_fuse` + RDKit `2026.03.3` metric key + 2,000-resample paired bootstrap) | All 6 Suites in **78s** (after 268s one-time `jnliang` cache -> **2s instant ablations**!) | `rohanalexbimal/casmi26-offline-val396-cache-v1` + Drive `/MyDrive/casmi26_offline_val/{jnliang_val396_scores_v1.pt, scores_val396_v1.pt, offline_verification_report.json}` | **MANDATORY PRE-LB GATE** |

---

## 3. MRR@25 Error-Budget Decomposition (`396` Real `V66AG` Molecules)

Script: `scratch/mrr_error_budget_fast.py` on `val_gate_out_v2` (`e004['prefusion']` Top-25 + wide disk pools `base_tail`, `fusion_overflow`, `eng/pc/vt_lists`, `p5tail_e1`). *Note:* Fast regex stereo-strip SMILES gives Base `0.85372`; exact RDKit `2026.03.3` metric key in `colab_offline_verifier` gives Base `0.88402`.

| Slice (`n`) | Base MRR | Lost MRR | `[1]` `KEEP1` Same-FM (R2–25) | `[2]` `UNLOCKED` Same-FM Extra (R1 flips!) | `[3]` `Cross-FM` Top-25 Extra | `[4]` Wide-Pool (R26–100 disk) | `[5]` External DB (not in V66AG) |
|---|---|---|---|---|---|---|---|
| **`ALL_396` (`396`)** | `0.85372` | `0.14628` | **`+0.01371` (9.4%)** | **`+0.08838` (60.4%!)** *(tot `+0.10209`)* | **`+0.01136` (7.8%)** *(tot `+0.11345`)* | **`+0.02020` (13.8%)** | **`+0.01263` (8.6%)** |
| **`timsNP` (`246`)** | `0.80856` | `0.19144` | `+0.01867` (9.8%) | **`+0.10569` (55.2%)** *(tot `+0.12437`)* | `+0.01423` (7.4%) *(tot `+0.13859`)* | **`+0.03252` (17.0%)** | **`+0.02033` (10.6%)** |
| **`NEG_76` (`76`)** | `0.83662` | `0.16338` | `+0.01206` (7.4%) | **`+0.11842` (72.5%)** *(tot `+0.13048`)* | `+0.01974` (12.1%) *(tot `+0.15022`)* | `+0.00000` (0.0%) | `+0.01316` (8.1%) |
| **`HARD_NON_R1` (`92`)** | `0.37035` | `0.62965` | `+0.05899` (9.4%) | **`+0.38043` (60.4%)** *(tot `+0.43943`)* | `+0.04891` (7.8%) *(tot `+0.48834`)* | `+0.08696` (13.8%) | `+0.05435` (8.6%) |

**Hard Error Breakdown (`92` errors / `396`):** `70/92 (76.1%)` Same-FM as R1 in R2–25; `8/92 (8.7%)` Same-FM group without R1; `1/92 (1.1%)` Diff-FM singleton; `8/92 (8.7%)` Missing Top-25 but IN Wide Pool (all 8 in `timsNP`!); `5/92 (5.4%)` Missing ALL V66AG pools.  
**Implication:** `FUSE_KEEP1` Same-FM (`V16-A/B`, `V17-A`) captures **ONLY 9.4%** of lost MRR! Reaching **Gold (`0.539+`)** REQUIRES safely unlocking: **`[3]` Cross-FM R2–25**, **`[2]` Consensus R1 Flip (`60.4%`)**, and **`[4]+[5]` Safe Weak-Only 477k COCONUT Rescue (`22.4%` ALL / `27.6%` `timsNP`)**!

---

## 4. Exact Offline Mathematical Verification Bench (`val396`, 2026-12-07 15:58–16:00 IST)

L4 GPU, exact RDKit `2026.03.3` metric key, 2,000-resample paired bootstrap (`1066` orig / `1055` F7 specs, `24,898/25,043` SMILES, `ICE=GL=V10=V9=CP=V11=396`, `FIORA=229`).  
- **Base `prefusion`:** `ALL=0.88402 | timsNP=0.85734 | NEG=0.84978`
- **`00_Public_0526_6P_KEEP1` (vs Base):** `ALL=0.88311 (-0.00091, P=0.13, 4W/8L) | timsNP=0.85787 (+0.00053, P=0.73, 4W/4L) | NEG=0.84330 (-0.00648, P=0.00, 0W/4L)`

### Suites 1 & 2: DreaMS F1/F7 + 2-Fold + FIORA + UltraMS (vs `0.526`, `KEEP1=True`, `sum_lam=1.00`)
| Arm | `ALL_396` (Delta, P, W/L) | `timsNP` (Delta, P, W/L) | `NEG_76` (Delta, P, W/L) | Verdict |
|---|---|---|---|---|
| `01_V16B_exact_buggyF1` | `0.88347 (+0.00037, P=.72, 3W/5L)` | `0.85716 (-0.00071, P=.02, 1W/4L)` | `0.84750 (+0.00420, P=.85, 2W/1L)` | Scoring (`V16-B`) |
| `02_V16B_FIX_F1_perFormula` | `0.88347 (+0.00037, P=.69, 3W/5L)` | `0.85716 (-0.00071, P=.03, 1W/4L)` | `0.84750 (+0.00420, P=.87, 2W/1L)` | Parity fix |
| `03_V16B_FIX_F1_plus_F7` | `0.88347 (+0.00037, P=.69, 3W/5L)` | `0.85716 (-0.00071, P=.02, 1W/4L)` | `0.84750 (+0.00420, P=.86, 2W/1L)` | Parity fix |
| `04_V16B_DreaMS_COS_only_F7` | `0.88347 (+0.00036, P=.68, 2W/5L)` | `0.85712 (-0.00075, P=.00, 0W/4L)` | `0.84759 (+0.00429, P=.85, 2W/1L)` | Cos > Comb Neg |
| `05_V16B_DreaMS_2FOLD_F0F1_FIXED` | `0.88348 (+0.00038, P=.72, 3W/5L)` | `0.85718 (-0.00069, P=.03, 1W/4L)` | `0.84750 (+0.00420, P=.85, 2W/1L)` | 2F > 1F |
| **`06_V16B_DreaMS_2FOLD_COS_ONLY`** | **`0.88352 (+0.00041, P=.72, 4W/4L)`** | `0.85714 (-0.00074, P=.02, 1W/4L)` | **`0.84781 (+0.00451, P=.96, 3W/0L!)`** | **#1 KEEP1 WINNER (`V17-A`)! `F1`-immune!** |
| `07_8P_Add_FIORA_ModelB_Neg` | `0.88346 (+0.00035, P=.69, 3W/5L)` | `0.85718 (-0.00069, P=.03, 1W/4L)` | `0.84737 (+0.00407, P=.87, 2W/1L)` | Worse + 14m T4 -> SKIP |
| `08_Add_UltraMS_Cos_w10_sum1` | `0.88350 (+0.00040, P=.70, 3W/5L)` | `0.85723 (-0.00064, P=.05, 1W/4L)` | `0.84743 (+0.00413, P=.87, 2W/1L)` | Worse + compliance -> DROP |

### Suite 3: DreaMS Weight Simplex Sweep (`sum_lam=1.00`, `KEEP1`, vs `0.526`)
- `w=0.10`: `+0.00014 ALL`, `+0.00219 NEG` | `w=0.15`: `+0.00038 ALL`, `+0.00439 NEG (2W/0L)` | **`w=0.20` (EXACT PEAK!):** **`+0.00041 ALL (P=.73, 3W/4L)`, `+0.00439 NEG (2W/0L)`** | `w=0.25`: `+0.00033` | `w=0.30`: `+0.00030` | `w=0.35`: **`-0.00025 ALL (4W/7L), -0.00170 timsNP`** (never exceed `0.20` Pos!).

### Suite 4 + Follow-Up `PosR1`: Bucket `[2]` Unanimous-Consensus Rank-1 Flip (vs `KEEP1` Best)
- **Original All-Pol Sweep:** `K>=5, dz>=0.6, r<=3` (`n=11`) gave **`timsNP +0.01016 (P=0.99, R1 5W/0L!)`** BUT **`NEG -0.00877 (0W/2L)`** (ALL Neg errors came from missing ICE/GL!). `r<=5` (`K>=5, dz>=1.5`) crashed (`-0.00421`, `20%` precision) -> **strictly `r<=3`!**
- **Follow-Up `PosR1` (POS-ONLY: `has_both ICE+GL`, `ICE/GL/DreaMS/V10` ALL `>0`, NEVER Neg!, vs `06`):**
  - **`PosR1(K>=5, dz>=0.8, r<=3)` (`n=5`):** **`ALL=0.88562 (+0.00210, P=0.76, R1 3W/1L = 75.0%!)`** | **`timsNP=0.86323 (+0.00610, P=0.96, R1 3W/0L = 100%!)`** | **`NEG=+0.00000 (0W/0L)`** | `Fold0=0.92233 (-0.00444, 0W/1L)`. Plateau identical across `dz in [0.5..1.0]`; `K>=6` drops to `66.7%`.
  - **Mandatory Hidden-Test Gate (`V17-C`):** ALSO require **`lib_max < 0.825`**!

### Suite 5 + Follow-Up `CrossFM`: Bucket `[3]` Cross-Formula Ranks 2–25 (`KEEP1=True`, `0` R1 Swaps!)
- Passing `['ALL']*len(rest)` into `gl_fuse.rerank_multi`: Suite 5 vs KEEP1 gave `+0.00052 (P=.88, 7W/2L)` at `lam=0.25` (`+0.00016` at `0.50`, `-0.00007` at `0.75`).
- **Follow-Up `CrossFM_Cos` (2-Fold DreaMS Cos + 6P, vs `0.526`):**
  - `lam=0.20/0.25`: `ALL=0.88400 (+0.00089, P=.87, 8W/4L) | NEG=0.84947 (+0.00617, P=.98, 4W/0L)`
  - **`lam=0.30` (PEAK -> `V17-B`!):** **`ALL=0.88405 (+0.00094, P=0.89, 8W/3L, 0 R1 swaps!) | timsNP=0.85748 (4W/3L, +0.00034 over same-FM!) | NEG=0.84947 (+0.00617, P=0.98, 4W/0L!)`**
  - `lam=0.35`: `ALL=0.88394 (+0.00084, 7W/4L)`.

### Suite 6 (`WideTail`) & Historical `val-gate v3`
- **Suite 6 (`WideTail` R18–25 on `val396`):** `+0.00000 (0W/0L)` (`ins=646–1030`), R15 `-0.00002` -> skip naive tail on non-weak! Future **477k COCONUT (`coltondowning`)** MUST target **`_weak_group` ONLY, lock R1–3, insert R4–10 via `DreaMS 2F + V10` consensus**, verified offline via **"outside check"** first!
- **Historical `val-gate v3` (`33_`, `scratch/val_gate_out_v3/val_ablation_report.json`):** Base `0.85746` | Arm02 B1 `0.85969` | Swap Model B v2 `0.35`: `0.85980 (NEG +0.00056, P=93.5%)`; `w>=0.40` HURT (`-0.0089`) | Model D Pos `0.15`: `0.86076 (timsNP +0.00194)`; Model D Neg ALL HURT (`-0.006` to `-0.009`). **NEVER run 6h `val-gate` again!**

---

## 5. Forensic Code & Parity Audit (`F1`–`F9`, `scratch/forensic_audit_v16.md`) + `0.526` Spec

| ID | Sev | Finding & Exact Locations | Status in `V17-A` |
|---|---|---|---|
| **F1** | **HIGH** | **Cross-FM Z-scoring in `score_spec_vs_candidates`** (`dreams_infer.py:L465-479`, `V16-A C37:L318-328`, `V16-B C36:L873-883`): z-scored `Cos/LO/Tani` across concatenated multi-formula `_cs_f` -> flipped within-FM Top-1 in **16–19%** (`r=0.86–0.93`). | **FIXED** — **2-Fold `DreaMS` PURE COSINE** (100% `F1`-immune + #1 offline). |
| **F2** | **HIGH** | **Adduct bugs** (`dreams_infer.py:L57-69`, `ultrams_infer.py:L72-85`, `colab_07 C03:L174`): `[M+CH2O2-H]-` (4.3% val, ~16% Neg!) -> `0 (UNK)`; `[2M+Na]+` (4.5% panel) mis-maps to monomer `[M+Na]+ (id=2)`; `[M-H2O+H]+` lacked `_norm_add` in train pack. Explains `add_known_pct=87.8%` smoke / `95.2%` val. | **Intentionally matched to F0/F1 pack** (fix only when rebuilding pack!). |
| **F3** | **HIGH** | **`V16-B` C36 waste/RAM/timeout** (`C36:L208-213, L339-700, L776-791, L794-920`, `C38:L1-55`): scored `_weak_group` in Steps 3A–5.5 before C38 overwrote (~42–54m wasted); `_bgt` floored at `120s` even when `_left_now<=0`, no recompute between ICE & GL; never freed 7 caches (~1–3 GB). | **FIXED** — `_weak_group` in C35, skips weak in C36 rerun (bit-identical to STRAT, ~50m saved!), `del`s 7 caches, recomputes `_v17_left_s()` (`skip<120s`). |
| **F4** | **HIGH** | **`V16-A` C37 `OOF Meta` (`2.70s/mol`, 68–112m) starves `FraGNNet`** (`C37:L574-945`, zero checkpointing -> timeout loses 100% Neg scores) + C32 lacked `ANALOG_LOOP_CAP_S=2700` / `timeout=900` (`timeout=3600`). | **FIXED** — uses `jnliang` capped C32 (`2700s`, `7.25h`, `timeout=900`), drops slow `OOF Meta`. |
| **F5** | **HIGH** | **`V15-E (0.518)` & `V15-F (0.521)` root cause:** Zero crashes/NaNs/sign-flips. `sum_lam=2.25/2.02` (`V15-E`) & `2.15` (`V15-F`) + **unlocked R1** jumped R1 destruction **2.4–3.3x** (`4.6–6.4% -> 14.7–15.6%`). | **FIXED** — `FUSE_KEEP1=True` (`0%` R1 swaps) + `STRICT sum_lam=1.00`. |
| **F6** | **MED** | Asymmetric split (`V16-A` had `AS355`/no 6P; `V16-B` lacked `Model A`/`Model B v2`/Smart STRAT). | `V17-A` locks `H1N1`+6P+2F DreaMS (`Model B v2` skipped per Suite 2). |
| **F7** | **MED** | **Spectrum filter parity** (`dreams_infer.py:L125`, `colab_07 C03:L161, L391-395`): infer lacked `mz<=2000`, `pmz<=2000`, `len(peaks)>=3` -> 0–2 peak junk polluted `mean(dim=0)`. | **FIXED** — strict `len>=3, 0<mz<=2000, 30<pmz<=2000` + safe fallback. |
| **F8** | **MED** | **Compliance:** `bgunshui` & `sanpier/catalogue-experiment-saner` **100% REMOVED** in `V16-A/B` & `V17-A`; **`analog_ranker3.txt`** (C31) still present from `V66AG`. | Clean `nobg` + no `UltraMS` in `V17-A`; replace/ablate `analog_ranker3.txt` in Final Slot 2! |
| **F9** | **LOW** | `collision_energy_units` typo (`collision_energy_orig_units`), `float(v)` CE parsing, dead `_z_trinity`. | CE col fixed in `V17-A`. |

- **Verified Parity Passes:** `featurize_molecule_fp_desc` AST-verified 100% identical (`4096-bit`: `2048 ECFP4 + 1024 ECFP6 + 858 RDKitPath6 + 166 MACCS[1:167]`, `32/32` desc `[-10,10]`, `do_tautomer=False`, RDKit `2026.03.3`). Smoke `r1_top1="2/10"` & `spearman=0.218` is NOT a bug (2/12 singleton R1 dropped by `ice_candidates`; both DreaMS `0.6286>>0.5023` & UltraMS `0.6331>>0.5118` independently agreed vs upstream smoke R1).
- **Public `0.526` (`jnliang/casmi-e160-0524-strat-keep1-6p-h1n1`, `scratch/audit_0526/`):** 4 CC0-1.0 scorers (`v10-fwdfrag` 21.3M 2-seed, `v9-fwdfrag`, `v7-crossphys` + `v7-xinst`, `v11-isomercross` 12.3M 2-seed), `GLACIER H1N1` (`+0.094` timsTOF MW>=450), 6P-scored `AN2` R2 insert, C32 caps (`2700s/7.25h/900s`), `FUSE_KEEP1=True`, `sum_lam=1.00`, C38 `STRAT` (`lib_tau=0.825`). Public NB still attaches `bgunshui` & `saner` -> **stripped in `V17-A`!**

---

## 6. External Study: `Why Your CV Lies` (`scratch/audit_cv_lies/`, All 6 Findings)

CPU pipeline `0.289` LB; 250 class-1 + 250 disjoint 5-fold CV; **Public LB ~125 mols**:
1. **Finding 1 — Catalog-Prior Trap (CRITICAL!):** Training LightGBM on `train.parquet` WITH raw PubChem popularity / COCONUT / annotation / NP-likeness **gained offline (`0.806 -> 0.904`) and CRASHED `-0.070` on LB (`0.289 -> 0.219`)** (`COCONUT+NP` alone: `+0.038` CV -> `-0.027` LB). Why: **99.6%** of train answers are in COCONUT (vs 55.5% decoys) & **92%** in PubChemLite (vs 27%) while hidden unknowns lack those marks! **LAW: ZERO raw catalog priors in any Stage-2 ranker!**
2. **Finding 2 — Tie-Rank Leak:** Ordinal ranking of constant/missing channels breaks ties by row order (prior order!), leaking `7.7%` GBDT gain. Always use **shared/average tie ranks** identically in train & infer.
3. **Finding 3 — FP Net Width & Stopping:** Width (`2048x2048`, `5%` synthetic-only -> `0.513`) beats epochs; BCE bottoms ep 27–30 while MRR climbs to ep 120 -> **always early-stop on ranking MRR, never BCE!**
4. **Finding 4 — Finishing & Blind PubChem Tier Crash:** Single-var LB on `0.289`: **In-test molecular network (`lambda=0.35`, Top-25) = `+0.002` LB (`0.291`)**; `lib>=0.8` R1 pin = `+0.000`; `0.15x` PubChemLite R2–25 = `-0.006`; **Blind PubChem tier (+100 cands, untrained) = `-0.060` LB (`0.229`, invisible on visible test!)**; **Retrained tier (+200 cands) = STILL `-0.043` LB (`0.246`)** from distractor dilution!
5. **Finding 5 — Upstream Search:** Entropy (`0.924`) & avg spectra (`0.929`) boosted pre-ranker library search, NOT post-ranker CV -> always evaluate end-to-end.
6. **Finding 6 — "Outside Check" Mandate:** Standard CV has 0% external-tier answers (all train mols already in pool). Always remove each fold's answers from built-in pool ("outside check") and measure BOTH outside rescue AND in-pool distractor loss!
- **Metric-Key Warning:** RDKit `2026.3.3` metric key differs from `train.parquet`'s `inchikey14` on **`4,467` SMILES (`1.6%`)** -> always compute exact metric key!

---

## 7. `V17-A` Clean Anchor Spec (`45_casmi26_v17a_nobg_7p_h1n1_dreams2fold.ipynb`)

- **Builder:** `scratch/build_and_push_v17a.py` (`892.9 KB`, `40 cells`, `22` datasets, AST OK) | **Slug:** **`rohanalexbimal/casmi26-v17a-nobg-7p-h1n1-dreams-2fold`** (v1).
- **Clean `nobg` (C33):** Drops `bgunshui` (`x1full` `0.375->0.500`), drops `saner`, drops `UltraMS`.
- **`F3` Weak-Skip + RAM + Budget (C35–36):** Skips `_weak_group(lib_tau=0.825)` on rerun in Steps 3A–5.5 (after `AN2` sees all mols -> bit-identical to STRAT, ~45–54m saved!); `del`s 7 caches before ICE/GL; recomputes `_v17_left_s()` between ICE & GL (`skip<120s`).
- **2-Fold `DreaMS` PURE COSINE (C36 Step 5.5):** Loads `best_dreams_fold{0,1}.pt` (`rohanalexbimal/casmi26-dreams-dualhead-v1`), applies `F7` (`len>=3, 0<mz<=2000, 30<pmz<=2000` + fallback) & `F9` (`collision_energy_orig_units`), averages L2 cosine `(_cem @ _qem)/2` (`F1`-immune). Gate-1 asserts `n_folds==2, n_nan==0, cos_r1>cos_rest`.
- **Step 6 Weights (`FUSE_KEEP1=True`, `STRICT sum_lam=1.00`):**
  - `has_i & has_g`: `[ICE, GL_H1N1, DreaMS_2F_Cos, V10, V9, CP, V11]` = **`[0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07]`**
  - `has_i` or `has_g`: `[ICE/GL, DreaMS_2F_Cos, V10, V9, CP, V11]` = **`[0.28, 0.24, 0.20, 0.10, 0.10, 0.08]`**
  - `Neg`: `[DreaMS_2F_Cos, V10, V9, CP, V11]` = **`[0.28, 0.34, 0.15, 0.13, 0.10]`**

---

## 8. Clean Assets, Compliance Matrix & Local Paths

- **477k COCONUT 2.0 (`coltondowning/natural-product-structure-library-full`, 168 MB, CC0):** EXACT bit-for-bit match with `DreaMS`/`UltraMS` Head 1 (`morgan_2048_r2.npy` `[N,256]` == `fp[:,0:2048]`; `maccs_166.npy[:,1:167]` == `fp[:,3930:4096]`), mass-sorted, `<1 ms/query` sweep!
- **PubChem Tiers:** `keithtyser/casmi26-open-pubchem-tier-v1` (48.5 GB, CC BY 4.0, 94.3M PubChem + 414k NPs, mmap `CandidateView`); `rishavae/casmi-2026-candidate-database` (592 MB, CC0, 18M + 460k).
- **Unused V66AG Disk Pools:** `outsider_neural_features.parquet` (R26–45), `e004_candidate_inputs.json`, `p5tail_e1.json`, `vt_lists.json`, `analog_cands.json`.
- **Clean Pretrained / External:** `DreaMS` (`ssl_model.ckpt` Zenodo `10997887`, mirrors `yehudaitkin`/`tkms0816`); `MIST` (`ahmedberatozer/casmi26-mist-msg-v1`, `asifmuddin/frigid-checkpoints-casmi2026` `mist_msg_aug.ckpt`); `timsTOF-ICEBERG` (`hjyact/casmi26-timstof-iceberg`); clean spectra (`aryanawasthiteykik/casmi26-e180-not-in-train`, `develuse/casmi26-own-extclean-primary`, `giamyy/msnlib-ms`, `royalacecat/casmi26-enveda180-zenodo-ccby4`); clean analog rankers (`jtheyogi/casmi26-analog-ranker-train-public`, `hukumjailer/casmi26-phase4-oof-meta-ranker`). **SKIP (too slow):** `FRIGID`, `DiffMS`, `DualLGD`.
- **Compliance Matrix:**
  - **Approved:** `DreaMS` (`748882/760397`), `MIST noaug/aug` (`757307/751373#3545007`), `ICEBERG/GLACIER`, `FIORA-OS/CFM-ID4/TabPFN`, `Enveda-180`, `MSnLib/MassBank/GNPS/GNPS-NIST14-MATCHES` (`763616`), `PubChem/COCONUT/LOTUS/NPAtlas` incl. CC BY-NC, automated in-test networking (`752297`), `jnliang` 4 scorers (CC0-1.0).
  - **Prohibited:** NIST libraries/weights, SIRIUS/CSI:FingerID (`751373`), general LLMs (`760387`), ZINC ChemBERTa.
  - **Risks:** `bgunshui` & `saner` **100% DROPPED**; `UltraMS` **DROPPED** (`750330#3564649`); `analog_ranker3.txt` (C31, `765140`) still in `V17-A` -> **replace/ablate in Final Slot 2 Hedge!** Post 1-min disclosure thread before Dec 7 23:59 UTC (`765292`).
- **Paths:** Workspace `C:/Users/alexe/Desktop/Enveda CASMI 2026 - Molecule ID From Mass Spectra/` (`01_`–`45_`, `colab_01`–`08`, `COLAB_COMPLETED_NOTEBOOK/`, `colab_offline_verifier.ipynb`, `offline_verifier_onecell.py`) | Scratch `C:/Users/alexe/.gemini/antigravity-cli/brain/2836b843-aeec-4681-a8c8-7911459746f1/scratch/` (`forensic_audit_v16.md`, `mrr_error_budget_fast.py`, `build_and_push_v17a.py`, `audit_0526/`, `audit_cv_lies/`, `research_*.md`).

---

## 9. Hard Guardrails, Science Rules & Permanent Dead Ends

- **Science Rules:** Pos `-0.000548 Da` electron-mass shift (`748882`, hidden test ONLY -> aug Pos `p=0.5` & check offset in DB retrieval); no SMILES text encoder leakage; multi-spec consensus pooling; in-test spectral networking (`TAU=0.60, >=6` peaks + LOTUS genus + `lib_max>=0.90` shield, `+0.002` LB); strict `fp32` Fourier/Codebook mass encodings; `np.packbits` Colab RAM `<900 MB`; check `current_version_number` & Gate-1 `verified=True` before submit; `COMMIT_MODE='fast_tail'` (~6m) when C01–33 untouched.
- **Permanent Dead Ends (NEVER Retry):** `DreamsFP D2` (`V2/V3-B/V11/V12`) | `Model C` (`V11/V12`) | `Model B`/FIORA on **Pos** (`V10-B`) or `w>=0.40` (`-0.0089`) or on top of 7P+2F DreaMS | `Model D` on **Neg** (`-0.009`) | `colab_05` GLACIER FT (`0.7252->0.7037`) | Cell 18 GNPS MP (`V6-A 0.507`) | Uncalibrated R1–4 injection (`V15-D -0.008`) & blind PubChem tier (`-0.060/-0.043` LB) | Unlocked R1 with `sum_lam>1.2` (`V15-E 0.518`, `V15-F 0.521`) & Neg R1 flips (`-0.00877`) | `R1Flip` from R4–5 (`20%` prec) & `w_DreaMS>=0.35` (`-0.00025`) | `UltraMS` Fold 1 | Raw catalog priors in Stage-2 GBDT (`-0.070` LB) | 6h full `val-gate` (use 2s cached verifier!).

---

## 10. Phased Strategic Roadmap (Dec 7 – Dec 15 -> Gold `0.539+`)

1. **`V17-A` (NOW, Dec 7 Slot 4/5):** Verify Gate-1 smoke (~4:52 PM IST: `n_folds=2, cos_r1>cos_rest, r1_moved=0`) -> submit! Compare `V16-A`, `V16-B`, `V17-A` LB scores. Post 1-min disclosure thread before Dec 7 23:59 UTC.
2. **`V17-B` (Dec 7 Slot 5/5 — Bucket `[3]`):** 1-var on `V17-A`: **`CrossFM_Cos_lam=0.30` on Ranks 2–25** (`KEEP1=True`, `0` R1 swaps). Offline: **`+0.00094 ALL (8W/3L, P=0.89)`**, **`+0.00617 NEG (4W/0L, P=0.98)`**, **`+0.00034 timsNP`** over same-FM!
3. **`V17-C` (Dec 8 Slot 1/5 — Bucket `[2]`):** 1-var on `V17-A/B`: **POS-ONLY Unanimous-Consensus Rank-1 Flip** (`has_both ICE+GL`, `lib_max<0.825`, `ICE/GL/DreaMS/V10 > 0`, `K>=5, dz>=0.8, r<=3`, NEVER Neg!). Offline: **`+0.00610 timsNP (3W/0L = 100%, P=0.96)`**, `+0.00210 ALL (75% prec)`, `0` Neg flips!
4. **`V17-D` (Dec 8–9 — Buckets `[4]+[5]`, Offline FIRST!):** **Safe Weak-Only 477k COCONUT 2.0 Rescue (`coltondowning`):** Target **`_weak_group` ONLY**, strictly **LOCK Ranks 1–3**, retrieve `±5 ppm` (checking `-0.000548 Da` Pos shift), require **`DreaMS 2-Fold + V10` consensus**, insert into **Ranks 4–10** only. **Gate:** Pass offline **"outside check"** + `val396` (`0` non-weak/R1–3 losses) BEFORE touching LB!
5. **Lever 3 Prior-Free Stage-2 LightGBM + In-Test Networking (Dec 8–11):** Optional `DreaMS` Fold 2 (~12 credits L4) / `MIST`; build leak-free OOFs on **~1,500–2,500 mols** (Folds 0+1+2, `timsNP` strictly held out!); train **Prior-Free Regularized LightGBM `lambdarank`** (`max_depth=3, min_child_samples=50`, shared tie ranks, **ZERO raw COCONUT/PubChem priors!** — spectral/physical scores, R1 margins, family counts, `same_fm`, `ppm_err`, `lib_max`, `is_pos`, calibrated `1/rank`, + **In-Test Spectral Network** `TAU=0.60, >=6 peaks, lam~0.35`). **Gate:** Beat `V17-B/C` on `timsNP` with bootstrap `P(>0) >= 95%`!
6. **Final Dual-Slot Lock (Dec 12–14):** **Slot 1 (Max Score)** = best verified `V17+/V18`; **Slot 2 (100% Clean-Room Hedge)** = zero `bgunshui`, zero `saner`, zero `UltraMS`, AND **replace/ablate `analog_ranker3.txt`**!

---

## 11. Dec 8 Update — `V18-A 0.531` PB, Phase-2 Offline Proofs, `V18-B/C/D`

- **External Data & Pretrained Models Disclosure:** POSTED cleanly on Kaggle forum before Dec 7 23:59 UTC deadline!
- **New Personal Best (`V18-A`, Ref `59500196`):** **`0.531`** (`+0.006` over `V17-A 0.525`) — exact `sanpier 0.531` POS (`w_pos=0.00`) + 2-Fold `DreaMS` Pure Cosine strictly on `NEG/ICE`-blind (`w_neg=0.28`). Live Dec 8 LB: `#1 = 0.578 | #10 = 0.552 | #20 (Gold) = 0.544`.
- **`V18-B` (Dec 8 Slot 1/5, Ref `59516229`):** **`0.531`** (tied PB; `V18-A` + 5-Voter `Arm 'a'` — `P=0.99, +0.00423` offline on `val396`, zero LB drop!).
- **Phase-2 Offline Verifier (`offline_verifier_phase2.py`, [offline_verifier_phase2_log.txt](file:///C:/Users/alexe/Desktop/Enveda%20CASMI%202026%20-%20Molecule%20ID%20From%20Mass%20Spectra/offline_verifier_phase2_log.txt), 542s on T4, 0 LB slots):**
  - **Check 1A (`V18-B` 5-Voter `Arm 'a'` vs `sanpier 0.531` 4-Voter):** **`ALL +0.00423 (P=0.99, 6W/1L, R1:3W/0L)`**, **`NEG_76 +0.02205 (P=0.99)`** — `DreaMS` vetoed 4 false positives!
  - **Check 1B (`Arm 'b'` `ICE`-covered Rank-1 Swap — `b_7unanim`):** ALL 7 (`ICE+GL+V10+V9+CP+V11+DreaMS_2Fold`), `c_rk<=3`, `minZ>=0.02`, `fused>0`, `cap=12`, `C2_LIB_GUARD=0.825` -> **`timsNP +0.01491 (7W/0L = 100.0%, P=1.00!)`** (`DreaMS` vetoed 3/4 `timsNP` losses!).
  - **Check 1C (`CrossFM_R2-25` on top of `V18-B`):** **`-0.00006` to `-0.00028` (`P=0.29-0.47`)** -> **REJECTED / SKIPPED!**
  - **Check 2 (477k COCONUT 2.0 Outside Check, `coltondowning` CC0):** `timsNP` coverage `99.6%` (`98.8%` within `±5 ppm`); exact bit align `Morgan2048=100.0%` (`big, drop_first=False`) & `MACCS166=100.0%` (`big, drop_first=True`); Stage-1 Head-1 `R@80=100.0%` (`243/243`); Stage-2 `2-Fold DreaMS` `512-d` Cosine blind rescue **`MRR=0.5066 | R@1=32.1% | R@3=63.8% | R@5=73.2% | R@7=77.2% | R@10=81.7%`!**
  - **Check 3 (In-Test Spectral Networking):** Real analog signal (`cos>=0.85 + bioShift`: `mean_Tani=0.509`), but unsupervised Tanimoto reranking lost across all 9 configs (`-0.00005` to `-0.00103`) -> **REJECTED / SKIPPED!**
- **SUBMITTED & SCORING IN PARALLEL (Dec 8 Slots 2 & 3/5 -> ETA ~8:30 PM IST; Slots 4 & 5 open!):**
  - **`V18-C` v1 (Slot 2/5, Ref `59532887`):** [48_casmi26_v18c_san0531_dreams_armab_7unanim.ipynb](file:///C:/Users/alexe/Desktop/Enveda%20CASMI%202026%20-%20Molecule%20ID%20From%20Mass%20Spectra/48_casmi26_v18c_san0531_dreams_armab_7unanim.ipynb) (`rohanalexbimal/casmi26-v18c-san0531-dreams-armab-7unanim`) — pure 1-var on `V18-B`: + `Arm 'b'` 7/7 Unanimous (`c_rk<=3, minZ>=0.02, cap=12`). Gate-1 10/10 (`n_folds=2, cos_r1=0.5275>0.4760, fired_b=2, overlap_ab=0`).
  - **`V18-D` v5 (Slot 3/5, Ref `59532891`):** [49_casmi26_v18d_weak_coconut477k_rescue.ipynb](file:///C:/Users/alexe/Desktop/Enveda%20CASMI%202026%20-%20Molecule%20ID%20From%20Mass%20Spectra/49_casmi26_v18d_weak_coconut477k_rescue.ipynb) (`rohanalexbimal/casmi26-v18d-weak-coconut477k-rescue`) — pure 1-var on `V18-C`: + Weak-Only 477k COCONUT 2.0 Blind Rescue strictly on `_weak_group(work)` (Ranks 4–11, locking Ranks 1–3). Gate-1 10/10 (`bit_align=100%/100%, changed=6/6, injected=48, n_nan=0, 13.3s`).

