# Enveda CASMI 2026 — Clean Agent Handoff (2026-12-08 13:18 IST)

> **Purpose:** Self-contained, zero-loss state transfer for a brand-new Antigravity session. Read this file FIRST; consult [CASMI26_KNOWLEDGE_BASE.md](file:///C:/Users/alexe/Desktop/Enveda%20CASMI%202026%20-%20Molecule%20ID%20From%20Mass%20Spectra/CASMI26_KNOWLEDGE_BASE.md) for the full 43-submission historical table and forensic findings `F1`–`F9`.

---

## 1. Mission, Deadlines, Quotas & Live Standings

- **Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (Enveda CASMI 2026 — Molecule ID from Mass Spectra, hidden test ~400 molecules, **timsTOF** natural products, **Public LB ~125 molecules** -> `1` Rank-2->1 flip $\approx +0.004$ Public LB).
- **Metric:** `MRR@25` on stereo-stripped, tautomer-canonical `InChIKey14` using **exact RDKit `2026.03.3`** (`rdMolStandardize.TautomerEnumerator().Canonicalize(m)` -> `Chem.RemoveStereochemistry` -> `MolToInchiKey[:14]`).
- **Deadline:** **Dec 15, 2026 05:30 AM IST** (Dec 14 23:59 UTC) — **~6.7 days remaining**.
- **Daily Submission Quota:** 5/day, resets **05:30 AM IST**.
  - **Dec 8 Status:** **3/5 used** (`Slot 1 = V18-B`, `Slot 2 = V18-C`, `Slot 3 = V18-D`). **Slots 4 & 5 OPEN tonight!** (`32` total slots left until deadline).
- **Compute Remaining:** ~270+ Colab Pro GPU credits (+100–200 refreshing Dec 13); ~23h/wk Kaggle GPU quota (refreshes Dec 12).
- **Compliance:** **External Data & Pretrained Models Disclosure POSTED cleanly on Kaggle forum before Dec 7 23:59 UTC.**
- **Live Leaderboard (Dec 8):** `#1 = 0.578` | `#10 = 0.552` | **`#20 (Gold) = 0.544`** | **Our Personal Best = `0.531`** (`V18-A` & `V18-B`, `+0.013` to Gold!).

---

## 2. Active In-Flight Submissions Scoring RIGHT NOW (ETA ~8:30 PM IST Dec 8)

Both were Gate-1 smoke-verified 10/10 on Kaggle T4 before submission and run in parallel (~7.5h each):

| Slot | Model | Ref | Kaggle Slug (Exact Ver) | Local Notebook | Pure 1-Variable Delta Being Measured |
|---|---|---|---|---|---|
| **Dec 8 Slot 1/5** | **`V18-B`** *(DONE)* | `59516229` | `rohanalexbimal/casmi26-v18b-san0531-dreams-5voter-c2a` (v2) | `47_casmi26_v18b_san0531_dreams_5voter_c2a.ipynb` | **`0.531`** (tied PB; `V18-A` + 5-Voter `Arm 'a'` on `ICE`-blind; offline `P=0.99, +0.00423, 6W/1L` vs `0.531`) |
| **Dec 8 Slot 2/5** | **`V18-C`** *(SCORING)* | **`59532887`** | `rohanalexbimal/casmi26-v18c-san0531-dreams-armab-7unanim` (**v1**) | `48_casmi26_v18c_san0531_dreams_armab_7unanim.ipynb` (`912.6 KB`) | **`LB(V18-C) - 0.531`** = pure effect of **7/7 Unanimous `Arm 'b'`** (`ICE`-covered POS R1 swap: `ICE+GL+V10+V9+CP+V11+DreaMS_2Fold`, `c_rk<=3`, `minZ>=0.02`, `fused>0`, `cap=12`, `C2_LIB_GUARD=0.825`). Disjoint from `Arm 'a'` (`overlap_ab=0`). Offline **`timsNP +0.01491 (7W/0L = 100%, P=1.00)`**! |
| **Dec 8 Slot 3/5** | **`V18-D`** *(SCORING)* | **`59532891`** | `rohanalexbimal/casmi26-v18d-weak-coconut477k-rescue` (**v5**) | `49_casmi26_v18d_weak_coconut477k_rescue.ipynb` (`929.3 KB`) | **`LB(V18-D) - LB(V18-C)`** = pure effect of **Weak-Only 477k COCONUT 2.0 Blind Rescue** (`coltondowning/natural-product-structure-library-full`, strictly on `_weak_group(work)` where `ishankarnick` proved Ranks 2–25 hold `~0.001` total LB; **locks Ranks 1–3**, injects up to 8 tautomer-deduped `±5 ppm` rescues ranked by 100%-recall Head-1 prefilter -> `2-Fold DreaMS` `512-d` Cosine into **Ranks 4–11**). Offline **`R@7=77.2%, MRR=0.5066`**! |

### Decision Matrix When `V18-C` & `V18-D` Land (~8:30 PM IST):
1. **If `V18-C > 0.531`:** `Arm 'b'` 7/7 works on real LB! Test gentle sensitivity (`C2_CAP_B` / `b_6unanim` or adding a second orthogonal voter like `MIST`/`timsTOF-ICEBERG`!) ONLY after offline verification.
2. **If `V18-D > V18-C`:** Weak-Only 477k COCONUT Rescue works on real LB! **HUGE lever:** upgrade `V18-D` by (a) scoring Top-15 COCONUT rescues with **`V10 + V9 + CP + V11 + ICE/GL + DreaMS`** instead of `DreaMS` alone, (b) injecting into **Ranks 3–12** (locking R1–2 since R2–25 hold `~0.001` in `_weak_group`!), (c) also checking `-0.000548 Da` Pos electron-mass shift & `±10 ppm` / PubChem NP tier!
3. **If `V18-C <= 0.531` AND `V18-D > V18-C`:** Isolate `V18-D` (set `C2_RUN_ARMB = False` in Cell 41) cleanly on top of `V18-B (0.531)`!

---

## 3. Current Champion Architecture (`V18-A/B/C/D` Pipeline Anatomy)

All `V18-*` notebooks are built on the verbatim public `0.531` base (`sanpier/casmi26-lb-0-531-neural-rank-1-swap`, which adds `TOP_NEIGHBOURS=12` + Cell 41 Neural Rank-1 Swap `Arm 'a'` onto `jnliang 0.526` `6P H1N1 KEEP1 + STRAT + AN2`):
- **Cells 0–36:** Upstream `V66AG` candidate generation + library/analog search + `STRAT` pre-overlay snapshot (`submission_pre_overlay.csv`).
- **Cell 37 (zlib+base64 encoded to fit <1 MB Kaggle limit):**
  - Scores Top-25 with `jnliang` 4 CC0 scorers (`V10` 2-seed, `V9`, `V7-CrossPhys`, `V11` 2-seed) + `ICEBERG` + `GLACIER H1N1`.
  - **Our Addition:** Loads our custom **2-Fold `DreaMS` Dual-Head** (`rohanalexbimal/casmi26-dreams-dualhead-v1`: `best_dreams_fold0.pt` + `best_dreams_fold1.pt`, 316 MB each, 100% host-approved!) with `F7` spectrum filter (`len>=3, 0<mz<=2000, 30<pmz<=2000`) & `F9` (`collision_energy_orig_units`).
  - Scores ALL molecules with **2-Fold `DreaMS` Pure Cosine** (`F1`-immune!) AND exports `_dm_out`, `_dm_spec_embs` (fold 0/1 `512-d` spectrum embeddings), `_dm_spec_fp_sum` (`4096-d` Head-1 FP probs), `_dm_fp_prior_acc`, `_dm_ckpts` in `_C2_E160_STATE`.
  - **Step 6 Same-Formula Reranking (`FUSE_KEEP1 = True`, `STRICT sum_lam = 1.00`, `0` R1 swaps!):**
    - `POS` (`has_i` or `has_g`): **100% verbatim `0.526/0.531` (`w_pos = 0.00` for `DreaMS`!)** — `[ICE 0.25, GL 0.25, V10 0.22, V9 0.10, CP 0.10, V11 0.08]`.
    - `NEG / ICE-blind`: **`[DreaMS_2F_Cos 0.28, V10 0.34, V9 0.15, CP 0.13, V11 0.10]`** (`w_neg = 0.28`).
- **Cell 38:** Defines `_weak_group(work, lib_tau=0.825)` (`restpos`: `lib_max < 0.825`, external library left R1 alone, positive spectra only).
- **Cell 39 (`STRAT`):** Restores `submission_pre_overlay.csv` for `_weak_group` molecules.
- **Cell 41 (`V18-C` Neural Rank-1 Swap):**
  - `Arm 'a'` (`ICE`-blind): 5-Voter (`V10, V9, CP, V11, DreaMS_2Fold`, toggle `C2_ARMA_5V`), `cap=15`, `C2_LIB_GUARD=0.825`.
  - `Arm 'b'` (`ICE`-covered): **7/7 Unanimous** (`ICE, GL, V10, V9, CP, V11, DreaMS_2Fold`, toggle `C2_RUN_ARMB`), `c_rk<=3`, `minZ>=0.02`, `fused>0`, `cap=12`, `C2_LIB_GUARD=0.825`.
- **Cell 42 (`V18-D` Weak-Only 477k COCONUT 2.0 Rescue):** Strictly on `_weak_group(work)`, locks Ranks 1–3, retrieves `±5 ppm` (`±10 ppm` fallback) from `coltondowning/natural-product-structure-library-full`, Stage-1 Head-1 prefilter (`Top-60`, `100%` recall) -> Stage-2 `2-Fold DreaMS` `512-d` Cosine -> injects up to 8 new tautomer-deduped NPs into Ranks 4–11 (`13.3s` smoke!).

### Recent Submission Ledger (Last 9 Submissions):
- `V15-E` (`59457670`) `0.518` — `sum_lam=2.25` + unlocked R1 (`F5` R1 destruction) + UltraMS dilution
- `V15-F` (`59464625`) `0.521` — `DreaMS` F0 solo unlocked R1 (`+0.003` over `+UltraMS` -> **DROP UltraMS!**)
- `V16-A` (`59476567`) `0.523` — `V15-B` + `FUSE_KEEP1` + `sum_lam=1.00` + `DreaMS` F0
- `V16-B` (`59476186`) `0.525` — `nobg` + `7P H1N1 KEEP1` + `DreaMS` F0
- `V17-A` (`59490976`) `0.525` — Clean `nobg` (zero `bgunshui`, zero `saner`, zero `UltraMS`) + `F1/F3/F7` + 2-Fold `DreaMS` Cos (**CLEAN-ROOM HEDGE BASE!**)
- **`V18-A` (`59500196`) `0.531`** — **NEW PB (`+0.006`)**: `sanpier 0.531` POS + 2-Fold `DreaMS` NEG-only (`w_neg=0.28`)
- **`V18-B` (`59516229`) `0.531`** — Tied PB: `V18-A` + 5-Voter `Arm 'a'` (`ICE`-blind)
- **`V18-C` (`59532887`) SCORING** — `V18-B` + 7/7 Unanimous `Arm 'b'` (`ICE`-covered)
- **`V18-D` (`59532891`) SCORING** — `V18-C` + Weak-Only 477k COCONUT 2.0 Rescue

---

## 4. Hard Mathematical Proofs (Offline `val396` Verifier — ZERO Guesswork!)

We built a fast (~2 min on Colab T4, **5s once cached!**) exact offline verification bench on **396 real `V66AG` molecules** (`246 timsNP` real Enveda natural products + `150 Fold0`, `76 NEG`) using **exact RDKit `2026.03.3` metric key + `gl_fuse` + 2,000-resample paired bootstrap**:
- **Kaggle Cache Dataset:** `rohanalexbimal/casmi26-offline-val396-cache-v1` (contains `val_truth.json`, `e004_candidate_inputs.json`, `ice_out.json`, `gl_out.json`, `val_fiora_modB.json`, `eng/pc/vt/p5tail`, `val_test.parquet`, `gl_fuse.py`, `offline_verifier_onecell.py`, `offline_verifier_phase2.py`).
- **Google Drive Permanent Score Caches (`/content/drive/MyDrive/casmi26_offline_val/`):**
  - `jnliang_val396_scores_v1.pt` — ALL `V10, V9, CP, V11` scores for all 396 mols (**0.3s instant load!**).
  - `dreams_2fold_phase2_v1.pt` — ALL 2-Fold `DreaMS` Pure Cosine + `512-d` spec embeddings + `4096-d` Head-1 FP probs for all 396 mols (**0.3s instant load!**).
- **Phase 2 Log:** [offline_verifier_phase2_log.txt](file:///C:/Users/alexe/Desktop/Enveda%20CASMI%202026%20-%20Molecule%20ID%20From%20Mass%20Spectra/offline_verifier_phase2_log.txt).

### Proven WINS (KEEP):
1. **MRR@25 Error Budget (`val396`):** `FUSE_KEEP1` Same-FM R2–25 is only **`9.4%`** of lost MRR! **`60.4%`** is Unlocked Same-FM Rank-1 Flips (`70/92` errors) and **`22.4%`** (`27.6%` on `timsNP`) is Missing-Structure Retrieval!
2. **`DreaMS` 2-Fold Pure Cosine on `NEG / ICE`-blind (`w_neg=0.28`):** **`NEG_76 +0.00451 (3W/0L, P=0.96)`**, beats `Comb`, `FIORA`, and `UltraMS`, 100% immune to cross-formula z-score bug `F1`. Zero-leak `cv_1000` (837 mols): **2-Fold SOLO `ALL=0.6299 (R@1=49.34%), timsNP=0.5389, F0pos=0.6921 (+0.0174 vs F0), F0neg=0.6280`**.
3. **`V18-B` 5-Voter `Arm 'a'` vs `sanpier 0.531` 4-Voter:** **`ALL +0.00423 (P=0.99, 6W/1L, R1:3W/0L)`**, **`NEG_76 +0.02205 (P=0.99)`** — `DreaMS` vetoed 4 false positives!
4. **`V18-C` `Arm 'b'` 7/7 Unanimous (`c_rk<=3, minZ>=0.02, fused>0`):** **`timsNP +0.01491 (7W/0L = 100.0%, P=1.00!)`** — `DreaMS` vetoed 3/4 `timsNP` losses while keeping 100% of `c_rk<=3` wins! *(Note: `Fold0` in `val396` lacks `library_max` and is ~93% library-hit -> always evaluate Rank-1 swaps primarily on `timsNP` and ALWAYS keep `C2_LIB_GUARD=0.825` on test!)*
5. **`V18-D` 477k COCONUT 2.0 Outside Check (`coltondowning`):**
   - `timsNP` coverage: **`245/246 = 99.6%`** (`243/246 = 98.8%` within `±5 ppm`).
   - Exact bit alignment vs `DreaMS` Head-1: **`Morgan2048 = 100.0%` (`bitorder='big', drop_first=False`)** and **`MACCS166 = 100.0%` (`bitorder='big', drop_first=True`)**!
   - Stage-1 Head-1 Pre-filter (`Top-80`) Recall: **`243/243 = 100.0%`!**
   - Stage-2 Blind Rescue (`2-Fold DreaMS` `512-d` Cosine ALONE): **`MRR = 0.5066 | R@1 = 32.1% | R@3 = 63.8% | R@5 = 73.2% | R@7 = 77.2% | R@10 = 81.7%`!**

### Proven DEAD ENDS & REJECTIONS (NEVER RETRY!):
- **NEVER put `DreaMS` on `ICE+GL`-covered POS same-FM Step-6 reranking (`w_pos = 0.00`!):** Vanilla `GLACIER` SOLO (`0.7252`) beats `DreaMS` (`0.5387`) by `+0.1865` on POS isomers; even `w_pos=0.10` hurt `timsNP` (`0W/4L, P=0.00`). Use `DreaMS` on POS ONLY as an `Arm 'b'` voter/veto or COCONUT retriever!
- **NEVER use `CrossFM_R2-25` on top of `V18-B`:** Phase-2 Check 1C proved `-0.00006` to `-0.00028` (`P=0.29–0.47`, hurts `timsNP`).
- **NEVER use naive unsupervised In-Test Spectral Networking Tanimoto reranking:** Phase-2 Check 3 proved all 9 configs lost (`-0.00005` to `-0.00103`, `0W/2L` to `1W/8L`) despite real analog signal (`cos>=0.85+bioShift: mean_Tani=0.509`).
- **NEVER train a Stage-2 ranker on `train.parquet` with raw PubChem/COCONUT/LOTUS/NP-likeness catalog priors** (`Why Your CV Lies` Finding 1: `+0.098` CV -> **`-0.070` LB crash!**).
- **NEVER blind-add 100–200 PubChem candidates** (`Why Your CV Lies` Finding 4: **`-0.060` LB crash!**; `V15-D` `-0.008`).
- **NEVER unlock Rank 1 in `gl_fuse.rerank_multi` with `sum_lam > 1.2`** (`V15-E 0.518`, `V15-F 0.521`).
- **DROPPED permanently:** `UltraMS` Fold 1 (lost to `DreaMS` solo by `-0.003` + provenance risk), `GLACIER` fine-tune (`colab_05` degraded `0.725->0.704`), `FIORA` on Pos or on 7P, `Model C`, `DreamsFP D2`, `DreaMS` Fold 2 without fixing `F2`.

---

## 5. Exact Asset & File Map

- **Workspace Root:** `C:\Users\alexe\Desktop\Enveda CASMI 2026 - Molecule ID From Mass Spectra\`
  - Key notebooks: `45_casmi26_v17a_nobg_7p_h1n1_dreams2fold.ipynb` (clean `nobg` anchor), `46_casmi26_v18a_...` (`0.531`), `47_casmi26_v18b_...` (`0.531`), `48_casmi26_v18c_...` (scoring `59532887`), `49_casmi26_v18d_...` (scoring `59532891`), `colab_08_dreams_dualhead.ipynb` (Fold 0 & 1 trainer).
  - Offline verifiers: `offline_verifier_onecell.py`, `offline_verifier_phase2.py`, `offline_verifier_phase2_log.txt`.
  - Knowledge base: `CASMI26_KNOWLEDGE_BASE.md` (35 KB — full 43-sub ledger, `F1`–`F9`, compliance matrix).
- **Previous Session Scratch (builder scripts & audits):** `C:\Users\alexe\.gemini\antigravity-cli\brain\2836b843-aeec-4681-a8c8-7911459746f1\scratch\` (`build_v18c.py`, `build_v18d.py`, `kaggle_push_v18c/`, `kaggle_push_v18d/`, `offline_val396_pkg/`, `forensic_audit_v16.md`, `audit_0531/`, `audit_cv_lies/`).
- **Google Drive Paths (Colab):**
  - `/content/drive/MyDrive/casmi26_modelA/kaggle.json` (Kaggle API creds) + `/cv/` (exact zero-leak `cv_1000` 837-mol benchmark!).
  - `/content/drive/MyDrive/casmi26_dreams_dh/ckpts/best_dreams_fold{0,1}.pt` (316 MB each) + `export/kaggle_pkg/dreams_infer.py` + cached 816 MB training pack (from `colab_07`/`colab_08`: **553,276 spectra, 342,108 mols**!).
  - `/content/drive/MyDrive/casmi26_offline_val/{jnliang_val396_scores_v1.pt, dreams_2fold_phase2_v1.pt}` (instant 0.3s load!).
- **Our Private Kaggle Datasets:**
  - `rohanalexbimal/casmi26-dreams-dualhead-v1` (`best_dreams_fold{0,1}.pt` + `dreams_infer.py`, LIVE).
  - `rohanalexbimal/casmi26-offline-val396-cache-v1` (all 396 real `V66AG` cached files + verifiers, LIVE).
  - `rohanalexbimal/casmi26-modela-isomerformer-v1`, `casmi26-modelb-fiora-casmi26-v2`, `casmi26-modeld-flare-jestr-v1`.

---

## 6. Highest-ROI Next Moves (Afternoon Dec 8 -> Gold `0.544+` by Dec 15)

1. **RIGHT NOW (Afternoon Dec 8, 0 LB slots — while `V18-C` & `V18-D` score until ~8:30 PM IST):**
   - **Scan Kaggle for fresh Dec 6–8 public scorers/discussions/datasets** (especially **`hjyact/casmi26-timstof-iceberg`** — timsTOF-fine-tuned `ICEBERG`! Remember Enveda hidden test is timsTOF — benchmark it on `val396` against vanilla `ice_out.json`!). If `timstof-iceberg` beats or complements vanilla `ICEBERG` on `timsNP` (`P >= 0.95`), it upgrades **ALL 75% POS molecules** (Step 6 + `Arm 'b'`)!
   - **Evaluate ONE truly orthogonal Colab L4 training run (~15–20 credits):**
     - **Option A — `MIST` (`mist_msg_aug.ckpt`, Chemical-Formula Set Transformer, host-approved!):** Available on Kaggle (`ahmedberatozer/casmi26-mist-msg-v1` / `asifmuddin/frigid-checkpoints-casmi2026`). Completely different architecture from peak-m/z `DreaMS` and MAGMA-GNN `V10/V9/CP/V11`! Works on BOTH Pos & Neg, gives a **true 8th orthogonal voter** for `Arm 'a'`/`Arm 'b'` AND a massive boost to COCONUT rescue!
     - **Option B — `DreaMS-NegSpec v2`:** Rebuild training pack fixing **`F2` adduct bug** (`[M+CH2O2-H]-` = ~16% of Neg spectra currently mapped to `UNK`, `[2M+Na]+` mis-mapped to `[M+Na]+`) + 2× Neg/timsTOF upsampling.
2. **TONIGHT (~8:30 PM IST, Dec 8 Slots 4 & 5/5):**
   - Check `V18-C` (`59532887`) & `V18-D` (`59532891`) scores and execute the Section 2 Decision Matrix!
   - If `V18-D` wins on LB -> immediately build **`V18-E`**: score Top-15 COCONUT rescues with **`V10+V9+CP+V11+ICE/GL+DreaMS`** (multi-paradigm reranking of rescued NPs!) + check `-0.000548 Da` Pos shift!
3. **Dec 9–11 (Big Structural Push to `0.544+` Gold):**
   - Integrate `MIST` and/or `timsTOF-ICEBERG` (ONLY if proven `P >= 0.95` on `val396`!).
   - Build a **Prior-Free Leak-Free Stage-2 Calibrated Meta-Ranker** (strictly spectral/physical features + `lib_max` + margins + agreement counts, **ZERO raw catalog priors!**) evaluated on held-out `timsNP`.
4. **Dec 12–14 (MANDATORY Final Dual-Slot Lock):**
   - **Final Slot 1:** Max-Power LB Champion (`0.544+`).
   - **Final Slot 2 (100% Clean-Room Compliance Hedge):** Zero `bgunshui`, zero `sanpier/catalogue-experiment-saner`, zero `UltraMS`, AND **replace/ablate `analog_ranker3.txt`** (`765140` provenance question) while keeping all our proven `V18-C/D/E` wins!

---

## 7. Non-Negotiable Operating Rules & User Preferences

1. **Math First, LB Second:** NEVER push an unverified idea onto LB. Always prove it offline on `val396` (using cached `jnliang` + `DreaMS` scores!) with paired bootstrap `P(>0)` BEFORE spending a Kaggle submission slot.
2. **Strict 1-Variable Discipline:** Test ONE cleanly isolated variable per LB submission against the confirmed PB so we always know the exact causal LB delta.
3. **Mandatory Pre-Submit Gate-1 Checklist:**
   - AST-check (and pyflakes-check) all code cells; notebook size `< 980 KB` (Kaggle 1 MB limit).
   - Always `meta.pop("id_no", None)` when cloning `kernel-metadata.json` to avoid `403 Forbidden`.
   - Run full Kaggle smoke (`kaggle kernels push`), inspect live audit JSONs (`download_notebook_output` — NEVER download 500 MB parquets via `kaggle kernels output`!), verify `errors == 0`, `n_folds == 2`, `n_nan == 0`, `cos_r1 > cos_rest`, dry-run fired cleanly, AND always check exact `current_version_number` via `get_notebook_info` (never assume `1` — e.g. `V18-D` was `v5`!).
4. **Colab Frictionless UX:** Package any Colab verification script into `rohanalexbimal/casmi26-offline-val396-cache-v1` and give the user a short, pasteable runner cell (keep `| tee` on the SAME line!).
5. **Communication Style:** Concise, brutally honest with exact numbers and failure modes, zero cheerleading, clickable `file:///` forward-slash links.
