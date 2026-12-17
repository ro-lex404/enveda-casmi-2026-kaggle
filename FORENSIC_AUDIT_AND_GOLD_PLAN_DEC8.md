# Enveda CASMI 2026 — Forensic Bug Audit, 69% Private-LB Risk Analysis & Final 6.7-Day Master Plan (Dec 8, 2026)

> **Context:** PB `0.531` (`V18-A/B`) | Gold `#20 = 0.546` (`+0.015` gap) | Deadline: Dec 15 05:30 AM IST (~6.7 days) | Compute: ~240 Colab credits + ~22h Kaggle T4x2 | Public LB = ~31% (~125 mols, `1` flip = `±0.004`), **Private LB = ~69% (~275 mols)**.

---

## 1. Forensic Bug & Risk Audit of Everything Built So Far

### A. Why Our Offline Benchmark (`val396`) Has Been Quietly Misleading Us (2 Structural Leaks)
1. **[CRITICAL] In-Sample `jnliang` Leakage in `val396`:**
   - `jnliang`'s Dec 7 training-code release (`jnliang/casmi26-scorers-training-code`) confirms `final_v10`, `final_v9`, `final_crossphys`, `final_v11`, and `v7_g_xinst_final` were refitted on **100% of `train.parquet`** — which INCLUDES both `enveda-np-examples` (`timsNP`) and `Fold0`.
   - Our Drive cache `jnliang_val396_scores_v1.pt` cached those **`final_*.pt`** checkpoints, whereas `ICEBERG`, `GLACIER`, `DreaMS 2F`, and `Model B v2` are **strictly out-of-sample** on `val396`.
   - **Impact:** Every `val396` sweep and ensemble weight test has **artificially inflated `V10/V9/CP/V11`** and **under-weighted `DreaMS / ICEBERG / GLACIER`**. Any Stage-2 meta-ranker fit on `jnliang_val396_scores_v1.pt` will severely over-trust `V10..V11` on hidden Private LB.
   - **Fix:** Re-cache `val396` using `jnliang`'s published Murcko-disjoint **`best_validation_*.pt`** checkpoints (~5 min on Colab L4) before doing ANY further weight/ranker/swap tuning.
2. **[HIGH] `val396` Distribution Mismatch vs Hidden Test (`0.884` Offline vs `0.531` LB):**
   - `196/396` (`49.5%`) of `val396` are exact spectral library hits (`Fold0 Base MRR = 0.927`), yet `val396` did **not** export `library_max` (`frozen_candidate_evidence.parquet`), so `C2_LIB_GUARD = 0.825` was NEVER tested offline.
   - Under exact RDKit `2026.03.3` metric keys, **`395/396` (`99.75%`)** of `val396` already contain the true molecule in `V66AG` Top-25 (only **1** missing molecule: `val_tnp_0044`, vs ~37–41% missing on real hidden test).
   - `val396` has only **`16` real `timsNP` NEG molecules** (`60/76` of `NEG_76` are `Fold0` library hits).

---

### B. `V18-C` Audit (`48_casmi26_v18c_san0531_dreams_armab_7unanim.ipynb`, Ref `59532887`, Scoring Now)
1. **[HIGH] `Arm 'b'` fires INSIDE `_weak_group` (Structurally Inverted!) + Stale Score Mismatch:**
   - Cell 39 (`STRAT`) reverts `_weak_group` (`~270/400 = 67.5%` of hidden test, where `ishankarnick` proved Ranks 2–25 hold `~0.001` total LB — answer is at R1 or missing) back to `submission_pre_overlay.csv`.
   - Cell 41 (`Arm 'b'`) only checks `lib_max < 0.825` — **it has NO `if mid in _weak_group: continue` exclusion!** Thus weak molecules compete directly for `C2_CAP_B = 12` Rank-1 swaps, risking `-0.50` MRR (`-0.004` Public LB) for every true R1 knocked to R2 with near-zero R2–3 upside.
   - Worse, `_ice_out`/`_gl_out` were computed on post-overlay `_ranked[:25]`, not `pre_overlay[:25]`, so scores on STRAT-reverted lists are partially stale/misaligned.
2. **[HIGH] `C2_LIB_GUARD = 0.825` does NOT protect `apex_extlib` (GNPS/MassBank) Rank-1 hits:**
   - `_c2_libmax` only reads internal `train.parquet` `library_max`. External GNPS/MassBank matches (detected in Cell 38 via `r1(submission_pre_apex_extlib.csv) != r1(submission_pre_uniq.csv)`) can be overwritten by `Arm 'a'` or `Arm 'b'`.
3. **[HIGH] Post-hoc Threshold Overfit & Wide Small-N Confidence Intervals:**
   - `C2_B_MIN_AGREED = 0.02` sits `0.002` below `#13` (`val_tnp_0084, minZ=+0.022, WIN`) to exclude `#14` (`minZ=+0.008, LOSS`).
   - Exact Clopper-Pearson 95% CIs (unadjusted for ~40-config sweep): `timsNP` `7W/0L` -> `[0.590, 1.000]`; `ALL_396` (`c_rk<=3, minZ>=0.02`) `7W/2L` -> **`[0.400, 0.972]`** (`p = 0.090`).
   - If `_weak_group` leaks into `Arm 'b'` and lowers precision to `0.45–0.60`, there is a **`19–26%` chance Public LB looks positive while Private LB goes negative** (classic 31%/69% shake-up trap).
4. **[HIGH] Timeout / Wasted Compute Risk in Cell 37 & Unisolated Arms in Cell 41:**
   - Cell 37 dropped `V17-A`'s `F3` weak-skip (wasting ~35–45% compute scoring weak mols before `STRAT` overwrites them), has zero time guard in V10/V9/CP/V11/DreaMS, and expands 2-Fold DreaMS to ALL molecules with single-threaded RDKit featurization.
   - Cell 41 wraps `Arm 'a'` and `Arm 'b'` in one `try` block: any exception/deadline hit in `Arm 'b'` wipes out `Arm 'a'` too.
5. **[MED] Cross-formula Z-scoring in `_c2_z(L, d)`** (Cell 41 L75–84) normalizes across all 25 multi-formula candidates instead of within `same + [lead]`, distorting `minZ` and `fused` across molecules.
6. **[MED] NEG fallback weight bug** (Cell 37 L1003–1005): if DreaMS is empty for a molecule, `sum_lam` drops to `0.72` instead of reverting to `1.00`.
7. **[HIGH — Compliance]** Forking `sanpier_0531` re-attached `bgunshui` and `sanpier/catalogue-experiment-saner` (must be stripped in Final Slot 2 Clean-Room Hedge, along with `analog_ranker3.txt`).

---

### C. `V18-D` Audit (`49_casmi26_v18d_weak_coconut477k_rescue.ipynb`, Ref `59532891`, Scoring Now)
- **Verified Bug-Free:** `ADDUCT_DELTA` signs/magnitudes (`<3e-6 Da` exact; Pos `-0.000548 Da` already matches hidden test per host `748882`), `bitorder='big'` + Head-1 FP slices (`100%` exact), and `dm_embs` Fold 0/1 alignment are all verified clean.
- **Expected Value Math (Why `V18-D` is a Strictly Convex, Low-Shakeup Bet despite Zero `val396` Direct Validation):**
  - Locking Ranks 1–3 caps worst-case downside at **`-0.0005` to `-0.0010`** (since R2–25 in `_weak_group` hold `~0.001` total LB).
  - Rank-shift tax (`r_c -> 3 + r_c`) reduces blind COCONUT MRR from `0.5066` to `0.1566` (`R@8 ≈ 78.7%`). On real hidden test:
    - **Bear** (`2%` of all mols weak+missing+in-COCONUT, `α=0.50` dense-pool recall): **`+0.0011`**
    - **Base** (`6%` of all mols, `α=0.60`): **`+0.0051`** (`Private SNR = 2.8`)
    - **Bull** (`14%` of all mols, `α=0.75`): **`+0.0159`** (`Private SNR = 4.8`)
- **3 Real Bugs Found in Cell 42 (MUST Fix in `V18-E`):**
  1. **[CRITICAL] Hard 9.0h Timeout Hazard:** Zero internal deadline guard inside Cell 42's 3 loops, AND calls uncapped `TautomerEnumerator().Canonicalize()` (`maxTautomers=1000`) ~30–40k times on COCONUT polyphenols (frequently stalls 0.1–2.0s/mol -> can burn 5–15+ min and risk a 9h hard kill!).
  2. **[CRITICAL] Zero Confidence Gating:** Unconditionally stuffs 8 COCONUT molecules into Ranks 4–11 of EVERY weak molecule regardless of cosine score (hurts Class-3 novel NPs absent from COCONUT and can demote a strong V66AG R4–10 hit).
  3. **[HIGH] `len(L) < 3` Skips Rescue (Cell 42 L221):** Weak molecules where V66AG found only 1–2 candidates (the molecules needing rescue MOST!) are skipped completely! Also minor salt-desalting mismatch between `featurize_molecule_fp_desc` and `_tkey`, and dead `±10 ppm` fallback (`if len(ix) == 0` almost never triggers in a 477k DB).

---

### D. `colab_08_dreams_dualhead.ipynb` Audit (Exact Bugs in Our 2-Fold DreaMS Model)
1. **[CRITICAL] Asymmetric Split Bug (Exact cause of Fold 1 `0.6082` vs Fold 0 `0.6257`, `-0.0175`):**
   - `cv_1000_val_keys.json` only excluded 837 mols, and `colab_07` skipped `if FOLD_ID != 0`, so **Fold 0 trained on 99.5% of `train.parquet` (`2,161 steps/ep`, `553k` specs/ep)**.
   - Fold 1 loaded the Fold 0 pack AND masked all 55,514 `fold_identity == 1` structures -> **`1,808 steps/ep` (`-16.3%` less data & steps, still climbing at Ep 14)**. Fold 1's training set is a strict 80% subset of Fold 0's!
2. **[HIGH] `F2` Adduct Bugs + Direct Train/Infer Mismatch:**
   - `[M+CH2O2-H]-` (~16% of NEG spectra!) maps to `0 (UNK)` in both train and infer.
   - `[2M+Na]+` silently mis-maps to monomer `[M+Na]+ (id=2)`.
   - `[M-H2O+H]+` and `[M-H2O-H]-` mapped to `0 (UNK)` in training/eval, yet V18-C Kaggle inference remaps them to `id=5/14` (**direct train/infer mismatch on water-loss adducts!**).
3. **[HIGH] Eval Script Bug (Cell 5 L38):** Added raw un-normalized `dreams_comb` + `modelA_comb`, causing the fake `0.6747 -> 0.6479` drop in the Fold 1 log.
4. **[MED] Minor Training Gaps:** FP-only molecule tower (no 2D GINE graph -> regioisomer hash collisions), stale `FP_PRIOR` / unmasked `MOL_HARD` negatives for `FOLD_ID >= 1`, fragile `parse_ce_ev`, missing `mz<=2000 / len>=3` filter in `eval_dreams_cv1000`.

---

## 2. 31% Public LB vs 69% Private LB Shake-Up Matrix

| Tier | Component / Move | Private-LB Generalization | Rule |
|---|---|---|---|
| **Tier 1: Broad-Coverage, Noiseproof** | `DreaMS` NEG Step-6 (`w=0.28`, `KEEP1`) | Rock solid (~100 NEG mols, zero catalog priors) | **KEEP & UPGRADE (`DreaMS v2`)** |
| | Zero-Leak `timsTOF-ICEBERG` `inten.pt` + `E_excl` + Rank Cosine | Covers **~75% ALL POS**; attacks Orbitrap→timsTOF shift | **#1 TRAINING PRIORITY** |
| | Bug-Fixed `DreaMS v2` (`F2` fix + 1.5M specs + 2D GINE + `F0+F1+Full`) | Covers **100%** (NEG + `Arm a/b` + COCONUT) | **#2 TRAINING PRIORITY** |
| | Confidence-Gated Multi-Paradigm Weak COCONUT+OpenNP (`V18-E`) | Distributed across ~270 weak mols, bounded downside (`≤ -0.001`) | **HIGHEST-ROI ZERO-CREDIT FIX** |
| | Prior-Free Leak-Free Calibrated Meta-Ranker (Plackett-Luce + COSMIC Gate) | Smooth test-size-invariant `P(Rank-1)` across **100% of mols** | **REPLACES BRITTLE `cap=12/15` HEURISTICS** |
| **Tier 2: Tactical (Guard Strictly)** | `Arm 'a'` 5-Voter ICE-blind (`cap=15`, `lib_max<0.825` + `apex_extlib` guard) | Moderate variance (~4–5 Pub / ~10 Priv mols); 5v strictly safer than 4v | **KEEP 5v, NEVER tune cap on LB** |
| | `Arm 'b'` 7/7 Unanimous **STRICTLY NON-WEAK** (`m not in _weak_group`, `lib<0.825`, `apex_extlib` protected) | Only positive EV on non-weak dual-pol / extlib-shifted POS mols | **FIX `_weak_group` BUG BEFORE KEEPING** |
| **Tier 3: High-Shakeup Traps** | Current `V18-C` `Arm 'b'` firing inside `_weak_group` + post-hoc `minZ=0.02` | `19–26%` risk of `Pub > 0` & `Priv < 0` | **FIX OR DROP** |
| | Tuning swap caps / margins / weights on 125-mol Public LB (`±0.004` = 1 flip) | Winner's curse on 31% Public -> collapse on 69% Private | **HARD BAN** |
| | Raw catalog priors (COCONUT/PubChem popularity) or ordinal tie ranks in GBDT | Proven `-0.070` LB crash (`Why Your CV Lies` F1/F2) | **PERMANENT BAN** |

---

## 3. Noiseproof Final 6.7-Day Master Plan (Budget: ~95–130 of ~240 Colab Credits)

### Step 0 — Stop Flying Blind (Today Dec 8 Afternoon, ~2–3 Colab Credits, 0 LB Slots)
1. **Rebuild Zero-Leak Validation Bench (`val396_clean` + `cv_1000`):**
   - Re-score `val396` with **`jnliang`'s Murcko-disjoint `best_validation_*.pt`** (NOT `final_*.pt`!), export `library_max` + `_weak_group` flags, and add a **synthetic `_weak_group` stress test** (delete truth from R2–25 on 100 mols) + **dense-pool (`>=100` cands) COCONUT outside check**.
   - Use **`cv_1000` (`837` strictly structure-disjoint queries: `219 timsNP`, `329 F0pos`, `289 F0neg`)** as the **PRIMARY** gate for every new trained model (zero library hits, zero catalog priors, 18× larger NEG sample than `val396 timsNP`!).
2. **Two Free Zero-Shot Model Probes (in the same Colab run):**
   - **Audit `hjyact/casmi26-timstof-iceberg`** (`ice_ft.py`): check compliance & whether `enveda-np-examples` leaked into `tims_ft2/ft3`.
   - **Benchmark Official `MIST` (`mist_msg_aug.ckpt` + CSI:FingerID Modified Platt)** on `cv_1000` + `val396_clean`: measure polarity coverage, runtime/mol, and orthogonal gain on `timsNP` & COCONUT outside check.

### Step 1 — React to Tonight's `V18-C` & `V18-D` Scores (~8:30 PM IST, Dec 8 Slots 4–5/5)
- **Build `V18-E` (0 Colab credits, Fixes ALL Critical Bugs in `V18-C` & `V18-D`):**
  1. Restore `F3` weak-skip in Cell 37 (~45 min T4 saved -> eliminates timeout risk!) + per-arm isolation in Cell 41.
  2. Fix `Arm 'b'`: add **`if mid in _weak_group: continue`** + **`apex_extlib` R1 guard** + within-formula `_c2_z`.
  3. Upgrade Cell 42 COCONUT Rescue: add internal deadline guard + `maxTautomers=64` cap, fix `len(L) < 3` skip & salt desalting, add **confidence gate** + **multi-paradigm Stage-2 reranking (`V10+V9+CP+V11+DreaMS`, + `ICE/GL` on top-8)** over 477k COCONUT 2.0 + `keithtyser` 414k Open-NP/LOTUS (checking `0` and `-0.000548 Da`).
  4. **Offline Gate:** Must lift blind Outside-Check MRR@10 on `timsNP` from `0.5066 -> >= 0.62+` (including dense `>=100`-cand pools) with `0` in-pool R1–2 regressions!

### Step 2 — High-ROI Colab L4 Training Wave 1 (Dec 9–10, ~70 Credits, Broad Coverage)
1. **Training Run #1 — Zero-Leak 2-Seed `timsTOF-ICEBERG` `inten.pt` + `E_excl` / Rank Cosine (~20 cr, L4 ~10h):**
   - Freeze `msg_all/gen.pt`, fine-tune `inten.pt` on real competition timsTOF spectra (**Seed 1 strictly excluding `cv_1000` + `enveda-np-examples`**; Seed 2 full timsTOF + `Enveda-180` + `-0.000548 Da` Pos aug).
   - **Free Inference Hack:** Reuse the *exact same* `gen.pt` DAGs on Kaggle T4 -> running BOTH `msg_all/inten.pt` + `timsTOF/inten.pt` adds only **+2–4 min**! Extract **Diagnostic-Peak Exclusivity (`E_excl`)**, **Rank/Sqrt Cosine**, and **Neutral-Loss Cosine** from the same predicted spectra (+60s).
   - **Coverage:** ~75% of test molecules | **Expected Gain:** `+0.005 to +0.010` (Public & Private).
2. **Training Run #2 — Bug-Fixed `DreaMS v2` (`F0 + F1 + Full` Refit, ~50 cr, L4 ~24h):**
   - Fix `F2` (`[M+CH2O2-H]-`, `[2M+Na]+`, `[M-H2O+H]+` train/infer parity), fix symmetric K-fold split bug + `FP_PRIOR` + `parse_ce_ev`.
   - Scale clean pack `553k -> ~1.5M` specs (`train.parquet` + `ExtClean` + `Enveda-180 not-in-train` 14.5k timsTOF) with 2× NEG / 3× timsTOF upsampling.
   - Add **zero-init gated 4-layer 2D GINE graph tower** (`~1.9M` params) to break FP regioisomer hash collisions.
   - Ship 3-ckpt `[F0 + F1 + Full]` (`~25s` T4!).
   - **Coverage:** 100% of test molecules | **Expected Gain:** `+0.004 to +0.008` (Public & Private).

### Step 3 — High-ROI Colab L4 Training Wave 2 & Smooth Calibration (Dec 11–12, ~38–48 Credits)
1. **Training Run #3 (Conditional, ~30–40 cr):**
   - **Branch A (`V10-ExtTims`, Default Preferred, ~30 cr, Low-Med risk):** Run `jnliang`'s CC0 `train_v10_fwdfrag.py` augmented with `Enveda-180 not-in-train` (14.5k timsTOF) + `ExtClean` + `-0.000548 Da` Pos aug (CV + Full refit, 100% Pos+Neg, ~2m T4).
   - **Branch B (`MIST-FT`, ~40 cr):** ONLY if Step 0 zero-shot `MIST` proves `>= +0.003` orthogonal gain on `timsNP` AND fits `<15m` T4.
2. **Prior-Free Leak-Free Calibrated Stage-2 Meta-Ranker (~8 cr):**
   - Train strictly on **leak-free `best_validation` OOFs** (`cv_1000` + `TimNP-CV-500` + `val396_clean`) using ~25–30 pure spectral/physical features (Plackett-Luce log-posteriors, `gap_to_R1/R2`, shared tie ranks, `E_excl`, `abs_ppm_err`, `lib_max` COSMIC confidence, **ZERO raw catalog priors!**).
   - Ultra-regularized blend: CatBoost `QuerySoftMax` (`depth=3, l2=15`) + LightGBM `lambdarank` (`max_depth=3, min_child=50`) + Monotone Plackett-Luce Linear -> outputs smooth, test-size-invariant `P(Rank-1)` replacing brittle `cap=12/15` swaps.

### Step 4 — Mandatory Dual-Slot Final Lock (Dec 13–14)
- **Final Slot 1 (Max-Power Gold Champion):** Best verified combination of Moves #1–#3 + calibrated ranker (strict `< 7h` T4 runtime + zero Gate-1 errors + exact RDKit `2026.03.3` tautomer audit).
- **Final Slot 2 (100% Clean-Room Private-LB Hedge):** Zero `bgunshui`, zero `saner`, zero `UltraMS`, **clean replacement/ablation of `analog_ranker3.txt`**, broad spectral models + bounded-downside `V18-E` (zero fragile high-variance swap rules).
