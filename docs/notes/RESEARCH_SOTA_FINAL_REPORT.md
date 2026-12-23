# Enveda CASMI 2026 — Peer-Reviewed SOTA Literature Synthesis & 9-Day Winning Strategy

**Prepared for:** Enveda CASMI 2026 — Molecule ID From Mass Spectra (MRR@25 on stereo-stripped, tautomer-canonical InChIKey14)  
**Baseline:** `0.523 LB` (~Top 60–75) | **Gold #20:** `0.537` (+0.014) | **#1 LB:** `0.574` (+0.051)  
**Deadline:** Dec 14, 2026 (**9 days remaining**) | **Compute Budget:** Single Kaggle T4 (9h inference) + Colab L4/A100 training  
**Private LB Risk Profile:** 69% of test set; heavily skewed toward **Class-2** (known natural products absent from spectral libraries) and **Class-3** (novel natural products absent from PubChem/COCONUT entirely), with cross-instrument **timsTOF vs. Orbitrap/Q-TOF** domain shift.

---

## 1. Executive Verdict: Is This Field Well-Researched? Literature Transfer vs. True Novelty

### The Short, Honest Answer
**Yes — computational MS/MS metabolite identification is a deeply mature, intensely researched field (2015–2026), *and* it has two genuinely unsolved frontier cliffs.** For a **9-day deadline**, the optimal winning strategy is **~75% high-precision Literature Transfer (proven 2015–2026 mechanisms currently missing from our 0.523 stack)** + **~25% Surgical Novelty tailored to the Enveda CASMI 2026 competition geometry** (specifically differential forward-simulation regioisomer localization and post-Cell-37 transductive calibration).

What makes this distinction decisive is empirical evidence from **MassSpecGym** (Bushuiev et al., *NeurIPS 2024*) and the **2025–2026** retrieval/generation benchmarks:

| Problem Regime | Field Maturity (2026) | Peer-Reviewed SOTA Proof Point | Verdict for 9-Day Horizon |
|---|---|---|---|
| **Class-1 Cross-Instrument Library/Analog Matching** | **Solved / Mature** | Weighted Spectral Entropy & Flash Entropy Hybrid/Neutral-Loss Search (Li et al., *Nat. Methods* 2021, 2023); MS2DeepScore 2.0 cross-polarity (de Jonge et al., *Nat. Commun.* 2026); MS2Query (*Nat. Commun.* 2023). | **Pure Literature Transfer.** No need to invent; adopt proven entropy/neutral-loss/instrument-invariant scoring. |
| **Class-2 Retrieval & Isomer Disambiguation** | **Rapidly Maturing (2023–2026 breakthrough wave)** | CSI:FingerID Modified Platt & Bayesian Tree scoring (*PNAS* 2015; *Bioinformatics* 2018); MIST (*Nat. Mach. Intell.* 2023); JESTR (*Bioinformatics* 2025, ~11.8% MassSpecGym R@1); MVP (*Anal. Chem.* 2026, 35.99% mass R@1); FLARE (*bioRxiv* Jan 2026, **43.15% mass / 22.66% formula R@1**); FIORA (*Nat. Commun.* 2025); ICEBERG (*Anal. Chem.* 2024); COSMIC (*Nat. Biotechnol.* 2022). | **Mostly Literature Transfer + Surgical Engineering.** Huge verified gains sitting *unimplemented* in our 0.523 stack (Bayesian FP scoring, listwise MRR reranking, FIORA Pos+Neg, COSMIC gating, post-Cell-37 NAP). |
| **Class-3 De Novo Structure Elucidation (Strict OOD)** | **Genuine Open Frontier (Unsolved!)** | On strict MCES ≥ 10 MassSpecGym: SMILES/SELFIES Transformers, Spec2Mol, and MIST+MSNovelist ALL score **0.00% Top-1 & 0.00% Top-10 exact match**. MADGEN (*ICLR 2025*) hits **0.8–1.31% Top-1 / 1.54–1.6% Top-10**; DiffMS (*ICML 2025*) is SOTA at **2.30% Top-1 / 4.25% Top-10** (0.39 Tanimoto). | **Danger Trap if Naive; High-ROI with Surgical Novelty!** Training a SMILES generator from scratch in 9 days will yield ~0% exact match. Instead, attack the **solvable 1–2 hop Class-3 slice** via **2-step biotransformation VT + Differential Forward-Simulation Site Localization** (ModiFinder + $\Delta$-FIORA/ICEBERG) + optionally gate **pretrained DiffMS** with Generate-and-Verify *only* on low-COSMIC-confidence queries. |
| **Cross-Instrument Generalization (timsTOF ↔ Orbitrap HCD)** | **Active Frontier** | Orbitrap HCD vs. timsTOF Q-TOF CID differ fundamentally in energy deposition, ion residence time, and fragment intensity curves; raw-cosine and Orbitrap-pretrained self-supervised Transformers (like DreaMS) suffer severe intensity/positional calibration shift (directly explaining why our `DreaMS-IsomerGNN` and `DreamsFP D2` failed on held-out `timsNP`!). | **Literature Transfer + Surgical Novelty.** Use entropy/intensity-rank/neutral-loss invariance, instrument tokens + CE/intensity augmentation, and **differential $(\Delta S)$ forward matching** to cancel systematic timsTOF bias! |

### Bottom-Line Diagnosis of Our 0.523 Stack
Our 0.523 pipeline already has strong bones (711k COCONUT/PubChem pool, FPNet + Dual-Neural, 1-step VT + LightGBM analog channel, Cell 37 with ICEBERG 2.1 / GLACIER / FIORA / FraGNNet / IsomerFormer). **We do NOT need a speculative moonshot architecture to break Gold (`0.537`, +0.014) or push toward `0.55+`.** Nearly **+0.020 to +0.035 MRR@25** is locked inside **verified, formally peer-reviewed techniques from 2018–2026** that we have not yet wired into our retrieval, fusion, reranking, and VT layers—plus one genuine **surgical novelty** (Differential Forward-Simulation Regioisomer Localization) that exploits our existing Cell 37 forward simulators in a way no public replica does.

---

## 2. Theme-by-Theme Peer-Reviewed SOTA Analysis (Themes 1–6)

---

### Theme 1: Calibrated Bayesian FP Scoring, Subformula Encoders & Contrastive Class-2 Retrieval

#### Verified Literature & Benchmarks
1. **CSI:FingerID & Modified Platt Scoring** — Dührkop, K., Shen, H., Meusel, M., Rousu, J., & Böcker, S. (2015). *"Searching molecular structure databases with tandem mass spectra using CSI:FingerID."* ***PNAS***, 112(41): 12580–12585.
2. **Bayesian Tree Fingerprint Scoring** — Ludwig, M., Dührkop, K., & Böcker, S. (2018). *"Bayesian networks for mass spectrometric metabolite identification via molecular fingerprints."* ***Bioinformatics***, 34(13): i333–i340 (ISMB 2018). DOI: `10.1093/bioinformatics/bty245`.
3. **CANOPUS** — Dührkop, K., Nothias, L.-F., Fleischauer, M., Reher, R., Ludwig, M., Hoffmann, M. A., Petras, D., Gerwick, W. H., Rousu, J., Dorrestein, P. C., & Böcker, S. (2021). *"Systematic classification of unknown metabolites using high-resolution fragmentation mass spectra."* ***Nature Biotechnology***, 39: 462–471. DOI: `10.1038/s41587-020-0740-8`.
4. **MIST** — Goldman, S., Wohlwend, J., Stražar, M., Haroush, G., Xavier, R. J., & Coley, C. W. (2023). *"Annotating metabolite mass spectra with domain-inspired chemical formula transformers."* ***Nature Machine Intelligence***, 5: 965–979.
5. **MassSpecGym** — Bushuiev, R., Bushuiev, A., de Jonge, N. F., Young, A., Kretschmer, F., Samusevich, R., Heirman, J., Wang, F., Zhang, L., Dührkop, K., Ludwig, M., Haupt, N. A., Kalia, A., Brungs, C., Schmid, R., Greiner, R., Wang, B., Wishart, D. S., Liu, L.-P., Rousu, J., van der Hooft, J. J. J., Stravs, M., Böcker, S., Sivic, J., & Pluskal, T. (2024). ***NeurIPS 2024*** (Datasets & Benchmarks Track).
6. **DreaMS** — Bushuiev, R., et al. (2025). *"Deep Representations Empowering the Annotation of Mass Spectra."* ***Nature Biotechnology*** (2025).
7. **CMSSP** — Chen, Y., et al. (Oct 2024). *"Contrastive Mass Spectra-Structure Pretraining."* ***Analytical Chemistry*** (2024). (+30% top-1 accuracy on CASMI 2017; +16% top-10 on independent plant metabolomics sets like *Glycyrrhiza glabra*).
8. **JESTR** — Kalia, A., Chen, Y. Z., Krishnan, D., & Hassoun, S. (2025). *"JESTR: Joint Embedding Space Technique for Ranking Candidate Molecules."* ***Bioinformatics*** (2025; arXiv late 2024). Achieves **~11.7–11.8% Top-1** on strict MassSpecGym, substantially beating legacy SIRIUS/CFM-ID configurations via **candidate-molecule hard-negative regularization** over same-formula decoys.
9. **MVP (MultiView Projection)** — Chen, Y. Z., & Hassoun, S. (2026). *"Learning from All Views: A Multiview Contrastive Framework for Metabolite Annotation."* ***Analytical Chemistry***, 98(9) (bioRxiv Nov 2025, `10.1101/2025.11.12.688047`). MassSpecGym: **26.37% mass / 11.10% formula Rank@1** (single spectrum) → **35.99% mass / 13.96% formula Rank@1** (consensus multi-CE view).
10. **SpecBridge** — (Jan 2026, arXiv). Freezes a molecular foundation model (**ChemBERTa**) and aligns a spectral encoder into that frozen geometric latent space; yields **~20–25% relative Top-1 gain** over prior neural baselines with minimal trainable parameters.
11. **FLARE** — Chen, Y. Z., Rushing, B., & Hassoun, S. (Jan 2026). *"Fine-grained Learning for Alignment of Spectra-Molecule Representations."* ***bioRxiv***, DOI: `10.64898/2026.01.27.702086`. Replaces global-only pooling with **bidirectional peak-to-atom local alignment**, jumping to **43.15% mass-based Rank@1 and 22.66% formula-based Rank@1** on official MassSpecGym!
12. **GLMR** — (***AAAI 2026***). Two-stage contrastive pre-retrieval + generative language model reranking (>40% relative top-1 gain over single-stage baselines).

#### Core Mathematical & Algorithmic Mechanisms
* **Why Raw Cosine/Tanimoto on FPNet Fails vs. Modified Platt / Bayesian Log-Odds:**
  In **CSI:FingerID** (Dührkop et al., 2015; Ludwig et al., 2018), matching a predicted probability vector $\hat{\mathbf{p}} = (\hat{p}_1, \dots, \hat{p}_D)$ against a candidate binary fingerprint $\mathbf{b} \in \{0,1\}^D$ via unweighted cosine treats a noisy, common bit (e.g., `has_C-C`, base rate $\pi_j = 0.98$, F1 $= 0.99$) identically to a rare, ultra-informative natural-product bit (e.g., `furanocoumarin` or `indole_alkaloid`, $\pi_j = 0.005$, high precision).
  * **Calibrated Independence Log-Likelihood Ratio (Platt/Naive Bayes):**
    $$S_{\text{Bayes}}(\mathbf{b} \mid \hat{\mathbf{p}}) = \sum_{j=1}^{D} \left[ b_j \log \frac{\text{clip}(\hat{p}_j^{\text{cal}}, \epsilon, 1-\epsilon)}{\pi_j} + (1 - b_j) \log \frac{1 - \text{clip}(\hat{p}_j^{\text{cal}}, \epsilon, 1-\epsilon)}{1 - \pi_j} \right]$$
  * **CSI:FingerID Modified Platt Score** (Dührkop et al., 2015; benchmarked as "the score to beat" in Ludwig et al., 2018) explicitly incorporates each bit's out-of-fold empirical **sensitivity** ($\text{sens}_j$) and **specificity** ($\text{spec}_j$) so unreliable FPNet bits cannot dominate the sum:
    $$S_{\text{MP}}(\mathbf{b}, \hat{\mathbf{p}}) = \sum_{j:\, b_j=1, \hat{p}_j \ge 0.5} \left[\alpha \log \hat{p}_j + \beta \log \text{sens}_j\right] + \sum_{j:\, b_j=1, \hat{p}_j < 0.5} \gamma \log(1 - \text{sens}_j) + \sum_{j:\, b_j=0, \hat{p}_j \ge 0.5} \delta \log(1 - \text{spec}_j) + \dots$$
  * **Ludwig et al. (2018) Tree-Structured Bayesian Network (Chow-Liu Tree):** Estimates a maximum-spanning tree over correlated fingerprint bits using mutual information $I(b_j; b_k)$ on the chemical database, replacing independent $P(b_j)$ with conditional $P(b_j \mid b_{\text{pa}(j)})$. This eliminates double-counting of redundant ring/chain substructure bits and gave the single cleanest probabilistic jump over Modified Platt in SIRIUS!
* **Why MIST & FLARE Beat Raw m/z FPNet:**
  * **MIST** annotates every MS2 peak with its chemical subformula vector $\mathbf{f}_i \in \mathbb{Z}_{\ge 0}^{|E|}$ and passes **pairwise neutral-loss differences** $(\mathbf{f}_i - \mathbf{f}_j)$ into Transformer attention biases. The encoder no longer has to memorize exact mass arithmetic ($162.0528 = \text{C}_6\text{H}_{10}\text{O}_5$) from scratch and generalizes far better across instruments.
  * **JESTR** adds **same-formula hard-negative candidate regularization** directly inside the contrastive batch so the embedding learns *regioisomer* separation rather than trivial precursor-mass separation.
  * **FLARE** aligns individual MS2 fragment peaks directly against molecular graph atom/substructure nodes (local cross-modal attention), explaining its giant leap from JESTR's 11.8% to 22.66% formula-based Rank@1 on MassSpecGym!

#### Why Our 0.523 Stack Leaves Points Here & CASMI 2026 Adaptation
1. **Zero-Retraining Instant Win (2–4 hours):** We already have `FPNet A+B+fold0` OOF predictions! Fitting **per-bit Platt/temperature calibration + empirical $(\text{sens}_j, \text{spec}_j, \pi_j)$** on held-out scaffold/timsNP OOF folds and computing **Modified Platt + Bayesian Log-Odds + Chow-Liu Covariance-Deweighted FP scores** both *upstream* (for 711k retrieval recall!) and as *new Cell 37 meta-features* requires **zero GPU retraining** and runs in seconds on T4 via sparse matrix multiplication (`scipy.sparse` / PyTorch GPU matmul).
2. **Compound-Class (CANOPUS / NPClassifier) Feature Alignment:** Training a tiny MLP head on top of existing FPNet embeddings to predict **NPClassifier** (7 pathways, 70 superclasses, 672 classes) and scoring candidate KL-divergence / log-likelihood against precomputed candidate NPClassifier tags transfers CANOPUS's natural-product power directly to our 711k pool.
3. **Why DreaMS Failed on timsNP (Solved Mystery!):** DreaMS is pretrained self-supervised on predominantly Orbitrap/HCD libraries using continuous m/z positional encodings; it excels at coarse analog retrieval but overfits Orbitrap intensity profiles and lacks isomer-level supervision. Meanwhile, **SpecBridge** showed frozen molecular foundation embeddings (`ChemBERTa`) are great *targets*—if we build a new retrieval model in days 3–6, use a **MIST-style subformula + intensity-rank encoder** trained with **JESTR same-formula hard negatives** (NOT a DreaMS backbone!).

---

### Theme 2: COSMIC Confidence Gating, Listwise MRR Reranking & Diagnostic-Peak Exclusivity

#### Verified Literature & Benchmarks
1. **COSMIC** — Hoffmann, M. A., Nothias, L.-F., Ludwig, M., Fleischauer, M., Gentry, E. C., Witting, M., Dorrestein, P. C., Dührkop, K., & Böcker, S. (2022). *"High-confidence structural annotation of metabolites absent from spectral libraries."* ***Nature Biotechnology***, 40: 411–421.
2. **SetRank** — Pang, L., Xu, J., Ai, Q., Lan, Y., Cheng, X., & Wen, J. (2020). *"SetRank: Learning a Permutation-Invariant Ranking Model for Information Retrieval."* ***SIGIR 2020***.
3. **LambdaLoss Framework** — Wang, X., Li, C., Golbandi, N., Bendersky, M., & Najork, M. (2018). *"The LambdaLoss Framework for Ranking Metric Optimization."* ***CIKM 2018***.
4. **Plackett-Luce Listwise Models (ListNet / ListMLE) & Smooth ApproxMRR Surrogates** — Foundational listwise learning-to-rank formulations directly optimizing top-heavy rank distributions.

#### Core Mathematical & Algorithmic Mechanisms
* **COSMIC (Confidence Estimation Across Queries):**
  Raw candidate scores (even Bayesian FP or forward cosine scores) are **not comparable across spectra** because small molecules, sparse spectra, and crowded isomer pools produce wildly different score scales. COSMIC trains a calibrated binary classifier (SVM + Platt scaling in SIRIUS) predicting $P(\text{Rank-1 is correct} \mid \text{query features})$ using:
  1. Top-1 raw score $s_{(1)}$ and **Top-1 vs. Top-2 margin** $\Delta_{1,2} = s_{(1)} - s_{(2)}$ (and $s_{(1)} - s_{(5)}$),
  2. Candidate-pool cardinality $\log(N_{\text{cand}})$ and score distribution entropy $H(\text{softmax}(s / \tau))$,
  3. Explained MS2 peak count & explained total intensity fraction,
  4. Agreement between orthogonal models (e.g., FPNet vs. FIORA vs. ICEBERG vs. IsomerFormer).
  * **Crucial CASMI 2026 payoff:** COSMIC confidence gives us a **calibrated 3-regime gate** $(p_{\text{Class1}}, p_{\text{Class2}}, p_{\text{Class3}})$ so we can **safely inject 1-step/2-step VT and Class-3 candidates when $p_{\text{Class2}}$ is low, without EVER polluting high-confidence Class-1/2 queries!**
* **Fixing the `gl_fuse._z()` Tail Inversion Bug (Plackett-Luce / Temperature-Calibrated Log-Posterior Fusion):**
  Within-query Z-scoring $z_i = (s_i - \mu_q) / \sigma_q$ is mathematically broken for partial candidate lists and low-variance isomer sets: when $\sigma_q \to 0$ (5 near-identical isomers) or when a model scores only the top-$K$ subset, dividing by $\sigma_q$ amplifies noise and creates **rank inversion at the tail boundary**.
  * **The Proven Fix:** Convert each model $m$'s raw score $s_{q,i}^{(m)}$ into a **temperature-calibrated Plackett-Luce log-probability** over the full candidate set (with an explicit learned `missing/unscored` baseline quantile for partial lists):
    $$\log P_m(i \mid q) = \frac{s_{q,i}^{(m)}}{\tau_m} - \log \sum_{j \in \mathcal{C}_q} \exp\!\left(\frac{s_{q,j}^{(m)}}{\tau_m}\right)$$
    and fuse via **regime-gated log-linear pooling** $\sum_m w_m(\mathbf{x}_q)\,\log P_m(i \mid q)$, where $\tau_m$ is fitted globally on OOF by minimizing listwise cross-entropy / maximizing MRR@25. Strictly monotonic, bounded, invariant to per-query variance collapse, and tail-safe!
* **Directly Optimizing MRR@25 (LambdaLoss + SetRank):**
  * **Why Binary Logloss / Standard NDCG Is Suboptimal Here:** Under **MRR@25**, moving the true molecule from Rank 2 → Rank 1 gains $+0.500$, whereas moving it from Rank 10 → Rank 5 gains only $+0.100$ (5× less!), and moving from Rank 20 → Rank 15 gains $+0.017$ (30× less!). Standard binary logloss treats all positives equally; even NDCG ($\frac{1}{\log_2(r+1)}$) decays far slower than $\frac{1}{r}$!
  * **MRR-LambdaLoss** (Wang et al., *CIKM 2018*): For every pair $(i^+, j^-)$ in query $q$, weight the pairwise logistic gradient by the exact $|\Delta \text{MRR}|$:
    $$\lambda_{ij} = \frac{-\sigma}{1 + e^{\sigma(s_i - s_j)}} \cdot \left|\frac{1}{r_i} - \frac{1}{r_j}\right|$$
    (with $1/r = 0$ for $r > 25$). Even simpler and smoother in PyTorch: **ListNet / Softmax Cross-Entropy** $\mathcal{L}_{\text{CE}} = -\log \frac{\exp(s_{i^+}/\tau)}{\sum_j \exp(s_j/\tau)}$ combined with **ApproxMRR** ($\hat{r}_i = 1 + \sum_{j \ne i} \sigma\!\big(\frac{s_j - s_i}{\alpha}\big)$, $\mathcal{L}_{\text{ApproxMRR}} = -1/\hat{r}_{i^+}$) — both put maximal gradient directly on the Rank-1 vs. Rank-2 decision boundary!
  * **SetRank (Pang et al., *SIGIR 2020*):** Instead of pointwise XGBoost/CatBoost scoring each candidate $c_i$ blind to its competitors, feed the $K \times F$ matrix of **all $K$ Cell-37 candidates** (with pairwise **Tanimoto similarity** $T_{ij}$ injected as an attention bias!) into a tiny 2-layer permutation-invariant Multi-Head Self-Attention block (`d_model=64`, ~80k params, trains in 2 minutes on CPU/T4, zero overfitting with heavy dropout + 5-fold scaffold CV).
* **Surgical Novelty — Diagnostic-Peak Exclusivity & Top-10 Differential-Peak Features:**
  Among close constitutional isomers (e.g., 3'-O-methyl vs. 4'-O-methyl flavonoid), 80% of predicted fragments from ICEBERG/FIORA are *identical*! Global cosine similarity is drowned out by those shared peaks.
  * For every candidate $i \in \{1..K\}$ in Cell 37 and every observed experimental peak $p \in S_q$, define peak $p$'s **inverse-candidate-frequency (ICF)** across the top-10 competing isomers:
    $$\text{ICF}(p) = \log \frac{10 + 1}{1 + \sum_{j=1}^{10} \mathbb{I}\!\left[\hat{I}_{j}(p) > \epsilon\right]}$$
    Then compute **Exclusivity-Weighted Explained Intensity**:
    $$E_{\text{excl}}(i) = \sum_{p \in S_q} I_q(p) \cdot \hat{I}_i(p) \cdot \text{ICF}(p)$$
    and **Pairwise Margin vs. Best Competitor** on *differential peaks* where $|\hat{I}_i(p) - \hat{I}_{j^*}(p)| > \delta$. This acts like a chemist staring at the 2 diagnostic fragments that separate regioisomer A from regioisomer B!

#### CASMI 2026 Adaptation
Replacing Cell 37's pointwise Meta + `_z()` linear blend with **Plackett-Luce calibrated inputs + Intra-List Context & Diagnostic-Peak Exclusivity features + Ensembled (MRR-LambdaMART GBDT + tiny SetRank Transformer) + COSMIC regime gating** is **fast (1–2 days total, <3 min T4 inference)**, **100% leak-free**, and attacks **both** Class-2 Top-1 isomer disambiguation and safe Class-3 blending.

---

### Theme 3: Differential Forward Simulation, Modification-Site Localization & Multi-Step Biotransformation VT

#### Verified Literature & Benchmarks
1. **ModiFinder** — Shahneh, M. R. Z., Wang, M., et al. (2024). *"ModiFinder: Tandem Mass Spectral Alignment Enables Structural Modification Site Localization."* ***Journal of the American Society for Mass Spectrometry (JASMS)*** (2024; integrated in GNPS2; open-source Python package).
2. **BioTransformer 3.0** — Wishart, D. S., Tian, S., Allen, D., Oler, E., Peters, H., Lui, V. W., Gautam, V., Djoumbou-Feunang, Y., Greiner, R., & Metz, T. O. (2022). *"BioTransformer 3.0—a web server for accurately predicting metabolic transformation products."* ***Nucleic Acids Research*** (Web Server Issue 2022). DOI: `10.1093/nar/gkac313`.
3. **MINE 2.0** — Strutz, J., Shebek, K. M., Broadbelt, L. J., & Tyo, K. E. J. (2022). *"MINE 2.0: enhanced biochemical coverage for peak identification in untargeted metabolomics."* ***Bioinformatics*** (2022). DOI: `10.1093/bioinformatics/btac331` (see also *Pickaxe*, *BMC Bioinformatics* 2023).
4. **SyGMa** — Ridder, L., & Wagener, M. (2008). *"SyGMa: combining expert knowledge and empirical scoring in the prediction of metabolites."* ***ChemMedChem***, 3(5): 821–832. (Empirically probability-ranked Phase I/II SMARTS reaction rules.)
5. **RetroRules** — Duigou, T., du Lac, M., Carbonell, P., & Faulon, J.-L. (2019). *"RetroRules: a database of reaction rules for engineering biology."* ***Nucleic Acids Research***, 47(D1): D1229–D1235.
6. **MS2Query** — de Jonge, N. F., Louwen, J. R., Chekmeneva, E., Camuzeaux, S., Vermeir, F. J., Sansen, R., Huber, F., & van der Hooft, J. J. J. (2023). *"MS2Query: reliable and scalable MS2 mass spectra-based analogue search."* ***Nature Communications***, 14: 1752.

#### Core Mathematical & Algorithmic Mechanisms
* **ModiFinder (Peak-Shift Site Localization):**
  Given a known analog parent $(P, S_P)$ and an unknown modified query $(Q, S_Q)$ with mass shift $\Delta m = m_Q - m_P$:
  1. Align $S_Q$ and $S_P$ into **unshifted peak pairs** $(m_a, m_a)$ (substructures *excluding* the modification) and **shifted peak pairs** $(m_b, m_b + \Delta m)$ (substructures *containing* the modification).
  2. Map fragment peaks to substructures of parent $P$ via combinatorial bond cleavage, accumulating per-atom localization scores $L(v)$ (rewarding atoms belonging to shifted fragments and penalizing atoms belonging to unshifted fragments).
* **SURGICAL NOVELTY — Differential Forward Simulation ($\Delta$-FIORA / $\Delta$-ICEBERG) for VT Regioisomer Ranking:**
  Our 0.523 stack has something ModiFinder didn't use: **neural forward simulators (FIORA v2, ICEBERG 2.1, FraGNNet)** running inside Cell 37!
  When a VT candidate $C$ is generated by modifying a parent $P$ that has an experimental spectrum $S_P$ (from GNPS/MassBank/train or a high-confidence test-set neighbor), raw forward scoring $\text{sim}(S_Q, \hat{S}(C))$ suffers from **instrument & compound-specific forward simulation error** $\varepsilon_{\text{inst}}(P)$ (especially on timsTOF!).
  * Observe that for a local modification $P \to C$, the instrument/scaffold error is approximately shared:
    $$S_P \approx \hat{S}(P) + \varepsilon_{\text{inst}}(P), \qquad S_Q \approx \hat{S}(C) + \varepsilon_{\text{inst}}(P)$$
  * Therefore, subtracting the parent cancels $\varepsilon_{\text{inst}}(P)$!! We compute the **Differential Spectrum Agreement**:
    $$S_{\Delta}(C; P) = \text{sim}_{\text{signed}}\!\Big(\underbrace{S_Q - S_P}_{\text{observed spectral shift}},\;\; \underbrace{\hat{S}(C) - \hat{S}(P)}_{\text{predicted regioisomer shift}}\Big)$$
    plus **ModiFinder Shifted-Peak Recall**: fraction of observed shifted peaks $(m + \Delta m \in S_Q \text{ with } m \in S_P)$ predicted to shift by $\hat{S}(C)$ relative to $\hat{S}(P)$, and **Unshifted-Peak Preservation**: fraction of observed unshifted peaks preserved in $\hat{S}(C)$.
  * **Why this is huge:** For a flavonoid with 5 hydroxyls where `+CH2` (methylation) creates 5 regioisomers $C_1, \dots, C_5$, `FIORA(C_k) - FIORA(P)` predicts *exactly* which A-ring vs. B-ring retro-Diels-Alder/cleavage fragments shift by `+14.01565 Da`, canceling timsTOF transmission bias and separating the true regioisomer cleanly!
* **Upgrading 1-Step VT → Beam-Pruned 2-Step Biosynthetic VT + MS2Query-Style Parent Retrieval:**
  1. **Parent Retrieval Upgrade:** Modified cosine misses analogs whose major fragments shift; **MS2Query** proved that combining `MS2DeepScore 2.0 + Hybrid Neutral-Loss Flash Entropy + precursor Δm` dramatically improves analog-parent recall.
  2. **Natural-Product 2-Step Reaction Rules (SyGMa / BioTransformer 3.0 / RetroRules / Plant NP Biosynthesis):** Many novel Class-3 NPs are **2 enzymatic hops** from a known COCONUT/GNPS parent (e.g., `hydroxylation + O-methylation` = methoxylation `+30.0106 Da`; `O-glycosylation + malonylation` `+248.0532 Da`; `O-glycosylation + caffeoylation/coumaroylation`; `2× O-methylation` `+28.0313 Da`; `demethylation + hydroxylation`; `prenylation + cyclization/epoxidation`).
  3. **Fast Exact-Mass-Guided 2-Step Enumeration:** Never enumerate blindly ($O(R^2)$ explosion)! Precompute the table of ~150–250 valid 2-step composite mass shifts $\Delta m_{r_1, r_2} = \Delta m_{r_1} + \Delta m_{r_2}$. Only trigger a 2-step expansion for `(parent P, query Q)` when $|(m_Q - m_P) - \Delta m_{r_1, r_2}| < \text{ppm tol}$, score step-1 intermediates with fast FPNet/SyGMa probability, keep top-5 intermediates, apply $r_2$, deduplicate by tautomer-canonical InChIKey14, and pass top-15 candidates into Cell 37 + Differential Forward Scoring!

---

### Theme 4: Formula-Constrained De Novo MS/MS Generation (Class-3 Novel NPs)

#### Verified Literature & Benchmarks (Critical Reality Check!)
1. **MSNovelist** — Stravs, M. A., Dührkop, K., Böcker, S., & Zamboni, N. (2022). *"MSNovelist: de novo structure generation from mass spectra."* ***Nature Methods*** (2022). LSTM translating CSI:FingerID FP + formula → SMILES.
2. **MS2Mol** — Butler, T., et al. (2023, *ChemRxiv*, **Enveda Biosciences**). Seq2seq Transformer trained for *de novo* natural product elucidation, evaluated on *EnvedaDark* — **the competition host's own flagship line of work!**
3. **MADGEN** — Wang, Y., Chen, X., Liu, L., & Hassoun, S. (2025). *"MADGEN: Mass-Spec Attends to De Novo Molecular Generation."* ***ICLR 2025*** (`HassounLab/MADGEN`). Two-stage: contrastive scaffold retrieval + spectra-conditioned autoregressive decoration.
4. **DiffMS** — Bohde, M., Manjrekar, M., Wang, R., Ji, S., & Coley, C. W. (2025). *"DiffMS: Diffusion Generation of Molecules Conditioned on Mass Spectra."* ***ICML 2025*** (Coley Group, open-source code & pretrained checkpoints). MIST subformula encoder + formula-constrained DiGress-style discrete graph diffusion decoder pretrained on large-scale FP→structure pairs.
5. **MS-BART** — (2025, arXiv). Unified BART sequence-to-sequence pretraining mapping spectra and molecules into a shared token space.

#### Verified MassSpecGym OOD Benchmark Table (Strict MCES ≥ 10 Split)
*(Source: DiffMS ICML 2025 / AAAI 2026 MassSpecGym evaluations)*

| Model | Paradigm | Top-1 Exact Match | Top-10 Exact Match | Top-10 Tanimoto | Top-10 MCES ↓ |
|---|---|---:|---:|---:|---:|
| SMILES Transformer | Seq2Seq SMILES | 0.00% | 0.00% | 0.10 | 52.13 |
| SELFIES Transformer | Seq2Seq SELFIES | 0.00% | 0.00% | 0.13 | 26.87 |
| Spec2Mol | Seq2Seq SMILES | 0.00% | 0.00% | 0.16 | 29.40 |
| MIST + Neuraldecipher | FP → Structure | 0.00% | 0.00% | 0.16 | 31.89 |
| MIST + MSNovelist | FP + Formula → LSTM SMILES | 0.00% | 0.00% | 0.15 | 30.13 |
| **MADGEN** (*ICLR 2025*) | Scaffold Retrieval + Attention Gen | 0.80–1.31% | 1.54–1.60% | — *(RDKFP)* | 16.84 |
| **DiffMS** (*ICML 2025*) | Subformula Enc + Formula-Constrained Graph Diffusion | **2.30%** | **4.25%** | **0.39** | **14.73** |

#### Brutal Strategic Takeaway for Our 9-Day Deadline
This table just saved us **5 wasted days**:
1. **DO NOT train a SMILES/SELFIES/MSNovelist generator from scratch in 9 days.** Even well-trained sequence-to-sequence models hit **0.00% exact-match Top-10** under strict OOD splits — and Kaggle CASMI 2026 evaluates **exact InChIKey14 MRR@25** (zero partial credit for Tanimoto 0.85!).
2. **Why DiffMS & MADGEN succeed where SMILES models fail:** Hard **exact-formula heavy-atom constraints** (DiffMS fixes node atom types to the exact target formula and only denoises bond adjacency; MADGEN anchors on a retrieved Murcko core scaffold!).
3. **How to extract *real* Class-3 MRR safely in 9 days (Generate-and-Verify):**
   * **Primary Class-3 engine:** **2-step Biosynthetic VT + Differential Forward-Simulation Localization** (Theme 3). Most real "novel" plant/microbial NPs in extracts are 1–2 enzymatic modifications away from a known COCONUT/GNPS scaffold — here exact-match Top-10 is **10×–30× higher** than unconstrained *de novo*!
   * **Secondary Class-3 engine (Optional, Time-Boxed, COSMIC-Gated):** Run **pretrained open-source DiffMS** (with exact top-1/top-2 predicted formula) **only** on the bottom ~15% lowest-COSMIC-confidence queries (where neither 711k retrieval nor 2-step VT finds a high-confidence match), sample $N=30$–$50$ formula-exact graphs, deduplicate by InChIKey14, and **verify them with Cell 37 (FIORA + ICEBERG + IsomerFormer + Bayesian FPNet)** before inserting ONLY into slots #6–#25 (or higher only if Cell-37 forward cosine > threshold)! Even recovering 3–5% of deep Class-3 queries at Rank 1–5 adds `+0.003–0.006` pure Private-LB lift with **zero risk** to Class-1/2.

---

### Theme 5: Cross-Instrument Domain Adaptation (timsTOF vs. Orbitrap/Q-TOF) & Forward-Simulator Diversity

#### Verified Literature & Benchmarks
1. **Spectral Entropy Similarity** — Li, Y., Kind, T., Folz, J., Vaniya, A., Mehta, S. S., & Fiehn, O. (2021). *"Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification."* ***Nature Methods***, 18: 1524–1531. (Outperformed 42 similarity metrics; FDR < 10%; high noise/intensity-shift resilience.)
2. **Flash Entropy Search** — Li, Y., & Fiehn, O. (2023). *"Flash entropy search to query all mass spectral libraries in real time."* ***Nature Methods***, 20: 1475–1478. (>10,000× speedup; supports **Open / Neutral-Loss / Hybrid Entropy Search** in `ms_entropy`.)
3. **MS2DeepScore 2.0** — de Jonge, N. F., Chekmeneva, E., Schmid, R., et al. (2024 preprint; ***Nature Communications*** 2026). *"Cross ionization mode chemical similarity prediction between tandem mass spectra in metabolomics."* Predicts structural Tanimoto across **both Pos↔Pos, Neg↔Neg, and Pos↔Neg** spectra robustly across instruments!
4. **FIORA** — Nowatzky, Y., Russo, F. F., Lisec, J., Kister, A., Reinert, K., Muth, T., & Benner, P. (2025). *"FIORA: Local neighborhood-based prediction of compound mass spectra from single fragmentation events."* ***Nature Communications***, 16: 2298. Open-source fast GNN predicting bond-cleavage intensities across **both Pos (`[M+H]+`) and Neg (`[M-H]-`)** + RT/CCS; matches or beats ICEBERG and CFM-ID on CASMI 2016/2022 median cosine while running orders of magnitude faster on GPU.
5. **ICEBERG** — Goldman, S., Li, J., & Coley, C. W. (2024). *"Generating Molecular Fragmentation Graphs with Autoregressive Neural Networks."* ***Analytical Chemistry*** (2024). Autoregressive fragmentation DAG simulation.
6. **FraGNNet** — Young, A., Wang, F., Wishart, D. S., Wang, B., Röst, H., & Greiner, R. (2024–2025, *TMLR* / arXiv). Deep probabilistic distribution over fragmentation DAG subformulas.
7. **GrAFF-MS** — Murphy, M., Jegelka, S., Fraenkel, E., Kind, T., Healey, D., & Butler, T. (2023). *"Efficiently predicting high resolution mass spectra with graph neural networks."* ***ICML 2023*** (MIT + **Enveda Biosciences**!). Maps molecular graphs directly onto a fixed subformula vocabulary — **natively predicts skeletal rearrangements (Retro-Diels-Alder, CO/CO2 ring contractions, H-transfers)** that single-bond-cleavage GNNs miss!
8. **SCARF** — Goldman, S., Bradshaw, J., Xin, J., & Coley, C. W. (2023). *"Prefix-Tree Decoding for Predicting Mass Spectra from Molecules."* ***NeurIPS 2023***. Prefix-tree autoregressive formula generation (also handles rearrangements beyond simple bond cleavage).

#### Core Physics & Cross-Instrument Insights (Solving the `timsNP` Shift!)
* **Why timsTOF Q-TOF CID vs. Orbitrap HCD Breaks Naive Cosine & DreaMS:**
  * Orbitrap HCD transfers energy via higher-energy multipole collisions with short residence time, producing intense low-$m/z$ secondary reporter ions and sharper precursor depletion; Bruker timsTOF Q-TOF CID (often stepped/PASEF) has different RF-transmission curves across $m/z$ and different precursor survival ratios.
  * Standard dot-product cosine squares large peaks ($\sum I_i \hat{I}_i$), so a single precursor-ion or base-peak intensity ratio shift between Orbitrap and timsTOF can drop cosine from `0.85` → `0.55`!
* **How Peer-Reviewed SOTA Solves It:**
  1. **Weighted Spectral Entropy (Li et al., *Nat. Methods* 2021):** Applies adaptive power re-weighting $I'_k = I_k^{w}$ when Shannon entropy $H(S) < 3$ (with $w = 0.25 + 0.25 H(S)$), compressing dominant peaks and elevating information-rich diagnostic low-intensity fragments!
  2. **Precursor-Masked Multi-Metric Forward Scoring Vector:** Instead of scoring ICEBERG/GLACIER/FIORA/FraGNNet predictions with a single cosine scalar, compute an **8-dimensional instrument-invariant match vector** per forward model:
     - Weighted Spectral Entropy similarity (precursor-masked & unmasked),
     - Square-root cosine ($\sqrt{I}$ weighting — Stein-Scott),
     - Rank-intensity Spearman/cosine (100% invariant to any monotonic transmission/CE intensity distortion!),
     - Neutral-Loss cosine (matching $m_{\text{prec}} - m_k$),
     - Jaccard / Weighted Peak Recall & Precision (presence/absence of peaks, immune to intensity shift — directly validated in multi-CE longitudinal timsTOF vs. Orbitrap studies!),
     - Top-10 experimental peak explained fraction.
  3. **Symmetric Forward Diversity in Cell 37:** Currently our Cell 37 runs `ICEBERG 2.1 + GLACIER` only in Pos and `FIORA v2 + FraGNNet` only in Neg!
     - **Adding FIORA v2 to Pos mode** gives an ultra-fast, local-neighborhood GNN orthogonal to ICEBERG/GLACIER (and verified in *Nature Communications* 2025 to excel in Pos on CASMI 2016/2022!).
     - **Adding GrAFF-MS or SCARF (or checking Neg ICEBERG / FIORA Pos+Neg)** captures **rearrangement ions** (Retro-Diels-Alder in flavonoids/coumarins, ring contractions in terpenoids) that bond-cleavage models structurally cannot generate!
  4. **Flash Entropy Hybrid Search (`ms_entropy`)** upstream for `ExtLib` and analog retrieval simultaneously scores direct fragments + neutral losses + shifted peaks in milliseconds.

---

### Theme 6: Collective / Transductive Network Inference, Formula Propagation & Joint Pos+Neg Fusion

#### Verified Literature & Benchmarks
1. **ZODIAC** — Ludwig, M., Nothias, L.-F., Dührkop, K., Koester, I., Fleischauer, M., Hoffmann, M. A., Petras, D., Vargas, F., Morsy, M., Aluwihare, L., Dorrestein, P. C., & Böcker, S. (2020). *"Database-independent molecular formula annotation using Gibbs sampling through ZODIAC."* ***Nature Machine Intelligence***, 2: 629–641.
2. **BUDDY** — Xing, S., Shen, S., Xu, B., Li, X., & Huan, T. (2023). *"BUDDY: molecular formula discovery via bottom-up MS/MS interrogation."* ***Nature Methods***, 20: 881–890.
3. **MIST-CF** — Goldman, S., Li, J., & Coley, C. W. (2023, arXiv / Coley Group). *"MIST-CF: Chemical Formula Inference from Tandem Mass Spectra."* Neural energy-based formula ranking directly from MS/MS peaks without combinatorial tree construction.
4. **NAP (Network Annotation Propagation)** — da Silva, R. R., Wang, M., Nothias, L.-F., van der Hooft, J. J. J., Caraballo-Rodríguez, A. M., Fox, E., Balunas, M. J., Klassen, J. L., Lopes, N. P., & Dorrestein, P. C. (2018). *"Propagating annotations of molecular networks using in silico fragmentation."* ***PLOS Computational Biology***, 14(4): e1006089.
5. **MolNetEnhancer** — Ernst, M., Kang, K. B., Caraballo-Rodríguez, A. M., Nothias, L.-F., Wandy, J., Chen, C., Wang, M., Rogers, S., Medema, M. H., Dorrestein, P. C., & van der Hooft, J. J. J. (2019). *"MolNetEnhancer: Enhanced Molecular Networks by Integrating Metabolome Mining and Annotation Tools."* ***Metabolites***, 9(7): 144.
6. **MetDNA2** — Zhou, Z., Luo, M., Zhang, H., Yin, Y., Cai, Y., & Zhu, Z.-J. (2022). *"Metabolite annotation from knowns to unknowns through knowledge-guided multi-layer metabolic networking."* ***Nature Communications***, 13: 6656.
7. **CASMI 2016/2017/2022 Lessons Learned & LOTUS / PubChemLite** — Natural-product occurrence databases (**LOTUS**, **PubChemLite**) and biological-context priors repeatedly dominated CASMI tie-breaking among constitutional isomers.

#### Core Mathematical & Algorithmic Mechanisms
* **Post-Cell-37 NAP / Factor-Graph Belief Propagation (Pure Inference-Time Lift!):**
  Our 0.523 stack runs `N-1c` molecular networking and `Dual-Mode Mass Sync` **upstream** (before Cell 37 forward simulation!). Once Cell 37 finishes, we possess **much sharper, calibrated posteriors** $P^{(0)}(c \mid S_u)$ for every test query $u$.
  Build the sparse test-set molecular network $\mathcal{G} = (V_{\text{test}}, E)$ where edge $(u,v) \in E$ connects two test spectra if:
  1. **Same-Compound Dual-Polarity / Multi-Adduct Edge** (`Dual-Mode Mass Sync`, $|\Delta M_{\text{neutral}}| < 5\text{ ppm}$ + MS2DeepScore 2.0 cross-polarity similarity): Fuse calibrated log-posteriors directly!
     $$\log P_{\text{joint}}(c \mid S_u^+, S_v^-) \propto \log P_{\text{Cell37}}(c \mid S_u^+) + \alpha_{\text{dual}} \log P_{\text{Cell37}}(c \mid S_v^-)$$
     Because **Pos ICEBERG/GLACIER/FIORA** and **Neg FIORA/FraGNNet** observe completely different ionization & fragmentation physics of the *exact same neutral molecule*, multiplying their calibrated posteriors yields massive isomer disambiguation!
  2. **Analog / Biotransformation Edge (NAP + ZODIAC + MetDNA2):** Edge $(u,v)$ has high Hybrid Flash Entropy / MS2DeepScore similarity AND mass shift $\Delta m_{uv}$ matches a known biochemical transformation $\Delta F_{uv}$ (e.g., $\pm\text{CH}_2, \pm\text{O}, \pm\text{H}_2, \pm\text{C}_6\text{H}_{10}\text{O}_5, \pm\text{C}_2\text{H}_2\text{O}$). Run **1–2 damped iterations of Factor-Graph Message Passing**:
     $$\log P^{(t+1)}(c_u \mid S_u) = \log P^{(0)}(c_u \mid S_u) + \lambda_{\text{NAP}} \sum_{v \in \mathcal{N}(u)} w_{uv}\, \text{conf}(v) \log \!\left(\sum_{c_v} P^{(t)}(c_v \mid S_v)\, \psi(c_u, c_v; \Delta F_{uv})\right)$$
     where $\psi(c_u, c_v; \Delta F_{uv}) = \exp\!\big(\beta_1 \text{Tanimoto}(c_u, c_v) + \beta_2 \mathbb{I}[F(c_u) - F(c_v) = \Delta F_{uv}]\big)$ and $\text{conf}(v)$ is neighbor $v$'s **COSMIC confidence**!
     - **Why gating by $\text{conf}(v)$ is critical:** High-confidence Class-1/2 anchor nodes propagate exact formulas ($\Delta F_{uv}$, ZODIAC) and exact scaffolds (Tanimoto, NAP) onto ambiguous Class-2/3 neighbors — while uncertain nodes cannot corrupt confident anchors!
* **BUDDY-Style Fast Subformula Explained-Intensity Feature:**
  Vectorized exact-mass subformula check (with `-0.00054858 Da` electron mass!) verifying what fraction of total MS2 intensity can be explained by valid elemental subformulas ($\text{RDBE} \ge -0.5$, Senior rules) of candidate formula $F$. Instantly eliminates wrong-formula heterosubstituted isomers (S/P/Cl/N-rich vs O-rich) that slip past MS1 ppm tolerance at $m/z > 450$.
* **Damped Sinkhorn / Entropy-Regularized Bipartite Assignment (Replacing Greedy `UNIQ`):**
  If test compounds are predominantly unique InChIKey14s (verify exact duplication rate on train/CV!), greedy sequential `UNIQ` penalties can accidentally demote a true match that happens to be processed second. Replacing greedy `UNIQ` with **1–2 damped Sinkhorn column-scaling steps** on the sparse `(test_query × InChIKey14)` calibrated probability matrix $P_{q,c}$ (only softly capping column sums $\sum_q P_{q,c} \le \kappa$ when multiple queries compete for the same InChIKey14, while sparing exact Pos/Neg dual-mode pairs!) mathematically resolves global assignment collisions without brittle greedy order dependence.

---

## 3. Forensic Synthesis: Why Top Teams Hit `0.55–0.574` While Public Replicas Plateau at `0.521`

Public baselines plateau around `0.521` (and our current stack sits at `0.523`) because **five compounding leaks** bleed `~0.008–0.015` MRR@25 each across the three difficulty classes:

| Regime | Estimated Share of `+0.051` Gap (`0.523 → 0.574`) | Why Public `0.521` Replicas Plateau | How Top Teams (`0.55–0.574`) Capture It |
|---|---:|---|---|
| **Class-1** (In spectral library, cross-instrument / CE shift) | **+0.005 to +0.008** | Rely on standard modified cosine / single-CE similarity; timsTOF intensity distortion & precursor survival shift demote true hits from Rank 1 → Rank 2–5 (losing `0.50–0.80` MRR per error!). | **Flash Entropy + Weighted Spectral Entropy + Precursor-Masked Neutral-Loss Hybrid Search** + MS2DeepScore 2.0 + cross-polarity fusion. |
| **Class-2 Upstream Recall@25** (Known NP, no ref spectrum) | **+0.012 to +0.018** | Uncalibrated FPNet cosine/Tanimoto + raw-m/z encoding + candidate pool / tautomer-dedup gaps leave true isomers **outside Top-25/Cell-37** (hard `0.000` MRR!). | **Per-bit Platt/Modified-Platt + Bayesian Tree FP scoring**, composite multi-family FPs + NPClassifier class alignment, **MIST/JESTR/FLARE-style subformula & same-formula hard-negative contrastive retrieval**, and LOTUS/COCONUT 2.0/NPAtlas pool hygiene + strict tautomer-canonical InChIKey14 dedup. |
| **Class-2 Isomer Reranking** (True isomer sits at Rank 2–10) | **+0.014 to +0.020** | Pointwise Meta (binary logloss) + brittle `_z()` linear blend + asymmetric forward models (no FIORA in Pos, single-metric cosine scoring, ignoring diagnostic peaks where top isomers disagree). | **Symmetric multi-family forward ensemble** (ICEBERG + GLACIER + FIORA Pos&Neg + FraGNNet + GrAFF-MS/rearrangement + IsomerFormer) scored via **8-metric intensity-invariant vector + Diagnostic-Peak Exclusivity**, fused via **Plackett-Luce + SetRank/MRR-LambdaMART** directly optimizing Rank 1 vs 2! |
| **Class-3 Novel NPs** (Absent from PubChem/COCONUT) | **+0.008 to +0.015** *(higher on 69% Private LB!)* | 1-step VT only, blind regioisomer scoring under timsTOF shift, no 2-step biosynthetic rules, no COSMIC gating (so VT either gets crushed by DB priors or pollutes Class-2!), zero *de novo*. | **COSMIC confidence gating** + **2-step exact-mass-pruned NP biotransformation VT** + **ModiFinder / Differential Forward Simulation ($\Delta$-FIORA/ICEBERG)** + selectively gated **pretrained DiffMS** Generate-and-Verify. |
| **Collective / Transductive Test-Set Structure** | **+0.004 to +0.008** | Molecular networking (`N-1c`) and `Dual-Mode Sync` run *only* upstream before Cell 37; greedy `UNIQ` order-dependence. | **Post-Cell-37 Joint Pos+Neg Posterior Fusion** + **COSMIC-weighted NAP + ZODIAC ΔF Belief Propagation** + **Damped Sinkhorn Uniqueness**. |

**Total Recoverable Headroom:** **`+0.043` to `+0.069` MRR@25** — directly accounting for the entire gap from `0.523` past Gold (`0.537`) into top-5 / medal-winning `0.55–0.57+` territory!

---

## 4. Ranked 9-Day Implementation Menu (Dec 5 → Dec 14)

Ranked strictly by **`ROI = (Expected Private-LB MRR@25 Lift) / (Build Time + Integration Risk)`**, respecting **Single T4 (9h Kaggle inference)** + **Colab A100 training** constraints. Every item MUST be gated on **strict scaffold-disjoint CV + held-out `timsNP` validation** before merging.

| Rank | Upgrade | Proven Transfer vs. Surgical Novelty | Build Time | Extra T4 Inference | Expected Private-LB Lift | Risk |
|---:|---|---|---:|---:|---:|---|
| **#1** | **Cell 37 Overhaul: Plackett-Luce Fusion + 8-Metric Instrument-Invariant Forward Scoring + Diagnostic-Peak Exclusivity + MRR-LambdaMART/SetRank + COSMIC Gate** | **70% Proven Literature Transfer** (COSMIC, SetRank, LambdaLoss, Li et al. Entropy) + **30% Surgical Novelty** (Diagnostic-Peak Exclusivity & Top-10 Differential Margin) | **1.5–2 days** (Days 1–2) | **+3–5 min** | **`+0.008 to +0.015`** | **Very Low** |
| **#2** | **Zero-Retrain Calibrated Bayesian / Modified-Platt / Chow-Liu FP Scoring + Tautomer/LOTUS Pool Hygiene + BUDDY Subformula Explained-Intensity** | **100% Proven Literature Transfer** (CSI:FingerID Platt/Ludwig 2018 Bayesian Tree, BUDDY 2023, LOTUS/PubChemLite CASMI lessons) | **1 day** (Days 2–3) | **+2–4 min** | **`+0.006 to +0.012`** | **Very Low** |
| **#3** | **Symmetric Forward-Simulator Expansion: Deploy FIORA v2 to Pos Mode (alongside Neg v2) + Multi-CE/Entropy Flash Hybrid Upstream Retrieval** | **100% Proven Literature Transfer** (FIORA *Nat. Commun.* 2025 Pos+Neg, Flash Entropy *Nat. Methods* 2023, MS2DeepScore 2.0 *Nat. Commun.* 2026) | **1.5–2 days** (Days 3–5) | **+10–15 min** | **`+0.006 to +0.012`** | **Low** |
| **#4** | **Post-Cell-37 Transductive Inference: Joint Pos+Neg Calibrated Posterior Fusion + COSMIC-Gated NAP/ZODIAC $\Delta F$ Belief Propagation + Damped Sinkhorn `UNIQ`** | **85% Proven Literature Transfer** (NAP *PLOS Comp Biol* 2018, ZODIAC *Nat. Mach. Intell.* 2020, MetDNA2 *Nat. Commun.* 2022) + **15% Surgical Novelty** (post-Cell-37 damped Sinkhorn) | **1 day** (Days 5–6) | **+2–3 min** | **`+0.004 to +0.009`** | **Low** |
| **#5** | **Class-3 Breakthrough: Beam-Pruned 2-Step Biosynthetic VT + Differential Forward-Simulation Site Localization ($\Delta$-FIORA / $\Delta$-ICEBERG + ModiFinder)** | **50% Proven Literature Transfer** (ModiFinder *JASMS* 2024, SyGMa/BioTransformer 3.0/MINE 2.0) + **50% Surgical Novelty** ($\Delta$-spectrum forward simulation canceling timsTOF error!) | **2 days** (Days 6–8) | **+10–20 min** (COSMIC-gated) | **`+0.005 to +0.012`** *(heavily Private-LB weighted!)* | **Medium** |
| **#6** | **COSMIC-Gated Class-3 Pretrained DiffMS (Generate-and-Verify) *OR* Subformula/JESTR Hard-Negative Retrieval Finetune (Choose ONE based on Day-5 Error Audit!)** | **Proven Literature Transfer** (DiffMS *ICML 2025* / MIST *Nat. Mach. Intell.* 2023 / JESTR *Bioinformatics* 2025) | **1.5–2 days** (Days 7–9) | **+15–25 min** (bottom 15% only) | **`+0.003 to +0.008`** | **Medium** |

---

### Detailed Execution Specs for the Top 6 Upgrades

#### Upgrade #1 (Days 1–2): Cell 37 Listwise MRR Reranker, Plackett-Luce Calibration, Multi-Metric Scoring & Diagnostic-Peak Exclusivity
* **Kills:** `gl_fuse._z()` tail inversion bug, pointwise binary-logloss metric mismatch, timsTOF intensity sensitivity in forward matching, and regioisomer shared-peak drowning.
* **Exact Recipe:**
  1. For every Cell 37 forward simulator (`ICEBERG 2.1`, `GLACIER`, `FIORA v2`, `FraGNNet`, `IsomerFormer`), replace single cosine with the **8-metric instrument-invariant vector**: `[weighted_entropy_masked, weighted_entropy_raw, sqrt_cosine, rank_cosine, neutral_loss_cosine, weighted_peak_recall, peak_precision, top10_peak_explained]`.
  2. Compute **Diagnostic-Peak Exclusivity** $E_{\text{excl}}(i)$ using inverse-candidate-frequency across the top-10 competing isomers + **intra-list context features** (gap to rank-1 and rank-2 for every model, mean Tanimoto similarity to top-5 other candidates, candidate count $\log N$).
  3. Fit global OOF temperatures $\tau_m$ to convert all upstream + Cell-37 models to **Plackett-Luce log-posteriors** (eliminating `_z()` permanently).
  4. Train a **5-fold scaffold-disjoint ensemble** of:
     - **LightGBM / CatBoost MRR-LambdaRank** (custom $|\frac{1}{r_i} - \frac{1}{r_j}|$ weights or `YetiRank` / `lambdarank` with `ndcg_eval_at=[1,3,5,25]` + heavy Rank-1 label gain `[0, 100]` so Rank 1 vs 2 dominates), AND
     - **Tiny SetRank Transformer** (2-layer permutation-invariant self-attention over top-$K$ candidates with pairwise Tanimoto attention bias, trained with **ListNet Softmax CE + 0.3 × ApproxMRR**).
  5. Train a lightweight **COSMIC Confidence Classifier** (calibrated Logistic/GBDT on top-1 score, $\Delta_{1,2}$ margin, score entropy, explained MS2 intensity, model agreement) outputting $P(\text{Class-1}), P(\text{Class-2}), P(\text{Class-3})$ to gate downstream VT/De Novo blending.
* **Kill/Keep Gate:** Must improve both 5-fold scaffold CV MRR@25 AND held-out `timsNP` MRR@25 by $\ge +0.005$ with zero tail inversion on partial lists.

#### Upgrade #2 (Days 2–3): Calibrated Bayesian / Modified-Platt FP Scoring + Pool/Tautomer Hygiene + BUDDY Subformula Feature
* **Kills:** Upstream Class-2 Recall@25 ceiling, uncalibrated rare-bit underweighting, duplicate tautomer slots wasting MRR@25 ranks, wrong-formula heteroatom isomers.
* **Exact Recipe:**
  1. Using existing `FPNet A+B+fold0` OOF predictions on held-out folds (especially `timsNP`!), fit per-bit Platt calibration $(a_j, b_j)$ and compute empirical $(\pi_j, \text{sens}_j, \text{spec}_j)$ + a **Chow-Liu Bayesian tree** over bit mutual information.
  2. Replace/ensemble raw FPNet cosine retrieval over the 711k pool with **Modified Platt + Bayesian Log-Odds + Chow-Liu Tree Score** (vectorized via sparse matrix ops on GPU).
  3. Add **BUDDY-style vectorized MS2 subformula explained intensity** (with `-0.00054858 Da` electron mass fix!) + **RDKit ionization-mode plausibility** (acidic protons in Neg, proton acceptors in Pos) + **LOTUS / PubChemLite log-occurrence prior** (COSMIC-gated so it does not crush Class-3!).
  4. Audit & enforce strict **stereo-stripped, tautomer-canonical InChIKey14 deduplication** across the entire 711k pool + top-25 output (checking LOTUS/NPAtlas/SuperNatural 3.0 additions for any NP blind spots).

#### Upgrade #3 (Days 3–5): Symmetric FIORA v2 (Pos + Neg) + Flash Entropy Hybrid Upstream Search
* **Kills:** Pos/Neg Cell-37 asymmetry and timsTOF Class-1/analog parent misses.
* **Exact Recipe:**
  1. Finish **Model B v2 (FIORA-CASMI26)** with the Q-TOF/HCD instrument token, electron-mass fix, and differentiable Li et al. spectral entropy loss — and **train/deploy FIORA v2 on Pos mode as well as Neg mode!** FIORA runs orders of magnitude faster than autoregressive DAGs on T4 and adds true local-GNN diversity next to `ICEBERG 2.1 + GLACIER` in Pos.
  2. Upgrade `ExtLib` and analog-parent search to **Flash Entropy Hybrid Search** (`ms_entropy`, precursor-masked direct + neutral-loss + shifted peaks) + optionally precompute **MS2DeepScore 2.0** embeddings for the reference library (cross-polarity analog parent discovery!).
  3. *(Bonus if Colab A100 has spare 6h)*: Evaluate **GrAFF-MS** (Enveda+MIT, *ICML 2023*) or **SCARF** checkpoint for rearrangement-capable forward features in Cell 37.

#### Upgrade #4 (Days 5–6): Post-Cell-37 Transductive Inference (Dual-Mode Fusion + COSMIC-NAP/ZODIAC + Damped Sinkhorn)
* **Kills:** Wasted cross-spectrum information after Cell 37; greedy `UNIQ` collisions.
* **Exact Recipe:**
  1. For test queries linked by `Dual-Mode Mass Sync` (Pos + Neg of same neutral mass + MS2DeepScore 2.0 cross-polarity confirmation), fuse **post-Cell-37 calibrated log-posteriors** directly.
  2. Build test-set molecular network edges using Hybrid Flash Entropy + known biochemical $\Delta F$ mass shifts (`±CH2, ±O, ±H2, ±H2O, ±C2H2O, ±C6H10O5, ±C6H8O6, ±C3H2O3, ±C5H8, ±SO3`). Run **1–2 damped iterations of COSMIC-confidence-weighted NAP + ZODIAC $\Delta F$ belief propagation** on Cell 37 posteriors.
  3. Replace greedy `UNIQ` with **1–2 damped Sinkhorn scaling passes** (verified strictly on train/CV for real duplicate-InChIKey14 rate so we never over-penalize genuine duplicates!).

#### Upgrade #5 (Days 6–8): 2-Step Biosynthetic VT + Differential Forward-Simulation Site Localization ($\Delta$-FIORA / $\Delta$-ICEBERG)
* **Kills:** Class-3 2-hop recall zero-wall and timsTOF-biased regioisomer ranking on VT analogs!
* **Exact Recipe:**
  1. Expand curated NP SMARTS templates (SyGMa / BioTransformer 3.0 / RetroRules plant-NP rules: add C-glycosylation, malonylation `+86.0004`, caffeoyl/coumaroyl/feruloyl/galloyl acylation, prenylation `+68.0626`, reverse demethylation/deglycosylation, epoxidation/lactonization).
  2. Implement **exact-mass-indexed 2-step beam expansion** (triggered ONLY when $|(m_Q - m_P) - (\Delta m_1 + \Delta m_2)| < \text{ppm tol}$ and COSMIC $P(\text{Class-1/2})$ is below threshold; prune step-1 intermediates by Bayesian FPNet + SyGMa prior; keep top-15 deduplicated InChIKey14s).
  3. **Differential Forward Simulation ($\Delta$-FIORA / $\Delta$-ICEBERG + ModiFinder):** For every 1-step/2-step VT candidate $C$ derived from an experimental parent spectrum $S_P$, compute:
     - ModiFinder unshifted-peak preservation & shifted-peak recall, AND
     - **Differential predicted-vs-observed spectrum similarity** $\text{sim}\big(S_Q - S_P,\; \hat{S}(C) - \hat{S}(P)\big)$ using FIORA v2 (fast!) / ICEBERG!
     Feed these differential features directly into the Cell 37 MRR-LambdaMART/SetRank reranker (COSMIC-gated!).

#### Upgrade #6 (Days 7–9, Contingent on Day-5 Error Audit): Pretrained DiffMS (Class-3 Generate-and-Verify) *OR* MIST/JESTR Hard-Negative Retrieval Finetune
* **Decision Rule on Day 5:** Measure what % of our CV/`timsNP` misses are **(a) Pool/Class-3 misses** vs. **(b) Class-2 Top-25 Recall misses** vs. **(c) Top-25 → Top-1 Reranking misses**:
  - **If Class-3 / >2-hop misses dominate:** Pull **pretrained DiffMS** (*ICML 2025*, MIT/Coley Group open weights), run **strictly on the lowest 15% COSMIC-confidence test queries** with top-1/2 predicted formulas (ZODIAC/MIST-CF), sample 30–40 graphs/query, verify with Cell 37 (`FIORA + Bayesian FPNet + IsomerFormer`), and safely splice verified novel hits into slots #5–#25 (or higher if forward cosine > 0.75).
  - **If Class-2 Recall@25 misses dominate:** Finetune a lightweight **MIST-subformula / JESTR same-formula hard-negative dual encoder** on Colab A100 (24h training) with heavy timsTOF intensity-jitter/peak-dropout augmentation, and fuse its Plackett-Luce scores into retrieval + Cell 37.

---

### Final Discipline Check (Days 8–9 Lock-In)
* **Reserve Day 9 (Dec 13–14) exclusively for:** end-to-end Kaggle T4 9h runtime verification (targeting `< 6.5h` safe margin), strict tautomer-canonical InChIKey14 validity audit (zero duplicates, zero NaNs, 25 valid predictions per spectrum), ablation table confirming every single component beats baseline on **both** scaffold CV and held-out `timsNP`, and 2 diverse final submission selections (one conservative Class-1/2-heavy safe Gold lock; one full Class-3 2-step VT + DiffMS + transductive Private-LB pusher).
