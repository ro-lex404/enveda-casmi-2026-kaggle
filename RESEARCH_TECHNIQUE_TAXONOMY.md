# Enveda CASMI 2026 — Computational Mass Spectrometry Technique Taxonomy & Gap Map

**Competition Context:** Molecule ID from MS/MS Mass Spectra | **Metric:** MRR@25 on stereo-stripped, tautomer-canonical InChIKey14 | **Remaining Horizon:** 9 days (Dec 14, 2026) | **Compute:** Single T4 (9h Kaggle inference) + Colab L4/A100 training  
**Current Standing:** **0.523 LB** (~Top 60–75) | **Gold #20:** 0.537 (+0.014) | **#1 LB:** 0.574 (+0.051)  
**Test Distribution Warning:** Private LB = 69% of test, heavily weighted toward **Class-2** (known natural products absent from spectral libraries) and **Class-3** (novel natural products absent from PubChem/COCONUT entirely).

---

## Executive Gap Anatomy: Where Does the 0.523 → 0.574 (+0.051) Gap Live?

| Regime | Failure Mode in Current 0.523 Stack | MRR@25 Bottleneck | Primary Lever(s) |
|---|---|---|---|
| **Class-1** (In spectral library, cross-instrument / CE shifted) | timsTOF ↔ Orbitrap/Q-TOF intensity & CE shift; raw cosine/entropy misses shifted or sparse spectra; multi-adduct/in-source mismatches. | Top-1 vs Top-5 rank drop; missed analog/library matches. | Cross-instrument normalization, weighted entropy + neutral-loss hybrid search, multi-adduct/in-source handling. |
| **Class-2** (Known NP/PubChem, no ref spectrum) | FPNet (raw m/z input, uncalibrated dot/cosine FP matching) hits isomer ceiling; candidate pool gaps (COCONUT/PubChem 711k vs LOTUS/NPAtlas/SuperNatural/tautomer drift); Cell 37 reranker scores candidates pointwise without cross-candidate context or Class-2 calibrated fusion. | **Recall@25 ceiling** (true isomer never enters Cell 37) + **Top-1 isomer disambiguation** (true isomer sits at rank 2–10). | Subformula-aware encoders (MIST-style), calibrated Bayesian/Platt FP scoring, contrastive joint retrieval (JESTR/SpecBridge), listwise/set-attention reranking, ionization-mode plausibility, Pos+Neg joint scoring. |
| **Class-3** (Novel NP, NOT in PubChem/COCONUT) | 1-step VT + LightGBM 1-step Biotransformation Analog Channel only reaches 1 enzymatic hop from known parents and does not localize *which* substructure carries the Δm/z; zero true *de novo* or 2-step virtual coverage. | **Recall@25 = ~0** for multi-step novel NPs & novel scaffolds. | Fragment-shift localized regioisomer surgery, 2-step beam-pruned biosynthetic/biotransformation enumeration, formula-constrained *de novo* generation (DiffMS/MADGEN/MSNovelist/MS-BART) + **Generate-and-Verify** using FIORA/ICEBERG/IsomerFormer. |

---

## Bottleneck (A): Formula & Subformula / Adduct Identification

### A1. Energy-Based & Transformer Precursor Formula Ranking
* **Paradigm:** Directly scoring candidate molecular formulas $(F, \text{adduct})$ against raw MS/MS peaks + neutral losses using neural energy functions or Formula Transformers (bypassing brittle combinatorial tree search).
* **Seminal Methods:** **MIST-CF** (Goldman & Coley), **Formula Transformer**, **SIRIUS 5/6 neural formula rerankers**.
* **Current 0.523 Stack:** Relies on neutral-mass ppm filtering (`Mass Prior`), `Aprior` adduct priors, and downstream `formula_consensus` metadata overlay (consensus derived from already-retrieved candidates — circular when retrieval fails on Class-3!).
* **Missing / Suboptimal:** No independent *spectrum-to-formula* neural scorer that works when the true molecule is absent from the candidate DB (Class-3) or when multiple formulas fall within ppm tolerance at higher m/z (>450 Da).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `MIST-CF`, `energy-based formula prediction MS/MS`, `subformula annotation transformer`, `SIRIUS formula ranking high mass`.
  * *Open Questions:* Can a lightweight MIST-CF-style formula ranker trained on MassSpecGym + NIST/GNPS + CASMI training data run in <5 min on T4 and break circularity in `formula_consensus` for Class-2/3 unknowns?

### A2. Bottom-Up Subformula Assembly & Probabilistic Fragmentation Trees
* **Paradigm:** Explaining individual MS2 peaks and neutral losses with elemental subformulas (bottom-up assembly or maximum-posterior fragmentation DAG/tree) to validate whether a candidate precursor formula actually *explains* the observed MS2 peaks.
* **Seminal Methods:** **BUDDY** (Xing et al., *Nature Methods* 2023), **SIRIUS** fragmentation trees (Böcker & Rasche), **MS-FINDER**, **Subformula DAGs** (used inside ICEBERG/MIST).
* **Current 0.523 Stack:** MetFrag-lite performs heuristic bond-cleavage fragment matching; ICEBERG/FraGNNet/FIORA operate only in Cell 37 on the top-K candidates. No fast MS2-explained-intensity / bottom-up subformula filter runs upstream at retrieval time.
* **Missing / Suboptimal:** Upstream candidate pool admits wrong-formula isomers whose MS2 peaks cannot even be explained as valid elemental subformulas of the candidate formula (especially common with heteroatoms: S, P, Cl, Br, N-rich vs O-rich formulas).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `BUDDY bottom-up formula discovery`, `SIRIUS fragmentation tree scoring`, `MS2 subformula explained intensity`, `exact electron mass subformula assignment`.
  * *Open Questions:* Does adding a fast vectorized subformula-explained-intensity feature (fraction of total MS2 intensity explainable as valid RDBE/Senior-rule subformulas of candidate $F$, with `-0.00054858 Da` electron-mass fix) improve formula discrimination and Class-2/3 precision?

### A3. Network-Level Collective Formula Inference
* **Paradigm:** Treating formula assignment across an entire dataset/batch as a Markov Random Field (MRF) where spectral-similarity edges enforce plausible chemical mass-difference ($\Delta F$) transitions (e.g., $\pm\text{CH}_2$, $\pm\text{O}$, $\pm\text{H}_2\text{O}$, $\pm\text{C}_6\text{H}_{10}\text{O}_5$).
* **Seminal Methods:** **ZODIAC** (Ludwig et al., *Nature Machine Intelligence* 2020 — Gibbs sampling over molecular networks), **NetID** (Chen et al., *Nature Methods* 2021).
* **Current 0.523 Stack:** `N-1c` molecular network and `Dual-Mode Mass Sync` propagate candidate/analog scores, and `formula_consensus` aggregates within-query candidates, but there is no joint cross-spectrum formula belief propagation over the test set.
* **Missing / Suboptimal:** When a Class-3 novel NP sits next to a high-confidence Class-1/2 analog in the test set separated by $\Delta m/z = +14.01565\text{ Da}$ ($\text{CH}_2$) or $+162.05282\text{ Da}$ (hexose), its formula should be *locked* with near-100% certainty via ZODIAC-style edge potentials.
* **Literature Keywords & Open Questions:**
  * *Keywords:* `ZODIAC Gibbs sampling metabolomics`, `molecular network formula propagation`, `biochemical transformation mass difference graph`, `NetID ILP metabolite network`.
  * *Open Questions:* How much formula accuracy lift does a 20-line ZODIAC-style loopy belief propagation / Gibbs pass over the test-set spectral graph yield for Class-2/3 queries, and can it directly constrain Class-3 *de novo*/VT enumeration?

### A4. Adduct, In-Source Fragmentation & Ionization-Mode Physics
* **Paradigm:** Explicitly modeling non-canonical adducts (`[M+NH4]+`, `[M+Na]+`, `[M+K]+`, `[M-H2O+H]+`, `[M+HCOO]-`, `[M+CH3COO]-`, `[M+Cl]-`, `[2M+H]+`), in-source losses, halogen/heteroatom mass defects (Kendrick Mass Defect), and functional-group ionization eligibility (e.g., carboxylic acids/phenols/sulfates ionize in Neg; basic amines/alkaloids in Pos).
* **Seminal Methods:** **SIRIUS Adduct-Detector**, **CAMERA / CliqueMS**, **Seven Golden Rules** (Kind & Fiehn), **Ionization efficiency predictors** (Liigand et al.).
* **Current 0.523 Stack:** `Aprior` adduct prior + `Dual-Mode Mass Sync` + fixed electron-mass `-0.00054858 Da` (now being fixed in Model B v2).
* **Missing / Suboptimal:** No explicit **structural ionization-mode plausibility** prior (penalizing molecules with zero acidic protons in Neg mode or zero proton-acceptors in Pos mode) and limited handling of in-source water/sugar loss adducts (`[M-H2O+H]+` misread as `[M+H]+` of a dehydrated isomer!).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `in-source fragmentation MS/MS identification`, `negative mode ionization efficiency prediction SMILES`, `pKa-based adduct prior metabolomics`, `Kendrick mass defect natural products`.
  * *Open Questions:* What fraction of test errors come from `[M-H2O+H]+` / `[M+FA-H]-` / `[M+Cl]-` adduct confusion or structurally non-ionizable isomers ranked high in Neg mode?

---

## Bottleneck (B): Spectral Representation, Cross-Instrument Similarity & Library/Analog Search

### B1. Information-Theoretic & Physics-Informed Spectral Similarity Metrics
* **Paradigm:** Moving beyond unweighted dot-product/cosine to information-theoretic spectral entropy, weighted intensity transforms, peak denoising/cleaning, and hybrid fragment + neutral-loss matching.
* **Seminal Methods:** **Spectral Entropy / Weighted Spectral Entropy** (Li et al., *Nature Methods* 2021), **Flash Entropy Search** (Li & Fiehn, *Nature Methods* 2023), **Hybrid / Modified Cosine** (Watrous et al., GNPS), **Neutral-Loss Cosine**, **Stein-Scott power weighting** ($m/z^a \cdot I^b$).
* **Current 0.523 Stack:** Uses `ExtLib` (GNPS+MassBank), Engine 2 analog-propagation, and is introducing differentiable Li et al. spectral entropy JSD loss in Model B v2.
* **Missing / Suboptimal:** Unclear if upstream library/analog search (`ExtLib`, `N-1c`, Engine 2) exploits **Flash Entropy Neutral-Loss + Open-Search hybrid similarity** (matching both shifted fragments *and* unshifted neutral losses simultaneously) and **precursor-ion masking + low-intensity noise thresholding** (critical for timsTOF vs Orbitrap where precursor survival ratios differ massively).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `Flash Entropy open search neutral loss`, `weighted spectral entropy similarity timsTOF`, `hybrid search NIST MS/MS analog`, `precursor peak removal cross-instrument`.
  * *Open Questions:* Does replacing or ensembling modified cosine with **Hybrid Flash Entropy** (direct + neutral-loss + shifted-peak matching, precursor-masked) sharply improve Class-1 cross-instrument recall and Class-2/3 analog-parent retrieval?

### B2. Deep Spectral Embeddings & Siamese Structural-Similarity Networks
* **Paradigm:** Learning dense spectral embeddings trained either self-supervised (masked peak modeling) or supervised to predict pairwise molecular structural similarity (Tanimoto / MCES) directly from two MS/MS spectra.
* **Seminal Methods:** **MS2DeepScore 2.0** (de Jonge et al., 2024 — cross-polarity + quality score), **Spec2Vec** (Huber et al., *PLOS Comp Biol* 2021), **MS2Query** (de Jonge et al., *Nature Comms* 2023 — Random Forest combining MS2DeepScore + Spec2Vec + precursor mass diff), **DreaMS** (Bushuiev et al., *Nature Biotech* 2025).
* **Current 0.523 Stack:** Tested `Model C (DreaMS-IsomerGNN)` and `DreamsFP D2` — **both failed on held-out timsNP**! Currently lacks MS2DeepScore 2.0 / Spec2Vec / MS2Query-style analog retrieval.
* **Missing / Suboptimal:** **Critical diagnostic:** Why did DreaMS hurt timsNP? Likely (1) Orbitrap/HCD pretraining bias + continuous m/z positional encoding overfitting to instrument peak-intensity distributions, and (2) DreaMS is strong at *coarse scaffold/analog retrieval* (Tanimoto ~0.5–0.8) but weak at *fine regioisomer disambiguation* (which is why using it as an isomer reranker failed!). Meanwhile, **MS2DeepScore 2.0** (binned/instrument-robust, explicitly trained to predict Tanimoto across instruments & polarities) is purpose-built for **Engine 2 / Analog-Parent retrieval** (NOT fine isomer reranking).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `MS2DeepScore 2.0 cross-ionization`, `MS2Query analog search`, `DreaMS domain shift timsTOF`, `Spec2Vec natural products`, `MCES similarity prediction MS/MS`.
  * *Open Questions:* Why do self-supervised spectral transformers (DreaMS) fail under timsTOF domain shift, and does **MS2DeepScore 2.0** or **Spec2Vec** outperform modified cosine for finding the true biotransformation parent in Class-2/3?

### B3. Cross-Instrument & Collision-Energy Domain Adaptation (timsTOF vs Orbitrap vs Q-TOF)
* **Paradigm:** Explicitly mitigating domain shift between Bruker timsTOF, Agilent/Waters Q-TOF, and Thermo Orbitrap HCD/CID via: (a) effective internal energy / CE-curve normalization, (b) instrument-conditioned forward/inverse models, (c) intensity rank/quantile or entropy-normalized peak encoding, (d) test-time / few-shot domain adaptation (LoRA, CORAL, spectral augmentation: peak dropout, intensity jitter, CE-ramp simulation, mass-error jitter).
* **Seminal Methods:** **CE-harmonization / Effective Temperature** (NCE-to-eV mapping), **GrAFF-MS / FIORA / MassFormer instrument conditioning**, **SpecAugment-style MS/MS training** (peak dropout, intensity power perturbation, synthetic noise peaks).
* **Current 0.523 Stack:** Model B v2 fixes the Q-TOF/HCD instrument token and adds `keep_wt` weighting. Upstream FPNet / Dual-Neural models likely train on mixed libraries without explicit timsTOF domain adaptation or intensity-rank invariance.
* **Missing / Suboptimal:** Intensity distributions shift systematically between Orbitrap HCD (rich low-m/z reporter ions, sharp precursor depletion) and Q-TOF/timsTOF (different transmission curve across m/z, stepped CE ramping). Models relying on raw relative intensities suffer systematic calibration shift on timsNP!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `timsTOF Orbitrap MS/MS domain shift`, `collision energy normalization NCE eV`, `intensity rank transformation MS/MS`, `spectral data augmentation peak dropout`, `cross-instrument transfer learning metabolomics`.
  * *Open Questions:* What spectral preprocessing (square-root/log/rank intensity, m/z-stratified normalization, precursor removal, stepped-CE merging) and training-time augmentations best eliminate the timsTOF-vs-Orbitrap generalization gap?

### B4. Substructure Motif Discovery & Fragmentation-Tree Alignment
* **Paradigm:** Decomposing spectra into shared chemical building blocks (Mass2Motifs — e.g., flavonoid C-ring cleavage, hexose/pentose/glucuronide loss, caffeoyl/feruloyl/galloyl ester ions) or aligning fragmentation trees to find partial structural matches even when global cosine is <0.2.
* **Seminal Methods:** **MS2LDA / MS2LDA 2.0** (van der Hooft et al.), **FT-Blast** (fragmentation tree alignment, Rasche et al.), **Dereplicator+** (Mohimani et al., *Nature Comms* 2018 — natural product scaffold/peptidic/polyketide fragmentation graphs).
* **Current 0.523 Stack:** Not explicitly modeled; relies on FPNet implicitly capturing substructures.
* **Missing / Suboptimal:** Natural products are modular (aglycone scaffold + glycosides/acyl/prenyl/methyl decorations). Two NPs sharing a core aglycone with different glycosylation sites have low modified cosine if fragments shift, yet share identical diagnostic aglycone fragments + neutral-loss motifs.
* **Literature Keywords & Open Questions:**
  * *Keywords:* `MS2LDA Mass2Motifs natural products`, `Dereplicator+ natural product dereplication`, `fragmentation tree alignment FT-Blast`, `diagnostic fragment ions neutral loss natural products`.
  * *Open Questions:* Can a lightweight **Diagnostic Fragment & Neutral-Loss Motif Detector** (explicitly detecting ~50–100 common NP decorations: hexose -162, deoxyhexose -146, pentose -132, glucuronide -176, galloyl -152, caffeoyl -162, coumaroyl -146, acetyl -42, malonyl -86, sulfate -80, prenyl -68, etc.) dramatically boost Class-2/3 scaffold identification and VT parent selection?

---

## Bottleneck (C): Candidate Retrieval & Fingerprint / Embedding-to-Structure Matching (Class-2 Recall@25)

### C1. Calibrated Probabilistic Fingerprint-to-Structure Scoring (Beyond Raw Cosine/Tanimoto)
* **Paradigm:** Converting predicted binary/soft molecular fingerprint probabilities $\hat{p}_j = P(b_j = 1 \mid S)$ into a *theoretically optimal Bayesian log-likelihood ratio* over candidate structures, accounting for bit calibration, bit rarity (IDF), and inter-bit correlations.
* **Seminal Methods:** **CSI:FingerID Bayesian / Platt-Marginalized Scoring** (Dührkop et al., *PNAS* 2015; Ludwig et al., *Bioinformatics* 2018 — covariance-corrected / tree-structured bit dependencies), **MIST** (Goldman et al., *Nature Machine Intelligence* 2023 — contrastive + probabilistic FP scoring), **Expected Tanimoto / Generalized Tanimoto on calibrated probabilities**, **MassSpecGym v1.5 composite fingerprints + support-gated reranking** (pushing strict Recall@1 >31%).
* **Current 0.523 Stack:** Engine 1 (`FPNet A+B+fold0`) + `Dual-Neural v1+v80+x1full` retrieve from the 711k COCONUT/PubChem pool.
* **Missing / Suboptimal:** **Huge suspected source of the 0.523 vs 0.574 gap!**
  1. Standard cosine/Tanimoto on raw sigmoid FP outputs severely underweights rare, high-information bits (e.g., specific ring systems, furanocoumarins, indole alkaloids) and double-counts correlated common bits (e.g., C-C, C-O).
  2. Standard Morgan/ECFP4 fingerprints alone miss macrocycles, ring-count topology, and natural-product substructures; **CSI:FingerID uses a curated ~5k–9k multi-family composite fingerprint** (MACCS + PubChem + Klekota-Roth + ECFP + Substructure/KR + Biosynthetic/CANOPUS class bits).
  3. Platt / Beta / Temperature calibration *per fingerprint bit* on OOF (especially calibrated on timsNP / held-out scaffolds!) drastically improves Bayesian log-odds scoring: $\sum_j \left[ b_j \log \frac{\hat{p}_j}{\pi_j} + (1 - b_j) \log \frac{1 - \hat{p}_j}{1 - \pi_j} \right]$ (plus precision/F1-weighted bit reliability!).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `CSI:FingerID Bayesian fingerprint scoring`, `Platt probability calibration molecular fingerprint`, `bit correlation covariance scoring MS/MS`, `composite fingerprint MassSpecGym`, `CANOPUS compound class prediction`.
  * *Open Questions:* Without even retraining FPNet, how much Class-2 Recall@25 and MRR@25 lift can we get immediately by applying **per-bit OOF Platt/isotonic calibration + Bayesian log-odds / reliability-weighted scoring** (and adding a multi-family composite FP head: Morgan + MACCS + Klekota-Roth + PubChem + RDKit + NPClassifier)?

### C2. Contrastive Joint Spectral-Molecular Embedding Retrieval
* **Paradigm:** Directly aligning a spectral encoder $E_S(S)$ and a molecular graph/SMILES encoder $E_M(M)$ in a shared latent space with InfoNCE / hard-negative isomer contrastive loss, avoiding the information bottleneck of fixed binary fingerprints.
* **Seminal Methods:** **JESTR** (Kalia et al., 2025 — Joint Embedding Space Technique for Ranking, beating SIRIUS/CFM-ID on MassSpecGym), **CMSSP** (Chen et al., 2024 — Contrastive Mass Spectra-Structure Pretraining), **SpecBridge** (Wang et al., Jan 2026 — aligning spectral encoder to frozen ChemBERTa/molecular foundation model), **MassSpecCLIP / MSAlign**, **MIST Contrastive Head**.
* **Current 0.523 Stack:** Has `Dual-Neural v1+v80+x1full` (likely dual-encoder / contrastive retrieval), plus FPNet.
* **Missing / Suboptimal:** Generic in-batch negatives in CLIP/InfoNCE only teach the encoder to separate *different-mass* molecules (trivial!). **Isomer-Hard-Negative Contrastive Learning** (as in **JESTR** and **MIST**): sampling *same-formula / same-mass structural isomers* from PubChem/COCONUT as hard negatives inside every batch forces the dual encoder to learn fine isomer-discriminating features (connectivity, substitution position, ring fusion). Furthermore, projecting onto a frozen pretrained molecular foundation model (**SpecBridge** / ChemBERTa-2 / Uni-Mol / MolFormer) transfers knowledge of rare Class-2/3 scaffolds never seen in training spectra!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `JESTR joint embedding space mass spectrometry`, `SpecBridge cross-modal alignment`, `CMSSP contrastive mass spectra`, `isomer hard negative contrastive learning MS/MS`, `MIST contrastive retrieval`.
  * *Open Questions:* Does training a **JESTR/SpecBridge-style isomer-hard-negative dual encoder** (pairing an instrument-augmented spectral transformer with a frozen/LoRA molecular graph+ChemBERTa encoder, trained on same-mass isomer batches) substantially boost Class-2 Recall@25 over FPNet + Dual-Neural?

### C3. Subformula-Annotated Spectral Encoders (Replacing Raw m/z Tokenization)
* **Paradigm:** Instead of feeding raw float m/z values into a Transformer/MLP, annotate every MS2 peak with its candidate chemical subformula (and neutral loss subformula) relative to the precursor formula, and feed elemental-count vectors + pairwise subformula difference attention into the network.
* **Seminal Methods:** **MIST** (Goldman et al., *Nature Machine Intelligence* 2023), **DiffMS Encoder** (Bohde et al., ICML 2025), **MassSpecGym Formula-Aware Baselines**.
* **Current 0.523 Stack:** FPNet and Dual-Neural primarily consume binned or raw m/z peaks; subformula information is not used as the core input representation of the retrieval encoder.
* **Missing / Suboptimal:** Raw m/z models must memorize exact mass arithmetic ($162.0528 = \text{C}_6\text{H}_{10}\text{O}_5$) from limited data and suffer under mass-calibration drift across instruments. Subformula-count encodings make exact elemental losses and heteroatom retention explicitly visible to attention heads—a massive generalization advantage on novel Class-2/3 scaffolds!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `MIST subformula transformer`, `chemical formula peak encoding MS/MS`, `neutral loss attention matrix`, `formula-aware molecular fingerprint prediction`.
  * *Open Questions:* Given a top-1/top-3 predicted precursor formula (from MIST-CF / mass-pool consensus), how much does a **MIST-style subformula-token FP/contrastive model** outperform raw-m/z FPNet on scaffold-disjoint timsNP validation?

### C4. Candidate Pool Coverage, Natural-Product Databases & Tautomer/InChIKey14 Hygiene
* **Paradigm:** Maximizing true-positive coverage in the candidate structure pool while suppressing synthetic/industrial noise, and guaranteeing 100% alignment with the competition's stereo-stripped, tautomer-canonical InChIKey14 evaluation target.
* **Seminal Methods:** **COCONUT 2.0** (Sorokina / Chandrasekhar et al., 2024–2025, ~695k+ NPs), **LOTUS** (Rutz et al., *eLife* 2022, taxonomy-linked NPs), **NPAtlas 3.0** (microbial NPs), **SuperNatural 3.0**, **PubChemLite for Exposomics**, **ChEBI / HMDB / KEGG / MassBank / GNPS / BioCyc**, **RDKit TautomerEnumerator / MolStandardize / InChI tautomer layer**.
* **Current 0.523 Stack:** Uses a 711k COCONUT/PubChem pool + PubChem channel + NPX/NPF/E180X natural-product priors.
* **Missing / Suboptimal:**
  1. **Tautomer-Canonical Deduplication Leakage:** Standard InChIKey14 *already* merges most mobile-H tautomers, **but** keto-enol, ring-chain, and zwitterion/charged-salt variants in raw COCONUT/PubChem sometimes produce *different* InChIKey14s or duplicate slots in top-25! Every duplicate tautomer in top-25 wastes a valuable MRR slot!
  2. **Pool Blind Spots:** Check whether **LOTUS**, **NPAtlas 3.0**, **SuperNatural 3.0**, **HMDB**, **PlantCyc/MetaCyc**, and **NIST/GNPS/MassBank/MoNA-extracted unique structures** contain valid NPs missing from the 711k pool (especially microbial/fungal/plant secondary metabolites common in Enveda's screening libraries!).
  3. **Compound-Class Conditional Retrieval (CANOPUS / NPClassifier):** Predicting the **NPClassifier** pathway/superclass/class (e.g., Alkaloid → Isoquinoline; Terpenoid → Sesquiterpenoid; Shikimate → Flavonoid) directly from the spectrum allows dynamic weighting of candidates matching the predicted biosynthetic class!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `COCONUT 2.0 LOTUS NPAtlas coverage`, `NPClassifier MS/MS prediction`, `CANOPUS compound class reranking`, `RDKit tautomer canonicalization InChIKey14`.
  * *Open Questions:* (1) What % of our CV / timsNP misses are **pool misses** vs **scoring misses**? (2) Does predicting **NPClassifier** (pathway/superclass/class) from MS/MS and matching against candidate NPClassifier labels improve Class-2 top-25 recall and reranking?

---

## Bottleneck (D): De Novo Structure Generation & Multi-Step Biotransformation Enumeration (Class-3 Recall@25)

> **Why Bottleneck (D) Is Decisive on Private LB (69% of test):** If even 15–25% of Private LB is Class-3 (novel NPs absent from PubChem/COCONUT), any pure-retrieval pipeline has a hard mathematical ceiling of ~0.75–0.85 even with *oracle* ranking—and in practice loses 0.03–0.08 MRR directly. Bridging Class-3 is likely how #1 reaches 0.574!

### D1. Formula-Constrained Discrete Graph Diffusion & Flow Matching
* **Paradigm:** Generating molecular graphs *de novo* directly from MS/MS spectra by initializing heavy-atom nodes from the predicted molecular formula (hard constraint!) and denoising bond-type adjacency matrices conditioned on spectral/fingerprint embeddings.
* **Seminal Methods:** **DiffMS** (Bohde et al., ICML 2025 — pretrained spectral encoder + DiGress-style discrete graph diffusion decoder pretrained on millions of FP→structure pairs), **Spectra-conditioned Flow Matching** (2025–2026 MassSpecGym follow-ups).
* **Current 0.523 Stack:** None (no *de novo* generative model).
* **Missing / Suboptimal:** Cannot generate novel scaffolds or multi-hop derivatives outside the 1-step VT templates. Even if top-1 *de novo* accuracy is modest (5–15% on MassSpecGym), sampling $N=50$–$100$ valid isomers per Class-3 query and scoring them with our strong Cell 37 forward-simulator verifiers (**Generate-and-Verify**) can recover true Class-3 structures into Top-5!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `DiffMS discrete graph diffusion mass spectra`, `formula-constrained molecular graph generation`, `MassSpecGym de novo top-10`, `flow matching de novo MS/MS`.
  * *Open Questions:* Are pretrained **DiffMS** checkpoints publicly available (MIT/Apache license) and fast enough to sample 20–50 candidates on T4 selectively *only* for low-confidence (likely Class-3) test spectra?

### D2. Scaffold-First / Motif-Conditioned Generative Decoding
* **Paradigm:** Two-stage *de novo* generation: (1) retrieve top-$K$ candidate Murcko/NP core scaffolds via contrastive/analog matching, then (2) autoregressively grow/attach remaining heavy atoms (matching the exact residual formula $\Delta F = F_{\text{query}} - F_{\text{scaffold}}$!) conditioned on the MS/MS spectrum.
* **Seminal Methods:** **MADGEN** (Wang et al., 2025 — Mass-Spec Attends to De Novo Molecular Generation), **Scaffold-constrained graph/SMILES generation**.
* **Current 0.523 Stack:** None; VT applies fixed 1-step transformations to whole parent molecules rather than growing from a retrieved scaffold to hit an exact residual formula.
* **Missing / Suboptimal:** Natural products overwhelmingly reuse conserved biosynthetic core scaffolds (flavone, coumarin, indole, steroid, triterpene, sesquiterpene lactone) decorated with variable sidechains. MADGEN's scaffold-first decomposition is far more sample-efficient than unconstrained graph generation!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `MADGEN scaffold-based de novo MS/MS`, `residual formula scaffold decoration`, `natural product core scaffold retrieval`.
  * *Open Questions:* Can a lightweight scaffold-retrieval + residual-formula decoration generator (or pretrained MADGEN) solve Class-3 NPs that are 2–3 modifications away from any known COCONUT molecule?

### D3. Sequence-to-Sequence & Fingerprint-to-Structure Autoregressive Generators
* **Paradigm:** Translating MS/MS spectra (or predicted fingerprints + precursor formula) into canonical SMILES / SELFIES via sequence-to-sequence Transformers or LSTMs with beam search and exact-formula/valence-constrained decoding.
* **Seminal Methods:** **MS2Mol** (Butler et al., Enveda Biosciences 2023 — *the competition host's own flagship paradigm!*), **MSNovelist** (Stravs et al., *Nature Machine Intelligence* 2022 — FP + formula → SMILES RNN), **MS-BART** (2025 — unified BART pretrained with MIST FP + chemical feedback), **Spec2Mol** (Litsa et al.), **Mass2SMILES** (Elser et al.).
* **Current 0.523 Stack:** None.
* **Missing / Suboptimal:** Notably, **Enveda's own MS2Mol** and **MSNovelist** show that predicting SMILES from `(predicted_FP, formula)` can be pretrained on **millions of COCONUT + PubChem natural-product structures with ZERO extra spectra** (by simulating noisy FPs using our own FPNet's OOF bit-error confusion matrix!) and then run with beam search $B=50$ in milliseconds per spectrum on T4!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `MS2Mol Enveda`, `MSNovelist fingerprint to SMILES`, `MS-BART chemical feedback`, `formula-constrained beam search SMILES`, `synthetic noisy fingerprint pretraining`.
  * *Open Questions:* Within 9 days on Colab A100, is training a compact **NP-specialized MSNovelist / FP-to-SMILES Transformer** (trained on 700k COCONUT/NP structures using FPNet's real OOF bit-flip noise distribution + formula tokens, decoded with exact-formula filtering) the fastest, highest-ROI *de novo* generator for Class-3?

### D4. Multi-Step Reaction-Rule & Biosynthetic Biotransformation Enumeration (Upgrading VT)
* **Paradigm:** Expanding known natural products/metabolites through 1-step and **2-step** curated enzymatic/biosynthetic SMARTS reaction rules (Phase I/II metabolism + plant/microbial NP biosynthesis: O/N/C-methylation, hydroxylation, epoxidation, dehydrogenation, O/C-glycosylation, acylation [acetyl/malonyl/caffeoyl/coumaroyl/feruloyl/galloyl/benzoyl], prenylation/geranylation, sulfation, dimerization/oxidative coupling).
* **Seminal Methods:** **BioTransformer 3.0** (Wishart et al., *NAR* 2022), **MINE 2.0** (Jeffryes / Shebek et al., 2022 — enzymatic expansion of KEGG/MetaCyc/COCONUT), **SyGMa** (Ridder & Wagener — empirical probability-ranked reaction rules), **RetroRules** (Duigou et al.), **ISDB-LOTUS virtual NPs**.
* **Current 0.523 Stack:** Has `VT` (virtual 1-step NP tier with parent-spectrum evidence) + `LightGBM 1-step Biotransformation Analog Channel` + `VT x Analog Agreement` + `AN2 rank-2 analog insert`.
* **Missing / Suboptimal:**
  1. **Strictly 1-step!** Many novel natural products in plant/microbial extracts differ from their closest known COCONUT/GNPS parent by **2 simple steps** (e.g., `+CH2 + O` = methoxylation, `+O + hexose`, `-H2 + O`, `2× methylation`, `glycosylation + acylation` [malonyl-glucoside / caffeoyl-glucoside]).
  2. **Missing Parent-to-Query Fragment-Shift Localization (see D5):** When applying a 1-step or 2-step rule (e.g., O-methylation on a flavonoid with 4 hydroxyl groups), blind enumeration produces 4–15 regioisomers without using the *observed MS2 fragment shifts* to know which ring was methylated!
  3. **Rule Coverage Gaps:** Verify whether current 1-step VT covers key NP-specific reactions: **C-glycosylation**, **malonylation (+86.0004 Da)**, **caffeoyl/feruloyl/coumaroyl/galloyl acylation**, **prenylation (+68.0626 Da)**, **demethylation/deglycosylation (reverse direction!)**, **ring-opening/lactonization**, and **S/N-oxidation**.
* **Literature Keywords & Open Questions:**
  * *Keywords:* `BioTransformer 3.0 SMARTS`, `MINE 2.0 virtual natural product database`, `SyGMa probability-ranked biotransformation`, `2-step enzymatic expansion metabolomics`, `plant secondary metabolite decoration rules`.
  * *Open Questions:* If we expand VT from 1-step to **beam-pruned 2-step** (only expanding parents whose $\Delta m/z$ matches a valid 2-step composite mass difference $\Delta m_1 + \Delta m_2$, and pruning intermediates by forward-simulator / FPNet score), how many new Class-3 hits appear within T4 runtime budget?

### D5. Fragment-Shift-Guided Molecular Graph Surgery & Site-of-Modification Localization
* **Paradigm:** Given a high-similarity analog parent $P$ (from GNPS/MassBank/COCONUT or test-set neighbor) with mass shift $\Delta m = m_{\text{query}} - m_P$, align the MS2 fragments of $Q$ and $P$: fragments that *do not shift* identify unmodified substructures; fragments that shift by $+\Delta m$ pinpoint the exact substructure/ring carrying the modification! Combine with bond-cleavage mapping (FIORA/ICEBERG/MetFrag) to rank regioisomeric edit sites directly.
* **Seminal Methods:** **Mass-Shift / Delta-Mass Substructure Localization** (GNPS Analog Localization, **ModiFinder** [Shahneh et al., *Nature Comms* 2024 — localizing structural modifications from MS/MS analog pairs!], **MassQL**, **MetWork**).
* **Current 0.523 Stack:** VT + LightGBM 1-step analog channel score generated analogs globally, and Cell 37 forward-simulates them, but there is **no explicit ModiFinder-style fragment-shift site localization** between the parent spectrum and query spectrum!
* **Missing / Suboptimal:** When a Class-3 novel NP is a 1-step derivative of a known Class-1 library parent, the *exact experimental parent spectrum* is known! Comparing `(S_query - S_parent)` directly against each candidate site's predicted fragment shifts (via `FIORA/ICEBERG(child) - FIORA/ICEBERG(parent)` **delta-spectrum matching!**) cancels out systematic forward-simulator instrument bias!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `ModiFinder modification localization MS/MS`, `analog mass shift regioisomer localization`, `differential spectrum matching forward simulation`, `MetWork in silico metabolization`.
  * *Open Questions:* **Breakthrough Idea:** For every VT/analog candidate $C$ derived from a parent $P$ that has an experimental spectrum $S_P$, does scoring **$\Delta\text{sim}\big(S_Q - S_P,\; \hat{S}(C) - \hat{S}(P)\big)$** (differential forward simulation, canceling timsTOF/instrument error!) dramatically outperform direct $\text{sim}(S_Q, \hat{S}(C))$ on regioisomer ranking?

### D6. Generate-and-Verify / Evolutionary Test-Time Search (Guided by Forward Simulators)
* **Paradigm:** Treating *de novo* generation + virtual enumeration as a **Test-Time Compute Scaling** search loop: start from top retrieved Class-2/VT scaffolds, apply chemically valid mutations/reactions (matching target formula $F$), and optimize structures using an ensemble verifier (FPNet log-odds + FIORA/ICEBERG/IsomerFormer forward score + NP-likeness) via Genetic Algorithm / MCTS / Beam Search.
* **Seminal Methods:** **MolForge / MCTS-MS**, **Evolutionary / Genetic Graph Editing for MS/MS**, **Best-of-N Forward-Verified De Novo Generation** (MassSpecGym 2025–2026 verification paradigms).
* **Current 0.523 Stack:** Cell 37 already functions as a strong verifier (ICEBERG + GLACIER + FIORA + FraGNNet + IsomerFormer), *but* only verifies fixed upstream candidates; it never feeds back to propose/refine Class-3 isomers!
* **Missing / Suboptimal:** Only needs to run on the ~15–25% of test queries with **low calibrated Class-1/2 confidence** (COSMIC-style gating), keeping T4 inference budget tiny (<15–20 min total).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `test-time search de novo MS/MS`, `forward simulator guided molecular generation`, `genetic algorithm structure elucidation mass spectrometry`, `Best-of-N reranking DiffMS ICEBERG`.
  * *Open Questions:* For queries where max Class-1/2 calibrated confidence < $\tau$, can a fast 2–3 generation formula-preserving local-edit search (or Best-of-50 DiffMS/MSNovelist + 2-step VT) verified by FIORA/IsomerFormer rescue Class-3 MRR without hurting Class-1/2?

---

## Bottleneck (E): Forward Simulation, Calibration, Listwise Reranking, Multi-Spectrum & Transductive Inference

### E1. Forward MS/MS Simulation Diversity & Negative-Mode / Rearrangement Fidelity
* **Paradigm:** Ensembling structurally orthogonal forward spectrum predictors:
  1. *Autoregressive Fragmentation DAGs:* **ICEBERG 2.1**, **GLACIER**, **FraGNNet**
  2. *Local Bond-Cleavage GNNs:* **FIORA** (fast GPU edge-cleavage probabilities, strong in Neg & Pos)
  3. *Subformula-Vocabulary GNNs:* **GrAFF-MS**, **SCARF** (directly predict rearrangement & non-simple-bond-cleavage subformulas!)
  4. *Graph Transformers (Global Attention):* **MassFormer**, **IsomerFormer (Model A)**
  5. *Quantum / Semiempirical / Rule-Based:* **CFM-ID 4.0**, **MetFrag**, **QCxMS2** (too slow for Kaggle T4, useful only as training/distillation insight).
* **Current 0.523 Stack:** Cell 37 (+0.010 LB) uses Pos `[ICEBERG 2.1, GLACIER, Model A (IsomerFormer 44M), OOF Meta]` and Neg `[Model B (FIORA-CASMI26 -> v2 training), FraGNNet, Model A, OOF Meta]`.
* **Missing / Suboptimal:**
  1. **Asymmetry:** Why is `Model B (FIORA v2)` + `FraGNNet` Neg-only, and `ICEBERG 2.1` + `GLACIER` Pos-only? FIORA natively excels in **both Pos and Neg** (and is blazing fast on T4!); adding FIORA v2 to Pos and checking ICEBERG/SCARF/GrAFF-MS coverage on Neg adds massive architectural diversity!
  2. **Rearrangement Ions:** Bond-cleavage models (FIORA, MetFrag, pure cleavage DAGs) miss common NP rearrangements (Retro-Diels-Alder [RDA] in flavonoids/coumarins, McLafferty, skeletal H-transfers, CO/CO2 ring contractions). **GrAFF-MS / SCARF** (formula-vocabulary predictors) naturally capture rearrangement peaks!
  3. **Spectrum Comparison Metric in Reranking:** Are Cell 37 forward models scored only by a single cosine metric, or by a **multi-metric vector** (Weighted Spectral Entropy, Unweighted Cosine, Root-Intensity Cosine, Neutral-Loss Cosine, Peak-Recall / Precision, Precursor-Masked Cosine, Top-10 Peak Overlap, Fragment-Mass-Error Weighted Score)?
* **Literature Keywords & Open Questions:**
  * *Keywords:* `GrAFF-MS subformula spectrum prediction`, `SCARF tandem mass spectrum prediction`, `FIORA positive negative mode`, `Retro-Diels-Alder prediction MS/MS`, `multi-metric forward spectrum scoring`.
  * *Open Questions:* (1) How much Pos-mode lift does adding **FIORA v2** (and multi-metric entropy + neutral-loss + root-cosine scoring of ICEBERG/GLACIER/FIORA predictions) add to Cell 37? (2) Does a compact **SCARF/GrAFF-MS rearrangement-capable predictor** complement bond-cleavage models on polyphenol/terpenoid isomers?

### E2. Score Calibration, Confidence Estimation & Tail-Safe Mixture-of-Experts Fusion
* **Paradigm:** Estimating the calibrated probability that a query belongs to Class-1 (exact library hit), Class-2 (in DB), or Class-3 (novel/VT), and fusing heterogeneous rankers **without Z-score tail inversion** or uncalibrated cross-query drift.
* **Seminal Methods:** **COSMIC** (Hoffmann et al., *Nature Biotech* 2022 — SVM/Platt confidence scoring of structural hits using score gap $s_1 - s_2$, score entropy, candidate-pool size, peak count, mass error), **Plackett-Luce / Temperature-Scaled Softmax Fusion**, **Query-Adaptive Mixture-of-Experts (MoE) Gating**.
* **Current 0.523 Stack:** Hit the `gl_fuse._z()` tail inversion bug during partial-list reranking; uses static/regime weights across Pos/Neg.
* **Missing / Suboptimal:**
  1. **Z-score (`_z()`) Pathology:** Within-query Z-scoring explodes when candidate lists have low variance (e.g., 5 nearly-identical isomers or partial lists) or outlier tails, causing a mediocre model to hijack rank 1 or invert the tail! **Temperature-calibrated log-probabilities / Softmax / Plackett-Luce / Rank-Preserving Monotonic Calibration** (or bounded logistic scaling against *global* + *within-query* percentiles) eliminates tail inversion completely.
  2. **COSMIC-Style Confidence Gating:** A query with a 0.94 Flash-Entropy GNPS match (Class-1) needs totally different fusion weights than a query with max library sim 0.35 (Class-2) or a query whose best DB candidate fails MS2 subformula explanation (Class-3 → activate VT/De Novo boost!).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `COSMIC confidence score metabolomics`, `Plackett-Luce rank fusion`, `query-adaptive mixture of experts reranking`, `calibrated probability fusion information retrieval`, `score normalization tail inversion`.
  * *Open Questions:* Can a **COSMIC-style query-regime classifier** (predicting $P(\text{Class-1}), P(\text{Class-2}), P(\text{Class-3})$ from score-gap, library entropy, explained MS2 intensity, and candidate count) gate fusion weights and safely blend VT/*de novo* candidates into Top-25 without hurting Class-1/2?

### E3. Listwise & Pairwise Reranking (Directly Optimizing MRR@25)
* **Paradigm:** Moving from pointwise scoring (scoring each candidate $c_i$ independently) to **listwise / pairwise learning-to-rank** that explicitly compares all 25–100 competing isomers simultaneously and directly optimizes MRR@25!
* **Seminal Methods:**
  * *GBDT Listwise/Pairwise:* **LambdaMART / LambdaRank / YetiRank** (`rank:ndcg` or custom **MRR-gradient LambdaLoss**: $\Delta\text{MRR}_{ij} = \left|\frac{1}{r_i} - \frac{1}{r_j}\right|$ — note that standard NDCG underweights Rank 1 vs Rank 2 compared to MRR, where $1/1 - 1/2 = 0.50$ is half the entire score!!).
  * *Neural Listwise / Set-Attention:* **SetRank / Cross-Candidate Transformer Reranker** (feeding the feature matrix + pairwise Tanimoto/MCS similarity matrix of all $K$ candidates through self-attention layers trained with **ListNet / ListMLE / Softmax Cross-Entropy / ApproxMRR loss**!).
  * *Pairwise Isomer Cross-Encoder:* Directly scoring $(S, c_i, c_j)$ on the *differential fragments* predicted uniquely by $c_i$ vs $c_j$ (focusing exclusively on diagnostic peaks where isomer $i$ and isomer $j$ disagree!).
* **Current 0.523 Stack:** Cell 37 `OOF Meta (XGB+CatBoost)` is pointwise (or binary logloss) on `fpnet_fold0 + MetFrag-lite + NP/mass`, then linearly fused with forward simulators.
* **Missing / Suboptimal:**
  1. **Metric Mismatch:** Binary logloss / pointwise regression treats rank 1 vs 2 the same as rank 15 vs 16. **MRR-weighted Softmax Cross-Entropy (ListNet)** or **Custom MRR-LambdaRank** puts massive gradient focus on the Rank 1 vs Rank 2 boundary!
  2. **Missing Intra-List Context Features:** A candidate's true probability depends heavily on *who else is in the candidate list*: (a) **score margin to #1 and #2** for every model (ICEBERG, FIORA, FraGNNet, IsomerFormer, FPNet), (b) **structural cluster density** (mean Tanimoto to top-5 other candidates — if 8 analogs/isomers in the list cluster around one scaffold, that scaffold is much more likely!), (c) **diagnostic peak exclusivity** (peaks in $S_Q$ explained *exclusively* by candidate $c_i$ and *not* by the other top-10 isomers!).
  3. **Pairwise Differential Forward Comparison (Top-5 Tournament):** Between the top 5–10 competing isomers, compute the **symmetric difference of predicted spectra** $\hat{S}(c_i) - \hat{S}(c_j)$ and test which isomer explains the *discriminating peaks* actually present in $S_Q$!
* **Literature Keywords & Open Questions:**
  * *Keywords:* `SetRank listwise transformer reranking`, `ApproxMRR loss learning to rank`, `LambdaRank MRR gradient`, `diagnostic peak exclusivity isomer disambiguation`, `ListMLE Plackett-Luce metabolomics`.
  * *Open Questions:* (1) How much MRR@25 lift does replacing pointwise Meta + linear fusion in Cell 37 with a **unified Listwise Set-Transformer + MRR-LambdaMART Meta-Reranker** over *all* upstream + forward-simulator + intra-list-margin + diagnostic-peak-exclusivity features give? (2) Does a **Top-10 Pairwise Differential-Peak Tournament** break ties among close regioisomers?

### E4. Multi-Spectrum, Multi-Collision-Energy & Dual-Polarity Aggregation
* **Paradigm:** Exploiting multiple spectra of the same compound (different collision energies, multiple adducts `[M+H]+`/`[M+Na]+`/`[M-H]-`, or Pos+Neg paired features) jointly rather than treating each spectrum in isolation.
* **Seminal Methods:** **Multi-CE Attention Pooling**, **Joint Pos+Neg Forward/Inverse Scoring** (combining `ICEBERG/GLACIER(Pos)` + `FIORA/FraGNNet(Neg)` likelihoods for paired ions), **Merged vs Per-CE Ensemble Scoring**.
* **Current 0.523 Stack:** Uses `Dual-Mode Mass Sync` upstream.
* **Missing / Suboptimal:** Check whether Cell 37 **jointly propagates calibrated log-likelihoods between Pos and Neg paired spectra** (from `Dual-Mode Mass Sync`!) *after* forward simulation — since Pos ICEBERG/GLACIER and Neg FIORA/FraGNNet provide nearly independent chemical evidence for the exact same neutral molecule! Also check if test compounds have multiple CEs or adduct spectra that can be jointly pooled at the log-likelihood level.
* **Literature Keywords & Open Questions:**
  * *Keywords:* `multi-collision energy MS/MS fusion`, `positive negative mode joint metabolite identification`, `multi-adduct bayesian evidence aggregation`.
  * *Open Questions:* For test pairs linked by `Dual-Mode Mass Sync`, how much MRR@25 lift does **post-Cell-37 joint Pos+Neg log-probability fusion** add on top of upstream mass sync?

### E5. Test-Time Transductive & Molecular-Network Inference
* **Paradigm:** Exploiting the joint structure of the entire unlabeled test set at inference time via graph-based label propagation, belief propagation, and global assignment constraints.
* **Seminal Methods:** **NAP (Network Annotation Propagation)** (da Silva et al., *Anal. Chem.* 2018 — reranking candidate lists so spectrally connected nodes share high structural Tanimoto!), **MetDNA2** (Zhou et al., *Nature Comms* 2022), **Factor-Graph / Loopy Belief Propagation over Test-Set Molecular Network**, **Optimal Transport / Sinkhorn / Linear Sum Assignment (LSA)** for uniqueness constraints.
* **Current 0.523 Stack:** Has `N-1c` molecular network upstream and `UNIQ` test-set uniqueness heuristic.
* **Missing / Suboptimal:**
  1. **Post-Cell-37 NAP (Structural Consensus Reranking):** Upstream `N-1c` operates *before* Cell 37 forward simulation! Once Cell 37 produces sharp, calibrated posteriors $P(c \mid S_u)$ for every test spectrum $u$, running **1–2 iterations of NAP / Factor-Graph Belief Propagation** on the test-set spectral network (boosting candidate $c_u$ if spectrally similar test neighbor $v$ has high-posterior candidates $c_v$ with high Tanimoto/MCS similarity and matching $\Delta F$!) transfers high-confidence Class-1/2 isomer accuracy directly onto ambiguous Class-2/3 neighbors!
  2. **Soft Global Uniqueness (Sinkhorn / Bipartite Assignment):** If test compounds are mostly distinct InChIKey14s (verify exact duplication rate on train/CV!), replacing greedy `UNIQ` penalties with **temperature-controlled Sinkhorn / Entropy-Regularized Optimal Transport** (or damped marginal-sum normalization across the test × candidate probability matrix) optimally resolves collisions without greedily damaging confident matches.
* **Literature Keywords & Open Questions:**
  * *Keywords:* `Network Annotation Propagation NAP consensus reranking`, `MetDNA2 recursive network propagation`, `factor graph metabolite identification`, `Sinkhorn optimal transport uniqueness reranking`.
  * *Open Questions:* Does running **Post-Cell-37 NAP + Damped Sinkhorn Uniqueness** on calibrated Cell-37 posteriors yield clean, leak-free transductive MRR@25 lift (especially on Class-2/3 natural product families co-occurring in extracts)?

### E6. Physicochemical, Biosynthetic & Chemical-Plausibility Priors
* **Paradigm:** Incorporating domain priors specific to natural products and mass spectrometry ionization that are orthogonal to fragmentation physics.
* **Seminal Methods:** **NP-Scout / NP-Likeness Score** (Ertl et al.; Sorokina & Steinbeck), **NPClassifier / ClassyFire** (Kim et al., *J. Nat. Prod.* 2021), **LOTUS Taxonomic / Occurrence Frequency Priors**, **Calculated pKa / Charge-State Ionization Plausibility**, **Tautomer Energetic Stability**.
* **Current 0.523 Stack:** Uses `NPX/NPF/E180X` natural-product priors and `NP/mass` inside OOF Meta.
* **Missing / Suboptimal:**
  1. **Ionization-Mode Chemical Plausibility:** Explicit RDKit/SMARTS features for acidic protons (carboxylic acid, phenol, enol, sulfonate, phosphate, tetrazole → Neg-mode viable) vs basic/proton-accepting sites (amines, N-heterocycles, amides, carbonyls → Pos-mode viable) to penalize un-ionizable isomers.
  2. **LOTUS / Literature Occurrence Count (Log-Citation / Bio-Occurrence Prior):** In CASMI 2022 and natural-product benchmarks, log(LOTUS organism count + PubChem bio-literature count) is one of the strongest Class-2 tie-breakers among constitutional isomers (while carefully ensuring it does *not* unfairly crush Class-3 virtual candidates when Class-2 confidence is low!).
* **Literature Keywords & Open Questions:**
  * *Keywords:* `NP-Likeness Ertl natural product prior`, `LOTUS occurrence frequency reranking`, `PubChemLite annotation count CASMI`, `ionization mode functional group plausibility`.
  * *Open Questions:* How should **occurrence/citation priors** be gated by COSMIC confidence so they boost Class-2 isomers without suppressing true Class-3 novel natural products?

---

## Summary: Top 6 Research Themes for the Literature Research Subagent

Prioritized by **expected MRR@25 lift on Class-2 & Class-3 (Private LB)** × **9-day Colab A100 + Kaggle T4 9h feasibility**:

| Priority | Research Theme | Target Bottleneck & Class | Why High-Leverage for 0.523 → 0.574 |
|---|---|---|---|
| **1** | **Calibrated Bayesian FP Scoring + Composite Fingerprints + Subformula/Contrastive Retrieval** (`CSI:FingerID Platt/Bayesian`, `MIST`, `JESTR`, `SpecBridge`, `MassSpecGym v1.5`) | **(C)** Class-2 Recall@25 & Top-1 | Directly attacks the upstream Recall@25 ceiling where raw FPNet + Dual-Neural miss isomers; Platt/Bayesian calibration can be deployed in hours, JESTR/MIST-style isomer-hard-negative encoder in 2–3 days. |
| **2** | **Listwise / Set-Attention MRR Reranking, Diagnostic-Peak Exclusivity & COSMIC Confidence-Gated Fusion** (`SetRank`, `ApproxMRR / MRR-LambdaRank`, `COSMIC`, `Plackett-Luce`, fixing `gl_fuse._z()` tail inversion) | **(E)** Class-1/2/3 MRR@25 | Directly optimizes MRR@25 (heavily weighting Rank 1 vs 2), leverages cross-candidate comparison & diagnostic peaks where competing isomers disagree, and solves tail inversion + safe Class-3 gating. |
| **3** | **Differential Forward Simulation & Modification-Site Localization + 2-Step Biotransformation VT** (`ModiFinder`, `BioTransformer 3.0`, `SyGMa`, `MINE 2.0`, `Δ-spectrum FIORA/ICEBERG`) | **(D)** Class-3 & Analog Recall@25 / Top-1 | Upgrades 1-step VT to 2-step + cancels timsTOF domain shift via differential `(S_Q - S_P)` vs `(Ŝ(C) - Ŝ(P))` regioisomer localization on analog pairs! |
| **4** | **Fast Formula-Constrained De Novo Generation + Generate-and-Verify** (`DiffMS`, `MADGEN`, `MSNovelist`, `MS-BART`, `MS2Mol`, Best-of-N verified by FIORA/ICEBERG/IsomerFormer) | **(D)** Class-3 Novel NPs (outside 711k pool) | Only path to non-zero recall on truly novel Private-LB Class-3 natural products (>1–2 hops from COCONUT); gated selectively on low-COSMIC-confidence queries to fit T4 budget. |
| **5** | **Cross-Instrument Domain Adaptation & Forward-Simulator Diversity / Multi-Metric Scoring** (`FIORA Pos+Neg`, `GrAFF-MS / SCARF` rearrangements, `Flash Entropy Hybrid/Neutral-Loss`, `MS2DeepScore 2.0`, `timsTOF vs Orbitrap`) | **(B + E)** Class-1/2/3 timsNP generalization | Directly explains & fixes the timsNP generalization gap (why DreaMS failed), adds FIORA v2 to Pos + rearrangement-capable predictors + multi-metric entropy/neutral-loss scoring. |
| **6** | **Post-Cell-37 Transductive Network Inference, ZODIAC Formula Propagation & Joint Pos+Neg Posterior Fusion** (`NAP`, `ZODIAC`, `MetDNA2`, `Dual-Mode post-rerank fusion`, `Sinkhorn UNIQ`) | **(A + E)** Class-1/2/3 collective lift | Pure inference-time (zero retraining!) transductive lift: propagates sharp Cell-37 posteriors & exact ΔF edges across the test-set molecular network and Pos/Neg pairs. |
