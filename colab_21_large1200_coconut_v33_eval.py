# -*- coding: utf-8 -*-
"""
colab_21_large1200_coconut_v33_eval.py
======================================
Fast (~5-6 min on Colab L4) 100% ZERO-LEAK LARGE-SCALE (~1,200+ UNSEEN MOLECULES)
BENCHMARK OF V33 COCONUT 477k 3-STAGE RESCUE + ADAPTIVE RANK-2 GUARD!

Constructs a strictly unseen, deduplicated (unique tautomer-canonical InChIKey14)
evaluation set of ~1,200-1,300 molecules combining:
  - `val396` (`246 timsNP` + `150 Fold0`, with real E004 Top-25 candidate panels)
  - `cv_1000` (`191 timsNP` + `310 F0pos` + `336 F0neg`, with real Fold-0 isomer panels
    and zero-leak Model-A OOF baseline ordering)
  - Automatic fallback/top-up from `dmitriigluzdov/casmi26-identity-disjoint-validation-folds`
    (`fold_id == 0`) + `train.parquet` if fewer than 1,100 unique InChIKey14s are available.

100% STRICT ZERO-LEAK MODEL STACK across EVERY Fold-0 / cv_1000 / val396 molecule:
  - Stage 1 & 2: `best_dreams_fold0.pt` (DM1) + `best_dreams_v2_balanced_np_cv.pt` (DM2)
  - Stage 3:     `best_validation_v10_fwdfrag.pt` (V10-FwdFrag; held out Fold-0 + cv_1000 + val396!)
    (Note: intentionally uses the single-seed strictly-unseen CV checkpoints rather than
     full_refit/fold1 checkpoints so ZERO molecules in the ~1,200 benchmark were ever trained on.)

Measures & Outputs:
  1. COCONUT 477k Mass Coverage (+-5/10 ppm), Stage-1 Top-60 Recall, Stage-2 Top-15 Recall,
     and Stage-3 (w_V10 = 0.00 / 0.50 / 0.85 [V33] / 1.00) Blind Rescue MRR, R@1, R@3, R@10
     broken out by `ALL`, `timsNP`, `F0pos`, `F0neg`, `val_Fold0`, `POS_only`, `NEG_only`.
  2. Exact `V33` Weak-Group Simulation (w_V10=0.85 + Adaptive Rank-2 Guard:
     promote COCONUT #1 into Rank 2 iff `V10(coco#1) > V10(L[1])`, else LOCK=2):
       - Missing-from-Pool Rescue (truth removed from L -> pure weak missing rescue)
       - In-Pool Missed-R1 Panels (ik14(L[0]) != truth_ik14, realistic hard/weak slice)
       - L[1] == Truth Collateral Survival Audit under Adaptive R2 Guard
       - Projected net delta across ~250 unseen weak-group molecules at missing rates 40%/55%/70%.
"""
import gc
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

t0 = time.time()
LOCAL = Path('/content/holdout_250_lab')
LOCAL.mkdir(parents=True, exist_ok=True)
VAL_DIR = LOCAL / 'val396'
COCO_DIR = LOCAL / 'coconut477k'
DM1_DIR = LOCAL / 'dm1'
DM2_DIR = LOCAL / 'dm2'
V10_DIR = LOCAL / 'v10_kit'

for d, slug in [
    (VAL_DIR, 'rohanalexbimal/casmi26-offline-val396-cache-v1'),
    (COCO_DIR, 'coltondowning/natural-product-structure-library-full'),
    (DM1_DIR, 'rohanalexbimal/casmi26-dreams-dualhead-v1'),
    (DM2_DIR, 'rohanalexbimal/casmi26-dreams-v2'),
    (V10_DIR, 'jnliang/casmi26-scorer-v10-fwdfrag'),
]:
    if not d.exists() or not any(d.iterdir()):
        d.mkdir(parents=True, exist_ok=True)
        print(f'[DL] {slug} -> {d}', flush=True)
        subprocess.run(
            [sys.executable, '-m', 'kaggle.cli', 'datasets', 'download', '-d', slug, '-p', str(d), '--unzip'],
            check=True,
        )

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = torch.bfloat16 if (DEV.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
print(f'[SETUP] Device={DEV} | AMP={AMP}', flush=True)

# ── Mount Google Drive if present/available for cv_1000 cached benchmark ──
DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
if not (DRIVE_A / 'cv' / 'cv_1000_queries.parquet').is_file() and not Path('/content/drive/MyDrive').is_dir():
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
    except Exception as _ex:
        print(f'[DRIVE SKIP] {_ex}', flush=True)

te = rdMolStandardize.TautomerEnumerator()
te.SetMaxTautomers(64)
te.SetMaxTransforms(64)
_ikc = {}


def ik14(s: str) -> str:
    if s in _ikc:
        return _ikc[s]
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None:
        _ikc[s] = ''
        return ''
    try:
        m = te.Canonicalize(m)
    except Exception:
        pass
    Chem.RemoveStereochemistry(m)
    k = Chem.MolToInchiKey(m)[:14]
    _ikc[s] = k
    return k


ADDUCT_DELTA = {
    '[M+H]+': (-1.007276, 1.0),
    '[M-H]-': (+1.007276, 1.0),
    '[M+Na]+': (-22.989218, 1.0),
    '[M+NH4]+': (-18.033823, 1.0),
    '[M+K]+': (-38.963158, 1.0),
    '[M+H-H2O]+': (+17.003289, 1.0),
    '[M-H2O+H]+': (+17.003289, 1.0),
    '[M+CH2O2-H]-': (-44.998201, 1.0),
    '[M+FA-H]-': (-44.998201, 1.0),
    '[M+HCOO]-': (-44.998201, 1.0),
    '[M+Cl]-': (-34.969402, 1.0),
    '[M-H2O-H]-': (+19.017841, 1.0),
    '[M-H-H2O]-': (+19.017841, 1.0),
    '[M+CH3COO]-': (-59.013851, 1.0),
    '[M+Hac-H]-': (-59.013851, 1.0),
}

# ── STEP 1: Build Large Deduplicated (~1,200+ Unique InChIKey14) Zero-Leak Benchmark ──
records = {}   # uid -> dict(truth_smi, ik14, tag, is_neg, panel_top25)
rows_by_uid = {}
seen_ik = set()

# 1A) val396 (396 mols: 246 val_timsNP + 150 val_Fold0)
VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))['prefusion']
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
val_g = {str(m): list(g.itertuples(index=False)) for m, g in VAL_DF.groupby('molecule_id', sort=False)}

n_val_added = 0
for mid in sorted(VAL_TRUTH.keys()):
    info = VAL_TRUTH[mid]
    tsmi = str(info['smiles'])
    tk = ik14(tsmi)
    rlist = val_g.get(mid, [])
    if not tk or tk in seen_ik or not rlist:
        continue
    seen_ik.add(tk)
    is_tnp = (info.get('bench') == 'timsNP') or str(info.get('source', '')).startswith('tims') or mid.startswith('val_tnp_')
    tag = 'val_timsNP' if is_tnp else 'val_Fold0'
    is_neg = any(
        str(getattr(r, 'ionization_mode', '') or '').strip().lower().startswith('n')
        or str(getattr(r, 'adduct', '') or '').strip().endswith('-')
        for r in rlist
    )
    uid = f'V::{mid}'
    records[uid] = {
        'truth_smi': tsmi,
        'ik14': tk,
        'tag': tag,
        'is_neg': is_neg,
        'panel': [str(s) for s in E004.get(mid, [])[:25]],
    }
    rows_by_uid[uid] = rlist
    n_val_added += 1

# 1B) cv_1000 from Drive (837 mols: timsNP, F0pos, F0neg)
CV_Q_P = DRIVE_A / 'cv' / 'cv_1000_queries.parquet'
CV_P_P = DRIVE_A / 'cv' / 'cv_1000_isomer_panels.parquet'
CV_M_P = DRIVE_A / 'cv' / 'cv_1000_modelA_oof.parquet'
n_cv_added = 0
n_cv_dup = 0
if CV_Q_P.is_file() and CV_P_P.is_file():
    cv_q = pd.read_parquet(CV_Q_P)
    cv_p = pd.read_parquet(CV_P_P)
    ma_map = {}
    if CV_M_P.is_file():
        ma_oof = pd.read_parquet(CV_M_P)
        ma_map = {(str(m), str(s)): float(v) for m, s, v in zip(ma_oof.molecule_id, ma_oof.smiles, ma_oof.modelA_comb)}
    cv_g = {str(m): list(g.itertuples(index=False)) for m, g in cv_q.groupby('molecule_id', sort=False)}
    for mid, grp in cv_p.groupby('molecule_id', sort=False):
        mid_s = str(mid)
        trows = grp.loc[grp['is_truth'] == 1, 'smiles'].astype(str).tolist()
        rlist = cv_g.get(mid_s, [])
        if not trows or not rlist:
            continue
        tsmi = trows[0]
        tk = ik14(tsmi)
        if not tk:
            continue
        if tk in seen_ik:
            n_cv_dup += 1
            continue
        seen_ik.add(tk)
        st = str(grp['split_tag'].iloc[0]) if 'split_tag' in grp.columns else 'cv_Fold0'
        if not st.startswith('cv_'):
            st = f'cv_{st}'
        cands = grp['smiles'].astype(str).tolist()
        if ma_map:
            cands = sorted(cands, key=lambda s: -ma_map.get((mid_s, s), -1e9))
        is_neg = (st == 'cv_F0neg') or any(
            str(getattr(r, 'ionization_mode', '') or '').strip().lower().startswith('n')
            or str(getattr(r, 'adduct', '') or '').strip().endswith('-')
            for r in rlist
        )
        uid = f'C::{mid_s}'
        records[uid] = {
            'truth_smi': tsmi,
            'ik14': tk,
            'tag': st,
            'is_neg': is_neg,
            'panel': cands[:25],
        }
        rows_by_uid[uid] = rlist
        n_cv_added += 1

# 1C) Optional Fold-0 top-up from identity-disjoint folds if < 1,100 unique molecules OR local train.parquet exists
n_f0_extra = 0
TRAIN_PQ = next(
    (p for p in (Path('/content/ice_ft_work/comp/train.parquet'), Path('/content/dreams_v2_work/comp/train.parquet'), LOCAL / 'comp' / 'train.parquet') if p.is_file()),
    None,
)
TARGET_MIN_N = 1250
if len(records) < 1100 or (TRAIN_PQ is not None and len(records) < TARGET_MIN_N):
    print(f'[TOP-UP] Current unique={len(records)}; checking Fold-0 extra molecules (target={TARGET_MIN_N})...', flush=True)
    fdir = LOCAL / 'folds'
    fdir.mkdir(parents=True, exist_ok=True)
    sp_hits = list(fdir.rglob('structures.parquet'))
    if not sp_hits:
        subprocess.run(
            [sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
             'dmitriigluzdov/casmi26-identity-disjoint-validation-folds', '-p', str(fdir), '--unzip'],
            check=True,
        )
        sp_hits = list(fdir.rglob('structures.parquet'))
    fdf = pd.read_parquet(sp_hits[0])
    # Strictly Fold 0 molecules NOT overlapping anything already in seen_ik or its identity_group!
    excl_extra = set(seen_ik)
    if 'identity_group' in fdf.columns:
        hit_g = set(fdf.loc[fdf['inchikey14'].astype(str).str[:14].isin(excl_extra), 'identity_group'].astype(str))
        excl_extra |= set(fdf.loc[fdf['identity_group'].astype(str).isin(hit_g), 'inchikey14'].astype(str).str[:14])
    fcol = next((c for c in ('fold_identity', 'fold', 'fold_id', 'val_fold') if c in fdf.columns), None)
    assert fcol is not None, f'No fold column in {list(fdf.columns)}'
    f0_cand_iks = set(fdf.loc[fdf[fcol] == 0, 'inchikey14'].astype(str).str[:14])
    f0_cand_iks -= excl_extra

    if TRAIN_PQ is None:
        comp_dir = LOCAL / 'comp'
        comp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, '-m', 'kaggle.cli', 'competitions', 'download',
             '-c', 'enveda-CASMI26-molecule-id-mass-spectra', '-f', 'train.parquet', '-p', str(comp_dir)],
            check=True,
        )
        z_p = comp_dir / 'train.parquet.zip'
        if z_p.is_file():
            import zipfile
            with zipfile.ZipFile(z_p, 'r') as zf:
                zf.extractall(comp_dir)
            z_p.unlink()
        TRAIN_PQ = comp_dir / 'train.parquet'

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(TRAIN_PQ))
    want_cols = ['normalized_smiles', 'inchikey14', 'ingest_lib', 'precursor_mz', 'precursor_error_ppm',
                 'adduct', 'ionization_mode', 'collision_energy_ev', 'instrument_type', 'ms2_mzs', 'ms2_normalized_intensities']
    need_n = TARGET_MIN_N - len(records)
    # Pre-select balanced Fold-0 target keys from fdf first so we only collect spectra for ~need_n molecules!
    rng_f0 = np.random.default_rng(20261213)
    sel_f0_list = sorted(f0_cand_iks)
    rng_f0.shuffle(sel_f0_list)
    pick_iks = set(sel_f0_list[:max(need_n * 3, 2500)])
    f0_bucket = defaultdict(list)
    f0_smi = {}
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=want_cols).to_pandas()
        df = df[df['inchikey14'].astype(str).str[:14].isin(pick_iks)]
        if df.empty:
            continue
        if 'precursor_error_ppm' in df.columns:
            df = df[df['precursor_error_ppm'].isna() | (df['precursor_error_ppm'].abs() <= 10.0)]
        for r in df.itertuples(index=False):
            ad = str(getattr(r, 'adduct', '') or '').strip().replace(' ', '')
            if ad not in ADDUCT_DELTA:
                continue
            pmz = float(getattr(r, 'precursor_mz', 0.0) or 0.0)
            if not math.isfinite(pmz) or pmz < 80.0 or pmz > 1500.0:
                continue
            mz = np.asarray(r.ms2_mzs, dtype=np.float32).reshape(-1)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
            if min(len(mz), len(it)) < 4:
                continue
            raw_ik = str(r.inchikey14)[:14]
            smi = str(r.normalized_smiles)
            tk = ik14(smi)
            if not tk or tk in seen_ik or (raw_ik != tk and raw_ik in excl_extra):
                continue
            if len(f0_bucket[tk]) < 16:
                f0_bucket[tk].append(r)
            f0_smi[tk] = smi
    keys_f0 = sorted(f0_bucket.keys())
    rng_f0.shuffle(keys_f0)
    for tk in keys_f0[:need_n]:
        seen_ik.add(tk)
        rlist = f0_bucket[tk][:16]
        is_neg = any(
            str(getattr(r, 'ionization_mode', '') or '').strip().lower().startswith('n')
            or str(getattr(r, 'adduct', '') or '').strip().endswith('-')
            for r in rlist
        )
        uid = f'F0::{tk}'
        records[uid] = {
            'truth_smi': f0_smi[tk],
            'ik14': tk,
            'tag': 'extra_Fold0',
            'is_neg': is_neg,
            'panel': [],
        }
        rows_by_uid[uid] = rlist
        n_f0_extra += 1

ALL_UIDS = sorted(records.keys())
tag_counts = defaultdict(int)
for u in ALL_UIDS:
    tag_counts[records[u]['tag']] += 1
n_pos_all = sum(1 for u in ALL_UIDS if not records[u]['is_neg'])
n_neg_all = sum(1 for u in ALL_UIDS if records[u]['is_neg'])
print(f'\n[BENCH BUILT] total={len(ALL_UIDS)} unique InChIKey14s '
      f'(val396={n_val_added}, cv1000={n_cv_added} [dedup={n_cv_dup}], extra_F0={n_f0_extra})', flush=True)
print(f'              by_tag={dict(sorted(tag_counts.items()))} | POS={n_pos_all}, NEG={n_neg_all}', flush=True)

# ── Compute Neutral Mass per UID ──
neutral_m = {}
for uid in ALL_UIDS:
    ms = []
    for r in rows_by_uid[uid]:
        ad = str(getattr(r, 'adduct', '') or '').strip().replace(' ', '')
        pmz = float(getattr(r, 'precursor_mz', 0.0) or 0.0)
        if ad in ADDUCT_DELTA and math.isfinite(pmz) and pmz > 30.0:
            sh, dv = ADDUCT_DELTA[ad]
            ms.append((pmz + sh) / dv)
    if ms:
        neutral_m[uid] = float(np.median(ms))

sys.path.insert(0, str(DM1_DIR))
sys.path.insert(0, str(DM2_DIR))
sys.path.insert(0, str(V10_DIR))
import dreams_infer as dm1
import dreams_v2_infer as dm2
import magma_v2_kit as mk
import v6_phys_kit as kit6
import v10_fwdfrag_kit as kit10

# ── Load COCONUT 477k Library ──
coco_df = pd.read_parquet(COCO_DIR / 'structures.parquet', columns=['smiles', 'inchikey14', 'exact_mass'])
coco_morg = np.load(COCO_DIR / 'morgan_2048_r2.npy', mmap_mode='r')
coco_macc = np.load(COCO_DIR / 'maccs_166.npy', mmap_mode='r')
coco_masses = coco_df['exact_mass'].to_numpy(dtype=np.float64)
coco_smis = coco_df['smiles'].astype(str).to_numpy()
coco_ik14 = coco_df['inchikey14'].astype(str).str[:14].to_numpy()
coco_ord = np.argsort(coco_masses)
coco_msort = coco_masses[coco_ord]


def query_ppm(nm, ppm):
    if nm is None or nm <= 30.0:
        return np.empty(0, dtype=np.int64)
    tol = max(0.002, nm * ppm * 1e-6)
    lo = int(np.searchsorted(coco_msort, nm - tol, 'left'))
    hi = int(np.searchsorted(coco_msort, nm + tol, 'right'))
    return coco_ord[lo:hi]


# ── Encode Query Spectra (100% Zero-Leak Fold-0 Checkpoints ONLY) ──
print('\n[SPECTRA] Encoding query spectra with zero-leak DM1 (fold0) + DM2 (bal_np_cv)...', flush=True)
d1_specs, d1_sl, d2_specs, d2_sl = [], {}, [], {}
for uid in ALL_UIDS:
    s0, s02 = len(d1_specs), len(d2_specs)
    for rf in rows_by_uid[uid][:32]:
        pmz = float(getattr(rf, 'precursor_mz', 0.0) or 0.0)
        if not math.isfinite(pmz) or pmz <= 30.0 or pmz > 2000.0:
            continue
        ma = np.asarray(rf.ms2_mzs, dtype=np.float32).reshape(-1)
        ia = np.asarray(rf.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
        nn = min(len(ma), len(ia))
        ok = np.isfinite(ma[:nn]) & np.isfinite(ia[:nn]) & (ma[:nn] > 0.0) & (ia[:nn] > 0.0)
        if int(ok.sum()) < 3:
            continue
        af = str(getattr(rf, 'adduct', '') or '')
        ins = getattr(rf, 'instrument_type', '')
        pol_v = getattr(rf, 'ionization_mode', None)
        ce_v = getattr(rf, 'collision_energy_ev', getattr(rf, 'collision_energy_orig', None))
        d1_specs.append((dm1.prepare_dreams_spectrum(ma[:nn][ok], ia[:nn][ok], pmz),
                         dm1.parse_is_pos(pol_v, af), dm1.parse_adduct_id(af),
                         dm1.parse_instr_id(ins), dm1.parse_ce_ev(ce_v)))
        d2_specs.append((dm2.prepare_dreams_spectrum(ma[:nn][ok], ia[:nn][ok], pmz),
                         dm2.parse_is_pos(pol_v, af), dm2.parse_adduct_id(af),
                         dm2.parse_instr_id(ins), dm2.parse_ce_ev(ce_v)))
    if len(d1_specs) > s0:
        d1_sl[uid] = (s0, len(d1_specs))
    if len(d2_specs) > s02:
        d2_sl[uid] = (s02, len(d2_specs))

dm1_ckpt = str(DM1_DIR / 'best_dreams_fold0.pt')
dm1_mod, dm1_meta = dm1.load_dreams_checkpoint(dm1_ckpt, device=DEV)
prior_acc = dm1_meta['fp_prior'].float().cpu() if 'fp_prior' in dm1_meta else torch.full((4096,), 0.05)
ems1, fps1 = [], []
with torch.inference_mode():
    for i0 in range(0, len(d1_specs), 128):
        ch = d1_specs[i0:i0 + 128]
        Lmax = max(len(x[0]) for x in ch)
        spt = torch.zeros((len(ch), Lmax, 2), dtype=torch.float32)
        for bi, x in enumerate(ch):
            spt[bi, :len(x[0])] = torch.from_numpy(x[0])
        pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
        add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
        ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
        ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            fp_p, em = dm1_mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
        ems1.append(em.float().cpu())
        fps1.append(torch.sigmoid(fp_p.float()).cpu())
em1a = torch.cat(ems1)
fp1a = torch.cat(fps1)
dm1_qem = {u: torch.nn.functional.normalize(em1a[a:b].mean(0, keepdim=True), dim=-1)[0] for u, (a, b) in d1_sl.items()}
fp_sum = {u: fp1a[a:b].mean(0) for u, (a, b) in d1_sl.items()}
del dm1_mod, ems1, fps1, em1a, fp1a

dm2_mod, _ = dm2.load_dreams_v2_checkpoint(str(DM2_DIR / 'best_dreams_v2_balanced_np_cv.pt'), device=DEV)
ems2 = []
with torch.inference_mode():
    for i0 in range(0, len(d2_specs), 128):
        ch = d2_specs[i0:i0 + 128]
        Lmax = max(len(x[0]) for x in ch)
        spt = torch.zeros((len(ch), Lmax, 2), dtype=torch.float32)
        for bi, x in enumerate(ch):
            spt[bi, :len(x[0])] = torch.from_numpy(x[0])
        pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
        add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
        ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
        ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            _, em2 = dm2_mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
        ems2.append(em2.float().cpu())
em2a = torch.cat(ems2)
dm2_qem = {u: torch.nn.functional.normalize(em2a[a:b].mean(0, keepdim=True), dim=-1)[0] for u, (a, b) in d2_sl.items()}
del dm2_mod, ems2, em2a
torch.cuda.empty_cache()

# ── Stage-1: Exact Mass + Head-1 Top-60 ──
print('[STAGE-1] Querying COCONUT 477k exact mass + Head-1 Top-60...', flush=True)
t_s1 = time.time()
prior_2214 = torch.cat([prior_acc[:2048], prior_acc[3930:4096]], dim=0).clamp(1e-4, 1.0 - 1e-4).numpy()
mass_hits, s1_hits = {}, {}
prefilt, uniq_smis = {}, set()
for uid in ALL_UIDS:
    tk = records[uid]['ik14']
    ix = query_ppm(neutral_m.get(uid), 5.0)
    if len(ix) == 0:
        ix = query_ppm(neutral_m.get(uid), 10.0)
    if len(ix) == 0:
        mass_hits[uid] = False
        s1_hits[uid] = False
        continue
    _, up = np.unique(coco_ik14[ix], return_index=True)
    ix = ix[np.sort(up)]
    # note: use canonical ik14 match via fast check first (coco_ik14 == tk) or tautomers in top candidates
    mass_hits[uid] = bool(np.any(coco_ik14[ix] == tk))
    if uid not in fp_sum:
        s1_hits[uid] = False
        continue
    qfp = fp_sum[uid].numpy()
    p_cat = np.concatenate([np.clip(qfp[:2048], 1e-5, 1.0 - 1e-5), np.clip(qfp[3930:4096], 1e-5, 1.0 - 1e-5)], axis=0)
    dw = (np.log(p_cat / prior_2214) - np.log((1.0 - p_cat) / (1.0 - prior_2214))).astype(np.float32)
    Xm = np.unpackbits(np.asarray(coco_morg[ix], dtype=np.uint8), axis=1, bitorder='big')[:, :2048].astype(np.float32)
    Xa = np.unpackbits(np.asarray(coco_macc[ix], dtype=np.uint8), axis=1, bitorder='big')[:, 1:167].astype(np.float32)
    Xc = np.concatenate([Xm, Xa], axis=1)
    lo_sc = (Xc @ dw) + float(np.log((1.0 - p_cat) / (1.0 - prior_2214)).sum())
    inter = Xc @ p_cat.astype(np.float32)
    tani = inter / np.maximum(Xc.sum(axis=1) + float(p_cat.sum()) - inter, 1e-6)

    def _zn(v):
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)

    h1 = (0.65 * _zn(lo_sc) + 0.35 * _zn(tani)) if len(ix) >= 2 else lo_sc
    tk_idx = np.argsort(-h1)[:60]
    sel = [(str(coco_smis[ix[j]]), str(coco_ik14[ix[j]])) for j in tk_idx]
    prefilt[uid] = sel
    s1_hits[uid] = any((ik14(sm) or ik) == tk for sm, ik in sel)
    for sm, _ in sel:
        uniq_smis.add(sm)
print(f'[STAGE-1 DONE in {time.time()-t_s1:.1f}s] {len(uniq_smis):,} unique SMILES to featurize for DM1+DM2', flush=True)

# ── Stage-2: DM1 (fold0) + DM2 (bal_np_cv) -> Top-15 COCONUT ──
t_s2 = time.time()
c_smis = sorted(uniq_smis)
fp1_l, ds1_l, ok1 = [], [], []
fp2_l, ds2_l, gr2_l, ok2 = [], [], [], []
for idx_s, s in enumerate(c_smis, 1):
    r1 = dm1.featurize_molecule_fp_desc(s)
    if r1 is not None:
        ok1.append(s); fp1_l.append(r1[0]); ds1_l.append(r1[1])
    r2 = dm2.featurize_molecule_all(s)
    if r2 is not None:
        ok2.append(s); fp2_l.append(r2[0]); ds2_l.append(r2[1]); gr2_l.append((r2[4], r2[5], r2[6], r2[7]))
    if idx_s % 15000 == 0:
        print(f'  [FEAT] {idx_s:,}/{len(c_smis):,} ({time.time()-t_s2:.0f}s)', flush=True)

idx1 = {s: i for i, s in enumerate(ok1)}
idx2 = {s: i for i, s in enumerate(ok2)}
fp1_a = np.stack(fp1_l); ds1_a = np.stack(ds1_l)
fp2_a = np.stack(fp2_l); ds2_a = np.stack(ds2_l)

mod1, _ = dm1.load_dreams_checkpoint(dm1_ckpt, device=DEV)
el1 = []
with torch.inference_mode():
    for i0 in range(0, len(ok1), 1024):
        fb = torch.from_numpy(dm1.unpack_fp_batch(fp1_a[i0:i0 + 1024])).to(DEV)
        db = torch.from_numpy(ds1_a[i0:i0 + 1024]).to(DEV)
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            el1.append(mod1.encode_molecule(fb, db).float().cpu())
em1_mol = torch.cat(el1)
del mod1, el1, fp1_a, ds1_a, fp1_l, ds1_l

mod2, _ = dm2.load_dreams_v2_checkpoint(str(DM2_DIR / 'best_dreams_v2_balanced_np_cv.pt'), device=DEV)
el2 = []
with torch.inference_mode():
    for i0 in range(0, len(ok2), 512):
        i1 = min(len(ok2), i0 + 512)
        fb = torch.from_numpy(dm2.unpack_fp_batch(fp2_a[i0:i1])).to(DEV)
        db = torch.from_numpy(ds2_a[i0:i1]).to(DEV)
        gb = {k: (v.to(DEV) if isinstance(v, torch.Tensor) else v) for k, v in dm2.collate_flat_graphs(gr2_l[i0:i1]).items()}
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            el2.append(mod2.encode_molecule(fb, db, gb).float().cpu())
em2_mol = torch.cat(el2)
del mod2, el2, fp2_a, ds2_a, fp2_l, ds2_l, gr2_l
gc.collect()
torch.cuda.empty_cache()

top15_by_uid = {}
v10_cands_by_uid = {}
s2_hits = {}
for uid in ALL_UIDS:
    sel = prefilt.get(uid, [])
    tk = records[uid]['ik14']
    if not sel or uid not in dm1_qem or uid not in dm2_qem:
        s2_hits[uid] = False
        continue
    q1, q2 = dm1_qem[uid], dm2_qem[uid]
    s1 = np.array([float(em1_mol[idx1[sm]] @ q1) if sm in idx1 else np.nan for sm, _ in sel])
    s2 = np.array([float(em2_mol[idx2[sm]] @ q2) if sm in idx2 else np.nan for sm, _ in sel])

    def _zn2(a):
        ok = np.isfinite(a)
        sd = float(np.std(a[ok])) if ok.sum() >= 2 else 0.0
        return np.where(ok, (a - float(np.mean(a[ok]))) / sd, -99.0) if sd > 1e-8 else np.zeros_like(a)

    comb = 0.5 * _zn2(s1) + 0.5 * _zn2(s2)
    ord_i = np.argsort(-comb)[:15]
    # Canonical tautomer-ik14 check for accurate top15 recall + V33 L[1] inclusion
    items = []
    for j in ord_i:
        sm = sel[j][0]
        tk_c = ik14(sm) or sel[j][1]
        items.append((sm, tk_c, float(comb[j])))
    top15_by_uid[uid] = items
    s2_hits[uid] = any(t == tk for _, t, _ in items)

    c_v10 = [sm for sm, _, _ in items]
    L = records[uid]['panel']
    if len(L) >= 2 and L[1] not in c_v10:
        c_v10.append(L[1])
    v10_cands_by_uid[uid] = c_v10

del em1_mol, em2_mol
gc.collect()
print(f'[STAGE-2 DONE in {time.time()-t_s2:.1f}s] Top-15 built for {len(top15_by_uid)} mols', flush=True)

# ── Stage-3: Zero-Leak V10-FwdFrag (`best_validation_v10_fwdfrag.pt`) on Top-15 + L[1] ──
t_s3 = time.time()
s3_smis = sorted({sm for cs in v10_cands_by_uid.values() for sm in cs})
print(f'[STAGE-3] Featurizing {len(s3_smis):,} unique SMILES for Zero-Leak V10-FwdFrag...', flush=True)
dummy_g = kit6.smiles_to_graph('C', max_atoms=96)
gcache, elcache, fcache = {}, {}, {}
for idx_s, s in enumerate(s3_smis, 1):
    try:
        g = kit6.smiles_to_graph(s, max_atoms=96)
    except Exception:
        g = None
    gcache[s] = g
    if g is not None:
        elcache[s] = g[0][:, 0].astype(np.int64)
        try:
            fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
            fcache[s] = kit10.build_frag_tensors_v10(fi, max_atoms=g[0].shape[0], max_frags=256)
        except Exception:
            fcache[s] = kit10.build_frag_tensors_v10(None, max_atoms=g[0].shape[0], max_frags=256)
    else:
        elcache[s] = np.zeros(1, dtype=np.int64)
        fcache[s] = kit10.build_frag_tensors_v10(None, max_atoms=1, max_frags=256)
    if idx_s % 5000 == 0:
        print(f'  [CLEAVE] {idx_s:,}/{len(s3_smis):,} ({time.time()-t_s3:.0f}s)', flush=True)

v10_ckpt = str(V10_DIR / 'best_validation_v10_fwdfrag.pt')
ck = torch.load(v10_ckpt, map_location=DEV, weights_only=False)
net = kit10.V10TimsFwdFragGPS(ck['cfg']).to(DEV)
net.load_state_dict(ck['state_dict'], strict=True)
net.eval()

v10_scores = {}
with torch.inference_mode():
    for u_i, (uid, cs) in enumerate(v10_cands_by_uid.items(), 1):
        rows = rows_by_uid.get(uid, [])[:32]
        if not rows or len(cs) < 2:
            continue
        gs = [gcache[s] if gcache[s] is not None else dummy_g for s in cs]
        vg = [gcache[s] is not None for s in cs]
        if sum(vg) < 2:
            continue
        K = len(cs)
        gb = kit6.collate_graphs(gs, DEV)
        with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
            H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
        Ag = H10.shape[1]
        mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
        for s in cs:
            mr, ff, fm, fn = fcache[s]
            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
        mk_n = max(max(fn_l), 1)
        mret = torch.zeros((K, mk_n, Ag), dtype=torch.float32, device=DEV)
        fft = torch.zeros((K, mk_n, 11), dtype=torch.float32, device=DEV)
        fvt = torch.zeros((K, mk_n), dtype=torch.bool, device=DEV)
        for ci in range(K):
            fn = fn_l[ci]
            if fn > 0:
                aa = min(Ag, mr_l[ci].shape[1])
                mret[ci, :fn, :aa] = torch.from_numpy(mr_l[ci][:, :aa]).to(DEV)
                fft[ci, :fn] = torch.from_numpy(ff_l[ci]).to(DEV)
                fvt[ci, :fn] = True

        cgroups = defaultdict(list)
        for r in rows:
            try:
                prec = float(getattr(r, 'precursor_mz', 0.0) or 0.0)
                if not math.isfinite(prec) or prec <= 0.0:
                    continue
                mz = kit6.array_value(r.ms2_mzs).astype(np.float64)
                it = kit6.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, 'adduct', '') or '')
                aid = kit6.adduct_to_index(ad)
                pol_i = 1 if kit6.parse_pol(getattr(r, 'ionization_mode', ''), ad) >= 0.0 else -1
                cev, cek = kit6.parse_ce(getattr(r, 'collision_energy_ev', getattr(r, 'collision_energy_orig', None)))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            except Exception:
                continue
        if not cgroups:
            continue
        sct = np.zeros(K, dtype=np.float64)
        nsp = 0
        for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
            _, ch_act = kit10.get_ion_channel_offsets_v10(ad, pol_i)
            with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
                c10 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=DEV),
                    torch.full((K,), float(cer), dtype=torch.float32, device=DEV),
                    torch.full((K,), float(cki), dtype=torch.float32, device=DEV),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=DEV),
                    torch.ones((K,), dtype=torch.float32, device=DEV),
                    torch.full((K,), float(prr), dtype=torch.float32, device=DEV),
                )
                p10 = net.predict_from_graph_tokens(
                    H10, av10, gm10, adj10, ae10, mret, fft, fvt, c10,
                    torch.from_numpy(ch_act).to(DEV).unsqueeze(0).expand(K, -1),
                )
            p10_np = p10.float().cpu().numpy()
            fg_l = [kit10.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
            for mz, it, prec in spl:
                for ci in range(K):
                    if fn_l[ci] == 0:
                        continue
                    _, c75, _, _ = kit10.score_forward_v10_multi_metric(
                        mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, :fn_l[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                    )
                    sct[ci] += c75
                nsp += 1
        if nsp > 0:
            v10_scores[uid] = {s: float(sct[i] / nsp) for i, s in enumerate(cs) if vg[i]}
        if u_i % 300 == 0:
            print(f'  [V10 SCORED] {u_i}/{len(v10_cands_by_uid)} ({time.time()-t_s3:.0f}s)', flush=True)

del net, ck
torch.cuda.empty_cache()
print(f'[STAGE-3 DONE in {time.time()-t_s3:.1f}s]', flush=True)


# ── STEP 2: Full Report — Pure Zero-Leak ~1,200+ Blind Rescue & V33 Weak-Group Simulation ──
def _zscore(a):
    ok = np.isfinite(a)
    sd = float(np.std(a[ok])) if ok.sum() >= 2 else 0.0
    return np.where(ok, (a - float(np.mean(a[ok]))) / sd, 0.0) if sd > 1e-8 else np.zeros_like(a)


def rank_coco15(uid, w_v10):
    items = top15_by_uid.get(uid, [])
    if not items:
        return [], None
    d12 = np.array([x[2] for x in items], dtype=np.float64)
    d10_map = v10_scores.get(uid) or {}
    d10 = np.array([d10_map.get(x[0], np.nan) for x in items], dtype=np.float64)
    comb = (1.0 - w_v10) * _zscore(d12) + w_v10 * _zscore(d10)
    ord_i = np.argsort(-comb)
    return [items[j] for j in ord_i], d10_map


SLICES = {
    'ALL_UNSEEN': ALL_UIDS,
    'timsNP_ALL': [u for u in ALL_UIDS if records[u]['tag'] in ('val_timsNP', 'cv_timsNP')],
    'val_timsNP': [u for u in ALL_UIDS if records[u]['tag'] == 'val_timsNP'],
    'cv_timsNP':  [u for u in ALL_UIDS if records[u]['tag'] == 'cv_timsNP'],
    'F0pos_ALL':  [u for u in ALL_UIDS if records[u]['tag'] == 'cv_F0pos'],
    'F0neg_ALL':  [u for u in ALL_UIDS if records[u]['tag'] == 'cv_F0neg'],
    'val_Fold0':  [u for u in ALL_UIDS if records[u]['tag'] == 'val_Fold0'],
    'POS_ALL':    [u for u in ALL_UIDS if not records[u]['is_neg']],
    'NEG_ALL':    [u for u in ALL_UIDS if records[u]['is_neg']],
}
if any(records[u]['tag'] == 'extra_Fold0' for u in ALL_UIDS):
    SLICES['extra_Fold0'] = [u for u in ALL_UIDS if records[u]['tag'] == 'extra_Fold0']

print('\n' + '=' * 96)
print('1) ZERO-LEAK 477k COCONUT COVERAGE & BLIND RESCUE BY DOMAIN SLICE (1-Seed Fold-0 Proxy)')
print('=' * 96)
print(f'{"Slice":14s} | {"n":>4s} | {"MassHit":>7s} | {"S1@60":>6s} | {"S2@15":>6s} | {"DM12_MRR":>8s} | {"V33_w85":>8s} | {"R@1":>5s} | {"R@3":>5s} | {"R@10":>5s}')
print('-' * 96)
for sname, uids in SLICES.items():
    if not uids:
        continue
    mh = np.mean([mass_hits.get(u, False) for u in uids])
    s1h = np.mean([s1_hits.get(u, False) for u in uids])
    s2h = np.mean([s2_hits.get(u, False) for u in uids])
    m0, m85, r1, r3, r10 = [], [], [], [], []
    for u in uids:
        tk = records[u]['ik14']
        o0, _ = rank_coco15(u, 0.0)
        rk0 = next((p for p, (_, k, _) in enumerate(o0, 1) if k == tk), None)
        m0.append(1.0 / rk0 if (rk0 and rk0 <= 25) else 0.0)

        o85, _ = rank_coco15(u, 0.85)
        rk = next((p for p, (_, k, _) in enumerate(o85, 1) if k == tk), None)
        m85.append(1.0 / rk if (rk and rk <= 25) else 0.0)
        r1.append(int(rk == 1))
        r3.append(int(rk is not None and rk <= 3))
        r10.append(int(rk is not None and rk <= 10))
    print(f'{sname:14s} | {len(uids):4d} | {100*mh:6.1f}% | {100*s1h:5.1f}% | {100*s2h:5.1f}% | '
          f'{np.mean(m0):8.4f} | {np.mean(m85):8.4f} | {100*np.mean(r1):4.1f}% | {100*np.mean(r3):4.1f}% | {100*np.mean(r10):4.1f}%', flush=True)

print('\n[WEIGHT SWEEP ON ALL_UNSEEN (n=%d)]' % len(ALL_UIDS), flush=True)
for w10 in (0.00, 0.35, 0.50, 0.65, 0.75, 0.85, 1.00):
    mrrs, r1s, r3s, r10s = [], [], [], []
    for u in ALL_UIDS:
        tk = records[u]['ik14']
        o, _ = rank_coco15(u, w10)
        rk = next((p for p, (_, k, _) in enumerate(o, 1) if k == tk), None)
        mrrs.append(1.0 / rk if (rk and rk <= 25) else 0.0)
        r1s.append(int(rk == 1)); r3s.append(int(rk is not None and rk <= 3)); r10s.append(int(rk is not None and rk <= 10))
    tag = ' <-- V33 EXACT' if abs(w10 - 0.85) < 1e-6 else ''
    print(f'  w_V10={w10:.2f} | BlindMRR={np.mean(mrrs):.4f} | R@1={100*np.mean(r1s):5.1f}% | R@3={100*np.mean(r3s):5.1f}% | R@10={100*np.mean(r10s):5.1f}%{tag}', flush=True)


# ── Exact V33 Panel Injection Simulation ──
def apply_v33_to_panel(L, uid, mode='v33_adaptive', w_v10=0.85):
    if len(L) < 2 or uid not in top15_by_uid:
        return L, False
    ranked, d10_map = rank_coco15(uid, w_v10)
    r1_k = ik14(L[0])
    # Filter R1 key matching V33 Cell 42
    cand15 = [it for it in ranked if it[1] and it[1] != r1_k]
    if not cand15:
        return L, False
    best_sm = cand15[0][0]
    if mode == 'lock2':
        lock_n = 2; prom = False
    elif mode == 'lock1':
        lock_n = 1; prom = True
    else:
        v10_best = d10_map.get(best_sm)
        v10_r2 = d10_map.get(L[1])
        prom = (v10_best is not None and v10_r2 is not None and float(v10_best) > float(v10_r2))
        lock_n = 1 if prom else 2
    head = L[:lock_n]
    seen_k = {ik14(s) for s in head if ik14(s)}
    seen_s = set(head)
    inj = []
    for sm, tk_s, _ in cand15:
        if not tk_s or tk_s in seen_k or sm in seen_s:
            continue
        seen_k.add(tk_s); seen_s.add(sm); inj.append(sm)
        if len(inj) >= 8:
            break
    if not inj:
        return L, prom
    tail = []
    for s in L[lock_n:]:
        k = ik14(s)
        if s in seen_s or (k and k in seen_k):
            continue
        if k:
            seen_k.add(k)
        seen_s.add(s); tail.append(s)
    merged = (head + inj + tail)[:min(25, max(len(L), lock_n + len(inj)))]
    return merged, prom


def panel_mrr(cand_list, tk):
    for p, s in enumerate(cand_list[:25], 1):
        if ik14(s) == tk:
            return 1.0 / p
    return 0.0


panel_uids = [u for u in ALL_UIDS if len(records[u]['panel']) >= 2]
print('\n' + '=' * 96)
print(f'2) EXACT V33 WEAK-GROUP INJECTION SIMULATION (n={len(panel_uids)} real baseline panels)')
print('=' * 96)

# 2A) Pure Missing-From-Pool Rescue (Strip truth from L -> simulates weak molecules where pool missed truth!)
miss_lock2, miss_lock1, miss_v33 = [], [], []
n_prom_miss = 0
for u in panel_uids:
    tk = records[u]['ik14']
    L_stripped = [s for s in records[u]['panel'] if ik14(s) != tk]
    if len(L_stripped) < 2:
        continue
    m2, _ = apply_v33_to_panel(L_stripped, u, mode='lock2')
    m1, _ = apply_v33_to_panel(L_stripped, u, mode='lock1')
    mv, pr = apply_v33_to_panel(L_stripped, u, mode='v33_adaptive')
    n_prom_miss += int(pr)
    miss_lock2.append(panel_mrr(m2, tk))
    miss_lock1.append(panel_mrr(m1, tk))
    miss_v33.append(panel_mrr(mv, tk))
print(f'[2A. MISSING-FROM-POOL SIMULATION (n={len(miss_v33)}, baseline MRR=0.0000)]')
print(f'  V32 (LOCK=2, strict)          : +{np.mean(miss_lock2):.4f} MRR per missing target | rescued(>0)={sum(x>0 for x in miss_lock2)}/{len(miss_lock2)} ({100*np.mean([x>0 for x in miss_lock2]):.1f}%)')
print(f'  Fixed LOCK=1 (always Rank 2)  : +{np.mean(miss_lock1):.4f} MRR per missing target | rescued(>0)={sum(x>0 for x in miss_lock1)}/{len(miss_lock1)}')
print(f'  V33 Adaptive R2 Guard         : +{np.mean(miss_v33):.4f} MRR per missing target | promoted_r2={n_prom_miss}/{len(miss_v33)} ({100*n_prom_miss/len(miss_v33):.1f}%)', flush=True)

# 2B) In-Pool Real Panels (Broken into Missed-R1 vs R1-Correct vs R2==Truth Guard!)
missed_r1_uids = [u for u in panel_uids if ik14(records[u]['panel'][0]) != records[u]['ik14']]
r2_truth_uids = [u for u in panel_uids if ik14(records[u]['panel'][1]) == records[u]['ik14']]
r3plus_uids = [u for u in panel_uids if any(ik14(s) == records[u]['ik14'] for s in records[u]['panel'][2:25])]

base_mr1 = [panel_mrr(records[u]['panel'], records[u]['ik14']) for u in missed_r1_uids]
l2_mr1, v33_mr1, prom_mr1 = [], [], []
for u in missed_r1_uids:
    tk = records[u]['ik14']; L = records[u]['panel']
    m2, _ = apply_v33_to_panel(L, u, mode='lock2')
    mv, pr = apply_v33_to_panel(L, u, mode='v33_adaptive')
    l2_mr1.append(panel_mrr(m2, tk)); v33_mr1.append(panel_mrr(mv, tk)); prom_mr1.append(pr)

print(f'\n[2B. REAL PANEL MISSED-R1 SLICE (n={len(missed_r1_uids)} where baseline R1 was wrong, truth still in Ranks 2..25)]')
print(f'  Baseline Panel MRR : {np.mean(base_mr1):.4f}')
print(f'  V32 (LOCK=2)       : {np.mean(l2_mr1):.4f} (delta={np.mean(l2_mr1)-np.mean(base_mr1):+.4f})')
print(f'  V33 Adaptive R2    : {np.mean(v33_mr1):.4f} (delta={np.mean(v33_mr1)-np.mean(base_mr1):+.4f} | promoted_r2={sum(prom_mr1)}/{len(prom_mr1)})', flush=True)

# R2 == Truth guard survival audit
kept_r2, lost_r2 = 0, 0
mrr_r2_base, mrr_r2_l1, mrr_r2_v33 = [], [], []
for u in r2_truth_uids:
    tk = records[u]['ik14']; L = records[u]['panel']
    m1, _ = apply_v33_to_panel(L, u, mode='lock1')
    mv, pr = apply_v33_to_panel(L, u, mode='v33_adaptive')
    if pr:
        lost_r2 += 1
    else:
        kept_r2 += 1
    mrr_r2_base.append(panel_mrr(L, tk))
    mrr_r2_l1.append(panel_mrr(m1, tk))
    mrr_r2_v33.append(panel_mrr(mv, tk))
print(f'\n[2C. ADAPTIVE R2 GUARD PRECISION WHEN L[1] == TRUTH (n={len(r2_truth_uids)})]')
print(f'  Protected L[1] (NOT overwritten) : {kept_r2}/{len(r2_truth_uids)} ({100*kept_r2/max(1,len(r2_truth_uids)):.1f}%)')
print(f'  Fixed LOCK=1 MRR={np.mean(mrr_r2_l1):.4f} (loss={np.mean(mrr_r2_l1)-0.5000:+.4f}) vs V33 Adaptive MRR={np.mean(mrr_r2_v33):.4f} (loss={np.mean(mrr_r2_v33)-0.5000:+.4f})', flush=True)

base_r3 = [panel_mrr(records[u]['panel'], records[u]['ik14']) for u in r3plus_uids]
v33_r3 = [panel_mrr(apply_v33_to_panel(records[u]['panel'], u, mode='v33_adaptive')[0], records[u]['ik14']) for u in r3plus_uids]
print(f'\n[2D. WHEN TRUTH IS AT RANKS 3..25 IN POOL (n={len(r3plus_uids)})]')
print(f'  Baseline MRR={np.mean(base_r3):.4f} -> V33 MRR={np.mean(v33_r3):.4f} (delta={np.mean(v33_r3)-np.mean(base_r3):+.4f})', flush=True)

# 2E) Projected Expected Impact on ~250 Unseen Weak-Group Molecules (Realistic LB Guesstimate!)
n_weak_est = 250
n_test_est = 650
inpool_miss_delta = float(np.mean(v33_mr1) - np.mean(base_mr1))
miss_pool_gain = float(np.mean(miss_v33))
print('\n' + '=' * 96)
print(f'3) PROJECTED V33 IMPACT ON ~{n_weak_est} UNSEEN WEAK-GROUP MOLECULES (out of ~{n_test_est} private/test)')
print('   (Conservative lower bound: uses 1-Seed CV V10 vs Kaggle V33 4-Seed V10!)')
print('=' * 96)
for p_missing in (0.30, 0.45, 0.60, 0.75):
    # Weak group: assume ~15% R1 already right (unchanged by KEEP1!), remaining (85% - p_missing) in Ranks 2..25, p_missing not in pool!
    p_inpool_wrong = max(0.0, 0.85 - p_missing)
    weak_lift = p_missing * miss_pool_gain + p_inpool_wrong * inpool_miss_delta
    lb_lift = weak_lift * (n_weak_est / n_test_est)
    print(f'  If {100*p_missing:4.0f}% of weak targets missing from baseline pool -> '
          f'Weak-Group dMRR={weak_lift:+.4f} | Full-LB Projected dMRR={lb_lift:+.4f}', flush=True)

print(f'\n[ALL DONE in {time.time()-t0:.1f}s]', flush=True)
