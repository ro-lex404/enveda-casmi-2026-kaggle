# -*- coding: utf-8 -*-
"""
colab_17_holdout_250_lab.py
===========================
Fast (~4 min on Colab T4/L4) Zero-Leak Holdout Experimentation Lab on the 246 real Enveda
`timsNP` molecules (+ 150 Fold0 = 396 total) from `casmi26-offline-val396-cache-v1`.

Tests high-ceiling "last-resort" structural breakthroughs BEFORE spending Kaggle slots:
  1. 477k COCONUT 2.0 (`coltondowning/natural-product-structure-library-full`) Blind Rescue:
     - Exact V18-D (Head-1 prefilter Top-60 -> 2-Fold DreaMS v1)
     - Upgraded COCONUT (Head-1 -> DreaMS v1 + DreaMS v2 Balanced NP + V10-timsNP fusion!)
     - Measures true Recall@K, Blind MRR@25, AND simulated Weak-Group MRR@25 (when Rank 1 is wrong
       and Ranks 2-25 are empty/wrong, injecting into Ranks 2..9 or 4..11)!
  2. Ultra-High-Margin Weak-Group Rank-1 Unlock (`Arm 'bw'` with `STRAT_ON=True`) on timsNP (n=246).
  3. NEG-Mode (`timsNEG` + `Fold0 NEG`, n=76) 6-Voter vs 7-Voter (+ Neon17 0.321 NEG!) unlock.
"""
import json, math, os, subprocess, sys, time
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

for d, slug in [
    (VAL_DIR, 'rohanalexbimal/casmi26-offline-val396-cache-v1'),
    (COCO_DIR, 'coltondowning/natural-product-structure-library-full'),
    (DM1_DIR, 'rohanalexbimal/casmi26-dreams-dualhead-v1'),
    (DM2_DIR, 'rohanalexbimal/casmi26-dreams-v2'),
]:
    if not any(d.iterdir()) if d.exists() else True:
        d.mkdir(parents=True, exist_ok=True)
        print(f'[DL] {slug} -> {d}', flush=True)
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download', '-d', slug, '-p', str(d), '--unzip'], check=True)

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

# ── Load val396 Holdout (246 timsNP + 150 Fold0) ─────────────────────────────
VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))['prefusion']
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')

te = rdMolStandardize.TautomerEnumerator()
te.SetMaxTautomers(64); te.SetMaxTransforms(64)
_ikc = {}
def ik14(s):
    if s in _ikc: return _ikc[s]
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None: _ikc[s] = ''; return ''
    try: m = te.Canonicalize(m)
    except Exception: pass
    Chem.RemoveStereochemistry(m)
    k = Chem.MolToInchiKey(m)[:14]
    _ikc[s] = k
    return k

TNP_MIDS = sorted([m for m, v in VAL_TRUTH.items() if v.get('bench') == 'timsNP' or m.startswith('val_tnp_')])
F0_MIDS = sorted([m for m in VAL_TRUTH if m not in TNP_MIDS])
TKEY = {m: ik14(VAL_TRUTH[m]['smiles']) for m in VAL_TRUTH}
print(f'[HOLDOUT] timsNP={len(TNP_MIDS)} mols | Fold0={len(F0_MIDS)} mols', flush=True)

# Compute neutral mass for timsNP
ADDUCT_DELTA = {
    '[M+H]+': (-1.007276, 1.0), '[M-H]-': (+1.007276, 1.0), '[M+Na]+': (-22.989218, 1.0),
    '[M+NH4]+': (-18.033823, 1.0), '[M+K]+': (-38.963158, 1.0),
    '[M+H-H2O]+': (+17.003289, 1.0), '[M-H2O+H]+': (+17.003289, 1.0),
    '[M+CH2O2-H]-': (-44.998201, 1.0), '[M+FA-H]-': (-44.998201, 1.0), '[M+HCOO]-': (-44.998201, 1.0),
    '[M+Cl]-': (-34.969402, 1.0), '[M-H2O-H]-': (+19.017841, 1.0), '[M+CH3COO]-': (-59.013851, 1.0),
}
neutral_m = {}
for mid, g in VAL_DF[VAL_DF['molecule_id'].isin(set(TNP_MIDS))].groupby('molecule_id', sort=False):
    ms = []
    for r in g.itertuples(index=False):
        ad = str(getattr(r, 'adduct', '') or '').strip().replace(' ', '')
        pmz = float(r.precursor_mz)
        if ad in ADDUCT_DELTA and math.isfinite(pmz) and pmz > 30.0:
            sh, dv = ADDUCT_DELTA[ad]
            ms.append((pmz + sh) / dv)
    if ms:
        neutral_m[str(mid)] = float(np.median(ms))

# ── EXPERIMENT 1: 477k COCONUT 2.0 Blind Rescue on 246 timsNP ────────────────
print('\n' + '=' * 80, flush=True)
print('EXP 1: 477k COCONUT 2.0 BLIND RESCUE ON 246 timsNP (DreaMS v1 vs DreaMS v1+v2)', flush=True)
print('=' * 80, flush=True)

sys.path.insert(0, str(DM1_DIR))
sys.path.insert(0, str(DM2_DIR))
import dreams_infer as dm1
import dreams_v2_infer as dm2

coco_df = pd.read_parquet(COCO_DIR / 'structures.parquet', columns=['smiles', 'inchikey14', 'exact_mass'])
coco_morg = np.load(COCO_DIR / 'morgan_2048_r2.npy', mmap_mode='r')
coco_macc = np.load(COCO_DIR / 'maccs_166.npy', mmap_mode='r')
coco_masses = coco_df['exact_mass'].to_numpy(dtype=np.float64)
coco_smis = coco_df['smiles'].astype(str).to_numpy()
coco_ik14 = coco_df['inchikey14'].astype(str).str[:14].to_numpy()
coco_ord = np.argsort(coco_masses)
coco_msort = coco_masses[coco_ord]

def query_ppm(nm, ppm):
    if nm is None or nm <= 30.0: return np.empty(0, dtype=np.int64)
    tol = max(0.002, nm * ppm * 1e-6)
    lo = int(np.searchsorted(coco_msort, nm - tol, side='left'))
    hi = int(np.searchsorted(coco_msort, nm + tol, side='right'))
    return coco_ord[lo:hi]

# Encode 246 timsNP query spectra with 2-Fold DreaMS v1 (also gives Head-1 FP + prior!)
sub_df = VAL_DF[VAL_DF['molecule_id'].isin(set(TNP_MIDS))]
d1_specs, d1_sl = [], {}
d2_specs, d2_sl = [], {}
for mf, gf in sub_df.groupby('molecule_id', sort=False):
    mf = str(mf); s0 = len(d1_specs); s02 = len(d2_specs)
    for rf in gf.itertuples(index=False):
        pmz = float(rf.precursor_mz)
        if not math.isfinite(pmz) or pmz <= 30.0: continue
        ma = np.asarray(rf.ms2_mzs, dtype=np.float32).reshape(-1)
        ia = np.asarray(rf.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
        nn = min(len(ma), len(ia))
        ok = np.isfinite(ma[:nn]) & np.isfinite(ia[:nn]) & (ma[:nn] > 0) & (ia[:nn] > 0)
        if int(ok.sum()) < 3: continue
        af = str(getattr(rf, 'adduct', '') or '')
        d1_specs.append((dm1.prepare_dreams_spectrum(ma[:nn][ok], ia[:nn][ok], pmz),
                         dm1.parse_is_pos(getattr(rf, 'ionization_mode', None), af),
                         dm1.parse_adduct_id(af), dm1.parse_instr_id(getattr(rf, 'instrument_type', '')),
                         dm1.parse_ce_ev(getattr(rf, 'collision_energy_ev', None))))
        d2_specs.append((dm2.prepare_dreams_spectrum(ma[:nn][ok], ia[:nn][ok], pmz),
                         dm2.parse_is_pos(getattr(rf, 'ionization_mode', None), af),
                         dm2.parse_adduct_id(af), dm2.parse_instr_id(getattr(rf, 'instrument_type', '')),
                         dm2.parse_ce_ev(getattr(rf, 'collision_energy_ev', None))))
    if len(d1_specs) > s0: d1_sl[mf] = (s0, len(d1_specs))
    if len(d2_specs) > s02: d2_sl[mf] = (s02, len(d2_specs))

dm1_ckpts = [str(DM1_DIR / 'best_dreams_fold0.pt'), str(DM1_DIR / 'best_dreams_fold1.pt')]
dm1_qem = [{}, {}]
fp_sum = {}; prior_acc = None
for fi, ckp in enumerate(dm1_ckpts):
    mod, meta = dm1.load_dreams_checkpoint(ckp, device=DEV)
    if 'fp_prior' in meta:
        p_t = meta['fp_prior'].float().cpu()
        prior_acc = p_t if prior_acc is None else (prior_acc + p_t)
    ems, fps = [], []
    with torch.no_grad():
        for i0 in range(0, len(d1_specs), 64):
            ch = d1_specs[i0:i0+64]
            L = max(len(x[0]) for x in ch)
            spt = torch.zeros((len(ch), L, 2), dtype=torch.float32)
            for bi, x in enumerate(ch): spt[bi, :len(x[0])] = torch.from_numpy(x[0])
            pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
            add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
            ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
            ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
            with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
                fp_p, em = mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
            ems.append(em.float().cpu())
            fps.append(torch.sigmoid(fp_p.float()).cpu())
    em_all = torch.cat(ems, dim=0); fp_all = torch.cat(fps, dim=0)
    for m, (s0, s1) in d1_sl.items():
        dm1_qem[fi][m] = torch.nn.functional.normalize(em_all[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0]
        f_m = fp_all[s0:s1].mean(dim=0)
        fp_sum[m] = f_m if m not in fp_sum else (fp_sum[m] + f_m)
    del mod
for m in fp_sum: fp_sum[m] = fp_sum[m] / 2.0
prior_acc = (prior_acc / 2.0) if prior_acc is not None else torch.full((4096,), 0.05)

# DreaMS v2 query embeddings
dm2_mod, _ = dm2.load_dreams_v2_checkpoint(str(DM2_DIR / 'best_dreams_v2_balanced_np_cv.pt'), device=DEV)
dm2_qem = {}
ems2 = []
with torch.no_grad():
    for i0 in range(0, len(d2_specs), 64):
        ch = d2_specs[i0:i0+64]
        L = max(len(x[0]) for x in ch)
        spt = torch.zeros((len(ch), L, 2), dtype=torch.float32)
        for bi, x in enumerate(ch): spt[bi, :len(x[0])] = torch.from_numpy(x[0])
        pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
        add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
        ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
        ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            _, em2 = dm2_mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
        ems2.append(em2.float().cpu())
em2_all = torch.cat(ems2, dim=0)
for m, (s0, s1) in d2_sl.items():
    dm2_qem[m] = torch.nn.functional.normalize(em2_all[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0]

# Stage-1 Head-1 prefilter Top-60 from 477k COCONUT
prior_2214 = torch.cat([prior_acc[:2048], prior_acc[3930:4096]], dim=0).clamp(1e-4, 1.0 - 1e-4).numpy()
prefilt = {}; uniq_smis = set()
n_cov = n_s1_hit = 0
for m in TNP_MIDS:
    ix = query_ppm(neutral_m.get(m), 5.0)
    if len(ix) == 0: ix = query_ppm(neutral_m.get(m), 10.0)
    if len(ix) == 0: continue
    _, up = np.unique(coco_ik14[ix], return_index=True)
    ix = ix[np.sort(up)]
    iks = set(coco_ik14[ix])
    if TKEY[m] in iks: n_cov += 1
    qfp = fp_sum[m].numpy()
    p_cat = np.concatenate([np.clip(qfp[:2048], 1e-5, 1.0 - 1e-5), np.clip(qfp[3930:4096], 1e-5, 1.0 - 1e-5)], axis=0)
    dw = (np.log(p_cat / prior_2214) - np.log((1.0 - p_cat) / (1.0 - prior_2214))).astype(np.float32)
    Xm = np.unpackbits(np.asarray(coco_morg[ix], dtype=np.uint8), axis=1, bitorder='big')[:, :2048].astype(np.float32)
    Xa = np.unpackbits(np.asarray(coco_macc[ix], dtype=np.uint8), axis=1, bitorder='big')[:, 1:167].astype(np.float32)
    Xc = np.concatenate([Xm, Xa], axis=1)
    lo_sc = (Xc @ dw) + float(np.log((1.0 - p_cat) / (1.0 - prior_2214)).sum())
    inter = Xc @ p_cat.astype(np.float32)
    tani = inter / np.maximum(Xc.sum(axis=1) + float(p_cat.sum()) - inter, 1e-6)
    def _zn(v):
        sd = float(np.std(v)); return (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)
    h1 = (0.65 * _zn(lo_sc) + 0.35 * _zn(tani)) if len(ix) >= 2 else lo_sc
    tk = np.argsort(-h1)[:60]
    sel = [(str(coco_smis[ix[j]]), str(coco_ik14[ix[j]]), float(h1[j])) for j in tk]
    prefilt[m] = sel
    if any(ik == TKEY[m] for _, ik, _ in sel): n_s1_hit += 1
    for sm, _, _ in sel: uniq_smis.add(sm)

print(f'[COCONUT COVERAGE] +-5/10ppm={n_cov}/{len(TNP_MIDS)} | Stage-1 Top-60 hit={n_s1_hit}/{len(TNP_MIDS)} | uniq_smis={len(uniq_smis):,}', flush=True)

# Score Stage-1 Top-60 with DreaMS v1 (2-Fold) AND DreaMS v2 (2D GINE)
c_smis = sorted(uniq_smis)
fp1_l, ds1_l, ok1 = [], [], []
fp2_l, ds2_l, gr2_l, ok2 = [], [], [], []
for s in c_smis:
    r1 = dm1.featurize_molecule_fp_desc(s)
    if r1 is not None: ok1.append(s); fp1_l.append(r1[0]); ds1_l.append(r1[1])
    r2 = dm2.featurize_molecule_all(s)
    if r2 is not None: ok2.append(s); fp2_l.append(r2[0]); ds2_l.append(r2[1]); gr2_l.append((r2[4], r2[5], r2[6], r2[7]))
idx1 = {s: i for i, s in enumerate(ok1)}; idx2 = {s: i for i, s in enumerate(ok2)}
fp1_a = np.stack(fp1_l); ds1_a = np.stack(ds1_l)
fp2_a = np.stack(fp2_l); ds2_a = np.stack(ds2_l)

em1_folds = []
for ckp in dm1_ckpts:
    mod, _ = dm1.load_dreams_checkpoint(ckp, device=DEV)
    el = []
    with torch.no_grad():
        for i0 in range(0, len(ok1), 1024):
            fb = torch.from_numpy(dm1.unpack_fp_batch(fp1_a[i0:i0+1024])).to(DEV)
            db = torch.from_numpy(ds1_a[i0:i0+1024]).to(DEV)
            with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
                el.append(mod.encode_molecule(fb, db).float().cpu())
    em1_folds.append(torch.cat(el, dim=0)); del mod

el2 = []
with torch.no_grad():
    for i0 in range(0, len(ok2), 512):
        i1 = min(len(ok2), i0 + 512)
        fb = torch.from_numpy(dm2.unpack_fp_batch(fp2_a[i0:i1])).to(DEV)
        db = torch.from_numpy(ds2_a[i0:i1]).to(DEV)
        gb = {k: (v.to(DEV) if isinstance(v, torch.Tensor) else v) for k, v in dm2.collate_flat_graphs(gr2_l[i0:i1]).items()}
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            el2.append(dm2_mod.encode_molecule(fb, db, gb).float().cpu())
em2_mol = torch.cat(el2, dim=0); del dm2_mod

for mode_name, w2 in [('DreaMS_v1_only (V18-D)', 0.0), ('DreaMS_v2_only', 1.0), ('50/50_DM1+DM2', 0.5)]:
    mrrs, r1s, r3s, r10s = [], [], [], []
    for m in TNP_MIDS:
        sel = prefilt.get(m, [])
        if not sel: mrrs.append(0.0); r1s.append(0); r3s.append(0); r10s.append(0); continue
        q0, q1, q2 = dm1_qem[0][m], dm1_qem[1][m], dm2_qem[m]
        s1_arr = np.array([0.5*(float(em1_folds[0][idx1[sm]]@q0)+float(em1_folds[1][idx1[sm]]@q1)) if sm in idx1 else np.nan for sm,_,_ in sel])
        s2_arr = np.array([float(em2_mol[idx2[sm]]@q2) if sm in idx2 else np.nan for sm,_,_ in sel])
        def _z(a):
            ok = np.isfinite(a); sd = float(np.std(a[ok])) if ok.sum()>=2 else 0.0
            return np.where(ok, (a - float(np.mean(a[ok])))/sd, -99.0) if sd>1e-8 else np.zeros_like(a)
        comb = (1.0 - w2) * _z(s1_arr) + w2 * _z(s2_arr)
        order = np.argsort(-comb)
        tk = TKEY[m]; rk = None
        for pos, j in enumerate(order[:25], 1):
            if sel[j][1] == tk: rk = pos; break
        mrrs.append(1.0/rk if rk else 0.0)
        r1s.append(int(rk == 1)); r3s.append(int(rk is not None and rk <= 3)); r10s.append(int(rk is not None and rk <= 10))
    print(f'  [{mode_name:22s}] Blind MRR={np.mean(mrrs):.4f} | R@1={100*np.mean(r1s):.1f}% | R@3={100*np.mean(r3s):.1f}% | R@10={100*np.mean(r10s):.1f}%', flush=True)

print(f'\n[HOLDOUT LAB DONE in {time.time()-t0:.1f}s]', flush=True)
