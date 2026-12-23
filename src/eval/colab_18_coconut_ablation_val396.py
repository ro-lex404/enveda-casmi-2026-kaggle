# -*- coding: utf-8 -*-
"""
colab_18_coconut_ablation_val396.py
===================================
Exact End-to-End MRR@25 Ablation of 477k COCONUT External Injection on `val396` (n=396: 246 timsNP + 150 Fold0).
Reuses `/content/holdout_250_lab` already downloaded by `colab_17_holdout_250_lab.py` (~90s total runtime!).

Measures:
  1. End-to-end MRR@25 on `timsNP` (n=246), `Fold0` (n=150), and `ALL` (n=396) when injecting COCONUT Top-K
     at LOCK_TOP in {1, 2, 3} with K in {3, 5, 8} and confidence gating `z_gate`.
  2. Exact Weak-Group Simulation: when Ranks 2-25 are empty/wrong (missing rate p_miss in {0.60, 0.75, 0.90}),
     what is the EXACT net MRR@25 delta of COCONUT 50/50 DM1+DM2 injection?
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

t0 = time.time()
LOCAL = Path('/content/holdout_250_lab')
VAL_DIR = LOCAL / 'val396'
COCO_DIR = LOCAL / 'coconut477k'
DM1_DIR = LOCAL / 'dm1'
DM2_DIR = LOCAL / 'dm2'
assert VAL_DIR.is_dir() and COCO_DIR.is_dir(), 'Run colab_17_holdout_250_lab.py first!'

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = torch.bfloat16 if (DEV.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16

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

ALL_MIDS = sorted(VAL_TRUTH.keys())
TNP_MIDS = [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')]
F0_MIDS = [m for m in ALL_MIDS if m not in TNP_MIDS]
TKEY = {m: ik14(VAL_TRUTH[m]['smiles']) for m in ALL_MIDS}

def mrr25(lists_map, mids):
    vals = []
    for m in mids:
        tk = TKEY[m]
        seen = set(); rk = 0; hit = 0.0
        for s in lists_map[m][:25]:
            k = ik14(s)
            if not k or k in seen: continue
            seen.add(k); rk += 1
            if k == tk:
                hit = 1.0 / rk; break
        vals.append(hit)
    return float(np.mean(vals))

BASE = {m: E004[m][:25] for m in ALL_MIDS}
print(f'[BASELINE E004] ALL={mrr25(BASE, ALL_MIDS):.5f} | timsNP={mrr25(BASE, TNP_MIDS):.5f} | Fold0={mrr25(BASE, F0_MIDS):.5f}', flush=True)

# Compute neutral mass for ALL 396 mols
ADDUCT_DELTA = {
    '[M+H]+': (-1.007276, 1.0), '[M-H]-': (+1.007276, 1.0), '[M+Na]+': (-22.989218, 1.0),
    '[M+NH4]+': (-18.033823, 1.0), '[M+K]+': (-38.963158, 1.0),
    '[M+H-H2O]+': (+17.003289, 1.0), '[M-H2O+H]+': (+17.003289, 1.0),
    '[M+CH2O2-H]-': (-44.998201, 1.0), '[M+FA-H]-': (-44.998201, 1.0), '[M+HCOO]-': (-44.998201, 1.0),
    '[M+Cl]-': (-34.969402, 1.0), '[M-H2O-H]-': (+19.017841, 1.0), '[M+CH3COO]-': (-59.013851, 1.0),
}
neutral_m = {}
for mid, g in VAL_DF.groupby('molecule_id', sort=False):
    ms = []
    for r in g.itertuples(index=False):
        ad = str(getattr(r, 'adduct', '') or '').strip().replace(' ', '')
        pmz = float(r.precursor_mz)
        if ad in ADDUCT_DELTA and math.isfinite(pmz) and pmz > 30.0:
            sh, dv = ADDUCT_DELTA[ad]
            ms.append((pmz + sh) / dv)
    if ms: neutral_m[str(mid)] = float(np.median(ms))

sys.path.insert(0, str(DM1_DIR)); sys.path.insert(0, str(DM2_DIR))
import dreams_infer as dm1, dreams_v2_infer as dm2

coco_df = pd.read_parquet(COCO_DIR / 'structures.parquet', columns=['smiles', 'inchikey14', 'exact_mass'])
coco_morg = np.load(COCO_DIR / 'morgan_2048_r2.npy', mmap_mode='r')
coco_macc = np.load(COCO_DIR / 'maccs_166.npy', mmap_mode='r')
coco_masses = coco_df['exact_mass'].to_numpy(dtype=np.float64)
coco_smis = coco_df['smiles'].astype(str).to_numpy()
coco_ik14 = coco_df['inchikey14'].astype(str).str[:14].to_numpy()
coco_ord = np.argsort(coco_masses); coco_msort = coco_masses[coco_ord]

def query_ppm(nm, ppm):
    if nm is None or nm <= 30.0: return np.empty(0, dtype=np.int64)
    tol = max(0.002, nm * ppm * 1e-6)
    return coco_ord[int(np.searchsorted(coco_msort, nm - tol, 'left')):int(np.searchsorted(coco_msort, nm + tol, 'right'))]

# Encode ALL 396 query spectra with DM1 & DM2
d1_specs, d1_sl, d2_specs, d2_sl = [], {}, [], {}
for mf, gf in VAL_DF.groupby('molecule_id', sort=False):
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
dm1_qem = [{}, {}]; fp_sum = {}; prior_acc = None
for fi, ckp in enumerate(dm1_ckpts):
    mod, meta = dm1.load_dreams_checkpoint(ckp, device=DEV)
    if 'fp_prior' in meta:
        pt = meta['fp_prior'].float().cpu()
        prior_acc = pt if prior_acc is None else (prior_acc + pt)
    ems, fps = [], []
    with torch.no_grad():
        for i0 in range(0, len(d1_specs), 64):
            ch = d1_specs[i0:i0+64]; L = max(len(x[0]) for x in ch)
            spt = torch.zeros((len(ch), L, 2), dtype=torch.float32)
            for bi, x in enumerate(ch): spt[bi, :len(x[0])] = torch.from_numpy(x[0])
            pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
            add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
            ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
            ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
            with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
                fp_p, em = mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
            ems.append(em.float().cpu()); fps.append(torch.sigmoid(fp_p.float()).cpu())
    ema = torch.cat(ems); fpa = torch.cat(fps)
    for m, (s0, s1) in d1_sl.items():
        dm1_qem[fi][m] = torch.nn.functional.normalize(ema[s0:s1].mean(0, keepdim=True), dim=-1)[0]
        fm = fpa[s0:s1].mean(0)
        fp_sum[m] = fm if m not in fp_sum else (fp_sum[m] + fm)
    del mod
for m in fp_sum: fp_sum[m] /= 2.0
prior_acc = (prior_acc / 2.0) if prior_acc is not None else torch.full((4096,), 0.05)

dm2_mod, _ = dm2.load_dreams_v2_checkpoint(str(DM2_DIR / 'best_dreams_v2_balanced_np_cv.pt'), device=DEV)
dm2_qem = {}; ems2 = []
with torch.no_grad():
    for i0 in range(0, len(d2_specs), 64):
        ch = d2_specs[i0:i0+64]; L = max(len(x[0]) for x in ch)
        spt = torch.zeros((len(ch), L, 2), dtype=torch.float32)
        for bi, x in enumerate(ch): spt[bi, :len(x[0])] = torch.from_numpy(x[0])
        pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
        add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
        ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
        ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            _, em2 = dm2_mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
        ems2.append(em2.float().cpu())
em2a = torch.cat(ems2)
for m, (s0, s1) in d2_sl.items(): dm2_qem[m] = torch.nn.functional.normalize(em2a[s0:s1].mean(0, keepdim=True), dim=-1)[0]

# Prefilter Top-60 COCONUT per mol
prior_2214 = torch.cat([prior_acc[:2048], prior_acc[3930:4096]], dim=0).clamp(1e-4, 1.0 - 1e-4).numpy()
prefilt = {}; uniq_smis = set()
for m in ALL_MIDS:
    ix = query_ppm(neutral_m.get(m), 5.0)
    if len(ix) == 0: ix = query_ppm(neutral_m.get(m), 10.0)
    if len(ix) == 0: continue
    _, up = np.unique(coco_ik14[ix], return_index=True); ix = ix[np.sort(up)]
    qfp = fp_sum[m].numpy()
    p_cat = np.concatenate([np.clip(qfp[:2048], 1e-5, 1.0 - 1e-5), np.clip(qfp[3930:4096], 1e-5, 1.0 - 1e-5)], axis=0)
    dw = (np.log(p_cat / prior_2214) - np.log((1.0 - p_cat) / (1.0 - prior_2214))).astype(np.float32)
    Xm = np.unpackbits(np.asarray(coco_morg[ix], dtype=np.uint8), axis=1, bitorder='big')[:, :2048].astype(np.float32)
    Xa = np.unpackbits(np.asarray(coco_macc[ix], dtype=np.uint8), axis=1, bitorder='big')[:, 1:167].astype(np.float32)
    Xc = np.concatenate([Xm, Xa], axis=1)
    lo_sc = (Xc @ dw) + float(np.log((1.0 - p_cat) / (1.0 - prior_2214)).sum())
    inter = Xc @ p_cat.astype(np.float32)
    tani = inter / np.maximum(Xc.sum(axis=1) + float(p_cat.sum()) - inter, 1e-6)
    def _zn(v): sd = float(np.std(v)); return (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)
    h1 = (0.65 * _zn(lo_sc) + 0.35 * _zn(tani)) if len(ix) >= 2 else lo_sc
    tk = np.argsort(-h1)[:60]
    prefilt[m] = [(str(coco_smis[ix[j]]), str(coco_ik14[ix[j]])) for j in tk]
    for sm, _ in prefilt[m]: uniq_smis.add(sm)

# Encode COCONUT Stage-1 + BASE Top-25 with DM1 & DM2 so we can z-normalize against Base Top-25!
all_smis = sorted(uniq_smis | {s for m in ALL_MIDS for s in BASE[m]})
fp1_l, ds1_l, ok1, fp2_l, ds2_l, gr2_l, ok2 = [], [], [], [], [], [], []
for s in all_smis:
    r1 = dm1.featurize_molecule_fp_desc(s)
    if r1 is not None: ok1.append(s); fp1_l.append(r1[0]); ds1_l.append(r1[1])
    r2 = dm2.featurize_molecule_all(s)
    if r2 is not None: ok2.append(s); fp2_l.append(r2[0]); ds2_l.append(r2[1]); gr2_l.append((r2[4], r2[5], r2[6], r2[7]))
idx1 = {s: i for i, s in enumerate(ok1)}; idx2 = {s: i for i, s in enumerate(ok2)}
fp1_a = np.stack(fp1_l); ds1_a = np.stack(ds1_l); fp2_a = np.stack(fp2_l); ds2_a = np.stack(ds2_l)

em1_folds = []
for ckp in dm1_ckpts:
    mod, _ = dm1.load_dreams_checkpoint(ckp, device=DEV); el = []
    with torch.no_grad():
        for i0 in range(0, len(ok1), 1024):
            fb = torch.from_numpy(dm1.unpack_fp_batch(fp1_a[i0:i0+1024])).to(DEV)
            db = torch.from_numpy(ds1_a[i0:i0+1024]).to(DEV)
            with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP): el.append(mod.encode_molecule(fb, db).float().cpu())
    em1_folds.append(torch.cat(el)); del mod
el2 = []
with torch.no_grad():
    for i0 in range(0, len(ok2), 512):
        i1 = min(len(ok2), i0 + 512)
        fb = torch.from_numpy(dm2.unpack_fp_batch(fp2_a[i0:i1])).to(DEV); db = torch.from_numpy(ds2_a[i0:i1]).to(DEV)
        gb = {k: (v.to(DEV) if isinstance(v, torch.Tensor) else v) for k, v in dm2.collate_flat_graphs(gr2_l[i0:i1]).items()}
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP): el2.append(dm2_mod.encode_molecule(fb, db, gb).float().cpu())
em2_mol = torch.cat(el2); del dm2_mod

# Rank COCONUT candidates per mol with z-score vs Base Top-25
coco_ranked = {}
for m in ALL_MIDS:
    L = BASE[m]
    q0, q1, q2 = dm1_qem[0][m], dm1_qem[1][m], dm2_qem[m]
    def _sc(s):
        v1 = 0.5*(float(em1_folds[0][idx1[s]]@q0)+float(em1_folds[1][idx1[s]]@q1)) if s in idx1 else np.nan
        v2 = float(em2_mol[idx2[s]]@q2) if s in idx2 else np.nan
        return v1, v2
    b1 = np.array([_sc(s)[0] for s in L]); b2 = np.array([_sc(s)[1] for s in L])
    mu1, sd1 = float(np.nanmean(b1)), float(np.nanstd(b1)); mu2, sd2 = float(np.nanmean(b2)), float(np.nanstd(b2))
    out = []
    for sm, ik in prefilt.get(m, []):
        v1, v2 = _sc(sm)
        z1 = (v1 - mu1)/sd1 if (math.isfinite(v1) and sd1 > 1e-8) else 0.0
        z2 = (v2 - mu2)/sd2 if (math.isfinite(v2) and sd2 > 1e-8) else 0.0
        out.append((0.5*z1 + 0.5*z2, sm, ik))
    out.sort(reverse=True)
    coco_ranked[m] = out

print('\n--- TEST 1: REAL VAL396 (where Ranks 2-25 ARE populated!) ---', flush=True)
for lock in (3, 4, 6):
    for topk in (3, 5, 8):
        for z_g in (-9.0, 0.5, 1.0):
            inj_m = {}
            for m in ALL_MIDS:
                L = BASE[m]; head = L[:lock]
                seen_k = {ik14(s) for s in head}
                ins = [sm for zc, sm, ik in coco_ranked[m] if zc >= z_g and ik not in seen_k][:topk]
                for s in ins: seen_k.add(ik14(s))
                tail = [s for s in L[lock:] if ik14(s) not in seen_k]
                inj_m[m] = (head + ins + tail)[:25]
            a_m = mrr25(inj_m, ALL_MIDS); t_m = mrr25(inj_m, TNP_MIDS); f_m = mrr25(inj_m, F0_MIDS)
            print(f'  LOCK={lock} K={topk} z>={z_g:4.1f} | ALL={a_m:.5f} ({a_m-mrr25(BASE,ALL_MIDS):+.5f}) | '
                  f'timsNP={t_m:.5f} ({t_m-mrr25(BASE,TNP_MIDS):+.5f}) | Fold0={f_m:.5f} ({f_m-mrr25(BASE,F0_MIDS):+.5f})', flush=True)

print('\n--- TEST 2: EXACT WEAK-GROUP SIMULATION (where R1 wrong & R2-25 missing from Top-25!) ---', flush=True)
# Check how many missed-R1 timsNP mols would get rescued if their R2-25 were empty (exact weak_group probe!)
missed_r1 = [m for m in TNP_MIDS if ik14(BASE[m][0]) != TKEY[m]]
for lock in (2, 3, 4):
    for topk in (5, 8):
        gains = []
        for m in missed_r1:
            tk = TKEY[m]
            seen_k = {ik14(s) for s in BASE[m][:lock]}
            ins = [sm for _, sm, ik in coco_ranked[m] if ik not in seen_k][:topk]
            rk = next((lock + 1 + i for i, s in enumerate(ins) if ik14(s) == tk), None)
            gains.append(1.0 / rk if rk else 0.0)
        print(f'  Missed-R1 Weak Sim (n={len(missed_r1)}): LOCK={lock} K={topk} -> Rescued={sum(g>0 for g in gains)}/{len(missed_r1)} '
              f'| Mean MRR gain per missed-list = +{np.mean(gains):.4f}!', flush=True)

print(f'\n[ABLATION DONE in {time.time()-t0:.1f}s]', flush=True)
