# -*- coding: utf-8 -*-
"""
colab_22_apples_to_apples_1013_eval.py
======================================
Apples-to-Apples Head-to-Head Evaluation of our Zero-Leak Non-COCONUT `V24-B` Analog Stack
(`Upstream E004/Model-A + DM1_fold0 + DM2_bal_np_cv + V10_CV`) across ALL **1,013** Unique
Unseen Baseline Panels (`396 val396` + `617 deduplicated cv_1000`).

NO COCONUT injection is added here — this purely benchmarks how our non-COCONUT scorer behaves
on the full 1,013 held-out panel set and quantifies the calibration gap vs Kaggle `V24-B` (`0.541`):
  1. Standalone MRR@25, R@1, R@3, R@5 for:
       - `Upstream_Raw` (`E004` on `val396`, `Model-A OOF` on `cv_1000`)
       - `DM1 (fold0)` solo
       - `DM2 (bal_np_cv)` solo
       - `V10_CV (best_validation)` solo
       - `Neural_3Mod` (`0.40*V10_CV + 0.35*DM1 + 0.25*DM2`, zero upstream)
       - `V24B_Analog (Full Rerank, KEEP1=False)` (`0.35*Upstream + 0.30*V10_CV + 0.20*DM1 + 0.15*DM2`)
       - `V24B_Analog (Locked R1, KEEP1=True)` (locks Upstream R1, reranks Ranks 2..25)
  2. Breakdown across ALL slices (`ALL_1013`, `val396`, `cv_1000`, `val_timsNP`, `val_Fold0`,
     `cv_F0pos`, `cv_F0neg`, `POS_ALL`, `NEG_ALL`).
  3. Rank-1 / Top-25 error anatomy + implied pool-missing calibration vs Kaggle `0.541`.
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
DM1_DIR = LOCAL / 'dm1'
DM2_DIR = LOCAL / 'dm2'
V10_DIR = LOCAL / 'v10_kit'

for d, slug in [
    (VAL_DIR, 'rohanalexbimal/casmi26-offline-val396-cache-v1'),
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

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
if not (DRIVE_A / 'cv' / 'cv_1000_queries.parquet').is_file() and not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

CV_Q_P = DRIVE_A / 'cv' / 'cv_1000_queries.parquet'
CV_P_P = DRIVE_A / 'cv' / 'cv_1000_isomer_panels.parquet'
CV_M_P = DRIVE_A / 'cv' / 'cv_1000_modelA_oof.parquet'
assert CV_Q_P.is_file() and CV_P_P.is_file(), f'Missing Drive cv_1000 files at {DRIVE_A / "cv"}'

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


# ── STEP 1: Load All 1,013 Deduplicated Real Panels (396 val396 + 617 cv_1000) ──
records = {}
rows_by_uid = {}
seen_ik = set()

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))['prefusion']
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
val_g = {str(m): list(g.itertuples(index=False)) for m, g in VAL_DF.groupby('molecule_id', sort=False)}

n_val = 0
for mid in sorted(VAL_TRUTH.keys()):
    info = VAL_TRUTH[mid]
    tsmi = str(info['smiles'])
    tk = ik14(tsmi)
    rlist = val_g.get(mid, [])
    panel = [str(s) for s in E004.get(mid, [])[:25]]
    if not tk or tk in seen_ik or not rlist or not panel:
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
    # E004 prefusion rank score: smooth reciprocal/rank prior for blending
    up_sc = {s: (25.0 - idx) / 25.0 for idx, s in enumerate(panel)}
    records[uid] = {
        'truth_smi': tsmi,
        'ik14': tk,
        'tag': tag,
        'bench': 'val396',
        'is_neg': is_neg,
        'panel': panel,
        'up_sc': up_sc,
    }
    rows_by_uid[uid] = rlist
    n_val += 1

cv_q = pd.read_parquet(CV_Q_P)
cv_p = pd.read_parquet(CV_P_P)
ma_oof = pd.read_parquet(CV_M_P) if CV_M_P.is_file() else None
ma_map = (
    {(str(m), str(s)): float(v) for m, s, v in zip(ma_oof.molecule_id, ma_oof.smiles, ma_oof.modelA_comb)}
    if ma_oof is not None else {}
)
cv_g = {str(m): list(g.itertuples(index=False)) for m, g in cv_q.groupby('molecule_id', sort=False)}

n_cv = 0
n_dup = 0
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
        n_dup += 1
        continue
    seen_ik.add(tk)
    st = str(grp['split_tag'].iloc[0]) if 'split_tag' in grp.columns else 'cv_Fold0'
    if not st.startswith('cv_'):
        st = f'cv_{st}'
    cands = grp['smiles'].astype(str).tolist()
    if ma_map:
        cands = sorted(cands, key=lambda s: -ma_map.get((mid_s, s), -1e9))
    panel = cands[:25]
    up_sc = {s: float(ma_map.get((mid_s, s), (25.0 - idx) / 25.0)) for idx, s in enumerate(panel)}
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
        'bench': 'cv1000',
        'is_neg': is_neg,
        'panel': panel,
        'up_sc': up_sc,
    }
    rows_by_uid[uid] = rlist
    n_cv += 1

ALL_UIDS = sorted(records.keys())
tag_cnt = defaultdict(int)
for u in ALL_UIDS:
    tag_cnt[records[u]['tag']] += 1
print(f'\n[PANELS READY] total={len(ALL_UIDS)} (val396={n_val}, cv1000={n_cv} [dedup={n_dup}]) | tags={dict(sorted(tag_cnt.items()))}', flush=True)

sys.path.insert(0, str(DM1_DIR))
sys.path.insert(0, str(DM2_DIR))
sys.path.insert(0, str(V10_DIR))
import dreams_infer as dm1
import dreams_v2_infer as dm2
import magma_v2_kit as mk
import v6_phys_kit as kit6
import v10_fwdfrag_kit as kit10

# ── STEP 2: Encode Query Spectra & Score ALL 1,013 Panels with Zero-Leak DM1 (fold0) + DM2 ──
print('\n[NEURAL 1/2] Scoring panels with zero-leak DM1 (best_dreams_fold0.pt) + DM2 (best_dreams_v2_balanced_np_cv.pt)...', flush=True)
t_dm = time.time()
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
mod1, meta1 = dm1.load_dreams_checkpoint(dm1_ckpt, device=DEV)
fp_prior1 = meta1['fp_prior'].to(DEV) if 'fp_prior' in meta1 else torch.full((4096,), 0.05, device=DEV)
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
            fl, em = mod1.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
        ems1.append(em.float().cpu()); fps1.append(torch.sigmoid(fl.float()).cpu())
em1a = torch.cat(ems1); fp1a = torch.cat(fps1)
dm1_qem = {u: torch.nn.functional.normalize(em1a[a:b].mean(0, keepdim=True), dim=-1)[0] for u, (a, b) in d1_sl.items()}
dm1_qfp = {u: fp1a[a:b].mean(0) for u, (a, b) in d1_sl.items()}
del ems1, fps1, em1a, fp1a

dm2_ckpt = str(DM2_DIR / 'best_dreams_v2_balanced_np_cv.pt')
mod2, meta2 = dm2.load_dreams_v2_checkpoint(dm2_ckpt, device=DEV)
fp_prior2 = getattr(mod2, 'fp_prior', torch.full((4096,), 0.05)).to(DEV)
ems2, fps2 = [], []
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
            fl, em = mod2.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
        ems2.append(em.float().cpu()); fps2.append(torch.sigmoid(fl.float()).cpu())
em2a = torch.cat(ems2); fp2a = torch.cat(fps2)
dm2_qem = {u: torch.nn.functional.normalize(em2a[a:b].mean(0, keepdim=True), dim=-1)[0] for u, (a, b) in d2_sl.items()}
dm2_qfp = {u: fp2a[a:b].mean(0) for u, (a, b) in d2_sl.items()}
del ems2, fps2, em2a, fp2a

all_smis = sorted({s for u in ALL_UIDS for s in records[u]['panel']})
fp1_l, ds1_l, ok1 = [], [], []
fp2_l, ds2_l, gr2_l, ok2 = [], [], [], []
for idx_s, s in enumerate(all_smis, 1):
    r1 = dm1.featurize_molecule_fp_desc(s)
    if r1 is not None:
        ok1.append(s); fp1_l.append(r1[0]); ds1_l.append(r1[1])
    r2 = dm2.featurize_molecule_all(s)
    if r2 is not None:
        ok2.append(s); fp2_l.append(r2[0]); ds2_l.append(r2[1]); gr2_l.append((r2[4], r2[5], r2[6], r2[7]))
    if idx_s % 10000 == 0:
        print(f'  [FEAT] {idx_s:,}/{len(all_smis):,} ({time.time()-t_dm:.0f}s)', flush=True)

idx1 = {s: i for i, s in enumerate(ok1)}
idx2 = {s: i for i, s in enumerate(ok2)}
fp1_a = np.stack(fp1_l); ds1_a = np.stack(ds1_l)
fp2_a = np.stack(fp2_l); ds2_a = np.stack(ds2_l)

el1 = []
with torch.inference_mode():
    for i0 in range(0, len(ok1), 1024):
        fb = torch.from_numpy(dm1.unpack_fp_batch(fp1_a[i0:i0 + 1024])).to(DEV)
        db = torch.from_numpy(ds1_a[i0:i0 + 1024]).to(DEV)
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            el1.append(mod1.encode_molecule(fb, db).float().cpu())
em1_mol = torch.cat(el1)
del mod1, el1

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
del mod2, el2, gr2_l

dm1_scores, dm2_scores = {}, {}
for uid in ALL_UIDS:
    panel = records[uid]['panel']
    if uid in dm1_qem:
        sm1 = [s for s in panel if s in idx1]
        if sm1:
            ixs = [idx1[s] for s in sm1]
            c_fp = torch.from_numpy(dm1.unpack_fp_batch(fp1_a[ixs])).to(DEV)
            c_em = em1_mol[ixs].to(DEV)
            _, _, _, comb1 = dm1.score_spec_vs_candidates(dm1_qfp[uid].to(DEV), dm1_qem[uid].to(DEV), c_fp, c_em, fp_prior1)
            dm1_scores[uid] = {s: float(v) for s, v in zip(sm1, comb1)}
    if uid in dm2_qem:
        sm2 = [s for s in panel if s in idx2]
        if sm2:
            ixs = [idx2[s] for s in sm2]
            c_fp = torch.from_numpy(dm2.unpack_fp_batch(fp2_a[ixs])).to(DEV)
            c_em = em2_mol[ixs].to(DEV)
            _, _, _, comb2 = dm2.score_spec_vs_candidates(dm2_qfp[uid].to(DEV), dm2_qem[uid].to(DEV), c_fp, c_em, fp_prior2)
            dm2_scores[uid] = {s: float(v) for s, v in zip(sm2, comb2)}

del fp1_a, ds1_a, fp2_a, ds2_a, em1_mol, em2_mol, fp1_l, ds1_l, fp2_l, ds2_l
gc.collect()
torch.cuda.empty_cache()
print(f'[NEURAL 1/2 DONE in {time.time()-t_dm:.1f}s] DM1={len(dm1_scores)} DM2={len(dm2_scores)}', flush=True)

# ── STEP 3: Score ALL 1,013 Panels with Zero-Leak V10-FwdFrag (`best_validation_v10_fwdfrag.pt`) ──
print(f'\n[NEURAL 2/2] Scoring {len(all_smis):,} panel SMILES with Zero-Leak V10_CV (best_validation_v10_fwdfrag.pt)...', flush=True)
t_v10 = time.time()
dummy_g = kit6.smiles_to_graph('C', max_atoms=96)
gcache, elcache, fcache = {}, {}, {}
for idx_s, s in enumerate(all_smis, 1):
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
        print(f'  [CLEAVE] {idx_s:,}/{len(all_smis):,} ({time.time()-t_v10:.0f}s)', flush=True)

ck10 = torch.load(str(V10_DIR / 'best_validation_v10_fwdfrag.pt'), map_location=DEV, weights_only=False)
net10 = kit10.V10TimsFwdFragGPS(ck10['cfg']).to(DEV)
net10.load_state_dict(ck10['state_dict'], strict=True)
net10.eval()

v10_scores = {}
with torch.inference_mode():
    for u_i, uid in enumerate(ALL_UIDS, 1):
        cs = records[uid]['panel']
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
            H10, av10, gm10, adj10, ae10 = net10.encode_graphs(gb, edge_drop=0.0)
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
                c10 = net10.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=DEV),
                    torch.full((K,), float(cer), dtype=torch.float32, device=DEV),
                    torch.full((K,), float(cki), dtype=torch.float32, device=DEV),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=DEV),
                    torch.ones((K,), dtype=torch.float32, device=DEV),
                    torch.full((K,), float(prr), dtype=torch.float32, device=DEV),
                )
                p10 = net10.predict_from_graph_tokens(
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
        if u_i % 250 == 0:
            print(f'  [V10 SCORED] {u_i}/{len(ALL_UIDS)} ({time.time()-t_v10:.0f}s)', flush=True)

del net10, ck10
torch.cuda.empty_cache()
print(f'[NEURAL 2/2 DONE in {time.time()-t_v10:.1f}s] V10={len(v10_scores)}', flush=True)


# ── STEP 4: Apples-to-Apples Evaluation Across All 1,013 Panels (NO COCONUT) ──
def _z_map(panel, d):
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in panel], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2 or float(np.std(arr[ok])) < 1e-9:
        return {}
    mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
    return {s: (float(v) - mu) / sd for s, v, o in zip(panel, arr, ok) if o}


def build_ranked_lists(weights, keep1=False):
    out = {}
    for u in ALL_UIDS:
        panel = records[u]['panel']
        zs = [(_z_map(panel, sc_src.get(u, {})), w) for sc_src, w in weights if w > 0]
        if keep1:
            head = panel[:1]
            rest = panel[1:]
        else:
            head = []
            rest = panel
        scored = []
        for idx, s in enumerate(rest):
            num, den = 0.0, 0.0
            for zm, w in zs:
                if s in zm:
                    num += w * zm[s]
                    den += w
            sc = (num / den) if den > 0.0 else (-1000.0 - idx)
            scored.append((sc, -idx, s))
        scored.sort(reverse=True)
        out[u] = (head + [x[2] for x in scored])[:25]
    return out


UP_MAP = {u: records[u]['up_sc'] for u in ALL_UIDS}
LISTS = {
    'Upstream_Raw (E004/ModelA)': {u: records[u]['panel'] for u in ALL_UIDS},
    'DM1 (fold0) solo':          build_ranked_lists([(dm1_scores, 1.0)], keep1=False),
    'DM2 (bal_np_cv) solo':      build_ranked_lists([(dm2_scores, 1.0)], keep1=False),
    'V10_CV (best_val) solo':    build_ranked_lists([(v10_scores, 1.0)], keep1=False),
    'Neural_3Mod (no upstream)': build_ranked_lists([(v10_scores, 0.40), (dm1_scores, 0.35), (dm2_scores, 0.25)], keep1=False),
    'V24B_Analog (KEEP1=False)': build_ranked_lists([(UP_MAP, 0.35), (v10_scores, 0.30), (dm1_scores, 0.20), (dm2_scores, 0.15)], keep1=False),
    'V24B_Analog (KEEP1=True)':  build_ranked_lists([(UP_MAP, 0.35), (v10_scores, 0.30), (dm1_scores, 0.20), (dm2_scores, 0.15)], keep1=True),
}


def eval_slice(lists_by_uid, uids):
    mrrs, r1s, r3s, r5s = [], [], [], []
    for u in uids:
        tk = records[u]['ik14']
        seen = set(); pos = 0; hit = 0.0; rk_hit = 999
        for s in lists_by_uid[u][:25]:
            k = ik14(s)
            if not k or k in seen:
                continue
            seen.add(k); pos += 1
            if k == tk:
                hit = 1.0 / pos; rk_hit = pos
                break
        mrrs.append(hit)
        r1s.append(int(rk_hit == 1))
        r3s.append(int(rk_hit <= 3))
        r5s.append(int(rk_hit <= 5))
    return float(np.mean(mrrs)), float(np.mean(r1s)), float(np.mean(r3s)), float(np.mean(r5s))


SLICES = {
    'ALL_1013':   ALL_UIDS,
    'val396':     [u for u in ALL_UIDS if records[u]['bench'] == 'val396'],
    'cv1000_617': [u for u in ALL_UIDS if records[u]['bench'] == 'cv1000'],
    'val_timsNP': [u for u in ALL_UIDS if records[u]['tag'] == 'val_timsNP'],
    'val_Fold0':  [u for u in ALL_UIDS if records[u]['tag'] == 'val_Fold0'],
    'cv_F0pos':   [u for u in ALL_UIDS if records[u]['tag'] == 'cv_F0pos'],
    'cv_F0neg':   [u for u in ALL_UIDS if records[u]['tag'] == 'cv_F0neg'],
    'POS_ALL':    [u for u in ALL_UIDS if not records[u]['is_neg']],
    'NEG_ALL':    [u for u in ALL_UIDS if records[u]['is_neg']],
}

print('\n' + '=' * 102)
print('1) APPLES-TO-APPLES NON-COCONUT ZERO-LEAK BENCHMARK ACROSS ALL 1,013 PANELS (MRR@25 / R@1)')
print('=' * 102)
hdr = f'{"Model / Pipeline":27s} | {"ALL(1013)":>12s} | {"val396(396)":>12s} | {"cv1000(617)":>12s} | {"timsNP(246)":>12s} | {"F0neg(289)":>12s}'
print(hdr)
print('-' * 102)
for name, lmap in LISTS.items():
    a_m, a_r, _, _ = eval_slice(lmap, SLICES['ALL_1013'])
    v_m, v_r, _, _ = eval_slice(lmap, SLICES['val396'])
    c_m, c_r, _, _ = eval_slice(lmap, SLICES['cv1000_617'])
    t_m, t_r, _, _ = eval_slice(lmap, SLICES['val_timsNP'])
    n_m, n_r, _, _ = eval_slice(lmap, SLICES['cv_F0neg'])
    print(f'{name:27s} | {a_m:.4f}/{100*a_r:4.1f}% | {v_m:.4f}/{100*v_r:4.1f}% | {c_m:.4f}/{100*c_r:4.1f}% | '
          f'{t_m:.4f}/{100*t_r:4.1f}% | {n_m:.4f}/{100*n_r:4.1f}%', flush=True)

print('\n' + '=' * 102)
print('2) FULL SLICE BREAKDOWN: Upstream_Raw vs V24B_Analog (KEEP1=False vs KEEP1=True) + Implied LB Gap')
print('=' * 102)
print(f'{"Slice":12s} | {"n":>4s} | {"Upstream":>12s} | {"V24B K1=F":>12s} | {"V24B K1=T":>12s} | {"Best dMRR":>9s} | {"Pool-Present->0.541":>19s}')
print('-' * 102)
for sname, uids in SLICES.items():
    um, ur, _, _ = eval_slice(LISTS['Upstream_Raw (E004/ModelA)'], uids)
    fm, fr, _, _ = eval_slice(LISTS['V24B_Analog (KEEP1=False)'], uids)
    km, kr, _, _ = eval_slice(LISTS['V24B_Analog (KEEP1=True)'], uids)
    best_m = max(fm, km)
    imp_miss = max(0.0, 1.0 - (0.541 / best_m)) if best_m > 0 else 0.0
    print(f'{sname:12s} | {len(uids):4d} | {um:.4f}/{100*ur:4.1f}% | {fm:.4f}/{100*fr:4.1f}% | '
          f'{km:.4f}/{100*kr:4.1f}% | {best_m-um:+9.4f} | {100*(1.0-imp_miss):5.1f}% in ({100*imp_miss:4.1f}% miss)', flush=True)

print(f'\n[ALL DONE in {time.time()-t0:.1f}s]', flush=True)
