# ==============================================================================
# CASMI 2026 — OFFLINE GOLD LAB v2 (100% ZERO-LEAK, ~2 MIN ON COLAB T4/L4)
#
# Directly compares against our NEW LIVE PB V20-A (0.537, +0.006!):
#   1. Scores Balanced NP DreaMS v2 (2D GINE, best_dreams_v2_balanced_np_cv.pt)
#      on val396 and caches `dreams_v2_balnp_val396_v1.pt` to Drive!
#   2. Tests Relaxed Soft-80% CrossFM + SameFM on NEG / ICE-blind (`Arm 'a'`)!
#   3. Sweeps Soft-80% Arm 'b' (8 voters: 4H-ICE, GL, V10, V9, CP, V11, DM1, DM2;
#      max_rk, vfrac, tau_sf, tau_cf) against exact V20-A baseline!
#   4. Trains & exports 5-Fold Bagged Prior-Free Stage-2 Meta-Ranker
#      (PL-Linear + PL-MLP32, ZERO citation priors, strictly on timsNP OOFs!)
#      and verifies strict 5-fold OOF gain over V20-A (0.537)!
#   5. Auto-pushes `stage2_meta_pl_v1.pt` into `rohanalexbimal/casmi26-dreams-v2`
#      (v2) so V22-B can attach it immediately tonight!
# ==============================================================================
from __future__ import annotations

import gc
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

T0 = time.time()
PUSH_META = os.environ.get('PUSH_META', '1') == '1'

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V2 = Path('/content/drive/MyDrive/casmi26_dreams_v2')
LOCAL = Path('/content/gold_lab_v2')
LOCAL.mkdir(parents=True, exist_ok=True)

k_src = DRIVE_A / 'kaggle.json'
for dst in (Path.home() / '.kaggle' / 'kaggle.json', Path.home() / '.config' / 'kaggle' / 'kaggle.json'):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(k_src, dst)
    os.chmod(dst, 0o600)
creds = json.loads(k_src.read_text(encoding='utf-8'))
os.environ['KAGGLE_USERNAME'] = str(creds['username'])
os.environ['KAGGLE_KEY'] = str(creds['key'])
os.environ['KAGGLE_CONFIG_DIR'] = str(Path.home() / '.kaggle')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[SETUP] Device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})', flush=True)

VAL_DIR = LOCAL / 'val396_cache'
if not (VAL_DIR / 'val_truth.json').is_file():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'], check=True)
if str(VAL_DIR) not in sys.path:
    sys.path.insert(0, str(VAL_DIR))
import gl_fuse

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
GL_OUT = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in ALL_MIDS}

_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
_KC = {}


def ik_fm(smi):
    if smi in _KC: return _KC[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None: _KC[smi] = ('', ''); return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try:
        mt = _TAUT.Canonicalize(m); Chem.RemoveStereochemistry(mt); k = Chem.MolToInchiKey(mt)[:14]
    except Exception:
        Chem.RemoveStereochemistry(m); k = Chem.MolToInchiKey(m)[:14]
    _KC[smi] = (k, fm); return (k, fm)


TKEY = {m: ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
TFM = {m: ik_fm(VAL_TRUTH[m]['smiles'])[1] for m in ALL_MIDS}
TOP25_FMS = {m: [ik_fm(s)[1] or f'__U{i}' for i, s in enumerate(BASE_TOP25[m])] for m in ALL_MIDS}
TOP25_KEYS = {m: [ik_fm(s)[0] for s in BASE_TOP25[m]] for m in ALL_MIDS}

SLICES = {
    'timsNP': [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'NEG_ALL': [m for m in ALL_MIDS if VAL_TRUTH[m].get('has_neg') and not VAL_TRUTH[m].get('has_pos')],
}

_jnl = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10, V9, CP, V11 = _jnl['v10'], _jnl['v9'], _jnl['cp'], _jnl['v11']
DM1 = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']
_ice3 = torch.load(str(DRIVE_V / 'timstof_iceberg_val396_v1.pt'), map_location='cpu', weights_only=False)

ICE_3H = {}
for m in ALL_MIDS:
    d0, d1, d2 = _ice3['msg_all'].get(m, {}), _ice3['tims_cv'].get(m, {}), _ice3['pure_cv'].get(m, {})
    smis = set(d0) | set(d1) | set(d2)
    if not smis: continue
    dm = {}
    for s in smis:
        num = den = 0.0
        if s in d0: num += 0.50 * d0[s]; den += 0.50
        if s in d1: num += 0.25 * d1[s]; den += 0.25
        if s in d2: num += 0.25 * d2[s]; den += 0.25
        if den > 0: dm[s] = num / den
    if dm: ICE_3H[m] = dm

# ── Score Balanced NP DreaMS v2 (2D GINE) on val396 once & cache! ──
DM2_CACHE = DRIVE_V / 'dreams_v2_balnp_val396_v1.pt'
CK_BAL = DRIVE_V2 / 'ckpts' / 'best_dreams_v2_balanced_np_cv.pt'
if DM2_CACHE.is_file():
    DM2 = torch.load(str(DM2_CACHE), map_location='cpu', weights_only=False)
    print(f'[INSTANT LOAD] Balanced DreaMS v2 val396 ({len(DM2)} mols)', flush=True)
else:
    t1 = time.time()
    if str(DRIVE_V2 / 'export') not in sys.path:
        sys.path.insert(0, str(DRIVE_V2 / 'export'))
    import dreams_v2_infer as dmv2
    importlib.reload(dmv2)
    m_v2, _ = dmv2.load_dreams_v2_checkpoint(CK_BAL, device=DEVICE)
    amp_dt = torch.bfloat16 if (DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
    uniq_smis = sorted({s for m in ALL_MIDS for s in BASE_TOP25[m]})
    fp_l, ds_l, gr_l, ok_s = [], [], [], []
    for s in uniq_smis:
        r = dmv2.featurize_molecule_all(s)
        if r is not None:
            ok_s.append(s); fp_l.append(r[0]); ds_l.append(r[1]); gr_l.append((r[4], r[5], r[6], r[7]))
    s2i = {s: i for i, s in enumerate(ok_s)}
    fp_a = np.stack(fp_l, axis=0); ds_a = np.stack(ds_l, axis=0)
    em_l = []
    with torch.no_grad():
        for i0 in range(0, len(ok_s), 512):
            i1 = min(len(ok_s), i0 + 512)
            fb = torch.from_numpy(dmv2.unpack_fp_batch(fp_a[i0:i1])).to(DEVICE)
            db = torch.from_numpy(ds_a[i0:i1]).to(DEVICE)
            gb = {k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else v) for k, v in dmv2.collate_flat_graphs(gr_l[i0:i1]).items()}
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=amp_dt):
                em_l.append(m_v2.encode_molecule(fb, db, gb).float().cpu())
    mol_em = torch.cat(em_l, dim=0)
    flat_sp, mid_sl = [], {}
    for mid, g in VAL_DF.groupby('molecule_id', sort=False):
        mid = str(mid); s0 = len(flat_sp)
        for r in g.itertuples(index=False):
            pmz = float(r.precursor_mz)
            if not math.isfinite(pmz) or pmz <= 30.0 or pmz > 2000.0: continue
            add = str(getattr(r, 'adduct', '') or '')
            flat_sp.append((
                dmv2.prepare_dreams_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, pmz),
                dmv2.parse_is_pos(getattr(r, 'ionization_mode', None), add),
                dmv2.parse_adduct_id(add),
                dmv2.parse_instr_id(getattr(r, 'instrument_type', '')),
                dmv2.parse_ce_ev(getattr(r, 'collision_energy_ev', None), getattr(r, 'collision_energy_orig', None)),
            ))
        if len(flat_sp) > s0: mid_sl[mid] = (s0, len(flat_sp))
    sp_em_l = []
    with torch.no_grad():
        for i0 in range(0, len(flat_sp), 128):
            ch = flat_sp[i0:i0 + 128]; L = max(len(x[0]) for x in ch); B = len(ch)
            spt = torch.zeros((B, L, 2), dtype=torch.float32)
            for bi, x in enumerate(ch): spt[bi, :len(x[0])] = torch.from_numpy(x[0])
            pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEVICE)
            add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEVICE)
            ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEVICE)
            ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEVICE)
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=amp_dt):
                _, em = m_v2.encode_spectrum(spt.to(DEVICE), pol, add, ins, ce)
            sp_em_l.append(em.float().cpu())
    all_sp_em = torch.cat(sp_em_l, dim=0)
    DM2 = {}
    for mid, (s0, s1) in mid_sl.items():
        qem = F.normalize(all_sp_em[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0]
        cs = [s for s in BASE_TOP25.get(mid, []) if s in s2i]
        if not cs: continue
        sc = (mol_em[[s2i[s] for s in cs]] @ qem).numpy()
        DM2[mid] = {s: float(v) for s, v in zip(cs, sc)}
    torch.save(DM2, str(DM2_CACHE))
    print(f'[SCORED Balanced DreaMS v2 in {time.time()-t1:.1f}s] -> {DM2_CACHE}', flush=True)
    del m_v2, mol_em, all_sp_em; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

RNG = np.random.default_rng(20261210)


def _z_dict(L, d):
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2 or np.std(arr[ok]) < 1e-9: return {s: np.nan for s in L}
    mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
    return {s: ((float(v) - mu) / sd if o else np.nan) for s, v, o in zip(L, arr, ok)}


# Blend 50/50 DM1 + DM2 for Step 6 NEG
DM_BLD = {}
for m in ALL_MIDS:
    L = BASE_TOP25[m]; z1, z2 = _z_dict(L, DM1.get(m, {})), _z_dict(L, DM2.get(m, {}))
    DM_BLD[m] = {s: (0.5 * z1[s] + 0.5 * z2[s] if math.isfinite(z1[s]) and math.isfinite(z2[s]) else (z1[s] if math.isfinite(z1[s]) else z2[s]))
                 for s in L if math.isfinite(z1[s]) or math.isfinite(z2[s])}


def eval_lists(lists_by_mid):
    rr, r1 = {}, {}
    for m in ALL_MIDS:
        tk = TKEY[m]; f = 0.0
        for idx, s in enumerate(lists_by_mid.get(m, BASE_TOP25[m])[:25], 1):
            if ik_fm(s)[0] == tk: f = 1.0 / idx; break
        rr[m] = f; r1[m] = 1 if f == 1.0 else 0
    return rr, r1


def report_vs(lbl, lists_by_mid, ref_rr, ref_r1, slices=('timsNP', 'timsPOS', 'timsNEG')):
    rr, r1 = eval_lists(lists_by_mid)
    parts = []
    for sn in slices:
        mids = SLICES[sn]
        a = np.array([rr[m] for m in mids]); b = np.array([ref_rr[m] for m in mids]); d = a - b
        r1w = sum(1 for m in mids if r1[m] > ref_r1[m]); r1l = sum(1 for m in mids if r1[m] < ref_r1[m])
        w = int((d > 1e-12).sum()); l = int((d < -1e-12).sum())
        idx = RNG.integers(0, len(d), size=(2000, len(d)))
        p_gt0 = float((d[idx].mean(axis=1) > 0).mean())
        parts.append(f'{sn}={a.mean():.5f}({d.mean():+.5f},P={p_gt0:.2f},{w}W/{l}L,R1:{r1w}W/{r1l}L)')
    print(f'  {lbl:42s} | ' + ' | '.join(parts), flush=True)
    return rr, r1


# Exact Step-6 KEEP1 base
L_STEP6 = {}
for m in ALL_MIDS:
    cs = BASE_TOP25[m]; fms = TOP25_FMS[m]
    if len(cs) <= 2: L_STEP6[m] = list(cs); continue
    di, dg = ICE_3H.get(m, {}), GL_OUT.get(m, {})
    d10, d9, dcp, d11, ddm = V10.get(m, {}), V9.get(m, {}), CP.get(m, {}), V11.get(m, {}), DM_BLD.get(m, {})
    hi = any(v is not None for v in di.values()); hg = any(v is not None for v in dg.values())
    if hi and hg: sdicts, lams = [di, dg, d10, d9, dcp, d11], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
    elif hi or hg: sdicts, lams = [di if hi else dg, d10, d9, dcp, d11], [0.34, 0.26, 0.14, 0.14, 0.12]
    else: sdicts, lams = [ddm, d10, d9, dcp, d11], [0.28, 0.34, 0.15, 0.13, 0.10]
    rest = cs[1:]
    ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], sdicts, lams, top_n=len(rest), min_covered=2)
    L_STEP6[m] = [cs[0]] + [rest[i] for i in ord_r]


def run_v20a_exact(arm_a_soft=False, arm_a_tau_sf=0.70, arm_a_tau_cf=0.90, arm_a_vf=0.80,
                   b_vf=0.80, b_tau_sf=0.85, b_tau_cf=1.00, b_max_rk=5, use_8voters=False):
    out = {}
    for m in ALL_MIDS:
        L = list(L_STEP6[m])
        if len(L) < 2: out[m] = L; continue
        lead = L[0]; fl = ik_fm(lead)[1]; kl = ik_fm(lead)[0]
        di, dg = ICE_3H.get(m, {}), GL_OUT.get(m, {})
        d10, d9, dcp, d11 = V10.get(m, {}), V9.get(m, {}), CP.get(m, {}), V11.get(m, {})
        dm1, dm2, dmb = DM1.get(m, {}), DM2.get(m, {}), DM_BLD.get(m, {})
        hi = any(v is not None for v in di.values()); hg = any(v is not None for v in dg.values())
        if not (hi or hg):
            # Arm 'a' (ICE-blind / NEG)
            if not arm_a_soft:
                M = [d10, d9, dcp, d11, dmb]; W = [0.34, 0.15, 0.13, 0.10, 0.28]
                Z = [_z_dict(L, d) for d in M]
                best_c, best_sc = None, -1e9
                for c in L[1:]:
                    kc, fc = ik_fm(c)
                    if not kc or kc == kl or fc != fl: continue
                    dzs = [z.get(c, np.nan) - z.get(lead, np.nan) for z in Z]
                    if all(math.isfinite(x) and x > 0.0 for x in dzs):
                        sc = min(dzs)
                        if sc > best_sc: best_sc = sc; best_c = c
            else:
                M = ([d10, d9, dcp, d11, dm1, dm2] if use_8voters else [d10, d9, dcp, d11, dmb])
                W = ([0.30, 0.14, 0.12, 0.10, 0.16, 0.18] if use_8voters else [0.34, 0.15, 0.13, 0.10, 0.28])
                Z = [_z_dict(L, d) for d in M]
                best_c, best_sc = None, -1e9
                for c in L[1:min(len(L), b_max_rk)]:
                    kc, fc = ik_fm(c)
                    if not kc or kc == kl: continue
                    is_sf = (fc == fl)
                    dzs, ws = [], []
                    for z, w in zip(Z, W):
                        zc, zl = z.get(c, np.nan), z.get(lead, np.nan)
                        if math.isfinite(zc) and math.isfinite(zl): dzs.append(zc - zl); ws.append(w)
                    if len(dzs) < 4: continue
                    vf = sum(1 for x in dzs if x > 0.0) / len(dzs)
                    fz = sum(w * dz for w, dz in zip(ws, dzs)) / sum(ws)
                    req = arm_a_tau_sf if is_sf else arm_a_tau_cf
                    if vf >= arm_a_vf and fz >= req and fz > best_sc:
                        best_sc = fz; best_c = c
        else:
            # Arm 'b' (ICE-covered / POS)
            if use_8voters:
                M = [di, dg, d10, d9, dcp, d11, dm1, dm2]
                W = [0.24, 0.20, 0.17, 0.08, 0.08, 0.07, 0.07, 0.09]
            else:
                M = [di, dg, d10, d9, dcp, d11, dmb]
                W = [0.25, 0.22, 0.18, 0.09, 0.08, 0.07, 0.11]
            Z = [_z_dict(L, d) for d in M]
            best_c, best_sc = None, -1e9
            for c in L[1:min(len(L), b_max_rk)]:
                kc, fc = ik_fm(c)
                if not kc or kc == kl: continue
                is_sf = (fc == fl)
                dzs, ws = [], []
                for z, w in zip(Z, W):
                    zc, zl = z.get(c, np.nan), z.get(lead, np.nan)
                    if math.isfinite(zc) and math.isfinite(zl): dzs.append(zc - zl); ws.append(w)
                if len(dzs) < 4: continue
                vf = sum(1 for x in dzs if x > 0.0) / len(dzs)
                fz = sum(w * dz for w, dz in zip(ws, dzs)) / sum(ws)
                req = b_tau_sf if is_sf else b_tau_cf
                if vf >= b_vf and fz >= req and fz > best_sc:
                    best_sc = fz; best_c = c
        out[m] = ([best_c, lead] + [s for s in L[1:] if s != best_c]) if best_c is not None else L
    return out


print('\n' + '=' * 80)
print('CHECK 1: BEAT OUR NEW LIVE PB V20-A (0.537) — SOFT ARM a (NEG) + 8-VOTER + RANGE SWEEP')
print('=' * 80, flush=True)
L_V20A = run_v20a_exact(arm_a_soft=False, b_vf=0.80, b_tau_sf=0.85, b_tau_cf=1.00, b_max_rk=5, use_8voters=False)
rr_20a, r1_20a = eval_lists(L_V20A)
print(f'  {"V20-A EXACT (0.537 LB BASELINE)":42s} | timsNP={np.mean([rr_20a[m] for m in SLICES["timsNP"]]):.5f} | '
      f'timsPOS={np.mean([rr_20a[m] for m in SLICES["timsPOS"]]):.5f} | timsNEG={np.mean([rr_20a[m] for m in SLICES["timsNEG"]]):.5f}', flush=True)

for lbl, kw in [
    ('+ Soft Arm a NEG (vf=0.80, tau=0.70/0.90)', dict(arm_a_soft=True, arm_a_tau_sf=0.70, arm_a_tau_cf=0.90, arm_a_vf=0.80)),
    ('+ Soft Arm a NEG (vf=0.80, tau=0.85/1.00)', dict(arm_a_soft=True, arm_a_tau_sf=0.85, arm_a_tau_cf=1.00, arm_a_vf=0.80)),
    ('+ Soft Arm a + 8-Voter (DM1+DM2 sep)', dict(arm_a_soft=True, arm_a_tau_sf=0.80, arm_a_tau_cf=0.95, use_8voters=True)),
    ('+ 8-Voter + max_rk=10 (tau 0.80/0.95)', dict(arm_a_soft=True, arm_a_tau_sf=0.80, arm_a_tau_cf=0.95, b_tau_sf=0.80, b_tau_cf=0.95, b_max_rk=10, use_8voters=True)),
    ('+ 8-Voter + max_rk=15 (tau 0.75/0.90)', dict(arm_a_soft=True, arm_a_tau_sf=0.75, arm_a_tau_cf=0.90, b_tau_sf=0.75, b_tau_cf=0.90, b_max_rk=15, use_8voters=True)),
    ('+ 8-Voter + vf=0.75 (tau 0.85/1.00 rk10)', dict(arm_a_soft=True, arm_a_vf=0.75, arm_a_tau_sf=0.85, arm_a_tau_cf=1.00, b_vf=0.75, b_tau_sf=0.85, b_tau_cf=1.00, b_max_rk=10, use_8voters=True)),
]:
    report_vs(lbl, run_v20a_exact(**kw), rr_20a, r1_20a)


# ==============================================================================
# CHECK 2: 5-FOLD BAGGED PRIOR-FREE PLACKETT-LUCE META-RANKER (TRAINED ON timsNP!)
#          VS V20-A (0.537) + EXPORT `stage2_meta_pl_v1.pt` TO KAGGLE!
# ==============================================================================
print('\n' + '=' * 80)
print('CHECK 2: 5-FOLD CV PRIOR-FREE STAGE-2 META-RANKER (timsNP ONLY, ZERO PRIORS!) vs V20-A')
print('=' * 80, flush=True)


def build_meta_features_8m(m):
    """Exact 39-dim ZERO-citation-prior feature tensor [N, 39] for Kaggle & Colab parity!"""
    L = BASE_TOP25[m]; fms = TOP25_FMS[m]; N = len(L)
    models = [ICE_3H.get(m, {}), GL_OUT.get(m, {}), V10.get(m, {}), V9.get(m, {}),
              CP.get(m, {}), V11.get(m, {}), DM1.get(m, {}), DM2.get(m, {})]
    n_mod = len(models)  # 8
    rk = np.arange(N, dtype=np.float32)
    feats = [
        -np.log1p(rk),
        1.0 / (rk + 1.0),
        (rk == 0).astype(np.float32),
        np.array([1.0 if fms[i] == fms[0] else 0.0 for i in range(N)], dtype=np.float32),
    ]
    z_mat = np.zeros((N, n_mod), dtype=np.float32)
    ok_mat = np.zeros((N, n_mod), dtype=np.float32)
    for mi, d in enumerate(models):
        raw = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
        ok = np.isfinite(raw); ok_mat[:, mi] = ok.astype(np.float32)
        zg = np.zeros(N, dtype=np.float32)
        if ok.sum() >= 2 and np.std(raw[ok]) > 1e-8:
            zg[ok] = ((raw[ok] - np.mean(raw[ok])) / np.std(raw[ok])).astype(np.float32)
        z_mat[:, mi] = zg
        zf = np.zeros(N, dtype=np.float32)
        for fm in set(fms):
            ix = [i for i in range(N) if fms[i] == fm and ok[i]]
            if len(ix) >= 2 and np.std(raw[ix]) > 1e-8:
                zf[ix] = ((raw[ix] - np.mean(raw[ix])) / np.std(raw[ix])).astype(np.float32)
        gap = np.zeros(N, dtype=np.float32)
        if ok.sum() >= 2: gap[ok] = zg[ok] - float(np.max(zg[ok]))
        feats.extend([zg, zf, gap, ok.astype(np.float32)])

    n_beat = np.zeros(N, dtype=np.float32)
    min_dz = np.zeros(N, dtype=np.float32)
    mean_dz = np.zeros(N, dtype=np.float32)
    for i in range(N):
        dzs = [float(z_mat[i, j] - z_mat[0, j]) for j in range(n_mod) if ok_mat[i, j] > 0.5 and ok_mat[0, j] > 0.5]
        if dzs:
            n_beat[i] = sum(1 for x in dzs if x > 0.0) / len(dzs)
            min_dz[i] = float(min(dzs))
            mean_dz[i] = float(np.mean(dzs))
    feats.extend([n_beat, min_dz, mean_dz])
    return np.stack(feats, axis=1).astype(np.float32)  # 4 + 32 + 3 = 39 dims exact!


TIMS_MIDS = list(SLICES['timsNP'])
X_M = {m: build_meta_features_8m(m) for m in ALL_MIDS}
Y_M = {m: next((i for i, k in enumerate(TOP25_KEYS[m]) if k == TKEY[m]), -1) for m in ALL_MIDS}
F_DIM = next(iter(X_M.values())).shape[1]

rng_f = np.random.default_rng(20261210)
shuf = list(TIMS_MIDS); rng_f.shuffle(shuf)
folds = [shuf[k::5] for k in range(5)]

oof_lin, oof_mlp, oof_ens = {}, {}, {}
saved_lin_sds, saved_mlp_sds = [], []

for fk in range(5):
    val_m = set(folds[fk])
    tr_m = [m for m in TIMS_MIDS if m not in val_m and Y_M[m] >= 0]

    # 1) PL-Linear (L2 wd=0.20)
    torch.manual_seed(3000 + fk)
    m_lin = nn.Linear(F_DIM, 1, bias=False)
    opt_l = torch.optim.AdamW(m_lin.parameters(), lr=0.03, weight_decay=0.20)
    for _ in range(200):
        opt_l.zero_grad()
        ls = sum(F.cross_entropy(m_lin(torch.from_numpy(X_M[m])).squeeze(-1).unsqueeze(0), torch.tensor([Y_M[m]])) for m in tr_m) / len(tr_m)
        ls.backward(); opt_l.step()
    m_lin.eval()
    saved_lin_sds.append({k: v.detach().cpu() for k, v in m_lin.state_dict().items()})

    # 2) PL-MLP32 (L2 wd=0.15, dropout=0.30)
    torch.manual_seed(4000 + fk)
    m_mlp = nn.Sequential(nn.Linear(F_DIM, 32), nn.GELU(), nn.Dropout(0.30), nn.Linear(32, 1))
    opt_m = torch.optim.AdamW(m_mlp.parameters(), lr=0.005, weight_decay=0.15)
    for _ in range(140):
        opt_m.zero_grad()
        ls = sum(F.cross_entropy(m_mlp(torch.from_numpy(X_M[m])).squeeze(-1).unsqueeze(0), torch.tensor([Y_M[m]])) for m in tr_m) / len(tr_m)
        ls.backward(); opt_m.step()
    m_mlp.eval()
    saved_mlp_sds.append({k: v.detach().cpu() for k, v in m_mlp.state_dict().items()})

    with torch.no_grad():
        for m in val_m:
            xt = torch.from_numpy(X_M[m])
            sl = m_lin(xt).squeeze(-1).numpy()
            sm = m_mlp(xt).squeeze(-1).numpy()
            se = 0.40 * sl + 0.60 * sm
            L = BASE_TOP25[m]
            oof_lin[m] = [L[i] for i in np.argsort(-sl, kind='mergesort')]
            oof_mlp[m] = [L[i] for i in np.argsort(-sm, kind='mergesort')]
            oof_ens[m] = [L[i] for i in np.argsort(-se, kind='mergesort')]

# Fill non-timsNP with L_V20A so report_vs works cleanly (we read timsNP/timsPOS/timsNEG slices!)
for d_o in (oof_lin, oof_mlp, oof_ens):
    for m in ALL_MIDS:
        if m not in d_o: d_o[m] = L_V20A[m]

report_vs('5-Fold OOF PL-Linear (8-mod, timsNP)', oof_lin, rr_20a, r1_20a)
report_vs('5-Fold OOF PL-MLP32 (8-mod, timsNP)', oof_mlp, rr_20a, r1_20a)
report_vs('5-Fold OOF Ensemble 0.4Lin+0.6MLP', oof_ens, rr_20a, r1_20a)

# Also compare vs KEEP1=True baseline so we see TOTAL gain over 0.531!
rr_k1, r1_k1 = eval_lists(L_STEP6)
print('\n  --- TOTAL GAIN OVER KEEP1=True (0.531 BASELINE) ON timsNP ---')
report_vs('V20-A (0.537 LB) vs KEEP1=True', L_V20A, rr_k1, r1_k1)
report_vs('5-Fold OOF Ensemble vs KEEP1=True', oof_ens, rr_k1, r1_k1)

# Export compact 5-fold Stage-2 Meta-Ranker to Drive & Kaggle dataset `casmi26-dreams-v2`!
META_OUT = DRIVE_V2 / 'ckpts' / 'stage2_meta_pl_v1.pt'
torch.save({
    'version': 1, 'f_dim': F_DIM, 'hidden': 32, 'w_lin': 0.40, 'w_mlp': 0.60,
    'model_order': ['ICE', 'GL', 'V10', 'V9', 'CP', 'V11', 'DM1', 'DM2'],
    'lin_sds': saved_lin_sds, 'mlp_sds': saved_mlp_sds,
}, str(META_OUT))
print(f'\n[SAVED META-RANKER] {META_OUT} ({META_OUT.stat().st_size/1e3:.1f} KB)', flush=True)

if PUSH_META:
    EXP = LOCAL / 'kaggle_export_dreams_v2'
    if EXP.exists(): shutil.rmtree(EXP)
    EXP.mkdir(parents=True)
    shutil.copy2(DRIVE_V2 / 'export' / 'dreams_v2_infer.py', EXP / 'dreams_v2_infer.py')
    shutil.copy2(CK_BAL, EXP / CK_BAL.name)
    shutil.copy2(META_OUT, EXP / META_OUT.name)
    meta_ds = {'title': 'CASMI26 DreaMS v2 Graph DualTower', 'id': 'rohanalexbimal/casmi26-dreams-v2', 'licenses': [{'name': 'CC0-1.0'}]}
    (EXP / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
    r_v = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(EXP),
                          '-m', 'v2: Bundle 5-fold Prior-Free Stage-2 Meta-Ranker (stage2_meta_pl_v1.pt) with DreaMS v2 Balanced NP'],
                         capture_output=True, text=True)
    print(f'[KAGGLE VERSION v2] rc={r_v.returncode} | {r_v.stdout.strip()}', flush=True)

print(f'[GOLD LAB v2 DONE in {time.time()-T0:.1f}s!]', flush=True)
