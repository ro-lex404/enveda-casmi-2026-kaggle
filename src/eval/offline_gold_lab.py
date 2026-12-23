# ==============================================================================
# CASMI 2026 — OFFLINE GOLD LAB (100% ZERO-LEAK, ~2-3 MIN ON COLAB T4/L4)
#
# Uses ALREADY-CACHED zero-leak Drive files:
#   - jnliang_val396_scores_ZEROLK_v2.pt (best_validation ONLY: V10, V9, CP, V11)
#   - timstof_iceberg_val396_v1.pt       (3-Head zero-leak timsTOF-ICEBERG!)
#   - gl_out.json                        (GLACIER)
#   - dreams_2fold_phase2_v1.pt          (DreaMS v1 2-Fold)
#   - best_dreams_v2_cv_zeroleak_s20261209.pt (DreaMS v2 Ep 8 w/ 2D GINE!)
#
# Measures exact zero-leak 2,000-bootstrap P(>0) for:
#   CHECK 1: DreaMS v2 (Ep 8, 2D GINE) vs DreaMS v1 & Orthogonality Blend!
#   CHECK 2: Same-Formula vs Cross-Formula Rank-1 Error Anatomy on val396!
#   CHECK 3: Decoupled STRAT (Pure-Spectral on Weak, ZERO citation prior!)
#            + Soft-Margin Rank-1 Unlock Sweep (same-FM & cross-FM!)
#   CHECK 4: 5-Fold Molecule-Disjoint CV Prior-Free Plackett-Luce Stage-2
#            Meta-Ranker (Joint Ranks 1-25, ZERO citation priors!)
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
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V2 = Path('/content/drive/MyDrive/casmi26_dreams_v2')
LOCAL = Path('/content/gold_lab_work')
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

# ── Load val396 cache ──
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
    'ALL': ALL_MIDS,
    'timsNP': [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'Fold0': [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
    'NEG': [m for m in ALL_MIDS if VAL_TRUTH[m].get('has_neg') and not VAL_TRUTH[m].get('has_pos')],
}

# Load cached zero-leak scores
_jnl = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10, V9, CP, V11 = _jnl['v10'], _jnl['v9'], _jnl['cp'], _jnl['v11']
DM1 = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']
_ice3 = torch.load(str(DRIVE_V / 'timstof_iceberg_val396_v1.pt'), map_location='cpu', weights_only=False)


def _blend_ice(w0, w1, w2):
    out = {}
    for m in ALL_MIDS:
        d0, d1, d2 = _ice3['msg_all'].get(m, {}), _ice3['tims_cv'].get(m, {}), _ice3['pure_cv'].get(m, {})
        smis = set(d0) | set(d1) | set(d2)
        if not smis: continue
        dm = {}
        for s in smis:
            num = den = 0.0
            if s in d0 and w0 > 0: num += w0 * d0[s]; den += w0
            if s in d1 and w1 > 0: num += w1 * d1[s]; den += w1
            if s in d2 and w2 > 0: num += w2 * d2[s]; den += w2
            if den > 0: dm[s] = num / den
        if dm: out[m] = dm
    return out


ICE_3H = _blend_ice(0.50, 0.25, 0.25)
ICE_VAN = _blend_ice(1.0, 0.0, 0.0)
print(f'[LOADED ZERO-LEAK CACHES] V10={len(V10)} V9={len(V9)} CP={len(CP)} V11={len(V11)} ICE3H={len(ICE_3H)} GL={len(GL_OUT)} DM1={len(DM1)}', flush=True)


# ==============================================================================
# CHECK 1: DreaMS v2 (Ep 8, 2D GINE) vs DreaMS v1 (2-Fold) ORTHOGONALITY CHECK
# ==============================================================================
print('\n' + '=' * 80)
print('CHECK 1: DreaMS v2 (Ep 8, 2D GINE) vs DreaMS v1 (2-Fold) & ORTHOGONALITY BLEND')
print('=' * 80, flush=True)

DM2_V2_CACHE = DRIVE_V / 'dreams_v2_ep8_val396_v1.pt'
DM2_V2 = {}
CK_V2 = DRIVE_V2 / 'ckpts' / 'best_dreams_v2_cv_zeroleak_s20261209.pt'
if DM2_V2_CACHE.is_file():
    DM2_V2 = torch.load(str(DM2_V2_CACHE), map_location='cpu', weights_only=False)
    print(f'[INSTANT LOAD] DreaMS v2 Ep8 val396 scores ({len(DM2_V2)} mols)', flush=True)
elif CK_V2.is_file() and (DRIVE_V2 / 'export' / 'dreams_v2_infer.py').is_file():
    t1 = time.time()
    if str(DRIVE_V2 / 'export') not in sys.path:
        sys.path.insert(0, str(DRIVE_V2 / 'export'))
    import dreams_v2_infer as dmv2
    importlib.reload(dmv2)
    m_v2, meta_v2 = dmv2.load_dreams_v2_checkpoint(CK_V2, device=DEVICE)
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

    # Encode val396 spectra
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
        if len(flat_sp) > s0:
            mid_sl[mid] = (s0, len(flat_sp))
    sp_em_l = []
    with torch.no_grad():
        for i0 in range(0, len(flat_sp), 128):
            ch = flat_sp[i0:i0 + 128]
            L = max(len(x[0]) for x in ch); B = len(ch)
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
    for mid, (s0, s1) in mid_sl.items():
        qem = F.normalize(all_sp_em[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0]
        cs = [s for s in BASE_TOP25.get(mid, []) if s in s2i]
        if not cs: continue
        sc = (mol_em[[s2i[s] for s in cs]] @ qem).numpy()
        DM2_V2[mid] = {s: float(v) for s, v in zip(cs, sc)}
    torch.save(DM2_V2, str(DM2_V2_CACHE))
    print(f'[SCORED DreaMS v2 Ep8 in {time.time()-t1:.1f}s] {len(DM2_V2)} mols -> {DM2_V2_CACHE}', flush=True)
    del m_v2, mol_em, all_sp_em; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
else:
    print(f'[SKIP] Missing {CK_V2}', flush=True)


def _solo_eval(lbl, sd_map, same_fm_only=True):
    parts = []
    for sn in ('ALL', 'timsNP', 'Fold0', 'NEG'):
        rrs = []
        for m in SLICES[sn]:
            sd = sd_map.get(m, {})
            tfm, tk = TFM[m], TKEY[m]
            v = [(s, sd[s]) for s in BASE_TOP25[m]
                 if (not same_fm_only or ik_fm(s)[1] == tfm) and s in sd and sd[s] is not None and math.isfinite(float(sd[s]))]
            if len(v) < 2: continue
            v.sort(key=lambda x: -float(x[1]))
            f = 0.0
            for rk, (s, _) in enumerate(v, 1):
                if ik_fm(s)[0] == tk: f = 1.0 / rk; break
            rrs.append(f)
        parts.append(f'{sn}={np.mean(rrs):.4f}({len(rrs)})' if rrs else f'{sn}=N/A')
    print(f'  [{"SAME-FM" if same_fm_only else "ALL-25 ":7s}] {lbl:30s} | ' + ' | '.join(parts), flush=True)


def _blend_dicts(d1, d2, w1, w2):
    out = {}
    for m in ALL_MIDS:
        a, b = d1.get(m, {}), d2.get(m, {})
        smis = BASE_TOP25[m]
        va = np.array([float(a[s]) if (s in a and a[s] is not None) else np.nan for s in smis])
        vb = np.array([float(b[s]) if (s in b and b[s] is not None) else np.nan for s in smis])
        def _z(x):
            ok = np.isfinite(x); z = np.zeros_like(x)
            if ok.sum() >= 2 and np.std(x[ok]) > 1e-8: z[ok] = (x[ok] - np.mean(x[ok])) / np.std(x[ok])
            return z, ok
        za, oka = _z(va); zb, okb = _z(vb)
        dm = {}
        for i, s in enumerate(smis):
            if oka[i] and okb[i]: dm[s] = float(w1 * za[i] + w2 * zb[i])
            elif oka[i]: dm[s] = float(za[i])
            elif okb[i]: dm[s] = float(zb[i])
        if dm: out[m] = dm
    return out


DM_BLD_65 = _blend_dicts(DM1, DM2_V2, 0.65, 0.35) if DM2_V2 else DM1
DM_BLD_50 = _blend_dicts(DM1, DM2_V2, 0.50, 0.50) if DM2_V2 else DM1
for mode_sf in (True, False):
    _solo_eval('DreaMS v1 (2-Fold)', DM1, mode_sf)
    if DM2_V2:
        _solo_eval('DreaMS v2 (Ep 8, 2D GINE)', DM2_V2, mode_sf)
        _solo_eval('Blend 0.65 v1 + 0.35 v2', DM_BLD_65, mode_sf)
        _solo_eval('Blend 0.50 v1 + 0.50 v2', DM_BLD_50, mode_sf)
    _solo_eval('V10_CV (best_val zero-leak)', V10, mode_sf)
    _solo_eval('3H-ICEBERG (0.50/0.25/0.25)', ICE_3H, mode_sf)


# ==============================================================================
# CHECK 2: EXACT ANATOMY OF RANK-1 ERRORS ON VAL396 (SAME-FM vs CROSS-FM!)
# ==============================================================================
print('\n' + '=' * 80)
print('CHECK 2: EXACT RANK-1 ERROR ANATOMY ON VAL396 (WHERE DOES GOLD MRR LIVE?)')
print('=' * 80, flush=True)

for sn in ('ALL', 'timsNP', 'Fold0', 'NEG'):
    n_r1 = n_sf_err = n_cf_err = n_miss = 0
    for m in SLICES[sn]:
        ks, fms = TOP25_KEYS[m], TOP25_FMS[m]
        tk, tfm = TKEY[m], TFM[m]
        if ks and ks[0] == tk:
            n_r1 += 1
        elif tk in ks:
            if fms[0] == tfm: n_sf_err += 1
            else: n_cf_err += 1
        else:
            n_miss += 1
    tot = len(SLICES[sn])
    print(f'  {sn:7s} (n={tot:3d}): R1_correct={n_r1:3d} ({100*n_r1/tot:4.1f}%) | '
          f'R1_ERR same-FM={n_sf_err:2d} | R1_ERR CROSS-FM={n_cf_err:2d} | Miss25={n_miss:2d}', flush=True)


# ==============================================================================
# CHECK 3: DECOUPLED STRAT & SOFT-MARGIN RANK-1 UNLOCK (ZERO-LEAK BOOTSTRAP!)
# ==============================================================================
print('\n' + '=' * 80)
print('CHECK 3: PURE-SPECTRAL STEP-6 + SOFT-MARGIN RANK-1 UNLOCK SWEEP (ZERO-LEAK)')
print('=' * 80, flush=True)

RNG = np.random.default_rng(20261209)


def eval_lists(lists_by_mid):
    rr, r1 = {}, {}
    for m in ALL_MIDS:
        tk = TKEY[m]; f = 0.0
        for idx, s in enumerate(lists_by_mid.get(m, BASE_TOP25[m])[:25], 1):
            if ik_fm(s)[0] == tk: f = 1.0 / idx; break
        rr[m] = f; r1[m] = 1 if f == 1.0 else 0
    return rr, r1


def report_vs(lbl, lists_by_mid, ref_rr, ref_r1):
    rr, r1 = eval_lists(lists_by_mid)
    parts = []
    for sn in ('ALL', 'timsNP', 'Fold0', 'NEG'):
        mids = SLICES[sn]
        a = np.array([rr[m] for m in mids]); b = np.array([ref_rr[m] for m in mids]); d = a - b
        r1w = sum(1 for m in mids if r1[m] > ref_r1[m]); r1l = sum(1 for m in mids if r1[m] < ref_r1[m])
        w = int((d > 1e-12).sum()); l = int((d < -1e-12).sum())
        idx = RNG.integers(0, len(d), size=(2000, len(d)))
        p_gt0 = float((d[idx].mean(axis=1) > 0).mean())
        parts.append(f'{sn}={a.mean():.5f}({d.mean():+.5f},P={p_gt0:.2f},{w}W/{l}L,R1:{r1w}W/{r1l}L)')
    print(f'  {lbl:38s} | ' + ' | '.join(parts[:3]), flush=True)
    return rr, r1


def _z_dict(L, d):
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2 or np.std(arr[ok]) < 1e-9:
        return {s: np.nan for s in L}
    mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
    return {s: ((float(v) - mu) / sd if o else np.nan) for s, v, o in zip(L, arr, ok)}


def run_step6_base(keep1=True, ice_map=ICE_3H, dm_map=DM1):
    out = {}
    for m in ALL_MIDS:
        cs = BASE_TOP25[m]; fms = TOP25_FMS[m]
        if len(cs) <= 2: out[m] = list(cs); continue
        di, dg = ice_map.get(m, {}), GL_OUT.get(m, {})
        d10, d9, dcp, d11, ddm = V10.get(m, {}), V9.get(m, {}), CP.get(m, {}), V11.get(m, {}), dm_map.get(m, {})
        hi = any(v is not None for v in di.values()); hg = any(v is not None for v in dg.values())
        if hi and hg:
            sdicts, lams = [di, dg, d10, d9, dcp, d11], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
        elif hi or hg:
            sdicts, lams = [di if hi else dg, d10, d9, dcp, d11], [0.34, 0.26, 0.14, 0.14, 0.12]
        else:
            sdicts, lams = [ddm, d10, d9, dcp, d11], [0.28, 0.34, 0.15, 0.13, 0.10]
        if keep1:
            rest = cs[1:]
            ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], sdicts, lams, top_n=len(rest), min_covered=2)
            out[m] = [cs[0]] + [rest[i] for i in ord_r]
        else:
            ord_r = gl_fuse.rerank_multi(cs, None, [1.0 / (i + 1) for i in range(len(cs))], fms, sdicts, lams, top_n=len(cs), min_covered=2)
            out[m] = [cs[i] for i in ord_r]
    return out


rr_pref, r1_pref = eval_lists(BASE_TOP25)
print(f'  {"Raw prefusion (what STRAT reverts to)":38s} | ALL={np.mean(list(rr_pref.values())):.5f} | '
      f'timsNP={np.mean([rr_pref[m] for m in SLICES["timsNP"]]):.5f} | Fold0={np.mean([rr_pref[m] for m in SLICES["Fold0"]]):.5f}', flush=True)

L_KEEP1 = run_step6_base(keep1=True, ice_map=ICE_3H, dm_map=DM1)
rr_k1, r1_k1 = report_vs('Pure-Spectral Step6 KEEP1=True vs RAW', L_KEEP1, rr_pref, r1_pref)
report_vs('Pure-Spectral Step6 KEEP1=False vs K1', run_step6_base(keep1=False, ice_map=ICE_3H, dm_map=DM1), rr_k1, r1_k1)


def run_soft_r1_unlock(base_lists, min_votes_frac=1.0, tau_fused=0.0, max_rk=5, allow_cross_fm=False, dm_map=DM1):
    """Test soft-margin Rank-1 unlock (same-FM OR cross-FM!) on top of KEEP1 Step-6."""
    out = {}
    for m in ALL_MIDS:
        L = list(base_lists[m])
        if len(L) < 2: out[m] = L; continue
        lead = L[0]; fl = ik_fm(lead)[1]; kl = ik_fm(lead)[0]
        di, dg = ICE_3H.get(m, {}), GL_OUT.get(m, {})
        d10, d9, dcp, d11, ddm = V10.get(m, {}), V9.get(m, {}), CP.get(m, {}), V11.get(m, {}), dm_map.get(m, {})
        hi = any(v is not None for v in di.values()); hg = any(v is not None for v in dg.values())
        if allow_cross_fm:
            # Cross-formula models ONLY (ICE/GL are same-formula only; still include ICE/GL for same-FM candidates!)
            M_all = [di, dg, d10, d9, dcp, d11, ddm]
            W_all = [0.22, 0.20, 0.20, 0.09, 0.09, 0.08, 0.12]
        else:
            if hi and hg:
                M_all, W_all = [di, dg, d10, d9, dcp, d11, ddm], [0.25, 0.22, 0.18, 0.09, 0.08, 0.07, 0.11]
            elif hi or hg:
                M_all, W_all = [di if hi else dg, d10, d9, dcp, d11, ddm], [0.31, 0.22, 0.12, 0.12, 0.10, 0.13]
            else:
                M_all, W_all = [d10, d9, dcp, d11, ddm], [0.34, 0.15, 0.13, 0.10, 0.28]
        Z = [_z_dict(L, d) for d in M_all]
        best_c, best_sc = None, -1e9
        for c in L[1:min(len(L), max_rk)]:
            kc, fc = ik_fm(c)
            if not kc or kc == kl: continue
            if (not allow_cross_fm) and (fc != fl): continue
            dzs, ws = [], []
            for z, w in zip(Z, W_all):
                zc, zl = z.get(c, np.nan), z.get(lead, np.nan)
                if math.isfinite(zc) and math.isfinite(zl):
                    dzs.append(zc - zl); ws.append(w)
            if len(dzs) < 4: continue
            wsum = sum(ws)
            fused = sum(w * dz for w, dz in zip(ws, dzs)) / wsum
            vote_frac = sum(1 for dz in dzs if dz > 0.0) / len(dzs)
            if vote_frac >= min_votes_frac and fused >= tau_fused and fused > best_sc:
                best_sc = fused; best_c = c
        if best_c is not None:
            out[m] = [best_c, lead] + [s for s in L[1:] if s != best_c]
        else:
            out[m] = L
    return out


print('\n  --- Same-Formula Soft-Margin R1 Unlock Sweep (vs KEEP1=True) ---')
for vf, tau, mr in [
    (1.00, 0.00, 3),
    (1.00, 0.00, 5),
    (0.85, 0.50, 5),
    (0.85, 0.80, 5),
    (0.75, 0.80, 5),
    (0.75, 1.00, 5),
    (0.65, 1.00, 5),
    (0.65, 1.25, 5),
]:
    report_vs(f'SameFM vf>={vf:.2f} tau>={tau:.2f} rk<={mr}', run_soft_r1_unlock(L_KEEP1, vf, tau, mr, False, DM1), rr_k1, r1_k1)

print('\n  --- CROSS-Formula + Same-Formula Soft-Margin R1 Unlock Sweep (vs KEEP1=True) ---')
for vf, tau, mr in [
    (1.00, 0.50, 5),
    (1.00, 0.80, 5),
    (0.80, 0.80, 5),
    (0.80, 1.00, 5),
    (0.80, 1.25, 5),
    (0.70, 1.25, 5),
    (0.70, 1.50, 5),
]:
    report_vs(f'CrossFM vf>={vf:.2f} tau>={tau:.2f} rk<={mr}', run_soft_r1_unlock(L_KEEP1, vf, tau, mr, True, DM1), rr_k1, r1_k1)


# ==============================================================================
# CHECK 4: 5-FOLD MOLECULE-DISJOINT CV PRIOR-FREE PLACKETT-LUCE META-RANKER!
# ==============================================================================
print('\n' + '=' * 80)
print('CHECK 4: 5-FOLD CV PRIOR-FREE PLACKETT-LUCE STAGE-2 META-RANKER (ZERO PRIORS!)')
print('=' * 80, flush=True)


def build_meta_features(m, dm_map=DM1, dm2_map=None):
    """Build [N, F] leak-free, ZERO-citation-prior features for Top-25 candidates of molecule m."""
    L = BASE_TOP25[m]; fms = TOP25_FMS[m]; N = len(L)
    models = [ICE_3H.get(m, {}), GL_OUT.get(m, {}), V10.get(m, {}), V9.get(m, {}), CP.get(m, {}), V11.get(m, {}), dm_map.get(m, {})]
    if dm2_map:
        models.append(dm2_map.get(m, {}))
    n_mod = len(models)

    # Global Top-25 z-scores AND within-formula z-scores + gap-to-best + missingness indicators
    feats = []
    # Base rank features (continuous + R1/R2-3 indicators)
    rk_arr = np.arange(N, dtype=np.float32)
    f_logrk = -np.log1p(rk_arr)
    f_invrk = 1.0 / (rk_arr + 1.0)
    f_isr1 = (rk_arr == 0).astype(np.float32)
    f_same_r1fm = np.array([1.0 if fms[i] == fms[0] else 0.0 for i in range(N)], dtype=np.float32)
    feats.extend([f_logrk, f_invrk, f_isr1, f_same_r1fm])

    z_all_mat = np.zeros((N, n_mod), dtype=np.float32)
    ok_mat = np.zeros((N, n_mod), dtype=np.float32)
    for mi, d in enumerate(models):
        raw = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
        ok = np.isfinite(raw)
        ok_mat[:, mi] = ok.astype(np.float32)
        zg = np.zeros(N, dtype=np.float32)
        if ok.sum() >= 2 and np.std(raw[ok]) > 1e-8:
            zg[ok] = ((raw[ok] - np.mean(raw[ok])) / np.std(raw[ok])).astype(np.float32)
        z_all_mat[:, mi] = zg

        # Within-formula z-score
        zf = np.zeros(N, dtype=np.float32)
        for fm in set(fms):
            ix = [i for i in range(N) if fms[i] == fm and ok[i]]
            if len(ix) >= 2 and np.std(raw[ix]) > 1e-8:
                zf[ix] = ((raw[ix] - np.mean(raw[ix])) / np.std(raw[ix])).astype(np.float32)

        # Gap to max in Top-25
        gap = np.zeros(N, dtype=np.float32)
        if ok.sum() >= 2:
            gap[ok] = zg[ok] - float(np.max(zg[ok]))
        feats.extend([zg, zf, gap, ok.astype(np.float32)])

    # Consensus features vs Rank-1 leader!
    n_beat_r1 = np.zeros(N, dtype=np.float32)
    min_dz_r1 = np.zeros(N, dtype=np.float32)
    mean_dz_r1 = np.zeros(N, dtype=np.float32)
    for i in range(N):
        dzs = [float(z_all_mat[i, j] - z_all_mat[0, j]) for j in range(n_mod) if ok_mat[i, j] > 0.5 and ok_mat[0, j] > 0.5]
        if dzs:
            n_beat_r1[i] = sum(1 for x in dzs if x > 0.0) / len(dzs)
            min_dz_r1[i] = float(min(dzs))
            mean_dz_r1[i] = float(np.mean(dzs))
    feats.extend([n_beat_r1, min_dz_r1, mean_dz_r1])
    return np.stack(feats, axis=1).astype(np.float32)


def run_5fold_plackett_luce(label, use_dm2=False, wd=0.05, hidden=0, lock_r1_margin=None):
    # Precompute features & target index per molecule
    X_by_m, Y_by_m = {}, {}
    for m in ALL_MIDS:
        X = build_meta_features(m, dm_map=DM1, dm2_map=(DM2_V2 if (use_dm2 and DM2_V2) else None))
        ks = TOP25_KEYS[m]; tk = TKEY[m]
        hits = [i for i, k in enumerate(ks) if k == tk]
        X_by_m[m] = X
        Y_by_m[m] = hits[0] if hits else -1
    F_dim = next(iter(X_by_m.values())).shape[1]

    # Deterministic stratified 5-fold split (disjoint molecules!)
    rng_f = np.random.default_rng(20261209)
    mids_shuf = list(ALL_MIDS)
    rng_f.shuffle(mids_shuf)
    folds = [mids_shuf[k::5] for k in range(5)]

    oof_lists = {}
    learned_w = []
    for fk in range(5):
        val_m = set(folds[fk])
        tr_m = [m for m in ALL_MIDS if m not in val_m and Y_by_m[m] >= 0]
        torch.manual_seed(2026 + fk)
        if hidden > 0:
            net = nn.Sequential(nn.Linear(F_dim, hidden), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden, 1))
        else:
            net = nn.Linear(F_dim, 1, bias=False)
        opt = torch.optim.AdamW(net.parameters(), lr=0.03 if hidden == 0 else 0.005, weight_decay=wd)
        net.train()
        for _ep in range(180 if hidden == 0 else 120):
            opt.zero_grad()
            loss_sum = 0.0
            for m in tr_m:
                xt = torch.from_numpy(X_by_m[m])
                logits = net(xt).squeeze(-1)
                loss_sum = loss_sum + F.cross_entropy(logits.unsqueeze(0), torch.tensor([Y_by_m[m]]))
            (loss_sum / len(tr_m)).backward()
            opt.step()
        net.eval()
        if hidden == 0:
            learned_w.append(net.weight.detach().numpy()[0])
        with torch.no_grad():
            for m in val_m:
                L = BASE_TOP25[m]
                sc = net(torch.from_numpy(X_by_m[m])).squeeze(-1).numpy()
                if lock_r1_margin is not None and len(L) >= 2:
                    # Only allow challenger to beat Rank-1 if meta-score margin >= lock_r1_margin!
                    order = list(np.argsort(-sc, kind='mergesort'))
                    if order[0] != 0 and (sc[order[0]] - sc[0]) < lock_r1_margin:
                        order.remove(0); order.insert(0, 0)
                else:
                    order = list(np.argsort(-sc, kind='mergesort'))
                oof_lists[m] = [L[i] for i in order]
    rr, r1 = report_vs(label, oof_lists, rr_k1, r1_k1)
    if learned_w and lock_r1_margin is None and not use_dm2:
        mw = np.mean(learned_w, axis=0)
        names = ['log_rk', 'inv_rk', 'is_r1', 'same_r1fm']
        for mn in ['ICE3H', 'GL', 'V10', 'V9', 'CP', 'V11', 'DM1']:
            names.extend([f'{mn}_zg', f'{mn}_zf', f'{mn}_gap', f'{mn}_ok'])
        names.extend(['n_beat_r1', 'min_dz_r1', 'mean_dz_r1'])
        top_w = sorted(zip(names, mw), key=lambda x: -abs(x[1]))[:12]
        print('    [TOP LEARNED WEIGHTS (ZERO PRIORS)]:', ', '.join(f'{k}={v:+.3f}' for k, v in top_w), flush=True)
    return oof_lists


run_5fold_plackett_luce('PL-Linear (wd=0.10, FREE R1)', use_dm2=False, wd=0.10, hidden=0, lock_r1_margin=None)
run_5fold_plackett_luce('PL-Linear (wd=0.30, FREE R1)', use_dm2=False, wd=0.30, hidden=0, lock_r1_margin=None)
run_5fold_plackett_luce('PL-Linear (wd=0.30, R1_margin=0.5)', use_dm2=False, wd=0.30, hidden=0, lock_r1_margin=0.5)
run_5fold_plackett_luce('PL-Linear (wd=0.30, R1_margin=1.0)', use_dm2=False, wd=0.30, hidden=0, lock_r1_margin=1.0)
run_5fold_plackett_luce('PL-Linear (wd=0.30, LOCK R1=inf)', use_dm2=False, wd=0.30, hidden=0, lock_r1_margin=1e9)
if DM2_V2:
    run_5fold_plackett_luce('PL-Linear + DreaMS_v2 (wd=0.30, FREE)', use_dm2=True, wd=0.30, hidden=0, lock_r1_margin=None)
run_5fold_plackett_luce('PL-MLP32 (wd=0.10, FREE R1)', use_dm2=False, wd=0.10, hidden=32, lock_r1_margin=None)

print(f'\n[OFFLINE GOLD LAB COMPLETE in {time.time()-T0:.1f}s!]', flush=True)
