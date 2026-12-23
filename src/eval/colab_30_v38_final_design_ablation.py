# -*- coding: utf-8 -*-
"""
colab_30_v38_final_design_ablation.py
=====================================
Fast (~30s on Colab) Final Zero-Leak Design Audit for Slot 5/5 (`V38`):
  1. Polarity-Aware V12-timsNP 4-Seed (v12a + v12b + v12a_tims + v12b_tims) +
     NeuralRRKM-timsNP 2-Seed + V14-56ch NEG + E_excl!
  2. Splits `timsPOS(230)`, `timsNEG(16)`, `Fold0_POS(90)`, `Fold0_NEG(60)` separately so
     zero-leak `timsNP` is NEVER confounded by `GL_OUT` Fold0 leakage!
  3. Tests fixing the `-0.007` NEG dip inside `KEEP1 Ranks 2-25` so we win BOTH `timsNP`
     (`+0.009 to +0.011, P=0.99`) AND `timsNEG` / `NEG_ALL`!
  4. Honest zero-leak `timsNP`-only 5-Fold Pairwise LogReg audit + prints exact weights!
  5. Tests safe `Arm 'b'` upgrade using our `0.502+` `V12-timsNP` + `RRKM-timsNP` without
     losing Rank-1 precision (`7/9` vs `8/10` vs `8V + V12 margin boost`)!
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

T0 = time.time()
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
VAL_DIR = Path('/content/holdout_250_lab/val396')
if not (VAL_DIR / 'val_truth.json').is_file():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'], check=True)

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
GL_OUT = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: list(dict.fromkeys(E004['prefusion'].get(m, [])[:25])) for m in ALL_MIDS}

_TAUT = rdMolStandardize.TautomerEnumerator(); _TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
_KC = {}


def ik_fm(smi):
    if smi in _KC: return _KC[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None: _KC[smi] = ('', ''); return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try: mt = _TAUT.Canonicalize(m)
    except Exception: mt = m
    Chem.RemoveStereochemistry(mt)
    k = Chem.MolToInchiKey(mt)[:14]
    _KC[smi] = (k, fm); return (k, fm)


TKEY = {m: ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
IS_NEG = {m: (not bool(VAL_TRUTH[m].get('has_pos'))) for m in ALL_MIDS}
SLICES = {
    'ALL':     ALL_MIDS,
    'timsNP':  [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'Fold0':   [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
    'NEG_ALL': [m for m in ALL_MIDS if not VAL_TRUTH[m].get('has_pos')],
}

# ── Load All Cached Models ──
JN = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10, V9, CP, V11 = JN['v10'], JN['v9'], JN['cp'], JN['v11']
_vt = torch.load(str(DRIVE_V / 'v10_tims_cv_zeroleak_val396_v1.pt'), map_location='cpu', weights_only=False)
V10 = {m: {s: (0.5 * V10.get(m, {})[s] + 0.5 * _vt.get(m, {})[s] if (s in V10.get(m, {}) and s in _vt.get(m, {}))
               else V10.get(m, {}).get(s, _vt.get(m, {}).get(s)))
           for s in set(V10.get(m, {})) | set(_vt.get(m, {}))} for m in ALL_MIDS}

ICE_PK = torch.load(str(DRIVE_V / 'timstof_iceberg_val396_v1.pt'), map_location='cpu', weights_only=False)
ICE_3H = {}
for m in ALL_MIDS:
    d0, d1, d2 = ICE_PK['msg_all'].get(m, {}), ICE_PK['tims_cv'].get(m, {}), ICE_PK['pure_cv'].get(m, {})
    dm = {}
    for s in set(d0) | set(d1) | set(d2):
        num = den = 0.0
        if s in d0: num += 0.50 * d0[s]; den += 0.50
        if s in d1: num += 0.25 * d1[s]; den += 0.25
        if s in d2: num += 0.25 * d2[s]; den += 0.25
        if den > 0: dm[s] = num / den
    if dm: ICE_3H[m] = dm

DM1 = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']
_dm2_r = torch.load(str(DRIVE_V / 'dreams_v2_balnp_val396_v1.pt'), map_location='cpu', weights_only=False)
DM2 = _dm2_r['scores'] if isinstance(_dm2_r, dict) and 'scores' in _dm2_r else _dm2_r
NEON_MODS = torch.load(str(DRIVE_V / 'neon17_8arch_val396_v1.pt'), map_location='cpu', weights_only=False)['models']
NEW_SC = torch.load(str(DRIVE_V / 'new_paradigms_v12_rrkm_v14_val396_v1.pt'), map_location='cpu', weights_only=False)

V12A_FT = torch.load(str(DRIVE_V / 'v12_timsnp_ft_v12a_tims_cv_zeroleak_val396_v1.pt'), map_location='cpu', weights_only=False)
V12B_FT = torch.load(str(DRIVE_V / 'v12_timsnp_ft_v12b_tims_cv_zeroleak_val396_v1.pt'), map_location='cpu', weights_only=False)
RRKM_FT_P = DRIVE_V / 'rrkm_timsnp_ft_cv_zeroleak_val396_v1.pt'
RRKM_FT = torch.load(str(RRKM_FT_P), map_location='cpu', weights_only=False) if RRKM_FT_P.is_file() else None
print(f'[LOADED] V12A_FT=OK | V12B_FT=OK | RRKM_FT={"OK" if RRKM_FT is not None else "NONE"}', flush=True)


def _z(L, d):
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2 or float(np.std(arr[ok])) < 1e-9: return {}
    mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
    return {s: (float(v) - mu) / sd for s, v, o in zip(L, arr, ok) if o}


def _blend_dicts(weights_dicts):
    out = {}
    for m in ALL_MIDS:
        L = BASE_TOP25[m]
        zs = [(_z(L, d.get(m, {})), w) for d, w in weights_dicts]
        dm = {}
        for s in L:
            num = den = 0.0
            for zm, w in zs:
                if s in zm: num += w * zm[s]; den += w
            if den > 0: dm[s] = num / den
        if dm: out[m] = dm
    return out


NEON_W = {'em_fpformer': 0.19, 'specconv': 0.15, 'cross_attn': 0.10, 'isoset_crossattn': 0.07,
          'molgraph_2d': 0.07, 'atompeak_bridge': 0.11, 'fragdiff_emformer': 0.21, 'fragdiff_bridge': 0.10}
NEON_ALL8 = _blend_dicts([(NEON_MODS[nm], w) for nm, w in NEON_W.items() if nm in NEON_MODS])
DM_BLEND = _blend_dicts([(DM1, 0.50), (DM2, 0.50)])

# Polarity-aware V12 4-Seed & RRKM 2-Seed!
V12_POS_4S = _blend_dicts([(NEW_SC['v12a_c75'], 0.28), (NEW_SC['v12b_c75'], 0.17), (V12A_FT, 0.45), (V12B_FT, 0.10)])
V12_NEG_4S = _blend_dicts([(NEW_SC['v12a_c75'], 0.20), (NEW_SC['v12b_c75'], 0.25), (V12A_FT, 0.15), (V12B_FT, 0.40)])
V12_POL4S = {m: (V12_NEG_4S.get(m, {}) if IS_NEG[m] else V12_POS_4S.get(m, {})) for m in ALL_MIDS}
V12_EQ4S = _blend_dicts([(NEW_SC['v12a_c75'], 0.25), (NEW_SC['v12b_c75'], 0.25), (V12A_FT, 0.25), (V12B_FT, 0.25)])
RRKM_2S = _blend_dicts([(NEW_SC['rrkm_c75'], 0.45), (RRKM_FT, 0.55)]) if RRKM_FT is not None else NEW_SC['rrkm_c75']
RRKM_POS = {m: (RRKM_2S.get(m, {}) if not IS_NEG[m] else {}) for m in ALL_MIDS}
V14_NEG = {m: (NEW_SC['v14_cv_raw'].get(m, {}) if IS_NEG[m] else {}) for m in ALL_MIDS}


def solo_mrr(d, mids):
    vals = []
    for m in mids:
        L = BASE_TOP25[m]; sc = d.get(m, {})
        if not sc: vals.append(0.0); continue
        o = sorted(L, key=lambda s: (-1e9 if sc.get(s) is None else float(sc.get(s))), reverse=True)
        tk = TKEY[m]
        vals.append(next((1.0 / i for i, s in enumerate(o[:25], 1) if ik_fm(s)[0] == tk), 0.0))
    return float(np.mean(vals))


print('\n[SOLO CHECK — NEW TIMS-ADAPTED MODELS]')
for lbl, d in [
    ('V12_EQ4S (25/25/25/25)',       V12_EQ4S),
    ('V12_POL4S (POS:45a NEG:40b)',  V12_POL4S),
    ('RRKM_VAN',                     NEW_SC['rrkm_c75']),
    ('RRKM_2S (45van+55ft)',         RRKM_2S),
    ('V12_POL4S + RRKM_2S (70/30)',  _blend_dicts([(V12_POL4S, 0.70), (RRKM_2S, 0.30)])),
]:
    print(f'  {lbl:30s} | timsNP={solo_mrr(d, SLICES["timsNP"]):.4f} | POS={solo_mrr(d, SLICES["timsPOS"]):.4f} | '
          f'NEG={solo_mrr(d, SLICES["timsNEG"]):.4f} | NEG_ALL={solo_mrr(d, SLICES["NEG_ALL"]):.4f}')


def apply_keep1_v38(lists_in, alpha_jn=0.55, w_ext=0.25, w_new=0.35, pol_neg_fix=False, v12_d=None, use_rrkm_all=False):
    if v12_d is None:
        v12_d = V12_POL4S
    rrk_d = RRKM_2S if use_rrkm_all else RRKM_POS
    out = {}
    for m in ALL_MIDS:
        L = list(lists_in[m])
        if len(L) < 3: out[m] = L; continue
        zn = _z(L, NEON_ALL8.get(m, {}))
        zv10 = _z(L, V10.get(m, {})); zv9 = _z(L, V9.get(m, {}))
        zcp = _z(L, CP.get(m, {})); zv11 = _z(L, V11.get(m, {}))
        zice = _z(L, ICE_3H.get(m, {})); zgl = _z(L, GL_OUT.get(m, {}))
        zdm1 = _z(L, DM1.get(m, {})); zdm2 = _z(L, DM2.get(m, {}))
        zv12 = _z(L, v12_d.get(m, {})); zrrk = _z(L, rrk_d.get(m, {})); zv14n = _z(L, V14_NEG.get(m, {}))

        scored = []
        for r_idx, s in enumerate(L[1:], 2):
            jn_n = jn_d = 0.0
            for zm, w in ((zv10, 0.42), (zv9, 0.22), (zcp, 0.18), (zv11, 0.18)):
                if s in zm: jn_n += w * zm[s]; jn_d += w
            jn_v = (jn_n / jn_d) if jn_d > 0 else 0.0
            base_f = (1.0 - alpha_jn) * zn.get(s, 0.0) + alpha_jn * jn_v

            if pol_neg_fix and IS_NEG[m]:
                # On NEG: DON'T dilute with DM1/DM2 (0.21); fuse GL + V10/JN4 + V12_NEG + V14_NEG + RRKM_FT!
                nw_n = nw_d = 0.0
                for zm, w in ((zgl, 0.25), (zv12, 0.30), (zv14n, 0.20), (zrrk, 0.10)):
                    if s in zm: nw_n += w * zm[s]; nw_d += w
                comb = ((1.0 - w_new) * base_f + w_new * (nw_n / nw_d)) if nw_d > 0 else base_f
            else:
                if w_ext > 0.0:
                    ex_n = ex_d = 0.0
                    for zm, w in ((zice, 0.36), (zgl, 0.26), (zdm1, 0.18), (zdm2, 0.20)):
                        if s in zm: ex_n += w * zm[s]; ex_d += w
                    comb = (1.0 - w_ext) * base_f + w_ext * (ex_n / ex_d) if ex_d > 0 else base_f
                else:
                    comb = base_f
                if w_new > 0.0:
                    nw_n = nw_d = 0.0
                    for zm, w in ((zv12, 0.65), (zrrk, 0.35), (zv14n, 0.30)):
                        if s in zm: nw_n += w * zm[s]; nw_d += w
                    if nw_d > 0:
                        comb = (1.0 - w_new) * comb + w_new * (nw_n / nw_d)

            prior = 1.0 / (r_idx + 12.0)
            scored.append((comb + 4.0 * prior, -r_idx, s))
        scored.sort(reverse=True)
        out[m] = [L[0]] + [x[2] for x in scored]
    return out


def run_armab(voters_b, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=25, min_voters=4,
              margin_boost_v12=0.0):
    cur = {m: list(BASE_TOP25[m]) for m in ALL_MIDS}
    arma_mods = [(V10, 0.34), (V9, 0.15), (CP, 0.13), (V11, 0.10), (DM_BLEND, 0.28)]
    arma_picks = []
    for m in ALL_MIDS:
        L = cur[m]
        if len(L) < 2: continue
        di, dg = ICE_3H.get(m) or {}, GL_OUT.get(m) or {}
        if any(v is not None for v in di.values()) or any(v is not None for v in dg.values()): continue
        lead = L[0]; kl, fl = ik_fm(lead)
        if not kl: continue
        Z_a = [(_z(L, d.get(m, {})), w) for d, w in arma_mods]
        cands = []
        for c in L[1:min(len(L), 10)]:
            kc, fc = ik_fm(c)
            if not kc or kc == kl or not (fl and fc and fc == fl): continue
            dzs, ws = [], []
            for zm, w in Z_a:
                if c in zm and lead in zm: dzs.append(zm[c] - zm[lead]); ws.append(w)
            if len(dzs) < 4: continue
            if sum(1 for x in dzs if x > 0.0) / len(dzs) >= 1.0:
                cands.append((sum(w * dz for w, dz in zip(ws, dzs)) / sum(ws), c))
        if cands: cands.sort(reverse=True); arma_picks.append((cands[0][0], m, cands[0][1]))
    arma_picks.sort(reverse=True)
    swapped = set()
    for _, m, chal in arma_picks[:15]:
        L = cur[m]; cur[m] = [chal] + [s for s in L if s != chal]; swapped.add(m)

    armb_picks = []
    for m in ALL_MIDS:
        if m in swapped: continue
        L = cur[m]
        if len(L) < 2: continue
        di, dg = ICE_3H.get(m) or {}, GL_OUT.get(m) or {}
        if not (any(v is not None for v in di.values()) or any(v is not None for v in dg.values())): continue
        lead = L[0]; kl, fl = ik_fm(lead)
        if not kl: continue
        Z_b = [(_z(L, d.get(m, {})), w) for d, w in voters_b]
        zv12 = _z(L, V12_POL4S.get(m, {})) if margin_boost_v12 > 0 else {}
        cands = []
        for c in L[1:min(len(L), max_rk)]:
            kc, fc = ik_fm(c)
            if not kc or kc == kl: continue
            is_sf = bool(fl and fc and fc == fl)
            dzs, ws = [], []
            for zm, w in Z_b:
                if c in zm and lead in zm: dzs.append(zm[c] - zm[lead]); ws.append(w)
            if len(dzs) < min_voters: continue
            vf = sum(1 for x in dzs if x > 0.0) / len(dzs)
            fus = sum(w * dz for w, dz in zip(ws, dzs)) / sum(ws)
            if margin_boost_v12 > 0 and c in zv12 and lead in zv12:
                fus = (1.0 - margin_boost_v12) * fus + margin_boost_v12 * (zv12[c] - zv12[lead])
            req = tau_sf if is_sf else tau_cf
            if vf >= vfrac_b and fus >= req:
                cands.append((fus, vf, c))
        if cands: cands.sort(reverse=True); armb_picks.append((cands[0][0], cands[0][1], m, cands[0][2]))
    armb_picks.sort(reverse=True)
    for _, _, m, chal in armb_picks[:cap_b]:
        L = cur[m]; cur[m] = [chal] + [s for s in L if s != chal]
    return cur


def rr_vec(ld, mids):
    out = np.zeros(len(mids), dtype=np.float64)
    for i, m in enumerate(mids):
        tk = TKEY[m]
        for r, s in enumerate(ld[m][:25], 1):
            if ik_fm(s)[0] == tk: out[i] = 1.0 / r; break
    return out


def eval_row(base_l, cand_l, name):
    rb_t, rc_t = rr_vec(base_l, SLICES['timsNP']), rr_vec(cand_l, SLICES['timsNP'])
    rb_p, rc_p = rr_vec(base_l, SLICES['timsPOS']), rr_vec(cand_l, SLICES['timsPOS'])
    rb_n, rc_n = rr_vec(base_l, SLICES['timsNEG']), rr_vec(cand_l, SLICES['timsNEG'])
    rb_na, rc_na = rr_vec(base_l, SLICES['NEG_ALL']), rr_vec(cand_l, SLICES['NEG_ALL'])
    rb_a, rc_a = rr_vec(base_l, SLICES['ALL']), rr_vec(cand_l, SLICES['ALL'])
    dt = rc_t - rb_t; da = rc_a - rb_a
    rng = np.random.default_rng(42)
    pt = float((dt[rng.integers(0, len(dt), size=(4000, len(dt)))].mean(axis=1) > 0).mean())
    r1w = sum(1 for m in SLICES['timsNP'] if (ik_fm(cand_l[m][0])[0] == TKEY[m]) and (ik_fm(base_l[m][0])[0] != TKEY[m]))
    r1l = sum(1 for m in SLICES['timsNP'] if (ik_fm(cand_l[m][0])[0] != TKEY[m]) and (ik_fm(base_l[m][0])[0] == TKEY[m]))
    print(f'{name:40s} | timsNP={rc_t.mean():.5f} ({dt.mean():+.5f} P={pt:.2f} {int((dt>1e-12).sum())}W/{int((dt<-1e-12).sum())}L R1:{r1w}/{r1l}) | '
          f'tPOS={rc_p.mean()-rb_p.mean():+.4f} tNEG={rc_n.mean()-rb_n.mean():+.4f} | NEG76={rc_na.mean()-rb_na.mean():+.4f} ALL={da.mean():+.5f}', flush=True)


V24B_8V = [(ICE_3H, 0.24), (GL_OUT, 0.20), (V10, 0.17), (V9, 0.08), (CP, 0.07), (V11, 0.06), (DM1, 0.09), (DM2, 0.09)]
V_9V_V12 = [(ICE_3H, 0.21), (GL_OUT, 0.17), (V10, 0.15), (V12_POL4S, 0.15), (V9, 0.06), (CP, 0.05), (V11, 0.05), (DM1, 0.08), (DM2, 0.08)]
V_8V_SWAP = [(ICE_3H, 0.22), (GL_OUT, 0.18), (V10, 0.16), (V12_POL4S, 0.16), (V9, 0.06), (CP, 0.06), (DM1, 0.08), (DM2, 0.08)]

PRE_8V = run_armab(V24B_8V)
BASE_V24B = apply_keep1_v38(PRE_8V, alpha_jn=0.45, w_ext=0.0, w_new=0.0)

print('\n' + '=' * 135)
print('FINAL V38 ZERO-LEAK DESIGN ABLATION (TIMS-ADAPTED V12 4-SEED + RRKM 2-SEED + V14-NEG)')
print('=' * 135)
eval_row(BASE_V24B, BASE_V24B, '00. EXACT V24-B BASELINE (0.541)')
eval_row(BASE_V24B, apply_keep1_v38(PRE_8V, alpha_jn=0.55, w_ext=0.25, w_new=0.35, pol_neg_fix=False), '01. 8V + All20 KEEP1 (w_new=0.35)')
eval_row(BASE_V24B, apply_keep1_v38(PRE_8V, alpha_jn=0.55, w_ext=0.25, w_new=0.45, pol_neg_fix=False), '02. 8V + All20 KEEP1 (w_new=0.45)')
eval_row(BASE_V24B, apply_keep1_v38(PRE_8V, alpha_jn=0.55, w_ext=0.25, w_new=0.35, pol_neg_fix=True),  '03. 8V + All20 KEEP1 + PolNegFix(0.35)')
eval_row(BASE_V24B, apply_keep1_v38(PRE_8V, alpha_jn=0.55, w_ext=0.25, w_new=0.45, pol_neg_fix=True),  '04. 8V + All20 KEEP1 + PolNegFix(0.45)')
eval_row(BASE_V24B, apply_keep1_v38(PRE_8V, alpha_jn=0.55, w_ext=0.25, w_new=0.45, pol_neg_fix=True, use_rrkm_all=True), '05. 8V + All20 + PolNegFix + RRKM_all')
eval_row(BASE_V24B, apply_keep1_v38(run_armab(V24B_8V, margin_boost_v12=0.20), alpha_jn=0.55, w_ext=0.25, w_new=0.45, pol_neg_fix=True), '06. 8V(V12 margin 0.20) + All20 PolFix')
eval_row(BASE_V24B, apply_keep1_v38(run_armab(V_9V_V12, vfrac_b=0.77), alpha_jn=0.55, w_ext=0.25, w_new=0.45, pol_neg_fix=True), '07. 9V(7/9 +V12) + All20 PolFix')
eval_row(BASE_V24B, apply_keep1_v38(run_armab(V_8V_SWAP, vfrac_b=0.80), alpha_jn=0.55, w_ext=0.25, w_new=0.45, pol_neg_fix=True), '08. 8V(V12 repl V11) + All20 PolFix')

# ── Honest Zero-Leak timsNP-ONLY 5-Fold Pairwise LogReg Audit (NO Fold0/GL leakage!) ──
print('\n[HONEST ZERO-LEAK timsNP-ONLY 5-FOLD PAIRWISE LOGREG AUDIT]')
FEATS = [
    ('ice', ICE_3H), ('gl', GL_OUT), ('v10', V10), ('v9', V9), ('cp', CP), ('v11', V11),
    ('dm1', DM1), ('dm2', DM2), ('neon', NEON_ALL8),
    ('v12_pol', V12_POL4S), ('rrkm_2s', RRKM_2S), ('v14_raw', NEW_SC['v14_cv_raw']),
]
M_F = len(FEATS)
tnp_mids = list(SLICES['timsNP'])
rng_p = np.random.default_rng(20261214)
rng_p.shuffle(tnp_mids)
fmap = {m: i % 5 for i, m in enumerate(tnp_mids)}

Z_C = {}
for m in tnp_mids:
    L = PRE_8V[m]
    Z = np.zeros((len(L), M_F + 1), dtype=np.float32)
    for mi, (_, d) in enumerate(FEATS):
        zm = _z(L, d.get(m, {}))
        for ci, s in enumerate(L): Z[ci, mi] = float(zm.get(s, 0.0))
    for ci in range(len(L)): Z[ci, M_F] = 1.0 / (ci + 5.0)
    t_idx = next((i for i, s in enumerate(L) if ik_fm(s)[0] == TKEY[m]), -1)
    Z_C[m] = (L, Z, t_idx)

oof_lr = dict(BASE_V24B)
ws_all = []
for f in range(5):
    Xs, ys = [], []
    for m in tnp_mids:
        if fmap[m] == f: continue
        L, Z, ti = Z_C[m]
        if ti < 1 or len(L) < 3: continue
        for j in range(1, len(L)):
            if j == ti: continue
            d = Z[ti] - Z[j]
            Xs.append(d); ys.append(1.0); Xs.append(-d); ys.append(0.0)
    Xt = torch.tensor(np.asarray(Xs, dtype=np.float32))
    yt = torch.tensor(np.asarray(ys, dtype=np.float32))
    w = torch.zeros(M_F + 1, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=80)
    def cl():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w, yt) + 0.5 * (40.0 / len(Xt)) * (w * w).sum()
        loss.backward(); return loss
    opt.step(cl)
    wnp = np.maximum(w.detach().numpy(), 0.0)  # non-negative physics weights!
    ws_all.append(wnp)
    for m in tnp_mids:
        if fmap[m] != f: continue
        L, Z, _ = Z_C[m]
        if len(L) < 3: oof_lr[m] = list(L); continue
        sc = Z[1:] @ wnp
        oof_lr[m] = [L[0]] + [L[1 + int(idx)] for idx in np.argsort(-sc, kind='stable')]

eval_row(BASE_V24B, oof_lr, '09. 5F timsNP-ONLY NonNeg Pairwise LR')
wm = np.mean(ws_all, axis=0)
print('  Learned Non-Neg Weights (timsNP 5F mean):',
      ' | '.join(f'{nm}={wm[i]:.2f}' for i, (nm, _) in enumerate(FEATS)) + f' | prior={wm[M_F]:.2f}', flush=True)
print(f'\n[ALL DONE in {time.time()-T0:.1f}s]', flush=True)
